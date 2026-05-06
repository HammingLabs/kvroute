//! Pooled HTTP upstream client, per-replica circuit breaker, and `/tokenize` parity canaries.

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use kvroute_config::{ReplicaConfig, StrongBackendConfig};
use kvroute_core::{compare_canary_sequences, PromptTokenizer, ReplicaId, CANARY_PROMPTS};
use kvroute_metrics::KvRouteMetrics;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::{debug, warn};

/// Shared pooled HTTP/1.1 client type.
pub type PooledHttpClient = Client<HttpConnector, Full<Bytes>>;

/// Build a keep-alive pooled HTTP client tuned for low-latency loopback/VPC forwarding.
#[must_use]
pub fn build_http_client() -> PooledHttpClient {
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    connector.set_keepalive(Some(Duration::from_secs(30)));
    Client::builder(TokioExecutor::new())
        .pool_idle_timeout(Duration::from_secs(60))
        .pool_max_idle_per_host(64)
        .build(connector)
}

#[inline]
fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Live runtime state and circuit breaker for a fast-tier `vLLM`/`SGLang` replica.
#[derive(Debug)]
pub struct ReplicaRuntime {
    /// Typed replica ID.
    pub id: ReplicaId,
    /// Original config entry.
    pub config: ReplicaConfig,
    /// Current in-flight request count.
    pub inflight_requests: AtomicUsize,
    /// Approximate queued uncached prefill tokens.
    pub inflight_prefill_tokens: AtomicU32,
    /// Consecutive transport or 5xx/429 failures.
    pub consecutive_failures: AtomicU32,
    /// Epoch ms until which the circuit breaker remains open (`0` = closed).
    pub circuit_open_until_ms: AtomicU64,
    /// Active `/tokenize` parity canary status (`true` = matched or unchecked).
    pub parity_ok: AtomicBool,
}

impl ReplicaRuntime {
    /// Create a healthy replica runtime entry from config.
    #[must_use]
    pub fn new(config: ReplicaConfig) -> Arc<Self> {
        Arc::new(Self {
            id: ReplicaId::new(config.id.clone()),
            config,
            inflight_requests: AtomicUsize::new(0),
            inflight_prefill_tokens: AtomicU32::new(0),
            consecutive_failures: AtomicU32::new(0),
            circuit_open_until_ms: AtomicU64::new(0),
            parity_ok: AtomicBool::new(true),
        })
    }

    /// True if the replica's circuit breaker is closed (or ready for a half-open probe)
    /// and passes strict parity when required.
    #[must_use]
    pub fn is_eligible(&self, strict_parity: bool) -> bool {
        if strict_parity && !self.parity_ok.load(Ordering::Relaxed) {
            return false;
        }
        let open_until = self.circuit_open_until_ms.load(Ordering::Relaxed);
        open_until == 0 || now_epoch_ms() >= open_until
    }

    /// Record a successful upstream call (closes circuit and resets failure counter).
    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.circuit_open_until_ms.store(0, Ordering::Relaxed);
    }

    /// Record a transport or 5xx/429 failure; opens the circuit for 5s after 3 consecutive errors.
    pub fn record_failure(&self) {
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if fails >= 3 {
            let until = now_epoch_ms().saturating_add(5_000);
            self.circuit_open_until_ms.store(until, Ordering::Relaxed);
            warn!(
                replica = %self.id,
                consecutive_failures = fails,
                "opening replica circuit breaker for 5000ms"
            );
        }
    }
}

/// Live runtime state for a strong/frontier escalation backend.
#[derive(Debug)]
pub struct StrongRuntime {
    /// Typed backend ID.
    pub id: ReplicaId,
    /// Original config entry.
    pub config: StrongBackendConfig,
    /// Cached bearer token resolved from `api_key_env` at startup.
    pub bearer_token: Option<String>,
    /// Current in-flight request count.
    pub inflight_requests: AtomicUsize,
}

impl StrongRuntime {
    /// Create a strong backend runtime entry from config.
    #[must_use]
    pub fn new(config: StrongBackendConfig) -> Arc<Self> {
        let bearer_token = config.resolve_api_key();
        Arc::new(Self {
            id: ReplicaId::new(config.id.clone()),
            config,
            bearer_token,
            inflight_requests: AtomicUsize::new(0),
        })
    }
}

/// Forward a POST JSON request to an upstream URL with optional bearer auth and timeout.
pub async fn send_upstream_post(
    client: &PooledHttpClient,
    base_url: &str,
    path: &str,
    body: Vec<u8>,
    bearer_token: Option<&str>,
    timeout: Duration,
) -> Result<Response<Incoming>, String> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(&url)
        .header(hyper::header::CONTENT_TYPE, "application/json");
    if let Some(tok) = bearer_token {
        builder = builder.header(hyper::header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req = builder
        .body(Full::new(Bytes::from(body)))
        .map_err(|e| format!("failed building upstream request to {url}: {e}"))?;

    match tokio::time::timeout(timeout, client.request(req)).await {
        Ok(Ok(resp)) => Ok(resp),
        Ok(Err(err)) => Err(format!("upstream transport error ({url}): {err}")),
        Err(_) => Err(format!("upstream request timed out ({url})")),
    }
}

/// Run active `/tokenize` canary parity verification against a single replica.
///
/// Updates `replica.parity_ok` and the `kvroute_tokenizer_parity_ok` Prometheus gauge.
pub async fn check_replica_parity(
    client: &PooledHttpClient,
    replica: &ReplicaRuntime,
    tokenizer: &PromptTokenizer,
    metrics: &KvRouteMetrics,
) -> bool {
    let Ok(expected_seqs) = tokenizer.encode_canaries() else {
        return false;
    };

    let mut remote_seqs: Vec<Vec<u32>> = Vec::with_capacity(CANARY_PROMPTS.len());
    let mut fetch_ok = true;
    for prompt in CANARY_PROMPTS {
        let payload = serde_json::to_vec(&json!({ "prompt": prompt })).unwrap_or_default();
        let resp = match send_upstream_post(
            client,
            &replica.config.base_url,
            "/tokenize",
            payload,
            None,
            Duration::from_secs(3),
        )
        .await
        {
            Ok(r) => r,
            Err(err) => {
                debug!(replica = %replica.id, error = %err, "parity /tokenize probe failed");
                fetch_ok = false;
                break;
            }
        };

        if resp.status() != StatusCode::OK {
            fetch_ok = false;
            break;
        }

        let Ok(collected) = resp.into_body().collect().await else {
            fetch_ok = false;
            break;
        };
        let Ok(val) = serde_json::from_slice::<Value>(&collected.to_bytes()) else {
            fetch_ok = false;
            break;
        };
        let Some(arr) = val.get("tokens").and_then(Value::as_array) else {
            fetch_ok = false;
            break;
        };
        let remote_ids: Vec<u32> = arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
            .collect();
        remote_seqs.push(remote_ids);
    }

    let all_ok = if fetch_ok {
        let report = compare_canary_sequences(&expected_seqs, &remote_seqs);
        if !report.matched {
            warn!(
                replica = %replica.id,
                canary = ?report.failed_canary_index,
                token_idx = ?report.first_diverging_token_index,
                local_tok = ?report.local_token,
                remote_tok = ?report.remote_token,
                "tokenizer parity mismatch detected against upstream /tokenize"
            );
        }
        report.matched
    } else {
        false
    };

    replica.parity_ok.store(all_ok, Ordering::Relaxed);
    metrics
        .tokenizer_parity_ok
        .with_label_values(&[replica.id.as_str()])
        .set(if all_ok { 1.0 } else { 0.0 });
    all_ok
}

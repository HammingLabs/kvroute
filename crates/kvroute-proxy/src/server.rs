//! Async `hyper` v1 + `tokio` reverse proxy server with KV-aware Stage-1 routing,
//! Primal-Dual Stage-2 cascading, bounded Radix writer, and Prometheus telemetry.

use crate::openai::{
    build_fast_payload, build_strong_payload, extract_from_json_response, parse_openai_request,
    strip_logprobs, ParsedOpenAiRequest, SseFrameParser,
};
use crate::streaming::{
    buffer_sse_stream, build_sse_response_from_parts, passthrough_sse_response,
    resolve_streaming_mode, BoxBody,
};
use crate::upstream::{
    build_http_client, check_replica_parity, send_upstream_post, PooledHttpClient, ReplicaRuntime,
    StrongRuntime,
};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::header::{HeaderName, HeaderValue};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use kvroute_config::{FastPoolConfig, KvRouteConfig};
use kvroute_core::{
    compute_uncertainty, BlockHash, EscalationReason, FastReplicaCandidate, IndexUpdate, Millis,
    PrimalDualController, PrimalDualParams, PromptTokenizer, ReplicaId, ShardedRadixIndex,
    Stage1Decision, StreamingMode, StrongCandidate, StructuralVerifier, TokenCount, Usd,
};
use kvroute_metrics::KvRouteMetrics;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Semaphore};
use tracing::{error, info, warn};

/// Errors produced when starting or running the proxy server.
#[derive(Debug, Error)]
pub enum ProxyError {
    /// Configuration validation error.
    #[error("configuration error: {0}")]
    Config(#[from] kvroute_config::ConfigError),
    /// Core engine initialization error (e.g., tokenizer load failure).
    #[error("core initialization error: {0}")]
    Core(#[from] kvroute_core::CoreError),
    /// Metrics registry setup error.
    #[error("metrics error: {0}")]
    Metrics(#[from] kvroute_metrics::MetricsError),
    /// Network bind/IO error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Live runtime state for one homogeneous fast-tier model pool.
#[derive(Debug)]
pub struct PoolRuntime {
    /// Original pool configuration.
    pub config: FastPoolConfig,
    /// Tokenizer matching this pool's replicas.
    pub tokenizer: PromptTokenizer,
    /// Sharded Radix prefix-affinity index for this pool.
    pub radix: ShardedRadixIndex,
    /// Replica runtime entries belonging to this pool.
    pub replicas: Vec<Arc<ReplicaRuntime>>,
    /// Balanced cold-prefix tie-break rotation cursor.
    pub rr_cursor: AtomicUsize,
}

/// Shared proxy control-plane runtime state.
#[derive(Debug)]
pub struct ProxyRuntime {
    /// Validated configuration.
    pub config: KvRouteConfig,
    /// Fast-tier model pools.
    pub pools: Vec<PoolRuntime>,
    /// Strong/frontier escalation backends.
    pub strong_backends: Vec<Arc<StrongRuntime>>,
    /// Online Primal-Dual SLA/budget controller.
    pub controller: PrimalDualController,
    /// Bounded LRU-cached JSON/Schema/Tool structural verifier.
    pub verifier: StructuralVerifier,
    /// Prometheus metrics registry.
    pub metrics: KvRouteMetrics,
    /// Shared keep-alive upstream HTTP client.
    pub client: PooledHttpClient,
    /// Hard global concurrency semaphore (`429 Retry-After` when exhausted).
    pub global_inflight: Arc<Semaphore>,
    /// Bounded non-blocking channel for asynchronous Radix index updates.
    radix_tx: mpsc::Sender<(usize, IndexUpdate)>,
}

/// Handle to a running `kvroute` proxy server; stops cleanly on `shutdown()` or `Drop`.
#[derive(Debug)]
pub struct ProxyServerHandle {
    /// Bound HTTP proxy address.
    pub listen_addr: SocketAddr,
    /// Bound dedicated Prometheus/health address (if configured separately).
    pub metrics_addr: Option<SocketAddr>,
    /// Shared runtime for inspection in tests and telemetry.
    pub runtime: Arc<ProxyRuntime>,
    shutdown_txs: Vec<oneshot::Sender<()>>,
}

impl ProxyServerHandle {
    /// Base URL (`http://<listen_addr>`).
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://{}", self.listen_addr)
    }

    /// Gracefully shut down the proxy and background workers.
    pub fn shutdown(mut self) {
        for tx in self.shutdown_txs.drain(..) {
            let _ = tx.send(());
        }
    }
}

impl Drop for ProxyServerHandle {
    fn drop(&mut self) {
        for tx in self.shutdown_txs.drain(..) {
            let _ = tx.send(());
        }
    }
}

/// Spawn the `kvroute` HTTP/SSE reverse proxy and background Radix/parity workers.
pub async fn spawn_proxy_server(config: KvRouteConfig) -> Result<ProxyServerHandle, ProxyError> {
    config.validate()?;
    let metrics = KvRouteMetrics::new()?;

    let mut pools = Vec::with_capacity(config.fast_pools.len());
    for pool_cfg in &config.fast_pools {
        let tokenizer = if let Some(ref path) = pool_cfg.tokenizer_path {
            PromptTokenizer::from_file(path, pool_cfg.chat_template, pool_cfg.kv_block_size)?
        } else {
            PromptTokenizer::deterministic_fallback(pool_cfg.chat_template, pool_cfg.kv_block_size)
        };
        let radix =
            ShardedRadixIndex::new(pool_cfg.kv_block_size, pool_cfg.radix_max_nodes_per_shard);
        let mut replicas = Vec::with_capacity(pool_cfg.replicas.len());
        for rep_cfg in &pool_cfg.replicas {
            let rt = ReplicaRuntime::new(rep_cfg.clone());
            radix.register_replica(rt.id.clone(), rep_cfg.kv_block_capacity);
            metrics
                .tokenizer_parity_ok
                .with_label_values(&[rt.id.as_str()])
                .set(1.0);
            replicas.push(rt);
        }
        pools.push(PoolRuntime {
            config: pool_cfg.clone(),
            tokenizer,
            radix,
            replicas,
            rr_cursor: AtomicUsize::new(0),
        });
    }

    let strong_backends: Vec<Arc<StrongRuntime>> = config
        .strong_backends
        .iter()
        .cloned()
        .map(StrongRuntime::new)
        .collect();

    let pd_params = PrimalDualParams {
        target_avg_cost_usd_per_req: config.controller.target_avg_cost_usd_per_req,
        target_ttft_sla_ms: config.controller.target_ttft_sla_ms,
        target_ttft_violation_rate: config.controller.target_ttft_violation_rate,
        direct_strong_enabled: config.controller.direct_strong_enabled,
        step_size_cost: config.controller.step_size_cost,
        step_size_sla: config.controller.step_size_sla,
        step_size_replica_load: config.controller.step_size_replica_load,
        lambda_cost_max: config.controller.lambda_cost_max,
        lambda_sla_max: config.controller.lambda_sla_max,
        mu_replica_max: config.controller.mu_replica_max,
        theta_min: config.controller.theta_min,
        theta_max: config.controller.theta_max,
        quality_gap_max: config.controller.quality_gap_max,
        quality_curve_exponent: config.controller.quality_curve_exponent,
        ..PrimalDualParams::default()
    };

    let (radix_tx, mut radix_rx) = mpsc::channel::<(usize, IndexUpdate)>(4096);
    let global_inflight = Arc::new(Semaphore::new(config.server.max_inflight_requests));

    let runtime = Arc::new(ProxyRuntime {
        config: config.clone(),
        pools,
        strong_backends,
        controller: PrimalDualController::new(pd_params),
        verifier: StructuralVerifier::new(),
        metrics,
        client: build_http_client(),
        global_inflight,
        radix_tx,
    });

    let mut shutdown_txs = Vec::new();

    // 1. Background batched Radix writer task (never blocks request path).
    let (radix_stop_tx, mut radix_stop_rx) = oneshot::channel::<()>();
    shutdown_txs.push(radix_stop_tx);
    let rt_radix = Arc::clone(&runtime);
    tokio::spawn(async move {
        let mut batch: Vec<(usize, IndexUpdate)> = Vec::with_capacity(64);
        let mut flush_interval = tokio::time::interval(Duration::from_millis(10));
        loop {
            tokio::select! {
                _ = &mut radix_stop_rx => break,
                item = radix_rx.recv() => {
                    let Some(upd) = item else { break };
                    batch.push(upd);
                    while batch.len() < 64 {
                        match radix_rx.try_recv() {
                            Ok(next) => batch.push(next),
                            Err(_) => break,
                        }
                    }
                    apply_radix_batch(&rt_radix, &mut batch);
                }
                _ = flush_interval.tick() => {
                    if !batch.is_empty() {
                        apply_radix_batch(&rt_radix, &mut batch);
                    }
                }
            }
        }
    });

    // 2. Background active `/tokenize` parity canary task.
    let (parity_stop_tx, mut parity_stop_rx) = oneshot::channel::<()>();
    shutdown_txs.push(parity_stop_tx);
    let rt_parity = Arc::clone(&runtime);
    tokio::spawn(async move {
        let cadence_secs = rt_parity
            .pools
            .iter()
            .map(|p| p.config.parity_check_interval_secs)
            .filter(|&s| s > 0)
            .min()
            .unwrap_or(60);
        let mut ticker = tokio::time::interval(Duration::from_secs(cadence_secs));
        loop {
            tokio::select! {
                _ = &mut parity_stop_rx => break,
                _ = ticker.tick() => {
                    for pool in &rt_parity.pools {
                        if pool.config.parity_check_interval_secs == 0 {
                            continue;
                        }
                        for rep in &pool.replicas {
                            let _ = check_replica_parity(
                                &rt_parity.client,
                                rep,
                                &pool.tokenizer,
                                &rt_parity.metrics,
                            ).await;
                        }
                    }
                }
            }
        }
    });

    // 3. Main OpenAI-compatible HTTP proxy listener.
    let listener = TcpListener::bind(&config.server.listen_addr).await?;
    let listen_addr = listener.local_addr()?;
    let (proxy_stop_tx, mut proxy_stop_rx) = oneshot::channel::<()>();
    shutdown_txs.push(proxy_stop_tx);
    let rt_proxy = Arc::clone(&runtime);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut proxy_stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _peer)) = accepted else { break };
                    let io = TokioIo::new(stream);
                    let rt_conn = Arc::clone(&rt_proxy);
                    tokio::spawn(async move {
                        let svc = service_fn(move |req| {
                            let rt = Arc::clone(&rt_conn);
                            async move { handle_ingress(req, rt).await }
                        });
                        let _ = http1::Builder::new().serve_connection(io, svc).await;
                    });
                }
            }
        }
    });

    // 4. Optional separate metrics/health listener if `metrics_addr` differs from `listen_addr`.
    let mut bound_metrics_addr = None;
    if !config.server.metrics_addr.is_empty()
        && config.server.metrics_addr != config.server.listen_addr
    {
        if let Ok(m_listener) = TcpListener::bind(&config.server.metrics_addr).await {
            if let Ok(m_addr) = m_listener.local_addr() {
                bound_metrics_addr = Some(m_addr);
                let (m_stop_tx, mut m_stop_rx) = oneshot::channel::<()>();
                shutdown_txs.push(m_stop_tx);
                let rt_m = Arc::clone(&runtime);
                tokio::spawn(async move {
                    loop {
                        tokio::select! {
                            _ = &mut m_stop_rx => break,
                            accepted = m_listener.accept() => {
                                let Ok((stream, _peer)) = accepted else { break };
                                let io = TokioIo::new(stream);
                                let rt_conn = Arc::clone(&rt_m);
                                tokio::spawn(async move {
                                    let svc = service_fn(move |req| {
                                        let rt = Arc::clone(&rt_conn);
                                        async move {
                                            Ok::<_, Infallible>(handle_metrics_or_health(&req, &rt))
                                        }
                                    });
                                    let _ = http1::Builder::new().serve_connection(io, svc).await;
                                });
                            }
                        }
                    }
                });
            }
        }
    }

    info!(
        listen = %listen_addr,
        metrics = ?bound_metrics_addr,
        pools = runtime.pools.len(),
        strong_backends = runtime.strong_backends.len(),
        "kvroute proxy listening"
    );

    Ok(ProxyServerHandle {
        listen_addr,
        metrics_addr: bound_metrics_addr,
        runtime,
        shutdown_txs,
    })
}

fn apply_radix_batch(rt: &ProxyRuntime, batch: &mut Vec<(usize, IndexUpdate)>) {
    for (pool_idx, upd) in batch.drain(..) {
        if let Some(pool) = rt.pools.get(pool_idx) {
            pool.radix.insert_blocks(&upd.replica_id, &upd.blocks);
            let stats = pool.radix.stats();
            #[allow(clippy::cast_precision_loss)]
            rt.metrics
                .radix_nodes
                .with_label_values(&[pool.config.id.as_str()])
                .set(stats.total_nodes as f64);
        }
    }
}

fn json_resp(status: StatusCode, body: &Value) -> Response<BoxBody> {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::new(Full::new(Bytes::from(bytes)).boxed());
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

fn handle_metrics_or_health(req: &Request<Incoming>, rt: &ProxyRuntime) -> Response<BoxBody> {
    let path = req.uri().path();
    match (req.method(), path) {
        (&Method::GET, "/healthz") => json_resp(StatusCode::OK, &json!({"status": "ok"})),
        (&Method::GET, "/readyz") => {
            let any_fast = rt.pools.iter().any(|p| {
                p.replicas
                    .iter()
                    .any(|r| r.is_eligible(p.config.strict_parity))
            });
            let any_strong = !rt.strong_backends.is_empty();
            if any_fast || any_strong {
                json_resp(StatusCode::OK, &json!({"ready": true}))
            } else {
                json_resp(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &json!({"ready": false, "reason": "no healthy fast replicas or strong backends"}),
                )
            }
        }
        (&Method::GET, "/metrics") => match rt.metrics.render_text() {
            Ok(text) => {
                let mut resp = Response::new(Full::new(Bytes::from(text)).boxed());
                *resp.status_mut() = StatusCode::OK;
                resp.headers_mut().insert(
                    hyper::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/plain; version=0.0.4"),
                );
                resp
            }
            Err(err) => {
                error!(error = %err, "failed rendering prometheus metrics");
                json_resp(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &json!({"error": "metrics render error"}),
                )
            }
        },
        _ => json_resp(StatusCode::NOT_FOUND, &json!({"error": "not found"})),
    }
}

async fn handle_ingress(
    req: Request<Incoming>,
    rt: Arc<ProxyRuntime>,
) -> Result<Response<BoxBody>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::GET && (path == "/healthz" || path == "/readyz" || path == "/metrics") {
        return Ok(handle_metrics_or_health(&req, &rt));
    }

    if method != Method::POST || (path != "/v1/chat/completions" && path != "/v1/completions") {
        return Ok(json_resp(
            StatusCode::NOT_FOUND,
            &json!({"error": format!("unsupported route {method} {path}")}),
        ));
    }

    // Hard global concurrency cap -> shed load immediately with 429 Retry-After.
    let Ok(_permit) = Arc::clone(&rt.global_inflight).try_acquire_owned() else {
        rt.metrics
            .requests_total
            .with_label_values(&["none", "none", "rejected", "429"])
            .inc();
        let mut resp = json_resp(
            StatusCode::TOO_MANY_REQUESTS,
            &json!({"error": {"message": "proxy max_inflight_requests exceeded", "type": "rate_limit_error"}}),
        );
        resp.headers_mut()
            .insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
        return Ok(resp);
    };

    let body_bytes = match req.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(err) => {
            return Ok(json_resp(
                StatusCode::BAD_REQUEST,
                &json!({"error": format!("failed reading request body: {err}")}),
            ));
        }
    };

    let parsed = match parse_openai_request(&path, &body_bytes) {
        Ok(p) => p,
        Err(err) => {
            return Ok(json_resp(StatusCode::BAD_REQUEST, &json!({"error": err})));
        }
    };

    Ok(route_and_execute(parsed, rt).await)
}

#[derive(Debug, Clone)]
struct DebugRouteInfo {
    tier: &'static str,
    replica: String,
    matched_tokens: u32,
    escalated: bool,
    escalation_reason: Option<EscalationReason>,
    stream_mode: &'static str,
    lambda_cost: f64,
    lambda_sla: f64,
    theta: f64,
}

fn attach_debug_headers(resp: &mut Response<BoxBody>, expose: bool, info: &DebugRouteInfo) {
    if !expose {
        return;
    }
    let headers = resp.headers_mut();
    let pairs = [
        ("x-kvroute-tier", info.tier.to_string()),
        ("x-kvroute-replica", info.replica.clone()),
        (
            "x-kvroute-prefix-matched-tokens",
            info.matched_tokens.to_string(),
        ),
        ("x-kvroute-escalated", info.escalated.to_string()),
        ("x-kvroute-stream-mode", info.stream_mode.to_string()),
        ("x-kvroute-lambda-cost", format!("{:.4}", info.lambda_cost)),
        ("x-kvroute-lambda-sla", format!("{:.4}", info.lambda_sla)),
        ("x-kvroute-theta", format!("{:.4}", info.theta)),
    ];
    for (k, v) in pairs {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            headers.insert(name, val);
        }
    }
    if let Some(reason) = info.escalation_reason {
        if let Ok(val) = HeaderValue::from_str(reason.as_str()) {
            headers.insert(HeaderName::from_static("x-kvroute-escalation-reason"), val);
        }
    }
}

fn select_pool_idx(rt: &ProxyRuntime, model: &str) -> usize {
    rt.pools
        .iter()
        .position(|p| p.config.model_aliases.iter().any(|a| a == model))
        .unwrap_or(0)
}

fn estimate_cost_usd(
    prompt_tokens: u32,
    output_tokens: u32,
    in_per_1m: f64,
    out_per_1m: f64,
) -> f64 {
    (f64::from(prompt_tokens) / 1_000_000.0) * in_per_1m
        + (f64::from(output_tokens) / 1_000_000.0) * out_per_1m
}

fn enqueue_radix_update(
    rt: &ProxyRuntime,
    pool_idx: usize,
    replica_id: ReplicaId,
    blocks: Vec<BlockHash>,
) {
    if blocks.is_empty() {
        return;
    }
    if rt
        .radix_tx
        .try_send((pool_idx, IndexUpdate { replica_id, blocks }))
        .is_err()
    {
        rt.metrics.radix_updates_dropped_total.inc();
    }
}

fn update_dual_metrics(rt: &ProxyRuntime) {
    let snap = rt.controller.snapshot();
    rt.metrics.dual_lambda_cost.set(snap.lambda_cost);
    rt.metrics.dual_lambda_sla.set(snap.lambda_sla);
    rt.metrics.escalation_threshold_theta.set(snap.last_theta);
    for (rid, mu) in &snap.mu_replicas {
        rt.metrics
            .dual_mu_replica
            .with_label_values(&[rid.as_str()])
            .set(*mu);
    }
}

#[allow(clippy::too_many_lines)]
async fn route_and_execute(
    parsed: ParsedOpenAiRequest,
    rt: Arc<ProxyRuntime>,
) -> Response<BoxBody> {
    let t_start = Instant::now();
    let pool_idx = select_pool_idx(&rt, &parsed.model);
    let pool = &rt.pools[pool_idx];

    // 1. Tokenize and hash prompt blocks for KV-cache prefix lookup.
    let (prompt_tokens, blocks) = if let Some(ref msgs) = parsed.messages {
        pool.tokenizer
            .encode_chat_blocks(msgs)
            .unwrap_or_else(|_| (0, Vec::new()))
    } else if let Some(ref txt) = parsed.raw_prompt {
        pool.tokenizer
            .encode_text_blocks(txt)
            .unwrap_or_else(|_| (0, Vec::new()))
    } else {
        (0, Vec::new())
    };

    rt.metrics
        .prompt_tokens_total
        .inc_by(f64::from(prompt_tokens));

    let prefix_hits = pool.radix.lookup_prefix_matches(&blocks);
    let start_rot = pool.rr_cursor.fetch_add(1, Ordering::Relaxed) % pool.replicas.len().max(1);

    // 2. Build eligible fast-tier candidates for Stage-1 Lagrangian scoring.
    let mut candidates = Vec::with_capacity(pool.replicas.len());
    for offset in 0..pool.replicas.len() {
        let rep = &pool.replicas[(start_rot + offset) % pool.replicas.len()];
        if !rep.is_eligible(pool.config.strict_parity) {
            continue;
        }
        let matched = prefix_hits
            .iter()
            .find(|(rid, _)| rid == &rep.id)
            .map_or(0, |(_, tc)| tc.0);
        candidates.push(FastReplicaCandidate {
            replica_id: rep.id.clone(),
            matched_tokens: TokenCount(matched),
            inflight_requests: rep.inflight_requests.load(Ordering::Relaxed),
            max_inflight: rep.config.max_inflight,
            inflight_prefill_tokens: rep.inflight_prefill_tokens.load(Ordering::Relaxed),
            uncached_ms_per_token: 0.095,
            cached_ms_per_token: 0.004,
            base_overhead_ms: 20.0,
        });
    }

    let est_out_tokens = 180_u32;
    let fast_est_cost = estimate_cost_usd(
        prompt_tokens,
        est_out_tokens,
        pool.config.cost_per_1m_input_tokens_usd,
        pool.config.cost_per_1m_output_tokens_usd,
    );
    let strong_backend = rt.strong_backends.first().cloned();
    let strong_cand = strong_backend.as_ref().map(|sb| StrongCandidate {
        backend_id: sb.id.clone(),
        estimated_ttft_ms: 420.0,
        estimated_cost_usd: Usd(estimate_cost_usd(
            prompt_tokens,
            est_out_tokens,
            sb.config.cost_per_1m_input_tokens_usd,
            sb.config.cost_per_1m_output_tokens_usd,
        )),
    });

    let stage1 = rt.controller.select_stage1(
        TokenCount(prompt_tokens),
        Usd(fast_est_cost),
        0.0,
        &candidates,
        strong_cand.as_ref(),
    );

    let routing_elapsed = t_start.elapsed();
    rt.metrics
        .routing_overhead_seconds
        .observe(routing_elapsed.as_secs_f64());

    let effective_mode = if parsed.stream {
        resolve_streaming_mode(&rt.config.cascade, &parsed.contract)
    } else {
        StreamingMode::FullBufferVerify
    };
    let mode_label = if parsed.stream {
        effective_mode.as_str()
    } else {
        "json"
    };
    let timeout = Duration::from_secs(rt.config.server.request_timeout_secs);

    // 3. Direct strong routing (either Stage 1 chose strong or zero healthy fast replicas).
    let (selected_rep, matched_tokens) = match stage1 {
        Some(Stage1Decision::Fast {
            replica_id,
            matched_tokens,
            ..
        }) => {
            if let Some(rep) = pool.replicas.iter().find(|r| r.id == replica_id) {
                (Arc::clone(rep), matched_tokens.0)
            } else {
                return execute_strong_fallback(
                    &parsed,
                    &rt,
                    strong_backend.as_deref(),
                    prompt_tokens,
                    mode_label,
                    t_start,
                    timeout,
                    None,
                )
                .await;
            }
        }
        Some(Stage1Decision::StrongDirect { .. }) | None => {
            return execute_strong_fallback(
                &parsed,
                &rt,
                strong_backend.as_deref(),
                prompt_tokens,
                mode_label,
                t_start,
                timeout,
                None,
            )
            .await;
        }
    };

    // Observe prefix match metrics.
    if prompt_tokens > 0 {
        rt.metrics
            .prefix_matched_tokens_total
            .inc_by(f64::from(matched_tokens));
        rt.metrics
            .prefix_hit_ratio
            .observe(f64::from(matched_tokens) / f64::from(prompt_tokens));
    }

    // 4. Send request to fast replica (with failover to backup fast replica or strong backend on 5xx/429/net error).
    let inject_lp = rt.config.cascade.enabled
        && (!parsed.stream || !matches!(effective_mode, StreamingMode::Passthrough));
    let fast_body = build_fast_payload(&parsed.raw_json, rt.config.cascade.top_logprobs, inject_lp);
    let strip_lp = inject_lp && !parsed.client_requested_logprobs;

    let mut attempt_order: Vec<Arc<ReplicaRuntime>> = vec![Arc::clone(&selected_rep)];
    for rep in &pool.replicas {
        if rep.id != selected_rep.id && rep.is_eligible(pool.config.strict_parity) {
            attempt_order.push(Arc::clone(rep));
        }
    }

    let mut fast_resp_and_rep: Option<(Response<Incoming>, Arc<ReplicaRuntime>)> = None;
    for rep in attempt_order {
        let miss_tokens = prompt_tokens.saturating_sub(if rep.id == selected_rep.id {
            matched_tokens
        } else {
            0
        });
        rep.inflight_requests.fetch_add(1, Ordering::Relaxed);
        rep.inflight_prefill_tokens
            .fetch_add(miss_tokens, Ordering::Relaxed);

        let res = send_upstream_post(
            &rt.client,
            &rep.config.base_url,
            &parsed.path,
            fast_body.clone(),
            None,
            timeout,
        )
        .await;

        rep.inflight_prefill_tokens
            .fetch_sub(miss_tokens, Ordering::Relaxed);

        match res {
            Ok(resp) if resp.status().is_success() => {
                rep.record_success();
                fast_resp_and_rep = Some((resp, rep));
                break;
            }
            Ok(resp) => {
                let code = resp.status();
                rep.inflight_requests.fetch_sub(1, Ordering::Relaxed);
                if code.is_server_error() || code == StatusCode::TOO_MANY_REQUESTS {
                    rep.record_failure();
                    warn!(replica = %rep.id, status = %code, "fast replica error, attempting failover");
                    continue;
                }
                // 4xx client error: propagate directly without tripping breaker.
                let body = resp
                    .into_body()
                    .collect()
                    .await
                    .map_or_else(|_| Bytes::new(), http_body_util::Collected::to_bytes);
                let mut out = Response::new(Full::new(body).boxed());
                *out.status_mut() = code;
                out.headers_mut().insert(
                    hyper::header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                return out;
            }
            Err(err) => {
                rep.inflight_requests.fetch_sub(1, Ordering::Relaxed);
                rep.record_failure();
                warn!(replica = %rep.id, error = %err, "fast replica transport failure, attempting failover");
            }
        }
    }

    let Some((fast_resp, active_rep)) = fast_resp_and_rep else {
        // Every fast replica failed -> escalate to strong backend if available!
        return execute_strong_fallback(
            &parsed,
            &rt,
            strong_backend.as_deref(),
            prompt_tokens,
            mode_label,
            t_start,
            timeout,
            Some(EscalationReason::UpstreamError),
        )
        .await;
    };

    // Schedule non-blocking Radix update for the replica serving this prompt.
    enqueue_radix_update(&rt, pool_idx, active_rep.id.clone(), blocks);

    let util_now = (active_rep.inflight_requests.load(Ordering::Relaxed) as f64)
        / (active_rep.config.max_inflight.max(1) as f64);

    // 5. Branch on non-streaming JSON vs. the 3 explicit SSE streaming modes.
    if !parsed.stream {
        return handle_fast_json_response(
            fast_resp,
            active_rep,
            &parsed,
            &rt,
            pool_idx,
            strong_backend.as_deref(),
            prompt_tokens,
            matched_tokens,
            strip_lp,
            util_now,
            t_start,
            timeout,
        )
        .await;
    }

    match effective_mode {
        StreamingMode::Passthrough => {
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            rt.metrics
                .ttft_seconds
                .with_label_values(&["fast", active_rep.id.as_str()])
                .observe(ttft_ms / 1000.0);
            rt.metrics
                .requests_total
                .with_label_values(&["fast", active_rep.id.as_str(), mode_label, "200"])
                .inc();
            rt.metrics
                .estimated_cost_usd_total
                .with_label_values(&["fast"])
                .inc_by(fast_est_cost);
            rt.controller.update_on_completion(
                Usd(fast_est_cost),
                Millis(ttft_ms),
                Some(&active_rep.id),
                Some(util_now),
            );
            update_dual_metrics(&rt);

            let snap = rt.controller.snapshot();
            let rep_done = Arc::clone(&active_rep);
            let mut resp = build_sse_response_from_parts(
                Vec::new(),
                Some(fast_resp.into_body()),
                SseFrameParser::default(),
                strip_lp,
                Some(Box::new(move || {
                    rep_done.inflight_requests.fetch_sub(1, Ordering::Relaxed);
                })),
            );
            attach_debug_headers(
                &mut resp,
                rt.config.server.expose_debug_headers,
                &DebugRouteInfo {
                    tier: "fast",
                    replica: active_rep.id.as_str().to_string(),
                    matched_tokens,
                    escalated: false,
                    escalation_reason: None,
                    stream_mode: mode_label,
                    lambda_cost: snap.lambda_cost,
                    lambda_sla: snap.lambda_sla,
                    theta: snap.last_theta,
                },
            );
            resp
        }
        StreamingMode::SpeculativeBuffer | StreamingMode::FullBufferVerify => {
            let is_full = matches!(effective_mode, StreamingMode::FullBufferVerify);
            let probe = buffer_sse_stream(
                fast_resp.into_body(),
                strip_lp,
                usize::from(rt.config.cascade.top_logprobs),
                if is_full {
                    None
                } else {
                    Some(rt.config.cascade.probe_max_tokens)
                },
                if is_full {
                    rt.config.cascade.full_buffer_max_bytes
                } else {
                    rt.config.cascade.probe_max_bytes
                },
                if is_full {
                    None
                } else {
                    Some(Duration::from_millis(rt.config.cascade.probe_max_ms))
                },
            )
            .await;

            let fast_elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let (should_escalate, reason) = evaluate_stage2(
                &rt,
                &parsed,
                &probe.extracted,
                is_full || probe.completed,
                prompt_tokens,
                strong_backend.as_deref(),
                fast_elapsed_ms,
            );

            if should_escalate && strong_backend.is_some() {
                // Drop fast remaining body immediately to cancel upstream generation cleanly!
                drop(probe.remaining_body);
                active_rep.inflight_requests.fetch_sub(1, Ordering::Relaxed);
                return execute_strong_fallback(
                    &parsed,
                    &rt,
                    strong_backend.as_deref(),
                    prompt_tokens,
                    mode_label,
                    t_start,
                    timeout,
                    reason,
                )
                .await;
            }

            // Accepted fast stream: replay buffered frames + continue tail!
            rt.metrics
                .ttft_seconds
                .with_label_values(&["fast", active_rep.id.as_str()])
                .observe(fast_elapsed_ms / 1000.0);
            rt.metrics
                .requests_total
                .with_label_values(&["fast", active_rep.id.as_str(), mode_label, "200"])
                .inc();
            rt.metrics
                .estimated_cost_usd_total
                .with_label_values(&["fast"])
                .inc_by(fast_est_cost);
            rt.controller.update_on_completion(
                Usd(fast_est_cost),
                Millis(fast_elapsed_ms),
                Some(&active_rep.id),
                Some(util_now),
            );
            update_dual_metrics(&rt);

            let snap = rt.controller.snapshot();
            let rep_done = Arc::clone(&active_rep);
            let mut resp = build_sse_response_from_parts(
                probe.frames,
                probe.remaining_body,
                probe.parser,
                strip_lp,
                Some(Box::new(move || {
                    rep_done.inflight_requests.fetch_sub(1, Ordering::Relaxed);
                })),
            );
            attach_debug_headers(
                &mut resp,
                rt.config.server.expose_debug_headers,
                &DebugRouteInfo {
                    tier: "fast",
                    replica: active_rep.id.as_str().to_string(),
                    matched_tokens,
                    escalated: false,
                    escalation_reason: None,
                    stream_mode: mode_label,
                    lambda_cost: snap.lambda_cost,
                    lambda_sla: snap.lambda_sla,
                    theta: snap.last_theta,
                },
            );
            resp
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_fast_json_response(
    fast_resp: Response<Incoming>,
    active_rep: Arc<ReplicaRuntime>,
    parsed: &ParsedOpenAiRequest,
    rt: &ProxyRuntime,
    pool_idx: usize,
    strong_backend: Option<&StrongRuntime>,
    prompt_tokens: u32,
    matched_tokens: u32,
    strip_lp: bool,
    util_now: f64,
    t_start: Instant,
    timeout: Duration,
) -> Response<BoxBody> {
    let body_bytes = match fast_resp.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(err) => {
            active_rep.inflight_requests.fetch_sub(1, Ordering::Relaxed);
            active_rep.record_failure();
            warn!(replica = %active_rep.id, error = %err, "failed reading fast JSON body");
            return execute_strong_fallback(
                parsed,
                rt,
                strong_backend,
                prompt_tokens,
                "json",
                t_start,
                timeout,
                Some(EscalationReason::UpstreamError),
            )
            .await;
        }
    };
    active_rep.inflight_requests.fetch_sub(1, Ordering::Relaxed);

    let fast_elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let Ok(mut val) = serde_json::from_slice::<Value>(&body_bytes) else {
        return execute_strong_fallback(
            parsed,
            rt,
            strong_backend,
            prompt_tokens,
            "json",
            t_start,
            timeout,
            Some(EscalationReason::JsonInvalid),
        )
        .await;
    };

    let extracted = extract_from_json_response(&val, usize::from(rt.config.cascade.top_logprobs));
    let (should_escalate, reason) = evaluate_stage2(
        rt,
        parsed,
        &extracted,
        true,
        prompt_tokens,
        strong_backend,
        fast_elapsed_ms,
    );

    if should_escalate && strong_backend.is_some() {
        return execute_strong_fallback(
            parsed,
            rt,
            strong_backend,
            prompt_tokens,
            "json",
            t_start,
            timeout,
            reason,
        )
        .await;
    }

    if strip_lp {
        strip_logprobs(&mut val);
    }

    let pool = &rt.pools[pool_idx];
    let realized_cost = estimate_cost_usd(
        extracted.prompt_tokens.unwrap_or(prompt_tokens),
        extracted.completion_tokens.unwrap_or(128),
        pool.config.cost_per_1m_input_tokens_usd,
        pool.config.cost_per_1m_output_tokens_usd,
    );
    rt.metrics
        .ttft_seconds
        .with_label_values(&["fast", active_rep.id.as_str()])
        .observe(fast_elapsed_ms / 1000.0);
    rt.metrics
        .requests_total
        .with_label_values(&["fast", active_rep.id.as_str(), "json", "200"])
        .inc();
    rt.metrics
        .estimated_cost_usd_total
        .with_label_values(&["fast"])
        .inc_by(realized_cost);
    rt.controller.update_on_completion(
        Usd(realized_cost),
        Millis(fast_elapsed_ms),
        Some(&active_rep.id),
        Some(util_now),
    );
    update_dual_metrics(rt);

    let snap = rt.controller.snapshot();
    let mut resp = json_resp(StatusCode::OK, &val);
    attach_debug_headers(
        &mut resp,
        rt.config.server.expose_debug_headers,
        &DebugRouteInfo {
            tier: "fast",
            replica: active_rep.id.as_str().to_string(),
            matched_tokens,
            escalated: false,
            escalation_reason: None,
            stream_mode: "json",
            lambda_cost: snap.lambda_cost,
            lambda_sla: snap.lambda_sla,
            theta: snap.last_theta,
        },
    );
    resp
}

fn evaluate_stage2(
    rt: &ProxyRuntime,
    parsed: &ParsedOpenAiRequest,
    extracted: &crate::openai::ExtractedCompletion,
    verify_full_structure: bool,
    prompt_tokens: u32,
    strong_backend: Option<&StrongRuntime>,
    fast_elapsed_ms: f64,
) -> (bool, Option<EscalationReason>) {
    if !rt.config.cascade.enabled {
        return (false, None);
    }

    let uncertainty = if extracted.saw_logprobs && !extracted.token_top_logprobs.is_empty() {
        compute_uncertainty(
            &extracted.token_top_logprobs,
            usize::from(rt.config.cascade.top_logprobs),
            rt.config.cascade.entropy_p90_weight,
        )
        .unwrap_or(0.0)
    } else {
        rt.metrics.missing_logprobs_total.inc();
        if rt.config.cascade.escalate_on_missing_logprobs {
            return (true, Some(EscalationReason::Entropy));
        }
        0.0
    };

    let (struct_valid, struct_reason) = if verify_full_structure {
        let res = rt.verifier.verify(
            Some(extracted.content.as_str()),
            &extracted.tool_calls,
            extracted.finish_reason.as_deref(),
            &parsed.contract,
        );
        (res.valid, res.failure_reason)
    } else {
        (true, None)
    };

    let strong_delta_cost = strong_backend.map_or(0.01, |sb| {
        estimate_cost_usd(
            prompt_tokens,
            180,
            sb.config.cost_per_1m_input_tokens_usd,
            sb.config.cost_per_1m_output_tokens_usd,
        )
    });

    let dec = rt.controller.decide_stage2(
        uncertainty,
        struct_valid,
        struct_reason,
        Usd(strong_delta_cost),
        fast_elapsed_ms,
        420.0,
    );
    (dec.escalate, dec.reason)
}

#[allow(clippy::too_many_arguments)]
async fn execute_strong_fallback(
    parsed: &ParsedOpenAiRequest,
    rt: &ProxyRuntime,
    strong_backend: Option<&StrongRuntime>,
    prompt_tokens: u32,
    mode_label: &'static str,
    t_start: Instant,
    timeout: Duration,
    escalation_reason: Option<EscalationReason>,
) -> Response<BoxBody> {
    let Some(sb) = strong_backend else {
        rt.metrics
            .requests_total
            .with_label_values(&["none", "none", mode_label, "503"])
            .inc();
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"error": {"message": "no healthy fast replicas or strong backends available"}}),
        );
    };

    if let Some(reason) = escalation_reason {
        rt.metrics
            .escalations_total
            .with_label_values(&[reason.as_str()])
            .inc();
    }

    sb.inflight_requests.fetch_add(1, Ordering::Relaxed);
    let body = build_strong_payload(&parsed.raw_json, &sb.config.model);
    let resp = match send_upstream_post(
        &rt.client,
        &sb.config.base_url,
        &parsed.path,
        body,
        sb.bearer_token.as_deref(),
        timeout,
    )
    .await
    {
        Ok(r) => r,
        Err(err) => {
            sb.inflight_requests.fetch_sub(1, Ordering::Relaxed);
            rt.metrics
                .requests_total
                .with_label_values(&["strong", sb.id.as_str(), mode_label, "502"])
                .inc();
            return json_resp(StatusCode::BAD_GATEWAY, &json!({"error": {"message": err}}));
        }
    };

    let status = resp.status();
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let strong_cost = estimate_cost_usd(
        prompt_tokens,
        180,
        sb.config.cost_per_1m_input_tokens_usd,
        sb.config.cost_per_1m_output_tokens_usd,
    );

    rt.metrics
        .ttft_seconds
        .with_label_values(&["strong", sb.id.as_str()])
        .observe(elapsed_ms / 1000.0);
    rt.metrics
        .requests_total
        .with_label_values(&["strong", sb.id.as_str(), mode_label, status.as_str()])
        .inc();
    rt.metrics
        .estimated_cost_usd_total
        .with_label_values(&["strong"])
        .inc_by(strong_cost);
    rt.controller
        .update_on_completion(Usd(strong_cost), Millis(elapsed_ms), None, None);
    update_dual_metrics(rt);

    let snap = rt.controller.snapshot();
    let info = DebugRouteInfo {
        tier: "strong",
        replica: sb.id.as_str().to_string(),
        matched_tokens: 0,
        escalated: escalation_reason.is_some(),
        escalation_reason,
        stream_mode: mode_label,
        lambda_cost: snap.lambda_cost,
        lambda_sla: snap.lambda_sla,
        theta: snap.last_theta,
    };

    if parsed.stream && status.is_success() {
        let sb_done = sb.inflight_requests.load(Ordering::Relaxed);
        let _ = sb_done;
        // Decrement immediately upon returning stream completion via weak/atomic guard.
        // Because `sb` is borrowed, decrement right after finishing streaming using a tiny wrapper.
        let (tx, rx) =
            tokio::sync::mpsc::channel::<Result<hyper::body::Frame<Bytes>, Infallible>>(32);
        let mut upstream_body = resp.into_body();
        tokio::spawn(async move {
            while let Some(Ok(frame)) = upstream_body.frame().await {
                if let Ok(data) = frame.into_data() {
                    if tx.send(Ok(hyper::body::Frame::data(data))).await.is_err() {
                        break;
                    }
                }
            }
        });
        sb.inflight_requests.fetch_sub(1, Ordering::Relaxed);
        let stream = MpscStream(rx);
        let mut out = Response::new(http_body_util::StreamBody::new(stream).boxed());
        *out.status_mut() = status;
        out.headers_mut().insert(
            hyper::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        attach_debug_headers(&mut out, rt.config.server.expose_debug_headers, &info);
        return out;
    }

    let bytes = resp
        .into_body()
        .collect()
        .await
        .map_or_else(|_| Bytes::new(), http_body_util::Collected::to_bytes);
    sb.inflight_requests.fetch_sub(1, Ordering::Relaxed);

    let mut out = Response::new(Full::new(bytes).boxed());
    *out.status_mut() = status;
    out.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    attach_debug_headers(&mut out, rt.config.server.expose_debug_headers, &info);
    // Keep passthrough helper referenced cleanly
    let _ = passthrough_sse_response;
    out
}

struct MpscStream<T>(tokio::sync::mpsc::Receiver<T>);

impl<T> futures_util::Stream for MpscStream<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

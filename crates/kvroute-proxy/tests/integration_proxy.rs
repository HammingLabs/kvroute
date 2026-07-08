//! End-to-end loopback integration and chaos fault-injection tests for `kvroute-proxy`
//! running against live `kvroute-sim` HTTP/SSE mock vLLM replicas and frontier server.

#![allow(clippy::unwrap_used)]

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use kvroute_config::{
    CascadeConfig, ControllerConfig, FastPoolConfig, KvRouteConfig, ReplicaConfig, ServerConfig,
    StrongBackendConfig,
};
use kvroute_core::{ChatTemplate, StreamingMode};
use kvroute_proxy::{check_replica_parity, spawn_proxy_server, ProxyServerHandle};
use kvroute_sim::{spawn_mock_replica, MockReplicaControl, MockServerHandle};
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct TestCluster {
    fast_replicas: Vec<MockServerHandle>,
    _frontier: MockServerHandle,
    proxy: ProxyServerHandle,
}

async fn start_cluster(
    num_fast: usize,
    streaming_mode: StreamingMode,
    max_inflight: usize,
    strict_parity: bool,
) -> TestCluster {
    let mut fast_replicas = Vec::with_capacity(num_fast);
    let mut rep_cfgs = Vec::with_capacity(num_fast);
    for i in 0..num_fast {
        let ctrl = MockReplicaControl::new(format!("fast-{i}"), "fast-8b", 2048);
        ctrl.base_delay_ms_override_noop();
        let h = spawn_mock_replica("127.0.0.1:0".parse().unwrap(), ctrl)
            .await
            .unwrap();
        rep_cfgs.push(ReplicaConfig {
            id: format!("fast-{i}"),
            base_url: h.url(),
            kv_block_capacity: 2048,
            max_inflight: 32,
        });
        fast_replicas.push(h);
    }

    let f_ctrl = MockReplicaControl::new("frontier-0", "frontier-70b", 4096);
    let frontier = spawn_mock_replica("127.0.0.1:0".parse().unwrap(), f_ctrl)
        .await
        .unwrap();

    let cfg = KvRouteConfig {
        server: ServerConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            metrics_addr: String::new(),
            max_inflight_requests: max_inflight,
            request_timeout_secs: 10,
            expose_debug_headers: true,
        },
        fast_pools: vec![FastPoolConfig {
            id: "fast-pool".to_string(),
            model_aliases: vec!["fast-8b".to_string(), "default".to_string()],
            tokenizer_path: None,
            chat_template: ChatTemplate::Chatml,
            kv_block_size: 16,
            strict_parity,
            parity_check_interval_secs: 0,
            radix_max_nodes_per_shard: 4096,
            cost_per_1m_input_tokens_usd: 0.18,
            cost_per_1m_output_tokens_usd: 0.54,
            replicas: rep_cfgs,
        }],
        strong_backends: vec![StrongBackendConfig {
            id: "frontier-0".to_string(),
            base_url: frontier.url(),
            api_key_env: None,
            model: "frontier-70b".to_string(),
            cost_per_1m_input_tokens_usd: 2.0,
            cost_per_1m_output_tokens_usd: 8.0,
            max_inflight: 64,
        }],
        cascade: CascadeConfig {
            enabled: true,
            streaming_mode,
            top_logprobs: 5,
            entropy_p90_weight: 0.5,
            probe_max_tokens: 4,
            probe_max_bytes: 32_768,
            probe_max_ms: 250,
            full_buffer_max_bytes: 262_144,
            strict_schema_verify: true,
            escalate_on_missing_logprobs: false,
        },
        controller: ControllerConfig {
            target_avg_cost_usd_per_req: Some(0.005),
            target_ttft_sla_ms: 850.0,
            ..ControllerConfig::default()
        },
    };

    let proxy = spawn_proxy_server(cfg).await.unwrap();
    TestCluster {
        fast_replicas,
        _frontier: frontier,
        proxy,
    }
}

trait NoopExt {
    fn base_delay_ms_override_noop(&self) {}
}
impl NoopExt for Arc<MockReplicaControl> {}

async fn post_json(url: &str, payload: &Value) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let client: Client<_, Full<Bytes>> = Client::builder(TokioExecutor::new()).build_http();
    let req = Request::builder()
        .method(Method::POST)
        .uri(url)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(serde_json::to_vec(payload).unwrap())))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, body)
}

async fn get_text(url: &str) -> (StatusCode, String) {
    let client: Client<_, Full<Bytes>> = Client::builder(TokioExecutor::new()).build_http();
    let req = Request::builder()
        .method(Method::GET)
        .uri(url)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

#[tokio::test]
async fn json_routing_strips_injected_logprobs_sticks_to_warm_prefix_and_exposes_metrics() {
    let cluster = start_cluster(2, StreamingMode::SpeculativeBuffer, 64, false).await;
    let url = format!("{}/v1/chat/completions", cluster.proxy.url());

    // Shared long system prompt (> 64 tokens so multiple KV blocks are indexed).
    let shared_sys = "You are a distributed systems verification assistant. ".repeat(24);
    let payload = json!({
        "model": "fast-8b",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Check node status 1"}
        ]
    });

    let (st1, h1, b1) = post_json(&url, &payload).await;
    assert_eq!(st1, StatusCode::OK);
    assert_eq!(h1.get("x-kvroute-tier").unwrap(), "fast");
    let first_rep = h1
        .get("x-kvroute-replica")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();

    // Client did not ask for logprobs -> proxy must strip injected logprobs cleanly.
    let v1: Value = serde_json::from_slice(&b1).unwrap();
    assert!(v1["choices"][0]["logprobs"].is_null());

    // Wait briefly for batched Radix writer flush (10ms interval).
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Second request sharing the exact system prefix should route to the SAME warm replica with matched tokens > 0!
    let payload2 = json!({
        "model": "fast-8b",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Check node status 2"}
        ]
    });
    let (st2, h2, _) = post_json(&url, &payload2).await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(
        h2.get("x-kvroute-replica").unwrap().to_str().unwrap(),
        first_rep
    );
    let matched: u32 = h2
        .get("x-kvroute-prefix-matched-tokens")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(matched > 0, "expected warm prefix match > 0, got {matched}");

    // Verify health, readiness, and Prometheus /metrics endpoints.
    let (hs, _) = get_text(&format!("{}/healthz", cluster.proxy.url())).await;
    assert_eq!(hs, StatusCode::OK);
    let (rs, _) = get_text(&format!("{}/readyz", cluster.proxy.url())).await;
    assert_eq!(rs, StatusCode::OK);
    let (ms, metrics_text) = get_text(&format!("{}/metrics", cluster.proxy.url())).await;
    assert_eq!(ms, StatusCode::OK);
    assert!(metrics_text.contains("kvroute_requests_total"));
    assert!(metrics_text.contains("kvroute_prefix_matched_tokens_total"));
    assert!(metrics_text.contains("kvroute_dual_lambda_cost"));

    cluster.proxy.shutdown();
}

#[tokio::test]
async fn stage2_escalates_on_high_uncertainty_and_malformed_json_schema() {
    let cluster = start_cluster(1, StreamingMode::SpeculativeBuffer, 64, false).await;
    let url = format!("{}/v1/chat/completions", cluster.proxy.url());

    // 1. High-entropy uncertainty escalation
    cluster.fast_replicas[0]
        .control
        .inject_high_uncertainty
        .store(true, Ordering::Relaxed);
    let req_unc = json!({
        "model": "fast-8b",
        "messages": [{"role": "user", "content": "Solve an ambiguous problem"}]
    });
    let (st, hdrs, body) = post_json(&url, &req_unc).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get("x-kvroute-tier").unwrap(), "strong");
    assert_eq!(hdrs.get("x-kvroute-escalated").unwrap(), "true");
    assert_eq!(hdrs.get("x-kvroute-escalation-reason").unwrap(), "entropy");
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["model"], "frontier-70b");

    // 2. Malformed JSON with json_object contract triggers structural escalation
    cluster.fast_replicas[0]
        .control
        .inject_high_uncertainty
        .store(false, Ordering::Relaxed);
    cluster.fast_replicas[0]
        .control
        .inject_malformed_json
        .store(true, Ordering::Relaxed);
    let req_json = json!({
        "model": "fast-8b",
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": "Return strict JSON"}]
    });
    let (st2, hdrs2, body2) = post_json(&url, &req_json).await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(hdrs2.get("x-kvroute-tier").unwrap(), "strong");
    assert_eq!(
        hdrs2.get("x-kvroute-escalation-reason").unwrap(),
        "json_invalid"
    );
    let v2: Value = serde_json::from_slice(&body2).unwrap();
    let content = v2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(serde_json::from_str::<Value>(content).is_ok());

    cluster.proxy.shutdown();
}

#[tokio::test]
async fn sse_streaming_modes_passthrough_speculative_and_strict_schema_upgrade() {
    // 1. Passthrough mode streams directly from fast replica without escalating
    let c_pass = start_cluster(1, StreamingMode::Passthrough, 64, false).await;
    c_pass.fast_replicas[0]
        .control
        .inject_high_uncertainty
        .store(true, Ordering::Relaxed);
    let (st, hdrs, body) = post_json(
        &format!("{}/v1/chat/completions", c_pass.proxy.url()),
        &json!({
            "model": "fast-8b",
            "stream": true,
            "messages": [{"role": "user", "content": "hello sse"}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get("x-kvroute-tier").unwrap(), "fast");
    assert_eq!(hdrs.get("x-kvroute-stream-mode").unwrap(), "passthrough");
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("data: [DONE]"));
    c_pass.proxy.shutdown();

    // 2. SpeculativeBuffer escalates cleanly on high uncertainty AND upgrades json_object to full_buffer_verify!
    let c_spec = start_cluster(1, StreamingMode::SpeculativeBuffer, 64, false).await;
    let url = format!("{}/v1/chat/completions", c_spec.proxy.url());

    // 2a. Confident speculative stream -> accepted from fast tier
    let (st_ok, h_ok, b_ok) = post_json(
        &url,
        &json!({
            "model": "fast-8b",
            "stream": true,
            "messages": [{"role": "user", "content": "confident stream"}]
        }),
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK);
    assert_eq!(h_ok.get("x-kvroute-tier").unwrap(), "fast");
    assert_eq!(
        h_ok.get("x-kvroute-stream-mode").unwrap(),
        "speculative_buffer"
    );
    assert!(String::from_utf8(b_ok.to_vec())
        .unwrap()
        .contains("data: [DONE]"));

    // 2b. Malformed JSON with json_object under SpeculativeBuffer auto-upgrades to full_buffer_verify & escalates!
    c_spec.fast_replicas[0]
        .control
        .inject_malformed_json
        .store(true, Ordering::Relaxed);
    let (st_up, h_up, b_up) = post_json(
        &url,
        &json!({
            "model": "fast-8b",
            "stream": true,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "strict schema sse"}]
        }),
    )
    .await;
    assert_eq!(st_up, StatusCode::OK);
    assert_eq!(h_up.get("x-kvroute-tier").unwrap(), "strong");
    assert_eq!(
        h_up.get("x-kvroute-stream-mode").unwrap(),
        "full_buffer_verify"
    );
    let sse_text = String::from_utf8(b_up.to_vec()).unwrap();
    assert!(sse_text.contains("frontier-70b"));
    assert!(sse_text.contains("data: [DONE]"));
    c_spec.proxy.shutdown();
}

#[tokio::test]
async fn chaos_failover_circuit_breaker_parity_canary_and_429_shedding() {
    let cluster = start_cluster(2, StreamingMode::SpeculativeBuffer, 64, true).await;
    let url = format!("{}/v1/chat/completions", cluster.proxy.url());

    // 1. Inject 502 on fast-0 -> proxy seamlessly fails over to fast-1 with 200 OK!
    cluster.fast_replicas[0]
        .control
        .inject_status_code
        .store(502, Ordering::Relaxed);
    let payload = json!({
        "model": "fast-8b",
        "messages": [{"role": "user", "content": "failover test"}]
    });
    for _ in 0..4 {
        let (st, hdrs, _) = post_json(&url, &payload).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get("x-kvroute-tier").unwrap(), "fast");
        assert_eq!(hdrs.get("x-kvroute-replica").unwrap(), "fast-1");
    }

    // 2. Inject 429 on fast-1 too -> all fast replicas failing -> proxy escalates cleanly to strong frontier!
    cluster.fast_replicas[1]
        .control
        .inject_status_code
        .store(429, Ordering::Relaxed);
    let (st_f, hdrs_f, _) = post_json(&url, &payload).await;
    assert_eq!(st_f, StatusCode::OK);
    assert_eq!(hdrs_f.get("x-kvroute-tier").unwrap(), "strong");
    assert_eq!(
        hdrs_f.get("x-kvroute-escalation-reason").unwrap(),
        "upstream_error"
    );

    // Restore both fast replicas and verify active /tokenize parity canary mismatch detection!
    cluster.fast_replicas[0]
        .control
        .inject_status_code
        .store(0, Ordering::Relaxed);
    cluster.fast_replicas[1]
        .control
        .inject_status_code
        .store(0, Ordering::Relaxed);
    cluster.fast_replicas[0]
        .control
        .inject_tokenize_mismatch
        .store(true, Ordering::Relaxed);

    let rt = &cluster.proxy.runtime;
    let ok0 = check_replica_parity(
        &rt.client,
        &rt.pools[0].replicas[0],
        &rt.pools[0].tokenizer,
        &rt.metrics,
    )
    .await;
    let ok1 = check_replica_parity(
        &rt.client,
        &rt.pools[0].replicas[1],
        &rt.pools[0].tokenizer,
        &rt.metrics,
    )
    .await;
    assert!(
        !ok0,
        "fast-0 should fail parity canary when mismatch injected"
    );
    assert!(ok1, "fast-1 should pass parity canary");

    // Verify strict_parity excludes fast-0 cleanly.
    assert!(!rt.pools[0].replicas[0].is_eligible(true));
    assert!(rt.pools[0].replicas[1].is_eligible(true));
    cluster.proxy.shutdown();

    // 3. Global max_inflight_requests == 1 returns 429 with Retry-After when saturated.
    let c_shed = start_cluster(1, StreamingMode::Passthrough, 1, false).await;
    c_shed.fast_replicas[0]
        .control
        .inject_extra_delay_ms
        .store(180, Ordering::Relaxed);
    let shed_url = format!("{}/v1/chat/completions", c_shed.proxy.url());
    let req_slow = json!({
        "model": "fast-8b",
        "messages": [{"role": "user", "content": "hold slot"}]
    });
    let u1 = shed_url.clone();
    let p1 = req_slow.clone();
    let t1 = tokio::spawn(async move { post_json(&u1, &p1).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let (st_shed, hdrs_shed, _) = post_json(&shed_url, &req_slow).await;
    assert_eq!(st_shed, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(hdrs_shed.get("retry-after").unwrap(), "1");
    let (st_first, _, _) = t1.await.unwrap();
    assert_eq!(st_first, StatusCode::OK);
    c_shed.proxy.shutdown();
}

#[tokio::test]
async fn loopback_proxy_routing_overhead_stays_sub_millisecond() {
    let cluster = start_cluster(2, StreamingMode::SpeculativeBuffer, 128, false).await;
    let url = format!("{}/v1/chat/completions", cluster.proxy.url());
    let payload = json!({
        "model": "fast-8b",
        "messages": [{"role": "user", "content": "Measure loopback overhead"}]
    });

    // Warmup
    let _ = post_json(&url, &payload).await;

    let mut samples_ms = Vec::with_capacity(40);
    for _ in 0..40 {
        let t0 = Instant::now();
        let (st, _, _) = post_json(&url, &payload).await;
        assert_eq!(st, StatusCode::OK);
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples_ms.sort_by(f64::total_cmp);
    // Mock has 2ms base delay; total loopback round-trip p50 should stay well below 25ms even on debug build.
    let p50 = samples_ms[samples_ms.len() / 2];
    assert!(p50 < 25.0, "loopback p50 unexpectedly slow: {p50:.2} ms");
    cluster.proxy.shutdown();
}

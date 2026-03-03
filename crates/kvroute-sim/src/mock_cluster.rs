//! Live loopback HTTP/1.1 + SSE mock vLLM and frontier server cluster.
//!
//! Used both by `kvroute sim --mode mock-cluster` for zero-GPU end-to-end testing
//! and by `kvroute-proxy` integration and chaos fault-injection tests.

use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use kvroute_core::{BlockHash, ChatMessage, ChatTemplate, PromptTokenizer};
use lru::LruCache;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

/// Runtime configuration and programmable fault controls for a mock replica server.
#[derive(Debug)]
pub struct MockReplicaControl {
    /// Human-readable replica name.
    pub name: String,
    /// Model identifier returned in `OpenAI` responses.
    pub model: String,
    /// Simulated uncached prefill delay per token (ms).
    pub uncached_ms_per_token: f64,
    /// Simulated cached prefill delay per token (ms).
    pub cached_ms_per_token: f64,
    /// Base response delay (ms).
    pub base_delay_ms: u64,
    /// Inter-token delay for SSE streaming chunks (ms).
    pub sse_chunk_delay_ms: u64,
    /// If non-zero, immediately return this HTTP error status code (e.g. 502, 429, 503).
    pub inject_status_code: AtomicU16,
    /// If true, emit malformed JSON content so the structural verifier triggers escalation.
    pub inject_malformed_json: AtomicBool,
    /// If true, emit flat high-entropy `top_logprobs` so Stage-2 uncertainty triggers escalation.
    pub inject_high_uncertainty: AtomicBool,
    /// If true, deliberately shift `/tokenize` token IDs to test active parity canary detection.
    pub inject_tokenize_mismatch: AtomicBool,
    /// Extra artificial delay added to every completion request (ms).
    pub inject_extra_delay_ms: AtomicU64,
    /// Total requests handled by this replica.
    pub total_requests: AtomicU64,
    /// Currently active requests on this replica.
    pub active_requests: AtomicU64,
    /// Exact HBM KV-cache LRU mirrored by this mock replica.
    hbm_lru: Mutex<LruCache<BlockHash, ()>>,
    /// Tokenizer matching `PromptTokenizer::deterministic_fallback`.
    tokenizer: PromptTokenizer,
}

impl MockReplicaControl {
    /// Create a new mock replica controller with default zero-fault behavior.
    #[must_use]
    pub fn new(name: impl Into<String>, model: impl Into<String>, hbm_blocks: usize) -> Arc<Self> {
        let cap = NonZeroUsize::new(hbm_blocks.max(1)).unwrap_or(NonZeroUsize::MIN);
        Arc::new(Self {
            name: name.into(),
            model: model.into(),
            uncached_ms_per_token: 0.0,
            cached_ms_per_token: 0.0,
            base_delay_ms: 2,
            sse_chunk_delay_ms: 1,
            inject_status_code: AtomicU16::new(0),
            inject_malformed_json: AtomicBool::new(false),
            inject_high_uncertainty: AtomicBool::new(false),
            inject_tokenize_mismatch: AtomicBool::new(false),
            inject_extra_delay_ms: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            hbm_lru: Mutex::new(LruCache::new(cap)),
            tokenizer: PromptTokenizer::deterministic_fallback(ChatTemplate::Chatml, 16),
        })
    }

    /// Update the HBM LRU cache for a sequence of prompt blocks and return `(matched_blocks, total_blocks)`.
    fn touch_kv_cache(&self, blocks: &[BlockHash]) -> (usize, usize) {
        let mut lru = self.hbm_lru.lock();
        let mut matched = 0_usize;
        for blk in blocks {
            if lru.contains(blk) {
                matched += 1;
            } else {
                break;
            }
        }
        for &blk in blocks {
            lru.put(blk, ());
        }
        (matched, blocks.len())
    }
}

/// Running loopback mock server handle; stops cleanly on `shutdown()` or `Drop`.
#[derive(Debug)]
pub struct MockServerHandle {
    /// Bound local socket address (`127.0.0.1:<port>`).
    pub addr: SocketAddr,
    /// Shared control and fault-injection handle.
    pub control: Arc<MockReplicaControl>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl MockServerHandle {
    /// Base URL (`http://127.0.0.1:<port>`).
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Gracefully stop the mock server accept loop.
    pub fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for MockServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

/// Spawn a live loopback mock vLLM / frontier HTTP server on `bind_addr` (e.g. `127.0.0.1:0`).
///
/// # Errors
/// Returns an error if binding the TCP listener fails.
pub async fn spawn_mock_replica(
    bind_addr: SocketAddr,
    control: Arc<MockReplicaControl>,
) -> std::io::Result<MockServerHandle> {
    let listener = TcpListener::bind(bind_addr).await?;
    let addr = listener.local_addr()?;
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let ctrl_loop = Arc::clone(&control);

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _peer)) = accepted else { break };
                    let io = TokioIo::new(stream);
                    let ctrl_conn = Arc::clone(&ctrl_loop);
                    tokio::spawn(async move {
                        let svc = service_fn(move |req| {
                            let c = Arc::clone(&ctrl_conn);
                            async move { handle_request(req, c).await }
                        });
                        let _ = http1::Builder::new().serve_connection(io, svc).await;
                    });
                }
            }
        }
    });

    Ok(MockServerHandle {
        addr,
        control,
        shutdown_tx: Some(shutdown_tx),
    })
}

type BoxBody = http_body_util::combinators::BoxBody<Bytes, Infallible>;

fn json_response(status: StatusCode, body: &Value) -> Response<BoxBody> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::new(Full::new(Bytes::from(payload)).boxed());
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("application/json"),
    );
    resp
}

async fn handle_request(
    req: Request<Incoming>,
    ctrl: Arc<MockReplicaControl>,
) -> Result<Response<BoxBody>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::GET && (path == "/health" || path == "/healthz") {
        let code = ctrl.inject_status_code.load(Ordering::Relaxed);
        if code == 503 || code == 502 {
            return Ok(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                &json!({"status": "unhealthy"}),
            ));
        }
        return Ok(json_response(StatusCode::OK, &json!({"status": "ok"})));
    }

    let body_bytes = match req.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(_) => {
            return Ok(json_response(
                StatusCode::BAD_REQUEST,
                &json!({"error": "failed reading request body"}),
            ));
        }
    };

    let payload: Value = serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}));

    if method == Method::POST && path == "/tokenize" {
        return Ok(handle_tokenize(&payload, &ctrl));
    }

    if method == Method::POST && (path == "/v1/chat/completions" || path == "/v1/completions") {
        return Ok(handle_completion(&path, &payload, ctrl).await);
    }

    Ok(json_response(
        StatusCode::NOT_FOUND,
        &json!({"error": format!("unknown route {method} {path}")}),
    ))
}

fn handle_tokenize(payload: &Value, ctrl: &MockReplicaControl) -> Response<BoxBody> {
    let prompt = payload
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut tokens = ctrl.tokenizer.encode(prompt).unwrap_or_default();
    if ctrl.inject_tokenize_mismatch.load(Ordering::Relaxed) {
        if let Some(first) = tokens.first_mut() {
            *first = first.wrapping_add(777);
        } else {
            tokens.push(777);
        }
    }
    json_response(
        StatusCode::OK,
        &json!({
            "count": tokens.len(),
            "tokens": tokens
        }),
    )
}

async fn handle_completion(
    path: &str,
    payload: &Value,
    ctrl: Arc<MockReplicaControl>,
) -> Response<BoxBody> {
    ctrl.total_requests.fetch_add(1, Ordering::Relaxed);
    ctrl.active_requests.fetch_add(1, Ordering::Relaxed);

    let injected = ctrl.inject_status_code.load(Ordering::Relaxed);
    if injected != 0 {
        ctrl.active_requests.fetch_sub(1, Ordering::Relaxed);
        let status = StatusCode::from_u16(injected).unwrap_or(StatusCode::BAD_GATEWAY);
        return json_response(
            status,
            &json!({"error": {"message": format!("injected mock error {injected}"), "type": "mock_fault"}}),
        );
    }

    // Tokenize prompt to compute realistic HBM KV prefix cache hit/miss delay.
    let (prompt_len, blocks) = extract_prompt_blocks(payload, &ctrl.tokenizer);
    let (matched_blocks, total_blocks) = ctrl.touch_kv_cache(&blocks);
    let uncached_tokens = total_blocks.saturating_sub(matched_blocks) * 16;
    let cached_tokens = matched_blocks * 16;

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let prefill_delay_ms = ((uncached_tokens as f64) * ctrl.uncached_ms_per_token
        + (cached_tokens as f64) * ctrl.cached_ms_per_token)
        .round() as u64;
    let total_delay_ms =
        ctrl.base_delay_ms + prefill_delay_ms + ctrl.inject_extra_delay_ms.load(Ordering::Relaxed);
    if total_delay_ms > 0 {
        tokio::time::sleep(Duration::from_millis(total_delay_ms)).await;
    }

    let wants_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let wants_logprobs = payload
        .get("logprobs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let malformed = ctrl.inject_malformed_json.load(Ordering::Relaxed);
    let high_unc = ctrl.inject_high_uncertainty.load(Ordering::Relaxed);

    let content_tokens: Vec<&'static str> = if malformed {
        vec!["{\"status\":", " \"ok\",", " \"broken\": "]
    } else {
        vec!["{\"status\":", "\"ok\",", "\"replica\":", "\"ready\"}"]
    };

    let top_logprobs_json = if high_unc {
        // Near-uniform 5-way distribution -> high normalized entropy (~0.98).
        json!([
            {"token": "a", "logprob": -1.60},
            {"token": "b", "logprob": -1.61},
            {"token": "c", "logprob": -1.62},
            {"token": "d", "logprob": -1.63},
            {"token": "e", "logprob": -1.64}
        ])
    } else {
        // Peaked confident distribution -> low normalized entropy (~0.06).
        json!([
            {"token": "a", "logprob": -0.02},
            {"token": "b", "logprob": -5.20},
            {"token": "c", "logprob": -6.10},
            {"token": "d", "logprob": -6.80},
            {"token": "e", "logprob": -7.50}
        ])
    };

    let is_chat = path == "/v1/chat/completions";
    let model = ctrl.model.clone();
    let comp_len = u32::try_from(content_tokens.len()).unwrap_or(0);

    if !wants_stream {
        ctrl.active_requests.fetch_sub(1, Ordering::Relaxed);
        let full_text: String = content_tokens.iter().copied().collect();
        let logprobs_field = if wants_logprobs {
            let entries: Vec<Value> = content_tokens
                .iter()
                .map(|tok| {
                    json!({
                        "token": tok,
                        "logprob": if high_unc { -1.60 } else { -0.02 },
                        "top_logprobs": top_logprobs_json
                    })
                })
                .collect();
            json!({ "content": entries })
        } else {
            Value::Null
        };

        let choice = if is_chat {
            json!({
                "index": 0,
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": "stop",
                "logprobs": logprobs_field
            })
        } else {
            json!({
                "index": 0,
                "text": full_text,
                "finish_reason": "stop",
                "logprobs": logprobs_field
            })
        };

        return json_response(
            StatusCode::OK,
            &json!({
                "id": format!("chatcmpl-mock-{}", ctrl.name),
                "object": if is_chat { "chat.completion" } else { "text_completion" },
                "created": 1_760_000_000_u64,
                "model": model,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_len,
                    "total_tokens": prompt_len + comp_len
                }
            }),
        );
    }

    // Streaming SSE response.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Frame<Bytes>, Infallible>>(16);
    let ctrl_stream = Arc::clone(&ctrl);
    let chunk_delay = ctrl.sse_chunk_delay_ms;

    tokio::spawn(async move {
        for (idx, tok) in content_tokens.iter().enumerate() {
            if chunk_delay > 0 {
                tokio::time::sleep(Duration::from_millis(chunk_delay)).await;
            }
            let logprobs_field = if wants_logprobs {
                json!({
                    "content": [{
                        "token": tok,
                        "logprob": if high_unc { -1.60 } else { -0.02 },
                        "top_logprobs": top_logprobs_json
                    }]
                })
            } else {
                Value::Null
            };

            let finish = if idx + 1 == content_tokens.len() {
                json!("stop")
            } else {
                Value::Null
            };

            let choice = if is_chat {
                json!({
                    "index": 0,
                    "delta": {"role": "assistant", "content": tok},
                    "finish_reason": finish,
                    "logprobs": logprobs_field
                })
            } else {
                json!({
                    "index": 0,
                    "text": tok,
                    "finish_reason": finish,
                    "logprobs": logprobs_field
                })
            };

            let chunk = json!({
                "id": format!("chatcmpl-mock-{}", ctrl_stream.name),
                "object": if is_chat { "chat.completion.chunk" } else { "text_completion" },
                "created": 1_760_000_000_u64,
                "model": model,
                "choices": [choice]
            });

            let line = format!("data: {chunk}\n\n");
            if tx.send(Ok(Frame::data(Bytes::from(line)))).await.is_err() {
                break;
            }
        }
        let _ = tx
            .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))))
            .await;
        ctrl_stream.active_requests.fetch_sub(1, Ordering::Relaxed);
    });

    let stream = ReceiverStream(rx);
    let mut resp = Response::new(StreamBody::new(stream).boxed());
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut().insert(
        hyper::header::CACHE_CONTROL,
        hyper::header::HeaderValue::from_static("no-cache"),
    );
    resp
}

struct ReceiverStream<T>(tokio::sync::mpsc::Receiver<T>);

impl<T> futures_util::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

fn extract_prompt_blocks(payload: &Value, tokenizer: &PromptTokenizer) -> (u32, Vec<BlockHash>) {
    if let Some(arr) = payload.get("messages").and_then(Value::as_array) {
        let msgs: Vec<ChatMessage> = arr
            .iter()
            .filter_map(|m| {
                let role = m.get("role")?.as_str()?.to_string();
                let content = m
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                Some(ChatMessage { role, content })
            })
            .collect();
        return tokenizer
            .encode_chat_blocks(&msgs)
            .unwrap_or_else(|_| (0, Vec::new()));
    }
    if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
        return tokenizer
            .encode_text_blocks(prompt)
            .unwrap_or_else(|_| (0, Vec::new()));
    }
    (0, Vec::new())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use hyper_util::client::legacy::Client;
    use hyper_util::rt::TokioExecutor;

    #[tokio::test]
    async fn mock_replica_serves_json_sse_and_tokenize() {
        let ctrl = MockReplicaControl::new("mock-0", "fast-8b", 1024);
        let handle = spawn_mock_replica("127.0.0.1:0".parse().unwrap(), Arc::clone(&ctrl))
            .await
            .unwrap();

        let client: Client<_, Full<Bytes>> = Client::builder(TokioExecutor::new()).build_http();

        // 1. /tokenize parity check
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("{}/tokenize", handle.url()))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(r#"{"prompt":"hello world"}"#)))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["count"].as_u64().unwrap() > 0);

        // 2. Non-streaming chat completion with logprobs
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("{}/v1/chat/completions", handle.url()))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(
                r#"{"model":"fast-8b","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":5}"#,
            )))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["choices"][0]["logprobs"]["content"].is_array());

        // 3. Streaming SSE completion
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("{}/v1/chat/completions", handle.url()))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(
                r#"{"model":"fast-8b","messages":[{"role":"user","content":"hi"}],"stream":true,"logprobs":true}"#,
            )))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("data: [DONE]"));
        assert_eq!(ctrl.total_requests.load(Ordering::Relaxed), 2);

        handle.shutdown();
    }
}

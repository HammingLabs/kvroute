//! Explicit SSE streaming pipelines (`passthrough`, `speculative_buffer`, `full_buffer_verify`).

use crate::openai::{
    format_sse_chunk, merge_sse_chunk, strip_logprobs, ExtractedCompletion, ParsedOpenAiRequest,
    SseEvent, SseFrameParser,
};
use bytes::Bytes;
use http_body_util::{BodyExt, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::{Response, StatusCode};
use kvroute_config::CascadeConfig;
use kvroute_core::{StreamingMode, StructuralContract};
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

/// Boxed streaming response body type.
pub type BoxBody = http_body_util::combinators::BoxBody<Bytes, Infallible>;

/// Effective SSE mode after applying `strict_schema_verify` auto-upgrade.
#[must_use]
pub fn resolve_streaming_mode(
    cascade: &CascadeConfig,
    contract: &StructuralContract,
) -> StreamingMode {
    if cascade.strict_schema_verify && !matches!(contract, StructuralContract::None) {
        return StreamingMode::FullBufferVerify;
    }
    cascade.streaming_mode
}

/// Result of buffering either a speculative prefix probe or a full SSE stream from a fast replica.
#[derive(Debug)]
pub struct BufferedSseProbe {
    /// Formatted SSE frames (`data: ...\n\n`) ready to replay to the client if accepted.
    pub frames: Vec<Bytes>,
    /// Accumulated text, tool calls, entropies, and finish reason observed during buffering.
    pub extracted: ExtractedCompletion,
    /// True if the upstream stream already reached `data: [DONE]` or EOF during buffering.
    pub completed: bool,
    /// Remaining live upstream body if the stream has not finished yet (for `speculative_buffer`).
    pub remaining_body: Option<Incoming>,
    /// Remaining buffered parser state.
    pub parser: SseFrameParser,
}

/// Read an upstream SSE `Incoming` body up to configured token/byte/time probe caps (or EOF for full buffer).
pub async fn buffer_sse_stream(
    mut body: Incoming,
    strip_lp: bool,
    top_k: usize,
    max_tokens: Option<usize>,
    max_bytes: usize,
    max_duration: Option<Duration>,
) -> BufferedSseProbe {
    let mut parser = SseFrameParser::default();
    let mut frames = Vec::new();
    let mut extracted = ExtractedCompletion::default();
    let mut total_bytes = 0_usize;
    let mut observed_chunks = 0_usize;
    let started = Instant::now();
    let mut completed = false;

    loop {
        if let Some(limit) = max_tokens {
            if observed_chunks >= limit {
                break;
            }
        }
        if total_bytes >= max_bytes {
            break;
        }
        if let Some(dur) = max_duration {
            if started.elapsed() >= dur {
                break;
            }
        }

        let next_frame = if let Some(dur) = max_duration {
            let rem = dur.saturating_sub(started.elapsed());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, body.frame()).await {
                Ok(frame_opt) => frame_opt,
                Err(_) => break,
            }
        } else {
            body.frame().await
        };

        let Some(frame_res) = next_frame else {
            completed = true;
            break;
        };
        let Ok(frame) = frame_res else {
            completed = true;
            break;
        };
        let Ok(data) = frame.into_data() else {
            continue;
        };

        let events = parser.push(&data);
        for ev in events {
            match ev {
                SseEvent::Done => {
                    frames.push(Bytes::from_static(b"data: [DONE]\n\n"));
                    completed = true;
                }
                SseEvent::Data { json, raw } => {
                    observed_chunks += 1;
                    let out_bytes = if let Some(mut v) = json {
                        merge_sse_chunk(&v, top_k, &mut extracted);
                        if strip_lp {
                            strip_logprobs(&mut v);
                            Bytes::from(format_sse_chunk(&v))
                        } else {
                            Bytes::from(raw)
                        }
                    } else {
                        Bytes::from(raw)
                    };
                    total_bytes += out_bytes.len();
                    frames.push(out_bytes);
                }
            }
        }
        if completed {
            break;
        }
    }

    BufferedSseProbe {
        frames,
        extracted,
        completed,
        remaining_body: if completed { None } else { Some(body) },
        parser,
    }
}

/// Build an SSE `Response` that replays buffered frames and then streams any remaining upstream body.
pub fn build_sse_response_from_parts(
    buffered: Vec<Bytes>,
    remaining_body: Option<Incoming>,
    mut parser: SseFrameParser,
    strip_lp: bool,
    on_complete: Option<Box<dyn FnOnce() + Send>>,
) -> Response<BoxBody> {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Frame<Bytes>, Infallible>>(32);

    tokio::spawn(async move {
        let mut saw_done = false;
        for chunk in buffered {
            if chunk.as_ref() == b"data: [DONE]\n\n" {
                saw_done = true;
            }
            if tx.send(Ok(Frame::data(chunk))).await.is_err() {
                if let Some(cb) = on_complete {
                    cb();
                }
                return;
            }
        }

        if let Some(mut body) = remaining_body {
            while let Some(Ok(frame)) = body.frame().await {
                if let Ok(data) = frame.into_data() {
                    if strip_lp {
                        for ev in parser.push(&data) {
                            match ev {
                                SseEvent::Done => {
                                    let _ = tx
                                        .send(Ok(Frame::data(Bytes::from_static(
                                            b"data: [DONE]\n\n",
                                        ))))
                                        .await;
                                }
                                SseEvent::Data { json, raw } => {
                                    let bytes = if let Some(mut v) = json {
                                        strip_logprobs(&mut v);
                                        Bytes::from(format_sse_chunk(&v))
                                    } else {
                                        Bytes::from(raw)
                                    };
                                    if tx.send(Ok(Frame::data(bytes))).await.is_err() {
                                        if let Some(cb) = on_complete {
                                            cb();
                                        }
                                        return;
                                    }
                                }
                            }
                        }
                    } else if tx.send(Ok(Frame::data(data))).await.is_err() {
                        if let Some(cb) = on_complete {
                            cb();
                        }
                        return;
                    }
                }
            }
        } else if !saw_done {
            let _ = tx
                .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))))
                .await;
        }

        if let Some(cb) = on_complete {
            cb();
        }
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

/// Stream an upstream strong-backend SSE body directly to the client.
pub fn passthrough_sse_response(
    body: Incoming,
    on_complete: Option<Box<dyn FnOnce() + Send>>,
) -> Response<BoxBody> {
    build_sse_response_from_parts(
        Vec::new(),
        Some(body),
        SseFrameParser::default(),
        false,
        on_complete,
    )
}

/// Quick check whether a request's contract forces strict schema verification.
#[must_use]
pub fn has_strict_contract(req: &ParsedOpenAiRequest) -> bool {
    !matches!(req.contract, StructuralContract::None)
}

struct ReceiverStream<T>(tokio::sync::mpsc::Receiver<T>);

impl<T> futures_util::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

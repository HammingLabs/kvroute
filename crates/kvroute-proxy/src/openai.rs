//! `OpenAI`-compatible JSON & SSE parsing, logprobs injection/stripping, and contract extraction.

use kvroute_core::{ChatMessage, EmittedToolCall, StructuralContract, ToolContract};
use serde_json::{json, Value};

/// Parsed fields from an incoming `/v1/chat/completions` or `/v1/completions` request.
#[derive(Debug, Clone)]
pub struct ParsedOpenAiRequest {
    /// Endpoint path (`/v1/chat/completions` or `/v1/completions`).
    pub path: String,
    /// Requested model alias.
    pub model: String,
    /// Whether client requested SSE streaming (`"stream": true`).
    pub stream: bool,
    /// Whether client explicitly requested `logprobs: true`.
    pub client_requested_logprobs: bool,
    /// Chat messages (for `/v1/chat/completions`).
    pub messages: Option<Vec<ChatMessage>>,
    /// Raw prompt text (for `/v1/completions`).
    pub raw_prompt: Option<String>,
    /// Structural output contract extracted from `response_format` or `tools`.
    pub contract: StructuralContract,
    /// Original parsed JSON request payload.
    pub raw_json: Value,
}

/// Extracted completion outputs used by Stage-2 uncertainty and structural verification.
#[derive(Debug, Default, Clone)]
pub struct ExtractedCompletion {
    /// Concatenated assistant text content.
    pub content: String,
    /// Emitted function/tool calls (if any).
    pub tool_calls: Vec<EmittedToolCall>,
    /// Finish reason (`stop`, `length`, `tool_calls`, etc.).
    pub finish_reason: Option<String>,
    /// Per-token top-`K` natural log-probabilities for Stage-2 uncertainty estimation.
    pub token_top_logprobs: Vec<Vec<f64>>,
    /// Whether any `logprobs` entries were present in the upstream response.
    pub saw_logprobs: bool,
    /// Prompt tokens reported by upstream usage (if present).
    pub prompt_tokens: Option<u32>,
    /// Completion tokens reported by upstream usage (if present).
    pub completion_tokens: Option<u32>,
}

/// Parse an incoming `OpenAI` completions JSON payload.
pub fn parse_openai_request(path: &str, body: &[u8]) -> Result<ParsedOpenAiRequest, String> {
    let raw_json: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON request body: {e}"))?;
    let obj = raw_json
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_string())?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_string();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let client_requested_logprobs = obj
        .get("logprobs")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let messages = obj.get("messages").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(|m| {
                let role = m.get("role")?.as_str()?.to_string();
                let content = extract_message_content(m.get("content"));
                Some(ChatMessage { role, content })
            })
            .collect()
    });

    let raw_prompt = obj
        .get("prompt")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let contract = extract_structural_contract(obj);

    Ok(ParsedOpenAiRequest {
        path: path.to_string(),
        model,
        stream,
        client_requested_logprobs,
        messages,
        raw_prompt,
        contract,
        raw_json,
    })
}

fn extract_message_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn extract_structural_contract(obj: &serde_json::Map<String, Value>) -> StructuralContract {
    // 1. Check `response_format` (`json_schema` or `json_object`)
    if let Some(rf) = obj.get("response_format").and_then(Value::as_object) {
        if let Some(kind) = rf.get("type").and_then(Value::as_str) {
            if kind == "json_schema" {
                if let Some(schema) = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .cloned()
                {
                    return StructuralContract::JsonSchema(schema);
                }
                return StructuralContract::JsonObject;
            }
            if kind == "json_object" {
                return StructuralContract::JsonObject;
            }
        }
    }

    // 2. Check `tools` definitions
    if let Some(tools_arr) = obj.get("tools").and_then(Value::as_array) {
        let mut schemas = Vec::new();
        for t in tools_arr {
            if let Some(func) = t.get("function").and_then(Value::as_object) {
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    schemas.push(ToolContract {
                        name: name.to_string(),
                        parameters_schema: func.get("parameters").cloned(),
                    });
                }
            }
        }
        if !schemas.is_empty() {
            return StructuralContract::Tools(schemas);
        }
    }

    StructuralContract::None
}

/// Clone request JSON and inject `logprobs: true` + `top_logprobs: k` for fast-tier probing.
#[must_use]
pub fn build_fast_payload(orig: &Value, top_logprobs: u8, inject_logprobs: bool) -> Vec<u8> {
    let mut cloned = orig.clone();
    if inject_logprobs {
        if let Some(obj) = cloned.as_object_mut() {
            obj.insert("logprobs".to_string(), Value::Bool(true));
            obj.insert("top_logprobs".to_string(), json!(top_logprobs));
        }
    }
    serde_json::to_vec(&cloned).unwrap_or_else(|_| b"{}".to_vec())
}

/// Clone original client request JSON and swap `model` to the strong backend's configured model.
#[must_use]
pub fn build_strong_payload(orig: &Value, strong_model: &str) -> Vec<u8> {
    let mut cloned = orig.clone();
    if let Some(obj) = cloned.as_object_mut() {
        obj.insert("model".to_string(), Value::String(strong_model.to_string()));
    }
    serde_json::to_vec(&cloned).unwrap_or_else(|_| b"{}".to_vec())
}

/// Strip injected `logprobs` fields from a non-streaming or streaming JSON object if the client
/// did not request logprobs.
pub fn strip_logprobs(val: &mut Value) {
    if let Some(choices) = val.get_mut("choices").and_then(Value::as_array_mut) {
        for ch in choices {
            if let Some(obj) = ch.as_object_mut() {
                obj.insert("logprobs".to_string(), Value::Null);
            }
        }
    }
}

/// Extract text, tool calls, finish reason, usage, and per-token entropies from a full JSON response.
#[must_use]
pub fn extract_from_json_response(val: &Value, top_k: usize) -> ExtractedCompletion {
    let mut out = ExtractedCompletion::default();

    if let Some(usage) = val.get("usage") {
        out.prompt_tokens = usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok());
        out.completion_tokens = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok());
    }

    let Some(choice) = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    else {
        return out;
    };

    out.finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    if let Some(msg) = choice.get("message") {
        if let Some(c) = msg.get("content").and_then(Value::as_str) {
            out.content.push_str(c);
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        let args = func
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}")
                            .to_string();
                        out.tool_calls.push(EmittedToolCall {
                            name: name.to_string(),
                            arguments_json: args,
                        });
                    }
                }
            }
        }
    } else if let Some(text) = choice.get("text").and_then(Value::as_str) {
        out.content.push_str(text);
    }

    extract_choice_logprobs(choice, top_k, &mut out);
    out
}

/// Merge a single parsed SSE chunk JSON object into an accumulated `ExtractedCompletion`.
pub fn merge_sse_chunk(val: &Value, top_k: usize, acc: &mut ExtractedCompletion) {
    if let Some(usage) = val.get("usage") {
        if let Some(p) = usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
        {
            acc.prompt_tokens = Some(p);
        }
        if let Some(c) = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
        {
            acc.completion_tokens = Some(c);
        }
    }

    let Some(choice) = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    else {
        return;
    };

    if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
        acc.finish_reason = Some(fr.to_string());
    }

    if let Some(delta) = choice.get("delta") {
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            acc.content.push_str(c);
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let idx = tc
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                while acc.tool_calls.len() <= idx {
                    acc.tool_calls.push(EmittedToolCall {
                        name: String::new(),
                        arguments_json: String::new(),
                    });
                }
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        acc.tool_calls[idx].name.push_str(name);
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        acc.tool_calls[idx].arguments_json.push_str(args);
                    }
                }
            }
        }
    } else if let Some(text) = choice.get("text").and_then(Value::as_str) {
        acc.content.push_str(text);
    }

    extract_choice_logprobs(choice, top_k, acc);
}

fn extract_choice_logprobs(choice: &Value, top_k: usize, acc: &mut ExtractedCompletion) {
    let Some(content_lps) = choice
        .get("logprobs")
        .and_then(|lp| lp.get("content"))
        .and_then(Value::as_array)
    else {
        return;
    };
    if content_lps.is_empty() {
        return;
    }
    acc.saw_logprobs = true;
    for entry in content_lps {
        let mut lps = Vec::with_capacity(top_k.max(1));
        if let Some(top_arr) = entry.get("top_logprobs").and_then(Value::as_array) {
            for item in top_arr {
                if let Some(lp) = item.get("logprob").and_then(Value::as_f64) {
                    lps.push(lp);
                }
            }
        } else if let Some(lp) = entry.get("logprob").and_then(Value::as_f64) {
            lps.push(lp);
        }
        if !lps.is_empty() {
            acc.token_top_logprobs.push(lps);
        }
    }
}

/// Incremental SSE event parser handling arbitrary chunk boundaries.
#[derive(Debug, Default)]
pub struct SseFrameParser {
    buf: String,
}

/// Decoded SSE event from an upstream LLM stream.
#[derive(Debug, Clone)]
pub enum SseEvent {
    /// A `data: {...}` JSON payload with its raw frame bytes ready for forwarding.
    Data {
        /// Parsed JSON chunk (if valid JSON).
        json: Option<Value>,
        /// Raw SSE line (`data: ...\n\n`).
        raw: String,
    },
    /// Terminal `data: [DONE]` marker.
    Done,
}

impl SseFrameParser {
    /// Feed raw UTF-8 chunk bytes and return all complete SSE events parsed so far.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        self.buf.push_str(&String::from_utf8_lossy(bytes));
        let mut events = Vec::new();
        while let Some(pos) = self.buf.find('\n') {
            let line = self.buf[..pos].trim_end_matches('\r').to_string();
            self.buf.drain(..=pos);
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }
            if let Some(data_str) = trimmed.strip_prefix("data:") {
                let payload = data_str.trim();
                if payload == "[DONE]" {
                    events.push(SseEvent::Done);
                } else {
                    let parsed = serde_json::from_str::<Value>(payload).ok();
                    events.push(SseEvent::Data {
                        json: parsed,
                        raw: format!("data: {payload}\n\n"),
                    });
                }
            }
        }
        events
    }
}

/// Re-serialize an SSE `Value` chunk after optionally stripping `logprobs`.
#[must_use]
pub fn format_sse_chunk(val: &Value) -> String {
    let body = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    format!("data: {body}\n\n")
}

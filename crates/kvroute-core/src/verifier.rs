//! Confidence (top-k logprob entropy) and deterministic structural (JSON/Schema/Tool) verifiers.

use crate::types::{CoreError, EscalationReason};
use lru::LruCache;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::num::NonZeroUsize;
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_64;

/// Maximum compiled JSON Schema validators cached in LRU memory.
const MAX_CACHED_SCHEMAS: usize = 512;

/// Tool definition extracted from an `OpenAI` `/v1/chat/completions` request `tools` array.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolContract {
    /// Expected function tool name.
    pub name: String,
    /// Optional JSON Schema for tool function `arguments`.
    pub parameters_schema: Option<Value>,
}

/// Emitted tool call extracted from an assistant response message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmittedToolCall {
    /// Emitted function name.
    pub name: String,
    /// Raw JSON string of `function.arguments`.
    pub arguments_json: String,
}

/// Structural contract enforced on a fast-tier completion.
#[derive(Debug, Clone, Default)]
pub enum StructuralContract {
    /// Plain text response (only truncation/empty guard applies).
    #[default]
    None,
    /// `response_format.type == "json_object"`.
    JsonObject,
    /// `response_format.type == "json_schema"`.
    JsonSchema(Value),
    /// `tools` present on the request.
    Tools(Vec<ToolContract>),
}

/// Result of running deterministic structural verification `V(y) in {0, 1}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuralVerdict {
    /// `true` iff `V(y) == 1`.
    pub valid: bool,
    /// Specific escalation reason when `valid == false`.
    pub failure_reason: Option<EscalationReason>,
    /// Human-readable diagnostic for structured logs.
    pub detail: Option<String>,
}

impl StructuralVerdict {
    /// Passing structural verdict.
    pub const fn ok() -> Self {
        Self {
            valid: true,
            failure_reason: None,
            detail: None,
        }
    }

    /// Failing structural verdict with explicit reason.
    pub fn fail(reason: EscalationReason, detail: impl Into<String>) -> Self {
        Self {
            valid: false,
            failure_reason: Some(reason),
            detail: Some(detail.into()),
        }
    }
}

/// Compute normalized Shannon entropy `h_j in [0, 1]` from top-`K` natural log-probabilities.
///
/// Strictly guards against `NaN`, `+inf`, `-inf`, and positive rounding drift so output is
/// guaranteed finite in `[0.0, 1.0]`.
pub fn token_normalized_entropy(top_logprobs: &[f64], top_k: usize) -> f64 {
    let k = top_k.max(1);
    if top_logprobs.is_empty() {
        return 0.0;
    }

    let mut probs_sum = 0.0_f64;
    let mut entropy = 0.0_f64;

    for &lp in top_logprobs.iter().take(k) {
        if !lp.is_finite() {
            continue;
        }
        // Clamp logprob <= 0 to prevent probability > 1 from floating-point jitter
        let p = lp.min(0.0).exp().clamp(0.0, 1.0);
        if p > 1e-12 {
            let usable = p.min((1.0 - probs_sum).max(0.0));
            if usable > 1e-12 {
                entropy -= usable * usable.ln();
                probs_sum += usable;
            }
        }
    }

    let rest = (1.0 - probs_sum).max(0.0);
    if rest > 1e-12 {
        entropy -= rest * rest.ln();
    }

    let denom = ((k + 1) as f64).ln();
    if denom <= 0.0 || !entropy.is_finite() {
        return 0.0;
    }
    (entropy / denom).clamp(0.0, 1.0)
}

/// Aggregate per-token top-`K` logprobs into a tail-sensitive uncertainty score `u(y) in [0, 1]`:
/// `u(y) = (1 - gamma) * mean(h_j) + gamma * p90(h_j)`.
pub fn compute_uncertainty(
    token_top_logprobs: &[Vec<f64>],
    top_k: usize,
    p90_weight: f64,
) -> Option<f64> {
    if token_top_logprobs.is_empty() {
        return None;
    }
    let mut entropies: Vec<f64> = token_top_logprobs
        .iter()
        .filter(|tok| !tok.is_empty())
        .map(|tok| token_normalized_entropy(tok, top_k))
        .collect();
    if entropies.is_empty() {
        return None;
    }

    let mean = entropies.iter().sum::<f64>() / (entropies.len() as f64);
    entropies.sort_by(f64::total_cmp);
    let p90_idx = (((entropies.len() - 1) as f64) * 0.90).round() as usize;
    let p90 = entropies[p90_idx.min(entropies.len() - 1)];

    let gamma = p90_weight.clamp(0.0, 1.0);
    let score = (1.0 - gamma) * mean + gamma * p90;
    Some(score.clamp(0.0, 1.0))
}

/// Deterministic structural verifier with a bounded 512-entry LRU of compiled JSON Schemas.
pub struct StructuralVerifier {
    schema_cache: Mutex<LruCache<u64, Arc<jsonschema::Validator>>>,
}

impl std::fmt::Debug for StructuralVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = self.schema_cache.lock().len();
        f.debug_struct("StructuralVerifier")
            .field("cached_schemas", &len)
            .finish()
    }
}

impl Default for StructuralVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl StructuralVerifier {
    /// Create a verifier with the default 512-entry bounded schema cache.
    pub fn new() -> Self {
        let cap = NonZeroUsize::new(MAX_CACHED_SCHEMAS).unwrap_or(NonZeroUsize::MIN);
        Self {
            schema_cache: Mutex::new(LruCache::new(cap)),
        }
    }

    fn get_or_compile(&self, schema: &Value) -> Result<Arc<jsonschema::Validator>, CoreError> {
        let serialized = serde_json::to_vec(schema)
            .map_err(|e| CoreError::InvalidSchema(format!("failed to serialize schema: {e}")))?;
        let key = xxh3_64(&serialized);

        if let Some(existing) = self.schema_cache.lock().get(&key).cloned() {
            return Ok(existing);
        }
        let compiled = Arc::new(
            jsonschema::validator_for(schema)
                .map_err(|e| CoreError::InvalidSchema(e.to_string()))?,
        );
        self.schema_cache.lock().put(key, Arc::clone(&compiled));
        Ok(compiled)
    }

    /// Evaluate all deterministic structural checks (`V(y) in {0, 1}`).
    pub fn verify(
        &self,
        content: Option<&str>,
        tool_calls: &[EmittedToolCall],
        finish_reason: Option<&str>,
        contract: &StructuralContract,
    ) -> StructuralVerdict {
        // 1. Truncation / empty completion guard
        if matches!(finish_reason, Some("length")) {
            return StructuralVerdict::fail(
                EscalationReason::Truncated,
                "completion ended with finish_reason=length",
            );
        }
        let text = content.unwrap_or("").trim();
        if text.is_empty() && tool_calls.is_empty() {
            return StructuralVerdict::fail(
                EscalationReason::Truncated,
                "assistant returned empty content and no tool_calls",
            );
        }

        // 2. Contract-specific validation
        match contract {
            StructuralContract::None => StructuralVerdict::ok(),
            StructuralContract::JsonObject => match serde_json::from_str::<Value>(text) {
                Ok(Value::Object(_)) => StructuralVerdict::ok(),
                Ok(_) => StructuralVerdict::fail(
                    EscalationReason::JsonInvalid,
                    "json_object mode requires a JSON object root",
                ),
                Err(err) => StructuralVerdict::fail(
                    EscalationReason::JsonInvalid,
                    format!("invalid JSON syntax: {err}"),
                ),
            },
            StructuralContract::JsonSchema(schema) => {
                let parsed: Value = match serde_json::from_str(text) {
                    Ok(v) => v,
                    Err(err) => {
                        return StructuralVerdict::fail(
                            EscalationReason::JsonInvalid,
                            format!("invalid JSON syntax before schema check: {err}"),
                        );
                    }
                };
                match self.get_or_compile(schema) {
                    Ok(validator) => {
                        if validator.is_valid(&parsed) {
                            StructuralVerdict::ok()
                        } else {
                            StructuralVerdict::fail(
                                EscalationReason::SchemaInvalid,
                                "JSON output violated response_format json_schema",
                            )
                        }
                    }
                    Err(err) => StructuralVerdict::fail(
                        EscalationReason::SchemaInvalid,
                        format!("caller schema invalid: {err}"),
                    ),
                }
            }
            StructuralContract::Tools(allowed_tools) => {
                for call in tool_calls {
                    let Some(spec) = allowed_tools.iter().find(|t| t.name == call.name) else {
                        return StructuralVerdict::fail(
                            EscalationReason::ToolInvalid,
                            format!("unknown tool name '{}'", call.name),
                        );
                    };
                    let args_val: Value = match serde_json::from_str(&call.arguments_json) {
                        Ok(v) => v,
                        Err(err) => {
                            return StructuralVerdict::fail(
                                EscalationReason::ToolInvalid,
                                format!(
                                    "tool '{}' emitted invalid JSON arguments: {err}",
                                    call.name
                                ),
                            );
                        }
                    };
                    if let Some(param_schema) = &spec.parameters_schema {
                        match self.get_or_compile(param_schema) {
                            Ok(validator) => {
                                if !validator.is_valid(&args_val) {
                                    return StructuralVerdict::fail(
                                        EscalationReason::ToolInvalid,
                                        format!(
                                            "tool '{}' arguments violated parameter schema",
                                            call.name
                                        ),
                                    );
                                }
                            }
                            Err(err) => {
                                return StructuralVerdict::fail(
                                    EscalationReason::ToolInvalid,
                                    format!("invalid tool parameter schema: {err}"),
                                );
                            }
                        }
                    }
                }
                StructuralVerdict::ok()
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn entropy_bounds_and_nan_safety() {
        // Confident token (logprob ~ 0.0 -> p = 1.0) has ~0 entropy
        let low = token_normalized_entropy(&[-0.0001, -12.0, -14.0], 5);
        assert!(low < 0.02);

        // Uniform 5-way uncertainty has high entropy
        let p = (1.0_f64 / 6.0).ln();
        let high = token_normalized_entropy(&[p, p, p, p, p], 5);
        assert!(high > 0.95 && high <= 1.0);

        // NaN / -inf inputs never produce NaN
        let weird = token_normalized_entropy(&[f64::NAN, f64::NEG_INFINITY, f64::INFINITY], 5);
        assert!(weird.is_finite() && (0.0..=1.0).contains(&weird));
    }

    #[test]
    fn structural_verifier_validates_json_schema_and_tools() {
        let v = StructuralVerifier::new();

        // JSON object mode
        assert!(
            v.verify(
                Some(r#"{"ok": true}"#),
                &[],
                Some("stop"),
                &StructuralContract::JsonObject
            )
            .valid
        );
        assert_eq!(
            v.verify(
                Some(r#"{"ok": "#),
                &[],
                Some("stop"),
                &StructuralContract::JsonObject
            )
            .failure_reason,
            Some(EscalationReason::JsonInvalid)
        );

        // JSON Schema mode
        let schema = json!({
            "type": "object",
            "properties": { "count": { "type": "integer" } },
            "required": ["count"]
        });
        assert!(
            v.verify(
                Some(r#"{"count": 4}"#),
                &[],
                Some("stop"),
                &StructuralContract::JsonSchema(schema.clone())
            )
            .valid
        );
        assert_eq!(
            v.verify(
                Some(r#"{"count": "four"}"#),
                &[],
                Some("stop"),
                &StructuralContract::JsonSchema(schema)
            )
            .failure_reason,
            Some(EscalationReason::SchemaInvalid)
        );

        // Tool call validation
        let tools = vec![ToolContract {
            name: "get_weather".to_string(),
            parameters_schema: Some(json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            })),
        }];
        let ok_call = vec![EmittedToolCall {
            name: "get_weather".to_string(),
            arguments_json: r#"{"city":"Berlin"}"#.to_string(),
        }];
        assert!(
            v.verify(
                None,
                &ok_call,
                Some("tool_calls"),
                &StructuralContract::Tools(tools.clone())
            )
            .valid
        );

        let bad_call = vec![EmittedToolCall {
            name: "hallucinated_tool".to_string(),
            arguments_json: "{}".to_string(),
        }];
        assert_eq!(
            v.verify(
                None,
                &bad_call,
                Some("tool_calls"),
                &StructuralContract::Tools(tools)
            )
            .failure_reason,
            Some(EscalationReason::ToolInvalid)
        );
    }
}

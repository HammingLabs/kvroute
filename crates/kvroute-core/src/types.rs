//! Typed domain primitives shared across the `kvroute` workspace.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Unique identifier for a fast-tier or strong-tier backend replica.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ReplicaId(pub String);

impl ReplicaId {
    /// Construct a new `ReplicaId`.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Borrow the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ReplicaId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Unique identifier for a fast-tier model pool.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PoolId(pub String);

impl PoolId {
    /// Construct a new `PoolId`.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Borrow the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PoolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Chained 64-bit XXH3 hash identifying a full KV-cache token block prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockHash(pub u64);

/// Explicit token count newtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct TokenCount(pub u32);

impl TokenCount {
    /// Return token count as `f64`.
    pub fn as_f64(self) -> f64 {
        f64::from(self.0)
    }
}

/// Explicit US-dollar cost newtype.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
pub struct Usd(pub f64);

/// Explicit millisecond duration newtype.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
pub struct Millis(pub f64);

/// Chat template canonicalizer strategy for fast-tier pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplate {
    /// `ChatML` format (`<|im_start|>role\ncontent<|im_end|>\n`).
    #[default]
    Chatml,
    /// Llama-3 header format (`<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`).
    Llama3,
    /// Raw concatenated prompt text without chat role wrappers.
    Raw,
}

/// Explicit SSE streaming behavior for `stream: true` requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StreamingMode {
    /// Zero-copy SSE passthrough (Stage-1 routing only; no Stage-2 cascade).
    Passthrough,
    /// Buffer a bounded initial probe window, verify entropy, then flush or escalate.
    #[default]
    SpeculativeBuffer,
    /// Buffer full fast-tier SSE response to run full JSON Schema / tool-call verification.
    FullBufferVerify,
}

impl StreamingMode {
    /// Canonical lowercase label for HTTP headers and Prometheus metrics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passthrough => "passthrough",
            Self::SpeculativeBuffer => "speculative_buffer",
            Self::FullBufferVerify => "full_buffer_verify",
        }
    }
}

/// Final serving tier recorded on a completed request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingTier {
    /// Answered cleanly by a fast-tier local replica.
    Fast,
    /// Routed directly to strong/frontier tier in Stage 1.
    StrongDirect,
    /// Escalated from fast tier to strong/frontier tier in Stage 2.
    StrongEscalated,
}

impl RoutingTier {
    /// Canonical label for headers and metrics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::StrongDirect => "strong_direct",
            Self::StrongEscalated => "strong_escalated",
        }
    }
}

/// Reason a fast-tier candidate was escalated to the strong/frontier tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscalationReason {
    /// Logprob uncertainty `u(y)` exceeded dynamic Primal-Dual threshold `theta_t`.
    Entropy,
    /// JSON syntax validation failed in `json_object` mode.
    JsonInvalid,
    /// JSON Schema validation failed in `json_schema` mode.
    SchemaInvalid,
    /// Tool call name or arguments failed validation against request `tools`.
    ToolInvalid,
    /// Fast-tier response was empty or unexpectedly truncated.
    Truncated,
    /// Fast-tier upstream returned an error or timed out.
    UpstreamError,
}

impl EscalationReason {
    /// Canonical metric label string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Entropy => "entropy",
            Self::JsonInvalid => "json_invalid",
            Self::SchemaInvalid => "schema_invalid",
            Self::ToolInvalid => "tool_invalid",
            Self::Truncated => "truncated",
            Self::UpstreamError => "upstream_error",
        }
    }
}

/// Live tokenizer-parity health state for a fast-tier replica.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ParityStatus {
    /// Canary check has not yet completed.
    #[default]
    Unknown,
    /// Every canary prompt produced identical token IDs against `/tokenize`.
    Verified,
    /// At least one canary prompt diverged from the replica's `/tokenize` endpoint.
    Mismatched,
}

/// Pure core error type (no HTTP/network dependencies).
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// Tokenizer file could not be loaded or failed encoding.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid JSON Schema definition supplied by caller.
    #[error("invalid JSON schema: {0}")]
    InvalidSchema(String),
    /// Invalid controller or routing parameter.
    #[error("invalid parameter: {0}")]
    InvalidParam(String),
}

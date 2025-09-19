//! Strongly typed YAML configuration, cross-field validation, and atomic hot-reload store.

use arc_swap::ArcSwap;
use kvroute_core::{ChatTemplate, StreamingMode};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Configuration load or validation errors.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Failed to read configuration file from disk.
    #[error("failed to read config file {path}: {source}")]
    Io {
        /// File path that failed to read.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// YAML deserialization failure.
    #[error("YAML parse error: {0}")]
    Yaml(#[from] serde_yaml::Error),
    /// One or more semantic validation checks failed.
    #[error("configuration validation failed:\n{}", .0.join("\n"))]
    Validation(Vec<String>),
}

/// Top-level `kvroute.yaml` configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvRouteConfig {
    /// HTTP server and concurrency settings.
    #[serde(default)]
    pub server: ServerConfig,
    /// One or more fast-tier local model pools (`vLLM` / `SGLang`).
    pub fast_pools: Vec<FastPoolConfig>,
    /// Strong/frontier escalation backends.
    #[serde(default)]
    pub strong_backends: Vec<StrongBackendConfig>,
    /// Confidence-gated cascading & streaming settings.
    #[serde(default)]
    pub cascade: CascadeConfig,
    /// Online Primal-Dual / Lagrangian controller settings.
    #[serde(default)]
    pub controller: ControllerConfig,
}

/// Ingress server, timeout, and backpressure configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Socket address for OpenAI-compatible HTTP proxy (e.g. `0.0.0.0:8080`).
    #[serde(default = "default_listen_addr")]
    pub listen_addr: String,
    /// Socket address for Prometheus `/metrics` & health probes (e.g. `0.0.0.0:9090`).
    #[serde(default = "default_metrics_addr")]
    pub metrics_addr: String,
    /// Hard upper bound on concurrent in-flight requests (`429` beyond this limit).
    #[serde(default = "default_max_inflight")]
    pub max_inflight_requests: usize,
    /// End-to-end request timeout in seconds.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    /// Emit `x-kvroute-*` observability headers on proxy responses.
    #[serde(default)]
    pub expose_debug_headers: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen_addr: default_listen_addr(),
            metrics_addr: default_metrics_addr(),
            max_inflight_requests: default_max_inflight(),
            request_timeout_secs: default_request_timeout_secs(),
            expose_debug_headers: false,
        }
    }
}

/// Homogeneous pool of fast-tier local serving replicas sharing one tokenizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastPoolConfig {
    /// Unique pool identifier.
    pub id: String,
    /// Model names routed to this pool.
    pub model_aliases: Vec<String>,
    /// Optional local path to Hugging Face `tokenizer.json`. If `None`, uses deterministic fallback.
    #[serde(default)]
    pub tokenizer_path: Option<PathBuf>,
    /// Chat template canonicalization format.
    #[serde(default)]
    pub chat_template: ChatTemplate,
    /// KV-cache block alignment size in tokens (typically 16 for vLLM APC).
    #[serde(default = "default_kv_block_size")]
    pub kv_block_size: usize,
    /// If true, exclude replicas whose `/tokenize` canary parity check fails.
    #[serde(default)]
    pub strict_parity: bool,
    /// Background `/tokenize` canary probe cadence in seconds.
    #[serde(default = "default_parity_interval")]
    pub parity_check_interval_secs: u64,
    /// Hard per-shard Radix tree node cap (64 shards total).
    #[serde(default = "default_radix_max_nodes")]
    pub radix_max_nodes_per_shard: usize,
    /// Marginal input token cost in USD per 1M tokens.
    #[serde(default = "default_fast_input_cost")]
    pub cost_per_1m_input_tokens_usd: f64,
    /// Marginal output token cost in USD per 1M tokens.
    #[serde(default = "default_fast_output_cost")]
    pub cost_per_1m_output_tokens_usd: f64,
    /// Replicas belonging to this pool.
    pub replicas: Vec<ReplicaConfig>,
}

/// Single `vLLM` or `SGLang` replica endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicaConfig {
    /// Unique replica identifier.
    pub id: String,
    /// Base HTTP URL (e.g., `http://10.0.1.10:8000`).
    pub base_url: String,
    /// Approximate GPU HBM KV-cache capacity in blocks (for mirror LRU eviction).
    #[serde(default = "default_kv_block_capacity")]
    pub kv_block_capacity: usize,
    /// Soft concurrency target for replica load shadow price `mu_r`.
    #[serde(default = "default_replica_max_inflight")]
    pub max_inflight: usize,
}

/// Strong/frontier model escalation backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrongBackendConfig {
    /// Unique backend identifier.
    pub id: String,
    /// Base URL (e.g., `https://api.openai.com` or local mock frontier).
    pub base_url: String,
    /// Optional environment variable holding the bearer API key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Upstream model name forwarded on escalated requests.
    pub model: String,
    /// Input cost in USD per 1M tokens.
    #[serde(default = "default_strong_input_cost")]
    pub cost_per_1m_input_tokens_usd: f64,
    /// Output cost in USD per 1M tokens.
    #[serde(default = "default_strong_output_cost")]
    pub cost_per_1m_output_tokens_usd: f64,
    /// Maximum concurrent inflight requests to this strong backend.
    #[serde(default = "default_strong_max_inflight")]
    pub max_inflight: usize,
}

impl StrongBackendConfig {
    /// Resolve the bearer API key from the configured environment variable, if any.
    pub fn resolve_api_key(&self) -> Option<String> {
        self.api_key_env
            .as_deref()
            .and_then(|var| std::env::var(var).ok())
            .filter(|val| !val.is_empty())
    }
}

/// Confidence-gated cascading and SSE streaming configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Enable Stage-2 confidence/structural escalation.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Explicit SSE streaming policy.
    #[serde(default)]
    pub streaming_mode: StreamingMode,
    /// Number of top logprobs injected on fast-tier requests.
    #[serde(default = "default_top_logprobs")]
    pub top_logprobs: u8,
    /// Weight `gamma` in `[0, 1]` blending mean and p90 token entropy.
    #[serde(default = "default_entropy_p90_weight")]
    pub entropy_p90_weight: f64,
    /// Maximum generated tokens buffered during `speculative_buffer` probe.
    #[serde(default = "default_probe_max_tokens")]
    pub probe_max_tokens: usize,
    /// Hard byte cap on `speculative_buffer` ring.
    #[serde(default = "default_probe_max_bytes")]
    pub probe_max_bytes: usize,
    /// Hard wall-clock cap (ms) on `speculative_buffer` probe before flushing.
    #[serde(default = "default_probe_max_ms")]
    pub probe_max_ms: u64,
    /// Hard byte cap on `full_buffer_verify` response buffer.
    #[serde(default = "default_full_buffer_max_bytes")]
    pub full_buffer_max_bytes: usize,
    /// Automatically upgrade `json_schema` / `tools` SSE requests to `full_buffer_verify`.
    #[serde(default = "default_true")]
    pub strict_schema_verify: bool,
    /// Escalate if fast backend omits logprobs despite requesting them.
    #[serde(default)]
    pub escalate_on_missing_logprobs: bool,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            streaming_mode: StreamingMode::SpeculativeBuffer,
            top_logprobs: default_top_logprobs(),
            entropy_p90_weight: default_entropy_p90_weight(),
            probe_max_tokens: default_probe_max_tokens(),
            probe_max_bytes: default_probe_max_bytes(),
            probe_max_ms: default_probe_max_ms(),
            full_buffer_max_bytes: default_full_buffer_max_bytes(),
            strict_schema_verify: true,
            escalate_on_missing_logprobs: false,
        }
    }
}

/// Online Primal-Dual / Lagrangian SLA and budget controller configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllerConfig {
    /// Target average USD cost ceiling per request (optional; `None` disables cost dual).
    #[serde(default)]
    pub target_avg_cost_usd_per_req: Option<f64>,
    /// Target TTFT SLA boundary in milliseconds (`S_ttft`).
    #[serde(default = "default_target_ttft_sla_ms")]
    pub target_ttft_sla_ms: f64,
    /// Target tail violation probability (`alpha = 0.05` for p95 SLA).
    #[serde(default = "default_target_ttft_violation_rate")]
    pub target_ttft_violation_rate: f64,
    /// Allow Stage 1 to route directly to strong tier when Lagrangian utility favors it.
    #[serde(default)]
    pub direct_strong_enabled: bool,
    /// Dual step size for cost constraint (`eta_c`).
    #[serde(default = "default_step_cost")]
    pub step_size_cost: f64,
    /// Dual step size for TTFT SLA constraint (`eta_s`).
    #[serde(default = "default_step_sla")]
    pub step_size_sla: f64,
    /// Dual step size for per-replica load anti-herding (`eta_mu`).
    #[serde(default = "default_step_load")]
    pub step_size_replica_load: f64,
    /// Upper clamp for `lambda_cost`.
    #[serde(default = "default_lambda_max")]
    pub lambda_cost_max: f64,
    /// Upper clamp for `lambda_sla`.
    #[serde(default = "default_lambda_max")]
    pub lambda_sla_max: f64,
    /// Upper clamp for `mu_replica`.
    #[serde(default = "default_mu_max")]
    pub mu_replica_max: f64,
    /// Lower bound on dynamic escalation threshold `theta_t`.
    #[serde(default = "default_theta_min")]
    pub theta_min: f64,
    /// Upper bound on dynamic escalation threshold `theta_t`.
    #[serde(default = "default_theta_max")]
    pub theta_max: f64,
    /// Maximum expected quality lift `Delta Q_max` from strong vs. fast tier.
    #[serde(default = "default_quality_gap_max")]
    pub quality_gap_max: f64,
    /// Calibration exponent `kappa` in `Delta Q(u) = Delta Q_max * u^kappa`.
    #[serde(default = "default_quality_exponent")]
    pub quality_curve_exponent: f64,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            target_avg_cost_usd_per_req: Some(0.0045),
            target_ttft_sla_ms: default_target_ttft_sla_ms(),
            target_ttft_violation_rate: default_target_ttft_violation_rate(),
            direct_strong_enabled: false,
            step_size_cost: default_step_cost(),
            step_size_sla: default_step_sla(),
            step_size_replica_load: default_step_load(),
            lambda_cost_max: default_lambda_max(),
            lambda_sla_max: default_lambda_max(),
            mu_replica_max: default_mu_max(),
            theta_min: default_theta_min(),
            theta_max: default_theta_max(),
            quality_gap_max: default_quality_gap_max(),
            quality_curve_exponent: default_quality_exponent(),
        }
    }
}

impl KvRouteConfig {
    /// Load and validate configuration from a YAML file path.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path_ref = path.as_ref();
        let raw = std::fs::read_to_string(path_ref).map_err(|source| ConfigError::Io {
            path: path_ref.to_path_buf(),
            source,
        })?;
        Self::from_yaml_str(&raw)
    }

    /// Parse and validate configuration from a YAML string.
    pub fn from_yaml_str(yaml: &str) -> Result<Self, ConfigError> {
        let cfg: Self = serde_yaml::from_str(yaml)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Enforce all cross-field semantic and bounded-memory invariants.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut errs = Vec::new();

        if self.server.max_inflight_requests == 0 {
            errs.push("server.max_inflight_requests must be > 0".to_string());
        }
        if self.server.request_timeout_secs == 0 {
            errs.push("server.request_timeout_secs must be > 0".to_string());
        }
        if self.fast_pools.is_empty() {
            errs.push("fast_pools must contain at least one fast-tier pool".to_string());
        }

        let mut pool_ids = HashSet::new();
        let mut replica_ids = HashSet::new();
        for (i, pool) in self.fast_pools.iter().enumerate() {
            if pool.id.trim().is_empty() {
                errs.push(format!("fast_pools[{i}].id must be non-empty"));
            } else if !pool_ids.insert(pool.id.clone()) {
                errs.push(format!("duplicate fast pool id '{}'", pool.id));
            }
            if pool.model_aliases.is_empty() {
                errs.push(format!(
                    "fast_pools[{}].model_aliases must be non-empty",
                    pool.id
                ));
            }
            if pool.kv_block_size == 0 {
                errs.push(format!("fast_pools[{}].kv_block_size must be > 0", pool.id));
            }
            if pool.radix_max_nodes_per_shard == 0 {
                errs.push(format!(
                    "fast_pools[{}].radix_max_nodes_per_shard must be > 0",
                    pool.id
                ));
            }
            if pool.cost_per_1m_input_tokens_usd < 0.0 || pool.cost_per_1m_output_tokens_usd < 0.0 {
                errs.push(format!(
                    "fast_pools[{}] costs must be non-negative",
                    pool.id
                ));
            }
            if pool.replicas.is_empty() {
                errs.push(format!(
                    "fast_pools[{}].replicas must be non-empty",
                    pool.id
                ));
            }
            for rep in &pool.replicas {
                if rep.id.trim().is_empty() {
                    errs.push(format!(
                        "fast_pools[{}] contains replica with empty id",
                        pool.id
                    ));
                } else if !replica_ids.insert(rep.id.clone()) {
                    errs.push(format!("duplicate replica id '{}'", rep.id));
                }
                if !rep.base_url.starts_with("http://") && !rep.base_url.starts_with("https://") {
                    errs.push(format!(
                        "replica '{}' base_url must start with http:// or https://",
                        rep.id
                    ));
                }
                if rep.kv_block_capacity == 0 {
                    errs.push(format!(
                        "replica '{}' kv_block_capacity must be > 0",
                        rep.id
                    ));
                }
                if rep.max_inflight == 0 {
                    errs.push(format!("replica '{}' max_inflight must be > 0", rep.id));
                }
            }
        }

        let mut strong_ids = HashSet::new();
        for sb in &self.strong_backends {
            if sb.id.trim().is_empty() {
                errs.push("strong_backends contains entry with empty id".to_string());
            } else if !strong_ids.insert(sb.id.clone()) {
                errs.push(format!("duplicate strong backend id '{}'", sb.id));
            }
            if !sb.base_url.starts_with("http://") && !sb.base_url.starts_with("https://") {
                errs.push(format!(
                    "strong backend '{}' base_url must start with http:// or https://",
                    sb.id
                ));
            }
            if sb.model.trim().is_empty() {
                errs.push(format!(
                    "strong backend '{}' model must be non-empty",
                    sb.id
                ));
            }
            if sb.cost_per_1m_input_tokens_usd < 0.0 || sb.cost_per_1m_output_tokens_usd < 0.0 {
                errs.push(format!(
                    "strong backend '{}' costs must be non-negative",
                    sb.id
                ));
            }
        }

        if self.cascade.enabled && self.strong_backends.is_empty() {
            errs.push(
                "cascade.enabled is true but strong_backends is empty (configure at least one strong backend)"
                    .to_string(),
            );
        }
        if !(0.0..=1.0).contains(&self.cascade.entropy_p90_weight) {
            errs.push("cascade.entropy_p90_weight must be in [0.0, 1.0]".to_string());
        }
        if self.cascade.top_logprobs == 0 || self.cascade.top_logprobs > 20 {
            errs.push("cascade.top_logprobs must be in 1..=20".to_string());
        }
        if self.cascade.probe_max_tokens == 0 || self.cascade.probe_max_bytes == 0 {
            errs.push("cascade probe_max_tokens and probe_max_bytes must be > 0".to_string());
        }
        if self.cascade.full_buffer_max_bytes == 0 {
            errs.push("cascade.full_buffer_max_bytes must be > 0".to_string());
        }

        if let Some(budget) = self.controller.target_avg_cost_usd_per_req {
            if !budget.is_finite() || budget <= 0.0 {
                errs.push("controller.target_avg_cost_usd_per_req must be > 0".to_string());
            }
        }
        if !self.controller.target_ttft_sla_ms.is_finite()
            || self.controller.target_ttft_sla_ms <= 0.0
        {
            errs.push("controller.target_ttft_sla_ms must be > 0".to_string());
        }
        if !(0.001..=0.5).contains(&self.controller.target_ttft_violation_rate) {
            errs.push("controller.target_ttft_violation_rate must be in [0.001, 0.5]".to_string());
        }
        if !(0.0..=1.0).contains(&self.controller.theta_min)
            || !(0.0..=1.0).contains(&self.controller.theta_max)
            || self.controller.theta_min >= self.controller.theta_max
        {
            errs.push("controller requires 0.0 <= theta_min < theta_max <= 1.0".to_string());
        }
        if self.controller.quality_gap_max <= 0.0 || self.controller.quality_curve_exponent <= 0.0 {
            errs.push(
                "controller.quality_gap_max and quality_curve_exponent must be > 0".to_string(),
            );
        }

        if errs.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Validation(errs))
        }
    }
}

/// Lock-free atomic configuration holder supporting hot reloads.
#[derive(Debug)]
pub struct ConfigStore {
    inner: ArcSwap<KvRouteConfig>,
}

impl ConfigStore {
    /// Wrap a validated `KvRouteConfig` in an atomic store.
    pub fn new(config: KvRouteConfig) -> Self {
        Self {
            inner: ArcSwap::from_pointee(config),
        }
    }

    /// Return a cheap `Arc` snapshot of the current active config.
    pub fn load(&self) -> Arc<KvRouteConfig> {
        self.inner.load_full()
    }

    /// Reload and atomically swap configuration from a YAML file.
    pub fn reload_from_file(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        let next = KvRouteConfig::from_file(path)?;
        self.inner.store(Arc::new(next));
        Ok(())
    }
}

fn default_listen_addr() -> String {
    "0.0.0.0:8080".to_string()
}
fn default_metrics_addr() -> String {
    "0.0.0.0:9090".to_string()
}
const fn default_max_inflight() -> usize {
    1024
}
const fn default_request_timeout_secs() -> u64 {
    120
}
const fn default_kv_block_size() -> usize {
    16
}
const fn default_parity_interval() -> u64 {
    300
}
const fn default_radix_max_nodes() -> usize {
    4096
}
const fn default_fast_input_cost() -> f64 {
    0.12
}
const fn default_fast_output_cost() -> f64 {
    0.30
}
const fn default_kv_block_capacity() -> usize {
    16_384
}
const fn default_replica_max_inflight() -> usize {
    64
}
const fn default_strong_input_cost() -> f64 {
    2.0
}
const fn default_strong_output_cost() -> f64 {
    8.0
}
const fn default_strong_max_inflight() -> usize {
    128
}
const fn default_true() -> bool {
    true
}
const fn default_top_logprobs() -> u8 {
    5
}
const fn default_entropy_p90_weight() -> f64 {
    0.5
}
const fn default_probe_max_tokens() -> usize {
    32
}
const fn default_probe_max_bytes() -> usize {
    32_768
}
const fn default_probe_max_ms() -> u64 {
    250
}
const fn default_full_buffer_max_bytes() -> usize {
    1_048_576
}
const fn default_target_ttft_sla_ms() -> f64 {
    850.0
}
const fn default_target_ttft_violation_rate() -> f64 {
    0.05
}
const fn default_step_cost() -> f64 {
    0.15
}
const fn default_step_sla() -> f64 {
    0.25
}
const fn default_step_load() -> f64 {
    0.10
}
const fn default_lambda_max() -> f64 {
    50.0
}
const fn default_mu_max() -> f64 {
    25.0
}
const fn default_theta_min() -> f64 {
    0.10
}
const fn default_theta_max() -> f64 {
    0.92
}
const fn default_quality_gap_max() -> f64 {
    1.0
}
const fn default_quality_exponent() -> f64 {
    1.5
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const VALID_YAML: &str = r#"
fast_pools:
  - id: "p1"
    model_aliases: ["qwen3-32b"]
    kv_block_size: 16
    replicas:
      - id: "r0"
        base_url: "http://127.0.0.1:9001"
strong_backends:
  - id: "strong0"
    base_url: "http://127.0.0.1:9100"
    model: "gpt-4.1"
controller:
  target_avg_cost_usd_per_req: 0.005
  theta_min: 0.10
  theta_max: 0.90
"#;

    #[test]
    fn valid_yaml_passes_validation_and_store_load() {
        let cfg = KvRouteConfig::from_yaml_str(VALID_YAML).unwrap();
        assert_eq!(cfg.fast_pools.len(), 1);
        assert_eq!(cfg.fast_pools[0].kv_block_size, 16);
        let store = ConfigStore::new(cfg);
        assert_eq!(store.load().strong_backends[0].model, "gpt-4.1");
    }

    #[test]
    fn invalid_block_size_and_theta_bounds_fail_clearly() {
        let bad = r#"
fast_pools:
  - id: "p1"
    model_aliases: ["m"]
    kv_block_size: 0
    replicas:
      - id: "r0"
        base_url: "ftp://bad"
strong_backends: []
cascade:
  enabled: true
controller:
  target_avg_cost_usd_per_req: -1.0
  theta_min: 0.8
  theta_max: 0.2
"#;
        let err = KvRouteConfig::from_yaml_str(bad).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("kv_block_size must be > 0"));
        assert!(msg.contains("http:// or https://"));
        assert!(msg.contains("strong_backends is empty"));
        assert!(msg.contains("theta_min < theta_max"));
        assert!(msg.contains("target_avg_cost_usd_per_req must be > 0"));
    }
}

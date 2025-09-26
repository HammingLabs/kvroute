//! Prometheus telemetry registry and structured tracing setup for `kvroute`.

use prometheus::{
    Counter, CounterVec, Encoder, Gauge, GaugeVec, Histogram, HistogramOpts, HistogramVec, Opts,
    Registry, TextEncoder,
};
use std::sync::Arc;
use tracing_subscriber::{fmt, EnvFilter};

/// Error initializing or encoding Prometheus metrics.
#[derive(Debug, thiserror::Error)]
pub enum MetricsError {
    /// Prometheus registration or encoding error.
    #[error("prometheus error: {0}")]
    Prometheus(#[from] prometheus::Error),
    /// Encoded exposition text was not valid UTF-8.
    #[error("utf-8 encoding error: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
}

/// All Prometheus metric handles exported on `/metrics`.
#[derive(Debug, Clone)]
pub struct KvRouteMetrics {
    registry: Arc<Registry>,
    /// `kvroute_requests_total{tier, replica, stream_mode, status}`
    pub requests_total: CounterVec,
    /// `kvroute_escalations_total{reason}`
    pub escalations_total: CounterVec,
    /// `kvroute_prefix_hit_ratio`
    pub prefix_hit_ratio: Histogram,
    /// `kvroute_prefix_matched_tokens_total`
    pub prefix_matched_tokens_total: Counter,
    /// `kvroute_prompt_tokens_total`
    pub prompt_tokens_total: Counter,
    /// `kvroute_ttft_seconds{tier, replica}`
    pub ttft_seconds: HistogramVec,
    /// `kvroute_routing_overhead_seconds`
    pub routing_overhead_seconds: Histogram,
    /// `kvroute_dual_lambda_cost`
    pub dual_lambda_cost: Gauge,
    /// `kvroute_dual_lambda_sla`
    pub dual_lambda_sla: Gauge,
    /// `kvroute_dual_mu_replica{replica}`
    pub dual_mu_replica: GaugeVec,
    /// `kvroute_escalation_threshold_theta`
    pub escalation_threshold_theta: Gauge,
    /// `kvroute_estimated_cost_usd_total{tier}`
    pub estimated_cost_usd_total: CounterVec,
    /// `kvroute_radix_nodes{pool}`
    pub radix_nodes: GaugeVec,
    /// `kvroute_radix_evictions_total{pool}`
    pub radix_evictions_total: CounterVec,
    /// `kvroute_radix_updates_dropped_total`
    pub radix_updates_dropped_total: Counter,
    /// `kvroute_tokenizer_parity_ok{replica}`
    pub tokenizer_parity_ok: GaugeVec,
    /// `kvroute_missing_logprobs_total`
    pub missing_logprobs_total: Counter,
}

impl KvRouteMetrics {
    /// Construct and register all `kvroute` Prometheus metrics in a fresh registry.
    pub fn new() -> Result<Self, MetricsError> {
        let registry = Registry::new();

        let requests_total = CounterVec::new(
            Opts::new(
                "kvroute_requests_total",
                "Total requests routed by tier, replica, streaming mode, and HTTP status",
            ),
            &["tier", "replica", "stream_mode", "status"],
        )?;
        let escalations_total = CounterVec::new(
            Opts::new(
                "kvroute_escalations_total",
                "Stage-2 fast-to-strong escalations grouped by reason",
            ),
            &["reason"],
        )?;
        let prefix_hit_ratio = Histogram::with_opts(
            HistogramOpts::new(
                "kvroute_prefix_hit_ratio",
                "Distribution of matched KV-cache prefix ratio per request",
            )
            .buckets(vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        )?;
        let prefix_matched_tokens_total = Counter::new(
            "kvroute_prefix_matched_tokens_total",
            "Total prompt tokens predicted to hit warm replica KV cache",
        )?;
        let prompt_tokens_total = Counter::new(
            "kvroute_prompt_tokens_total",
            "Total prompt tokens processed across fast and strong tiers",
        )?;
        let ttft_seconds = HistogramVec::new(
            HistogramOpts::new(
                "kvroute_ttft_seconds",
                "Client-visible time-to-first-token in seconds",
            )
            .buckets(vec![
                0.005, 0.015, 0.03, 0.06, 0.12, 0.25, 0.5, 0.85, 1.25, 2.0, 4.0, 10.0,
            ]),
            &["tier", "replica"],
        )?;
        let routing_overhead_seconds = Histogram::with_opts(
            HistogramOpts::new(
                "kvroute_routing_overhead_seconds",
                "Proxy control-plane routing latency (tokenize + radix + controller)",
            )
            .buckets(vec![
                0.000_05, 0.000_1, 0.000_25, 0.000_5, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05,
            ]),
        )?;
        let dual_lambda_cost = Gauge::new(
            "kvroute_dual_lambda_cost",
            "Current Primal-Dual cost shadow price lambda_cost",
        )?;
        let dual_lambda_sla = Gauge::new(
            "kvroute_dual_lambda_sla",
            "Current Primal-Dual TTFT SLA shadow price lambda_sla",
        )?;
        let dual_mu_replica = GaugeVec::new(
            Opts::new(
                "kvroute_dual_mu_replica",
                "Per-replica load anti-herding shadow price mu_r",
            ),
            &["replica"],
        )?;
        let escalation_threshold_theta = Gauge::new(
            "kvroute_escalation_threshold_theta",
            "Current dynamic Stage-2 uncertainty escalation threshold theta_t",
        )?;
        let estimated_cost_usd_total = CounterVec::new(
            Opts::new(
                "kvroute_estimated_cost_usd_total",
                "Cumulative estimated USD spend by serving tier",
            ),
            &["tier"],
        )?;
        let radix_nodes = GaugeVec::new(
            Opts::new("kvroute_radix_nodes", "Live Radix-tree nodes per pool"),
            &["pool"],
        )?;
        let radix_evictions_total = CounterVec::new(
            Opts::new(
                "kvroute_radix_evictions_total",
                "Total Radix-tree nodes evicted due to shard or replica HBM caps",
            ),
            &["pool"],
        )?;
        let radix_updates_dropped_total = Counter::new(
            "kvroute_radix_updates_dropped_total",
            "Total Radix index updates dropped when bounded writer queue was full",
        )?;
        let tokenizer_parity_ok = GaugeVec::new(
            Opts::new(
                "kvroute_tokenizer_parity_ok",
                "Active /tokenize canary parity status per replica (1 = verified, 0 = mismatch)",
            ),
            &["replica"],
        )?;
        let missing_logprobs_total = Counter::new(
            "kvroute_missing_logprobs_total",
            "Total fast-tier responses that omitted requested logprobs",
        )?;

        registry.register(Box::new(requests_total.clone()))?;
        registry.register(Box::new(escalations_total.clone()))?;
        registry.register(Box::new(prefix_hit_ratio.clone()))?;
        registry.register(Box::new(prefix_matched_tokens_total.clone()))?;
        registry.register(Box::new(prompt_tokens_total.clone()))?;
        registry.register(Box::new(ttft_seconds.clone()))?;
        registry.register(Box::new(routing_overhead_seconds.clone()))?;
        registry.register(Box::new(dual_lambda_cost.clone()))?;
        registry.register(Box::new(dual_lambda_sla.clone()))?;
        registry.register(Box::new(dual_mu_replica.clone()))?;
        registry.register(Box::new(escalation_threshold_theta.clone()))?;
        registry.register(Box::new(estimated_cost_usd_total.clone()))?;
        registry.register(Box::new(radix_nodes.clone()))?;
        registry.register(Box::new(radix_evictions_total.clone()))?;
        registry.register(Box::new(radix_updates_dropped_total.clone()))?;
        registry.register(Box::new(tokenizer_parity_ok.clone()))?;
        registry.register(Box::new(missing_logprobs_total.clone()))?;

        Ok(Self {
            registry: Arc::new(registry),
            requests_total,
            escalations_total,
            prefix_hit_ratio,
            prefix_matched_tokens_total,
            prompt_tokens_total,
            ttft_seconds,
            routing_overhead_seconds,
            dual_lambda_cost,
            dual_lambda_sla,
            dual_mu_replica,
            escalation_threshold_theta,
            estimated_cost_usd_total,
            radix_nodes,
            radix_evictions_total,
            radix_updates_dropped_total,
            tokenizer_parity_ok,
            missing_logprobs_total,
        })
    }

    /// Render Prometheus text exposition format for `GET /metrics`.
    pub fn render_text(&self) -> Result<String, MetricsError> {
        let mut buf = Vec::new();
        let encoder = TextEncoder::new();
        encoder.encode(&self.registry.gather(), &mut buf)?;
        Ok(String::from_utf8(buf)?)
    }
}

/// Initialize structured tracing (`json` for production containers, pretty for local dev).
pub fn init_tracing(json_logs: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if json_logs {
        let _ = fmt().with_env_filter(filter).json().try_init();
    } else {
        let _ = fmt().with_env_filter(filter).compact().try_init();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn metrics_registry_records_and_renders_prometheus_text() {
        let m = KvRouteMetrics::new().unwrap();
        m.requests_total
            .with_label_values(&["fast", "r0", "speculative_buffer", "200"])
            .inc();
        m.dual_lambda_cost.set(1.25);
        m.prefix_hit_ratio.observe(0.75);
        let text = m.render_text().unwrap();
        assert!(text.contains("kvroute_requests_total"));
        assert!(text.contains("kvroute_dual_lambda_cost 1.25"));
        assert!(text.contains("kvroute_prefix_hit_ratio"));
    }
}

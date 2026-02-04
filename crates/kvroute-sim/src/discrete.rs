//! Deterministic multi-replica HBM KV-cache discrete-event simulator.
//!
//! Compares five routing policies on identical seeded request streams:
//! 1. `frontier-only`
//! 2. `fast-only-rr`
//! 3. `prefix-only-local`
//! 4. `cascade-rr`
//! 5. `kvroute-joint` (using the real `kvroute_core::ShardedRadixIndex` and `PrimalDualController`)

use kvroute_core::{
    hash_token_blocks, BlockHash, EscalationReason, FastReplicaCandidate, Millis,
    PrimalDualController, PrimalDualParams, ReplicaId, ShardedRadixIndex, Stage1Decision,
    StrongCandidate, TokenCount, TokenizerFingerprint, Usd,
};
use lru::LruCache;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::num::NonZeroUsize;
use std::path::Path;
use thiserror::Error;

/// Workload regime for the discrete-event simulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum WorkloadKind {
    /// W1: Stationary Zipf shared-prefix stream with mixed easy/hard queries.
    Stationary,
    /// W2: Non-stationary mid-run regime shift (2x hard-query share and 1.5x RPS at midpoint).
    RegimeShift,
    /// W3: Negative control with zero shared prompt prefixes across requests.
    ZeroPrefix,
}

impl WorkloadKind {
    /// Canonical string identifier for CLI and CSV output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::RegimeShift => "regime-shift",
            Self::ZeroPrefix => "zero-prefix",
        }
    }
}

/// Configuration for a deterministic discrete-event benchmark run.
#[derive(Debug, Clone)]
pub struct DiscreteSimConfig {
    /// Deterministic PRNG seed (`ChaCha8Rng`).
    pub seed: u64,
    /// Number of fast-tier GPU replicas.
    pub replicas: usize,
    /// Total requests simulated per policy.
    pub requests: usize,
    /// Target average cost per request (USD).
    pub budget_usd: f64,
    /// Target p95 TTFT SLA ceiling (milliseconds).
    pub sla_p95_ms: f64,
    /// Workload scenario (W1 / W2 / W3).
    pub workload: WorkloadKind,
    /// Tokens per KV-cache block (default 16).
    pub kv_block_size: usize,
    /// Per-replica HBM KV-cache capacity in blocks.
    pub replica_hbm_blocks: usize,
}

impl Default for DiscreteSimConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            replicas: 4,
            requests: 5_000,
            budget_usd: 0.0045,
            sla_p95_ms: 850.0,
            workload: WorkloadKind::Stationary,
            kv_block_size: 16,
            replica_hbm_blocks: 4_200,
        }
    }
}

/// Policy evaluated by the discrete-event simulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SimPolicy {
    /// Always route directly to the frontier model.
    FrontierOnly,
    /// Round-robin across fast replicas with no cascade.
    FastOnlyRr,
    /// Greedy prefix-affinity across fast replicas (ignores queue depth, no cascade).
    PrefixOnlyLocal,
    /// Round-robin fast replicas with static uncertainty threshold cascade.
    CascadeRr,
    /// Full `kvroute` joint KV-prefix affinity + online Primal-Dual SLA/budget controller.
    KvrouteJoint,
}

impl SimPolicy {
    /// All five benchmark policies in canonical reporting order.
    pub const ALL: [Self; 5] = [
        Self::FrontierOnly,
        Self::FastOnlyRr,
        Self::PrefixOnlyLocal,
        Self::CascadeRr,
        Self::KvrouteJoint,
    ];

    /// Canonical policy name for tables and CSV exports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FrontierOnly => "frontier-only",
            Self::FastOnlyRr => "fast-only-rr",
            Self::PrefixOnlyLocal => "prefix-only-local",
            Self::CascadeRr => "cascade-rr",
            Self::KvrouteJoint => "kvroute-joint",
        }
    }
}

/// Summary metrics for one policy across a full simulated request stream.
#[derive(Debug, Clone, Serialize)]
pub struct PolicySummary {
    /// Policy identifier.
    pub policy: String,
    /// Workload identifier.
    pub workload: String,
    /// Seed used.
    pub seed: u64,
    /// Number of fast replicas.
    pub replicas: usize,
    /// Total requests evaluated.
    pub requests: usize,
    /// Realized average cost per request (USD).
    pub avg_cost_usd: f64,
    /// Total cumulative spend (USD).
    pub total_cost_usd: f64,
    /// Quality pass rate in `[0.0, 1.0]`.
    pub pass_rate: f64,
    /// Median TTFT (ms).
    pub ttft_p50_ms: f64,
    /// 95th percentile TTFT (ms).
    pub ttft_p95_ms: f64,
    /// 99th percentile TTFT (ms).
    pub ttft_p99_ms: f64,
    /// Fraction of requests violating `sla_p95_ms`.
    pub sla_violation_rate: f64,
    /// Fraction of prompt tokens served from fast-tier KV cache.
    pub prefix_hit_rate: f64,
    /// Fraction of requests served by frontier (direct or escalated).
    pub frontier_rate: f64,
    /// Final budget dual price (`lambda_cost`).
    pub final_lambda_cost: f64,
    /// Final SLA dual price (`lambda_sla`).
    pub final_lambda_sla: f64,
    /// Final dynamic Stage-2 uncertainty threshold (`theta`).
    pub final_theta: f64,
}

/// Windowed telemetry row emitted every `window_size` requests for plotting trajectories.
#[derive(Debug, Clone, Serialize)]
pub struct WindowTraceRow {
    /// Policy name.
    pub policy: String,
    /// Workload name.
    pub workload: String,
    /// Ending request index of this window (1-indexed).
    pub request_end: usize,
    /// Window average cost (USD/req).
    pub avg_cost_usd: f64,
    /// Window quality pass rate.
    pub pass_rate: f64,
    /// Window p95 TTFT (ms).
    pub ttft_p95_ms: f64,
    /// Window p99 TTFT (ms).
    pub ttft_p99_ms: f64,
    /// Window SLA violation fraction.
    pub sla_violation_rate: f64,
    /// Window KV-cache prefix hit fraction.
    pub prefix_hit_rate: f64,
    /// Window frontier usage fraction.
    pub frontier_rate: f64,
    /// End-of-window budget shadow price.
    pub lambda_cost: f64,
    /// End-of-window SLA shadow price.
    pub lambda_sla: f64,
    /// End-of-window dynamic Stage-2 threshold.
    pub theta: f64,
}

/// Full result of running all five policies on the same deterministic workload.
#[derive(Debug, Clone)]
pub struct DiscreteSimReport {
    /// Config used.
    pub config: DiscreteSimConfig,
    /// Per-policy summary rows.
    pub summaries: Vec<PolicySummary>,
    /// Windowed trajectory rows across all policies.
    pub trace: Vec<WindowTraceRow>,
}

/// Errors produced by the simulator or regression gate.
#[derive(Debug, Error)]
pub enum SimError {
    /// Invalid simulation parameter.
    #[error("invalid simulation parameter: {0}")]
    InvalidConfig(String),
    /// CSV serialization/IO error.
    #[error("failed writing CSV output: {0}")]
    Csv(String),
    /// One or more milestone target assertions failed.
    #[error("simulation target assertion failed: {0}")]
    TargetAssertionFailed(String),
}

/// Pre-generated deterministic request item shared across all policies.
#[derive(Debug, Clone)]
struct SimRequest {
    arrival_ms: f64,
    blocks: Vec<BlockHash>,
    prompt_tokens: u32,
    output_tokens: u32,
    uncertainty: f64,
    structural_fail: bool,
    fast_passes: bool,
    strong_passes: bool,
    frontier_ttft_ms: f64,
}

/// Realistic physical fast-tier GPU replica with an exact HBM KV-block LRU cache.
struct ReplicaState {
    id: ReplicaId,
    hbm_lru: LruCache<BlockHash, ()>,
    /// Completion timestamps (ms) of active requests occupying GPU slots.
    active_finishes: Vec<f64>,
    /// Timestamp (ms) when the replica's prefill engine becomes free.
    prefill_free_at_ms: f64,
    /// Queued prefill tokens ahead of new arrivals.
    queued_prefill_tokens: Vec<(f64, u32)>,
}

impl ReplicaState {
    fn new(id: ReplicaId, hbm_blocks: usize) -> Self {
        let cap = NonZeroUsize::new(hbm_blocks.max(1)).unwrap_or(NonZeroUsize::MIN);
        Self {
            id,
            hbm_lru: LruCache::new(cap),
            active_finishes: Vec::with_capacity(64),
            prefill_free_at_ms: 0.0,
            queued_prefill_tokens: Vec::with_capacity(64),
        }
    }

    fn advance_to(&mut self, now_ms: f64) {
        self.active_finishes.retain(|&t| t > now_ms);
        self.queued_prefill_tokens.retain(|&(t, _)| t > now_ms);
    }

    fn inflight_count(&self) -> u32 {
        u32::try_from(self.active_finishes.len()).unwrap_or(u32::MAX)
    }

    fn inflight_prefill_tokens(&self, now_ms: f64) -> u32 {
        let remaining_ms = (self.prefill_free_at_ms - now_ms).max(0.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (remaining_ms / 0.095).round() as u32
        }
    }

    /// Count contiguous prefix blocks currently resident in this replica's HBM LRU cache.
    fn exact_cached_blocks(&self, blocks: &[BlockHash]) -> usize {
        let mut matched = 0_usize;
        for blk in blocks {
            if self.hbm_lru.contains(blk) {
                matched += 1;
            } else {
                break;
            }
        }
        matched
    }

    /// Execute a request on this replica, updating its HBM LRU and queuing state.
    /// Returns `(ttft_ms, matched_tokens, total_service_ms)`.
    fn execute(
        &mut self,
        now_ms: f64,
        blocks: &[BlockHash],
        prompt_tokens: u32,
        output_tokens: u32,
        kv_block_size: usize,
    ) -> (f64, u32, f64) {
        self.advance_to(now_ms);
        let matched_blocks = self.exact_cached_blocks(blocks);
        let matched_tokens = u32::try_from(matched_blocks * kv_block_size)
            .unwrap_or(prompt_tokens)
            .min(prompt_tokens);
        let uncached_tokens = prompt_tokens.saturating_sub(matched_tokens);

        // Touch/insert all prompt blocks into the replica's HBM LRU cache.
        for &blk in blocks {
            self.hbm_lru.put(blk, ());
        }

        // Physical prefill + continuous-batching queue model (calibrated to A100/H100 8B).
        let base_overhead_ms = 24.0;
        let uncached_ms_per_tok = 0.095;
        let cached_ms_per_tok = 0.004;
        let prefill_compute_ms = f64::from(uncached_tokens) * uncached_ms_per_tok
            + f64::from(matched_tokens) * cached_ms_per_tok;

        let queue_wait_ms = (self.prefill_free_at_ms - now_ms).max(0.0);
        let concurrency_penalty_ms = if self.active_finishes.len() > 6 {
            let excess = self.active_finishes.len().saturating_sub(6);
            #[allow(clippy::cast_precision_loss)]
            {
                (excess as f64) * 32.0
            }
        } else {
            0.0
        };

        let prefill_done_ms = now_ms + queue_wait_ms + prefill_compute_ms;
        self.prefill_free_at_ms = prefill_done_ms;
        self.queued_prefill_tokens
            .push((prefill_done_ms, uncached_tokens));

        let ttft_ms =
            base_overhead_ms + queue_wait_ms + prefill_compute_ms + concurrency_penalty_ms;
        let decode_ms = f64::from(output_tokens) * 7.5;
        let finish_ms = now_ms + ttft_ms + decode_ms;
        self.active_finishes.push(finish_ms);

        (ttft_ms, matched_tokens, ttft_ms + decode_ms)
    }
}

/// Generate a deterministic request trace shared verbatim by every policy.
fn generate_workload(cfg: &DiscreteSimConfig) -> Vec<SimRequest> {
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    // Pre-build 40 shared prefix families (representing system prompts / RAG corpora / agent schemas)
    // with Zipf(s = 1.05) popularity weights so the aggregate working set exceeds any single GPU's
    // HBM cache while fitting cleanly when partitioned across replicas.
    let num_prefixes = 40_usize;
    let mut zipf_cdf = Vec::with_capacity(num_prefixes);
    let mut weight_sum = 0.0_f64;
    for k in 1..=num_prefixes {
        #[allow(clippy::cast_precision_loss)]
        let w = 1.0 / (k as f64).powf(1.05);
        weight_sum += w;
        zipf_cdf.push(weight_sum);
    }
    for v in &mut zipf_cdf {
        *v /= weight_sum;
    }

    let mut prefix_tokens: Vec<Vec<u32>> = Vec::with_capacity(num_prefixes);
    for p in 0..num_prefixes {
        // Shared prefix lengths between 256 and 448 blocks (4,096 - 7,168 tokens).
        let n_blocks = rng.gen_range(256_usize..=448_usize);
        let n_toks = n_blocks * cfg.kv_block_size;
        let mut toks = Vec::with_capacity(n_toks);
        let base = u32::try_from(p + 1).unwrap_or(1) * 100_000;
        for i in 0..n_toks {
            toks.push(base + u32::try_from(i % 4096).unwrap_or(0));
        }
        prefix_tokens.push(toks);
    }

    let mut out = Vec::with_capacity(cfg.requests);
    let mut now_ms = 0.0_f64;

    for idx in 0..cfg.requests {
        let in_second_half = idx >= cfg.requests / 2;
        let (rps, hard_prob) = match cfg.workload {
            WorkloadKind::Stationary | WorkloadKind::ZeroPrefix => (8.4_f64, 0.24_f64),
            WorkloadKind::RegimeShift => {
                if in_second_half {
                    (12.6_f64, 0.48_f64)
                } else {
                    (8.4_f64, 0.22_f64)
                }
            }
        };

        // Exponential inter-arrival time (Poisson arrivals).
        let u_arr: f64 = rng.gen_range(1e-9_f64..1.0_f64);
        let inter_arrival_ms = (-u_arr.ln() / rps) * 1000.0;
        now_ms += inter_arrival_ms;

        // Build prompt token sequence and chained KV block hashes.
        let suffix_blocks = rng.gen_range(24_usize..=72_usize);
        let suffix_toks = suffix_blocks * cfg.kv_block_size;
        let unique_salt = u32::try_from(idx + 1)
            .unwrap_or(1)
            .wrapping_mul(2_654_435_761);

        let full_tokens = match cfg.workload {
            WorkloadKind::Stationary | WorkloadKind::RegimeShift => {
                let z: f64 = rng.gen();
                let family = zipf_cdf
                    .iter()
                    .position(|&c| z <= c)
                    .unwrap_or(num_prefixes - 1);
                let pref = &prefix_tokens[family];
                let mut toks = Vec::with_capacity(pref.len() + suffix_toks);
                toks.extend_from_slice(pref);
                for j in 0..suffix_toks {
                    toks.push(unique_salt ^ u32::try_from(j).unwrap_or(0));
                }
                toks
            }
            WorkloadKind::ZeroPrefix => {
                let total_blocks = rng.gen_range(160_usize..=288_usize);
                let total_toks = total_blocks * cfg.kv_block_size;
                let mut toks = Vec::with_capacity(total_toks);
                for j in 0..total_toks {
                    toks.push(unique_salt.wrapping_add(u32::try_from(j).unwrap_or(0)));
                }
                toks
            }
        };

        let blocks = hash_token_blocks(
            TokenizerFingerprint([0x5a_u8; 32]),
            &full_tokens,
            cfg.kv_block_size,
        );
        let prompt_tokens = u32::try_from(full_tokens.len()).unwrap_or(u32::MAX);
        let output_tokens = rng.gen_range(120_u32..=280_u32);

        // Latent difficulty determines fast accuracy, uncertainty score, and structural failures.
        let is_hard = rng.gen::<f64>() < hard_prob;
        let (uncertainty, structural_fail, fast_pass_prob) = if is_hard {
            let u = rng.gen_range(0.56_f64..0.97_f64);
            let sf = rng.gen::<f64>() < 0.08;
            let fp = if sf { 0.0 } else { 0.44 };
            (u, sf, fp)
        } else {
            let u = rng.gen_range(0.04_f64..0.44_f64);
            let sf = rng.gen::<f64>() < 0.005;
            let fp = if sf { 0.0 } else { 0.975 };
            (u, sf, fp)
        };

        let fast_passes = rng.gen::<f64>() < fast_pass_prob;
        let strong_passes = rng.gen::<f64>() < 0.985;
        let frontier_ttft_ms = rng.gen_range(340.0_f64..620.0_f64);

        out.push(SimRequest {
            arrival_ms: now_ms,
            blocks,
            prompt_tokens,
            output_tokens,
            uncertainty,
            structural_fail,
            fast_passes,
            strong_passes,
            frontier_ttft_ms,
        });
    }

    out
}

/// Pricing model calibrated to self-hosted 8B fast tier vs. frontier API pricing.
#[inline]
fn fast_request_cost(prompt_tokens: u32, output_tokens: u32) -> f64 {
    let in_cost = (f64::from(prompt_tokens) / 1000.0) * 0.00018;
    let out_cost = (f64::from(output_tokens) / 1000.0) * 0.00054;
    in_cost + out_cost
}

#[inline]
fn strong_request_cost(prompt_tokens: u32, output_tokens: u32) -> f64 {
    let in_cost = (f64::from(prompt_tokens) / 1000.0) * 0.0017;
    let out_cost = (f64::from(output_tokens) / 1000.0) * 0.0068;
    in_cost + out_cost
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[allow(clippy::too_many_lines)]
fn run_single_policy(
    cfg: &DiscreteSimConfig,
    policy: SimPolicy,
    stream: &[SimRequest],
) -> (PolicySummary, Vec<WindowTraceRow>) {
    let mut replicas: Vec<ReplicaState> = (0..cfg.replicas)
        .map(|i| ReplicaState::new(ReplicaId::new(format!("fast-{i}")), cfg.replica_hbm_blocks))
        .collect();

    // Real ShardedRadixIndex mirroring cluster KV cache (used by prefix-only-local & kvroute-joint).
    let radix = ShardedRadixIndex::new(cfg.kv_block_size, 16_384);
    for r in &replicas {
        radix.register_replica(r.id.clone(), cfg.replica_hbm_blocks);
    }

    // Real online PrimalDualController (used by kvroute-joint).
    let pd_params = PrimalDualParams {
        target_avg_cost_usd_per_req: Some(cfg.budget_usd),
        target_ttft_sla_ms: cfg.sla_p95_ms,
        target_ttft_violation_rate: 0.05,
        direct_strong_enabled: false,
        step_size_cost: 0.012,
        step_size_sla: 0.05,
        step_size_replica_load: 0.05,
        theta_min: 0.46,
        theta_max: 0.92,
        quality_gap_max: 1.5,
        quality_curve_exponent: 1.5,
        ..PrimalDualParams::default()
    };
    let controller = PrimalDualController::new(pd_params);

    let mut rr_cursor = 0_usize;
    let mut all_ttfts = Vec::with_capacity(stream.len());
    let mut total_cost = 0.0_f64;
    let mut total_passes = 0_usize;
    let mut total_sla_violations = 0_usize;
    let mut total_prompt_tokens = 0_u64;
    let mut total_matched_tokens = 0_u64;
    let mut total_frontier = 0_usize;

    let window_size = 250_usize.min(stream.len().max(1));
    let mut trace = Vec::new();
    let mut w_ttfts = Vec::with_capacity(window_size);
    let mut w_cost = 0.0_f64;
    let mut w_passes = 0_usize;
    let mut w_sla_viol = 0_usize;
    let mut w_prompt_toks = 0_u64;
    let mut w_matched_toks = 0_u64;
    let mut w_frontier = 0_usize;

    for (idx, req) in stream.iter().enumerate() {
        for r in &mut replicas {
            r.advance_to(req.arrival_ms);
        }

        let fast_c = fast_request_cost(req.prompt_tokens, req.output_tokens);
        let strong_c = strong_request_cost(req.prompt_tokens, req.output_tokens);

        let (req_ttft_ms, req_cost, req_passed, req_matched_toks, used_frontier) = match policy {
            SimPolicy::FrontierOnly => (
                req.frontier_ttft_ms,
                strong_c,
                req.strong_passes,
                0_u32,
                true,
            ),
            SimPolicy::FastOnlyRr => {
                let r_idx = rr_cursor % replicas.len();
                rr_cursor += 1;
                let (ttft, matched, _) = replicas[r_idx].execute(
                    req.arrival_ms,
                    &req.blocks,
                    req.prompt_tokens,
                    req.output_tokens,
                    cfg.kv_block_size,
                );
                (ttft, fast_c, req.fast_passes, matched, false)
            }
            SimPolicy::PrefixOnlyLocal => {
                let prefix_hits = radix.lookup_prefix_matches(&req.blocks);
                let mut best_idx = 0_usize;
                let mut best_toks = 0_u32;
                for (i, r) in replicas.iter().enumerate() {
                    let m = prefix_hits
                        .iter()
                        .find(|(rid, _)| rid == &r.id)
                        .map_or(0, |(_, tc)| tc.0);
                    if m > best_toks || (m == best_toks && i == (rr_cursor % replicas.len())) {
                        best_toks = m;
                        best_idx = i;
                    }
                }
                rr_cursor += 1;
                let (ttft, hit_toks, _) = replicas[best_idx].execute(
                    req.arrival_ms,
                    &req.blocks,
                    req.prompt_tokens,
                    req.output_tokens,
                    cfg.kv_block_size,
                );
                radix.insert_blocks(&replicas[best_idx].id, &req.blocks);
                (ttft, fast_c, req.fast_passes, hit_toks, false)
            }
            SimPolicy::CascadeRr => {
                let r_idx = rr_cursor % replicas.len();
                rr_cursor += 1;
                let (fast_ttft, matched, _) = replicas[r_idx].execute(
                    req.arrival_ms,
                    &req.blocks,
                    req.prompt_tokens,
                    req.output_tokens,
                    cfg.kv_block_size,
                );
                let escalate = req.structural_fail || req.uncertainty >= 0.52;
                if escalate {
                    // Cascade pays fast attempt + frontier retry TTFT and cost.
                    let total_ttft = fast_ttft + req.frontier_ttft_ms * 0.55;
                    (
                        total_ttft,
                        fast_c + strong_c,
                        req.strong_passes,
                        matched,
                        true,
                    )
                } else {
                    (fast_ttft, fast_c, req.fast_passes, matched, false)
                }
            }
            SimPolicy::KvrouteJoint => {
                let prefix_hits = radix.lookup_prefix_matches(&req.blocks);
                // Balanced round-robin tie-break rotation so cold prefixes distribute evenly
                // across replicas' HBM caches instead of hashing multiple hot families onto one node.
                let start_idx = rr_cursor % replicas.len();
                rr_cursor += 1;
                let candidates: Vec<FastReplicaCandidate> = (0..replicas.len())
                    .map(|offset| {
                        let r = &replicas[(start_idx + offset) % replicas.len()];
                        let m = prefix_hits
                            .iter()
                            .find(|(rid, _)| rid == &r.id)
                            .map_or(0, |(_, tc)| tc.0);
                        FastReplicaCandidate {
                            replica_id: r.id.clone(),
                            matched_tokens: TokenCount(m),
                            inflight_requests: r.inflight_count() as usize,
                            max_inflight: 16,
                            inflight_prefill_tokens: r.inflight_prefill_tokens(req.arrival_ms),
                            uncached_ms_per_token: 0.095,
                            cached_ms_per_token: 0.004,
                            base_overhead_ms: 24.0,
                        }
                    })
                    .collect();

                let strong_cand = StrongCandidate {
                    backend_id: ReplicaId::new("frontier"),
                    estimated_ttft_ms: req.frontier_ttft_ms,
                    estimated_cost_usd: Usd(strong_c),
                };

                let decision = controller.select_stage1(
                    TokenCount(req.prompt_tokens),
                    Usd(fast_c),
                    0.0,
                    &candidates,
                    Some(&strong_cand),
                );

                match decision {
                    Some(Stage1Decision::StrongDirect { .. }) => {
                        controller.update_on_completion(
                            Usd(strong_c),
                            Millis(req.frontier_ttft_ms),
                            None,
                            None,
                        );
                        (
                            req.frontier_ttft_ms,
                            strong_c,
                            req.strong_passes,
                            0_u32,
                            true,
                        )
                    }
                    Some(Stage1Decision::Fast { replica_id, .. }) => {
                        let r_idx = replicas
                            .iter()
                            .position(|r| r.id == replica_id)
                            .unwrap_or(0);
                        let (fast_ttft, hit_toks, _) = replicas[r_idx].execute(
                            req.arrival_ms,
                            &req.blocks,
                            req.prompt_tokens,
                            req.output_tokens,
                            cfg.kv_block_size,
                        );
                        radix.insert_blocks(&replicas[r_idx].id, &req.blocks);

                        let s2 = controller.decide_stage2(
                            req.uncertainty,
                            !req.structural_fail,
                            if req.structural_fail {
                                Some(EscalationReason::SchemaInvalid)
                            } else {
                                None
                            },
                            Usd(strong_c),
                            fast_ttft,
                            req.frontier_ttft_ms * 0.45,
                        );

                        let load_ratio = f64::from(replicas[r_idx].inflight_count()) / 16.0;
                        if s2.escalate {
                            let total_ttft = fast_ttft + req.frontier_ttft_ms * 0.45;
                            let realized_cost = fast_c + strong_c;
                            controller.update_on_completion(
                                Usd(realized_cost),
                                Millis(total_ttft),
                                Some(&replica_id),
                                Some(load_ratio),
                            );
                            (total_ttft, realized_cost, req.strong_passes, hit_toks, true)
                        } else {
                            controller.update_on_completion(
                                Usd(fast_c),
                                Millis(fast_ttft),
                                Some(&replica_id),
                                Some(load_ratio),
                            );
                            (fast_ttft, fast_c, req.fast_passes, hit_toks, false)
                        }
                    }
                    None => (
                        req.frontier_ttft_ms,
                        strong_c,
                        req.strong_passes,
                        0_u32,
                        true,
                    ),
                }
            }
        };

        let violated = req_ttft_ms > cfg.sla_p95_ms;
        all_ttfts.push(req_ttft_ms);
        total_cost += req_cost;
        if req_passed {
            total_passes += 1;
        }
        if violated {
            total_sla_violations += 1;
        }
        total_prompt_tokens += u64::from(req.prompt_tokens);
        total_matched_tokens += u64::from(req_matched_toks);
        if used_frontier {
            total_frontier += 1;
        }

        // Accumulate window telemetry.
        w_ttfts.push(req_ttft_ms);
        w_cost += req_cost;
        if req_passed {
            w_passes += 1;
        }
        if violated {
            w_sla_viol += 1;
        }
        w_prompt_toks += u64::from(req.prompt_tokens);
        w_matched_toks += u64::from(req_matched_toks);
        if used_frontier {
            w_frontier += 1;
        }

        if w_ttfts.len() == window_size || idx + 1 == stream.len() {
            w_ttfts.sort_by(f64::total_cmp);
            #[allow(clippy::cast_precision_loss)]
            let wn = w_ttfts.len() as f64;
            let snap = controller.snapshot();
            let theta = snap.last_theta;
            #[allow(clippy::cast_precision_loss)]
            let w_hit = if w_prompt_toks > 0 {
                (w_matched_toks as f64) / (w_prompt_toks as f64)
            } else {
                0.0
            };
            #[allow(clippy::cast_precision_loss)]
            trace.push(WindowTraceRow {
                policy: policy.as_str().to_string(),
                workload: cfg.workload.as_str().to_string(),
                request_end: idx + 1,
                avg_cost_usd: w_cost / wn,
                pass_rate: (w_passes as f64) / wn,
                ttft_p95_ms: percentile(&w_ttfts, 0.95),
                ttft_p99_ms: percentile(&w_ttfts, 0.99),
                sla_violation_rate: (w_sla_viol as f64) / wn,
                prefix_hit_rate: w_hit,
                frontier_rate: (w_frontier as f64) / wn,
                lambda_cost: snap.lambda_cost,
                lambda_sla: snap.lambda_sla,
                theta,
            });
            w_ttfts.clear();
            w_cost = 0.0;
            w_passes = 0;
            w_sla_viol = 0;
            w_prompt_toks = 0;
            w_matched_toks = 0;
            w_frontier = 0;
        }
    }

    all_ttfts.sort_by(f64::total_cmp);
    #[allow(clippy::cast_precision_loss)]
    let n = stream.len().max(1) as f64;
    #[allow(clippy::cast_precision_loss)]
    let prefix_hit_rate = if total_prompt_tokens > 0 {
        (total_matched_tokens as f64) / (total_prompt_tokens as f64)
    } else {
        0.0
    };
    let snap = controller.snapshot();
    let final_theta = snap.last_theta;

    #[allow(clippy::cast_precision_loss)]
    let summary = PolicySummary {
        policy: policy.as_str().to_string(),
        workload: cfg.workload.as_str().to_string(),
        seed: cfg.seed,
        replicas: cfg.replicas,
        requests: stream.len(),
        avg_cost_usd: total_cost / n,
        total_cost_usd: total_cost,
        pass_rate: (total_passes as f64) / n,
        ttft_p50_ms: percentile(&all_ttfts, 0.50),
        ttft_p95_ms: percentile(&all_ttfts, 0.95),
        ttft_p99_ms: percentile(&all_ttfts, 0.99),
        sla_violation_rate: (total_sla_violations as f64) / n,
        prefix_hit_rate,
        frontier_rate: (total_frontier as f64) / n,
        final_lambda_cost: snap.lambda_cost,
        final_lambda_sla: snap.lambda_sla,
        final_theta,
    };

    (summary, trace)
}

/// Run all five policies on the same deterministic workload and return the structured report.
pub fn run_discrete_sim(cfg: &DiscreteSimConfig) -> Result<DiscreteSimReport, SimError> {
    if cfg.replicas == 0 {
        return Err(SimError::InvalidConfig("replicas must be >= 1".to_string()));
    }
    if cfg.requests == 0 {
        return Err(SimError::InvalidConfig("requests must be >= 1".to_string()));
    }
    if !cfg.budget_usd.is_finite() || cfg.budget_usd <= 0.0 {
        return Err(SimError::InvalidConfig(
            "budget_usd must be finite and > 0".to_string(),
        ));
    }
    if !cfg.sla_p95_ms.is_finite() || cfg.sla_p95_ms <= 0.0 {
        return Err(SimError::InvalidConfig(
            "sla_p95_ms must be finite and > 0".to_string(),
        ));
    }

    let stream = generate_workload(cfg);
    let mut summaries = Vec::with_capacity(SimPolicy::ALL.len());
    let mut trace = Vec::new();

    for policy in SimPolicy::ALL {
        let (summary, mut policy_trace) = run_single_policy(cfg, policy, &stream);
        summaries.push(summary);
        trace.append(&mut policy_trace);
    }

    Ok(DiscreteSimReport {
        config: cfg.clone(),
        summaries,
        trace,
    })
}

/// Verify the M2 quantitative regression targets on a stationary (`W1`) report.
///
/// Checks:
/// 1. `kvroute-joint` reduces average cost by >= 50% vs `frontier-only`
///    while keeping quality pass rate within <= 1.5 percentage points.
/// 2. `kvroute-joint` reduces p99 TTFT by >= 45% vs `cascade-rr`.
/// 3. `kvroute-joint` keeps realized average cost within <= budget (+5% tolerance).
/// 4. `kvroute-joint` keeps realized SLA violation rate <= 0.07 (target 0.05 + 2 pp).
pub fn assert_milestone_targets(report: &DiscreteSimReport) -> Result<(), SimError> {
    let find = |name: &str| {
        report
            .summaries
            .iter()
            .find(|s| s.policy == name)
            .ok_or_else(|| SimError::TargetAssertionFailed(format!("missing policy {name}")))
    };

    let frontier = find(SimPolicy::FrontierOnly.as_str())?;
    let cascade_rr = find(SimPolicy::CascadeRr.as_str())?;
    let joint = find(SimPolicy::KvrouteJoint.as_str())?;

    let cost_reduction = 1.0 - (joint.avg_cost_usd / frontier.avg_cost_usd.max(1e-9));
    if cost_reduction < 0.50 {
        return Err(SimError::TargetAssertionFailed(format!(
            "cost reduction vs frontier-only was {:.1}% (expected >= 50.0%)",
            cost_reduction * 100.0
        )));
    }

    let pass_gap_pp = (frontier.pass_rate - joint.pass_rate) * 100.0;
    if pass_gap_pp > 1.5 {
        return Err(SimError::TargetAssertionFailed(format!(
            "quality pass gap vs frontier-only was {pass_gap_pp:.2} pp (expected <= 1.50 pp)"
        )));
    }

    let ttft_p99_reduction = 1.0 - (joint.ttft_p99_ms / cascade_rr.ttft_p99_ms.max(1e-9));
    if ttft_p99_reduction < 0.45 {
        return Err(SimError::TargetAssertionFailed(format!(
            "p99 TTFT reduction vs cascade-rr was {:.1}% (expected >= 45.0%)",
            ttft_p99_reduction * 100.0
        )));
    }

    let max_budget = report.config.budget_usd * 1.05;
    if joint.avg_cost_usd > max_budget {
        return Err(SimError::TargetAssertionFailed(format!(
            "realized avg cost ${:.5} exceeded budget ${:.5} (+5% cap ${max_budget:.5})",
            joint.avg_cost_usd, report.config.budget_usd
        )));
    }

    if joint.sla_violation_rate > 0.07 {
        return Err(SimError::TargetAssertionFailed(format!(
            "SLA violation rate {:.2}% exceeded 7.00% cap",
            joint.sla_violation_rate * 100.0
        )));
    }

    Ok(())
}

/// Write summary rows to a CSV file.
pub fn write_summary_csv(path: &Path, summaries: &[PolicySummary]) -> Result<(), SimError> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| SimError::Csv(e.to_string()))?;
    for row in summaries {
        wtr.serialize(row)
            .map_err(|e| SimError::Csv(e.to_string()))?;
    }
    wtr.flush().map_err(|e| SimError::Csv(e.to_string()))
}

/// Write windowed trajectory rows to a CSV file.
pub fn write_trace_csv(path: &Path, trace: &[WindowTraceRow]) -> Result<(), SimError> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| SimError::Csv(e.to_string()))?;
    for row in trace {
        wtr.serialize(row)
            .map_err(|e| SimError::Csv(e.to_string()))?;
    }
    wtr.flush().map_err(|e| SimError::Csv(e.to_string()))
}

/// Render a compact Markdown comparison table from a discrete-event report.
#[must_use]
pub fn format_markdown_table(report: &DiscreteSimReport) -> String {
    let mut out = String::new();
    out.push_str("| Policy | Avg Cost | Pass Rate | p50 TTFT | p95 TTFT | p99 TTFT | SLA Viol | Prefix Hit | Frontier % |\n");
    out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for s in &report.summaries {
        use std::fmt::Write as _;
        let _ = writeln!(
            out,
            "| `{}` | ${:.5} | {:.2}% | {:.1} ms | {:.1} ms | {:.1} ms | {:.2}% | {:.1}% | {:.1}% |",
            s.policy,
            s.avg_cost_usd,
            s.pass_rate * 100.0,
            s.ttft_p50_ms,
            s.ttft_p95_ms,
            s.ttft_p99_ms,
            s.sla_violation_rate * 100.0,
            s.prefix_hit_rate * 100.0,
            s.frontier_rate * 100.0
        );
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn stationary_sim_passes_all_milestone_targets_deterministically() {
        let cfg = DiscreteSimConfig {
            seed: 42,
            replicas: 4,
            requests: 4_000,
            budget_usd: 0.0045,
            sla_p95_ms: 850.0,
            workload: WorkloadKind::Stationary,
            ..DiscreteSimConfig::default()
        };
        let r1 = run_discrete_sim(&cfg).unwrap();
        let r2 = run_discrete_sim(&cfg).unwrap();

        assert_milestone_targets(&r1).unwrap();
        // Bit-for-bit determinism across repeated runs with identical seed.
        for (a, b) in r1.summaries.iter().zip(r2.summaries.iter()) {
            assert_eq!(a.policy, b.policy);
            assert!((a.avg_cost_usd - b.avg_cost_usd).abs() < 1e-12);
            assert!((a.ttft_p99_ms - b.ttft_p99_ms).abs() < 1e-12);
        }
    }

    #[test]
    fn regime_shift_adapts_dual_variables_without_divergence() {
        let cfg = DiscreteSimConfig {
            seed: 7,
            replicas: 4,
            requests: 4_000,
            budget_usd: 0.0048,
            sla_p95_ms: 950.0,
            workload: WorkloadKind::RegimeShift,
            ..DiscreteSimConfig::default()
        };
        let report = run_discrete_sim(&cfg).unwrap();
        let joint = report
            .summaries
            .iter()
            .find(|s| s.policy == SimPolicy::KvrouteJoint.as_str())
            .unwrap();
        assert!(joint.final_lambda_cost.is_finite());
        assert!(joint.final_lambda_sla.is_finite());
        assert!(joint.avg_cost_usd <= cfg.budget_usd * 1.15);
    }

    #[test]
    fn zero_prefix_negative_control_does_not_regress_latency_vs_cascade_rr() {
        let cfg = DiscreteSimConfig {
            seed: 99,
            replicas: 4,
            requests: 2_000,
            budget_usd: 0.0045,
            sla_p95_ms: 850.0,
            workload: WorkloadKind::ZeroPrefix,
            ..DiscreteSimConfig::default()
        };
        let report = run_discrete_sim(&cfg).unwrap();
        let joint = report
            .summaries
            .iter()
            .find(|s| s.policy == SimPolicy::KvrouteJoint.as_str())
            .unwrap();
        let cascade_rr = report
            .summaries
            .iter()
            .find(|s| s.policy == SimPolicy::CascadeRr.as_str())
            .unwrap();
        assert!(joint.prefix_hit_rate < 0.02);
        assert!(joint.ttft_p95_ms <= cascade_rr.ttft_p95_ms * 1.05);
    }
}

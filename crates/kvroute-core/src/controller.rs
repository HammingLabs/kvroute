//! Online Primal-Dual / Lagrangian controller for joint KV-affinity and cascade SLA/budget control.

use crate::types::{EscalationReason, Millis, ReplicaId, TokenCount, Usd};
use parking_lot::RwLock;
use std::collections::HashMap;

/// Controller hyperparameters mirroring `ControllerConfig` without config-crate dependency.
#[derive(Debug, Clone)]
pub struct PrimalDualParams {
    /// Optional target average USD cost ceiling per request (`B_budget`).
    pub target_avg_cost_usd_per_req: Option<f64>,
    /// Target TTFT SLA threshold in milliseconds (`S_ttft`).
    pub target_ttft_sla_ms: f64,
    /// Target tail violation probability (`alpha_sla = 0.05` for p95).
    pub target_ttft_violation_rate: f64,
    /// Whether Stage 1 may directly route to strong tier when Lagrangian utility favors it.
    pub direct_strong_enabled: bool,
    /// Normalized dual step size for cost (`eta_c`).
    pub step_size_cost: f64,
    /// Dual step size for SLA (`eta_s`).
    pub step_size_sla: f64,
    /// Dual step size for per-replica load anti-herding (`eta_mu`).
    pub step_size_replica_load: f64,
    /// Upper clamp for `lambda_cost`.
    pub lambda_cost_max: f64,
    /// Upper clamp for `lambda_sla`.
    pub lambda_sla_max: f64,
    /// Upper clamp for `mu_r`.
    pub mu_replica_max: f64,
    /// Lower bound on dynamic escalation threshold `theta_t`.
    pub theta_min: f64,
    /// Upper bound on dynamic escalation threshold `theta_t`.
    pub theta_max: f64,
    /// Maximum quality lift `Delta Q_max` from strong vs. fast model.
    pub quality_gap_max: f64,
    /// Calibration exponent `kappa` in `Delta Q(u) = Delta Q_max * u^kappa`.
    pub quality_curve_exponent: f64,
    /// Target replica concurrency utilization (`rho_target`, default 0.80).
    pub target_replica_utilization: f64,
}

impl Default for PrimalDualParams {
    fn default() -> Self {
        Self {
            target_avg_cost_usd_per_req: Some(0.0045),
            target_ttft_sla_ms: 850.0,
            target_ttft_violation_rate: 0.05,
            direct_strong_enabled: false,
            step_size_cost: 0.025,
            step_size_sla: 0.08,
            step_size_replica_load: 0.06,
            lambda_cost_max: 50.0,
            lambda_sla_max: 50.0,
            mu_replica_max: 25.0,
            theta_min: 0.10,
            theta_max: 0.92,
            quality_gap_max: 1.0,
            quality_curve_exponent: 1.5,
            target_replica_utilization: 0.80,
        }
    }
}

/// Live per-replica load and prefix-match snapshot supplied to Stage-1 scoring.
#[derive(Debug, Clone)]
pub struct FastReplicaCandidate {
    /// Replica identifier.
    pub replica_id: ReplicaId,
    /// Matched warm KV-cache tokens from the Radix index (`m_t(r)`).
    pub matched_tokens: TokenCount,
    /// Currently inflight requests on this replica (`I_r`).
    pub inflight_requests: usize,
    /// Maximum soft concurrency target (`max_inflight`).
    pub max_inflight: usize,
    /// Estimated queued uncached prefill tokens ahead on this replica (`P_r`).
    pub inflight_prefill_tokens: u32,
    /// Estimated uncached prefill latency in ms/token (`alpha_r`).
    pub uncached_ms_per_token: f64,
    /// Estimated cached prefix latency in ms/token (`beta_r`).
    pub cached_ms_per_token: f64,
    /// Base network/scheduler overhead in ms (`t_0(r)`).
    pub base_overhead_ms: f64,
}

/// Summary of the strong/frontier backend for Stage-1 and Stage-2 economics.
#[derive(Debug, Clone)]
pub struct StrongCandidate {
    /// Strong backend identifier.
    pub backend_id: ReplicaId,
    /// Estimated TTFT in ms for strong tier.
    pub estimated_ttft_ms: f64,
    /// Estimated total USD cost for this request on strong tier.
    pub estimated_cost_usd: Usd,
}

/// Output of Stage-1 joint replica/tier selection.
#[derive(Debug, Clone)]
pub enum Stage1Decision {
    /// Route to the optimal fast-tier replica `r*`.
    Fast {
        /// Selected fast replica.
        replica_id: ReplicaId,
        /// Predicted fast TTFT in ms.
        predicted_ttft_ms: Millis,
        /// Matched prefix tokens on `replica_id`.
        matched_tokens: TokenCount,
        /// Utility score `U_t(r*)`.
        utility: f64,
    },
    /// Route directly to strong/frontier tier in Stage 1.
    StrongDirect {
        /// Selected strong backend.
        backend_id: ReplicaId,
        /// Predicted strong TTFT in ms.
        predicted_ttft_ms: Millis,
        /// Utility score `U_t(f*)`.
        utility: f64,
    },
}

/// Output of Stage-2 confidence/structural cascade decision.
#[derive(Debug, Clone, Copy)]
pub struct Stage2Decision {
    /// True if request should escalate to strong tier.
    pub escalate: bool,
    /// Reason for escalation (if `escalate == true`).
    pub reason: Option<EscalationReason>,
    /// Dynamic threshold `theta_t` used for this decision.
    pub threshold_theta: f64,
    /// Current `lambda_cost` snapshot.
    pub lambda_cost: f64,
    /// Current `lambda_sla` snapshot.
    pub lambda_sla: f64,
}

/// Observable snapshot of online dual variables for telemetry & debug headers.
#[derive(Debug, Clone)]
pub struct DualSnapshot {
    /// Current cost shadow price `lambda_cost`.
    pub lambda_cost: f64,
    /// Current SLA shadow price `lambda_sla`.
    pub lambda_sla: f64,
    /// Current per-replica anti-herding shadow prices `mu_r`.
    pub mu_replicas: HashMap<ReplicaId, f64>,
    /// Most recent Stage-2 dynamic threshold `theta_t`.
    pub last_theta: f64,
}

#[derive(Debug)]
struct InnerState {
    lambda_cost: f64,
    lambda_sla: f64,
    mu_replicas: HashMap<ReplicaId, f64>,
    last_theta: f64,
}

/// Thread-safe online Primal-Dual / Lagrangian routing controller.
#[derive(Debug)]
pub struct PrimalDualController {
    params: PrimalDualParams,
    state: RwLock<InnerState>,
}

impl PrimalDualController {
    /// Initialize controller with zero initial dual prices and midpoint threshold.
    pub fn new(params: PrimalDualParams) -> Self {
        let init_theta = 0.5 * (params.theta_min + params.theta_max);
        Self {
            params,
            state: RwLock::new(InnerState {
                lambda_cost: 0.0,
                lambda_sla: 0.0,
                mu_replicas: HashMap::new(),
                last_theta: init_theta,
            }),
        }
    }

    /// Borrow immutable controller hyperparameters.
    pub const fn params(&self) -> &PrimalDualParams {
        &self.params
    }

    /// Snapshot current dual shadow prices.
    pub fn snapshot(&self) -> DualSnapshot {
        let g = self.state.read();
        DualSnapshot {
            lambda_cost: g.lambda_cost,
            lambda_sla: g.lambda_sla,
            mu_replicas: g.mu_replicas.clone(),
            last_theta: g.last_theta,
        }
    }

    /// Smooth logistic SLA violation probability `sigma((ttft - S_ttft) / tau_sla)`.
    pub fn smooth_sla_penalty(&self, predicted_ttft_ms: f64) -> f64 {
        let s = self.params.target_ttft_sla_ms.max(1.0);
        let tau = (0.1 * s).max(1.0);
        let z = ((predicted_ttft_ms - s) / tau).clamp(-40.0, 40.0);
        1.0 / (1.0 + (-z).exp())
    }

    /// Stage 1: Select optimal healthy fast replica `r*` (or direct strong backend if enabled).
    #[allow(clippy::too_many_arguments)]
    pub fn select_stage1(
        &self,
        prompt_tokens: TokenCount,
        fast_cost_usd: Usd,
        buffer_delay_ms: f64,
        fast_candidates: &[FastReplicaCandidate],
        strong_candidate: Option<&StrongCandidate>,
    ) -> Option<Stage1Decision> {
        let guard = self.state.read();
        let lambda_cost = guard.lambda_cost;
        let lambda_sla = guard.lambda_sla;
        let budget_scale = self
            .params
            .target_avg_cost_usd_per_req
            .unwrap_or(0.005)
            .max(1e-6);

        let mut best_fast: Option<Stage1Decision> = None;
        let mut best_fast_u = f64::NEG_INFINITY;

        for cand in fast_candidates {
            let matched = cand.matched_tokens.0.min(prompt_tokens.0);
            let miss = prompt_tokens.0.saturating_sub(matched);
            let queue_ms = cand.uncached_ms_per_token * f64::from(cand.inflight_prefill_tokens);
            let prefill_ms = cand.uncached_ms_per_token * f64::from(miss)
                + cand.cached_ms_per_token * f64::from(matched);
            let pred_ttft =
                (queue_ms + cand.base_overhead_ms + prefill_ms + buffer_delay_ms).max(0.0);
            let v_hat = self.smooth_sla_penalty(pred_ttft);

            let mu_r = guard
                .mu_replicas
                .get(&cand.replica_id)
                .copied()
                .unwrap_or(0.0);
            let util_now = (cand.inflight_requests as f64) / (cand.max_inflight.max(1) as f64);
            let miss_load = (f64::from(miss) + 16.0) / 4096.0;

            // Normalized cost penalty + SLA penalty + replica anti-herding load penalty +
            // cluster HBM miss-compute externality (prevents spilling a warm prefix to a cold
            // replica and thrashing its HBM cache just to save a few ms of transient queue wait).
            let ttft_term = 0.45 * (pred_ttft / self.params.target_ttft_sla_ms.max(1.0));
            let miss_externality = 0.26 * miss_load;
            let u_r = 0.80
                - lambda_cost * (fast_cost_usd.0 / budget_scale)
                - (lambda_sla + 0.30) * v_hat
                - (mu_r + 0.03) * util_now
                - miss_externality
                - ttft_term;

            if u_r > best_fast_u {
                best_fast_u = u_r;
                best_fast = Some(Stage1Decision::Fast {
                    replica_id: cand.replica_id.clone(),
                    predicted_ttft_ms: Millis(pred_ttft),
                    matched_tokens: TokenCount(matched),
                    utility: u_r,
                });
            }
        }

        if let Some(strong) = strong_candidate {
            if best_fast.is_none() || self.params.direct_strong_enabled {
                let v_strong = self.smooth_sla_penalty(strong.estimated_ttft_ms);
                let u_strong = (0.80 + self.params.quality_gap_max)
                    - lambda_cost * (strong.estimated_cost_usd.0 / budget_scale)
                    - (lambda_sla + 0.25) * v_strong;
                if best_fast.is_none() || u_strong > best_fast_u {
                    return Some(Stage1Decision::StrongDirect {
                        backend_id: strong.backend_id.clone(),
                        predicted_ttft_ms: Millis(strong.estimated_ttft_ms),
                        utility: u_strong,
                    });
                }
            }
        }

        best_fast
    }

    /// Compute the live Stage-2 escalation threshold `theta_t in [theta_min, theta_max]`.
    pub fn compute_threshold(&self, delta_cost_usd: Usd, delta_sla_risk: f64) -> (f64, f64, f64) {
        let g = self.state.read();
        let lc = g.lambda_cost;
        let ls = g.lambda_sla;
        drop(g);

        let budget_scale = self
            .params
            .target_avg_cost_usd_per_req
            .unwrap_or(0.005)
            .max(1e-6);
        let norm_delta_c = (delta_cost_usd.0 / budget_scale).max(0.0);
        let rhs = (lc * norm_delta_c + ls * delta_sla_risk.max(0.0)).max(0.0);
        let q_max = self.params.quality_gap_max.max(1e-6);
        let kappa = self.params.quality_curve_exponent.max(1e-6);

        let raw_theta = if rhs <= 0.0 {
            self.params.theta_min
        } else {
            (rhs / q_max).powf(1.0 / kappa)
        };
        let clamped = if raw_theta.is_finite() {
            raw_theta.clamp(self.params.theta_min, self.params.theta_max)
        } else {
            self.params.theta_max
        };
        (clamped, lc, ls)
    }

    /// Stage 2: Decide whether to accept fast-tier output or escalate to strong tier.
    pub fn decide_stage2(
        &self,
        uncertainty: f64,
        structural_valid: bool,
        structural_failure_reason: Option<EscalationReason>,
        delta_cost_usd: Usd,
        elapsed_fast_ms: f64,
        estimated_strong_ttft_ms: f64,
    ) -> Stage2Decision {
        let v_fast = self.smooth_sla_penalty(elapsed_fast_ms);
        let v_cascade = self.smooth_sla_penalty(elapsed_fast_ms + estimated_strong_ttft_ms);
        let delta_v = (v_cascade - v_fast).max(0.0);

        let (theta, lc, ls) = self.compute_threshold(delta_cost_usd, delta_v);
        self.state.write().last_theta = theta;

        // Hard structural failures escalate immediately unless cost dual is completely saturated
        let hard_budget_lock = lc >= self.params.lambda_cost_max * 0.999;
        if !structural_valid && !hard_budget_lock {
            return Stage2Decision {
                escalate: true,
                reason: structural_failure_reason.or(Some(EscalationReason::SchemaInvalid)),
                threshold_theta: theta,
                lambda_cost: lc,
                lambda_sla: ls,
            };
        }

        let u_clean = if uncertainty.is_finite() {
            uncertainty.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if u_clean > theta {
            Stage2Decision {
                escalate: true,
                reason: Some(EscalationReason::Entropy),
                threshold_theta: theta,
                lambda_cost: lc,
                lambda_sla: ls,
            }
        } else {
            Stage2Decision {
                escalate: false,
                reason: None,
                threshold_theta: theta,
                lambda_cost: lc,
                lambda_sla: ls,
            }
        }
    }

    /// Online projected subgradient dual update invoked upon request completion.
    pub fn update_on_completion(
        &self,
        realized_cost_usd: Usd,
        realized_ttft_ms: Millis,
        replica_id: Option<&ReplicaId>,
        replica_utilization: Option<f64>,
    ) {
        let mut g = self.state.write();

        // 1. Cost dual update (normalized by target budget so step size is scale-invariant)
        if let Some(budget) = self.params.target_avg_cost_usd_per_req {
            if budget > 0.0 && realized_cost_usd.0.is_finite() {
                let subgrad = (realized_cost_usd.0 - budget) / budget;
                let next = g.lambda_cost + self.params.step_size_cost * subgrad;
                g.lambda_cost = next.clamp(0.0, self.params.lambda_cost_max);
            }
        }

        // 2. Tail-latency SLA dual update
        if realized_ttft_ms.0.is_finite() {
            let violated = if realized_ttft_ms.0 > self.params.target_ttft_sla_ms {
                1.0
            } else {
                0.0
            };
            let subgrad = violated - self.params.target_ttft_violation_rate;
            let next = g.lambda_sla + self.params.step_size_sla * subgrad;
            g.lambda_sla = next.clamp(0.0, self.params.lambda_sla_max);
        }

        // 3. Per-replica load anti-herding dual update
        if let (Some(rep_id), Some(util)) = (replica_id, replica_utilization) {
            if util.is_finite() {
                let entry = g.mu_replicas.entry(rep_id.clone()).or_insert(0.0);
                let subgrad = util - self.params.target_replica_utilization;
                *entry = (*entry + self.params.step_size_replica_load * subgrad)
                    .clamp(0.0, self.params.mu_replica_max);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn stage1_prefers_warm_prefix_replica_when_loads_are_equal() {
        let ctrl = PrimalDualController::new(PrimalDualParams::default());
        let cands = vec![
            FastReplicaCandidate {
                replica_id: ReplicaId::new("cold"),
                matched_tokens: TokenCount(0),
                inflight_requests: 2,
                max_inflight: 64,
                inflight_prefill_tokens: 0,
                uncached_ms_per_token: 0.12,
                cached_ms_per_token: 0.005,
                base_overhead_ms: 25.0,
            },
            FastReplicaCandidate {
                replica_id: ReplicaId::new("warm"),
                matched_tokens: TokenCount(12_000),
                inflight_requests: 2,
                max_inflight: 64,
                inflight_prefill_tokens: 0,
                uncached_ms_per_token: 0.12,
                cached_ms_per_token: 0.005,
                base_overhead_ms: 25.0,
            },
        ];
        let dec = ctrl
            .select_stage1(TokenCount(14_000), Usd(0.0018), 40.0, &cands, None)
            .unwrap();
        assert!(matches!(
            dec,
            Stage1Decision::Fast { ref replica_id, .. } if replica_id.as_str() == "warm"
        ));
    }

    #[test]
    fn budget_convergence_on_stationary_stream() {
        let params = PrimalDualParams {
            target_avg_cost_usd_per_req: Some(0.0045),
            step_size_cost: 0.08,
            ..PrimalDualParams::default()
        };
        let ctrl = PrimalDualController::new(params);
        let mut total_cost = 0.0;
        let steps = 2000_usize;

        for t in 0..steps {
            // Deterministic uniform uncertainty in [0, 1)
            let u = ((t * 7919) % 1000) as f64 / 1000.0;
            let dec = ctrl.decide_stage2(u, true, None, Usd(0.015), 120.0, 220.0);
            let cost = if dec.escalate { 0.016 } else { 0.001 };
            total_cost += cost;
            ctrl.update_on_completion(Usd(cost), Millis(200.0), None, None);
        }
        let avg_cost = total_cost / (steps as f64);
        assert!(
            (avg_cost - 0.0045).abs() <= 0.0005,
            "expected avg_cost near 0.0045, got {avg_cost:.5}"
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        #[test]
        fn dual_variables_and_threshold_stay_strictly_bounded_and_finite(
            events in prop::collection::vec((0.0_f64..0.05, 10.0_f64..3000.0, 0.0_f64..2.0), 1..100)
        ) {
            let params = PrimalDualParams::default();
            let ctrl = PrimalDualController::new(params.clone());
            let r0 = ReplicaId::new("r0");

            for (cost, ttft, util) in events {
                ctrl.update_on_completion(Usd(cost), Millis(ttft), Some(&r0), Some(util));
                let snap = ctrl.snapshot();
                prop_assert!(snap.lambda_cost.is_finite());
                prop_assert!(snap.lambda_sla.is_finite());
                prop_assert!((0.0..=params.lambda_cost_max).contains(&snap.lambda_cost));
                prop_assert!((0.0..=params.lambda_sla_max).contains(&snap.lambda_sla));

                let (theta, _, _) = ctrl.compute_threshold(Usd(0.012), 0.15);
                prop_assert!(theta.is_finite());
                prop_assert!((params.theta_min..=params.theta_max).contains(&theta));
            }
        }
    }
}

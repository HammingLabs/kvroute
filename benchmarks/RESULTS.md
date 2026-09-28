# Benchmark Results (`kvroute` v0.1.0)

All measurements below are reproducible from this repository via `./benchmarks/run_benchmarks.sh` without cloud GPUs. Three benchmark methodologies are reported separately and clearly labeled:

1. **Deterministic Multi-Replica HBM KV-Cache Simulation** (`kvroute sim --mode discrete`, seeded `ChaCha8Rng`, exact per-replica `LruCache` KV-block eviction, continuous-batching prefill queuing).
2. **Core Data-Plane Microbenchmarks** (`cargo bench -p kvroute-core --bench core_bench` on Apple Silicon, `rustc 1.88.0`, release profile).
3. **Live Loopback HTTP/SSE Proxy Overhead** (`kvroute serve` forwarding 1,000 concurrent JSON and SSE requests to live loopback mock replicas via `kvroute bench`).

Note: Live multi-GPU vLLM measurements are intentionally omitted from this table until run on dedicated GPU hardware; use `benchmarks/vllm_cluster_setup.sh` to reproduce on a 4-GPU A100/H100 node.

---

## 1. W1 — Stationary Shared-Prefix Workload (Deterministic Simulation)

Parameters: `seed=42`, `replicas=4`, `requests=10000`, `40` Zipf(1.05) shared prefix families (`4,096–7,168` prefix tokens + unique suffix), `4,200` KV blocks/replica HBM LRU (`16` tokens/block), `8.4 RPS`, `24%` hard queries, budget target `$0.0045/req`, p95 TTFT SLA `850 ms`. Raw artifacts: [w1_stationary_summary.csv](w1_stationary_summary.csv), [w1_stationary_trace.csv](w1_stationary_trace.csv).

| Policy | Avg Cost | Pass Rate | p50 TTFT | p95 TTFT | p99 TTFT | SLA Viol | Prefix Hit | Frontier % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frontier-only` | $0.01272 | 98.53% | 481.3 ms | 605.5 ms | 617.2 ms | 0.00% | 0.0% | 100.0% |
| `fast-only-rr` | $0.00131 | 83.21% | 593.7 ms | 1621.8 ms | 2451.7 ms | 25.53% | 50.0% | 0.0% |
| `prefix-only-local` | $0.00131 | 83.21% | 155.2 ms | 1157.6 ms | 1998.9 ms | 9.55% | 80.0% | 0.0% |
| `cascade-rr` | $0.00445 | 97.74% | 651.0 ms | 1710.3 ms | 2509.5 ms | 31.98% | 50.0% | 24.7% |
| `kvroute-joint` | **$0.00435** | **97.23%** | **242.0 ms** | **844.6 ms** | **1095.3 ms** | **4.87%** | **71.5%** | **23.9%** |

Key takeaways (W1):
- **Cost vs. `frontier-only`**: 65.8% reduction (`$0.00435` vs. `$0.01272`) within 1.30 percentage points of frontier pass rate (`97.23%` vs. `98.53%`).
- **Tail TTFT vs. `cascade-rr`**: 56.4% lower p99 TTFT (`1095.3 ms` vs. `2509.5 ms`) and 6.6x lower SLA violation rate (`4.87%` vs. `31.98%`).
- **Anti-herding vs. `prefix-only-local`**: 45.2% lower p99 TTFT (`1095.3 ms` vs. `1998.9 ms`) because `kvroute-joint` avoids piling Zipf-head prefixes onto a saturated replica.
- **Closed-loop tracking**: realized spend `$0.00435` sits within 3.3% of the `$0.00450` ceiling and realized SLA violation rate `4.87%` tracks the `5.00%` p95 target.

---

## 2. W2 — Non-Stationary Regime Shift (Deterministic Simulation)

Parameters: `seed=42`, `replicas=4`, `requests=10000`. At request `5,000`, hard-query share more than doubles (`22% -> 48%`) and arrival rate jumps 1.5x (`8.4 -> 12.6 RPS`). Budget target remains `$0.0045/req` and p95 SLA `850 ms`. Raw artifacts: [w2_regime_shift_summary.csv](w2_regime_shift_summary.csv), [w2_regime_shift_trace.csv](w2_regime_shift_trace.csv).

| Policy | Avg Cost | Pass Rate | p50 TTFT | p95 TTFT | p99 TTFT | SLA Viol | Prefix Hit | Frontier % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frontier-only` | $0.01272 | 98.53% | 481.3 ms | 605.5 ms | 617.2 ms | 0.00% | 0.0% | 100.0% |
| `fast-only-rr` | $0.00131 | 76.98% | 1395.9 ms | 28665.5 ms | 36513.5 ms | 61.25% | 50.0% | 0.0% |
| `prefix-only-local` | $0.00131 | 76.98% | 209.5 ms | 9879.1 ms | 15061.8 ms | 25.15% | 80.0% | 0.0% |
| `cascade-rr` | $0.00579 | 97.81% | 1491.5 ms | 28836.2 ms | 36574.8 ms | 64.63% | 50.0% | 35.2% |
| `kvroute-joint` | **$0.00431** | **91.50%** | **366.9 ms** | **1348.3 ms** | **2273.1 ms** | **14.28%** | **68.4%** | **23.7%** |

Key takeaways (W2):
- Static `cascade-rr` overruns the `$0.0045/req` budget by **+28.7%** (`$0.00579`, spiking to `$0.0075/req` after midpoint) and collapses into **36.6 s p99 TTFT**.
- `kvroute-joint` automatically raises `lambda_cost` and dynamic threshold `theta_t` (`0.46 -> 0.71–0.92`) within 250 requests of the shift, holding realized average cost strictly inside budget (`$0.00431 <= $0.00450`) and cutting p99 TTFT by **16.1x** vs. `cascade-rr` and **6.6x** vs. `prefix-only-local`.

---

## 3. W3 — Zero-Prefix Negative Control (Deterministic Simulation)

Parameters: `seed=42`, `replicas=4`, `requests=5000`, every request has a unique random prompt (`0%` shared KV prefixes). Raw artifact: [w3_zero_prefix_summary.csv](w3_zero_prefix_summary.csv).

| Policy | Avg Cost | Pass Rate | p50 TTFT | p95 TTFT | p99 TTFT | SLA Viol | Prefix Hit | Frontier % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frontier-only` | $0.00747 | 98.46% | 480.1 ms | 605.7 ms | 617.0 ms | 0.00% | 0.0% | 100.0% |
| `fast-only-rr` | $0.00076 | 82.26% | 414.0 ms | 727.1 ms | 937.8 ms | 2.00% | 0.0% | 0.0% |
| `prefix-only-local` | $0.00076 | 82.26% | 414.0 ms | 727.1 ms | 937.8 ms | 2.00% | 0.0% | 0.0% |
| `cascade-rr` | $0.00267 | 97.18% | 456.6 ms | 863.6 ms | 1046.0 ms | 5.58% | 0.0% | 25.6% |
| `kvroute-joint` | **$0.00267** | **97.18%** | **452.3 ms** | **799.7 ms** | **967.0 ms** | **3.28%** | **0.0%** | **25.6%** |

When no prefix overlap exists, `kvroute-joint` degrades cleanly to load-aware Primal-Dual cascading with zero regression—outperforming `cascade-rr` on p95 (`799.7 ms` vs. `863.6 ms`) and p99 (`967.0 ms` vs. `1046.0 ms`).

---

## 4. Core Microbenchmarks & Live Loopback Proxy Overhead

| Measurement | Workload / Scale | Result |
| --- | --- | --- |
| `ShardedRadixIndex::lookup_prefix_matches` | 100,000 blocks across 16 replicas (Criterion) | **353.2 ns** (0.35 us) |
| `PrimalDualController` Stage-1 + Stage-2 + dual update | 8 replicas, closed-form threshold (Criterion) | **122.1 ns** (0.12 us) |
| Live proxy control-plane routing overhead | 1,000 requests (500 JSON + 500 SSE, Prometheus) | **14.7 us mean** (99.9% <= 100 us) |
| End-to-end loopback proxy JSON overhead | 500 reqs, c=16 (`kvroute bench` vs. direct mock) | **+0.04 ms p50** (3.01 ms vs. 2.97 ms; 4,963 req/s) |
| Live loopback SSE streaming (`speculative_buffer`) | 500 reqs, c=16 (`kvroute bench --stream`) | **11.38 ms p50** / 13.67 ms p95, 0 errors |

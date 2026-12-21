# kvroute

**Joint KV-cache prefix-affinity and online Primal-Dual SLA/budget LLM cascade router in pure Rust.**

[![CI](https://github.com/HammingLabs/kvroute/actions/workflows/ci.yml/badge.svg)](https://github.com/HammingLabs/kvroute/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/kvroute-cli.svg)](https://crates.io/crates/kvroute-cli)
[![Release](https://img.shields.io/github/v/release/HammingLabs/kvroute)](https://github.com/HammingLabs/kvroute/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`kvroute` is a drop-in OpenAI-compatible HTTP and SSE reverse proxy that sits in front of a pool of self-hosted fast-tier inference replicas (such as vLLM or SGLang) and one or more strong frontier model backends. It solves two coupled serving problems in a single 15-microsecond control plane:

1. **Where to send a prompt** across your local GPU replicas so shared system prompts, RAG contexts, and multi-turn histories hit warm GPU KV cache instead of recomputing prefill from scratch—without piling hot prompts onto one overloaded GPU.
2. **When to escalate a response** from your fast local model to a frontier model when the fast model is uncertain or breaks a JSON Schema or tool-call contract—while automatically holding average dollar spend and p95 time-to-first-token (TTFT) inside explicit targets even when traffic shifts.

No Python runtime, no external Redis or vector database, and no neural router weights to retrain.

![kvroute two-stage request flow and closed-loop feedback architecture](assets/architecture-flow.svg)

---

## Why Existing Routers Break Down

Most teams deploy either a prefix-aware load balancer or a static model cascade, then hit two predictable failure modes:

- **Prefix-only routers ignore quality and overload hot GPUs.** Sending every request with the same system prompt to the same replica gives high cache hit rates, but when one prompt family dominates traffic (Zipf skew), that single replica queues up while sibling GPUs sit idle. Worse, a prefix-only router cannot rescue hard reasoning queries or broken JSON outputs.
- **Static cascades thrash KV caches and blow budgets under load spikes.** Round-robin routing before a fixed confidence threshold scatters shared prefixes across all GPUs so every replica evicts its KV cache prematurely. When query difficulty or request rate doubles mid-day, a fixed threshold silently overruns your dollar budget and sends p99 TTFT through the roof.

`kvroute` couples both decisions inside one online **Primal-Dual (Lagrangian) controller** backed by a sharded Radix prefix index.

---

## How It Works (Theory Level)

Every incoming request moves through two stages and closes a lightweight feedback loop on completion:

### Stage 1: Joint KV-Affinity and Anti-Herding Selection

When a prompt arrives, `kvroute` renders the chat template, tokenizes it with the pool's exact Hugging Face tokenizer, and computes chained 64-bit XXH3 hashes over fixed KV-cache blocks (typically 16 tokens per block, matching vLLM Automatic Prefix Caching).

A 64-shard Radix tree looks up the longest contiguous cached prefix on each healthy replica in ~350 nanoseconds. Each replica is scored by combining four physical signals:

- **Predicted TTFT** from uncached prefill tokens plus remaining queued prefill on that replica.
- **HBM duplication externality** so a warm prefix is not spilled onto a cold GPU (evicting other warm prefixes) just to save a few milliseconds of transient wait.
- **Per-replica anti-herding shadow price (`mu_r`)** that rises automatically whenever a hot replica exceeds its target utilization, cleanly shedding Zipf-head bursts to cooler GPUs.
- **Tail-SLA shadow price (`lambda_sla`)** that weights predicted violations of your p95 TTFT ceiling (`target_ttft_sla_ms`).

### Stage 2: Confidence and Structural Cascade

Fast-tier requests transparently inject `logprobs` and `top_logprobs` (stripped back out before returning to the client unless the client asked for them). From the fast response, `kvroute` computes:

- **Tail-weighted token entropy `u(y)` in `[0, 1]`**: blends mean token entropy with 90th-percentile token entropy so a few uncertain reasoning or schema tokens trigger escalation even when surrounding boilerplate is confident.
- **Deterministic structural verification**: validates JSON syntax (`json_object`), compiled JSON Schema (`json_schema`, cached in a bounded 512-entry LRU), OpenAI `tools` function names and argument schemas, and truncation guards (`finish_reason == "length"`).

Instead of comparing `u(y)` against a hand-tuned static threshold, `kvroute` computes a **live closed-form threshold `theta_t`** from the current budget shadow price (`lambda_cost`), SLA shadow price (`lambda_sla`), and marginal frontier cost.

### Closed-Loop Online Updates

After each request finishes, projected subgradient updates adjust `lambda_cost`, `lambda_sla`, and `mu_r` in ~120 nanoseconds:

- If rolling average spend drifts above your dollar ceiling (`target_avg_cost_usd_per_req`), `lambda_cost` rises, tightening `theta_t` so only the highest-uncertainty or structurally invalid queries escalate.
- If p95 TTFT drifts above your latency SLA, `lambda_sla` rises, steering Stage 1 away from congested replicas and avoiding slow speculative retries.
- An asynchronous bounded worker channel (capacity 4,096; non-blocking `try_send`) micro-batches KV block insertions into the Radix tree and enforces per-replica approximate HBM LRU eviction.

---

## Benchmarks (Reproducible Without GPUs)

Every number below is produced directly by `./benchmarks/run_benchmarks.sh` on this repository. Simulation benchmarks use `kvroute sim --mode discrete` with a seeded `ChaCha8Rng` stream, exact per-replica HBM LRU block caches (`4,200` blocks/replica, 16 tokens/block), and continuous-batching prefill queues across 4 fast replicas. Full CSV artifacts and methodology live in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

### W1: Stationary Shared-Prefix Workload (10,000 Requests, $0.0045 Budget, 850 ms p95 SLA)

![W1 Cost vs Quality Pareto and Tail TTFT Comparison](assets/policy-pareto-ttft.svg)

| Policy | Avg Cost | Pass Rate | p50 (ms) | p95 (ms) | p99 (ms) | SLA Viol | Prefix Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frontier-only` | $0.01272 | 98.53% | 481.3 | 605.5 | 617.2 | 0.00% | 0.0% |
| `fast-only-rr` | $0.00131 | 83.21% | 593.7 | 1621.8 | 2451.7 | 25.53% | 50.0% |
| `prefix-only-local` | $0.00131 | 83.21% | 155.2 | 1157.6 | 1998.9 | 9.55% | 80.0% |
| `cascade-rr` | $0.00445 | 97.74% | 651.0 | 1710.3 | 2509.5 | 31.98% | 50.0% |
| **`kvroute-joint`** | **$0.00435** | **97.23%** | **242.0** | **844.6** | **1095.3** | **4.87%** | **71.5%** |

On W1, `kvroute-joint` cuts spend by **65.8%** versus `frontier-only` within 1.30 percentage points of frontier pass rate, cuts p99 TTFT by **56.4%** versus `cascade-rr` and **45.2%** versus `prefix-only-local`, and tracks both the `$0.0045` cost ceiling (`$0.00435`) and the `5.0%` p95 SLA target (`4.87%`).

### W2: Non-Stationary Regime Shift (2x Hard Queries and 1.5x RPS at Request 5,000)

![W2 Non-Stationary Regime Shift Spend and Primal-Dual Threshold Adaptation](assets/primal-dual-regime-shift.svg)

| Policy | Avg Cost | Pass Rate | p95 TTFT | p99 TTFT | SLA Viol | Frontier % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cascade-rr` (static) | $0.00579 | 97.81% | 28,836 ms | 36,575 ms | 64.63% | 35.2% |
| `prefix-only-local` | $0.00131 | 76.98% | 9,879 ms | 15,062 ms | 25.15% | 0.0% |
| **`kvroute-joint`** | **$0.00431** | **91.50%** | **1,348 ms** | **2,273 ms** | **14.28%** | **23.7%** |

When workload difficulty doubles mid-stream, static `cascade-rr` overruns budget by +28.7% and collapses into 36.6-second p99 TTFT. `kvroute-joint` raises `lambda_cost` and `theta_t` within 250 requests, staying inside `$0.0045/req` while cutting p99 TTFT by **16.1x**.

### Core Data-Plane & Live Loopback Proxy Overhead

| Measurement | Workload | Result |
| --- | --- | --- |
| Radix lookup (Criterion) | 100k blocks, 16 replicas | **353.2 ns** |
| Primal-Dual step (Criterion) | Stage-1 + Stage-2 + dual update | **122.1 ns** |
| Live proxy routing overhead | 1,000 live JSON + SSE requests | **14.7 us mean** (99.9% <= 100 us) |
| End-to-end loopback proxy JSON | 500 reqs, concurrency 16 | **+0.04 ms p50** (4,963 req/s) |

*Note: Live multi-GPU vLLM numbers are intentionally not listed until measured on GPU hardware; use [benchmarks/vllm_cluster_setup.sh](benchmarks/vllm_cluster_setup.sh) to run against a 4-GPU vLLM APC cluster.*

---

## Explicit SSE Streaming Semantics

Streaming LLM responses cannot "un-send" tokens already written to a client socket. Rather than hiding that trade-off, `kvroute` exposes three explicit `cascade.streaming_mode` policies:

| Mode | Behavior | Escalation Support | Best For |
| --- | --- | --- | --- |
| `passthrough` | Zero-copy SSE stream from fast replica | Stage-1 routing only | Interactive chat prioritizing minimum TTFT |
| `speculative_buffer` | Buffers first `probe_max_tokens` (or `probe_max_ms`), evaluates entropy, then flushes or cancels fast stream & switches to frontier | Early-prefix entropy escalation | Default balanced latency + quality cascade |
| `full_buffer_verify` | Buffers complete fast SSE response up to `full_buffer_max_bytes`, runs full JSON Schema / tool check, then replays or escalates | Full entropy + JSON/Schema/Tool | Structured extraction & agent tool calls |

When `cascade.strict_schema_verify: true` (the default), any streaming request carrying `response_format: json_schema`, `json_object`, or `tools` automatically upgrades to `full_buffer_verify` so malformed payloads never reach the client.

---

## Quickstart (60 Seconds)

### 1. Install or Build

Install directly from [crates.io](https://crates.io/crates/kvroute-cli) or download a prebuilt binary from [GitHub Releases](https://github.com/HammingLabs/kvroute/releases):

```bash
cargo install kvroute-cli
```

Or build from source (Rust 1.82+):

```bash
git clone https://github.com/HammingLabs/kvroute.git
cd kvroute
cargo build --release -p kvroute-cli
```

### 2. Run the Reproducible 5-Policy Simulator

```bash
./target/release/kvroute sim \
  --mode discrete \
  --workload stationary \
  --seed 42 --replicas 4 --requests 5000 \
  --budget-usd 0.0045 --sla-p95-ms 850 \
  --assert-targets
```

### 3. Run Locally Against a Loopback Mock vLLM Cluster

Terminal 1 — start 2 mock vLLM replicas + 1 mock frontier server:

```bash
./target/release/kvroute sim --mode mock-cluster --replicas 2 --base-port 8001 --frontier-port 9001
```

Terminal 2 — validate config and start `kvroute`:

```bash
./target/release/kvroute validate configs/local-sim.yaml
./target/release/kvroute serve --config configs/local-sim.yaml
```

Terminal 3 — send a standard OpenAI request or run the built-in load bench:

```bash
curl -i http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"fast-8b","messages":[{"role":"user","content":"Hello from kvroute"}]}'

./target/release/kvroute bench --url http://127.0.0.1:8080 --model fast-8b --requests 200 --concurrency 16
```

### 4. Production vLLM + Frontier Deployment

See [configs/vllm-frontier.yaml](configs/vllm-frontier.yaml) and [benchmarks/vllm_cluster_setup.sh](benchmarks/vllm_cluster_setup.sh). Point your fast pool's `tokenizer_path` to the exact Hugging Face `tokenizer.json` used by your vLLM replicas; `kvroute` continuously probes each replica's `/tokenize` endpoint with 5 built-in canary prompts and flags or excludes any replica whose token IDs diverge (`strict_parity: true`).

---

## Codebase Architecture

`kvroute` is structured as a 6-crate Rust workspace with strict safety lints (`#![forbid(unsafe_code)]`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`):

| Crate | Responsibility | Key Files |
| --- | --- | --- |
| `kvroute-core` | Pure-Rust algorithms with zero network dependencies | [tokenizer.rs](crates/kvroute-core/src/tokenizer.rs), [radix.rs](crates/kvroute-core/src/radix.rs), [verifier.rs](crates/kvroute-core/src/verifier.rs), [controller.rs](crates/kvroute-core/src/controller.rs) |
| `kvroute-config` | Typed YAML schema, cross-field validator, `ArcSwap` store | [lib.rs](crates/kvroute-config/src/lib.rs) |
| `kvroute-metrics` | 17 Prometheus metrics (`/metrics`) and structured `tracing` | [lib.rs](crates/kvroute-metrics/src/lib.rs) |
| `kvroute-proxy` | Async `hyper` v1 reverse proxy, SSE pipelines, circuit breakers | [server.rs](crates/kvroute-proxy/src/server.rs), [streaming.rs](crates/kvroute-proxy/src/streaming.rs), [upstream.rs](crates/kvroute-proxy/src/upstream.rs), [openai.rs](crates/kvroute-proxy/src/openai.rs) |
| `kvroute-sim` | Seeded 5-policy discrete simulator & loopback HTTP/SSE mock cluster | [discrete.rs](crates/kvroute-sim/src/discrete.rs), [mock_cluster.rs](crates/kvroute-sim/src/mock_cluster.rs) |
| `kvroute-cli` | Single binary: `serve`, `validate`, `sim`, and `bench` | [main.rs](crates/kvroute-cli/src/main.rs) |

---

## Observability & Safety Guarantees

- **Prometheus `/metrics` (17 metrics)**: exports `kvroute_prefix_hit_ratio`, `kvroute_ttft_seconds`, `kvroute_routing_overhead_seconds`, `kvroute_dual_lambda_cost`, `kvroute_dual_lambda_sla`, `kvroute_dual_mu_replica`, `kvroute_escalation_threshold_theta`, `kvroute_escalations_total{reason}`, `kvroute_tokenizer_parity_ok`, and `kvroute_radix_updates_dropped_total`.
- **Health probes**: `GET /healthz` (liveness) and `GET /readyz` (returns 503 if zero eligible replicas or strong backends remain).
- **Opt-in debug headers**: enable `server.expose_debug_headers: true` to inspect `x-kvroute-tier`, `x-kvroute-replica`, `x-kvroute-prefix-matched-tokens`, `x-kvroute-escalated`, `x-kvroute-escalation-reason`, `x-kvroute-lambda-cost`, `x-kvroute-lambda-sla`, and `x-kvroute-theta` per response.
- **Bounded memory & overload shedding**: hard per-shard Radix node caps, 512-entry LRU JSON Schema cache, bounded 4,096-entry Radix writer queue, per-replica circuit breakers with automatic failover, and global `max_inflight_requests` returning `429 Too Many Requests` with `Retry-After: 1`.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Built by [Hamming Labs](https://hamminglabs.com/open-source/kvroute/).

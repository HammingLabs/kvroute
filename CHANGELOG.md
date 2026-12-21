# Changelog

All notable changes to `kvroute` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-21

### Added
- **Pure-Rust Algorithmic Core (`kvroute-core`)**:
  - `PromptTokenizer` with native Hugging Face `tokenizer.json` loading, deterministic fallback tokenizer, ChatML/Llama-3/raw template canonicalization, chained 64-bit XXH3 block hashing, and 5-canary `/tokenize` parity verification.
  - 64-shard compressed `ShardedRadixIndex` with hard per-shard node caps, mirror per-replica HBM LRU eviction, and 256-case `proptest` equivalence against a naive prefix oracle (~353 ns lookup across 100k blocks / 16 replicas).
  - NaN/Inf-safe tail-weighted top-K logprob entropy estimator (`compute_uncertainty`) and bounded 512-entry LRU `StructuralVerifier` validating truncation, JSON syntax, JSON Schema, and OpenAI `tools`/`tool_calls`.
  - Online `PrimalDualController` coupling Stage-1 KV-affinity, HBM miss-compute externality, and anti-herding (`mu_r`) with closed-form Stage-2 dynamic threshold (`theta_t`) and bounded projected subgradient dual updates (~122 ns/step).
- **Typed Configuration & Telemetry (`kvroute-config`, `kvroute-metrics`)**:
  - Strict YAML schema, cross-field safety validation, atomic `ArcSwap` store, and 17 Prometheus metrics on `/metrics` plus structured `tracing` logs.
- **Deterministic Simulator & Loopback Mock Cluster (`kvroute-sim`)**:
  - Seeded 5-policy multi-replica HBM KV-cache discrete-event simulator (`frontier-only`, `fast-only-rr`, `prefix-only-local`, `cascade-rr`, `kvroute-joint`) across W1 stationary, W2 regime shift, and W3 zero-prefix workloads, with CSV exports and `--assert-targets` CI regression gate.
  - Live loopback HTTP/1.1 + SSE mock vLLM and frontier server cluster with `/tokenize` parity and programmable fault injection.
- **Async HTTP/SSE Reverse Proxy & CLI (`kvroute-proxy`, `kvroute-cli`)**:
  - `hyper` v1 + `tokio` OpenAI-compatible reverse proxy serving `/v1/chat/completions`, `/v1/completions`, `/healthz`, `/readyz`, and `/metrics`.
  - Transparent `logprobs` injection/stripping, all three explicit SSE modes (`passthrough`, `speculative_buffer`, `full_buffer_verify` with auto-upgrade on `strict_schema_verify`), bounded async Radix writer, per-replica circuit breaker with failover, and `429 Retry-After` global concurrency shedding.
  - CLI commands: `kvroute validate`, `kvroute sim`, `kvroute serve`, and `kvroute bench`.
- **Reproducible Benchmarks & Documentation**:
  - W1/W2/W3 CSV artifacts, `benchmarks/run_benchmarks.sh`, `benchmarks/vllm_cluster_setup.sh`, `benchmarks/RESULTS.md`, and custom SVG architecture and benchmark visualizations.

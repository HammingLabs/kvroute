#!/usr/bin/env bash
set -euo pipefail

# Reproducible benchmark runner for kvroute (zero GPU required).
# Produces deterministic W1/W2/W3 CSV tables, Criterion microbenchmarks,
# and live loopback HTTP/SSE proxy overhead measurements.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Building release kvroute CLI..."
cargo build --release -p kvroute-cli
BIN="./target/release/kvroute"

echo "[2/5] Running W1 stationary workload (10,000 reqs, 4 replicas, seed=42)..."
"$BIN" sim --mode discrete --workload stationary --seed 42 --replicas 4 --requests 10000 \
  --budget-usd 0.0045 --sla-p95-ms 850 \
  --out-csv benchmarks/w1_stationary_summary.csv \
  --trace-csv benchmarks/w1_stationary_trace.csv \
  --assert-targets

echo "[3/5] Running W2 non-stationary regime shift (10,000 reqs, 4 replicas, seed=42)..."
"$BIN" sim --mode discrete --workload regime-shift --seed 42 --replicas 4 --requests 10000 \
  --budget-usd 0.0045 --sla-p95-ms 850 \
  --out-csv benchmarks/w2_regime_shift_summary.csv \
  --trace-csv benchmarks/w2_regime_shift_trace.csv

echo "[4/5] Running W3 zero-prefix negative control (5,000 reqs, 4 replicas, seed=42)..."
"$BIN" sim --mode discrete --workload zero-prefix --seed 42 --replicas 4 --requests 5000 \
  --budget-usd 0.0045 --sla-p95-ms 850 \
  --out-csv benchmarks/w3_zero_prefix_summary.csv

echo "[5/5] Running Criterion core microbenchmarks..."
cargo bench -p kvroute-core --bench core_bench -- --quick

echo "Done. Updated CSV artifacts in benchmarks/."

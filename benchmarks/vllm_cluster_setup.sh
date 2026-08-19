#!/usr/bin/env bash
set -euo pipefail

# Reference launcher for a 4-GPU vLLM Automatic Prefix Caching (APC) cluster
# behind kvroute on a multi-GPU Linux host (e.g., 4x A100/H100).
#
# Prerequisites:
#   - vLLM installed (`pip install vllm`)
#   - Hugging Face tokenizer.json downloaded locally for strict parity
#   - OPENAI_API_KEY (or compatible frontier endpoint key) exported

MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
BLOCK_SIZE="${KV_BLOCK_SIZE:-16}"

echo "Launching 4 vLLM fast-tier replicas with APC (block-size=${BLOCK_SIZE})..."
for GPU in 0 1 2 3; do
  PORT=$((8001 + GPU))
  CUDA_VISIBLE_DEVICES="${GPU}" vllm serve "${MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --enable-prefix-caching \
    --block-size "${BLOCK_SIZE}" \
    --gpu-memory-utilization 0.90 \
    > "vllm-gpu-${GPU}.log" 2>&1 &
  echo "  -> GPU ${GPU} listening on http://127.0.0.1:${PORT} (log: vllm-gpu-${GPU}.log)"
done

echo "Wait until all 4 replicas report /health == 200, then start kvroute:"
echo "  kvroute validate configs/vllm-frontier.yaml"
echo "  kvroute serve --config configs/vllm-frontier.yaml"

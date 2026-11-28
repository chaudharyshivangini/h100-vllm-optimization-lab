#!/usr/bin/env bash
# Runs the entire H100 + vLLM End-to-End Learning Lab locally using the
# built-in H100 physics simulator (zero GPU needed!).
#
# Steps executed:
# 1. Start simulated 00_baseline_bf16 -> run E2E pytest -> run benchmarks
# 2. Start simulated 02_chunked_prefill -> run mixed_long_prefill benchmark
# 3. Start simulated 03_prefix_caching -> run shared_prefix_rag benchmark
# 4. Start simulated 05_fp8_weights_and_kv -> run E2E pytest + all benchmarks
# 5. Generate Markdown comparison report & bottleneck diagnosis!

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PORT="${DEMO_PORT:-18000}"
BASE_URL="http://127.0.0.1:${PORT}"
OUT_DIR="${ROOT_DIR}/results_demo"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_sim() {
  local profile="$1"
  cleanup
  PYTHONPATH=src python3 -m vllm_lab.mock_vllm_server --profile "${profile}" --port "${PORT}" &
  SERVER_PID=$!
  for _ in $(seq 1 30); do
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.2
  done
  echo "Failed to start mock server for ${profile}" >&2
  exit 1
}

echo "============================================================"
echo " STEP 0: Baseline (BF16) — E2E Tests + 3 Workloads"
echo "============================================================"
start_sim "00_baseline_bf16"
VLLM_BASE_URL="${BASE_URL}" PYTHONPATH=src pytest -v tests/test_e2e_vllm.py
for wl in balanced_chat shared_prefix_rag mixed_long_prefill; do
  PYTHONPATH=src python3 -m vllm_lab.runner \
    --base-url "${BASE_URL}" \
    --experiment 00_baseline_bf16 \
    --workload "${wl}" \
    --concurrencies 1,8,16 \
    --requests-per-level 16 \
    --max-tokens 24 \
    --warmup 2 \
    --output-dir "${OUT_DIR}"
done

echo ""
echo "============================================================"
echo " STEP 2: Chunked Prefill — Eliminating P99 ITL Spikes"
echo "============================================================"
start_sim "02_chunked_prefill"
PYTHONPATH=src python3 -m vllm_lab.runner \
  --base-url "${BASE_URL}" \
  --experiment 02_chunked_prefill \
  --workload mixed_long_prefill \
  --concurrencies 1,8,16 \
  --requests-per-level 16 \
  --max-tokens 24 \
  --warmup 2 \
  --output-dir "${OUT_DIR}"

echo ""
echo "============================================================"
echo " STEP 3: Automatic Prefix Caching (APC) — Slashing TTFT"
echo "============================================================"
start_sim "03_prefix_caching"
PYTHONPATH=src python3 -m vllm_lab.runner \
  --base-url "${BASE_URL}" \
  --experiment 03_prefix_caching \
  --workload shared_prefix_rag \
  --concurrencies 1,8,16 \
  --requests-per-level 16 \
  --max-tokens 24 \
  --warmup 2 \
  --output-dir "${OUT_DIR}"

echo ""
echo "============================================================"
echo " STEP 5: Hopper FP8 Weights + FP8 KV Cache — E2E + All"
echo "============================================================"
start_sim "05_fp8_weights_and_kv"
VLLM_BASE_URL="${BASE_URL}" PYTHONPATH=src pytest -v tests/test_e2e_vllm.py
for wl in balanced_chat shared_prefix_rag mixed_long_prefill; do
  PYTHONPATH=src python3 -m vllm_lab.runner \
    --base-url "${BASE_URL}" \
    --experiment 05_fp8_weights_and_kv \
    --workload "${wl}" \
    --concurrencies 1,8,16 \
    --requests-per-level 16 \
    --max-tokens 24 \
    --warmup 2 \
    --output-dir "${OUT_DIR}"
done

echo ""
echo "============================================================"
echo " COMPARISON REPORT (Baseline vs Optimized)"
echo "============================================================"
PYTHONPATH=src python3 -m vllm_lab.compare "${OUT_DIR}"/*.json --out "${OUT_DIR}/comparison_report.md"

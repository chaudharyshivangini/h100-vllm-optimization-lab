#!/usr/bin/env bash
# Pre-flight hardware & software fingerprint for H100 + vLLM benchmarking.
# Always run this before recording a baseline so your results are reproducible.

set -euo pipefail

OUT_DIR="${1:-results}"
mkdir -p "${OUT_DIR}"
SNAPSHOT_FILE="${OUT_DIR}/env_snapshot.txt"

echo "============================================================"
echo " H100 + vLLM Pre-Flight Environment Check"
echo "============================================================"

{
  echo "Timestamp: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "Hostname:  $(hostname)"
  echo "Kernel:    $(uname -a)"
  echo ""

  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- GPU Inventory ---"
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,power.limit,clocks.max.sm,driver_version --format=csv
    echo ""
    echo "--- GPU Topology (Check for NVLink NV18 on H100 SXM5!) ---"
    nvidia-smi topo -m || true
    echo ""

    # Verify Compute Capability 9.0 (Hopper H100) for FP8 Tensor Cores
    CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')
    echo "Detected Compute Capability: ${CAP}"
    if [[ "${CAP}" == "9.0" ]]; then
      echo "[OK] NVIDIA Hopper (SM90) detected -> FP8 Tensor Cores & FlashAttention-3 supported."
    else
      echo "[WARN] Compute capability is ${CAP} (not 9.0 Hopper). FP8 performance/support may differ."
    fi
  else
    echo "[WARN] nvidia-smi not found. You are likely on a non-GPU machine (e.g. macOS)."
    echo "       Use 'bash scripts/run_local_demo.sh' to practice locally with the H100 simulator."
  fi

  echo ""
  echo "--- Python / PyTorch / vLLM Versions ---"
  python3 - <<'PY'
import platform, sys
print(f"Python:  {platform.python_version()} ({sys.executable})")
for pkg in ("torch", "vllm", "flashinfer", "transformers", "httpx"):
    try:
        mod = __import__(pkg)
        extra = ""
        if pkg == "torch":
            extra = f" (CUDA={mod.version.cuda}, available={mod.cuda.is_available()})"
        print(f"{pkg:13s}: {getattr(mod, '__version__', 'installed')}{extra}")
    except Exception:
        print(f"{pkg:13s}: NOT INSTALLED")
PY
} | tee "${SNAPSHOT_FILE}"

echo ""
echo "Saved environment fingerprint to: ${SNAPSHOT_FILE}"

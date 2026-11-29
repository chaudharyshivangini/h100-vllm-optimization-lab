#!/usr/bin/env bash
# Pre-flight hardware & software fingerprint for multi-generation GPU + vLLM benchmarking.
# Always run this before recording a baseline so your results are reproducible.

set -euo pipefail

OUT_DIR="${1:-results}"
mkdir -p "${OUT_DIR}"
SNAPSHOT_FILE="${OUT_DIR}/env_snapshot.txt"

echo "============================================================"
echo " NVIDIA GPU + vLLM Pre-Flight Environment Check"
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
    echo "--- GPU Topology ---"
    nvidia-smi topo -m || true
    echo ""

    CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')
    echo "Detected Compute Capability: ${CAP}"
    case "${CAP}" in
      12.0|10.0)
        echo "[OK] NVIDIA Blackwell (SM${CAP//./}) detected -> Native FP8 & NVFP4 Tensor Cores supported."
        ;;
      9.0)
        echo "[OK] NVIDIA Hopper (SM90) detected -> Native FP8 Tensor Cores & FlashAttention-3 supported."
        ;;
      8.9)
        echo "[OK] NVIDIA Ada Lovelace (SM89) detected -> Native FP8 Tensor Cores supported."
        ;;
      8.0)
        echo "[OK] NVIDIA Ampere (SM80) detected -> Native BF16 & FlashAttention-2 supported (no native FP8)."
        ;;
      7.5)
        echo "[OK] NVIDIA Turing (SM75) detected -> FP16 only (BF16/FP8 unsupported; use FP16 + Triton/XFormers)."
        ;;
      *)
        echo "[INFO] Compute capability ${CAP} detected -> verify precision and attention backend support."
        ;;
    esac
  else
    echo "[WARN] nvidia-smi not found. You are likely on a non-GPU machine (e.g. macOS)."
    echo "       Use 'bash scripts/run_local_demo.sh' for local CPU-only CI/smoke verification."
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

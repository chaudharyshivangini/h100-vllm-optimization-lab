#!/usr/bin/env python3
"""
Builds a self-contained, credit-efficient Google Colab notebook for running
the vLLM Multi-Generation GPU Optimization & Benchmarking Suite on real GPU hardware.

Key Colab Credit-Saving Optimizations:
- Fast `uv pip install` with live progress (no `-q` silence, no wasted PyTorch reinstalls)
- `HF_HUB_ENABLE_HF_TRANSFER=1` for rapid Hugging Face downloads
- `CREDIT_SAVER_MODE = True` default (~5 min full lab run -> ~0.4-1.5 compute units)
- Live GPU wall-clock & estimated compute-unit tracker
- Automatic GPU SKU adaptation (L4 SM89 supports FP8 at ~3x lower credit burn than H100!)
- Clean server shutdown + one-click `runtime.unassign()` cell to stop billing immediately

Output: notebooks/vLLM_Blackwell_MultiGen_Lab1_Optimization.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "notebooks" / "vLLM_Blackwell_MultiGen_Lab1_Optimization.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    lines = text.lstrip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict[str, Any]:
    lines = code.lstrip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Title & Credit-Smart GPU Guide
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
# Multi-Generation GPU + vLLM End-to-End Baseline & Optimization Lab (Credit-Optimized Colab Edition)

This notebook runs a **real vLLM serving engine** on GPU hardware and walks you step-by-step from a **clean baseline** through **Chunked Prefill**, **Automatic Prefix Caching**, and **FP8 Weights + FP8 KV Cache** — while actively protecting your **Colab Compute Unit credits**.

### Colab Credit-Smart GPU Guide
| Colab GPU | Compute Cap | Supports FP8? | Relative Credit Burn | Best Use in This Lab |
| --- | --- | :---: | --- | --- |
| **L4 (24GB)** | `SM89` (Ada) | **Yes!** | **Low (~4.8 CU/hr)** | **Best credit value!** Runs *all* steps including FP8 (`CREDIT_SAVER_MODE=True`) |
| **A100 (80GB)** | `SM80` (Ampere) | No (BF16 only) | Medium (~11–13 CU/hr) | Great for Steps 0–3 (Baseline, KV Headroom, Chunked Prefill, Prefix Caching) |
| **H100 (80GB)** | `SM90` (Hopper) | **Yes! (2x TFLOPS)** | High (~15–20+ CU/hr) | Final full-scale benchmark run once you've practiced on L4/A100 |

> **Credit-Saving Tip:** Keep `CREDIT_SAVER_MODE = True` below for your first full walkthrough (~4–6 minutes total runtime, **~0.5–1.5 compute units**). Always run the **final disconnect cell** at the bottom when done so Colab stops billing immediately!

---

### Quick Plain-English Decoder: How to Read Every Output Line
You'll see lines like this after every benchmark sweep:
`C= 1 | out= 96.9 tok/s | TTFT p95= 24.7ms | TPOT p95= 10.2ms | ITL p99= 42.7ms | KV peak= 0.0% | APC= 0.0% | SLO=PASS`

| Metric | Stands For | Plain-English Meaning | Want It... |
| --- | --- | --- | --- |
| **`C=1` / `C=32`** | **Concurrency** | How many users are sending requests to the GPU **at the exact same time**. | Swept low → high |
| **`out = 96.9 tok/s`** | **Output Throughput** | Total words/pieces (**tokens per second**) generated across *all* active users combined. | **Higher** |
| **`TTFT p95 = 24.7ms`** | **Time To First Token** | How long a user waits after hitting Enter before the **very first word appears** (measures prompt reading + queue wait). | **Lower** |
| **`TPOT p95 = 10.2ms`** | **Time Per Output Token** | Average time between each generated word (`10 ms/tok ≈ 100 words/sec` — way faster than humans read!). | **Lower** |
| **`ITL p99 = 42.7ms`** | **Inter-Token Latency** | Worst-case **pause/stutter** between two consecutive words during streaming (spikes happen when a long prompt freezes other users). | **Lower** |
| **`p50` / `p95` / `p99`** | **Percentiles** | `p50` = typical user (median); `p95` = 95% of requests were faster than this; `p99` = worst 1% tail experience. | **Lower** |
| **`KV peak = 0.0%`** | **KV Cache Peak Usage** | Peak % of GPU memory holding active conversation memory (**Key-Value cache**). Hits `95%+` → requests start waiting or getting evicted. | **< 90%** |
| **`APC = 0.0%`** | **Automatic Prefix Cache** | % of repeated prompt chunks reused from GPU memory instead of recomputed (`0%` when off; `~80–100%` on repeated RAG/system prompts!). | **Higher** |
| **`SLO = PASS`** | **Service Level Objective** | Did this run stay fast enough for users (`TTFT p95 <= 500ms`, `TPOT p95 <= 35ms`, zero errors, zero evictions)? | **PASS** |
| **`MBU` / `MFU`** | **Model Bandwidth / FLOPs Util** | % of your GPU's max memory speed (`MBU`) vs. max math speed (`MFU`) actually used. High MBU + low MFU = memory-bandwidth-bound! | Diagnostic |
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 1: Hardware Fingerprint + Credit Tracker Config
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 0: Credit Limit Detector (`CreditGuard`) & Hardware Optimizer

Run this cell first. It:
1. Detects your exact GPU SKU, VRAM, and Compute Capability.
2. Starts **`CreditGuard`** — a live **Credit Limit Detector** that tracks Compute Units (CU) burned, blocks any experiment that would exceed `MAX_SESSION_CU` or drop your account below `MIN_RESERVE_CU`, and warns if your GPU sits idle (`SM < 5%`).
3. Prints a **Hardware Cost Optimizer Table** showing how many hours your remaining balance lasts on **T4 / L4 / A100 / H100** and which GPU gives the lowest credit cost for your goal.

> **How to calibrate your exact balance (optional, takes 5 seconds):** Click the top-right **RAM / Disk** bar in Colab → copy your **Available compute units** and **Usage rate** into `STARTING_COMPUTE_UNITS` and `COLAB_CU_PER_HR` below!
"""
        )
    )

    cells.append(
        code_cell(
            """
import os, shutil, subprocess, threading, time, torch, platform
from dataclasses import dataclass, field
from typing import Any

# === IDLE-ONLY CREDIT GUARD CONTROLS (NEVER impacts or shrinks running sweeps!) ===
STARTING_COMPUTE_UNITS = None   # Optional: e.g. 95.0 (from Colab top-right RAM/Disk -> Resources pane)
COLAB_CU_PER_HR = None          # Optional: override hourly burn rate if shown in Resources pane
HARD_BLOCK_EXPERIMENTS = False  # False = NEVER block/abort active sweeps (monitor & idle-disconnect ONLY!)
IDLE_DISCONNECT_MINUTES = 10    # Auto-release GPU ONLY if idle (no sweep running + SM < 5%) for 10 min
MAX_SESSION_CU = 6.0            # Soft warning threshold (only hard-blocks if HARD_BLOCK_EXPERIMENTS=True)
MIN_RESERVE_CU = 15.0           # Soft reserve warning threshold

assert torch.cuda.is_available(), "No GPU detected! Go to Runtime -> Change runtime type -> Select L4, A100, or H100."

gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)


@dataclass(frozen=True)
class GpuSpec:
    sku: str
    vram_gb: int
    compute_cap: tuple[int, int]
    supports_bf16: bool
    supports_fp8: bool
    est_cu_per_hr: float
    hbm_bw_tb_s: float


COLAB_GPU_CATALOG = (
    GpuSpec("T4",       16, (7, 5),  False, False, 1.96, 0.32),
    GpuSpec("L4",       24, (8, 9),  True,  True,  4.82, 0.30),
    GpuSpec("A100",     80, (8, 0),  True,  False, 11.77, 2.04),
    GpuSpec("RTX PRO",  96, (12, 0), True,  True,  12.50, 1.60),  # Colab G4: RTX PRO 6000 Blackwell (96GB GDDR7)
    GpuSpec("H100",     80, (9, 0),  True,  True,  18.50, 3.35),
)


class CreditBudgetExceeded(RuntimeError):
    pass


@dataclass
class CreditGuard:
    gpu_name: str
    starting_cu: float | None = None
    cu_per_hr_override: float | None = None
    max_session_cu: float = 6.0
    min_reserve_cu: float = 15.0
    hard_block: bool = False
    warn_at_pct: float = 0.75
    start_ts: float = field(default_factory=time.monotonic)
    is_busy: bool = False
    last_active_ts: float = field(default_factory=time.monotonic)

    def mark_busy(self, busy: bool) -> None:
        self.is_busy = busy
        self.last_active_ts = time.monotonic()

    @property
    def spec(self) -> GpuSpec:
        up = self.gpu_name.upper()
        for s in COLAB_GPU_CATALOG:
            if s.sku in up:
                return s
        if "BLACKWELL" in up or "6000" in up:
            return GpuSpec("G4-Blackwell", 96, (12, 0), True, True, 12.50, 1.60)
        return GpuSpec(self.gpu_name, 16, (8, 0), True, False, 8.0, 1.0)

    @property
    def cu_per_hr(self) -> float:
        return self.cu_per_hr_override if self.cu_per_hr_override is not None else self.spec.est_cu_per_hr

    @property
    def elapsed_min(self) -> float:
        return (time.monotonic() - self.start_ts) / 60.0

    @property
    def session_cu_used(self) -> float:
        return (self.elapsed_min / 60.0) * self.cu_per_hr

    @property
    def remaining_account_cu(self) -> float | None:
        return max(0.0, self.starting_cu - self.session_cu_used) if self.starting_cu is not None else None

    def _gpu_sm_util(self) -> float | None:
        if not shutil.which("nvidia-smi"):
            return None
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=2.0,
            )
            return float(out.strip().splitlines()[0])
        except Exception:
            return None

    def status(self, stage: str = "") -> str:
        tag = f"[{stage}] " if stage else ""
        acct = f" | Account Left: ~{self.remaining_account_cu:.2f} CU" if self.remaining_account_cu is not None else ""
        return (
            f"[CreditGuard] {tag}{self.spec.sku} ({self.cu_per_hr:.2f} CU/hr) | "
            f"Elapsed={self.elapsed_min:.1f}m | Session={self.session_cu_used:.2f} CU{acct}"
        )

    def check_before_experiment(self, experiment: str, est_minutes: float = 2.0) -> None:
        proj_cost = (est_minutes / 60.0) * self.cu_per_hr
        proj_session = self.session_cu_used + proj_cost
        print(self.status(f"Pre-check: {experiment}"))
        if proj_session > self.max_session_cu:
            msg = f"Projected session spend ({proj_session:.2f} CU) exceeds soft budget ({self.max_session_cu:.2f} CU)."
            if self.hard_block:
                raise CreditBudgetExceeded(f"BLOCKED '{experiment}': {msg}")
            print(f"[CreditGuard INFO] {msg} (Continuing sweep — HARD_BLOCK_EXPERIMENTS=False)")
        if self.remaining_account_cu is not None and (self.remaining_account_cu - proj_cost) < self.min_reserve_cu:
            msg = f"Projected balance would drop below MIN_RESERVE_CU ({self.min_reserve_cu:.2f} CU)."
            if self.hard_block:
                raise CreditBudgetExceeded(f"BLOCKED '{experiment}': {msg}")
            print(f"[CreditGuard WARN] {msg} (Continuing sweep — HARD_BLOCK_EXPERIMENTS=False)")

    def start_idle_watchdog(self, idle_minutes: float = 10.0) -> None:
        # Background daemon: NEVER touches active sweeps (is_busy=True).
        # Releases Colab GPU ONLY if forgotten idle (SM < 5%) for idle_minutes straight.
        def _watch() -> None:
            while True:
                time.sleep(30.0)
                if self.is_busy:
                    self.last_active_ts = time.monotonic()
                    continue
                sm = self._gpu_sm_util()
                if sm is not None and sm >= 5.0:
                    self.last_active_ts = time.monotonic()
                    continue
                idle_m = (time.monotonic() - self.last_active_ts) / 60.0
                if idle_m >= idle_minutes:
                    print(f"\\n[IdleWatchdog] GPU idle for {idle_m:.1f}m (SM < 5%, no sweep active) -> releasing runtime to save credits!")
                    subprocess.run(["pkill", "-f", "vllm.entrypoints"], stderr=subprocess.DEVNULL)
                    try:
                        from google.colab import runtime
                        runtime.unassign()
                    except Exception:
                        pass
                    return
        t = threading.Thread(target=_watch, daemon=True)
        t.start()

    def print_hardware_optimizer(self, need_fp8: bool = True, model_params_b: float = 14.0) -> None:
        print("\\n=== Colab Hardware & Credit Optimizer ===")
        print(f"{'GPU':6s} | {'VRAM':6s} | {'FP8':5s} | {'Rate (CU/hr)':12s} | {'Hrs Left':10s} | Recommendation")
        print("-" * 86)
        min_vram = max(14, int(model_params_b * 2.5))
        eligible = [s for s in COLAB_GPU_CATALOG if s.vram_gb >= min_vram and (s.supports_fp8 or not need_fp8)]
        cheapest = min(eligible, key=lambda s: s.est_cu_per_hr) if eligible else None
        for s in COLAB_GPU_CATALOG:
            hrs = f"{(self.remaining_account_cu / s.est_cu_per_hr):.1f}h" if self.remaining_account_cu is not None else "set bal"
            if cheapest and s.sku == cheapest.sku:
                rec = "BEST CREDIT VALUE (all steps + FP8!)"
            elif s.sku == "H100":
                rec = "Flagship Hopper (14B Heavy Roofline + 2x FP8)"
            elif s.vram_gb < min_vram:
                rec = f"Too small (<{min_vram}GB)"
            elif not s.supports_bf16:
                rec = "Cheapest (FP16 only; no BF16/FP8)"
            elif need_fp8 and not s.supports_fp8:
                rec = "Great for BF16 Steps 0-3 (no native FP8)"
            else:
                rec = "Viable (higher credit burn)"
            print(f"{s.sku:6s} | {s.vram_gb:4d}GB | {('Yes' if s.supports_fp8 else 'No'):5s} | {s.est_cu_per_hr:10.2f}/h | {hrs:10s} | {rec}")


guard = CreditGuard(
    gpu_name=gpu_name,
    starting_cu=STARTING_COMPUTE_UNITS,
    cu_per_hr_override=COLAB_CU_PER_HR,
    max_session_cu=MAX_SESSION_CU,
    min_reserve_cu=MIN_RESERVE_CU,
    hard_block=HARD_BLOCK_EXPERIMENTS,
)
guard.start_idle_watchdog(idle_minutes=IDLE_DISCONNECT_MINUTES)

def report_credit_usage(stage: str = "") -> None:
    print(guard.status(stage))

SUPPORTS_BF16 = (cc_major, cc_minor) >= (8, 0)
SUPPORTS_FP8 = (cc_major, cc_minor) >= (8, 9)  # L4 (SM89) & H100 (SM90)

# Sweep sizing is driven purely by GPU VRAM capacity (never throttled by CreditGuard!)
BASELINE_DTYPE = "bfloat16" if SUPPORTS_BF16 else "half"
if vram_gb >= 70:
    # Full Heavy H100/A100-80GB Roofline Profile: Qwen2.5-14B (~29.5 GB BF16, ~14.8 GB FP8)
    MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
    MAX_MODEL_LEN = 8192
    SWEEP_CONCURRENCIES = (1, 16, 64, 128)
    SWEEP_REQS = 32
    SWEEP_MAX_TOKENS = 96
    SWEEP_WARMUP = 2
    CHUNKED_BATCH_TOKENS = 2048
    FP8_BATCH_TOKENS = 4096
elif vram_gb >= 35:
    # A100-40GB Profile: Qwen2.5-7B (~15.2 GB BF16)
    MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
    MAX_MODEL_LEN = 8192
    SWEEP_CONCURRENCIES = (1, 8, 32, 64)
    SWEEP_REQS = 24
    SWEEP_MAX_TOKENS = 96
    SWEEP_WARMUP = 2
    CHUNKED_BATCH_TOKENS = 2048
    FP8_BATCH_TOKENS = 4096
elif vram_gb >= 20:
    # Full L4-24GB Profile: Qwen2.5-3B (~6.2 GB BF16, ~3.1 GB FP8) with 8192 ctx
    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    MAX_MODEL_LEN = 8192
    SWEEP_CONCURRENCIES = (1, 8, 32)
    SWEEP_REQS = 24
    SWEEP_MAX_TOKENS = 96
    SWEEP_WARMUP = 2
    CHUNKED_BATCH_TOKENS = 1024
    FP8_BATCH_TOKENS = 2048
else:
    # T4-16GB (SM75) Profile: FP16 only (no BF16/FP8, no FlashAttention-2)
    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    MAX_MODEL_LEN = 4096
    SWEEP_CONCURRENCIES = (1, 8, 16)
    SWEEP_REQS = 16
    SWEEP_MAX_TOKENS = 64
    SWEEP_WARMUP = 2
    CHUNKED_BATCH_TOKENS = 1024
    FP8_BATCH_TOKENS = 1024

# Safe boot speedups across ALL GPU generations:
# - hf_transfer: fast Rust Hugging Face downloads
# - VLLM_USE_FLASHINFER_SAMPLER=0: avoids ~4 min first-boot FlashInfer sampler JIT on all GPUs
# - Let vLLM auto-pick the best attention backend per GPU & dtype (FA3 on H100, FlashInfer on L4 FP8, XFormers on T4 SM75)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

print("=" * 72)
print(f"Python: {platform.python_version()} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
print(f"GPU:    {gpu_name} | Compute Capability: SM{cc_major}{cc_minor} | VRAM: {vram_gb:.1f} GB")
print(f"Profile: MODEL={MODEL_ID} | DTYPE={BASELINE_DTYPE} | MAX_MODEL_LEN={MAX_MODEL_LEN}")
print(f"Sweep:  C={SWEEP_CONCURRENCIES}, max_tokens={SWEEP_MAX_TOKENS}, chunk_tokens={CHUNKED_BATCH_TOKENS} | Idle Watchdog={IDLE_DISCONNECT_MINUTES}m")
print("=" * 72)

guard.print_hardware_optimizer(need_fp8=True, model_params_b=14.0 if "14B" in MODEL_ID else (3.0 if "3B" in MODEL_ID else 7.0))
report_credit_usage("Hardware Check")
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 2: Fast uv Install (Saves 3-5 min of GPU credits!)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Step 0.1: Fast Install of vLLM (Credit-Optimized — ~30–60s with Live Progress)

Why this is **5x faster** than `pip install -q --upgrade vllm`:
- Uses **`uv`** (Rust package installer) instead of slow pip dependency resolution.
- **No `--upgrade`**, so it avoids re-downloading 3 GB of preinstalled PyTorch/CUDA wheels unless strictly required.
- Installs **`hf_transfer`** so model weights download at multi-Gbps speed.
- Shows **live progress** (never sits silently!).
"""
        )
    )

    cells.append(
        code_cell(
            """
%%bash
set -e
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
echo ">>> Installing vllm, httpx, hf_transfer with uv (live progress)..."
uv pip install --system --no-cache vllm httpx hf_transfer
python3 -c "import vllm, httpx, torch; print(f'[OK] vLLM={vllm.__version__} | torch={torch.__version__} | CUDA={torch.cuda.is_available()}')"
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 3: Optional Hugging Face Token
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
### Optional: Switch Model or Add `HF_TOKEN` (Skip if using default Qwen2.5!)
Default `Qwen/Qwen2.5-3B-Instruct` / `7B-Instruct` are **ungated** (zero setup). Only uncomment below if you want to benchmark a gated model like `meta-llama/Llama-3.1-8B-Instruct`.
"""
        )
    )

    cells.append(
        code_cell(
            """
# Optional: Uncomment to switch to a gated Llama model using Colab Secrets
# from google.colab import userdata
# os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
# MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

print("Active model:", MODEL_ID)
report_credit_usage("Ready to Load Engine")
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 4: Core Lab Engine
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Optional: DriftGuard Self-Serving Config Tune-In & Derivative Engine
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
### Optional: Enable DriftGuard (Self-Serving Config Tune-In & Derivative Drift Engine)

Automatically tracks real inference output drift **$D(t)$**, velocity **$dD/dt$**, and acceleration **$d^2D/dt^2$** every time `server.start(...)` changes vLLM flags or `run_sweep(...)` steps through concurrency levels.

- **Live Dashboard Mode:** Run `make dev-api`, `make dev-web`, and `cloudflared tunnel --url http://localhost:8000` in `inference-drift-guard`, then paste the `https://....trycloudflare.com` URL into `DRIFTGUARD_API_URL` below.
- **Standalone Colab Mode:** Leave `DRIFTGUARD_API_URL = ""` — works out of the box with zero extra installs and saves `driftguard_trace.json` + `driftguard_derivatives.png` into `/content/vllm_lab_results` (archived to Google Drive by Module 7).
"""
        )
    )

    cells.append(
        code_cell(
            r'''
# === DriftGuard Integration Controls ===
ENABLE_DRIFTGUARD = True
DRIFTGUARD_API_URL = ""  # Optional: e.g. "https://your-tunnel.trycloudflare.com"
DRIFTGUARD_ENDPOINT_NAME = "colab-vllm-lab"

import hashlib
import json as _dg_json
import math as _dg_math
import re as _dg_re
from collections import Counter as _dg_Counter
from datetime import datetime as _dg_dt, timedelta as _dg_td, timezone as _dg_tz
from pathlib import Path as _dg_Path

import httpx as _dg_httpx


def _dg_parse_vllm_args(model_name: str, vllm_args: list[str], engine_version: str, gpu: str) -> dict:
    flags = {"gpu": gpu, "chunked_prefill": False, "prefix_caching": False}
    dtype = "float16"
    quant = None
    i = 0
    while i < len(vllm_args):
        raw = vllm_args[i].strip()
        if not raw.startswith("--"):
            i += 1
            continue
        if "=" in raw:
            k, v = raw[2:].split("=", 1)
        elif i + 1 < len(vllm_args) and not vllm_args[i + 1].startswith("--"):
            k, v = raw[2:], vllm_args[i + 1]
            i += 1
        else:
            k, v = raw[2:], True
        if k == "dtype":
            dtype = str(v)
            flags["dtype"] = dtype
        elif k == "quantization":
            quant = str(v)
        elif k == "enable-chunked-prefill":
            flags["chunked_prefill"] = True
        elif k == "no-enable-chunked-prefill":
            flags["chunked_prefill"] = False
        elif k == "enable-prefix-caching":
            flags["prefix_caching"] = True
        elif k == "no-enable-prefix-caching":
            flags["prefix_caching"] = False
        else:
            flags[k.replace("-", "_")] = v
        i += 1
    return {
        "model_name": model_name,
        "model_version": "hf-main",
        "serving_engine": "vllm",
        "engine_version": engine_version,
        "quantization": quant or dtype,
        "endpoint_url": "http://127.0.0.1:8000/v1",
        "extra_metadata": flags,
    }


def _dg_hash_cfg(profile: dict) -> str:
    raw = _dg_json.dumps(profile, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


class ColabDriftTracker:
    """Zero-friction DriftGuard hook for VLLMServerManager + run_sweep."""

    def __init__(self, enabled: bool = True, api_url: str = "", endpoint_name: str = "colab-vllm-lab") -> None:
        self.enabled = enabled
        self.api_url = api_url.strip().rstrip("/")
        self.endpoint_name = endpoint_name
        self.endpoint_id: str | None = None
        self._bridge = None
        self._clock = _dg_dt.now(_dg_tz.utc).replace(second=0, microsecond=0)
        self._prev_profile: dict | None = None
        self._prev_hash: str | None = None
        self.tune_mode = "watching"
        self.sampling_rate = 0.10
        self.config_changes: list[dict] = []
        self.series: list[dict] = []
        self._baseline_centroid: _dg_Counter | None = None
        self._baseline_len = 100.0
        self._baseline_lat = 100.0
        self._ema_drift: float | None = None

        if self.enabled and not self.api_url:
            try:
                from driftguard import VLLMLabBridge
                out_dir = _dg_Path(globals().get("RESULTS_DIR", "/content/vllm_lab_results"))
                out_dir.mkdir(parents=True, exist_ok=True)
                self._bridge = VLLMLabBridge(
                    endpoint_name=self.endpoint_name,
                    db_path=str(out_dir / "t4_vllm_drift.db"),
                )
                print("[DriftGuard] Using local driftguard SDK -> t4_vllm_drift.db")
            except ImportError:
                print("[DriftGuard] Built-in Colab derivative tracker active (set DRIFTGUARD_API_URL for live dashboard)")
        elif self.enabled and self.api_url:
            print(f"[DriftGuard] Live streaming enabled -> {self.api_url}")

    def _get_vllm_ver(self) -> str:
        try:
            import vllm
            return str(getattr(vllm, "__version__", "unknown"))
        except Exception:
            return "unknown"

    def _get_gpu_name(self) -> str:
        return str(globals().get("gpu_name", "NVIDIA-T4"))

    def on_vllm_start(self, experiment: str, model: str, vllm_args: list[str]) -> None:
        if not self.enabled:
            return
        vllm_ver = self._get_vllm_ver()
        gpu = self._get_gpu_name()
        profile = _dg_parse_vllm_args(model, vllm_args, vllm_ver, gpu)
        cfg_hash = _dg_hash_cfg(profile)

        if self.api_url:
            try:
                if not self.endpoint_id:
                    r = _dg_httpx.post(
                        f"{self.api_url}/api/endpoints",
                        json={
                            "name": self.endpoint_name,
                            "environment": "colab-gpu",
                            "upstream_url": "http://127.0.0.1:8000/v1",
                            "base_sampling_rate": 0.10,
                            "config": profile,
                        },
                        timeout=20.0,
                    )
                    r.raise_for_status()
                    ep = r.json()
                    self.endpoint_id = ep["id"]
                    print(f"[DriftGuard] Registered endpoint {self.endpoint_id} ({ep['tune_mode'].upper()} 10%)")
                else:
                    r = _dg_httpx.post(
                        f"{self.api_url}/api/endpoints/{self.endpoint_id}/config",
                        json={"config": profile, "note": f"vLLM lab: {experiment}"},
                        timeout=20.0,
                    )
                    r.raise_for_status()
                    data = r.json()
                    ep = data["endpoint"]
                    chg = data.get("change_event")
                    self.tune_mode = ep["tune_mode"]
                    self.sampling_rate = ep["current_sampling_rate"]
                    if chg:
                        self.config_changes.append({"bucket_index": len(self.series), **chg})
                        print(f"[DriftGuard] CONFIG CHANGE -> {self.tune_mode.upper()} ({int(self.sampling_rate*100)}%) | {chg['changed_dimensions']}")
            except Exception as exc:
                print(f"[DriftGuard WARN] Remote config push failed (continuing lab): {exc}")
        elif self._bridge is not None:
            ep, chg = self._bridge.on_vllm_start(
                experiment=experiment,
                model=model,
                vllm_args=vllm_args,
                vllm_version=vllm_ver,
                gpu_name=gpu,
            )
            self.tune_mode = ep.tune_mode.value
            self.sampling_rate = ep.current_sampling_rate
            if chg is not None:
                self.config_changes.append({"bucket_index": len(self.series), **chg.model_dump(mode="json")})
                print(f"[DriftGuard] CONFIG CHANGE -> {self.tune_mode.upper()} ({int(self.sampling_rate*100)}%) | {chg.changed_dimensions}")

        if self._prev_hash is not None and cfg_hash != self._prev_hash:
            diffs = []
            if self._prev_profile["model_name"] != profile["model_name"]:
                diffs.append(f"model: {self._prev_profile['model_name']} -> {profile['model_name']}")
            if self._prev_profile["quantization"] != profile["quantization"]:
                diffs.append(f"quantization: {self._prev_profile['quantization']} -> {profile['quantization']}")
            for k in sorted(set(self._prev_profile["extra_metadata"]) | set(profile["extra_metadata"])):
                bv, cv = self._prev_profile["extra_metadata"].get(k), profile["extra_metadata"].get(k)
                if bv != cv:
                    diffs.append(f"{k}: {bv} -> {cv}")
            self.tune_mode = "tuned_in"
            self.sampling_rate = 1.0
            if not self.api_url and self._bridge is None:
                self.config_changes.append({
                    "experiment": experiment,
                    "bucket_index": len(self.series),
                    "changed_dimensions": diffs,
                    "new_hash": cfg_hash,
                })
                print(f"[DriftGuard] AUTO TUNE-IN (100% capture) on {experiment} | {diffs}")

        self._prev_profile = profile
        self._prev_hash = cfg_hash

    def record_sweep_batch(self, experiment: str, workload: str, concurrency: int, samples: list, metrics: list) -> None:
        if not self.enabled or not metrics:
            return

        events = []
        for idx, m in enumerate(metrics):
            s = samples[idx] if idx < len(samples) else None
            prompt_preview = str(s.messages[-1]["content"])[:140] if (s and getattr(s, "messages", None)) else ""
            out = str(getattr(m, "output_text", "") or "").strip()
            expects_json = "json" in prompt_preview.lower()
            json_valid = None
            if expects_json:
                try:
                    _dg_json.loads(out)
                    json_valid = True
                except Exception:
                    json_valid = False
            events.append({
                "endpoint_id": self.endpoint_id or "local",
                "timestamp": (self._clock + _dg_td(seconds=idx * 4)).isoformat(),
                "config_hash": self._prev_hash or "",
                "prompt_preview": prompt_preview,
                "output_text": out,
                "expected_json": expects_json,
                "json_valid": json_valid,
                "latency_ms": float(getattr(m, "e2e_ms", 0.0)),
                "prompt_tokens": int(getattr(m, "prompt_tokens", 0)),
                "completion_tokens": int(getattr(m, "output_tokens", 0)),
                "finish_reason": getattr(m, "finish_reason", None),
                "error": getattr(m, "error", None),
            })

        self._clock += _dg_td(minutes=5)

        if self.api_url and self.endpoint_id:
            try:
                r = _dg_httpx.post(
                    f"{self.api_url}/api/endpoints/{self.endpoint_id}/traffic",
                    json={"events": events},
                    timeout=20.0,
                )
                r.raise_for_status()
                an = r.json()
                self.series = an["series"]
                self.tune_mode = an["endpoint"]["tune_mode"]
                self.sampling_rate = an["endpoint"]["current_sampling_rate"]
                print(
                    f"  [DriftGuard] {experiment} ({workload} C={concurrency}) | "
                    f"D(t)={an['current_drift_index']:.3f} | dD/dt={an['current_velocity']:+.3f} | "
                    f"d2D/dt2={an['current_acceleration']:+.3f} | {self.tune_mode.upper()} ({int(self.sampling_rate*100)}%)"
                )
                return
            except Exception as exc:
                print(f"  [DriftGuard WARN] Remote traffic push failed: {exc}")

        if self._bridge is not None:
            an = self._bridge.record_sweep_results(samples, metrics)
            self.series = [p.model_dump(mode="json") for p in an.series]
            self.tune_mode = an.endpoint.tune_mode.value
            self.sampling_rate = an.endpoint.current_sampling_rate
            print(
                f"  [DriftGuard] {experiment} ({workload} C={concurrency}) | "
                f"D(t)={an.current_drift_index:.3f} | dD/dt={an.current_velocity:+.3f} | "
                f"d2D/dt2={an.current_acceleration:+.3f} | {self.tune_mode.upper()} ({int(self.sampling_rate*100)}%)"
            )
            return

        texts = [e["output_text"] for e in events if e["output_text"]]
        bag = _dg_Counter()
        for t in texts:
            bag.update(_dg_re.findall(r"[a-z0-9_]+", t.lower()))
            if "```" in t:
                bag["__fence__"] += 3
        avg_len = sum(max(1, len(e["output_text"])) for e in events) / len(events)
        avg_lat = sum(e["latency_ms"] for e in events) / len(events)
        err_rate = sum(1 for e in events if e["error"] or e["json_valid"] is False) / len(events)

        if self._baseline_centroid is None:
            self._baseline_centroid = bag
            self._baseline_len = avg_len
            self._baseline_lat = max(avg_lat, 1.0)

        dot = sum(v * self._baseline_centroid[k] for k, v in bag.items() if k in self._baseline_centroid)
        na = _dg_math.sqrt(sum(v * v for v in bag.values()))
        nb = _dg_math.sqrt(sum(v * v for v in self._baseline_centroid.values()))
        sem_shift = 0.0 if (na == 0 or nb == 0) else max(0.0, min(1.0, 1.0 - dot / (na * nb)))
        len_shift = min(1.0, abs(avg_len - self._baseline_len) / max(self._baseline_len, 1.0))
        lat_shift = min(1.0, max(0.0, (avg_lat - self._baseline_lat) / max(self._baseline_lat, 1.0)))
        raw_d = round(min(1.0, 0.45 * sem_shift + 0.35 * err_rate + 0.12 * len_shift + 0.08 * lat_shift), 4)
        self._ema_drift = raw_d if self._ema_drift is None else round(0.45 * raw_d + 0.55 * self._ema_drift, 4)

        prev_d = self.series[-1]["drift_index"] if self.series else self._ema_drift
        prev_v = self.series[-1]["first_derivative"] if self.series else 0.0
        vel = round(self._ema_drift - prev_d, 4)
        acc = round(vel - prev_v, 4)
        if vel >= 0.11 or self._ema_drift >= 0.25:
            self.tune_mode, self.sampling_rate = "alerting", 1.0
        elif vel >= 0.055 or self._ema_drift >= 0.12:
            self.tune_mode, self.sampling_rate = "tuned_in", 0.75
        else:
            self.tune_mode, self.sampling_rate = "watching", 0.10

        point = {
            "bucket_label": f"{experiment[:10]}·C{concurrency}",
            "experiment": experiment,
            "workload": workload,
            "concurrency": concurrency,
            "drift_index": self._ema_drift,
            "first_derivative": vel,
            "second_derivative": acc,
            "semantic_shift": round(sem_shift, 4),
            "format_error_rate": round(err_rate, 4),
        }
        self.series.append(point)
        print(
            f"  [DriftGuard] {experiment} ({workload} C={concurrency}) | "
            f"D(t)={self._ema_drift:.3f} | dD/dt={vel:+.3f} | d2D/dt2={acc:+.3f} | "
            f"{self.tune_mode.upper()} ({int(self.sampling_rate*100)}%)"
        )
        out_path = _dg_Path(globals().get("RESULTS_DIR", "/content/vllm_lab_results")) / "driftguard_trace.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_dg_json.dumps({"config_changes": self.config_changes, "series": self.series}, indent=2))


drift_tracker = ColabDriftTracker(
    enabled=ENABLE_DRIFTGUARD,
    api_url=DRIFTGUARD_API_URL,
    endpoint_name=DRIFTGUARD_ENDPOINT_NAME,
)
'''
        )
    )

    cells.append(
        md_cell(
            """
## Module 1: Load the E2E Benchmark, Telemetry & Server Manager Engine

Run once to load:
- **`VLLMServerManager`**: Cleanly starts/stops `vllm serve`, kills stale GPU workers between experiments (no VRAM OOMs), and streams live startup progress.
- **`stream_chat_completion`**: Async OpenAI SSE client measuring exact **TTFT**, **TPOT**, **per-token ITL**, and **E2E latency**.
- **`TelemetryCollector`**: Polls vLLM Prometheus `/metrics` (KV cache %, waiting queue, preemptions, prefix cache hit rate) + `nvidia-smi` (SM util, VRAM, watts).
- **`run_e2e_test_suite`**: 4-layer E2E verification gate (health, streaming, **quantization correctness guardrails**, `/metrics`).
"""
        )
    )

    cells.append(
        code_cell(
            """
import asyncio
import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

RESULTS_DIR = Path("/content/vllm_lab_results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:8000"

DEFAULT_SLOS = {
    "ttft_p95_ms": 500.0,
    "tpot_p95_ms": 35.0,
    "max_error_rate": 0.0,
    "max_preemptions": 0,
}


class VLLMServerManager:
    def __init__(self, port: int = 8000) -> None:
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path: Path | None = None
        self.current_experiment: str | None = None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            print(f"[server] Stopping vLLM ({self.current_experiment})...")
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
        self.proc = None
        subprocess.run(["pkill", "-f", "vllm.entrypoints"], stderr=subprocess.DEVNULL)
        time.sleep(2.0)

    def start(self, experiment: str, model: str, vllm_args: list[str], timeout_s: int = 360) -> None:
        # Mark busy so IdleWatchdog NEVER fires during startup or sweeps
        if "guard" in globals():
            guard.mark_busy(True)
            guard.check_before_experiment(experiment, est_minutes=2.0)
        self.stop()
        self.current_experiment = experiment
        self.log_path = Path(f"/tmp/vllm_{experiment}.log")

        cmd = [
            "vllm",
            "serve",
            model,
            "--host=127.0.0.1",
            f"--port={self.port}",
            *vllm_args,
        ]
        print("=" * 72)
        print(f"Launching Experiment: {experiment}")
        print("Command:")
        print("  " + " \\\\\\n    ".join(cmd))
        print(f"Server logs: {self.log_path}")
        print("=" * 72)

        log_f = self.log_path.open("wb")
        proc_env = os.environ.copy()
        # Let vLLM auto-select its optimal FP8-KV attention backend (FA3/FlashInfer) when --kv-cache-dtype=fp8 is used
        if any("kv-cache-dtype=fp8" in a for a in vllm_args):
            proc_env.pop("VLLM_ATTENTION_BACKEND", None)
        self.proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=proc_env,
        )

        t0 = time.monotonic()
        last_report = 0.0
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(
                    f"vLLM exited early with code {self.proc.returncode}!\\n"
                    f"--- Last server logs ---\\n{tail}"
                )
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    print(f"[server] READY in {time.monotonic() - t0:.1f}s -> {self.base_url}")
                    if "drift_tracker" in globals() and drift_tracker is not None:
                        drift_tracker.on_vllm_start(experiment=experiment, model=model, vllm_args=vllm_args)
                    return
            except httpx.HTTPError:
                pass

            elapsed = time.monotonic() - t0
            if elapsed - last_report >= 12.0:
                last_report = elapsed
                lines = self.log_path.read_text(errors="replace").strip().splitlines()
                hint = lines[-1][:110] if lines else "starting..."
                print(f"[server] Waiting for /health ({elapsed:.0f}s)... | {hint}")
            time.sleep(2.0)

        self.stop()
        raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s. Inspect {self.log_path}")


server = VLLMServerManager(port=8000)


@dataclass(frozen=True)
class PromptSample:
    request_id: str
    messages: list[dict[str, str]]
    max_tokens: int
    tag: str = "standard"


SHARED_SYSTEM_DOCS = (
    "You are a senior GPU performance engineer. Use this handbook to answer concisely.\\n\\n"
    + "\\n".join(
        f"[Section {i:02d}] H100 SXM5 GPUs have 80GB HBM3 at 3.35 TB/s bandwidth, "
        f"Hopper FP8 Tensor Cores at 1979 TFLOPS dense, and 900 GB/s NVLink 4.0. "
        f"PagedAttention partitions KV cache into fixed blocks to eliminate internal "
        f"fragmentation and enable copy-on-write prefix sharing across concurrent sequences."
        for i in range(1, 28)
    )
)

LONG_CONTEXT_FILLER = "\\n".join(
    f"Log line {i:04d}: cluster=h100-prod node=gpu-{i%8} step={i*10} "
    f"kv_blocks_used={120 + (i % 50)} prefill_tokens={512 + (i % 256)} status=OK"
    for i in range(1, 65)
)


def build_workload(workload_name: str, num_requests: int, max_tokens: int = 64) -> list[PromptSample]:
    samples: list[PromptSample] = []
    if workload_name == "balanced_chat":
        topics = [
            "Explain why LLM decode is memory-bandwidth-bound on an H100 GPU.",
            "Compare PagedAttention to contiguous KV cache allocation in 3 bullet points.",
            "What is the difference between TTFT and TPOT in LLM serving SLOs?",
            "Why does increasing batch size improve GPU utilization during token decoding?",
            "Explain how FP8 Tensor Cores on Hopper accelerate both prefill and decode.",
            "When should you prefer Data Parallelism over Tensor Parallelism for an 8B model?",
        ]
        for i in range(num_requests):
            samples.append(
                PromptSample(
                    request_id=f"chat-{i:04d}",
                    messages=[
                        {"role": "system", "content": "You are a concise GPU systems tutor."},
                        {"role": "user", "content": f"(Request #{i}) {topics[i % len(topics)]}"},
                    ],
                    max_tokens=max_tokens,
                    tag="balanced",
                )
            )
        return samples

    if workload_name == "shared_prefix_rag":
        questions = [
            "What is the HBM3 bandwidth of an H100 SXM5?",
            "How does PagedAttention prevent KV cache fragmentation?",
            "What is the dense FP8 throughput of Hopper Tensor Cores?",
            "Why does NVLink 4.0 bandwidth matter for Tensor Parallelism?",
        ]
        for i in range(num_requests):
            samples.append(
                PromptSample(
                    request_id=f"rag-{i:04d}",
                    messages=[
                        {"role": "system", "content": SHARED_SYSTEM_DOCS},
                        {"role": "user", "content": f"Question #{i}: {questions[i % len(questions)]}"},
                    ],
                    max_tokens=max_tokens,
                    tag="shared_prefix",
                )
            )
        return samples

    if workload_name == "mixed_long_prefill":
        for i in range(num_requests):
            if i % 4 == 0:
                samples.append(
                    PromptSample(
                        request_id=f"long-{i:04d}",
                        messages=[
                            {"role": "system", "content": "Summarize anomalies in these cluster logs."},
                            {"role": "user", "content": f"Batch #{i} unique logs:\\n{LONG_CONTEXT_FILLER}\\nSummarize in 2 sentences."},
                        ],
                        max_tokens=max(32, max_tokens // 2),
                        tag="long_prefill",
                    )
                )
            else:
                samples.append(
                    PromptSample(
                        request_id=f"short-{i:04d}",
                        messages=[
                            {"role": "system", "content": "Be brief and accurate."},
                            {"role": "user", "content": f"Request #{i}: List 5 facts about CUDA graphs."},
                        ],
                        max_tokens=max_tokens,
                        tag="short_decode",
                    )
                )
        return samples

    if workload_name == "compute_kv_stress":
        # Unique ~1,800-token prompts x high concurrency -> stresses Hopper Tensor Cores
        # (prefill compute), HBM3 bandwidth (decode), AND KV cache memory saturation!
        for i in range(num_requests):
            unique_logs = "\\n".join(
                f"Req={i:04d} Line={j:03d} gpu=h100-sxm5 sm_clock=1980MHz hbm3_bw=3350GBs "
                f"kv_block={((i * 37 + j * 13) % 4096):04d} batch_tokens={2048 + ((i + j) % 512)} ok=true"
                for j in range(1, 55)
            )
            samples.append(
                PromptSample(
                    request_id=f"stress-{i:04d}",
                    messages=[
                        {"role": "system", "content": "Analyze GPU telemetry and summarize bottlenecks concisely."},
                        {"role": "user", "content": f"Telemetry dump #{i}:\\n{unique_logs}\\nGive a 3-point summary."},
                    ],
                    max_tokens=max_tokens,
                    tag="compute_kv_stress",
                )
            )
        return samples

    raise ValueError(f"Unknown workload: {workload_name}")


@dataclass
class RequestMetrics:
    request_id: str
    tag: str
    ok: bool
    status_code: int
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    tpot_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    output_text: str = ""
    error: str | None = None


async def discover_model(client: httpx.AsyncClient, base_url: str = BASE_URL) -> str:
    resp = await client.get(f"{base_url}/v1/models", timeout=15.0)
    resp.raise_for_status()
    return str(resp.json()["data"][0]["id"])


async def stream_chat_completion(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    request_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 64,
    temperature: float = 0.0,
    tag: str = "standard",
) -> RequestMetrics:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itl_list: list[float] = []
    chunks = 0
    parts: list[str] = []
    p_tok = 0
    o_tok = 0
    finish_reason: str | None = None

    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=120.0) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                return RequestMetrics(
                    request_id=request_id, tag=tag, ok=False, status_code=resp.status_code,
                    e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                    error=f"HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:250]}",
                )
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                ev = json.loads(data_str)
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    p_tok = int(usage.get("prompt_tokens") or p_tok)
                    o_tok = int(usage.get("completion_tokens") or o_tok)
                choices = ev.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                content = (c0.get("delta") or {}).get("content")
                if content:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itl_list.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks += 1
                    parts.append(content)

        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
        eff_out = o_tok if o_tok > 0 else chunks
        tpot_ms = (max(0.0, e2e_ms - ttft_ms) / (eff_out - 1)) if eff_out > 1 else 0.0
        return RequestMetrics(
            request_id=request_id, tag=tag, ok=True, status_code=200,
            ttft_ms=round(ttft_ms, 3), e2e_ms=round(e2e_ms, 3), tpot_ms=round(tpot_ms, 3),
            itl_ms=[round(x, 3) for x in itl_list], prompt_tokens=p_tok,
            output_tokens=eff_out, finish_reason=finish_reason, output_text="".join(parts),
        )
    except Exception as exc:
        return RequestMetrics(
            request_id=request_id, tag=tag, ok=False, status_code=0,
            e2e_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
            error=f"{type(exc).__name__}: {exc}",
        )


PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\\{[^}]*\\})?\\s+([+-]?[0-9.eE+-]+)")


def parse_prometheus_text(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE_RE.match(line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def _first_present(d: dict[str, float], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        if k in d:
            return d[k]
    return default


def sample_nvidia_smi() -> dict[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=2.0,
        )
        r = out.strip().splitlines()[0].split(",")
        return {
            "gpu_sm_util_pct": float(r[0]),
            "gpu_mem_used_gb": float(r[1]) / 1024.0,
            "gpu_power_w": float(r[2]),
        }
    except Exception:
        return None


@dataclass
class TelemetryCollector:
    base_url: str = BASE_URL
    interval_s: float = 0.4
    kv_samples: list[float] = field(default_factory=list)
    running_samples: list[float] = field(default_factory=list)
    waiting_samples: list[float] = field(default_factory=list)
    gpu_samples: list[dict[str, float]] = field(default_factory=list)
    _start_snap: dict[str, float] = field(default_factory=dict)
    _end_snap: dict[str, float] = field(default_factory=dict)
    _stop_ev: asyncio.Event = field(default_factory=asyncio.Event)
    _task: asyncio.Task[None] | None = None

    async def _fetch(self, client: httpx.AsyncClient) -> dict[str, float]:
        try:
            r = await client.get(f"{self.base_url}/metrics", timeout=2.0)
            if r.status_code == 200:
                return parse_prometheus_text(r.text)
        except httpx.HTTPError:
            pass
        return {}

    async def _loop(self) -> None:
        async with httpx.AsyncClient() as client:
            while not self._stop_ev.is_set():
                snap = await self._fetch(client)
                if snap:
                    kv = _first_present(snap, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
                    if kv <= 1.0:
                        kv *= 100.0
                    self.kv_samples.append(kv)
                    self.running_samples.append(_first_present(snap, "vllm:num_requests_running"))
                    self.waiting_samples.append(_first_present(snap, "vllm:num_requests_waiting"))
                    self._end_snap = snap
                g = await asyncio.to_thread(sample_nvidia_smi)
                if g:
                    self.gpu_samples.append(g)
                try:
                    await asyncio.wait_for(self._stop_ev.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    pass
            final = await self._fetch(client)
            if final:
                self._end_snap = final

    async def start(self) -> None:
        self._stop_ev.clear()
        async with httpx.AsyncClient() as client:
            self._start_snap = await self._fetch(client)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> dict[str, Any]:
        self._stop_ev.set()
        if self._task:
            await self._task

        def _delta(*keys: str) -> float:
            return max(0.0, _first_present(self._end_snap, *keys) - _first_present(self._start_snap, *keys))

        hits = _delta("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
        queries = _delta("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
        summary: dict[str, Any] = {
            "kv_cache_peak_pct": round(max(self.kv_samples, default=0.0), 2),
            "running_peak": round(max(self.running_samples, default=0.0), 1),
            "waiting_peak": round(max(self.waiting_samples, default=0.0), 1),
            "preemptions_delta": int(round(_delta("vllm:num_preemptions_total", "vllm:num_preemptions"))),
            "prefix_cache_hit_rate_pct": round((hits / queries * 100.0) if queries > 0 else 0.0, 2),
        }
        if self.gpu_samples:
            summary["gpu_sm_util_avg_pct"] = round(sum(g["gpu_sm_util_pct"] for g in self.gpu_samples) / len(self.gpu_samples), 1)
            summary["gpu_mem_used_peak_gb"] = round(max(g["gpu_mem_used_gb"] for g in self.gpu_samples), 2)
            summary["gpu_power_avg_w"] = round(sum(g["gpu_power_w"] for g in self.gpu_samples) / len(self.gpu_samples), 1)
        return summary


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    return round(ordered[int(k)] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


async def run_e2e_test_suite(base_url: str = BASE_URL, slos: dict[str, float] = DEFAULT_SLOS) -> None:
    # Runs all 4 layers of the E2E serving test suite (health, streaming, correctness, /metrics).
    async with httpx.AsyncClient() as client:
        h = await client.get(f"{base_url}/health", timeout=10.0)
        assert h.status_code == 200, f"/health returned {h.status_code}"
        model = await discover_model(client, base_url)
        print(f"  [PASS] Layer 1: /health OK & model discovered ({model})")

        r_ns = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
                "max_tokens": 16, "temperature": 0.0, "stream": False,
            },
            timeout=30.0,
        )
        assert r_ns.status_code == 200
        ans_ns = r_ns.json()["choices"][0]["message"]["content"]
        assert "paris" in ans_ns.lower(), f"Expected Paris, got: {ans_ns!r}"

        m_st = await stream_chat_completion(
            client, base_url, model, "e2e-stream",
            [{"role": "user", "content": "List 3 facts about GPU memory bandwidth."}],
            max_tokens=24, temperature=0.0,
        )
        assert m_st.ok and m_st.output_tokens > 0 and m_st.ttft_ms > 0
        print(f"  [PASS] Layer 2: Non-streaming & SSE streaming OK (TTFT={m_st.ttft_ms:.1f}ms, tokens={m_st.output_tokens})")

        r_math = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Compute 17 * 23. Return only the number."}],
                "max_tokens": 16, "temperature": 0.0,
            },
            timeout=30.0,
        )
        assert r_math.status_code == 200, f"Math guardrail HTTP {r_math.status_code}: {r_math.text[:200]}"
        ans_math = r_math.json()["choices"][0]["message"]["content"]
        assert "391" in ans_math, f"Math guardrail failed! Got: {ans_math!r}"

        r_json = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"status": "ok", "gpu": "H100"}'}],
                "max_tokens": 32, "temperature": 0.0,
            },
            timeout=30.0,
        )
        assert r_json.status_code == 200, f"JSON guardrail HTTP {r_json.status_code}: {r_json.text[:200]}"
        raw_j = r_json.json()["choices"][0]["message"]["content"]
        m_j = re.search(r"\\{.*\\}", raw_j, re.DOTALL)
        assert m_j and json.loads(m_j.group(0)).get("status") == "ok", f"JSON guardrail failed: {raw_j!r}"
        print("  [PASS] Layer 3: Quantization correctness guardrails OK (arithmetic + valid JSON)")

        r_prom = await client.get(f"{base_url}/metrics", timeout=10.0)
        assert r_prom.status_code == 200
        prom = parse_prometheus_text(r_prom.text)
        assert ("vllm:kv_cache_usage_perc" in prom) or ("vllm:gpu_cache_usage_perc" in prom)
        print("  [PASS] Layer 4: Prometheus /metrics KV cache & scheduler gauges OK")


ALL_REPORTS: list[dict[str, Any]] = []


async def run_sweep(
    experiment: str,
    workload: str = "balanced_chat",
    concurrencies: tuple[int, ...] | None = None,
    requests_per_level: int | None = None,
    max_tokens: int | None = None,
    warmup: int | None = None,
    slos: dict[str, float] = DEFAULT_SLOS,
) -> dict[str, Any]:
    # Mark busy for the entire sweep so IdleWatchdog NEVER interferes with active benchmarks
    if "guard" in globals():
        guard.mark_busy(True)
    concurrencies = concurrencies or SWEEP_CONCURRENCIES
    requests_per_level = requests_per_level or SWEEP_REQS
    max_tokens = max_tokens or SWEEP_MAX_TOKENS
    warmup = SWEEP_WARMUP if warmup is None else warmup

    limits = httpx.Limits(max_connections=max(concurrencies) + 32, max_keepalive_connections=max(concurrencies) + 16)
    async with httpx.AsyncClient(limits=limits) as client:
        model = await discover_model(client, BASE_URL)
        print(f"\\n[bench] Experiment={experiment} | Workload={workload} | Model={model}")

        if warmup > 0:
            ws = build_workload(workload, warmup, max_tokens=20)
            # Run 1 sequential priming request first (ensures APC prefix KV blocks are resident before sweep!)
            await stream_chat_completion(client, BASE_URL, model, ws[0].request_id, ws[0].messages, max_tokens=20)
            if len(ws) > 1:
                await asyncio.gather(*(stream_chat_completion(client, BASE_URL, model, s.request_id, s.messages, max_tokens=20) for s in ws[1:]))

        sweep_rows: list[dict[str, Any]] = []
        for c in concurrencies:
            # Smart per-concurrency sample count: fast C=1 (8 reqs) + full parallel saturation at C=64/128!
            n_req = 8 if c == 1 else max(min(requests_per_level, c * 2), c)
            samples = build_workload(workload, n_req, max_tokens=max_tokens)
            sem = asyncio.Semaphore(c)
            collector = TelemetryCollector(BASE_URL)

            async def _worker(s: PromptSample) -> RequestMetrics:
                async with sem:
                    return await stream_chat_completion(client, BASE_URL, model, s.request_id, s.messages, max_tokens=s.max_tokens, tag=s.tag)

            await collector.start()
            t0 = time.perf_counter()
            res = await asyncio.gather(*(_worker(s) for s in samples))
            wall_s = max(1e-6, time.perf_counter() - t0)
            tel = await collector.stop()
            if "drift_tracker" in globals() and drift_tracker is not None:
                drift_tracker.record_sweep_batch(
                    experiment=experiment,
                    workload=workload,
                    concurrency=c,
                    samples=samples,
                    metrics=res,
                )

            oks = [r for r in res if r.ok]
            errs = [r for r in res if not r.ok]
            ttfts = [r.ttft_ms for r in oks]
            tpots = [r.tpot_ms for r in oks if r.output_tokens > 1]
            itls = [x for r in oks for x in r.itl_ms]
            tot_out = sum(r.output_tokens for r in oks)

            ttft_p95 = percentile(ttfts, 95)
            tpot_p95 = percentile(tpots, 95)
            itl_p99 = percentile(itls, 99)
            good = [r for r in oks if r.ttft_ms <= slos["ttft_p95_ms"] and (r.tpot_ms <= slos["tpot_p95_ms"] or r.output_tokens <= 1)]
            goodput = round(len(good) / len(res) * 100.0, 1)
            slo_pass = (len(errs) == 0) and (ttft_p95 <= slos["ttft_p95_ms"]) and (tpot_p95 <= slos["tpot_p95_ms"]) and (tel["preemptions_delta"] == 0)

            row = {
                "concurrency": c,
                "num_requests": len(res),
                "failed_requests": len(errs),
                "output_throughput_tps": round(tot_out / wall_s, 1),
                "ttft_ms": {"p50": percentile(ttfts, 50), "p95": ttft_p95, "p99": percentile(ttfts, 99)},
                "tpot_ms": {"p50": percentile(tpots, 50), "p95": tpot_p95, "p99": percentile(tpots, 99)},
                "itl_ms": {"p50": percentile(itls, 50), "p95": percentile(itls, 95), "p99": itl_p99},
                "goodput_pct": goodput,
                "slo_pass": slo_pass,
                "telemetry": tel,
            }
            sweep_rows.append(row)
            gpu_str = f" | GPU SM={tel.get('gpu_sm_util_avg_pct', 0):4.0f}% Power={tel.get('gpu_power_avg_w', 0):5.0f}W" if "gpu_sm_util_avg_pct" in tel else ""
            print(
                f"  C={c:2d} | out={row['output_throughput_tps']:7.1f} tok/s | "
                f"TTFT p95={ttft_p95:5.1f}ms | TPOT p95={tpot_p95:4.1f}ms | ITL p99={itl_p99:5.1f}ms | "
                f"KV peak={tel['kv_cache_peak_pct']:4.1f}% | APC={tel['prefix_cache_hit_rate_pct']:4.1f}%{gpu_str} | "
                f"SLO={'PASS' if slo_pass else 'FAIL'}"
            )
            if errs:
                print(f"       [WARN] {len(errs)}/{len(res)} requests failed! Sample error: {errs[0].error}")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "experiment": experiment,
        "workload": workload,
        "model": model,
        "slos": slos,
        "sweep": sweep_rows,
    }
    out_file = RESULTS_DIR / f"{experiment}__{workload}.json"
    out_file.write_text(json.dumps(report, indent=2))
    ALL_REPORTS[:] = [r for r in ALL_REPORTS if not (r["experiment"] == experiment and r["workload"] == workload)]
    ALL_REPORTS.append(report)
    return report


print("[OK] Credit-optimized lab engine loaded!")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 0: Clean Baseline BF16
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 2 — Experiment 0: Clean Baseline (`00_baseline_bf16`)

Establishes our honest reference with `--no-enable-prefix-caching` and `--no-enable-chunked-prefill`.
Watch **`C=1` TPOT** (memory-bandwidth floor), **`ITL p99`** on `mixed_long_prefill`, and **`TTFT p95`** on `shared_prefix_rag`.
"""
        )
    )

    cells.append(
        code_cell(
            """
server.start(
    experiment="00_baseline_bf16",
    model=MODEL_ID,
    vllm_args=[
        f"--dtype={BASELINE_DTYPE}",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.85",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=128",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
    ],
)

print("\\n--- Running 4-Layer E2E Test Suite (Baseline) ---")
await run_e2e_test_suite()

await run_sweep("00_baseline_bf16", workload="balanced_chat")
await run_sweep("00_baseline_bf16", workload="mixed_long_prefill")
await run_sweep("00_baseline_bf16", workload="shared_prefix_rag")
if vram_gb >= 35:
    await run_sweep("00_baseline_bf16", workload="compute_kv_stress")
report_credit_usage("After Step 0 Baseline")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 2: KV Headroom + Chunked Prefill
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 3 — Experiment 2: KV Headroom + Chunked Prefill (`02_chunked_prefill`)

Adds `--gpu-memory-utilization=0.92`, `--max-num-seqs=256`, and `--enable-chunked-prefill --max-num-batched-tokens={CHUNKED_BATCH_TOKENS}`.
We run `mixed_long_prefill` here — the exact workload that isolates the P99 ITL win!
"""
        )
    )

    cells.append(
        code_cell(
            """
server.start(
    experiment="02_chunked_prefill",
    model=MODEL_ID,
    vllm_args=[
        f"--dtype={BASELINE_DTYPE}",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.92",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=256",
        "--enable-chunked-prefill",
        f"--max-num-batched-tokens={CHUNKED_BATCH_TOKENS}",
        "--no-enable-prefix-caching",
    ],
)

await run_sweep("02_chunked_prefill", workload="mixed_long_prefill")
report_credit_usage("After Step 2 Chunked Prefill")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 3: Automatic Prefix Caching (APC)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 4 — Experiment 3: Automatic Prefix Caching (`03_prefix_caching`)

Adds `--enable-prefix-caching`. Watch **`APC %`** jump and **`TTFT p95`** plummet on `shared_prefix_rag`!
"""
        )
    )

    cells.append(
        code_cell(
            """
server.start(
    experiment="03_prefix_caching",
    model=MODEL_ID,
    vllm_args=[
        f"--dtype={BASELINE_DTYPE}",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.92",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=256",
        "--enable-chunked-prefill",
        f"--max-num-batched-tokens={CHUNKED_BATCH_TOKENS}",
        "--enable-prefix-caching",
    ],
)

await run_sweep("03_prefix_caching", workload="shared_prefix_rag")
report_credit_usage("After Step 3 Prefix Caching")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 5: FP8 Weights + FP8 KV Cache (H100 SM90 & L4 SM89)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 5 — Experiment 5: FP8 Weights + FP8 KV Cache (`05_fp8_weights_and_kv`)

Runs automatically on **H100 (SM90)** or **L4 (SM89)**! Re-runs the full E2E correctness guardrail to verify FP8 preserves math & JSON fidelity.
*(On A100 SM80 or T4 SM75, this cell cleanly skips FP8 without burning GPU time.)*
"""
        )
    )

    cells.append(
        code_cell(
            """
RUN_T4_AWQ_DRIFT_STEP = True  # On T4 (SM75), test 4-bit AWQ quantization drift since native FP8 requires L4/H100/Blackwell

if not SUPPORTS_FP8:
    print(f"[INFO] Native FP8 requires H100 (SM90), L4 (SM89), or Blackwell (SM120). Current GPU is {gpu_name} (SM{cc_major}{cc_minor}).")
    if RUN_T4_AWQ_DRIFT_STEP and "Qwen2.5-3B" in MODEL_ID:
        awq_model = "Qwen/Qwen2.5-3B-Instruct-AWQ"
        print(f"       Running T4-compatible 4-bit AWQ quantization step ({awq_model}) to measure real quantization drift!")
        server.start(
            experiment="04_awq_4bit_t4",
            model=awq_model,
            vllm_args=[
                f"--dtype={BASELINE_DTYPE}",
                "--quantization=awq",
                "--tensor-parallel-size=1",
                "--gpu-memory-utilization=0.90",
                f"--max-model-len={MAX_MODEL_LEN}",
                "--max-num-seqs=128",
                "--enable-chunked-prefill",
                f"--max-num-batched-tokens={CHUNKED_BATCH_TOKENS}",
                "--enable-prefix-caching",
            ],
        )
        print("\\n--- Re-Running E2E Correctness Guardrail on T4 AWQ 4-bit! ---")
        await run_e2e_test_suite()
        await run_sweep("04_awq_4bit_t4", workload="balanced_chat")
        await run_sweep("04_awq_4bit_t4", workload="shared_prefix_rag")
        report_credit_usage("After T4 AWQ 4-bit Drift Experiment")
    else:
        print("       Tip: Set RUN_T4_AWQ_DRIFT_STEP = True (with Qwen2.5-3B) to measure 4-bit AWQ drift on T4, or switch to L4 for FP8.")
else:
    server.start(
        experiment="05_fp8_weights_and_kv",
        model=MODEL_ID,
        vllm_args=[
            f"--dtype={BASELINE_DTYPE}",
            "--quantization=fp8",
            "--kv-cache-dtype=fp8",
            "--tensor-parallel-size=1",
            "--gpu-memory-utilization=0.92",
            f"--max-model-len={MAX_MODEL_LEN}",
            "--max-num-seqs=512",
            "--enable-chunked-prefill",
            f"--max-num-batched-tokens={FP8_BATCH_TOKENS}",
            "--enable-prefix-caching",
        ],
    )

    print("\\n--- Re-Running E2E Correctness Guardrail on FP8! ---")
    await run_e2e_test_suite()

    await run_sweep("05_fp8_weights_and_kv", workload="balanced_chat")
    await run_sweep("05_fp8_weights_and_kv", workload="mixed_long_prefill")
    await run_sweep("05_fp8_weights_and_kv", workload="shared_prefix_rag")
    if vram_gb >= 35:
        await run_sweep("05_fp8_weights_and_kv", workload="compute_kv_stress")
    report_credit_usage("After Step 5 FP8")
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 6: MIT Roofline + Stanford Economics + Charts
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 6: Graduate Lab Analysis (MIT Roofline · CMU Diagnosis · Stanford Unit Economics)

Stops `vllm serve` immediately to free GPU memory, then computes:
1. **Stanford Unit Economics (`CU / 1M Goodput Tokens`)** — proves whether higher throughput actually lowered your credit cost under SLO!
2. **MIT 6.5940 Roofline Check (`MBU %` & `MFU %`)** — compares your real `C=1` TPOT against your GPU's theoretical HBM bandwidth floor.
3. **CMU 10-714 Bottleneck Attribution** — flags KV saturation, prefill-decode ITL stalls, and TTFT bottlenecks.
4. **Scaling Plots** — saved as PNGs so they can be archived to Google Drive before auto-disconnect!
"""
        )
    )

    cells.append(
        code_cell(
            """
server.stop()
guard.mark_busy(False)
report_credit_usage("Benchmarks Finished — Server Stopped")

from IPython.display import Markdown, display


def diagnose_row(row: dict[str, Any]) -> str:
    tel = row["telemetry"]
    hints: list[str] = []
    if row.get("failed_requests", 0) > 0:
        hints.append(f"ERROR: {row['failed_requests']}/{row['num_requests']} requests failed — inspect HTTP errors above!")
    if tel.get("preemptions_delta", 0) > 0:
        hints.append("KV thrashing (preemptions>0) -> raise gpu-memory-utilization or enable --kv-cache-dtype=fp8")
    elif tel.get("kv_cache_peak_pct", 0.0) > 90.0:
        hints.append("KV cache near saturation (>90%) -> enable --kv-cache-dtype=fp8 or lower --max-model-len")
    if row["itl_ms"]["p99"] > max(45.0, row["tpot_ms"]["p50"] * 2.5):
        hints.append("P99 ITL spike (prefill stalling decode) -> enable --enable-chunked-prefill")
    if row["ttft_ms"]["p95"] > 350.0 and tel.get("prefix_cache_hit_rate_pct", 0.0) < 5.0:
        hints.append("High TTFT -> try --enable-prefix-caching or FP8 compute")
    return "; ".join(hints) if hints else "Healthy headroom (within latency & KV targets)"


by_wl: dict[str, list[dict[str, Any]]] = {}
for rep in sorted(ALL_REPORTS, key=lambda r: (r["experiment"], r["workload"])):
    by_wl.setdefault(rep["workload"], []).append(rep)

# MIT 6.5940 Roofline MBU & MFU Check
model_params_b = 14.77 if "14B" in MODEL_ID else (3.09 if "3B" in MODEL_ID else (7.62 if "7B" in MODEL_ID else 8.03))
weight_gb_bf16 = model_params_b * 2.0
bw_tb_s = guard.spec.hbm_bw_tb_s
peak_bf16_tflops = (
    989.0 if "H100" in gpu_name.upper()
    else (504.0 if ("BLACKWELL" in gpu_name.upper() or "RTX PRO" in gpu_name.upper() or "6000" in gpu_name.upper())
          else (312.0 if "A100" in gpu_name.upper()
                else (121.0 if "L4" in gpu_name.upper() else 65.0)))
)
peak_fp8_tflops = (
    1979.0 if "H100" in gpu_name.upper()
    else (2000.0 if ("BLACKWELL" in gpu_name.upper() or "RTX PRO" in gpu_name.upper() or "6000" in gpu_name.upper())
          else (242.0 if "L4" in gpu_name.upper() else peak_bf16_tflops))
)

md_lines = [
    f"# Real Hardware Graduate Lab Report ({gpu_name} | {MODEL_ID})\\n",
    f"_Burn rate: `{guard.cu_per_hr:.2f} CU/hr` | Peak HBM BW: `{bw_tb_s:.2f} TB/s` | BF16 weights: `~{weight_gb_bf16:.1f} GB`_\\n",
]

for wl, group in by_wl.items():
    md_lines.append(f"## Workload: `{wl}` (at highest concurrency)\\n")
    md_lines.append("| Experiment | Out tok/s | vs Base | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % | APC Hit % | Goodput | CU / 1M Tok | SLO |")
    md_lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    base_tps = None
    diags = []
    for rep in group:
        row = rep["sweep"][-1]
        tel = row["telemetry"]
        if base_tps is None:
            base_tps = row["output_throughput_tps"]
            delta = "baseline"
        else:
            pct = (row["output_throughput_tps"] - base_tps) / max(1e-6, base_tps) * 100.0
            delta = f"{'+' if pct >= 0 else ''}{pct:.1f}%"
        t_good = row["output_throughput_tps"] * (row["goodput_pct"] / 100.0)
        cu_per_1m = f"{(guard.cu_per_hr * 1e6) / (3600.0 * t_good):.2f}" if t_good > 0 else "inf"
        md_lines.append(
            f"| `{rep['experiment']}` | {row['output_throughput_tps']:.1f} | {delta} | "
            f"{row['ttft_ms']['p95']:.1f} | {row['tpot_ms']['p95']:.1f} | "
            f"{row['itl_ms']['p99']:.1f} | {tel['kv_cache_peak_pct']:.1f}% | "
            f"{tel['prefix_cache_hit_rate_pct']:.1f}% | {row['goodput_pct']:.1f}% | {cu_per_1m} | "
            f"{'PASS' if row['slo_pass'] else 'FAIL'} |"
        )
        diags.append(f"- **`{rep['experiment']}`**: {diagnose_row(row)}")

    # Add MIT MBU (C=1 memory bandwidth) + MFU (Peak C compute utilization) checks
    if wl in ("balanced_chat", "compute_kv_stress") and group:
        c1 = next((r for r in group[0]["sweep"] if r["concurrency"] == 1), None)
        c_max_row = group[0]["sweep"][-1]
        if c1 and c1["tpot_ms"]["p50"] > 0:
            eff_bw = weight_gb_bf16 / (c1["tpot_ms"]["p50"] / 1000.0) / 1000.0
            mbu_pct = min(100.0, eff_bw / bw_tb_s * 100.0)
            mfu_pct = (2.0 * (model_params_b * 1e9) * c_max_row["output_throughput_tps"]) / (peak_bf16_tflops * 1e12) * 100.0
            md_lines.append(
                f"\\n> **MIT 6.5940 Roofline Check (`00_baseline_bf16`):** "
                f"C=1 TPOT={c1['tpot_ms']['p50']:.1f}ms -> **MBU = {mbu_pct:.1f}%** ({eff_bw:.2f}/{bw_tb_s:.2f} TB/s HBM) | "
                f"C={c_max_row['concurrency']} Out={c_max_row['output_throughput_tps']:.1f} tok/s -> **Decode MFU = {mfu_pct:.1f}%** of {peak_bf16_tflops:.0f} TFLOPS BF16."
            )

    md_lines.append("\\n**CMU Bottleneck Attribution:**\\n" + "\\n".join(diags) + "\\n")

report_md = "\\n".join(md_lines)
(RESULTS_DIR / "comparison_report.md").write_text(report_md)
display(Markdown(report_md))
"""
        )
    )

    cells.append(
        code_cell(
            """
import matplotlib.pyplot as plt

for wl, group in by_wl.items():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(f"{gpu_name} | {MODEL_ID} | Workload: {wl}", fontsize=13, fontweight="bold")

    for rep in group:
        cs = [r["concurrency"] for r in rep["sweep"]]
        tps = [r["output_throughput_tps"] for r in rep["sweep"]]
        ttft = [r["ttft_ms"]["p95"] for r in rep["sweep"]]
        tpot = [r["tpot_ms"]["p95"] for r in rep["sweep"]]
        label = rep["experiment"]

        axes[0].plot(cs, tps, marker="o", linewidth=2, label=label)
        axes[1].plot(cs, ttft, marker="o", linewidth=2, label=label)
        axes[2].plot(cs, tpot, marker="o", linewidth=2, label=label)

    axes[0].set_title("System Output Throughput (higher = better)")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("Output tokens / sec")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].axhline(DEFAULT_SLOS["ttft_p95_ms"], color="red", linestyle="--", alpha=0.7, label="TTFT SLO")
    axes[1].set_title("TTFT P95 Latency (lower = better)")
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("ms")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].axhline(DEFAULT_SLOS["tpot_p95_ms"], color="red", linestyle="--", alpha=0.7, label="TPOT SLO")
    axes[2].set_title("TPOT P95 Latency (lower = better)")
    axes[2].set_xlabel("Concurrency")
    axes[2].set_ylabel("ms / token")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / f"plot_{wl}.png", dpi=150, bbox_inches="tight")
    plt.show()
"""
        )
    )

    cells.append(
        code_cell(
            """
# === DriftGuard Derivative Analysis Plot (D(t), dD/dt, d²D/dt²) ===
if "drift_tracker" in globals() and drift_tracker.enabled and drift_tracker.series:
    import matplotlib.pyplot as plt

    s = drift_tracker.series
    xs = list(range(len(s)))
    xlabels = [p.get("bucket_label", f"t{i}") for i, p in enumerate(s)]
    d_vals = [p["drift_index"] for p in s]
    v_vals = [p["first_derivative"] for p in s]
    a_vals = [p["second_derivative"] for p in s]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    fig.suptitle(f"DriftGuard Real-Traffic Derivatives ({gpu_name} | {MODEL_ID})", fontsize=13, fontweight="bold")

    ax1.plot(xs, d_vals, marker="o", linewidth=2, color="#0284c7", label="Drift Index D(t)")
    ax1.axhline(0.25, color="#ef4444", linestyle="--", alpha=0.6, label="Fail Gate (0.25)")
    ax1.set_ylabel("Drift Index D(t)")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.plot(xs, v_vals, marker="o", linewidth=2, color="#f97316", label="1st Derivative dD/dt (Velocity)")
    ax2.plot(xs, a_vals, marker="s", linestyle="--", linewidth=1.7, color="#9333ea", label="2nd Derivative d²D/dt² (Acceleration)")
    ax2.axhline(0.0, color="#64748b", linewidth=0.9)
    ax2.set_ylabel("Derivative / Bucket")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabels, rotation=35, ha="right", fontsize=8)
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    for chg in drift_tracker.config_changes:
        idx = chg.get("bucket_index")
        if idx is not None and 0 <= idx < len(xs):
            ax1.axvline(idx, color="#f59e0b", linestyle=":", linewidth=1.6)
            ax2.axvline(idx, color="#f59e0b", linestyle=":", linewidth=1.6)

    plt.tight_layout()
    out_png = RESULTS_DIR / "driftguard_derivatives.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.show()
    print(f"[DriftGuard] Saved derivative chart -> {out_png}")
else:
    print("[DriftGuard] No traffic series recorded (enable ENABLE_DRIFTGUARD = True to capture).")
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 7: Auto-Save to Google Drive + Automatic GPU Disconnect!
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 7: Zero-Waste Auto-Save to Drive & Automatic GPU Disconnect

**The best automatic way to manage Colab GPU credits:**
1. **`SAVE_TO_DRIVE = True`**: Copies all JSON reports, `comparison_report.md`, and PNG plots into `MyDrive/Colab Notebooks/vllm_lab_results/<timestamp>/` so **nothing is lost** when `/content` is wiped.
2. **`AUTO_DISCONNECT_ON_COMPLETE = True`**: After saving, waits 15 seconds (click **Stop** if you want to keep exploring interactively) and then calls `google.colab.runtime.unassign()` → **immediate 0 CU/hr burn!**
"""
        )
    )

    cells.append(
        code_cell(
            """
import shutil

SAVE_TO_DRIVE = True
AUTO_DISCONNECT_ON_COMPLETE = True   # Set False if you want to keep the GPU alive after Run All
DISCONNECT_COUNTDOWN_S = 15

report_credit_usage("Final Session Total")

if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        ts_dir = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = Path(f"/content/drive/MyDrive/Colab Notebooks/vllm_lab_results/{guard.spec.sku}_{ts_dir}")
        dest.mkdir(parents=True, exist_ok=True)
        for p in RESULTS_DIR.iterdir():
            if p.is_file():
                shutil.copy2(p, dest / p.name)
        print(f"[OK] Archived all JSON reports, Markdown tables & PNG plots -> {dest}")
    except Exception as exc:
        print(f"[WARN] Could not auto-archive to Drive ({exc}). Local copies remain in {RESULTS_DIR}.")

if AUTO_DISCONNECT_ON_COMPLETE:
    print(f"\\n[CreditGuard] Auto-disconnecting GPU in {DISCONNECT_COUNTDOWN_S}s to protect credits (press Stop to stay connected)...")
    for rem in range(DISCONNECT_COUNTDOWN_S, 0, -5):
        print(f"  Releasing {gpu_name} in {rem}s...")
        time.sleep(min(5, rem))
    from google.colab import runtime
    print("[CreditGuard] Calling runtime.unassign() -> Billing stopped (0 CU/hr)!")
    runtime.unassign()
else:
    print("[INFO] AUTO_DISCONNECT_ON_COMPLETE=False. Remember to click Runtime -> Disconnect and delete runtime when done!")
"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    OUT_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated credit-optimized Colab notebook -> {OUT_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

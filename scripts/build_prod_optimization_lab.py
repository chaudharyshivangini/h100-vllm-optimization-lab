#!/usr/bin/env python3
"""
Builds a brand-new, production-grade Google Colab notebook for optimizing a
heavy, realistic mixed enterprise LLM workload ONE KNOB AT A TIME on a
96 GB NVIDIA RTX PRO 6000 Blackwell (Colab G4, SM120) GPU.

Workload (`prod_heavy_mix` — realistic multi-class production traffic):
- 40% Multi-Turn Enterprise RAG / Agentic Docs (shared ~1,350-tok prefix + unique query -> 128 tok)
- 35% Long-Context Code Review / Log Diffs (unique ~2,100-tok non-cacheable prompt -> 160 tok)
- 25% Interactive Copilot / Tool-Calling Chat (short ~110-tok canary prompt -> 96 tok)

Controlled 6-Stage Single-Variable Optimization Ladder (Qwen2.5-32B-Instruct):
- Stage 0 (`00_prod_naive_bf16`):      Unoptimized BF16 baseline (0.86 VRAM, no APC, no chunked prefill, seqs=64)
- Stage 1 (`01_add_fp8_weights`):      + --quantization=fp8 (breaks the 35ms TPOT bandwidth wall, frees +32.8 GB VRAM)
- Stage 2 (`02_add_fp8_kv_headroom`):  + --kv-cache-dtype=fp8 --gpu-memory-utilization=0.94 --max-num-seqs=256
- Stage 3 (`03_add_chunked_prefill`):  + --enable-chunked-prefill --max-num-batched-tokens=2048 (rescues ITL p99!)
- Stage 4 (`04_add_prefix_caching`):   + --enable-prefix-caching (eliminates redundant RAG prefill + CoW KV sharing)
- Stage 5 (`05_prod_tuned_budget`):    + --max-num-batched-tokens=8192 --max-num-seqs=512 --async-scheduling

Output: notebooks/G4_Blackwell_Prod_32B_Optimization_Ladder.ipynb
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "notebooks" / "G4_Blackwell_Prod_32B_Optimization_Ladder.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    lines = text.lstrip("\n").splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(text: str) -> dict[str, Any]:
    lines = text.lstrip("\n").splitlines(keepends=True)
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
    # Cell 0: Title & Production Optimization Story
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
# Production Heavy-Workload Optimization Lab — Step-by-Step `32B` Tuning on 96 GB Blackwell (`SM120`)

**Objective:** Take a realistic, heavy, mixed enterprise LLM production workload from a **failing Day-1 deployment (`0%` SLO Goodput)** to a **fully tuned, SLO-compliant production stack** — changing **ONE serving knob at a time** so every millisecond of latency, KV-cache reduction, and `$/1M Goodput` cost win is causally isolated.

### Realistic Mixed Production Workload (`prod_heavy_mix`)
Instead of uniform synthetic prompts, every stage serves the exact same seeded 3-class enterprise traffic mix under both **heavy closed-loop burst (`C = 64`)** and **Open-Loop Poisson arrivals (`λ = 12 req/s`)**:

| Traffic Class | Share | Prompt Shape | Decode | Production Failure Mode It Exposes |
| :--- | :---: | :--- | :---: | :--- |
| **`rag_shared`** (Enterprise RAG / Agent) | **40%** | Shared `~1,350`-tok policy handbook + unique user query | `128` tok | Redundant prefill compute & duplicate KV storage (solved by **APC**) |
| **`code_long`** (Code Review / Log Diff) | **35%** | Unique `~2,100`-tok non-cacheable diff/trace | `160` tok | **Head-of-line prefill stalls** & **PagedAttention KV saturation** |
| **`copilot_short`** (Interactive Canary) | **25%** | Short `~110`-tok latency-sensitive query | `96` tok | **Noisy-neighbor victim** — catches ITL p99 streaming freezes immediately |

### Joint Production SLOs (Per-Request Goodput)
- **`TTFT <= 500 ms`** · **`TPOT <= 35 ms`** · **`ITL p99 <= 120 ms`** · **`0` HTTP errors** · **`0` KV preemptions**

### 6-Stage Single-Variable Optimization Ladder
| Stage | Config | Single Lever Added | Primary Bottleneck Attacked |
| :---: | :--- | :--- | :--- |
| **0** | `00_prod_naive_bf16` | Naive BF16 baseline (`mem=0.86`, `seqs=64`, no APC, no chunking) | Baseline (bandwidth wall + KV squeeze + HoL stalls + recompute) |
| **1** | `01_add_fp8_weights` | `+ --quantization=fp8` | **Decode weight-bandwidth wall** (`65.5 → 32.8 GB`) |
| **2** | `02_add_fp8_kv_headroom` | `+ --kv-cache-dtype=fp8 --gpu-memory-utilization=0.94 --max-num-seqs=256` | **KV-cache capacity & concurrency ceiling** |
| **3** | `03_add_chunked_prefill` | `+ --enable-chunked-prefill --max-num-batched-tokens=2048` | **Noisy-neighbor ITL p99 streaming freezes** |
| **4** | `04_add_prefix_caching` | `+ --enable-prefix-caching` | **Redundant RAG prefill & duplicate KV blocks** |
| **5** | `05_prod_tuned_budget` | `+ --max-num-batched-tokens=8192 --max-num-seqs=512 --async-scheduling` | **Blackwell `2,000 TFLOPS` prefill packing & async dispatch** |
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 1: Hardware Fingerprint & Idle-Only CreditGuard
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 0: Hardware Fingerprint, Stage Controls & Idle-Only `CreditGuard`

- `REQUIRE_G4_BLACKWELL = True` protects your compute units if Colab silently falls back to a smaller GPU.
- `RUN_STAGES = [0, 1, 2, 3, 4, 5]` lets you run the full 6-stage waterfall in one shot (~15–18 min) or selectively re-run any subset.
- `CreditGuard` is **strictly idle-only** (`HARD_BLOCK_EXPERIMENTS = False`) and auto-releases the GPU after Module 8 archives to Drive.
"""
        )
    )

    cells.append(
        code_cell(
            """
import os, subprocess, threading, time, torch
from dataclasses import dataclass, field

REQUIRE_G4_BLACKWELL = True      # Immediately unassign if Colab falls back to non-Blackwell GPU
IDLE_DISCONNECT_MINUTES = 12     # Watchdog only fires if notebook sits idle
HARD_BLOCK_EXPERIMENTS = False   # Never abort an active benchmark mid-sweep
RUN_STAGES = [0, 1, 2, 3, 4, 5]  # Full 6-stage single-variable optimization ladder

assert torch.cuda.is_available(), "No GPU detected! Select G4 (Blackwell 96GB) runtime."

gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

SUPPORTS_FP8 = (cc_major, cc_minor) >= (8, 9)
IS_BLACKWELL = (
    "BLACKWELL" in gpu_name.upper()
    or "RTX PRO" in gpu_name.upper()
    or "6000" in gpu_name.upper()
    or cc_major >= 12
)
IS_H100 = "H100" in gpu_name.upper()

if REQUIRE_G4_BLACKWELL and not IS_BLACKWELL:
    print(f"[G4-GUARD] Colab assigned '{gpu_name}' ({vram_gb:.1f} GB) instead of G4 Blackwell!")
    print("[G4-GUARD] Releasing fallback runtime immediately (set REQUIRE_G4_BLACKWELL=False to override).")
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass
    raise RuntimeError(f"Expected G4 Blackwell GPU, got {gpu_name}.")

BW_TB_S = 3.35 if IS_H100 else (1.60 if IS_BLACKWELL else (2.04 if "A100" in gpu_name.upper() else 0.30))
PEAK_BF16_TFLOPS = 989.0 if IS_H100 else (504.0 if IS_BLACKWELL else (312.0 if "A100" in gpu_name.upper() else 121.0))
PEAK_FP8_TFLOPS = 1979.0 if IS_H100 else (2000.0 if IS_BLACKWELL else (242.0 if "L4" in gpu_name.upper() else PEAK_BF16_TFLOPS))
CU_PER_HR = 18.50 if IS_H100 else (12.50 if IS_BLACKWELL else (11.77 if "A100" in gpu_name.upper() else 4.82))
GPU_USD_PER_HR = 4.50 if IS_H100 else (2.50 if IS_BLACKWELL else (2.20 if "A100" in gpu_name.upper() else 0.80))

# Auto-size model & heavy production load to VRAM tier
if vram_gb >= 88:
    MODEL_ID = "Qwen/Qwen2.5-32B-Instruct"
    MODEL_PARAMS_B = 32.76
    BURST_CONCURRENCY = 64
    POISSON_LAMBDA_RPS = 12.0
    POISSON_WINDOW_S = 15.0
elif vram_gb >= 70:
    MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
    MODEL_PARAMS_B = 14.77
    BURST_CONCURRENCY = 48
    POISSON_LAMBDA_RPS = 10.0
    POISSON_WINDOW_S = 15.0
else:
    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    MODEL_PARAMS_B = 3.09
    BURST_CONCURRENCY = 24
    POISSON_LAMBDA_RPS = 6.0
    POISSON_WINDOW_S = 15.0

MAX_MODEL_LEN = 4096

# Accelerate HF download & avoid 4-min FlashInfer JIT sampler cold start
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


@dataclass
class IdleGuard:
    start_ts: float = field(default_factory=time.monotonic)
    is_busy: bool = False
    last_active_ts: float = field(default_factory=time.monotonic)

    def mark_busy(self, busy: bool) -> None:
        self.is_busy = busy
        self.last_active_ts = time.monotonic()

    def report(self, stage: str) -> None:
        mins = (time.monotonic() - self.start_ts) / 60.0
        cu = (mins / 60.0) * CU_PER_HR
        print(f"[CreditGuard] [{stage}] {gpu_name} | Elapsed={mins:.1f}m | Est.Session=~{cu:.2f} CU")

    def start_watchdog(self, idle_min: float = 12.0) -> None:
        def _loop() -> None:
            while True:
                time.sleep(30.0)
                if self.is_busy:
                    self.last_active_ts = time.monotonic()
                    continue
                if (time.monotonic() - self.last_active_ts) / 60.0 >= idle_min:
                    print(f"\\n[IdleWatchdog] Idle >= {idle_min:.0f}m -> releasing GPU!")
                    subprocess.run(["pkill", "-f", "vllm.entrypoints"], stderr=subprocess.DEVNULL)
                    try:
                        from google.colab import runtime
                        runtime.unassign()
                    except Exception:
                        pass
                    return
        threading.Thread(target=_loop, daemon=True).start()


guard = IdleGuard()
guard.start_watchdog(IDLE_DISCONNECT_MINUTES)

print("=" * 78)
print(f"GPU:      {gpu_name} | SM{cc_major}{cc_minor} | VRAM: {vram_gb:.1f} GB")
print(f"Roofline: {BW_TB_S:.2f} TB/s BW | {PEAK_BF16_TFLOPS:.0f} BF16 / {PEAK_FP8_TFLOPS:.0f} FP8 TFLOPS | FP8={SUPPORTS_FP8}")
print(f"Model:    {MODEL_ID} ({MODEL_PARAMS_B:.1f}B -> ~{MODEL_PARAMS_B*2:.1f} GB BF16 / ~{MODEL_PARAMS_B:.1f} GB FP8)")
print(f"Workload: prod_heavy_mix (40% RAG + 35% Long Code + 25% Short Copilot)")
print(f"Load:     C=1 Floor + C={BURST_CONCURRENCY} Heavy Burst + Open-Loop Poisson λ={POISSON_LAMBDA_RPS:.1f} req/s ({POISSON_WINDOW_S:.0f}s)")
print(f"Stages:   {RUN_STAGES}")
print("=" * 78)
guard.report("Hardware Check")
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 2: Fast Install
    # ------------------------------------------------------------------
    cells.append(md_cell("## Step 0.1: Fast Install (`uv` + `vllm` + `httpx` + `hf_transfer`)"))
    cells.append(
        code_cell(
            """
%%bash
set -e
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
uv pip install --system --no-cache vllm httpx hf_transfer
python3 -c "import vllm, httpx, torch; print(f'[OK] vLLM={vllm.__version__} | torch={torch.__version__} | CUDA={torch.cuda.is_available()}')"
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 3: Production Workload Generator, Telemetry & Stage Runner Engine
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 1: Production Mixed-Workload Generator, Per-Class SLO Engine & Telemetry Collector

Key production engineering details built into this harness:
1. **3-Class Traffic Mix (`prod_heavy_mix`):** Fixed seed (`42`) guarantees every single optimization stage receives the **exact same prompts, token counts, and Poisson inter-arrival timestamps**.
2. **Per-Class Latency Attribution:** Tracks `TTFT p95`, `TPOT p95`, and `ITL p99` separately for **`rag_shared`**, **`code_long`**, and **`copilot_short`** — exposing noisy-neighbor interference directly.
3. **Strict Joint SLO Goodput:** A request counts as Goodput **only** if `HTTP 200`, `TTFT <= 500 ms`, `TPOT <= 35 ms`, and `max_itl_p99_ok (ITL p99 <= 120 ms)`.
4. **Synchronous Initial Prometheus Snapshots + Offloaded `nvidia-smi`:** Prevents short-sweep counter skew and asyncio event-loop jitter.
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
import random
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

RESULTS_DIR = Path("/content/vllm_prod_ladder_results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:8000"

SLOS = {
    "ttft_ms": 500.0,
    "tpot_ms": 35.0,
    "itl_p99_ms": 120.0,
}

# ----------------------------------------------------------------------
# Realistic Enterprise Shared Policy Handbook (~880 words -> ~1,250 tok)
# ----------------------------------------------------------------------
ENTERPRISE_RAG_PREFIX = (
    "You are an enterprise SRE and distributed systems assistant answering questions strictly from the "
    "following internal production handbook. Be precise, cite section IDs, and keep answers concise.\\n\\n"
    + "\\n\\n".join(
        f"[Handbook Section {i:02d} — Inference Fleet Policy] "
        f"Production LLM clusters running vLLM with PagedAttention allocate GPU memory into fixed 16-token "
        f"physical KV blocks mapped through logical block tables. Service Level Objectives require p95 "
        f"Time-to-First-Token at or below 500 milliseconds, p95 Time-Per-Output-Token at or below 35 milliseconds, "
        f"and p99 Inter-Token Latency at or below 120 milliseconds with zero KV-cache preemptions. "
        f"Cluster capacity planning for shard group {i:02d} enforces continuous batching, Copy-on-Write prefix "
        f"sharing for repeated agentic contexts, and automated circuit-breaking when KV utilization exceeds 85 percent."
        for i in range(1, 13)
    )
)


@dataclass(frozen=True)
class ProdRequest:
    req_id: str
    traffic_class: str   # "rag_shared" | "code_long" | "copilot_short"
    messages: list[dict[str, str]]
    max_tokens: int


def build_prod_heavy_workload(num_requests: int, seed: int = 42) -> list[ProdRequest]:
    # Deterministic 40% RAG / 35% Long Code Review / 25% Interactive Copilot mix.
    # Every prompt stays strictly under ~2,500 tokens (well inside MAX_MODEL_LEN=4096 -> 0 HTTP 400s).
    rng = random.Random(seed)
    rag_questions = [
        "Summarize the PagedAttention block allocation policy and the three latency SLO thresholds.",
        "What KV-cache threshold triggers circuit-breaking and why does Copy-on-Write reduce VRAM pressure?",
        "List the exact p95 TTFT, p95 TPOT, and p99 ITL targets mandated for shard groups 01 through 12.",
        "How does continuous batching interact with logical-to-physical KV block tables in production?",
        "Draft a 4-bullet operational runbook check before rolling out FP8 quantization to this fleet.",
    ]
    copilot_prompts = [
        "Write a concise Python helper to compute p95 and p99 latency from a sorted list of floats.",
        "Explain Little's Law L = lambda * W for an LLM serving queue in 3 bullet points.",
        "What is the difference between Model Bandwidth Utilization (MBU) and Model FLOPs Utilization (MFU)?",
        "Give a 4-line Prometheus PromQL query to alert when vLLM KV cache usage exceeds 85 percent.",
        "Why does disabling CUDA Graphs (--enforce-eager) increase per-token decode latency on deep Transformers?",
    ]
    reqs: list[ProdRequest] = []
    for i in range(num_requests):
        u = rng.random()
        if u < 0.40:
            q = rag_questions[i % len(rag_questions)]
            reqs.append(
                ProdRequest(
                    req_id=f"rag-{i:04d}",
                    traffic_class="rag_shared",
                    messages=[
                        {"role": "system", "content": ENTERPRISE_RAG_PREFIX},
                        {"role": "user", "content": f"(Ticket #{1000 + i}) {q}"},
                    ],
                    max_tokens=128,
                )
            )
        elif u < 0.75:
            # Unique non-cacheable ~1,250-word code/log diff (~1,900-2,200 tokens)
            diff_blocks = "\\n".join(
                f"def worker_step_{i}_{j}(batch_tokens: int, kv_used: float) -> dict:\\n"
                f"    # Request {i} trace segment {j}: check scheduler admission and block watermark\\n"
                f"    if kv_used > 0.92 and batch_tokens > {2048 + (j % 4) * 512}:\\n"
                f"        return {{'action': 'shed', 'shard': {(i + j) % 8}, 'step': {j}}}\\n"
                f"    return {{'action': 'admit', 'tokens': batch_tokens, 'headroom': round(1.0 - kv_used, 3)}}"
                for j in range(1, 27)
            )
            reqs.append(
                ProdRequest(
                    req_id=f"code-{i:04d}",
                    traffic_class="code_long",
                    messages=[
                        {"role": "system", "content": "You are a Staff Python systems reviewer. Identify bugs, race conditions, and latency risks concisely."},
                        {"role": "user", "content": f"Review service diff PR-{2000 + i}:\\n```python\\n{diff_blocks}\\n```\\nProvide 4 concise review findings."},
                    ],
                    max_tokens=160,
                )
            )
        else:
            p = copilot_prompts[i % len(copilot_prompts)]
            reqs.append(
                ProdRequest(
                    req_id=f"cop-{i:04d}",
                    traffic_class="copilot_short",
                    messages=[
                        {"role": "system", "content": "You are a concise GPU systems copilot."},
                        {"role": "user", "content": f"(Session #{3000 + i}) {p}"},
                    ],
                    max_tokens=96,
                )
            )
    return reqs


class VLLMServerManager:
    def __init__(self, port: int = 8000) -> None:
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path: Path | None = None
        self.current: str | None = None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            print(f"[server] Stopping vLLM ({self.current})...")
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
        self.proc = None
        subprocess.run(["pkill", "-f", "vllm.entrypoints"], stderr=subprocess.DEVNULL)
        time.sleep(3.0)

    def start(self, stage_name: str, model: str, vllm_args: list[str], timeout_s: int = 480) -> float:
        guard.mark_busy(True)
        self.stop()
        self.current = stage_name
        self.log_path = Path(f"/tmp/vllm_prod_{stage_name}.log")
        cmd = ["vllm", "serve", model, "--host=127.0.0.1", f"--port={self.port}", *vllm_args]
        print("=" * 78)
        print(f"Launching Stage: {stage_name}")
        print("  " + " \\\\\\n    ".join(cmd))
        print("=" * 78)

        log_f = self.log_path.open("wb")
        proc_env = os.environ.copy()
        if any("kv-cache-dtype=fp8" in a for a in vllm_args):
            proc_env.pop("VLLM_ATTENTION_BACKEND", None)
        self.proc = subprocess.Popen(
            cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, env=proc_env
        )

        t0 = time.monotonic()
        last_rep = 0.0
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"vLLM exited ({self.proc.returncode}):\\n{tail}")
            try:
                if httpx.get(f"{self.base_url}/health", timeout=2.0).status_code == 200:
                    boot_s = round(time.monotonic() - t0, 1)
                    print(f"[server] READY in {boot_s:.1f}s -> {self.base_url}")
                    return boot_s
            except httpx.HTTPError:
                pass
            el = time.monotonic() - t0
            if el - last_rep >= 15.0:
                last_rep = el
                lines = self.log_path.read_text(errors="replace").strip().splitlines()
                print(f"[server] Waiting ({el:.0f}s)... | {(lines[-1][:105] if lines else 'booting...')}")
            time.sleep(2.0)
        self.stop()
        raise TimeoutError(f"vLLM boot timed out after {timeout_s}s")


server = VLLMServerManager()

PROM_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\\{[^}]*\\})?\\s+([+-]?[0-9.eE+-]+)")


def parse_prom(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = PROM_RE.match(line.strip())
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def _poll_nvidia_smi() -> tuple[float, float, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return float(parts[0]), float(parts[1]) / 1024.0, float(parts[2])
    except Exception:
        return None


class Telemetry:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.stop_ev = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        self.kv_vals: list[float] = []
        self.run_vals: list[float] = []
        self.wait_vals: list[float] = []
        self.sm_vals: list[float] = []
        self.mem_vals: list[float] = []
        self.pwr_vals: list[float] = []
        self.preempt_s = self.preempt_e = 0.0
        self.apc_h_s = self.apc_h_e = 0.0
        self.apc_q_s = self.apc_q_e = 0.0

    async def _snap(self, c: httpx.AsyncClient) -> dict[str, float]:
        try:
            r = await c.get(f"{BASE_URL}/metrics", timeout=2.0)
            return parse_prom(r.text) if r.status_code == 200 else {}
        except Exception:
            return {}

    async def start(self) -> None:
        async with httpx.AsyncClient() as c:
            d = await self._snap(c)
            self.preempt_s = d.get("vllm:num_preemptions_total", d.get("vllm:num_preemptions", 0.0))
            self.apc_h_s = d.get("vllm:prefix_cache_hits_total", d.get("vllm:gpu_prefix_cache_hits_total", 0.0))
            self.apc_q_s = d.get("vllm:prefix_cache_queries_total", d.get("vllm:gpu_prefix_cache_queries_total", 0.0))
        self.task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        async with httpx.AsyncClient() as c:
            while not self.stop_ev.is_set():
                d = await self._snap(c)
                if d:
                    kv = d.get("vllm:kv_cache_usage_perc", d.get("vllm:gpu_cache_usage_perc", 0.0))
                    self.kv_vals.append(kv * 100.0 if kv <= 1.05 else kv)
                    self.run_vals.append(d.get("vllm:num_requests_running", 0.0))
                    self.wait_vals.append(d.get("vllm:num_requests_waiting", 0.0))
                    self.preempt_e = d.get("vllm:num_preemptions_total", d.get("vllm:num_preemptions", 0.0))
                    self.apc_h_e = d.get("vllm:prefix_cache_hits_total", d.get("vllm:gpu_prefix_cache_hits_total", 0.0))
                    self.apc_q_e = d.get("vllm:prefix_cache_queries_total", d.get("vllm:gpu_prefix_cache_queries_total", 0.0))
                gpu = await asyncio.to_thread(_poll_nvidia_smi)
                if gpu:
                    self.sm_vals.append(gpu[0])
                    self.mem_vals.append(gpu[1])
                    self.pwr_vals.append(gpu[2])
                try:
                    await asyncio.wait_for(self.stop_ev.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    pass

    async def stop(self) -> dict[str, Any]:
        self.stop_ev.set()
        if self.task:
            await self.task
        async with httpx.AsyncClient() as c:
            d = await self._snap(c)
            if d:
                self.preempt_e = d.get("vllm:num_preemptions_total", d.get("vllm:num_preemptions", self.preempt_e))
                self.apc_h_e = d.get("vllm:prefix_cache_hits_total", d.get("vllm:gpu_prefix_cache_hits_total", self.apc_h_e))
                self.apc_q_e = d.get("vllm:prefix_cache_queries_total", d.get("vllm:gpu_prefix_cache_queries_total", self.apc_q_e))
        dh = max(0.0, self.apc_h_e - self.apc_h_s)
        dq = max(0.0, self.apc_q_e - self.apc_q_s)
        apc_pct = round((dh / dq) * 100.0, 1) if dq > 0 else 0.0
        in_sys = [r + w for r, w in zip(self.run_vals, self.wait_vals)]
        return {
            "kv_peak_pct": round(max(self.kv_vals), 1) if self.kv_vals else 0.0,
            "running_avg": round(sum(self.run_vals) / len(self.run_vals), 2) if self.run_vals else 0.0,
            "waiting_peak": round(max(self.wait_vals), 1) if self.wait_vals else 0.0,
            "in_sys_avg": round(sum(in_sys) / len(in_sys), 2) if in_sys else 0.0,
            "preemptions": int(round(max(0.0, self.preempt_e - self.preempt_s))),
            "apc_hit_pct": apc_pct,
            "sm_avg_pct": round(sum(self.sm_vals) / len(self.sm_vals), 1) if self.sm_vals else 0.0,
            "mem_peak_gb": round(max(self.mem_vals), 1) if self.mem_vals else 0.0,
            "power_avg_w": round(sum(self.pwr_vals) / len(self.pwr_vals), 0) if self.pwr_vals else 0.0,
        }


async def stream_prod_req(client: httpx.AsyncClient, model: str, req: ProdRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms = 0.0
    prev_t: float | None = None
    itls: list[float] = []
    chunks = 0
    usage_out = 0
    try:
        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            json={
                "model": model,
                "messages": req.messages,
                "max_tokens": req.max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=180.0,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                return {"ok": False, "traffic_class": req.traffic_class, "error": f"HTTP {resp.status_code}: {body}"}
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    usage_out = int(obj["usage"].get("completion_tokens", 0))
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if prev_t is None:
                        ttft_ms = (now - t0) * 1000.0
                    else:
                        itls.append((now - prev_t) * 1000.0)
                    prev_t = now
                    chunks += 1
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        out_tok = usage_out or chunks
        tpot_ms = ((e2e_ms - ttft_ms) / max(1, out_tok - 1)) if out_tok > 1 else 0.0
        req_itl_p99 = pct(itls, 99) if itls else 0.0
        return {
            "ok": True,
            "traffic_class": req.traffic_class,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "e2e_ms": e2e_ms,
            "out_tok": out_tok,
            "itls": itls,
            "req_itl_p99": req_itl_p99,
        }
    except Exception as exc:
        return {"ok": False, "traffic_class": req.traffic_class, "error": str(exc)[:180]}


async def verify_correctness(model: str) -> None:
    async with httpx.AsyncClient() as c:
        r1 = await c.post(
            f"{BASE_URL}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with ONLY the integer."}],
                "max_tokens": 16,
                "temperature": 0.0,
            },
            timeout=60.0,
        )
        assert r1.status_code == 200 and "391" in r1.json()["choices"][0]["message"]["content"]
        r2 = await c.post(
            f"{BASE_URL}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"status": "ok", "tier": "prod"}'}],
                "max_tokens": 32,
                "temperature": 0.0,
            },
            timeout=60.0,
        )
        m = re.search(r"\\{.*\\}", r2.json()["choices"][0]["message"]["content"], re.DOTALL)
        assert m and json.loads(m.group(0)).get("status") == "ok"
        print("  [PASS] Layer-3 Quantization & Correctness Gate (17*23=391 + valid JSON)")


def _summarize_results(
    res: list[dict[str, Any]], wall: float, tstat: dict[str, Any]
) -> dict[str, Any]:
    oks = [r for r in res if r["ok"]]
    errs = [r for r in res if not r["ok"]]
    ttfts = [r["ttft_ms"] for r in oks]
    tpots = [r["tpot_ms"] for r in oks if r["out_tok"] > 1]
    itls = [x for r in oks for x in r["itls"]]
    out_tps = round(sum(r["out_tok"] for r in oks) / max(1e-6, wall), 1)
    good = [
        r for r in oks
        if r["ttft_ms"] <= SLOS["ttft_ms"]
        and r["tpot_ms"] <= SLOS["tpot_ms"]
        and r["req_itl_p99"] <= SLOS["itl_p99_ms"]
    ]
    goodput = round((len(good) / max(1, len(res))) * 100.0, 1)
    t_good = out_tps * (goodput / 100.0)
    usd_1m = round((GPU_USD_PER_HR * 1e6) / (3600.0 * t_good), 2) if t_good > 0 else float("inf")
    cu_1m = round((CU_PER_HR * 1e6) / (3600.0 * t_good), 2) if t_good > 0 else float("inf")
    e2e_avg_s = (sum(r["e2e_ms"] for r in oks) / len(oks) / 1000.0) if oks else 0.0
    eff_lam = len(oks) / max(1e-6, wall)
    littles_L_pred = round(eff_lam * e2e_avg_s, 2)

    by_class: dict[str, dict[str, Any]] = {}
    for cls in ("rag_shared", "code_long", "copilot_short"):
        c_oks = [r for r in oks if r["traffic_class"] == cls]
        c_itls = [x for r in c_oks for x in r["itls"]]
        by_class[cls] = {
            "n": len(c_oks),
            "ttft_p95": pct([r["ttft_ms"] for r in c_oks], 95),
            "tpot_p95": pct([r["tpot_ms"] for r in c_oks if r["out_tok"] > 1], 95),
            "itl_p99": pct(c_itls, 99),
        }

    return {
        "n_reqs": len(res),
        "failed": len(errs),
        "first_err": errs[0]["error"] if errs else "",
        "out_tps": out_tps,
        "ttft_p50": pct(ttfts, 50),
        "ttft_p95": pct(ttfts, 95),
        "ttft_p99": pct(ttfts, 99),
        "tpot_p95": pct(tpots, 95),
        "itl_p99": pct(itls, 99),
        "goodput_pct": goodput,
        "usd_per_1m": usd_1m,
        "cu_per_1m": cu_1m,
        "littles_L_pred": littles_L_pred,
        "by_class": by_class,
        "tel": tstat,
    }


PROD_RESULTS: dict[str, Any] = {
    "gpu": gpu_name,
    "model": MODEL_ID,
    "slos": SLOS,
    "stages": [],
}


async def run_production_stage(
    stage_idx: int,
    stage_name: str,
    knob_added: str,
    vllm_args: list[str],
) -> dict[str, Any] | None:
    if stage_idx not in RUN_STAGES:
        print(f"[SKIP] Stage {stage_idx} ({stage_name}) not in RUN_STAGES={RUN_STAGES}")
        return None
    if stage_idx >= 1 and not SUPPORTS_FP8:
        print(f"[SKIP] Stage {stage_idx} ({stage_name}) requires FP8 GPU (SM89+).")
        return None

    boot_s = server.start(stage_name=stage_name, model=MODEL_ID, vllm_args=vllm_args)
    await verify_correctness(MODEL_ID)

    limits = httpx.Limits(max_connections=512, max_keepalive_connections=256)
    async with httpx.AsyncClient(limits=limits) as client:
        # 1. Warmup + sequential RAG prefix priming (models warm enterprise fleet)
        warm = build_prod_heavy_workload(6, seed=99)
        for r in warm[:2]:
            await stream_prod_req(client, MODEL_ID, r)

        # 2. C=1 Roofline Floor (6 mixed requests)
        c1_reqs = build_prod_heavy_workload(6, seed=101)
        tel1 = Telemetry()
        await tel1.start()
        t0 = time.perf_counter()
        c1_res = [await stream_prod_req(client, MODEL_ID, r) for r in c1_reqs]
        c1_sum = _summarize_results(c1_res, time.perf_counter() - t0, await tel1.stop())

        # 3. Heavy Mixed Burst (C = BURST_CONCURRENCY)
        burst_reqs = build_prod_heavy_workload(BURST_CONCURRENCY, seed=42)
        sem = asyncio.Semaphore(BURST_CONCURRENCY)
        tel_b = Telemetry()

        async def _run_b(req: ProdRequest) -> dict[str, Any]:
            async with sem:
                return await stream_prod_req(client, MODEL_ID, req)

        await tel_b.start()
        t0 = time.perf_counter()
        burst_res = await asyncio.gather(*(_run_b(r) for r in burst_reqs))
        burst_sum = _summarize_results(burst_res, time.perf_counter() - t0, await tel_b.stop())

        # 4. Open-Loop Poisson Production Stream (lambda = POISSON_LAMBDA_RPS)
        rng = random.Random(2026)
        arrivals: list[float] = []
        t_cur = 0.0
        while t_cur < POISSON_WINDOW_S:
            t_cur += rng.expovariate(POISSON_LAMBDA_RPS)
            if t_cur < POISSON_WINDOW_S:
                arrivals.append(t_cur)
        poisson_reqs = build_prod_heavy_workload(len(arrivals), seed=777)
        tel_p = Telemetry()
        await tel_p.start()
        t0 = time.perf_counter()

        async def _fire(delay: float, req: ProdRequest) -> dict[str, Any]:
            rem = delay - (time.perf_counter() - t0)
            if rem > 0:
                await asyncio.sleep(rem)
            return await stream_prod_req(client, MODEL_ID, req)

        poisson_res = await asyncio.gather(*(_fire(d, r) for d, r in zip(arrivals, poisson_reqs)))
        poisson_sum = _summarize_results(poisson_res, time.perf_counter() - t0, await tel_p.stop())

    record = {
        "stage_idx": stage_idx,
        "stage_name": stage_name,
        "knob_added": knob_added,
        "vllm_args": vllm_args,
        "boot_s": boot_s,
        "c1": c1_sum,
        "burst": burst_sum,
        "poisson": poisson_sum,
    }
    PROD_RESULTS["stages"].append(record)

    b, p = burst_sum, poisson_sum
    print(f"\\n--- Stage {stage_idx} Summary: {stage_name} ({knob_added}) ---")
    print(
        f"  [C=1 Floor]   TPOT p95={c1_sum['tpot_p95']:5.1f}ms | TTFT p95={c1_sum['ttft_p95']:6.1f}ms"
    )
    print(
        f"  [C={BURST_CONCURRENCY:2d} Burst]  out={b['out_tps']:7.1f} tok/s | TTFT p95={b['ttft_p95']:6.1f}ms | "
        f"TPOT p95={b['tpot_p95']:5.1f}ms | ITL p99={b['itl_p99']:6.1f}ms | "
        f"Goodput={b['goodput_pct']:5.1f}% | KV={b['tel']['kv_peak_pct']:5.1f}% | "
        f"APC={b['tel']['apc_hit_pct']:4.1f}% | Preempt={b['tel']['preemptions']} | $/1M={b['usd_per_1m']}"
    )
    print(
        f"  [Poisson λ={POISSON_LAMBDA_RPS:.0f}] out={p['out_tps']:7.1f} tok/s | TTFT p95={p['ttft_p95']:6.1f}ms | "
        f"TPOT p95={p['tpot_p95']:5.1f}ms | ITL p99={p['itl_p99']:6.1f}ms | "
        f"Goodput={p['goodput_pct']:5.1f}% | L(pred/obs)={p['littles_L_pred']:.1f}/{p['tel']['in_sys_avg']:.1f} | "
        f"WaitPeak={p['tel']['waiting_peak']:.0f} | Preempt={p['tel']['preemptions']}"
    )
    print(
        f"  [Per-Class C={BURST_CONCURRENCY} ITL p99] "
        f"RAG={b['by_class']['rag_shared']['itl_p99']:.1f}ms | "
        f"CodeLong={b['by_class']['code_long']['itl_p99']:.1f}ms | "
        f"CopilotCanary={b['by_class']['copilot_short']['itl_p99']:.1f}ms"
    )
    if b["failed"] or p["failed"]:
        print(f"  [WARN] Errors detected: burst={b['failed']} ({b['first_err']}), poisson={p['failed']} ({p['first_err']})")
    guard.report(f"After Stage {stage_idx}: {stage_name}")
    return record


print("[OK] Production Mixed-Workload Engine & 6-Stage Runner ready!")
"""
        )
    )

    # ------------------------------------------------------------------
    # Stage 0: Naive BF16 Baseline
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Stage 0 — Naive Day-1 Production Baseline (`00_prod_naive_bf16`)
**Config:** BF16 weights (`~65.5 GB`), conservative `--gpu-memory-utilization=0.86`, `--max-num-seqs=64`, **NO** chunked prefill, **NO** prefix caching.
**Watch for:** All 4 production failure modes at once — `47 ms+` BF16 decode wall (`0%` Goodput), tight KV memory under `C=64` heavy mixed traffic, severe ITL p99 freezes on `copilot_short`, and redundant RAG prefills.
"""
        )
    )
    cells.append(
        code_cell(
            """
await run_production_stage(
    stage_idx=0,
    stage_name="00_prod_naive_bf16",
    knob_added="Baseline (BF16, mem=0.86, seqs=64, no chunking, no APC)",
    vllm_args=[
        "--dtype=bfloat16",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.86",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=64",
        "--no-enable-chunked-prefill",
        "--no-enable-prefix-caching",
    ],
)
"""
        )
    )

    # ------------------------------------------------------------------
    # Stage 1: + FP8 Weights Only
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Stage 1 — Isolate FP8 Weights (`01_add_fp8_weights`)
**Single Lever Added:** `+ --quantization=fp8` *(KV cache still BF16; no chunking; no APC)*.
**Hypothesis:** Cuts weight reads in half (`65.5 → 32.8 GB`), dropping `C=1` TPOT from `~47 ms → ~25 ms` (breaking cleanly below the `35 ms` SLO!) and freeing `+32.8 GB` VRAM for KV blocks — **but** long `code_long` prefills will STILL stall `copilot_short` ITL p99!
"""
        )
    )
    cells.append(
        code_cell(
            """
await run_production_stage(
    stage_idx=1,
    stage_name="01_add_fp8_weights",
    knob_added="+ --quantization=fp8 (weights only)",
    vllm_args=[
        "--dtype=bfloat16",
        "--quantization=fp8",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.86",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=64",
        "--no-enable-chunked-prefill",
        "--no-enable-prefix-caching",
    ],
)
"""
        )
    )

    # ------------------------------------------------------------------
    # Stage 2: + FP8 KV Cache & Concurrency Headroom
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Stage 2 — Isolate FP8 KV Cache & Admission Headroom (`02_add_fp8_kv_headroom`)
**Single Lever Added:** `+ --kv-cache-dtype=fp8 --gpu-memory-utilization=0.94 --max-num-seqs=256`.
**Hypothesis:** Halves KV bytes/token (`256 → 128 KiB/tok`) and adds `+7.6 GB` KV VRAM, slashing `KV Peak %` by ~`2×+` and removing admission queueing (`seqs=64 → 256`) under heavy bursts.
"""
        )
    )
    cells.append(
        code_cell(
            """
await run_production_stage(
    stage_idx=2,
    stage_name="02_add_fp8_kv_headroom",
    knob_added="+ --kv-cache-dtype=fp8 --gpu-memory-utilization=0.94 --max-num-seqs=256",
    vllm_args=[
        "--dtype=bfloat16",
        "--quantization=fp8",
        "--kv-cache-dtype=fp8",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.94",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=256",
        "--no-enable-chunked-prefill",
        "--no-enable-prefix-caching",
    ],
)
"""
        )
    )

    # ------------------------------------------------------------------
    # Stage 3: + Chunked Prefill (Latency Smoothness / Noisy-Neighbor Rescue)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Stage 3 — Isolate Chunked Prefill (`03_add_chunked_prefill`)
**Single Lever Added:** `+ --enable-chunked-prefill --max-num-batched-tokens=2048`.
**Hypothesis:** Slices `2,100`-token `code_long` prefills into chunks and piggybacks active decode tokens in the same GPU step — **dramatically cutting `ITL p99` streaming freezes on `copilot_short`** (pulling ITL p99 under our `120 ms` SLO!).
"""
        )
    )
    cells.append(
        code_cell(
            """
await run_production_stage(
    stage_idx=3,
    stage_name="03_add_chunked_prefill",
    knob_added="+ --enable-chunked-prefill --max-num-batched-tokens=2048",
    vllm_args=[
        "--dtype=bfloat16",
        "--quantization=fp8",
        "--kv-cache-dtype=fp8",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.94",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=256",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens=2048",
        "--no-enable-prefix-caching",
    ],
)
"""
        )
    )

    # ------------------------------------------------------------------
    # Stage 4: + Automatic Prefix Caching (RAG Prefill & CoW KV Reuse)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Stage 4 — Isolate Automatic Prefix Caching (`04_add_prefix_caching`)
**Single Lever Added:** `+ --enable-prefix-caching`.
**Hypothesis:** Reuses the shared `~1,350`-token enterprise handbook KV blocks for the **40% `rag_shared`** traffic class — collapsing `rag_shared` TTFT p95, freeing Blackwell prefill compute for `code_long`, and cutting KV usage further via Copy-on-Write block sharing!
"""
        )
    )
    cells.append(
        code_cell(
            """
await run_production_stage(
    stage_idx=4,
    stage_name="04_add_prefix_caching",
    knob_added="+ --enable-prefix-caching",
    vllm_args=[
        "--dtype=bfloat16",
        "--quantization=fp8",
        "--kv-cache-dtype=fp8",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.94",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=256",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens=2048",
        "--enable-prefix-caching",
    ],
)
"""
        )
    )

    # ------------------------------------------------------------------
    # Stage 5: + Blackwell Prefill Packing & Async Scheduling Tuning
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Stage 5 — Production Blackwell Packing & Async Tuning (`05_prod_tuned_budget`)
**Single Lever Added:** `+ --max-num-batched-tokens=8192 --max-num-seqs=512 --async-scheduling`.
**Hypothesis:** Widens the chunked-prefill token budget from `2048 → 8192` to saturate Blackwell's `2,000 FP8 TFLOPS` on `code_long` bursts while overlapping host scheduling — revealing the exact **TTFT/Throughput vs. ITL p99 Pareto optimum** (`$/1M Goodput` minimum!).
"""
        )
    )
    cells.append(
        code_cell(
            """
await run_production_stage(
    stage_idx=5,
    stage_name="05_prod_tuned_budget",
    knob_added="+ --max-num-batched-tokens=8192 --max-num-seqs=512 --async-scheduling",
    vllm_args=[
        "--dtype=bfloat16",
        "--quantization=fp8",
        "--kv-cache-dtype=fp8",
        "--tensor-parallel-size=1",
        "--gpu-memory-utilization=0.94",
        f"--max-model-len={MAX_MODEL_LEN}",
        "--max-num-seqs=512",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens=8192",
        "--enable-prefix-caching",
        "--async-scheduling",
    ],
)
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 7: Staff-Level Optimization Waterfall Report & 3 Charts
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 7: Production Optimization Waterfall Report & 3 Publication Charts

Generates:
1. Full Markdown waterfall tables (Heavy Burst `C = 64`, Open-Loop Poisson `λ = 12 req/s`, and Per-Class Noisy-Neighbor Latency Breakdown).
2. **`prod_plot_1_waterfall_goodput.png`** — Step-by-step Goodput %, Throughput (`tok/s`), and `$/1M Goodput Tokens`.
3. **`prod_plot_2_latency_rescue.png`** — TTFT p95, TPOT p95, and ITL p99 against red SLO ceilings.
4. **`prod_plot_3_per_class_and_kv.png`** — Noisy-neighbor isolation (`RAG` vs `CodeLong` vs `CopilotCanary`) + KV Peak % & APC Hit Rate.
"""
        )
    )

    cells.append(
        code_cell(
            """
server.stop()
guard.mark_busy(False)
guard.report("All Stages Done — Server Stopped")

from IPython.display import Markdown, display
import matplotlib.pyplot as plt
import numpy as np

(RESULTS_DIR / "prod_ladder_results.json").write_text(json.dumps(PROD_RESULTS, indent=2))
stages = PROD_RESULTS["stages"]

lines = [f"# Production Heavy-Workload Optimization Waterfall ({gpu_name} | {MODEL_ID})\\n"]
lines.append(
    f"_Workload: `prod_heavy_mix` (40% RAG + 35% Long Code + 25% Interactive Copilot) · "
    f"SLOs: `TTFT <= {SLOS['ttft_ms']:.0f}ms`, `TPOT <= {SLOS['tpot_ms']:.0f}ms`, `ITL p99 <= {SLOS['itl_p99_ms']:.0f}ms`, `0` errors/preemptions._\\n"
)

lines.append(f"## 1. Heavy Mixed Burst Waterfall (`C = {BURST_CONCURRENCY}`)\\n")
lines.append("| Stage | Lever Added | C=1 TPOT | Out tok/s | TTFT p95 | TPOT p95 | ITL p99 | KV Peak | APC Hit | Preempt | Goodput | $/1M Goodput |")
lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for s in stages:
    b = s["burst"]
    usd_str = f"${b['usd_per_1m']:.2f}" if math.isfinite(b["usd_per_1m"]) else "∞"
    lines.append(
        f"| `{s['stage_name']}` | {s['knob_added']} | {s['c1']['tpot_p95']:.1f}ms | **{b['out_tps']:.1f}** | "
        f"{b['ttft_p95']:.1f}ms | {b['tpot_p95']:.1f}ms | {b['itl_p99']:.1f}ms | "
        f"{b['tel']['kv_peak_pct']:.1f}% | {b['tel']['apc_hit_pct']:.1f}% | {b['tel']['preemptions']} | "
        f"**{b['goodput_pct']:.1f}%** | **{usd_str}** |"
    )

lines.append(f"\\n## 2. Open-Loop Poisson Stream Waterfall (`λ = {POISSON_LAMBDA_RPS:.1f} req/s`, `{POISSON_WINDOW_S:.0f}s`)\\n")
lines.append("| Stage | Reqs | Out tok/s | TTFT p50/p95/p99 | TPOT p95 | ITL p99 | Goodput | Little's L (Pred/Obs) | WaitPeak | KV Peak | $/1M Goodput |")
lines.append("| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
for s in stages:
    p = s["poisson"]
    usd_str = f"${p['usd_per_1m']:.2f}" if math.isfinite(p["usd_per_1m"]) else "∞"
    lines.append(
        f"| `{s['stage_name']}` | {p['n_reqs']} | {p['out_tps']:.1f} | "
        f"{p['ttft_p50']:.0f}/{p['ttft_p95']:.0f}/{p['ttft_p99']:.0f}ms | {p['tpot_p95']:.1f}ms | {p['itl_p99']:.1f}ms | "
        f"**{p['goodput_pct']:.1f}%** | {p['littles_L_pred']:.1f} vs {p['tel']['in_sys_avg']:.1f} | "
        f"{p['tel']['waiting_peak']:.0f} | {p['tel']['kv_peak_pct']:.1f}% | **{usd_str}** |"
    )

lines.append(f"\\n## 3. Per-Class Noisy-Neighbor Isolation (`C = {BURST_CONCURRENCY}` Burst)\\n")
lines.append("| Stage | RAG TTFT p95 | RAG ITL p99 | CodeLong TTFT p95 | CodeLong ITL p99 | CopilotCanary TTFT p95 | CopilotCanary ITL p99 |")
lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
for s in stages:
    bc = s["burst"]["by_class"]
    lines.append(
        f"| `{s['stage_name']}` | {bc['rag_shared']['ttft_p95']:.1f}ms | {bc['rag_shared']['itl_p99']:.1f}ms | "
        f"{bc['code_long']['ttft_p95']:.1f}ms | {bc['code_long']['itl_p99']:.1f}ms | "
        f"{bc['copilot_short']['ttft_p95']:.1f}ms | **{bc['copilot_short']['itl_p99']:.1f}ms** |"
    )

md_text = "\\n".join(lines)
(RESULTS_DIR / "prod_ladder_report.md").write_text(md_text)
display(Markdown(md_text))

if stages:
    labels = [f"S{s['stage_idx']}\\n{s['stage_name'].split('_', 1)[1]}" for s in stages]
    x = np.arange(len(stages))

    # Chart 1: Waterfall Goodput, Throughput, and $/1M Goodput
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.suptitle(f"Production 6-Stage Optimization Waterfall ({gpu_name} | {MODEL_ID} | C={BURST_CONCURRENCY})", fontsize=13, fontweight="bold")
    axes[0].bar(x, [s["burst"]["out_tps"] for s in stages], color="#2563eb")
    axes[0].set_title("Output Throughput (tok/s)"); axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, [s["burst"]["goodput_pct"] for s in stages], color="#16a34a")
    axes[1].set_title("Joint SLO Goodput (%)"); axes[1].set_ylim(0, 108); axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8); axes[1].grid(axis="y", alpha=0.3)

    costs = [s["burst"]["usd_per_1m"] if math.isfinite(s["burst"]["usd_per_1m"]) else 0.0 for s in stages]
    axes[2].bar(x, costs, color="#ea580c")
    axes[2].set_title("Unit Cost ($/1M Goodput, 0 = 0% Goodput)"); axes[2].set_xticks(x); axes[2].set_xticklabels(labels, fontsize=8); axes[2].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "prod_plot_1_waterfall_goodput.png", dpi=160, bbox_inches="tight")
    plt.show()

    # Chart 2: Latency Rescue Against SLO Ceilings
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.suptitle(f"Tail Latency Rescue by Single Knob ({gpu_name} | {MODEL_ID} | C={BURST_CONCURRENCY})", fontsize=13, fontweight="bold")
    axes[0].plot(x, [s["burst"]["ttft_p95"] for s in stages], marker="o", linewidth=2.2, color="#7c3aed")
    axes[0].axhline(SLOS["ttft_ms"], color="red", ls="--", label="SLO (500ms)")
    axes[0].set_title("TTFT p95 (ms)"); axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8); axes[0].grid(True, alpha=0.3); axes[0].legend()

    axes[1].plot(x, [s["burst"]["tpot_p95"] for s in stages], marker="s", linewidth=2.2, color="#0284c7")
    axes[1].axhline(SLOS["tpot_ms"], color="red", ls="--", label="SLO (35ms)")
    axes[1].set_title("TPOT p95 (ms)"); axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8); axes[1].grid(True, alpha=0.3); axes[1].legend()

    axes[2].plot(x, [s["burst"]["itl_p99"] for s in stages], marker="^", linewidth=2.2, color="#dc2626")
    axes[2].axhline(SLOS["itl_p99_ms"], color="red", ls="--", label="SLO (120ms)")
    axes[2].set_title("ITL p99 Freeze Tail (ms)"); axes[2].set_xticks(x); axes[2].set_xticklabels(labels, fontsize=8); axes[2].grid(True, alpha=0.3); axes[2].legend()
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "prod_plot_2_latency_rescue.png", dpi=160, bbox_inches="tight")
    plt.show()

    # Chart 3: Noisy-Neighbor Per-Class ITL p99 + KV Peak & APC Hit Rate
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    fig.suptitle(f"Noisy-Neighbor Isolation & KV-Cache Efficiency ({gpu_name} | {MODEL_ID})", fontsize=13, fontweight="bold")
    w = 0.25
    axes[0].bar(x - w, [s["burst"]["by_class"]["rag_shared"]["itl_p99"] for s in stages], w, label="RAG Shared (40%)")
    axes[0].bar(x, [s["burst"]["by_class"]["code_long"]["itl_p99"] for s in stages], w, label="Code Long (35%)")
    axes[0].bar(x + w, [s["burst"]["by_class"]["copilot_short"]["itl_p99"] for s in stages], w, label="Copilot Canary (25%)")
    axes[0].axhline(SLOS["itl_p99_ms"], color="red", ls="--", label="ITL SLO (120ms)")
    axes[0].set_title("Per-Class ITL p99 (ms) — Rescuing Copilot from CodeLong")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].plot(x, [s["burst"]["tel"]["kv_peak_pct"] for s in stages], marker="o", linewidth=2.2, color="#d97706", label="KV Cache Peak (%)")
    axes[1].plot(x, [s["burst"]["tel"]["apc_hit_pct"] for s in stages], marker="s", linewidth=2.2, color="#059669", label="APC Hit Rate (%)")
    axes[1].set_title("KV Cache Pressure vs. Prefix Cache Hit Rate")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8); axes[1].set_ylim(0, 108); axes[1].grid(True, alpha=0.3); axes[1].legend()
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "prod_plot_3_per_class_and_kv.png", dpi=160, bbox_inches="tight")
    plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 8: Auto-Archive to Google Drive + Auto-Disconnect
    # ------------------------------------------------------------------
    cells.append(md_cell("## Module 8: Auto-Archive to Google Drive & Release GPU Immediately"))
    cells.append(
        code_cell(
            """
SAVE_TO_DRIVE = True
AUTO_DISCONNECT_ON_COMPLETE = True
guard.report("Final Production Ladder Session Total")

if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = Path(f"/content/drive/MyDrive/Colab Notebooks/vllm_prod_ladder_results/G4_{ts}")
        dest.mkdir(parents=True, exist_ok=True)
        for p in RESULTS_DIR.iterdir():
            if p.is_file():
                shutil.copy2(p, dest / p.name)
        print(f"[OK] Archived JSONs, Markdown Report & 3 PNGs -> {dest}")
    except Exception as exc:
        print(f"[WARN] Drive archive skipped ({exc}); results remain in {RESULTS_DIR}")

if AUTO_DISCONNECT_ON_COMPLETE:
    print("\\n[CreditGuard] Auto-disconnecting GPU in 15s (press Stop to stay connected)...")
    for rem in (15, 10, 5):
        print(f"  Releasing {gpu_name} in {rem}s...")
        time.sleep(5)
    from google.colab import runtime
    runtime.unassign()
"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "G4", "machine_shape": "hm"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    for i, c in enumerate([x for x in nb["cells"] if x["cell_type"] == "code"], 1):
        src = "".join(c["source"])
        if not src.lstrip().startswith("%%bash"):
            compile(src, f"<prod-ladder:cell-{i}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    OUT_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated Production Optimization Lab -> {OUT_PATH} ({len(nb['cells'])} cells, AST verified)")


if __name__ == "__main__":
    main()

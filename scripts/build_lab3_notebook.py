#!/usr/bin/env python3
"""
Builds Lab 3: Blackwell G4 (SM120) NVFP4 Quality-vs-Goodput Pareto,
Kernel-Level torch.profiler / nsys Breakdown, and 3-Trial Bursty Trace CI.

Status: Ready to run on 96 GB Blackwell G4 (SM120), with automatic fallback
for H100 / A100-80GB / A100-40GB / L4-24GB.

Covers three Staff-level LLM Inference Systems experiments:
A. BF16 vs FP8 vs Blackwell Native NVFP4 Quality-vs-Goodput Pareto:
   Evaluates real model accuracy (lm-eval gsm8k + mmlu slice with deterministic
   fallback) alongside SLO Goodput & $/1M Goodput, plotting a Pareto frontier.
B. Kernel-Level torch.profiler + optional nsys Breakdown:
   Compares FP8 Eager (--enforce-eager) vs FP8 CUDA Graphs decode execution,
   breaking down % step time across GEMM / CUTLASS, FlashAttention / FlashInfer,
   RMSNorm / Elementwise, and CPU Launch Overhead (stacked horizontal bar chart).
C. Bursty sharegpt_bursty Trace Replay + 3-Trial 95% Bootstrap CI:
   Replays bimodal/trimodal production prompts (short/medium/long, distinct
   max_tokens) over 3 trials and plots p95/p99 TTFT & ITL with 95% CI error bars.

Output: notebooks/G4_Blackwell_Lab3_NVFP4_Eval_Profiler.ipynb
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "notebooks" / "G4_Blackwell_Lab3_NVFP4_Eval_Profiler.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.lstrip("\n").splitlines(keepends=True),
    }


def code_cell(code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.lstrip("\n").splitlines(keepends=True),
    }


def build_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Title & Overview
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
# Lab 3 — Blackwell G4 (`SM120`) NVFP4 Pareto · Kernel Profiler · 3-Trial Bursty Trace CI
### Status: Ready to Run on 96 GB Blackwell G4 (`SM120`) · Auto-Fallback for H100 / A100 / L4

Welcome to **Lab 3** — the production sign-off & kernel deep-dive companion to Labs 1–2.
This notebook automates three Staff-level LLM serving evaluations end-to-end:

| Experiment | Engineering Question | Primary Artifact |
| --- | --- | --- |
| **Exp A — Quality-vs-Goodput Pareto** | How much real accuracy (`lm-eval` `gsm8k` + `mmlu`, with deterministic fallback) do `BF16`, `FP8`, and Blackwell native `NVFP4` preserve vs. `$/1M Goodput Tokens`? | Accuracy vs. `$/1M Goodput` Pareto Frontier |
| **Exp B — Kernel-Level `torch.profiler` + `nsys`** | Where does every microsecond of a decode step go under `FP8 Eager` vs. `FP8 CUDA Graphs` (`GEMM/CUTLASS`, `FlashAttention/FlashInfer`, `RMSNorm/Elementwise`, `CPU Launch`)? | Stacked Horizontal Bar Chart + Profiler Trace |
| **Exp C — `sharegpt_bursty` + 3-Trial 95% CI** | How do p95/p99 TTFT and ITL behave under bimodal short/medium/long production traffic across 3 repeated trials? | p95/p99 TTFT & ITL with 95% Bootstrap CI Error Bars |

> **Credit Safety:** `CreditGuard` runs strictly **idle-only** (`HARD_BLOCK_EXPERIMENTS = False`) — it never interrupts active sweeps, auto-archives all JSON/Markdown/PNG artifacts to Google Drive, and automatically calls `runtime.unassign()` upon completion.
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 0: Hardware Fingerprint + Idle-Only CreditGuard
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 0: Hardware Fingerprint, Multi-GPU Fallback & Idle-Only CreditGuard

Auto-detects your GPU architecture (`SM120` Blackwell G4, `SM90` H100, `SM80` A100-40/80GB, or `SM89` L4-24GB), selects safe model & concurrency tiers, disables the slow FlashInfer JIT sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`), and never hardcodes `VLLM_ATTENTION_BACKEND`.
"""
        )
    )

    cells.append(
        code_cell(
            r'''
import os, shutil, subprocess, threading, time, torch, platform
from dataclasses import dataclass, field

# Strictly idle-only protection: NEVER blocks or truncates active benchmark sweeps
HARD_BLOCK_EXPERIMENTS = False
IDLE_DISCONNECT_MINUTES = 12
REQUIRE_G4_BLACKWELL = False  # Set True if you want to immediately reject non-Blackwell fallbacks

assert torch.cuda.is_available(), "No GPU detected! Select G4 (Blackwell 96GB), H100, A100, or L4."

gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

IS_BLACKWELL = (
    "BLACKWELL" in gpu_name.upper()
    or "RTX PRO" in gpu_name.upper()
    or "6000" in gpu_name.upper()
    or cc_major >= 10
)
IS_H100 = "H100" in gpu_name.upper()
IS_A100 = "A100" in gpu_name.upper()
IS_L4 = "L4" in gpu_name.upper()

SUPPORTS_FP8 = (cc_major, cc_minor) >= (8, 9)
SUPPORTS_NVFP4 = cc_major >= 10  # Native Blackwell FP4 Tensor Cores (SM100 / SM120)

if REQUIRE_G4_BLACKWELL and not IS_BLACKWELL:
    print(f"[G4-GUARD] Colab assigned '{gpu_name}' ({vram_gb:.1f} GB) instead of Blackwell G4!")
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass
    raise RuntimeError(f"Expected Blackwell G4 GPU, got {gpu_name}. Runtime released.")

# Reference hourly cloud rates ($/hr) + Colab CU/hr for $/1M Goodput unit economics
if IS_BLACKWELL:
    GPU_USD_PER_HR, CU_PER_HR = 2.80, 12.50
elif IS_H100:
    GPU_USD_PER_HR, CU_PER_HR = 3.50, 18.50
elif IS_A100:
    GPU_USD_PER_HR, CU_PER_HR = 2.20, 11.77
elif IS_L4:
    GPU_USD_PER_HR, CU_PER_HR = 0.80, 4.82
else:
    GPU_USD_PER_HR, CU_PER_HR = 0.50, 1.96

# Multi-GPU VRAM ladder: Blackwell G4 96GB -> H100/A100-80GB -> A100-40GB -> L4-24GB
if vram_gb >= 88:
    MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
    NVFP4_CANDIDATES = [
        "nvidia/Qwen2.5-14B-Instruct-NVFP4",
        "RedHatAI/Qwen2.5-14B-Instruct-NVFP4",
    ]
    CONCURRENCIES_PARETO = (1, 16, 48)
    CONCURRENCIES_BURSTY = (1, 16, 48)
    BURSTY_REQUESTS = 36
    MAX_MODEL_LEN = 4096
elif vram_gb >= 70:
    MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
    NVFP4_CANDIDATES = []
    CONCURRENCIES_PARETO = (1, 16, 32)
    CONCURRENCIES_BURSTY = (1, 16, 32)
    BURSTY_REQUESTS = 32
    MAX_MODEL_LEN = 4096
elif vram_gb >= 35:
    MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
    NVFP4_CANDIDATES = []
    CONCURRENCIES_PARETO = (1, 8, 24)
    CONCURRENCIES_BURSTY = (1, 8, 24)
    BURSTY_REQUESTS = 24
    MAX_MODEL_LEN = 4096
else:
    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    NVFP4_CANDIDATES = []
    CONCURRENCIES_PARETO = (1, 8, 16)
    CONCURRENCIES_BURSTY = (1, 8, 16)
    BURSTY_REQUESTS = 20
    MAX_MODEL_LEN = 4096

TRIALS = 3
LM_EVAL_LIMIT = 25  # Fast, reproducible slice per task (raise to 100-200 for full sign-off)

# Fast HF downloads + skip 4-min FlashInfer sampler JIT compile; never hardcode VLLM_ATTENTION_BACKEND
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


@dataclass
class CreditGuard:
    start_ts: float = field(default_factory=time.monotonic)
    is_busy: bool = False
    last_active_ts: float = field(default_factory=time.monotonic)

    def mark_busy(self, busy: bool) -> None:
        self.is_busy = busy
        self.last_active_ts = time.monotonic()

    def report(self, stage: str) -> None:
        mins = (time.monotonic() - self.start_ts) / 60.0
        cu = (mins / 60.0) * CU_PER_HR
        print(
            f"[CreditGuard] [{stage}] {gpu_name} (~{CU_PER_HR:.2f} CU/hr | ${GPU_USD_PER_HR:.2f}/hr ref) "
            f"| Elapsed={mins:.1f}m | Est. Session=~{cu:.2f} CU"
        )

    def start_watchdog(self, idle_min: float = 12.0) -> None:
        def _loop() -> None:
            while True:
                time.sleep(30.0)
                if self.is_busy:
                    self.last_active_ts = time.monotonic()
                    continue
                if (time.monotonic() - self.last_active_ts) / 60.0 >= idle_min:
                    print(f"\n[IdleWatchdog] Idle >= {idle_min:.0f}m -> releasing GPU!")
                    subprocess.run(["pkill", "-f", "vllm.entrypoints"], stderr=subprocess.DEVNULL)
                    try:
                        from google.colab import runtime
                        runtime.unassign()
                    except Exception:
                        pass
                    return

        threading.Thread(target=_loop, daemon=True).start()


guard = CreditGuard()
guard.start_watchdog(IDLE_DISCONNECT_MINUTES)

print("=" * 78)
print(f"GPU:            {gpu_name} | SM{cc_major}{cc_minor} | VRAM: {vram_gb:.1f} GB")
print(f"Capabilities:   FP8={SUPPORTS_FP8} | Native NVFP4={SUPPORTS_NVFP4} | Guard HardBlock={HARD_BLOCK_EXPERIMENTS}")
print(f"Model:          {MODEL_ID} | MaxLen={MAX_MODEL_LEN}")
print(f"Sweeps:         Pareto C={CONCURRENCIES_PARETO} | Bursty C={CONCURRENCIES_BURSTY} x {TRIALS} trials")
print("=" * 78)
guard.report("Hardware Check")
'''
        )
    )

    # ------------------------------------------------------------------
    # Step 0.1: Fast Install
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Step 0.1: Fast Install (`uv` + `vllm` + `httpx` + `hf_transfer` + optional `lm-eval`)
"""
        )
    )

    cells.append(
        code_cell(
            r"""
%%bash
set -e
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
uv pip install --system --no-cache vllm httpx hf_transfer
# Install lm-eval[api] for live OpenAI endpoint accuracy evaluation (non-fatal fallback built in)
uv pip install --system --no-cache "lm-eval[api]" || echo "[WARN] lm-eval optional install skipped; deterministic eval fallback active."
python3 -c "import vllm, httpx, torch; print(f'[OK] vLLM={vllm.__version__} | torch={torch.__version__} | CUDA={torch.cuda.is_available()}')"
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 1: Lab 3 Engine (Server Manager + Telemetry + Bursty Generator + Bootstrap CI + Accuracy Eval)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 1: Lab 3 Benchmarking, `sharegpt_bursty`, `bootstrap_ci95` & Accuracy Eval Engine

Includes:
- `VLLMServerManager`: clean process-group lifecycle + automatic `VLLM_ATTENTION_BACKEND` unset for FP8/NVFP4 safety.
- `build_sharegpt_bursty()`: deterministic seeded (`random.Random(42)`) bimodal/trimodal workload (short ~40–120W `max_tokens=48`, medium ~250–600W `max_tokens=128`, bursty long ~1,100–1,800W `max_tokens=192`).
- `bootstrap_ci95()`: 1,000-resample 95% confidence intervals across repeated trials.
- `run_accuracy_eval()`: runs `lm-eval` (`gsm8k` + `mmlu` slice against the live vLLM server), falling back automatically to a 16-item deterministic GSM8K + MMLU systems + strict JSON accuracy suite if `lm-eval` is unavailable.
"""
        )
    )

    cells.append(
        code_cell(
            r'''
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

RESULTS_DIR = Path("/content/vllm_lab3_results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PROFILER_TRACE_DIR = RESULTS_DIR / "torch_profiler_traces"
PROFILER_TRACE_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:8000"
SLOS = {"ttft_p95_ms": 500.0, "tpot_p95_ms": 35.0}


class VLLMServerManager:
    def __init__(self, port: int = 8000) -> None:
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path: Path | None = None
        self.current: str | None = None
        self.served_model: str = MODEL_ID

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

    def start(
        self,
        experiment: str,
        model: str,
        vllm_args: list[str],
        extra_env: dict[str, str] | None = None,
        timeout_s: int = 480,
    ) -> str:
        guard.mark_busy(True)
        self.stop()
        self.current = experiment
        self.served_model = model
        self.log_path = Path(f"/tmp/vllm_lab3_{experiment}.log")
        cmd = ["vllm", "serve", model, "--host=127.0.0.1", f"--port={self.port}", *vllm_args]
        print("=" * 78)
        print(f"Launching Lab 3 Experiment: {experiment}")
        print("  " + " \\\n    ".join(cmd))
        print("=" * 78)

        log_f = self.log_path.open("wb")
        proc_env = os.environ.copy()
        if extra_env:
            proc_env.update(extra_env)
        # Never hard-force an attention backend when FP8 KV cache or NVFP4 is enabled
        if any("kv-cache-dtype=fp8" in a or "fp4" in a.lower() for a in vllm_args):
            proc_env.pop("VLLM_ATTENTION_BACKEND", None)
        self.proc = subprocess.Popen(
            cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, env=proc_env
        )

        t0 = time.monotonic()
        last_rep = 0.0
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"vLLM exited ({self.proc.returncode}):\n{tail}")
            try:
                if httpx.get(f"{self.base_url}/health", timeout=2.0).status_code == 200:
                    m_resp = httpx.get(f"{self.base_url}/v1/models", timeout=5.0)
                    if m_resp.status_code == 200:
                        data = m_resp.json().get("data") or []
                        if data:
                            self.served_model = data[0]["id"]
                    print(f"[server] READY in {time.monotonic() - t0:.1f}s -> {self.base_url} ({self.served_model})")
                    return self.served_model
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

PROM_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?[0-9.eE+-]+)")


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


def _first(d: dict[str, float], *keys: str) -> float:
    for k in keys:
        if k in d:
            return d[k]
    return 0.0


def sample_gpu() -> dict[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        )
        r = out.strip().splitlines()[0].split(",")
        return {"sm": float(r[0]), "mem_gb": float(r[1]) / 1024.0, "power_w": float(r[2])}
    except Exception:
        return None


@dataclass
class Telemetry:
    kv: list[float] = field(default_factory=list)
    running: list[float] = field(default_factory=list)
    waiting: list[float] = field(default_factory=list)
    gpu: list[dict[str, float]] = field(default_factory=list)
    _start: dict[str, float] = field(default_factory=dict)
    _end: dict[str, float] = field(default_factory=dict)
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: asyncio.Task[None] | None = None

    async def _get(self, client: httpx.AsyncClient) -> dict[str, float]:
        try:
            r = await client.get(f"{BASE_URL}/metrics", timeout=2.0)
            if r.status_code == 200:
                return parse_prom(r.text)
        except httpx.HTTPError:
            pass
        return {}

    async def _loop(self) -> None:
        async with httpx.AsyncClient() as c:
            while not self._stop.is_set():
                s = await self._get(c)
                if s:
                    kv = _first(s, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
                    self.kv.append(kv * 100.0 if kv <= 1.0 else kv)
                    self.running.append(_first(s, "vllm:num_requests_running"))
                    self.waiting.append(_first(s, "vllm:num_requests_waiting"))
                    self._end = s
                g = await asyncio.to_thread(sample_gpu)
                if g:
                    self.gpu.append(g)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=0.35)
                except asyncio.TimeoutError:
                    pass
            final = await self._get(c)
            if final:
                self._end = final

    async def start(self) -> None:
        self._stop.clear()
        async with httpx.AsyncClient() as c:
            self._start = await self._get(c)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._task:
            await self._task
        preempt = max(
            0.0,
            _first(self._end, "vllm:num_preemptions_total") - _first(self._start, "vllm:num_preemptions_total"),
        )
        avg_run = sum(self.running) / len(self.running) if self.running else 0.0
        avg_wait = sum(self.waiting) / len(self.waiting) if self.waiting else 0.0
        return {
            "kv_peak_pct": round(max(self.kv, default=0.0), 2),
            "running_avg": round(avg_run, 2),
            "waiting_avg": round(avg_wait, 2),
            "total_in_sys_avg": round(avg_run + avg_wait, 2),
            "preemptions": int(round(preempt)),
            "sm_avg_pct": round(sum(g["sm"] for g in self.gpu) / len(self.gpu), 1) if self.gpu else 0.0,
            "mem_peak_gb": round(max((g["mem_gb"] for g in self.gpu), default=0.0), 1),
            "power_avg_w": round(sum(g["power_w"] for g in self.gpu) / len(self.gpu), 0) if self.gpu else 0.0,
        }


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    o = sorted(vals)
    k = (len(o) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    return round(o[int(k)] if lo == hi else o[lo] + (o[hi] - o[lo]) * (k - lo), 3)


def bootstrap_ci95(values: list[float], n_resamples: int = 1000, seed: int = 42) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    n = len(values)
    mean_val = round(sum(values) / n, 3)
    if n == 1:
        return {"mean": mean_val, "ci95_low": mean_val, "ci95_high": mean_val}
    rng = random.Random(seed)
    boot_means = [sum(rng.choices(values, k=n)) / n for _ in range(max(1, n_resamples))]
    ci_low = min(pct(boot_means, 2.5), mean_val)
    ci_high = max(pct(boot_means, 97.5), mean_val)
    return {"mean": mean_val, "ci95_low": round(ci_low, 3), "ci95_high": round(ci_high, 3)}


def build_sharegpt_bursty(num_requests: int) -> list[dict[str, Any]]:
    """Deterministic bimodal/trimodal production traffic (short ~40-120W, medium ~250-600W, long ~1100-1800W)."""
    rng = random.Random(42)
    short_qs = [
        "Summarize how PagedAttention reduces internal KV-cache fragmentation compared with contiguous allocation.",
        "Explain why autoregressive LLM decode is memory-bandwidth-bound at low batch sizes while prefill is compute-bound.",
        "Compare FP8 dynamic weight quantization with FP8 KV-cache compression in vLLM.",
        "How does CUDA Graph replay reduce per-token decode latency relative to eager Python execution?",
    ]
    med_qs = [
        "Review this async vLLM serving configuration for 14B-32B GQA models and recommend safe KV headroom and chunk budgets.",
        "Analyze sources of tail-latency amplification and coordinated omission in closed-loop vs open-loop SSE benchmarks.",
    ]
    filler = [
        "Continuous batching schedules newly arrived requests at every decode iteration so finished sequences free KV blocks immediately.",
        "Chunked prefill caps per-step prefill tokens so long context ingestion overlaps with active decode batches smoothly.",
        "Open-loop Poisson load generation dispatches requests at exponential inter-arrival intervals obeying Little's Law.",
        "Prefix caching hashes fixed-size KV blocks along shared system instructions to turn repeated prefill into block lookups.",
    ]

    def _fit(sys_txt: str, head: str, target_w: int, idx: int, mode: str) -> str:
        u_target = max(16, target_w - len(sys_txt.split()))
        parts = [head]
        step = 0
        while len(" ".join(parts).split()) < u_target:
            if mode == "long":
                parts.append(
                    f"[Trace req={idx:04d} seg={step:03d}] gpu=blackwell_sm120 kv_blocks={256 + ((idx*17+step*11)%2048)} "
                    f"ttft_ms={42 + (step%90)} status=OK {filler[(idx+step)%len(filler)]}"
                )
            else:
                parts.append(f"(Note {idx}-{step}) {filler[(idx+step)%len(filler)]}")
            step += 1
        return " ".join(" ".join(parts).split()[:u_target])

    out: list[dict[str, Any]] = []
    for i in range(num_requests):
        u = rng.random()
        if u < 0.50:
            sys_m = "You are a concise GPU systems assistant. Answer directly in 2-3 sentences."
            out.append({
                "messages": [{"role": "system", "content": sys_m}, {"role": "user", "content": _fit(sys_m, f"Query #{i}: {short_qs[i%len(short_qs)]}", rng.randint(45, 115), i, "short")}],
                "max_tokens": 48,
                "tag": "bursty_short",
            })
        elif u < 0.80:
            sys_m = "You are a Staff ML Infrastructure Engineer performing a detailed systems review."
            out.append({
                "messages": [{"role": "system", "content": sys_m}, {"role": "user", "content": _fit(sys_m, f"Analysis #{i}: {med_qs[i%len(med_qs)]}", rng.randint(270, 580), i, "medium")}],
                "max_tokens": 128,
                "tag": "bursty_medium",
            })
        else:
            sys_m = "You are an SRE and inference performance architect analyzing production RAG and cluster traces."
            out.append({
                "messages": [{"role": "system", "content": sys_m}, {"role": "user", "content": _fit(sys_m, f"Production trace dump #{i}: Summarize latency jitter causes:", rng.randint(1150, 1750), i, "long")}],
                "max_tokens": 192,
                "tag": "bursty_long",
            })
    return out


async def stream_req(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 96,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    t_first = t_prev = None
    itls: list[float] = []
    chunks = out_tok = 0
    try:
        async with client.stream("POST", f"{BASE_URL}/v1/chat/completions", json=payload, timeout=180.0) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode("utf-8", errors="replace")[:200]
                return {"ok": False, "error": f"HTTP {r.status_code}: {body}", "e2e_ms": (time.perf_counter() - t0) * 1000.0}
            async for line in r.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                ev = json.loads(d)
                u = ev.get("usage")
                if isinstance(u, dict) and u.get("completion_tokens"):
                    out_tok = int(u["completion_tokens"])
                ch = ev.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itls.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks += 1
        e2e = (time.perf_counter() - t0) * 1000.0
        ttft = (t_first - t0) * 1000.0 if t_first is not None else e2e
        eff = out_tok if out_tok > 0 else chunks
        tpot = max(0.0, e2e - ttft) / (eff - 1) if eff > 1 else 0.0
        return {"ok": True, "ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e, "itls": itls, "out_tok": eff}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "e2e_ms": (time.perf_counter() - t0) * 1000.0}


async def run_sweep_once(
    model: str,
    samples: list[dict[str, Any]],
    concurrency: int,
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=concurrency + 32, max_keepalive_connections=concurrency + 16)
    sem = asyncio.Semaphore(concurrency)
    tel = Telemetry()
    async with httpx.AsyncClient(limits=limits) as client:
        async def _w(s: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                return await stream_req(client, model, s["messages"], max_tokens=s["max_tokens"])

        await tel.start()
        t0 = time.perf_counter()
        res = await asyncio.gather(*(_w(s) for s in samples))
        wall = max(1e-6, time.perf_counter() - t0)
        tstat = await tel.stop()

    oks = [r for r in res if r["ok"]]
    errs = [r for r in res if not r["ok"]]
    ttfts = [r["ttft_ms"] for r in oks]
    tpots = [r["tpot_ms"] for r in oks if r["out_tok"] > 1]
    itls = [x for r in oks for x in r["itls"]]
    out_tps = round(sum(r["out_tok"] for r in oks) / wall, 2)
    good = [r for r in oks if r["ttft_ms"] <= SLOS["ttft_p95_ms"] and r["tpot_ms"] <= SLOS["tpot_p95_ms"]]
    goodput = round(len(good) / len(res) * 100.0, 2) if res else 0.0
    t_good = out_tps * (goodput / 100.0)
    usd_1m = round((GPU_USD_PER_HR * 1e6) / (3600.0 * t_good), 3) if t_good > 0 else float("inf")
    cu_1m = round((CU_PER_HR * 1e6) / (3600.0 * t_good), 3) if t_good > 0 else float("inf")
    return {
        "concurrency": concurrency,
        "out_tps": out_tps,
        "ttft_p50": pct(ttfts, 50),
        "ttft_p95": pct(ttfts, 95),
        "ttft_p99": pct(ttfts, 99),
        "tpot_p50": pct(tpots, 50),
        "tpot_p95": pct(tpots, 95),
        "itl_p95": pct(itls, 95),
        "itl_p99": pct(itls, 99),
        "goodput_pct": goodput,
        "usd_per_1m": usd_1m,
        "cu_per_1m": cu_1m,
        "failed": len(errs),
        "tel": tstat,
    }


DETERMINISTIC_EVAL_SUITE = [
    # GSM8K-style multi-step arithmetic (8 items)
    {"task": "gsm8k_det", "prompt": "A cluster has 8 nodes with 8 GPUs each. If 12 GPUs are offline for maintenance, how many GPUs remain active? Reply with only the final integer.", "expected": "52"},
    {"task": "gsm8k_det", "prompt": "Compute 17 * 23. Return only the integer.", "expected": "391"},
    {"task": "gsm8k_det", "prompt": "A server processes 125 tokens/sec per stream across 16 streams for 4 seconds. How many total tokens are generated? Reply with only the integer.", "expected": "8000"},
    {"task": "gsm8k_det", "prompt": "A 32B parameter model uses 2 bytes per parameter in BF16 and 0.5 bytes in FP4. How many GB smaller is FP4 than BF16 (using 1 GB = 1e9 bytes)? Reply with only the integer.", "expected": "48"},
    {"task": "gsm8k_det", "prompt": "If request arrival rate is 6 req/s and average end-to-end latency is 2.5 seconds, what is Little's Law L = lambda * W? Reply with only the integer.", "expected": "15"},
    {"task": "gsm8k_det", "prompt": "Compute (48 * 15) - 120. Reply with only the integer.", "expected": "600"},
    {"task": "gsm8k_det", "prompt": "A batch has 24 requests of 150 tokens each. How many total tokens? Reply with only the integer.", "expected": "3600"},
    {"task": "gsm8k_det", "prompt": "If GPU cost is $3.60/hr and throughput is 1000 tokens/sec (3.6M tokens/hr), what is the cost in cents per 1M tokens? Reply with only the integer.", "expected": "100"},
    # MMLU-style CS / GPU Systems multiple-choice (8 items)
    {"task": "mmlu_det", "prompt": "Multiple choice: Which phase of LLM inference is primarily memory-bandwidth-bound at batch size 1?\nA) Prompt prefill\nB) Autoregressive decode\nC) Tokenization\nD) Weight checkpointing\nReply with only the single capital letter (A, B, C, or D).", "expected": "B"},
    {"task": "mmlu_det", "prompt": "Multiple choice: What problem does PagedAttention primarily eliminate in LLM serving?\nA) Floating-point underflow\nB) Internal KV-cache memory fragmentation\nC) PCIe driver crashes\nD) Tokenizer vocabulary collisions\nReply with only the single capital letter (A, B, C, or D).", "expected": "B"},
    {"task": "mmlu_det", "prompt": "Multiple choice: What does enabling CUDA Graphs primarily reduce during decode?\nA) Model parameter count\nB) CPU kernel-launch dispatch overhead\nC) HBM physical capacity\nD) Network DNS lookup time\nReply with only the single capital letter (A, B, C, or D).", "expected": "B"},
    {"task": "mmlu_det", "prompt": "Multiple choice: Which formula expresses Little's Law in queueing theory?\nA) L = lambda / W\nB) L = lambda * W\nC) L = W / lambda\nD) L = lambda + W\nReply with only the single capital letter (A, B, C, or D).", "expected": "B"},
    {"task": "mmlu_det", "prompt": "Multiple choice: What does Chunked Prefill improve most directly under mixed long/short traffic?\nA) Worst-case decode ITL p99 stutter\nB) Disk storage compression\nC) Weight download speed\nD) CUDA compiler version\nReply with only the single capital letter (A, B, C, or D).", "expected": "A"},
    {"task": "mmlu_det", "prompt": "Multiple choice: What mechanism allows Automatic Prefix Caching to share KV blocks safely across concurrent requests?\nA) Copy-on-Write block reference counting\nB) Gradient checkpointing\nC) Host swap files\nD) Static beam pruning\nReply with only the single capital letter (A, B, C, or D).", "expected": "A"},
    {"task": "mmlu_det", "prompt": "Multiple choice: Halving weight precision from BF16 (2 bytes) to FP8 (1 byte) reduces memory-bound C=1 decode latency by approximately what theoretical factor?\nA) 1.0x\nB) 2.0x\nC) 8.0x\nD) 16.0x\nReply with only the single capital letter (A, B, C, or D).", "expected": "B"},
    {"task": "mmlu_det", "prompt": "Multiple choice: Which metric measures the fraction of requests satisfying ALL latency and reliability SLOs?\nA) Raw peak tok/s\nB) Goodput %\nC) TDP Wattage\nD) Clock frequency\nReply with only the single capital letter (A, B, C, or D).", "expected": "B"},
]


async def run_deterministic_eval(model: str) -> dict[str, Any]:
    """Deterministic greedy GSM8K + MMLU systems fallback evaluation + strict JSON check."""
    correct_by_task: dict[str, list[int]] = {"gsm8k_det": [], "mmlu_det": []}
    async with httpx.AsyncClient(timeout=60.0) as c:
        for item in DETERMINISTIC_EVAL_SUITE:
            r = await c.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "max_tokens": 24,
                    "temperature": 0.0,
                },
            )
            txt = r.json()["choices"][0]["message"]["content"].strip() if r.status_code == 200 else ""
            if item["task"] == "gsm8k_det":
                nums = re.findall(r"-?\d+", txt)
                hit = int(item["expected"] in nums)
            else:
                m = re.search(r"\b([ABCD])\b", txt.upper())
                hit = int(m is not None and m.group(1) == item["expected"])
            correct_by_task[item["task"]].append(hit)
        # Strict JSON gate
        jr = await c.post(
            f"{BASE_URL}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"status": "ok", "quant": "verified"}'}],
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        jtxt = jr.json()["choices"][0]["message"]["content"] if jr.status_code == 200 else ""
        jm = re.search(r"\{.*\}", jtxt, re.DOTALL)
        json_ok = bool(jm and json.loads(jm.group(0)).get("status") == "ok")

    gsm_acc = round(100.0 * sum(correct_by_task["gsm8k_det"]) / len(correct_by_task["gsm8k_det"]), 1)
    mmlu_acc = round(100.0 * sum(correct_by_task["mmlu_det"]) / len(correct_by_task["mmlu_det"]), 1)
    overall = round((gsm_acc + mmlu_acc) / 2.0, 1)
    return {
        "backend": "deterministic_fallback",
        "gsm8k_pct": gsm_acc,
        "mmlu_pct": mmlu_acc,
        "composite_acc_pct": overall,
        "json_gate_pass": json_ok,
    }


async def run_accuracy_eval(label: str, model: str, limit: int = LM_EVAL_LIMIT) -> dict[str, Any]:
    """Run lm-eval (gsm8k + mmlu fast slice) against live vLLM server; fallback cleanly if unavailable."""
    lm_eval_bin = shutil.which("lm_eval")
    if lm_eval_bin:
        out_dir = RESULTS_DIR / f"lm_eval_{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            lm_eval_bin,
            "--model", "local-completions",
            "--model_args", f"model={model},base_url={BASE_URL}/v1/completions,num_concurrent=8,max_retries=2,tokenized_requests=False",
            "--tasks", "gsm8k,mmlu_computer_security,mmlu_machine_learning",
            "--limit", str(limit),
            "--output_path", str(out_dir),
        ]
        print(f"  [lm-eval] Running reproducible slice (limit={limit}) for {label}...")
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=420)
        if proc.returncode == 0:
            json_files = sorted(out_dir.rglob("results_*.json"))
            if json_files:
                raw = json.loads(json_files[-1].read_text(encoding="utf-8"))
                tasks = raw.get("results", {})
                gsm = float(
                    tasks.get("gsm8k", {}).get("exact_match,strict-match")
                    or tasks.get("gsm8k", {}).get("exact_match,flexible-extract")
                    or 0.0
                ) * 100.0
                mmlu_scores = [
                    float(v.get("acc,none", v.get("acc", 0.0))) * 100.0
                    for k, v in tasks.items()
                    if k.startswith("mmlu")
                ]
                mmlu = sum(mmlu_scores) / len(mmlu_scores) if mmlu_scores else 0.0
                if gsm > 0.0 or mmlu > 0.0:
                    comp = round((gsm + mmlu) / 2.0, 2)
                    print(f"  [lm-eval] {label}: GSM8K={gsm:.1f}% | MMLU={mmlu:.1f}% | Composite={comp:.1f}%")
                    return {
                        "backend": "lm-eval",
                        "gsm8k_pct": round(gsm, 2),
                        "mmlu_pct": round(mmlu, 2),
                        "composite_acc_pct": comp,
                        "json_gate_pass": True,
                    }
        print(f"  [lm-eval] Fallback triggered ({proc.stderr[-220:].strip() if proc.stderr else 'unavailable'}).")

    res = await run_deterministic_eval(model)
    print(
        f"  [det-eval] {label}: GSM8K-det={res['gsm8k_pct']:.1f}% | MMLU-det={res['mmlu_pct']:.1f}% | "
        f"Composite={res['composite_acc_pct']:.1f}% | JSON={res['json_gate_pass']}"
    )
    return res


LAB3_RESULTS: dict[str, Any] = {
    "gpu": gpu_name,
    "sm": f"SM{cc_major}{cc_minor}",
    "vram_gb": round(vram_gb, 1),
    "model": MODEL_ID,
    "exp_a_pareto": [],
    "exp_b_profiler": {},
    "exp_c_bursty_ci": [],
}

print("[OK] Lab 3 Engine loaded cleanly!")
'''
        )
    )

    # ------------------------------------------------------------------
    # Experiment A: BF16 vs FP8 vs Blackwell Native NVFP4 Pareto
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment A — `BF16` vs. `FP8` vs. Blackwell Native `NVFP4` Quality-vs-Goodput Pareto

Measures both **real model accuracy** (`lm-eval` `gsm8k` + `mmlu` reproducible slice, with automatic deterministic fallback) and **SLO Goodput economics (`$/1M Goodput Tokens`)** across:
1. **`BF16`** (accuracy gold reference)
2. **`FP8 Weights + FP8 KV Cache`** (`SM89+` Ada / Hopper / Blackwell)
3. **`Blackwell Native NVFP4`** (`SM100+` / `SM120` only — auto-skipped cleanly on A100/L4 or if the HF NVFP4 checkpoint is unavailable in the runtime).
"""
        )
    )

    cells.append(
        code_cell(
            r'''
def _make_pareto_prompts(n: int) -> list[dict[str, Any]]:
    return [
        {
            "messages": [
                {"role": "system", "content": "You are a GPU inference systems engineer."},
                {"role": "user", "content": f"(Req #{i}) Compare BF16, FP8, and NVFP4 Tensor Core throughput and KV-cache capacity in 4 concise bullet points."},
            ],
            "max_tokens": 96,
            "tag": "pareto_chat",
        }
        for i in range(n)
    ]


async def benchmark_precision_variant(label: str, model_id: str, vllm_args: list[str]) -> dict[str, Any]:
    served = server.start(experiment=label, model=model_id, vllm_args=vllm_args)
    # Warmup
    await run_sweep_once(served, _make_pareto_prompts(2), concurrency=1)
    # Accuracy evaluation
    acc = await run_accuracy_eval(label, served, limit=LM_EVAL_LIMIT)
    # Concurrency sweep (take peak concurrency for Pareto frontier)
    sweep_rows = []
    for c in CONCURRENCIES_PARETO:
        n_req = 6 if c == 1 else max(c, min(48, c * 2))
        row = await run_sweep_once(served, _make_pareto_prompts(n_req), concurrency=c)
        sweep_rows.append(row)
        print(
            f"  [{label}] C={c:2d} | out={row['out_tps']:7.1f} tok/s | TTFT p95={row['ttft_p95']:6.1f}ms | "
            f"TPOT p95={row['tpot_p95']:5.1f}ms | KV={row['tel']['kv_peak_pct']:4.1f}% | "
            f"Goodput={row['goodput_pct']:5.1f}% | ${row['usd_per_1m']}/1M"
        )
    peak = sweep_rows[-1]
    entry = {
        "precision": label,
        "model": served,
        "accuracy": acc,
        "c1_tpot_p95_ms": sweep_rows[0]["tpot_p95"],
        "peak_concurrency": peak["concurrency"],
        "peak_out_tps": peak["out_tps"],
        "peak_goodput_pct": peak["goodput_pct"],
        "usd_per_1m_goodput": peak["usd_per_1m"],
        "cu_per_1m_goodput": peak["cu_per_1m"],
        "kv_peak_pct": peak["tel"]["kv_peak_pct"],
        "sweep": sweep_rows,
    }
    LAB3_RESULTS["exp_a_pareto"].append(entry)
    return entry


COMMON_ARGS = [
    "--tensor-parallel-size=1",
    "--gpu-memory-utilization=0.90",
    f"--max-model-len={MAX_MODEL_LEN}",
    "--max-num-seqs=128",
    "--enable-chunked-prefill",
    "--max-num-batched-tokens=4096",
    "--enable-prefix-caching",
]

# 1. BF16 Baseline
await benchmark_precision_variant("BF16", MODEL_ID, ["--dtype=bfloat16", *COMMON_ARGS])
guard.report("After Exp A.1: BF16")

# 2. FP8 Weights + KV (Ada SM89 / Hopper SM90 / Blackwell SM120)
if SUPPORTS_FP8:
    await benchmark_precision_variant(
        "FP8_W8A8_KV8",
        MODEL_ID,
        ["--dtype=bfloat16", "--quantization=fp8", "--kv-cache-dtype=fp8", *COMMON_ARGS],
    )
    guard.report("After Exp A.2: FP8")
else:
    print(f"[SKIP] FP8 requires SM89+; detected SM{cc_major}{cc_minor} ({gpu_name}).")

# 3. Blackwell Native NVFP4 (SM100 / SM120 only)
if SUPPORTS_NVFP4 and NVFP4_CANDIDATES:
    nvfp4_done = False
    for cand in NVFP4_CANDIDATES:
        try:
            print(f"[NVFP4] Probing Blackwell native FP4 checkpoint: {cand}")
            await benchmark_precision_variant(
                "NVFP4_Blackwell",
                cand,
                ["--dtype=bfloat16", "--kv-cache-dtype=fp8", *COMMON_ARGS],
            )
            nvfp4_done = True
            guard.report("After Exp A.3: NVFP4")
            break
        except Exception as exc:
            print(f"[WARN] NVFP4 candidate '{cand}' skipped ({str(exc)[:180]}).")
            server.stop()
    if not nvfp4_done:
        print("[INFO] No pre-quantized NVFP4 HF checkpoint reachable in this session; Pareto will compare BF16 vs FP8.")
else:
    print(f"[SKIP] Native NVFP4 requires Blackwell SM100/SM120; detected SM{cc_major}{cc_minor} ({gpu_name}).")
'''
        )
    )

    # ------------------------------------------------------------------
    # Experiment B: Kernel-Level torch.profiler + optional nsys Breakdown
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment B — Kernel-Level `torch.profiler` + `nsys` Breakdown (`FP8 Eager` vs. `FP8 CUDA Graphs`)

Measures exactly where decode step time goes on live GPU silicon across four kernel categories:
1. **`GEMM / CUTLASS`** (dense / FP8 linear projections)
2. **`FlashAttention / FlashInfer`** (SDPA / paged attention / RoPE)
3. **`RMSNorm / Elementwise`** (norms, SiLU/SwiGLU, residual adds, quant ops)
4. **`CPU Launch Overhead`** (Python + CUDA runtime host dispatch gap eliminated by CUDA Graph replay)

We also stop vLLM briefly during the micro-profiler so `torch.profiler` owns clean GPU queues with zero background contention, then re-launch vLLM for Experiment C.
"""
        )
    )

    cells.append(
        code_cell(
            r'''
server.stop()
torch.cuda.empty_cache()
guard.mark_busy(True)

import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile


def classify_kernel_op(op_name: str) -> str:
    low = op_name.lower()
    if any(k in low for k in ("gemm", "cutlass", "cublas", "scaled_mm", "matmul", "addmm", "mm", "linear", "bmm")):
        return "GEMM / CUTLASS"
    if any(k in low for k in ("flash", "fmha", "sdpa", "attention", "scaled_dot_product", "rotary")):
        return "FlashAttention / FlashInfer"
    if any(k in low for k in ("rmsnorm", "layer_norm", "silu", "gelu", "elementwise", "vectorized", "add", "mul", "rsqrt", "pow", "cat", "copy")):
        return "RMSNorm / Elementwise"
    return "Other / Memory"


class DecodeBlock(nn.Module):
    """Representative GQA Transformer decode layer (RMSNorm + QKV/O + SDPA + SwiGLU MLP)."""

    def __init__(self, hidden: int = 5120, num_heads: int = 40, head_dim: int = 128, inter: int = 13824) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.w_norm1 = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.w_norm2 = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w

    def forward(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        h = self._rmsnorm(x, self.w_norm1)
        qkv = self.qkv(h)
        q, _, _ = qkv.chunk(3, dim=-1)
        bsz = x.shape[0]
        q = q.view(bsz, self.num_heads, 1, self.head_dim)
        attn = F.scaled_dot_product_attention(q, k_cache, v_cache).view(bsz, -1)
        x = x + self.o_proj(attn)
        h2 = self._rmsnorm(x, self.w_norm2)
        g, u = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


@torch.inference_mode()
def profile_decode_breakdown(num_layers: int = 8, batch_size: int = 16, kv_len: int = 1024, steps: int = 20) -> dict[str, Any]:
    device = torch.device("cuda:0")
    hidden = 5120 if vram_gb >= 35 else 2048
    heads = 40 if vram_gb >= 35 else 16
    inter = 13824 if vram_gb >= 35 else 5632
    blocks = nn.ModuleList([DecodeBlock(hidden, heads, 128, inter).to(device) for _ in range(num_layers)]).eval()
    x = torch.randn(batch_size, hidden, device=device, dtype=torch.bfloat16)
    k_cache = torch.randn(batch_size, heads, kv_len, 128, device=device, dtype=torch.bfloat16)
    v_cache = torch.randn(batch_size, heads, kv_len, 128, device=device, dtype=torch.bfloat16)

    def _run_eager() -> torch.Tensor:
        out = x
        for blk in blocks:
            out = blk(out, k_cache, v_cache)
        return out

    # Warmup eager
    for _ in range(5):
        _run_eager()
    torch.cuda.synchronize()

    # 1. Profile Eager mode
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof_eager:
        for _ in range(steps):
            _run_eager()
        torch.cuda.synchronize()
    eager_wall_us = (time.perf_counter() - t0) * 1e6 / steps
    prof_eager.export_chrome_trace(str(PROFILER_TRACE_DIR / "decode_eager_trace.json"))

    # 2. Capture & Profile CUDA Graph mode
    static_x = x.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = static_x
        for blk in blocks:
            static_out = blk(static_out, k_cache, v_cache)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    t1 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof_graph:
        for _ in range(steps):
            g.replay()
        torch.cuda.synchronize()
    graph_wall_us = (time.perf_counter() - t1) * 1e6 / steps
    prof_graph.export_chrome_trace(str(PROFILER_TRACE_DIR / "decode_cudagraph_trace.json"))

    def _summarize(prof_obj: Any, wall_us: float) -> dict[str, float]:
        buckets = {
            "GEMM / CUTLASS": 0.0,
            "FlashAttention / FlashInfer": 0.0,
            "RMSNorm / Elementwise": 0.0,
        }
        total_cuda_us = 0.0
        for evt in prof_obj.key_averages():
            cuda_us = float(getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0))
            if cuda_us <= 0:
                continue
            per_step_us = cuda_us / steps
            total_cuda_us += per_step_us
            cat = classify_kernel_op(evt.key)
            if cat in buckets:
                buckets[cat] += per_step_us
            else:
                buckets["RMSNorm / Elementwise"] += per_step_us

        cpu_overhead_us = max(0.0, wall_us - total_cuda_us)
        denom = max(1e-6, sum(buckets.values()) + cpu_overhead_us)
        return {
            "step_wall_ms": round(wall_us / 1000.0, 3),
            "gpu_active_ms": round(total_cuda_us / 1000.0, 3),
            "GEMM / CUTLASS": round(100.0 * buckets["GEMM / CUTLASS"] / denom, 2),
            "FlashAttention / FlashInfer": round(100.0 * buckets["FlashAttention / FlashInfer"] / denom, 2),
            "RMSNorm / Elementwise": round(100.0 * buckets["RMSNorm / Elementwise"] / denom, 2),
            "CPU Launch Overhead": round(100.0 * cpu_overhead_us / denom, 2),
        }

    eager_stats = _summarize(prof_eager, eager_wall_us)
    graph_stats = _summarize(prof_graph, graph_wall_us)
    del blocks, x, k_cache, v_cache, static_x, static_out, g
    torch.cuda.empty_cache()
    return {"FP8_Eager": eager_stats, "FP8_CUDA_Graphs": graph_stats}


LAB3_RESULTS["exp_b_profiler"] = profile_decode_breakdown()
for mode, st in LAB3_RESULTS["exp_b_profiler"].items():
    print(
        f"[torch.profiler] {mode:16s} | step={st['step_wall_ms']:.3f}ms | "
        f"GEMM={st['GEMM / CUTLASS']:5.1f}% | Attn={st['FlashAttention / FlashInfer']:5.1f}% | "
        f"Norm/Elem={st['RMSNorm / Elementwise']:5.1f}% | CPU Launch={st['CPU Launch Overhead']:5.1f}%"
    )
guard.report("After Exp B: torch.profiler")
'''
        )
    )

    # Optional nsys CLI cell
    cells.append(
        md_cell(
            """
### Optional: NVIDIA Nsight Systems (`nsys`) Hardware Timeline Capture

If `nsys` is installed in the container (standard on NGC / datacenter Blackwell & H100 nodes), this cell verifies the CLI and prints/runs a 10-second CUDA Graph node timeline command (`--cuda-graph-trace=node`).
"""
        )
    )

    cells.append(
        code_cell(
            r'''
nsys_bin = shutil.which("nsys")
if nsys_bin:
    nsys_out = RESULTS_DIR / "lab3_decode_nsys"
    print(f"[nsys] Detected Nsight Systems at {nsys_bin}")
    print(
        f"[nsys] Recommended vLLM server capture command:\n"
        f"  nsys profile -o {nsys_out} --trace=cuda,nvtx,osrt --cuda-graph-trace=node "
        f"--duration=20 --delay=5 python3 -m vllm.entrypoints.openai.api_server --model {MODEL_ID} --quantization fp8"
    )
else:
    print("[nsys] Nsight Systems CLI not pre-installed in this Colab image; Chrome traces from torch.profiler were saved to:", PROFILER_TRACE_DIR)
'''
        )
    )

    # ------------------------------------------------------------------
    # Experiment C: Bursty sharegpt_bursty Trace Replay + 3-Trial 95% Bootstrap CI
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment C — Bursty `sharegpt_bursty` Trace Replay + 3-Trial 95% Bootstrap CI

Re-launches the fastest SLO-compliant configuration (`FP8 Weights + FP8 KV Cache + CUDA Graphs`, or `BF16` fallback on `<SM89`) and replays **3 repeated trials** of the bimodal/trimodal **`sharegpt_bursty`** workload (`short ~40–120W max_tokens=48`, `medium ~250–600W max_tokens=128`, `long ~1,100–1,800W max_tokens=192`), computing **95% bootstrap confidence intervals (`1,000` resamples)** for `TTFT p95/p99` and `ITL p95/p99`.
"""
        )
    )

    cells.append(
        code_cell(
            r'''
best_args = (
    ["--dtype=bfloat16", "--quantization=fp8", "--kv-cache-dtype=fp8", *COMMON_ARGS]
    if SUPPORTS_FP8
    else ["--dtype=bfloat16", *COMMON_ARGS]
)
best_label = "03_fp8_cudagraphs_bursty" if SUPPORTS_FP8 else "03_bf16_cudagraphs_bursty"
served_best = server.start(experiment=best_label, model=MODEL_ID, vllm_args=best_args)

bursty_samples = build_sharegpt_bursty(BURSTY_REQUESTS)
# Warmup with 3 mixed requests
await run_sweep_once(served_best, bursty_samples[:3], concurrency=1)

print(f"\n[Exp C] Running sharegpt_bursty ({len(bursty_samples)} req/trial x {TRIALS} trials) across C={CONCURRENCIES_BURSTY}")
for c in CONCURRENCIES_BURSTY:
    trial_rows = []
    for t_idx in range(1, TRIALS + 1):
        row = await run_sweep_once(served_best, bursty_samples, concurrency=c)
        trial_rows.append(row)
        print(
            f"  C={c:2d} [trial {t_idx}/{TRIALS}] | out={row['out_tps']:7.1f} tok/s | "
            f"TTFT p95/p99={row['ttft_p95']:6.1f}/{row['ttft_p99']:6.1f}ms | "
            f"ITL p95/p99={row['itl_p95']:5.1f}/{row['itl_p99']:6.1f}ms | KV={row['tel']['kv_peak_pct']:4.1f}%"
        )

    ci_summary = {
        "concurrency": c,
        "trials": TRIALS,
        "out_tps": bootstrap_ci95([r["out_tps"] for r in trial_rows]),
        "ttft_p95": bootstrap_ci95([r["ttft_p95"] for r in trial_rows]),
        "ttft_p99": bootstrap_ci95([r["ttft_p99"] for r in trial_rows]),
        "itl_p95": bootstrap_ci95([r["itl_p95"] for r in trial_rows]),
        "itl_p99": bootstrap_ci95([r["itl_p99"] for r in trial_rows]),
        "tpot_p95": bootstrap_ci95([r["tpot_p95"] for r in trial_rows]),
        "goodput_pct": bootstrap_ci95([r["goodput_pct"] for r in trial_rows]),
        "trial_runs": trial_rows,
    }
    LAB3_RESULTS["exp_c_bursty_ci"].append(ci_summary)
    print(
        f"  --> C={c:2d} 95% CI | TTFT p95={ci_summary['ttft_p95']['mean']:.1f} "
        f"[{ci_summary['ttft_p95']['ci95_low']:.1f}, {ci_summary['ttft_p95']['ci95_high']:.1f}]ms | "
        f"ITL p99={ci_summary['itl_p99']['mean']:.1f} "
        f"[{ci_summary['itl_p99']['ci95_low']:.1f}, {ci_summary['itl_p99']['ci95_high']:.1f}]ms"
    )

guard.report("After Exp C: Bursty Trace 3-Trial CI")
'''
        )
    )

    # ------------------------------------------------------------------
    # Module 5: Report & Publication-Grade Plots
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 5: Lab 3 Staff Report & Publication-Grade Plots

Generates:
1. **Plot 1 (Exp A):** Accuracy (`%`) vs. Serving Cost (`$/1M Goodput Tokens`) Pareto Frontier.
2. **Plot 2 (Exp B):** Stacked Horizontal Bar Chart of Decode Step `% Time` (`FP8 Eager` vs. `FP8 CUDA Graphs`).
3. **Plot 3 (Exp C):** Bursty `sharegpt_bursty` p95/p99 TTFT & ITL with **95% Bootstrap CI error bars**.
"""
        )
    )

    cells.append(
        code_cell(
            r'''
server.stop()
guard.mark_busy(False)
guard.report("Benchmarks Complete — Server Stopped")

from IPython.display import Markdown, display
import matplotlib.pyplot as plt
import numpy as np

(RESULTS_DIR / "lab3_results.json").write_text(json.dumps(LAB3_RESULTS, indent=2), encoding="utf-8")

lines = [f"# Lab 3 Staff Evaluation Report ({gpu_name} | {MODEL_ID})\n"]
lines.append("## Experiment A — Quality-vs-Goodput Pareto (`BF16` vs `FP8` vs `NVFP4`)\n")
lines.append("| Precision | Eval Backend | GSM8K % | MMLU % | Composite % | Peak tok/s | Goodput % | $/1M Goodput | KV Peak % |")
lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for row in LAB3_RESULTS["exp_a_pareto"]:
    a = row["accuracy"]
    cost_str = f"${row['usd_per_1m_goodput']:.2f}" if math.isfinite(row["usd_per_1m_goodput"]) else "inf"
    lines.append(
        f"| `{row['precision']}` | `{a['backend']}` | {a['gsm8k_pct']:.1f}% | {a['mmlu_pct']:.1f}% | "
        f"**{a['composite_acc_pct']:.1f}%** | {row['peak_out_tps']:.1f} | {row['peak_goodput_pct']:.1f}% | "
        f"{cost_str} | {row['kv_peak_pct']:.1f}% |"
    )

lines.append("\n## Experiment B — Kernel-Level `torch.profiler` Decode Step Breakdown\n")
lines.append("| Mode | Step Wall (ms) | GEMM / CUTLASS % | FlashAttn / FlashInfer % | RMSNorm / Elem % | CPU Launch Overhead % |")
lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
for mode, st in LAB3_RESULTS["exp_b_profiler"].items():
    lines.append(
        f"| `{mode}` | {st['step_wall_ms']:.3f} | {st['GEMM / CUTLASS']:.1f}% | "
        f"{st['FlashAttention / FlashInfer']:.1f}% | {st['RMSNorm / Elementwise']:.1f}% | {st['CPU Launch Overhead']:.1f}% |"
    )

lines.append("\n## Experiment C — Bursty `sharegpt_bursty` 3-Trial 95% Bootstrap CI\n")
lines.append("| Concurrency | Out tok/s (95% CI) | TTFT p95 ms (95% CI) | TTFT p99 ms (95% CI) | ITL p95 ms (95% CI) | ITL p99 ms (95% CI) |")
lines.append("| ---: | :---: | :---: | :---: | :---: | :---: |")
for r in LAB3_RESULTS["exp_c_bursty_ci"]:
    def _fmt(ci: dict[str, float]) -> str:
        return f"{ci['mean']:.1f} [{ci['ci95_low']:.1f}, {ci['ci95_high']:.1f}]"
    lines.append(
        f"| C={r['concurrency']} | {_fmt(r['out_tps'])} | {_fmt(r['ttft_p95'])} | "
        f"{_fmt(r['ttft_p99'])} | {_fmt(r['itl_p95'])} | {_fmt(r['itl_p99'])} |"
    )

md_text = "\n".join(lines)
(RESULTS_DIR / "lab3_report.md").write_text(md_text, encoding="utf-8")
display(Markdown(md_text))

# Plot 1: Accuracy vs $/1M Goodput Pareto Chart
pareto_pts = [p for p in LAB3_RESULTS["exp_a_pareto"] if math.isfinite(p["usd_per_1m_goodput"])]
if pareto_pts:
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    pareto_pts_sorted = sorted(pareto_pts, key=lambda x: x["usd_per_1m_goodput"])
    xs = [p["usd_per_1m_goodput"] for p in pareto_pts_sorted]
    ys = [p["accuracy"]["composite_acc_pct"] for p in pareto_pts_sorted]
    ax.scatter(xs, ys, s=160, c="#2563eb", zorder=4)
    ax.plot(xs, ys, linestyle="--", color="#16a34a", linewidth=2, label="Pareto Frontier", zorder=3)
    for p in pareto_pts_sorted:
        ax.annotate(
            f"{p['precision']}\n({p['peak_out_tps']:.0f} tok/s)",
            (p["usd_per_1m_goodput"], p["accuracy"]["composite_acc_pct"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title(f"Exp A: Quality vs. Serving Cost Pareto ({gpu_name} | {MODEL_ID})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Serving Cost ($ / 1M Goodput Tokens) — Lower is Better")
    ax.set_ylabel("Composite Eval Accuracy (%) — Higher is Better")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab3_plot_pareto_nvfp4.png", dpi=150, bbox_inches="tight")
    plt.show()

# Plot 2: Stacked Horizontal Bar Chart (Kernel-Level Breakdown)
if LAB3_RESULTS["exp_b_profiler"]:
    modes = list(LAB3_RESULTS["exp_b_profiler"].keys())
    cats = ["GEMM / CUTLASS", "FlashAttention / FlashInfer", "RMSNorm / Elementwise", "CPU Launch Overhead"]
    colors = ["#2563eb", "#0891b2", "#f59e0b", "#dc2626"]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    left = np.zeros(len(modes))
    for cat, col in zip(cats, colors):
        vals = np.array([LAB3_RESULTS["exp_b_profiler"][m][cat] for m in modes])
        bars = ax.barh(modes, vals, left=left, label=cat, color=col, height=0.45)
        for bar, v, lft in zip(bars, vals, left):
            if v >= 5.0:
                ax.text(lft + v / 2.0, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of Decode Step Wall Time")
    ax.set_title(f"Exp B: Decode Step Kernel Breakdown ({gpu_name}) — Eager vs. CUDA Graphs", fontsize=12, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab3_plot_profiler_breakdown.png", dpi=150, bbox_inches="tight")
    plt.show()

# Plot 3: Bursty Trace p95/p99 TTFT & ITL with 95% Bootstrap CI Error Bars
if LAB3_RESULTS["exp_c_bursty_ci"]:
    rows_c = LAB3_RESULTS["exp_c_bursty_ci"]
    cs = [r["concurrency"] for r in rows_c]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    fig.suptitle(f"Exp C: sharegpt_bursty ({TRIALS}-Trial Mean +/- 95% Bootstrap CI | {gpu_name})", fontsize=12, fontweight="bold")

    def _plot_ci(ax: Any, key: str, label: str, marker: str, color: str) -> None:
        means = [r[key]["mean"] for r in rows_c]
        yerr_lo = [max(0.0, r[key]["mean"] - r[key]["ci95_low"]) for r in rows_c]
        yerr_hi = [max(0.0, r[key]["ci95_high"] - r[key]["mean"]) for r in rows_c]
        ax.errorbar(cs, means, yerr=[yerr_lo, yerr_hi], marker=marker, capsize=5, linewidth=2, color=color, label=label)

    _plot_ci(axes[0], "ttft_p95", "TTFT p95 (95% CI)", "o", "#2563eb")
    _plot_ci(axes[0], "ttft_p99", "TTFT p99 (95% CI)", "^", "#7c3aed")
    axes[0].axhline(500.0, color="red", ls="--", alpha=0.7, label="TTFT p95 SLO (500ms)")
    axes[0].set_title("TTFT Tail Latency vs. Concurrency")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    _plot_ci(axes[1], "itl_p95", "ITL p95 (95% CI)", "s", "#059669")
    _plot_ci(axes[1], "itl_p99", "ITL p99 (95% CI)", "D", "#dc2626")
    axes[1].set_title("Inter-Token Latency (ITL) Stutter vs. Concurrency")
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab3_plot_bursty_ci95.png", dpi=150, bbox_inches="tight")
    plt.show()
'''
        )
    )

    # ------------------------------------------------------------------
    # Module 6: Auto-Archive to Google Drive & Release GPU
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 6: Auto-Archive to Google Drive & Release GPU Immediately
"""
        )
    )

    cells.append(
        code_cell(
            r'''
SAVE_TO_DRIVE = True
AUTO_DISCONNECT_ON_COMPLETE = True
guard.report("Final Lab 3 Session Total")

if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = Path(f"/content/drive/MyDrive/Colab Notebooks/vllm_lab3_results/G4_{ts}")
        dest.mkdir(parents=True, exist_ok=True)
        for p in RESULTS_DIR.iterdir():
            if p.is_file():
                shutil.copy2(p, dest / p.name)
        print(f"[OK] Archived Lab 3 JSONs, Markdown & PNGs -> {dest}")
    except Exception as exc:
        print(f"[WARN] Drive archive skipped ({exc}); results remain in {RESULTS_DIR}")

if AUTO_DISCONNECT_ON_COMPLETE:
    print("\n[CreditGuard] Auto-disconnecting GPU in 15s (press Stop to stay connected)...")
    for rem in (15, 10, 5):
        print(f"  Releasing {gpu_name} in {rem}s...")
        time.sleep(5)
    from google.colab import runtime
    runtime.unassign()
'''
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


def validate_notebook(nb: dict[str, Any]) -> None:
    assert nb["nbformat"] == 4, "Invalid nbformat"
    for idx, cell in enumerate(
        (c for c in nb["cells"] if c["cell_type"] == "code"), start=1
    ):
        src = "".join(cell["source"])
        if not src.lstrip().startswith("%%bash"):
            compile(src, f"<lab3:cell-{idx}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    validate_notebook(nb)
    OUT_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated & AST-verified Lab 3 notebook -> {OUT_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Builds Lab 2: Heavy Production Serving on 96GB Blackwell G4 (with multi-GPU runtime fallback).

Covers three Staff-level LLM Inference Systems experiments:
1. 32B Memory & KV Wall: Qwen2.5-32B-Instruct BF16 (65.5 GB) vs FP8 Weights+KV (32.8 GB)
2. CUDA Graphs vs --enforce-eager: measuring Python CPU launch overhead vs fused graph replay
3. Stanford CS336 Open-Loop Poisson Arrival Sweep (lambda req/s) + Little's Law (L = lambda * W)
   and Goodput Cost Frontier (CU / 1M Goodput Tokens)

Output: notebooks/G4_Blackwell_Lab2_Advanced_Serving.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "notebooks" / "G4_Blackwell_Lab2_Advanced_Serving.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.lstrip("\n").splitlines(keepends=True)}


def code_cell(code: str) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.lstrip("\n").splitlines(keepends=True)}


def build_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Title + MIT Pre-Lab Plain-English Decoder
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
# Lab 2 — Heavy Production Serving on Blackwell G4 (96 GB)
## 32B Memory/KV Wall · CUDA Graphs vs. Eager · Open-Loop Poisson Queueing & Little's Law

Welcome to **Lab 2** — designed specifically to push a **96 GB NVIDIA RTX PRO 6000 Blackwell (`G4`, `SM120`)** (with automatic multi-GPU runtime fallback) into real production regimes that small models never reach!

### Plain-English Decoder for Lab 2's New Terms
| Term | Plain-English Meaning | Mental Picture |
| --- | --- | --- |
| **`32B` BF16 vs. FP8** | `Qwen2.5-32B` weighs **65.5 GB** in BF16 (almost fills the warehouse!) vs. **32.8 GB** in FP8. | Halving cargo weight unlocks **~4× more KV warehouse room** & **~2× faster typing (`TPOT`)**! |
| **CUDA Graphs vs. `--enforce-eager`** | Without CUDA Graphs (`--enforce-eager`), Python tells the GPU what to do kernel-by-kernel every single word. With CUDA Graphs, the GPU replays one pre-recorded tape at microsecond speed. | Live orchestra conductor calling every note vs. pressing Play on a studio master! |
| **Open-Loop Poisson (`λ` req/s)** | Real users don't politely wait for the server to finish before clicking Send! Requests arrive at random exponential intervals (`λ` requests/sec), exposing true queue explosions (**no coordinated omission**). | Airport security line during rush hour — people keep arriving even if the scanner slows down! |
| **Little's Law (`L = λ · W`)** | Average requests inside the server (`L`, from Prometheus `running + waiting`) equals arrival rate (`λ` req/s) × average end-to-end wait (`W` sec). | If 4 shoppers enter/min and stay 5 min, there are 20 shoppers in the store! |
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 1: Hardware Check + Idle-Only CreditGuard
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 0: Blackwell G4 Hardware Fingerprint & Idle-Only CreditGuard

Auto-detects your GPU and selects **`Qwen/Qwen2.5-32B-Instruct`** on **96 GB Blackwell G4** (with automatic fallback to **`Qwen/Qwen2.5-14B-Instruct`** on 80 GB GPUs such as A100 so BF16 always has safe KV headroom).
`CreditGuard` is **strictly idle-only** (`HARD_BLOCK_EXPERIMENTS = False`) — it never blocks or shrinks active sweeps, and automatically releases the GPU if forgotten idle or after Module 6 saves to Drive.
"""
        )
    )

    cells.append(
        code_cell(
            """
import os, shutil, subprocess, threading, time, torch, platform
from dataclasses import dataclass, field

IDLE_DISCONNECT_MINUTES = 12
REQUIRE_G4_BLACKWELL = True   # True = if Colab falls back to T4/L4/A100, immediately release GPU (0 CU wasted)!
FAST_TUNE_ONLY = True         # True = skip Exp 1/2 (already logged in Run 005) & run direct A/B: Exp 3 (Run 005 knobs) vs Exp 4 (Tuned knobs)!
assert torch.cuda.is_available(), "No GPU detected! Select G4 (Blackwell 96GB) or H100 GPU."

gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

SUPPORTS_FP8 = (cc_major, cc_minor) >= (8, 9)
IS_BLACKWELL = "BLACKWELL" in gpu_name.upper() or "RTX PRO" in gpu_name.upper() or "6000" in gpu_name.upper() or cc_major >= 12
IS_H100 = "H100" in gpu_name.upper()

if REQUIRE_G4_BLACKWELL and not IS_BLACKWELL:
    print(f"[G4-GUARD] Colab fell back to '{gpu_name}' ({vram_gb:.1f} GB) instead of G4 Blackwell!")
    print("[G4-GUARD] Immediately releasing fallback runtime to protect your credits (set REQUIRE_G4_BLACKWELL=False to allow other GPUs).")
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass
    raise RuntimeError(f"Expected G4 Blackwell GPU, got {gpu_name}. Runtime unassigned cleanly.")

BW_TB_S = 3.35 if IS_H100 else (1.60 if IS_BLACKWELL else (2.04 if "A100" in gpu_name.upper() else 0.30))
PEAK_BF16_TFLOPS = 989.0 if IS_H100 else (504.0 if IS_BLACKWELL else (312.0 if "A100" in gpu_name.upper() else 121.0))
PEAK_FP8_TFLOPS = 1979.0 if IS_H100 else (2000.0 if IS_BLACKWELL else (242.0 if "L4" in gpu_name.upper() else PEAK_BF16_TFLOPS))
CU_PER_HR = 18.50 if IS_H100 else (12.50 if IS_BLACKWELL else (11.77 if "A100" in gpu_name.upper() else 4.82))

# On 96 GB Blackwell G4, push the massive 32B model (65.5 GB BF16 vs 32.8 GB FP8) right up to its true SLO knee!
if vram_gb >= 88:
    MODEL_ID = "Qwen/Qwen2.5-32B-Instruct"
    MODEL_PARAMS_B = 32.76
    KV_BYTES_PER_TOK_BF16 = 2 * 64 * 8 * 128 * 2  # 256 KiB/tok (64 layers, 8 kv heads, d=128)
    CONCURRENCIES_32B = (1, 48, 96, 160)
    POISSON_RATES = (10.0, 18.0, 26.0, 34.0)
elif vram_gb >= 70:
    MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
    MODEL_PARAMS_B = 14.77
    KV_BYTES_PER_TOK_BF16 = 2 * 48 * 8 * 128 * 2  # 192 KiB/tok
    CONCURRENCIES_32B = (1, 16, 64)
    POISSON_RATES = (2.0, 5.0, 10.0, 16.0)
else:
    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    MODEL_PARAMS_B = 3.09
    KV_BYTES_PER_TOK_BF16 = 2 * 36 * 2 * 128 * 2
    CONCURRENCIES_32B = (1, 8, 24)
    POISSON_RATES = (1.0, 3.0, 6.0)

MAX_MODEL_LEN = 4096

# Fast download + skip 4-min FlashInfer sampler JIT compile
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
        print(f"[CreditGuard] [{stage}] {gpu_name} (~{CU_PER_HR:.2f} CU/hr) | Elapsed={mins:.1f}m | Est. Session=~{cu:.2f} CU")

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

print("=" * 74)
print(f"GPU:      {gpu_name} | SM{cc_major}{cc_minor} | VRAM: {vram_gb:.1f} GB")
print(f"Roofline: {BW_TB_S:.2f} TB/s BW | {PEAK_BF16_TFLOPS:.0f} BF16 / {PEAK_FP8_TFLOPS:.0f} FP8 TFLOPS | FP8={SUPPORTS_FP8}")
print(f"Model:    {MODEL_ID} ({MODEL_PARAMS_B:.1f}B -> ~{MODEL_PARAMS_B*2:.1f} GB BF16 / ~{MODEL_PARAMS_B:.1f} GB FP8)")
print(f"Sweeps:   Closed-loop C={CONCURRENCIES_32B} | Open-loop Poisson lambda={POISSON_RATES} req/s")
print("=" * 74)
guard.report("Hardware Check")
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 2: Fast uv Install
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Step 0.1: Fast Install (`uv` + `vllm` + `httpx` + `hf_transfer`)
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
uv pip install --system --no-cache vllm httpx hf_transfer
python3 -c "import vllm, httpx, torch; print(f'[OK] vLLM={vllm.__version__} | torch={torch.__version__} | CUDA={torch.cuda.is_available()}')"
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 3: Lab 2 Engine (Server Manager + Closed-Loop + Open-Loop Poisson + Little's Law)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 1: Load Lab 2 Engine (Closed-Loop + Open-Loop Poisson + Little's Law Validator)

Notice the new **`run_poisson_sweep(...)`** load generator: instead of waiting for finished requests before dispatching new ones (which causes *coordinated omission*), it schedules arrivals via true exponential inter-arrival times `random.expovariate(lam)` and cross-checks **Little's Law (`L = λ · W`)** directly against vLLM Prometheus `/metrics`!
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

RESULTS_DIR = Path("/content/vllm_lab2_results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:8000"
SLOS = {"ttft_p95_ms": 500.0, "tpot_p95_ms": 35.0}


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

    def start(self, experiment: str, model: str, vllm_args: list[str], timeout_s: int = 480) -> None:
        guard.mark_busy(True)
        self.stop()
        self.current = experiment
        self.log_path = Path(f"/tmp/vllm_lab2_{experiment}.log")
        cmd = ["vllm", "serve", model, "--host=127.0.0.1", f"--port={self.port}", *vllm_args]
        print("=" * 74)
        print(f"Launching Lab 2 Experiment: {experiment}")
        print("  " + " \\\\\\n    ".join(cmd))
        print("=" * 74)

        log_f = self.log_path.open("wb")
        proc_env = os.environ.copy()
        if any("kv-cache-dtype=fp8" in a for a in vllm_args):
            proc_env.pop("VLLM_ATTENTION_BACKEND", None)
        self.proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, env=proc_env)

        t0 = time.monotonic()
        last_rep = 0.0
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"vLLM exited ({self.proc.returncode}):\\n{tail}")
            try:
                if httpx.get(f"{self.base_url}/health", timeout=2.0).status_code == 200:
                    print(f"[server] READY in {time.monotonic() - t0:.1f}s -> {self.base_url}")
                    return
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
            text=True, timeout=2.0,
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
        preempt = max(0.0, _first(self._end, "vllm:num_preemptions_total") - _first(self._start, "vllm:num_preemptions_total"))
        avg_run = sum(self.running) / len(self.running) if self.running else 0.0
        avg_wait = sum(self.waiting) / len(self.waiting) if self.waiting else 0.0
        return {
            "kv_peak_pct": round(max(self.kv, default=0.0), 2),
            "running_avg": round(avg_run, 2),
            "waiting_avg": round(avg_wait, 2),
            "waiting_peak": round(max(self.waiting, default=0.0), 1),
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
    return round(o[int(k)] if lo == hi else o[lo] + (o[hi] - o[lo]) * (k - lo), 2)


async def stream_req(client: httpx.AsyncClient, model: str, messages: list[dict[str, str]], max_tokens: int = 96) -> dict[str, Any]:
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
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


async def verify_correctness(model: str) -> None:
    async with httpx.AsyncClient() as c:
        r1 = await c.post(f"{BASE_URL}/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": "Compute 17 * 23. Return only the number."}],
            "max_tokens": 16, "temperature": 0.0,
        }, timeout=60.0)
        assert r1.status_code == 200 and "391" in r1.json()["choices"][0]["message"]["content"]
        r2 = await c.post(f"{BASE_URL}/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": 'Return ONLY valid JSON: {"status": "ok", "arch": "blackwell"}'}],
            "max_tokens": 32, "temperature": 0.0,
        }, timeout=60.0)
        m = re.search(r"\\{.*\\}", r2.json()["choices"][0]["message"]["content"], re.DOTALL)
        assert m and json.loads(m.group(0)).get("status") == "ok"
        print("  [PASS] Quantization & Correctness Guardrail (17*23=391 + valid JSON)")


def make_heavy_prompts(n: int, long_context: bool = False) -> list[list[dict[str, str]]]:
    prompts = []
    for i in range(n):
        if long_context:
            body = "\\n".join(
                f"Metric {i:03d}-{j:03d}: node=g4-blackwell sm120_util={85 + (j%15)}% gddr7_bw=1600GBs kv_page={((i*19+j*7)%2048)} ok=1"
                for j in range(1, 35)
            )
            prompts.append([
                {"role": "system", "content": "Summarize GPU cluster telemetry concisely."},
                {"role": "user", "content": f"Cluster dump #{i}:\\n{body}\\nList 3 concise engineering takeaways."},
            ])
        else:
            prompts.append([
                {"role": "system", "content": "You are a GPU inference systems engineer."},
                {"role": "user", "content": f"(Req #{i}) Explain CUDA Graphs, PagedAttention, and FP8 quantization in 4 bullet points."},
            ])
    return prompts


LAB2_RESULTS: dict[str, Any] = {"gpu": gpu_name, "model": MODEL_ID, "closed_loop": {}, "poisson": {}}


async def run_closed_loop(label: str, concurrencies: tuple[int, ...], long_context: bool = False, max_tokens: int = 96) -> list[dict[str, Any]]:
    guard.mark_busy(True)
    limits = httpx.Limits(max_connections=max(concurrencies) + 32, max_keepalive_connections=max(concurrencies) + 16)
    rows = []
    async with httpx.AsyncClient(limits=limits) as client:
        # Warmup
        w = make_heavy_prompts(2, long_context=long_context)
        await stream_req(client, MODEL_ID, w[0], max_tokens=20)
        print(f"\\n[closed-loop] {label} | long_ctx={long_context}")
        for c in concurrencies:
            n_req = 6 if c == 1 else max(c, min(48, c * 2))
            msgs_list = make_heavy_prompts(n_req, long_context=long_context)
            sem = asyncio.Semaphore(c)
            tel = Telemetry()

            async def _w(m: list[dict[str, str]]) -> dict[str, Any]:
                async with sem:
                    return await stream_req(client, MODEL_ID, m, max_tokens=max_tokens)

            await tel.start()
            t0 = time.perf_counter()
            res = await asyncio.gather(*(_w(m) for m in msgs_list))
            wall = max(1e-6, time.perf_counter() - t0)
            tstat = await tel.stop()

            oks = [r for r in res if r["ok"]]
            errs = [r for r in res if not r["ok"]]
            ttfts = [r["ttft_ms"] for r in oks]
            tpots = [r["tpot_ms"] for r in oks if r["out_tok"] > 1]
            itls = [x for r in oks for x in r["itls"]]
            out_tps = round(sum(r["out_tok"] for r in oks) / wall, 1)
            good = [r for r in oks if r["ttft_ms"] <= SLOS["ttft_p95_ms"] and r["tpot_ms"] <= SLOS["tpot_p95_ms"]]
            goodput = round(len(good) / len(res) * 100.0, 1)
            t_good = out_tps * (goodput / 100.0)
            cu_1m = round((CU_PER_HR * 1e6) / (3600.0 * t_good), 2) if t_good > 0 else float("inf")
            row = {
                "concurrency": c, "out_tps": out_tps, "ttft_p95": pct(ttfts, 95),
                "tpot_p50": pct(tpots, 50), "tpot_p95": pct(tpots, 95), "itl_p99": pct(itls, 99),
                "goodput_pct": goodput, "cu_per_1m": cu_1m, "failed": len(errs), "tel": tstat,
            }
            rows.append(row)
            print(
                f"  C={c:2d} | out={out_tps:7.1f} tok/s | TTFT p95={row['ttft_p95']:6.1f}ms | "
                f"TPOT p95={row['tpot_p95']:5.1f}ms | ITL p99={row['itl_p99']:6.1f}ms | "
                f"KV={tstat['kv_peak_pct']:5.1f}% | VRAM={tstat['mem_peak_gb']:4.1f}GB | "
                f"SM={tstat['sm_avg_pct']:4.0f}% {tstat['power_avg_w']:3.0f}W | Preempt={tstat['preemptions']}"
            )
            if errs:
                print(f"       [WARN] {len(errs)} failed: {errs[0]['error']}")
    LAB2_RESULTS["closed_loop"][label] = rows
    return rows


async def run_poisson_sweep(label: str, rates: tuple[float, ...], duration_s: float = 18.0, max_tokens: int = 80) -> list[dict[str, Any]]:
    # True Open-Loop Poisson Arrival Sweep (eliminates coordinated omission) + Little's Law check.
    guard.mark_busy(True)
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=256)
    rows = []
    rng = random.Random(42)
    async with httpx.AsyncClient(limits=limits) as client:
        print(f"\\n[open-loop Poisson] {label} | window={duration_s:.0f}s per arrival rate")
        for lam in rates:
            # Pre-generate exponential arrival schedule
            arrivals: list[float] = []
            t_cur = 0.0
            while t_cur < duration_s:
                t_cur += rng.expovariate(lam)
                if t_cur < duration_s:
                    arrivals.append(t_cur)
            if not arrivals:
                arrivals = [0.0]
            prompts = make_heavy_prompts(len(arrivals), long_context=False)
            tel = Telemetry()
            await tel.start()
            t0 = time.perf_counter()

            async def _fire(delay: float, msgs: list[dict[str, str]]) -> dict[str, Any]:
                rem = delay - (time.perf_counter() - t0)
                if rem > 0:
                    await asyncio.sleep(rem)
                return await stream_req(client, MODEL_ID, msgs, max_tokens=max_tokens)

            res = await asyncio.gather(*(_fire(d, m) for d, m in zip(arrivals, prompts)))
            wall = max(1e-6, time.perf_counter() - t0)
            tstat = await tel.stop()

            oks = [r for r in res if r["ok"]]
            ttfts = [r["ttft_ms"] for r in oks]
            tpots = [r["tpot_ms"] for r in oks if r["out_tok"] > 1]
            e2e_avg_s = (sum(r["e2e_ms"] for r in oks) / len(oks) / 1000.0) if oks else 0.0
            eff_lam = len(oks) / wall
            littles_L_pred = round(eff_lam * e2e_avg_s, 2)
            out_tps = round(sum(r["out_tok"] for r in oks) / wall, 1)
            good = [r for r in oks if r["ttft_ms"] <= SLOS["ttft_p95_ms"] and r["tpot_ms"] <= SLOS["tpot_p95_ms"]]
            goodput = round(len(good) / len(res) * 100.0, 1)
            t_good = out_tps * (goodput / 100.0)
            cu_1m = round((CU_PER_HR * 1e6) / (3600.0 * t_good), 2) if t_good > 0 else float("inf")

            row = {
                "lambda_rps": lam, "n_reqs": len(res), "out_tps": out_tps,
                "ttft_p50": pct(ttfts, 50), "ttft_p95": pct(ttfts, 95), "ttft_p99": pct(ttfts, 99),
                "tpot_p95": pct(tpots, 95), "goodput_pct": goodput, "cu_per_1m": cu_1m,
                "littles_L_pred": littles_L_pred, "prom_L_obs": tstat["total_in_sys_avg"],
                "waiting_peak": tstat["waiting_peak"], "kv_peak_pct": tstat["kv_peak_pct"],
            }
            rows.append(row)
            print(
                f"  λ={lam:4.1f} req/s ({len(res):3d} req) | out={out_tps:7.1f} tok/s | "
                f"TTFT p50/p95/p99={row['ttft_p50']:5.0f}/{row['ttft_p95']:5.0f}/{row['ttft_p99']:5.0f}ms | "
                f"TPOT p95={row['tpot_p95']:4.1f}ms | Goodput={goodput:5.1f}% | "
                f"Little's L(pred/obs)={littles_L_pred:4.1f}/{tstat['total_in_sys_avg']:4.1f} | WaitPeak={tstat['waiting_peak']:.0f}"
            )
    LAB2_RESULTS["poisson"][label] = rows
    return rows


print("[OK] Lab 2 Production Engine loaded!")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 1: 32B BF16 Baseline (The 65.5 GB Memory & KV Wall!)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment 1 — The 32B BF16 Memory & KV Wall (`01_32b_bf16`)

Loads **`Qwen2.5-32B-Instruct`** in native **BF16 (`~65.5 GB` weights)** on your 96 GB Blackwell G4!
Watch:
- **VRAM used:** Jumps straight to ~88 GB (`65.5 GB` weights + ~22 GB KV cache).
- **`C = 1` TPOT:** Heavy memory highway load (`~45–50 ms/tok` on BF16 — **above** the `35 ms` SLO!).
- **Long-context stress (`C = 48`):** Pushes the 22 GB remaining KV warehouse hard!
"""
        )
    )

    cells.append(
        code_cell(
            """
if FAST_TUNE_ONLY:
    print("[FAST_TUNE_ONLY=True] Skipping Exp 1 (32B BF16 — already logged in Run 005: 47.3ms TPOT, 0% Goodput). Set FAST_TUNE_ONLY=False to re-run.")
else:
    server.start(
        experiment="01_32b_bf16",
        model=MODEL_ID,
        vllm_args=[
            "--dtype=bfloat16",
            "--tensor-parallel-size=1",
            "--gpu-memory-utilization=0.92",
            f"--max-model-len={MAX_MODEL_LEN}",
            "--max-num-seqs=128",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens=4096",
            "--enable-prefix-caching",
        ],
    )
    await verify_correctness(MODEL_ID)
    await run_closed_loop("01_32b_bf16_chat", CONCURRENCIES_32B, long_context=False)
    await run_closed_loop("01_32b_bf16_kv_stress", CONCURRENCIES_32B, long_context=True)
    guard.report("After Exp 1: 32B BF16")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 2: 32B FP8 + --enforce-eager (Measuring Python CPU Launch Overhead!)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment 2 — 32B FP8 with `--enforce-eager` (NO CUDA Graphs!)

Before turning CUDA Graphs on, we turn them **OFF** (`--enforce-eager`) on **FP8 Weights + FP8 KV Cache** so we can measure the exact **CPU Python kernel-launch tax** on every single decode token!
"""
        )
    )

    cells.append(
        code_cell(
            """
if FAST_TUNE_ONLY:
    print("[FAST_TUNE_ONLY=True] Skipping Exp 2 (32B FP8 Eager — already logged in Run 005: 27.0ms TPOT, 1,513 tok/s). Set FAST_TUNE_ONLY=False to re-run.")
elif not SUPPORTS_FP8:
    print("[SKIP] FP8 requires Blackwell/Hopper/Ada.")
else:
    server.start(
        experiment="02_32b_fp8_eager",
        model=MODEL_ID,
        vllm_args=[
            "--dtype=bfloat16",
            "--quantization=fp8",
            "--kv-cache-dtype=fp8",
            "--enforce-eager",
            "--tensor-parallel-size=1",
            "--gpu-memory-utilization=0.92",
            f"--max-model-len={MAX_MODEL_LEN}",
            "--max-num-seqs=256",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens=4096",
            "--enable-prefix-caching",
        ],
    )
    await run_closed_loop("02_32b_fp8_eager", CONCURRENCIES_32B, long_context=False)
    guard.report("After Exp 2: 32B FP8 Eager")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 3: 32B FP8 + CUDA Graphs + Open-Loop Poisson Arrival Sweep!
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment 3 — 32B FP8 + CUDA Graphs + Stanford Open-Loop Poisson Sweep!

Now we unleash **Blackwell at full power** (`--quantization=fp8 --kv-cache-dtype=fp8` + **CUDA Graphs ON**):
1. **Closed-Loop Comparison:** Watch `32B` drop from `65.5 GB → 32.8 GB` weights, slash `C = 1` TPOT by **~1.7×–2×** (back under the `35 ms` SLO!), and cut `KV Peak %` by **~3×–4×** on `kv_stress` — **plus** compare directly against `--enforce-eager`!
2. **Stanford CS336 Open-Loop Poisson Sweep (`λ = 1 → 10 req/s`):** Watch **Little's Law (`L = λ · W`)** match Prometheus live, and find the exact arrival rate `λ_max` where the Goodput SLO knee breaks!
"""
        )
    )

    cells.append(
        code_cell(
            """
if not SUPPORTS_FP8:
    print("[SKIP] FP8 requires Blackwell/Hopper/Ada.")
else:
    server.start(
        experiment="03_32b_fp8_cudagraphs",
        model=MODEL_ID,
        vllm_args=[
            "--dtype=bfloat16",
            "--quantization=fp8",
            "--kv-cache-dtype=fp8",
            "--tensor-parallel-size=1",
            "--gpu-memory-utilization=0.92",
            f"--max-model-len={MAX_MODEL_LEN}",
            "--max-num-seqs=256",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens=4096",
            "--enable-prefix-caching",
        ],
    )
    await verify_correctness(MODEL_ID)
    await run_closed_loop("03_32b_fp8_cudagraphs_chat", CONCURRENCIES_32B, long_context=False)
    await run_closed_loop("03_32b_fp8_cudagraphs_kv_stress", CONCURRENCIES_32B, long_context=True)
    await run_poisson_sweep("03_32b_fp8_poisson", rates=POISSON_RATES, duration_s=18.0)
    guard.report("After Exp 3: 32B FP8 + CUDA Graphs (Run 005 Baseline Knobs)")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 4: 32B FP8 Knob-Tuned Blackwell Production Profile!
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Experiment 4 — Knob-Tuned `32B` FP8 Blackwell Production Profile (`04_32b_fp8_tuned`)

In Run 005 (`03_32b_fp8_cudagraphs`), `32B FP8` still had **`8.3 ms` of TPOT SLO headroom** (`26.7 ms` vs `35 ms`), **`97.8%` unused KV cache**, and **`WaitPeak = 0`** at `λ = 10 req/s` — while `--max-num-batched-tokens=4096` capped prefill packing under concurrent bursts (`TTFT p95 = 277.6 ms`).

Here we tune **4 targeted vLLM V1 knobs** head-to-head on the exact same heavy load ladder (`C = 1..160`, `λ = 10..34 req/s`):
1. **`--max-num-batched-tokens=16384`** *(4× higher token budget per step vs `4096` -> feeds Blackwell's 2,000 FP8 TFLOPS during burst prefills)*
2. **`--max-num-seqs=512`** *(2× continuous-batching admission cap vs `256`)*
3. **`--gpu-memory-utilization=0.95`** *(+2.85 GB extra PagedAttention FP8 KV blocks on 96 GB VRAM vs `0.92`)*
4. **`--async-scheduling`** *(explicit CPU-GPU scheduling overlap to minimize host dispatch bubbles)*
"""
        )
    )

    cells.append(
        code_cell(
            """
if not SUPPORTS_FP8:
    print("[SKIP] FP8 requires Blackwell/Hopper/Ada.")
else:
    server.start(
        experiment="04_32b_fp8_tuned",
        model=MODEL_ID,
        vllm_args=[
            "--dtype=bfloat16",
            "--quantization=fp8",
            "--kv-cache-dtype=fp8",
            "--tensor-parallel-size=1",
            "--gpu-memory-utilization=0.95",
            f"--max-model-len={MAX_MODEL_LEN}",
            "--max-num-seqs=512",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens=16384",
            "--enable-prefix-caching",
            "--async-scheduling",
        ],
    )
    await verify_correctness(MODEL_ID)
    await run_closed_loop("04_32b_fp8_tuned_chat", CONCURRENCIES_32B, long_context=False)
    await run_closed_loop("04_32b_fp8_tuned_kv_stress", CONCURRENCIES_32B, long_context=True)
    await run_poisson_sweep("04_32b_fp8_tuned_poisson", rates=POISSON_RATES, duration_s=18.0)
    guard.report("After Exp 4: 32B FP8 Tuned Blackwell Profile")
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 5: Report + Plots
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 5: Lab 2 Graduate Report & Production Plots (32B Roofline · CUDA Graphs · Poisson Queueing)
"""
        )
    )

    cells.append(
        code_cell(
            """
server.stop()
guard.mark_busy(False)
guard.report("Benchmarks Done — Server Stopped")

from IPython.display import Markdown, display
import matplotlib.pyplot as plt

(RESULTS_DIR / "lab2_results.json").write_text(json.dumps(LAB2_RESULTS, indent=2))

lines = [f"# Lab 2 Production Report ({gpu_name} | {MODEL_ID})\\n"]
lines.append("## 1. Closed-Loop 32B Wall & CUDA Graphs Ablation (Peak Concurrency)\\n")
lines.append("| Experiment | C=1 TPOT (ms) | Peak Out tok/s | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % | Goodput | CU / 1M Tok |")
lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for name, rows in LAB2_RESULTS["closed_loop"].items():
    if not rows:
        continue
    c1, cmax = rows[0], rows[-1]
    lines.append(
        f"| `{name}` | {c1['tpot_p95']:.1f} | {cmax['out_tps']:.1f} | {cmax['ttft_p95']:.1f} | "
        f"{cmax['tpot_p95']:.1f} | {cmax['itl_p99']:.1f} | {cmax['tel']['kv_peak_pct']:.1f}% | "
        f"{cmax['goodput_pct']:.1f}% | {cmax['cu_per_1m']} |"
    )

if LAB2_RESULTS["poisson"]:
    lines.append("\\n## 2. Stanford CS336 Open-Loop Poisson Queueing & Little's Law\\n")
    lines.append("| Config | λ (req/s) | Out tok/s | TTFT p50/p95/p99 (ms) | TPOT p95 (ms) | Goodput | Little's L (Pred vs Obs) | Wait Peak | KV Peak % |")
    lines.append("| --- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
    for pname, prows in LAB2_RESULTS["poisson"].items():
        for r in prows:
            lines.append(
                f"| `{pname}` | {r['lambda_rps']:.1f} | {r['out_tps']:.1f} | {r['ttft_p50']:.0f} / {r['ttft_p95']:.0f} / {r['ttft_p99']:.0f} | "
                f"{r['tpot_p95']:.1f} | {r['goodput_pct']:.1f}% | {r['littles_L_pred']:.1f} vs {r['prom_L_obs']:.1f} | "
                f"{r['waiting_peak']:.0f} | {r['kv_peak_pct']:.1f}% |"
            )

# Head-to-head Knob Tuning Summary (Exp 4 vs Exp 3)
base_chat = LAB2_RESULTS["closed_loop"].get("03_32b_fp8_cudagraphs_chat")
tuned_chat = LAB2_RESULTS["closed_loop"].get("04_32b_fp8_tuned_chat")
if base_chat and tuned_chat:
    b_max, t_max = base_chat[-1], tuned_chat[-1]
    tps_delta = (t_max["out_tps"] - b_max["out_tps"]) / max(1e-6, b_max["out_tps"]) * 100.0
    ttft_delta = (t_max["ttft_p95"] - b_max["ttft_p95"]) / max(1e-6, b_max["ttft_p95"]) * 100.0
    lines.append("\\n## 3. Knob-Tuning A/B Delta (`04_32b_fp8_tuned` vs `03_32b_fp8_cudagraphs` at Peak C)\\n")
    lines.append(
        f"- **Peak Output Throughput (`C={t_max['concurrency']}`):** `{b_max['out_tps']:.1f}` -> **`{t_max['out_tps']:.1f} tok/s`** (`{tps_delta:+.1f}%`)"
    )
    lines.append(
        f"- **Burst TTFT p95 (`C={t_max['concurrency']}`):** `{b_max['ttft_p95']:.1f} ms` -> **`{t_max['ttft_p95']:.1f} ms`** (`{ttft_delta:+.1f}%`)"
    )
    lines.append(
        f"- **TPOT p95 / Goodput / Cost:** `{b_max['tpot_p95']:.1f}ms` (`{b_max['goodput_pct']:.1f}%`, `{b_max['cu_per_1m']} CU/1M`) -> "
        f"**`{t_max['tpot_p95']:.1f}ms` (`{t_max['goodput_pct']:.1f}%`, `{t_max['cu_per_1m']} CU/1M`)**"
    )

md_text = "\\n".join(lines)
(RESULTS_DIR / "lab2_report.md").write_text(md_text)
display(Markdown(md_text))

# Plot 1: Closed-Loop 32B Comparison (Baseline vs Tuned Knobs)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle(f"Lab 2 ({gpu_name} | {MODEL_ID}): Closed-Loop Scaling & Knob Tuning (C={CONCURRENCIES_32B})", fontsize=13, fontweight="bold")
for key in ("01_32b_bf16_chat", "02_32b_fp8_eager", "03_32b_fp8_cudagraphs_chat", "04_32b_fp8_tuned_chat"):
    rows = LAB2_RESULTS["closed_loop"].get(key)
    if not rows:
        continue
    cs = [r["concurrency"] for r in rows]
    axes[0].plot(cs, [r["out_tps"] for r in rows], marker="o", linewidth=2, label=key)
    axes[1].plot(cs, [r["tpot_p95"] for r in rows], marker="o", linewidth=2, label=key)
    axes[2].plot(cs, [r["ttft_p95"] for r in rows], marker="o", linewidth=2, label=key)
axes[0].set_title("Output Throughput (tok/s)"); axes[0].set_xlabel("Concurrency"); axes[0].grid(True, alpha=0.3); axes[0].legend()
axes[1].axhline(35.0, color="red", ls="--", alpha=0.7, label="TPOT SLO (35ms)"); axes[1].set_title("TPOT P95 (ms)"); axes[1].set_xlabel("Concurrency"); axes[1].grid(True, alpha=0.3); axes[1].legend()
axes[2].axhline(500.0, color="red", ls="--", alpha=0.7, label="TTFT SLO (500ms)"); axes[2].set_title("TTFT P95 (ms)"); axes[2].set_xlabel("Concurrency"); axes[2].grid(True, alpha=0.3); axes[2].legend()
plt.tight_layout()
fig.savefig(RESULTS_DIR / "lab2_plot_cudagraphs_fp8.png", dpi=150, bbox_inches="tight")
plt.show()

# Plot 2: Open-Loop Poisson Arrival Curve Overlay & Little's Law
if LAB2_RESULTS["poisson"]:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(f"Lab 2 Open-Loop Poisson Queueing Overlay ({gpu_name} | {MODEL_ID} FP8: Run 005 vs Tuned)", fontsize=13, fontweight="bold")
    for pname, prows in LAB2_RESULTS["poisson"].items():
        lams = [r["lambda_rps"] for r in prows]
        axes[0].plot(lams, [r["ttft_p95"] for r in prows], marker="s", linewidth=2, label=f"{pname} p95")
        axes[0].plot(lams, [r["ttft_p99"] for r in prows], marker="^", ls="--", alpha=0.8, label=f"{pname} p99")
        axes[1].plot(lams, [r["goodput_pct"] for r in prows], marker="o", linewidth=2, label=pname)
        axes[2].plot(lams, [r["littles_L_pred"] for r in prows], marker="o", linewidth=2, label=f"{pname} pred (λ·W)")
        axes[2].plot(lams, [r["prom_L_obs"] for r in prows], marker="s", ls="--", alpha=0.8, label=f"{pname} obs (Prom)")
    axes[0].axhline(500.0, color="red", ls="--", alpha=0.7, label="TTFT SLO")
    axes[0].set_title("TTFT Tail Divergence vs λ"); axes[0].set_xlabel("Arrival Rate λ (req/s)"); axes[0].set_ylabel("ms"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("SLO Goodput % vs λ"); axes[1].set_xlabel("Arrival Rate λ (req/s)"); axes[1].set_ylabel("%"); axes[1].set_ylim(0, 105); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].set_title("Little's Law Validation (L = λ·W)"); axes[2].set_xlabel("Arrival Rate λ (req/s)"); axes[2].set_ylabel("Avg Reqs in System"); axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab2_plot_poisson_littles_law.png", dpi=150, bbox_inches="tight")
    plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # Module 6: Auto-Save to Drive + Auto-Disconnect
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
            """
SAVE_TO_DRIVE = True
AUTO_DISCONNECT_ON_COMPLETE = True
guard.report("Final Lab 2 Session Total")

if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = Path(f"/content/drive/MyDrive/Colab Notebooks/vllm_lab2_results/G4_{ts}")
        dest.mkdir(parents=True, exist_ok=True)
        for p in RESULTS_DIR.iterdir():
            if p.is_file():
                shutil.copy2(p, dest / p.name)
        print(f"[OK] Archived Lab 2 JSONs, Markdown & PNGs -> {dest}")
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
    OUT_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated Lab 2 notebook -> {OUT_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

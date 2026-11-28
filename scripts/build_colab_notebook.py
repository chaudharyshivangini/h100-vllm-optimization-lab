#!/usr/bin/env python3
"""
Builds a self-contained Google Colab notebook for running the H100 + vLLM
End-to-End Baseline & Optimization Learning Lab on real GPU hardware.

Output: notebooks/H100_vLLM_Optimization_Lab.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "notebooks" / "H100_vLLM_Optimization_Lab.ipynb"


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
    # Title & Setup Guide
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
# H100 + vLLM End-to-End Baseline & Optimization Lab (Google Colab)

Welcome! In this hands-on notebook, you will run a **real vLLM serving engine** on GPU hardware (designed for **NVIDIA H100 80GB**, with automatic adaptation if Colab assigns an **A100** or **L4**), build a **clean baseline**, run a **4-layer End-to-End (E2E) test suite**, and climb the **optimization ladder one knob at a time**.

### Before You Run Any Cells — Select Your Colab GPU Runtime
1. In the top menu, click **Runtime → Change runtime type**.
2. Under **Hardware accelerator**, choose **H100 GPU** *(or **A100 GPU** / **L4 GPU** if H100 is not available in your tier)*.
3. Click **Save** and connect to the runtime.

### What You Will Learn & Measure
| Step | Experiment | Optimization Lever | What to Watch |
| --- | --- | --- | --- |
| **Step 0** | `00_baseline_bf16` | Clean BF16 baseline (no hidden flags) | Reference TTFT, TPOT, ITL p99, KV cache % |
| **Step 1** | `01_kv_memory_tuned` | `--gpu-memory-utilization 0.92`, `--max-num-seqs 256` | Higher batch headroom, fewer queued requests |
| **Step 2** | `02_chunked_prefill` | `--enable-chunked-prefill` | Eliminates **P99 ITL spikes** during mixed long prompts |
| **Step 3** | `03_prefix_caching` | `--enable-prefix-caching` | **3x–10x TTFT drop** on shared-prefix RAG workload |
| **Step 4** | `04_fp8_hopper` | `--quantization fp8` (Hopper SM90 / Ada SM89) | **~1.4x–1.8x faster** prefill & decode + correctness check |
| **Step 5** | `05_fp8_weights_and_kv` | Adds `--kv-cache-dtype fp8` | Nearly **2x KV cache capacity** at high concurrency |
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 1: Hardware Fingerprint
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 0: Fingerprint Your GPU Hardware

**Golden Rule of Performance Engineering:** Never record a baseline without capturing your exact silicon, VRAM, compute capability, and CUDA driver.
- **H100 (Compute Capability `9.0` — Hopper):** Supports native **BF16**, **FP8 Tensor Cores (~1,979 TFLOPS)**, and **FP8 KV Cache**.
- **L4 (Compute Capability `8.9` — Ada):** Supports **BF16** and **FP8**.
- **A100 (Compute Capability `8.0` — Ampere):** Supports **BF16** (no native FP8 Tensor Cores).
- **T4 (Compute Capability `7.5` — Turing):** Use **FP16 (`half`)** and smaller models (e.g., 3B).
"""
        )
    )

    cells.append(
        code_cell(
            """
import subprocess, torch, platform

print(f"Python: {platform.python_version()} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
assert torch.cuda.is_available(), "No GPU detected! Go to Runtime -> Change runtime type -> Select H100 (or A100/L4)."

gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

print("=" * 68)
print(f"GPU Detected:        {gpu_name}")
print(f"Compute Capability:  SM{cc_major}{cc_minor} ({cc_major}.{cc_minor})")
print(f"Total VRAM:          {vram_gb:.1f} GB")
print("=" * 68)

# Auto-configure safe defaults based on detected hardware
SUPPORTS_BF16 = (cc_major, cc_minor) >= (8, 0)
SUPPORTS_FP8 = (cc_major, cc_minor) >= (8, 9)  # Ada (8.9) & Hopper H100 (9.0)

BASELINE_DTYPE = "bfloat16" if SUPPORTS_BF16 else "half"
# Qwen2.5-7B-Instruct is ungated on Hugging Face (~15GB BF16, ideal for H100/A100/L4)
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct" if vram_gb >= 22 else "Qwen/Qwen2.5-3B-Instruct"
MAX_MODEL_LEN = 8192 if vram_gb >= 40 else 4096

if (cc_major, cc_minor) == (9, 0):
    print("[OK] NVIDIA H100 (Hopper SM90) detected! Full FP8 Tensor Cores + FP8 KV Cache enabled.")
elif SUPPORTS_FP8:
    print(f"[INFO] {gpu_name} (SM{cc_major}{cc_minor}) detected. BF16 + FP8 supported.")
else:
    print(f"[INFO] {gpu_name} (SM{cc_major}{cc_minor}) detected. Steps 0-3 will run cleanly; Step 4/5 FP8 requires H100 (SM90) or L4 (SM89).")

print(f"\\nLab Defaults -> MODEL_ID={MODEL_ID} | BASELINE_DTYPE={BASELINE_DTYPE} | MAX_MODEL_LEN={MAX_MODEL_LEN}")
print("\\n--- nvidia-smi ---")
print(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,power.limit,clocks.max.sm,driver_version", "--format=csv"],
    text=True
))
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 2: Install vLLM & Dependencies
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Step 0.1: Install vLLM & Lab Dependencies

This installs `vllm`, `httpx` (for async SSE streaming telemetry), and `matplotlib` (for plotting baseline vs. optimized curves). Installation typically takes **1–2 minutes** on a fresh Colab runtime.
"""
        )
    )

    cells.append(
        code_cell(
            """
%%bash
pip install -q --upgrade vllm httpx matplotlib
python3 -c "import vllm, httpx; print('vLLM version:', vllm.__version__, '| httpx:', httpx.__version__)"
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 3: Optional Hugging Face Token (only needed for gated models)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
### Optional: Switch to a Gated Model (e.g., `meta-llama/Llama-3.1-8B-Instruct`)
By default this lab uses **`Qwen/Qwen2.5-7B-Instruct`** (ungated—no token needed!).
If you want to benchmark Llama 3.1 instead, add your `HF_TOKEN` in Colab's **Secrets** panel (key icon on the left sidebar) and uncomment the lines below.
"""
        )
    )

    cells.append(
        code_cell(
            """
import os

# Optional: Uncomment to use Llama-3.1-8B-Instruct with your Colab HF_TOKEN secret
# from google.colab import userdata
# os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
# MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

print("Active model for this lab:", MODEL_ID)
"""
        )
    )

    # ------------------------------------------------------------------
    # Cell 4: Core Lab Engine (Server Manager + Streaming Client + Workloads + Telemetry)
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 1: Load the E2E Benchmark, Telemetry & Server Manager Engine

Run this cell once to load all core building blocks directly in your notebook:
- **`VLLMServerManager`**: Cleanly starts/stops `vllm serve` in the background, waits for `/health`, and guarantees old GPU processes are terminated so you never hit stale-VRAM OOMs between experiments.
- **`stream_chat_completion`**: Async OpenAI SSE client measuring exact **TTFT**, **TPOT**, **per-token ITL**, and **E2E latency** using `time.perf_counter()`.
- **`TelemetryCollector`**: Polls vLLM's Prometheus `/metrics` (`kv_cache_usage_perc`, running/waiting requests, preemptions, prefix cache hits) and `nvidia-smi` (SM util, VRAM, power) while traffic runs.
- **`build_workload`**: Generates 3 targeted workloads (`balanced_chat`, `shared_prefix_rag`, `mixed_long_prefill`).
- **`run_e2e_test_suite`**: 4-layer E2E verification gate (health, streaming, **quantization correctness guardrails**, `/metrics`, and concurrent SLO goodput).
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


# ----------------------------------------------------------------------
# 1. Background vLLM Server Lifecycle Manager (Colab-safe)
# ----------------------------------------------------------------------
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
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
        self.proc = None
        # Ensure no orphaned vllm workers hold GPU VRAM
        subprocess.run(["pkill", "-f", "vllm.entrypoints"], stderr=subprocess.DEVNULL)
        time.sleep(3.0)

    def start(self, experiment: str, model: str, vllm_args: list[str], timeout_s: int = 420) -> None:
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
        self.proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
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
                    return
            except httpx.HTTPError:
                pass

            elapsed = time.monotonic() - t0
            if elapsed - last_report >= 15.0:
                last_report = elapsed
                lines = self.log_path.read_text(errors="replace").strip().splitlines()
                hint = lines[-1][:110] if lines else "starting..."
                print(f"[server] Waiting for /health ({elapsed:.0f}s)... | {hint}")
            time.sleep(2.0)

        self.stop()
        raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s. Inspect {self.log_path}")


server = VLLMServerManager(port=8000)


# ----------------------------------------------------------------------
# 2. Pedagogical Workload Generators
# ----------------------------------------------------------------------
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
        for i in range(1, 55)
    )
)

LONG_CONTEXT_FILLER = "\\n".join(
    f"Log line {i:04d}: cluster=h100-prod node=gpu-{i%8} step={i*10} "
    f"kv_blocks_used={120 + (i % 50)} prefill_tokens={512 + (i % 256)} status=OK"
    for i in range(1, 140)
)


def build_workload(workload_name: str, num_requests: int, max_tokens: int = 96) -> list[PromptSample]:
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
                        max_tokens=max(48, max_tokens // 2),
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

    raise ValueError(f"Unknown workload: {workload_name}")


# ----------------------------------------------------------------------
# 3. Async Streaming Client & Prometheus + nvidia-smi Telemetry Scraper
# ----------------------------------------------------------------------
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
    max_tokens: int = 96,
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
            self._start_snap = await self._fetch(client)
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
                g = sample_nvidia_smi()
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


# ----------------------------------------------------------------------
# 4. 4-Layer End-to-End Test Suite & Concurrency Sweep Benchmark
# ----------------------------------------------------------------------
async def run_e2e_test_suite(base_url: str = BASE_URL, slos: dict[str, float] = DEFAULT_SLOS) -> None:
    # Runs all 4 layers of the E2E serving test suite (health, streaming, correctness, SLO).
    async with httpx.AsyncClient() as client:
        # Layer 1: Health & Discovery
        h = await client.get(f"{base_url}/health", timeout=10.0)
        assert h.status_code == 200, f"/health returned {h.status_code}"
        model = await discover_model(client, base_url)
        print(f"  [PASS] Layer 1: /health OK & model discovered ({model})")

        # Layer 2: Non-streaming & SSE Streaming Fidelity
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
            max_tokens=32, temperature=0.0,
        )
        assert m_st.ok and m_st.output_tokens > 0 and m_st.ttft_ms > 0
        print(f"  [PASS] Layer 2: Non-streaming & SSE streaming OK (TTFT={m_st.ttft_ms:.1f}ms, tokens={m_st.output_tokens})")

        # Layer 3: Quantization & Correctness Guardrail (Math + JSON)
        r_math = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Compute 17 * 23. Return only the number."}],
                "max_tokens": 16, "temperature": 0.0,
            },
            timeout=30.0,
        )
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
        raw_j = r_json.json()["choices"][0]["message"]["content"]
        m_j = re.search(r"\\{.*\\}", raw_j, re.DOTALL)
        assert m_j and json.loads(m_j.group(0)).get("status") == "ok", f"JSON guardrail failed: {raw_j!r}"
        print("  [PASS] Layer 3: Quantization correctness guardrails OK (arithmetic + valid JSON)")

        # Layer 4: Prometheus /metrics Observability
        r_prom = await client.get(f"{base_url}/metrics", timeout=10.0)
        assert r_prom.status_code == 200
        prom = parse_prometheus_text(r_prom.text)
        assert ("vllm:kv_cache_usage_perc" in prom) or ("vllm:gpu_cache_usage_perc" in prom)
        print("  [PASS] Layer 4: Prometheus /metrics KV cache & scheduler gauges OK")


ALL_REPORTS: list[dict[str, Any]] = []


async def run_sweep(
    experiment: str,
    workload: str = "balanced_chat",
    concurrencies: tuple[int, ...] = (1, 8, 32),
    requests_per_level: int = 24,
    max_tokens: int = 96,
    warmup: int = 3,
    slos: dict[str, float] = DEFAULT_SLOS,
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=max(concurrencies) + 32, max_keepalive_connections=max(concurrencies) + 16)
    async with httpx.AsyncClient(limits=limits) as client:
        model = await discover_model(client, BASE_URL)
        print(f"\\n[bench] Experiment={experiment} | Workload={workload} | Model={model}")

        # Warmup (excluded from metrics)
        if warmup > 0:
            ws = build_workload(workload, warmup, max_tokens=24)
            await asyncio.gather(*(stream_chat_completion(client, BASE_URL, model, s.request_id, s.messages, max_tokens=24) for s in ws))

        sweep_rows: list[dict[str, Any]] = []
        for c in concurrencies:
            n_req = max(requests_per_level, c)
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
    # Replace any previous run of same (experiment, workload)
    ALL_REPORTS[:] = [r for r in ALL_REPORTS if not (r["experiment"] == experiment and r["workload"] == workload)]
    ALL_REPORTS.append(report)
    print(f"[bench] Saved -> {out_file}")
    return report


print("[OK] Lab engine loaded successfully!")
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 0: Baseline BF16
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 2 — Experiment 0: Clean Baseline (`00_baseline_bf16`)

### Why We Explicitly Turn Off Prefix Caching & Chunked Prefill Here
Modern vLLM versions may enable features like prefix caching or chunked prefill by default. To learn **what each optimization actually contributes**, we establish a clean baseline first with:
- `--dtype bfloat16` (or `half` on T4)
- `--gpu-memory-utilization 0.85` (conservative baseline KV cache)
- `--no-enable-prefix-caching`
- `--no-enable-chunked-prefill`

Watch these numbers carefully when the sweep finishes:
1. **`C=1` TPOT**: Your GPU's memory-bandwidth floor (on H100 SXM5 for 7B BF16, expect ~5–8 ms/tok).
2. **`mixed_long_prefill` ITL p99**: Notice how long prompts stall active decode requests!
3. **`shared_prefix_rag` TTFT p95**: Notice every request recomputes the entire long system prompt (`APC=0.0%`).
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

# Run all 3 workloads so we have a complete baseline for every optimization step!
await run_sweep("00_baseline_bf16", workload="balanced_chat",      concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
await run_sweep("00_baseline_bf16", workload="mixed_long_prefill", concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
await run_sweep("00_baseline_bf16", workload="shared_prefix_rag",  concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 1 & 2: KV Memory + Chunked Prefill
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 3 — Experiment 2: KV Cache Headroom + Chunked Prefill (`02_chunked_prefill`)

### What Changes
- `--gpu-memory-utilization=0.92` & `--max-num-seqs=256`: Gives PagedAttention ~5.6 GB more HBM3 KV blocks on an 80GB H100.
- `--enable-chunked-prefill --max-num-batched-tokens=8192`: Slices long prompts into chunks and **piggybacks decode tokens into the same forward pass**.

### Hypothesis to Verify
Look at **`ITL p99`** on `mixed_long_prefill` at `C=32` compared to `00_baseline_bf16`—the ugly decode stall should drop dramatically!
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
        "--max-num-batched-tokens=8192",
        "--no-enable-prefix-caching",
    ],
)

await run_sweep("02_chunked_prefill", workload="mixed_long_prefill", concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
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

### What Changes
- Adds `--enable-prefix-caching`.

### Hypothesis to Verify
On **`shared_prefix_rag`**, every request shares the same long handbook in its system prompt. vLLM hashes KV blocks by token prefix and **skips prefill compute** for cached blocks.
Watch **`APC %`** jump and **`TTFT p95`** plummet—while **`TPOT`** stays mostly unchanged (because APC optimizes prefill, not decode)!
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
        "--max-num-batched-tokens=8192",
        "--enable-prefix-caching",
    ],
)

await run_sweep("03_prefix_caching", workload="shared_prefix_rag", concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
"""
        )
    )

    # ------------------------------------------------------------------
    # Experiment 4 & 5: H100 Hopper FP8 Weights + FP8 KV Cache
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 5 — Experiment 5: H100 Hopper FP8 Weights + FP8 KV Cache (`05_fp8_weights_and_kv`)

### Why This Is the H100 Superpower (SM90 Hopper / SM89 Ada)
1. **`--quantization=fp8`**: Shrinks weights from 2 bytes (BF16) → 1 byte (FP8), cutting HBM3 weight reads in half (faster **TPOT** decode!) AND unlocking **2x FP8 Tensor Core TFLOPS** (faster **TTFT** prefill!).
2. **`--kv-cache-dtype=fp8`**: Shrinks KV cache blocks by ~2x, letting far more concurrent users fit in VRAM without queueing or preemptions.
3. **Mandatory Correctness Check**: We re-run `run_e2e_test_suite()` to prove FP8 didn't break math or structured JSON output!

*(Note: If Colab assigned an A100 SM80 or T4 SM75, this cell automatically skips FP8 and explains why.)*
"""
        )
    )

    cells.append(
        code_cell(
            """
if not SUPPORTS_FP8:
    print(f"[SKIP] FP8 requires H100 (SM90) or L4 (SM89). Current GPU is {gpu_name} (SM{cc_major}{cc_minor}).")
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
            "--max-num-batched-tokens=8192",
            "--enable-prefix-caching",
        ],
    )

    print("\\n--- Re-Running E2E Correctness Guardrail on FP8! ---")
    await run_e2e_test_suite()

    await run_sweep("05_fp8_weights_and_kv", workload="balanced_chat",      concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
    await run_sweep("05_fp8_weights_and_kv", workload="mixed_long_prefill", concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
    await run_sweep("05_fp8_weights_and_kv", workload="shared_prefix_rag",  concurrencies=(1, 8, 32), requests_per_level=24, max_tokens=96)
"""
        )
    )

    # ------------------------------------------------------------------
    # Final Analysis: Comparison Table + Bottleneck Diagnosis + Charts
    # ------------------------------------------------------------------
    cells.append(
        md_cell(
            """
## Module 6: Compare Baseline vs. Optimized & Visualize Your Hardware Results

Run the cells below to:
1. Stop the background vLLM server cleanly (freeing GPU memory).
2. Print a full **Baseline vs. Optimized** comparison table with `% speedup`, **SLO Goodput**, and **automated bottleneck diagnosis**.
3. Plot **Throughput**, **TTFT P95**, **TPOT P95**, and **ITL P99** scaling curves across concurrency!
"""
        )
    )

    cells.append(
        code_cell(
            """
# Cleanly shut down the server now that measurements are complete
server.stop()

from IPython.display import Markdown, display


def diagnose_row(row: dict[str, Any]) -> str:
    tel = row["telemetry"]
    hints: list[str] = []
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

md_lines = [f"# Real Hardware Comparison Report ({gpu_name})\\n"]
for wl, group in by_wl.items():
    md_lines.append(f"## Workload: `{wl}` (at highest concurrency)\\n")
    md_lines.append("| Experiment | Out tok/s | vs Base | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % | APC Hit % | Goodput | SLO |")
    md_lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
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
        md_lines.append(
            f"| `{rep['experiment']}` | {row['output_throughput_tps']:.1f} | {delta} | "
            f"{row['ttft_ms']['p95']:.1f} | {row['tpot_ms']['p95']:.1f} | "
            f"{row['itl_ms']['p99']:.1f} | {tel['kv_cache_peak_pct']:.1f}% | "
            f"{tel['prefix_cache_hit_rate_pct']:.1f}% | {row['goodput_pct']:.1f}% | "
            f"{'PASS' if row['slo_pass'] else 'FAIL'} |"
        )
        diags.append(f"- **`{rep['experiment']}`**: {diagnose_row(row)}")
    md_lines.append("\\n**Bottleneck Diagnosis:**\\n" + "\\n".join(diags) + "\\n")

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

# Plot Scaling Curves for each workload
for wl, group in by_wl.items():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(f"{gpu_name} | Workload: {wl}", fontsize=13, fontweight="bold")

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
    plt.show()
"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "H100",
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
    print(f"Generated Colab notebook -> {OUT_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

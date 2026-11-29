# vLLM GPU Inference Optimization Guide (Blackwell SM120 · Ampere A100 · Ada L4 · Turing T4)

A production reference guide for **LLM inference benchmarking and optimization with vLLM** across the **4 measured NVIDIA GPU architectures** in this repository — grounding every serving flag in physical hardware limits (HBM/GDDR bandwidth, Tensor Core compute, PagedAttention KV-cache geometry, CUDA Graphs, and continuous batching).

---

## Table of Contents

0. [Metric Reference & Definitions](#metric-reference--definitions)
1. [Section 1: Hardware & LLM Serving Mental Model](#section-1-hardware--llm-serving-mental-model)
2. [Section 2: Core Serving Metrics & Goodput](#section-2-core-serving-metrics--goodput)
3. [Section 3: Establishing a Reproducible Baseline](#section-3-establishing-a-reproducible-baseline)
4. [Section 4: 4-Layer End-to-End Verification Gate](#section-4-4-layer-end-to-end-verification-gate)
5. [Section 5: Single-Variable Optimization Ladder](#section-5-single-variable-optimization-ladder)
6. [Section 6: Bottleneck Diagnosis Matrix](#section-6-bottleneck-diagnosis-matrix)
7. [Section 7: Reproducible Benchmark Execution Checklist](#section-7-reproducible-benchmark-execution-checklist)

---

## Metric Reference & Definitions

When you run a benchmark, you'll see a summary line like:
`C= 1 | out= 96.9 tok/s | TTFT p95= 24.7ms | TPOT p95= 10.2ms | ITL p99= 42.7ms | KV peak= 0.0% | APC= 0.0% | SLO=PASS`

Here is what every single piece means in plain English:

- **`C=1` (Concurrency):** Number of users talking to the model **at the same time** (`C=32` = 32 simultaneous requests).
- **`out = 96.9 tok/s` (Output Throughput):** Total tokens (roughly ~¾ of a word each) generated per second across **all** active users combined. **Higher = cheaper serving.**
- **`TTFT p95 = 24.7 ms` (Time To First Token):** Wait time from sending a prompt until the **first word starts streaming**. Driven by prompt reading ("prefill") + queue wait. **Lower = snappier feel.**
- **`TPOT p95 = 10.2 ms` (Time Per Output Token):** Average time to generate each subsequent token (`10 ms/tok` = ~100 tokens/sec per user). **Lower = faster typing speed.**
- **`ITL p99 = 42.7 ms` (Inter-Token Latency):** Gap between two consecutive tokens. Watching **p99** catches sudden "freezes/stutters" when another user's long prompt interrupts streaming.
- **`p50` / `p95` / `p99` (Percentiles):** `p50` = median (typical request); `p95` = 95% of requests were faster than this; `p99` = worst 1% tail. Always judge production systems by `p95`/`p99`, not averages!
- **`KV peak = 0.0%` (KV Cache Peak Usage):** Peak % of allocated GPU memory holding active prompt/conversation state (Key-Value cache). If this hits `95%+`, new users queue up or get evicted ("preempted").
- **`APC = 0.0%` (Automatic Prefix Cache Hit Rate):** % of shared prompt prefixes (like a long system prompt or RAG doc) reused from GPU memory without recomputing.
- **`SLO = PASS` (Service Level Objective):** Pass/fail check confirming the server met your user latency goals (`TTFT p95 <= 500ms`, `TPOT p95 <= 35ms`, 0 errors, 0 evictions).
- **`Goodput`:** % of requests that finished **with zero errors AND within your latency SLOs** (speed doesn't count if users timed out or saw freezes!).
- **`MBU` / `MFU`:** **Model Bandwidth Utilization** (% of GPU memory speed used) vs. **Model FLOPs Utilization** (% of GPU compute math used).

---

## Section 1: Hardware & LLM Serving Mental Model

Before tuning a single flag, internalize **two facts** about LLM inference on NVIDIA GPUs.

### Fact 1: Know Your Measured Silicon (4 Benchmarked Architectures)

| Measured GPU Architecture | Compute Cap. | Memory Capacity & Bandwidth | Native FP8 Support | Measured C=1 MBU in This Suite |
| --- | :---: | --- | :---: | :---: |
| **RTX PRO 6000 Blackwell 96 GB** | `SM120` | `96 GB` GDDR7 · `~1.60 TB/s` | Yes (`E4M3` weights & KV) | **85.6% – 86.5% MBU** (`14B` / `32B`) |
| **NVIDIA A100-SXM4-80GB** | `SM80` | `80 GB` HBM2e · `2.04 TB/s` | No (BF16 Tensor Cores) | **73.2% MBU** (`7B`) |
| **NVIDIA L4 24 GB** | `SM89` | `24 GB` GDDR6 · `0.30 TB/s` | Yes (`E4M3` weights & KV) | **80.0% MBU** (`3B`) |
| **Tesla T4 16 GB** | `SM75` | `16 GB` GDDR6 · `0.32 TB/s` | No (FP16 Tensor Cores) | Validated APC & Chunked Prefill (`3B`) |

*(Analytical reference: data-center `H100 SXM5` provides `80 GB` HBM3 at `~3.35 TB/s` and `~989 / 1,979 TFLOPS` BF16/FP8 — not empirically measured in this suite, included only for roofline comparison.)*

### Fact 2: LLM Inference Has Two Opposite Bottlenecks

```text
User Prompt (N tokens)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ PHASE 1: PREFILL (Process all N prompt tokens at once)   │
│ • Matrix × Matrix (GEMM) with high arithmetic intensity  │
│ • Bottleneck: COMPUTE-BOUND (TFLOPS)                     │
│ • Metric it controls: TTFT (Time To First Token)         │
└──────────────────────────────────────────────────────────┘
       │
       ▼  (Produces KV Cache for all N tokens + 1st output token)
┌──────────────────────────────────────────────────────────┐
│ PHASE 2: DECODE (Generate 1 token at a time, M steps)    │
│ • At batch=1: Matrix × Vector (GEMV)                     │
│ • Every token must read ALL model weights + KV Cache     │
│   from GPU memory (HBM / GDDR)!                          │
│ • Bottleneck: MEMORY-BANDWIDTH-BOUND (TB/s)              │
│ • Metric it controls: TPOT / ITL (Time Per Output Token) │
└──────────────────────────────────────────────────────────┘
```

### The Back-of-the-Envelope Roofline Calculation (Verified on Live Silicon)
1. **A100-SXM4-80GB (`Qwen2.5-7B`, BF16 ≈ `15.2 GB` weights, `2.04 TB/s` HBM2e):**
   - Theoretical minimum `C = 1` decode time: `15.2 GB / 2,040 GB/s ≈ 7.5 ms/token`.
   - Measured in **Run 001**: `10.2 ms/token` → **`1.49 TB/s` effective bandwidth (`73.2% MBU`)**.
   - Scaling to `C = 32` reads those `15.2 GB` of weights **once** per step for 32 requests → throughput jumped **`25.4×`** (`96.9 → 2,458.4 tok/s`) while TPOT barely moved (`10.2 → 11.4 ms`), cutting cost/1M goodput tokens `25.4×` (`$6.31 → $0.25`).
2. **RTX PRO 6000 Blackwell 96 GB (`Qwen2.5-14B`, BF16 ≈ `29.5 GB` weights, `1.60 TB/s` GDDR7):**
   - Theoretical minimum `C = 1` decode time: `29.5 GB / 1,600 GB/s ≈ 18.5 ms/token`.
   - Measured in **Run 004**: `21.6 ms/token` → **`1.37 TB/s` effective bandwidth (`85.6% MBU`)**, dropping to **`12.4 ms/token`** under native FP8 weights (`1.74×` faster).

---

## Section 2: Core Serving Metrics & Goodput

Never judge a serving stack by a single number like "average tokens/sec." Always measure **four dimensions together**:

| Metric | What It Measures | Why Users / SREs Care |
| --- | --- | --- |
| **TTFT** (Time To First Token, ms) | Request sent → first streamed token received | Perceived responsiveness. Driven by **queue wait + prefill compute**. |
| **TPOT / ITL** (Time Per Output Token / Inter-Token Latency, ms) | Time between consecutive streamed tokens | Streaming smoothness (~30–50ms = comfortable human reading speed). Driven by **decode memory bandwidth + batch size**. |
| **System Output Throughput** (tok/s) | Total output tokens generated per second across all concurrent users | Cost efficiency ($ per million tokens). |
| **Goodput (SLO Compliance %)** | % of requests meeting **all** latency SLOs (e.g., TTFT P95 < 500ms AND TPOT P95 < 35ms AND 0% errors) | **The true production metric.** High throughput that violates user latency SLOs is useless! |

And always capture **server-side telemetry** alongside client metrics:
- **KV Cache Usage %** (`vllm:kv_cache_usage_perc` or `vllm:gpu_cache_usage_perc`)
- **Running vs. Waiting Requests** (`vllm:num_requests_running`, `vllm:num_requests_waiting`)
- **Preemptions** (`vllm:num_preemptions_total`) — when KV cache fills up, vLLM evicts & recomputes requests (huge latency spike!)
- **Prefix Cache Hit Rate** (`vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`)

---

## Section 3: Establishing a Reproducible Baseline

> **Golden Rule of Performance Engineering**: If you don't have a clean, reproducible baseline, you aren't optimizing—you're guessing.

### Checklist for a Scientific Baseline
1. **Fingerprint the Environment** (`scripts/check_gpu_env.sh`):
   - Record exact GPU SKU, compute capability (`SM75`–`SM120`), driver, CUDA, PyTorch, vLLM version, and model revision.
   - Check GPU clocks & power limit (`nvidia-smi -q -d POWER,CLOCK`).
2. **Keep Baseline Simple & Honest (`00_baseline_bf16`)**:
   - Use standard `--dtype bfloat16` (or `float16` on Turing `SM75`), single GPU (`--tensor-parallel-size 1`), conservative memory (`--gpu-memory-utilization 0.85`), and **no** FP8 or prefix caching yet.
   - Turn **off** prefix caching & chunked prefill explicitly in the baseline config (`--no-enable-prefix-caching --no-enable-chunked-prefill`) so you can accurately measure the isolated delta when you enable each one! *(Modern vLLM enables some features by default depending on version—explicit flags eliminate ambiguity.)*
3. **Always Warm Up Before Measuring**:
   - The first 3–5 requests trigger kernel JIT, CUDA allocator warm-up, and PagedAttention cache initialization. Never include warmup requests in benchmark stats.
4. **Sweep Concurrency & Open-Loop Arrivals**:
   - Run closed-loop sweeps (`C = [1, 8, 32, 64, 128]`) to locate single-user floor (`C=1`) and saturation knee, and run **open-loop Poisson sweeps** (`--arrival-rate`) to eliminate coordinated omission and verify Little's Law (`L = λW`).

---

## Section 4: 4-Layer End-to-End Verification Gate

A production-ready E2E test (`tests/test_e2e_vllm.py`) validates **four layers**, not just speed:

1. **Liveness & Discovery**: `/health` returns `200`, `/v1/models` serves the expected model ID.
2. **Protocol & Streaming Fidelity**: Both non-streaming and SSE streaming (`stream=True`) return valid chunks, finish cleanly with `finish_reason`, and obey `max_tokens`.
3. **Correctness & Quantization Guardrail**:
   - Run deterministic greedy prompts (`temperature=0`) with known answers (arithmetic, JSON formatting, instruction following).
   - **Why this matters for optimization**: Turning on FP8 weights or FP8 KV cache can silently degrade accuracy or produce NaN/repetition loops if misconfigured. Your E2E test catches regressions immediately!
4. **Load, SLO Goodput & Telemetry Gate**:
   - Drives concurrent streaming traffic, asserts error rate == 0%, checks TTFT/TPOT against SLO thresholds, and verifies Prometheus `/metrics` reports healthy KV cache usage and zero unexpected preemptions.

---

## Section 5: Single-Variable Optimization Ladder

In `configs/experiments.yaml`, each experiment changes **one major variable** from the previous step so you can attribute every millisecond gained:

### Experiment 0: `00_baseline_bf16`
- **Config**: BF16 weights, BF16 KV cache, `gpu-memory-utilization=0.85`, no prefix caching, no chunked prefill.
- **Purpose**: Establish our reference TTFT, TPOT, throughput, and KV cache headroom.

### Experiment 1: `01_kv_memory_tuned` (Maximize KV Cache & Batch Headroom)
- **What changes**: `--gpu-memory-utilization 0.92`, right-sized `--max-model-len 8192`, higher `--max-num-seqs 256`.
- **Why it works**: vLLM pre-allocates unused VRAM into **PagedAttention KV cache blocks**. Increasing `gpu-memory-utilization` from `0.85` → `0.92` adds ~5.6–6.7 GB of KV cache on 80–96 GB GPUs (A100 / Blackwell)—letting more requests stay in flight simultaneously without queueing or suffering preemptions.
- **Trade-off**: Going too high (`0.98+`) risks OOM during activation spikes.

### Experiment 2: `02_chunked_prefill` (Eliminate Decode Stalls)
- **What changes**: `--enable-chunked-prefill --max-num-batched-tokens 8192` (or `1024–2048` on smaller VRAM GPUs).
- **Why it works**: Without chunked prefill, a single long prompt hogs the GPU while all active decode users freeze (causing severe **P99 ITL spikes**). Chunked prefill slices long prompts into chunks and **piggybacks decode tokens in the same step**—cutting mixed-workload ITL p99 by **`-52.3%` on T4** and **`-59.5%` on Blackwell 96 GB**.

### Experiment 3: `03_prefix_caching` (Zero-Compute Repeated Prefills)
- **What changes**: `--enable-prefix-caching`.
- **Why it works**: vLLM hashes KV cache blocks by their token prefix and reuses identical KV blocks via Copy-on-Write—**skipping prefill compute completely**!
- **Measured on `shared_prefix_rag`**: **`23.9×` faster TTFT on T4** (`97.7%` hit rate) and **`25.9×` faster TTFT (`45.6×` combined with FP8) on Blackwell 96 GB** (`97.6%` hit rate).

### Experiment 4: `04_fp8_weights` (Unlock Native FP8 Tensor Cores on Ada SM89 / Blackwell SM120)
- **What changes**: `--quantization fp8` (or a pre-quantized FP8 checkpoint).
- **Why it works**:
  1. **Decode win**: Weights shrink from 2 bytes (BF16) → 1 byte (FP8), cutting memory-bandwidth reads in half.
  2. **Prefill win**: SM89/SM120 FP8 Tensor Cores deliver **2×+ peak TFLOPS** vs BF16.
  3. **Memory win**: Smaller weights free substantial VRAM for extra PagedAttention KV cache blocks.
- **Must do**: Re-run the correctness gate in `tests/test_e2e_vllm.py` to confirm quality holds.

### Experiment 5: `05_fp8_weights_and_kv` (Double KV Cache Capacity)
- **What changes**: Add `--kv-cache-dtype fp8` (`fp8_e4m3` on SM89/SM120).
- **Why it works**: At long context lengths or high concurrency, KV cache—not weights—becomes the memory bottleneck. Quantizing KV cache to FP8 halves KV memory footprint and attention bandwidth—curing **`99.8% → 52.7%` KV thrashing (`+226.2%` tok/s)** on Blackwell `14B` and lifting **`Qwen2.5-32B` SLO Goodput from `0% → 100%`** (`4.4×` lower KV usage).

### Optional Reference — Scaling Beyond 1 GPU (`70B+` Models)
- **Tensor Parallelism (`--tensor-parallel-size 2` or `4`)**: Splits each layer across NVLink-connected GPUs, cutting single-user latency via aggregate memory bandwidth at the cost of all-reduce synchronization overhead.
- **Data Parallelism (Independent `TP=1` replicas)**: When a model already fits on a single GPU (like 7B–32B on 80–96 GB GPUs), independent `TP=1` replicas paired with KV-aware routing almost always beat `TP=2` on total throughput and cost/1M goodput tokens because cross-GPU all-reduce overhead is zero.

---

## Section 6: Bottleneck Diagnosis Matrix

Use this decision table after every benchmark run:

| Symptom in Results & `/metrics` | Root Cause | First Optimization to Try |
| --- | --- | --- |
| `vllm:num_requests_waiting > 0` AND `kv_cache_usage > 95%` | **KV-cache-bound** (out of blocks for concurrent requests) | `--gpu-memory-utilization 0.92`, `--kv-cache-dtype fp8`, reduce `--max-model-len` |
| `vllm:num_preemptions_total > 0` | **KV cache thrashing** (running requests evicted & recomputed) | Lower `--max-num-seqs` or increase KV cache capacity (`--kv-cache-dtype fp8`) |
| High **P99 ITL** during long-prompt traffic, normal P50 ITL | **Prefill-decode interference** (long prefills stalling decodes) | `--enable-chunked-prefill` + tune `--max-num-batched-tokens` |
| High **TTFT**, repeated system prompt / RAG context | **Redundant prefill compute** | `--enable-prefix-caching` (verify hit rate in `/metrics`) |
| High **TPOT** even at `C=1` | **Weight memory-bandwidth bound** | `--quantization fp8` (SM89/SM120 FP8) or speculative decoding |
| Low GPU util (`< 60%`) AND low waiting queue | **Under-loaded** or **client/CPU launch bottleneck** | Increase concurrency, ensure CUDA Graphs enabled (no `--enforce-eager`), check tokenizer/client CPU |

---

## Section 7: Reproducible Benchmark Execution Checklist

1. **Local CI & Smoke Verification (No GPU Required):**
   - Run `pytest -v tests/test_unit_core.py` and `bash scripts/run_local_demo.sh` to validate the streaming client, Prometheus parser, SLO evaluator, and comparison generator against the local physics simulator.
2. **Production GPU Benchmarking Workflow:**
   - **Fingerprint Hardware:** Execute `bash scripts/check_gpu_env.sh` to record exact GPU SKU, compute capability (`SM75`–`SM120`), NVLink topology, driver, CUDA, and vLLM versions.
   - **Baseline Run:** Launch `00_baseline_bf16` via `python3 scripts/launch_vllm.py --experiment 00_baseline_bf16`, pass `pytest -v tests/test_e2e_vllm.py`, and execute concurrency sweeps via `vllm_lab.runner`.
   - **Single-Variable Ablations:** Progress through `01_kv_memory_tuned` → `05_fp8_weights_and_kv`, re-running the Layer 3 quantization guardrail after enabling FP8, and compare all runs with `python3 -m vllm_lab.compare results/*.json`.
3. **Production Validation Checks:**
   - Identify the concurrency knee where **TPOT P95** crosses `35 ms` and verify `vllm:num_preemptions_total == 0`.
   - Confirm `shared_prefix_rag` achieves `>= 80%` APC hit rate with a sharp TTFT P95 drop and Copy-on-Write KV reduction.
   - Confirm `mixed_long_prefill` shows a clear **ITL P99** reduction under `--enable-chunked-prefill`.
   - Confirm `--quantization=fp8` + `--kv-cache-dtype=fp8` passes all deterministic correctness assertions in `tests/test_e2e_vllm.py`.

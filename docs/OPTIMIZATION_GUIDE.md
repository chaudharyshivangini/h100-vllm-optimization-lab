# vLLM GPU Inference Optimization Guide (Blackwell · Hopper · Ampere · Ada)

A production reference guide for **LLM inference benchmarking and optimization with vLLM** across NVIDIA GPU architectures — grounding every serving flag in physical hardware limits (HBM/GDDR bandwidth, Tensor Core compute, PagedAttention KV-cache geometry, and continuous batching).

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

Before tuning a single flag, internalize **two facts** about LLM inference on an NVIDIA H100.

### Fact 1: Know Your Silicon (H100 SXM5 80GB)
- **HBM3 Capacity**: `80 GB` (holds model weights + KV cache + CUDA activations/graphs)
- **HBM3 Memory Bandwidth**: `~3.35 TB/s` (how fast bytes move from GPU memory to compute cores)
- **BF16 / FP16 Tensor Core Compute**: `~989 TFLOPS` (dense)
- **FP8 Tensor Core Compute (Hopper Transformer Engine)**: `~1,979 TFLOPS` (dense — **2x BF16!**)
- **NVLink 4.0 (multi-GPU SXM)**: `900 GB/s` bidirectional per GPU (critical for Tensor Parallelism)

*(Note: H100 PCIe has ~2.0 TB/s HBM2e bandwidth and ~756 TFLOPS BF16 / ~1,513 TFLOPS FP8, so memory-bound decoding is ~40% slower than SXM5.)*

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
│   from HBM3!                                             │
│ • Bottleneck: MEMORY-BANDWIDTH-BOUND (TB/s)              │
│ • Metric it controls: TPOT / ITL (Time Per Output Token) │
└──────────────────────────────────────────────────────────┘
```

### The Back-of-the-Envelope Roofline Calculation (Try This!)
Suppose we serve **Qwen2.5-7B** or **Llama-3.1-8B** in **BF16** (~16 GB of weights) on an H100 SXM5 (3.35 TB/s):
- To generate **1 token at concurrency = 1**, the GPU must read ~16 GB of weights from HBM3.
- Theoretical minimum time per token:
  `16 GB / 3,350 GB/s ≈ 4.8 ms/token` (~208 tokens/sec max at batch 1).
- Notice the GPU's 989 TFLOPS Tensor Cores are **mostly idle** waiting for weights to arrive from HBM3!
- **Why batching is magic**: If we batch 32 requests together in decode, we read those 16 GB of weights **once** and multiply them by 32 token vectors at once. Throughput jumps nearly 20–30x while per-user latency barely moves—**until** you either run out of KV cache memory or cross the roofline ridge point (~295 FLOPs/byte in BF16 on H100) and become compute-bound!

---

## Section 2: Core Serving Metrics & Goodput

Never judge a serving stack by a single number like "average tokens/sec." Always measure **four dimensions together**:

| Metric | What It Measures | Why Users / SREs Care |
| --- | --- | --- |
| **TTFT** (Time To First Token, ms) | Request sent → first streamed token received | Perceived responsiveness. Driven by **queue wait + prefill compute**. |
| **TPOT / ITL** (Time Per Output Token / Inter-Token Latency, ms) | Time between consecutive streamed tokens | Streaming smoothness (~30–50ms = comfortable human reading speed). Driven by **decode memory bandwidth + batch size**. |
| **System Output Throughput** (tok/s) | Total output tokens generated per second across all concurrent users | Cost efficiency ($ per million tokens). |
| **Goodput (SLO Compliance %)** | % of requests meeting **all** latency SLOs (e.g., TTFT P95 < 500ms AND TPOT P95 < 40ms AND 0% errors) | **The true production metric.** High throughput that violates user latency SLOs is useless! |

And always capture **server-side telemetry** alongside client metrics:
- **KV Cache Usage %** (`vllm:kv_cache_usage_perc` or `vllm:gpu_cache_usage_perc`)
- **Running vs. Waiting Requests** (`vllm:num_requests_running`, `vllm:num_requests_waiting`)
- **Preemptions** (`vllm:num_preemptions_total`) — when KV cache fills up, vLLM evicts & recomputes requests (huge latency spike!)
- **Prefix Cache Hit Rate** (`vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`)

---

## Section 3: Establishing a Reproducible Baseline

> **Golden Rule of Performance Engineering**: If you don't have a clean, reproducible baseline, you aren't optimizing—you're guessing.

### Checklist for a Scientific Baseline
1. **Fingerprint the Environment** (`scripts/check_h100_env.sh`):
   - Record exact GPU SKU (SXM5 vs PCIe), driver, CUDA, PyTorch, vLLM version, and model revision.
   - Check GPU clocks & power limit (`nvidia-smi -q -d POWER,CLOCK`).
2. **Keep Baseline Simple & Honest (`00_baseline_bf16`)**:
   - Use standard `--dtype bfloat16`, single H100 (`--tensor-parallel-size 1`), conservative memory (`--gpu-memory-utilization 0.85`), and **no** FP8 or prefix caching yet.
   - Turn **off** prefix caching & chunked prefill explicitly in the baseline config (`--no-enable-prefix-caching --no-enable-chunked-prefill`) so you can accurately measure the isolated delta when you enable each one! *(Modern vLLM enables some features by default depending on version—explicit flags eliminate ambiguity.)*
3. **Always Warm Up Before Measuring**:
   - The first 3–5 requests trigger Triton kernel JIT, CUDA allocator warm-up, and PagedAttention cache initialization. Never include warmup requests in benchmark stats.
4. **Sweep Concurrency (Don't Test Just One Load Level)**:
   - Run at `concurrency = [1, 8, 32, 64]`.
   - `C=1` tells you your **best-case single-user latency** (memory-bandwidth floor).
   - `C=32 / 64` tells you your **saturation knee** (where throughput flattens and P99 latency shoots up).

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
- **Why it works**: vLLM pre-allocates unused VRAM into **PagedAttention KV cache blocks**. Increasing `gpu-memory-utilization` from `0.85` → `0.92` adds ~5.6 GB of KV cache on an 80GB H100—letting more requests stay in flight simultaneously without waiting in queue or suffering preemptions.
- **Trade-off**: Going too high (`0.98+`) risks CUDA OOM during activation spikes.

### Experiment 2: `02_chunked_prefill` (Eliminate Decode Stalls)
- **What changes**: `--enable-chunked-prefill --max-num-batched-tokens 8192`.
- **Why it works**: Without chunked prefill, a single 6,000-token prompt hogs the GPU for tens/hundreds of milliseconds while all active decode users freeze (causing ugly **P99 ITL spikes**). Chunked prefill slices long prompts into chunks and **piggybacks decode tokens in the same step**—keeping both compute and memory units busy simultaneously!
- **Best observed on**: `mixed_long_prefill` workload.

### Experiment 3: `03_prefix_caching` (Zero-Compute Repeated Prefills)
- **What changes**: `--enable-prefix-caching`.
- **Why it works**: vLLM hashes KV cache blocks by their token prefix. When multiple requests share a long system prompt, few-shot examples, or RAG document, vLLM reuses the already-computed KV blocks directly from HBM—**skipping prefill compute completely**!
- **Best observed on**: `shared_prefix_rag` workload (watch TTFT plummet 3x–10x!).

### Experiment 4: `04_fp8_hopper` (Unlock H100 FP8 Tensor Cores)
- **What changes**: `--quantization fp8` (or use an official FP8 checkpoint like `Qwen/Qwen2.5-7B-Instruct-FP8` / `neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8`).
- **Why it works**:
  1. **Decode win**: Weights shrink from 2 bytes (BF16) → 1 byte (FP8). Halving HBM3 bytes read directly speeds up memory-bandwidth-bound decode!
  2. **Prefill win**: H100 Hopper Tensor Cores deliver **2x peak TFLOPS** in FP8 vs BF16.
  3. **Memory win**: Smaller weights free up ~8 GB of extra VRAM for KV cache!
- **Must do**: Re-run the correctness test in `tests/test_e2e_vllm.py` to confirm quality holds.

### Experiment 5: `05_fp8_weights_and_kv` (Double KV Cache Capacity)
- **What changes**: Add `--kv-cache-dtype fp8` (using `fp8_e4m3` on Hopper).
- **Why it works**: At long context lengths or high concurrency, KV cache—not weights—becomes the memory bottleneck. Quantizing the KV cache to FP8 **doubles how many concurrent tokens fit in HBM3** and halves KV-cache bandwidth during attention!

### Bonus — Scaling Beyond 1 H100 (70B Models)
- **Tensor Parallelism (`--tensor-parallel-size 2` or `4`)**: Splits each layer across H100s connected via 900 GB/s NVLink. Cuts single-user latency (more aggregate HBM bandwidth: 2 × 3.35 = 6.7 TB/s!), at the cost of small all-reduce communication overhead.
- **Data Parallelism (Multiple independent replicas)**: If a model already fits on 1 H100 (like 7B/8B), running **2 independent TP=1 replicas** almost always beats `TP=2` on total throughput because there is zero cross-GPU communication overhead!

---

## Section 6: Bottleneck Diagnosis Matrix

Use this decision table after every benchmark run:

| Symptom in Results & `/metrics` | Root Cause | First Optimization to Try |
| --- | --- | --- |
| `vllm:num_requests_waiting > 0` AND `kv_cache_usage > 95%` | **KV-cache-bound** (out of blocks for concurrent requests) | `--gpu-memory-utilization 0.92`, `--kv-cache-dtype fp8`, reduce `--max-model-len` |
| `vllm:num_preemptions_total > 0` | **KV cache thrashing** (running requests evicted & recomputed) | Lower `--max-num-seqs` or increase KV cache capacity (`--kv-cache-dtype fp8`) |
| High **P99 ITL** during long-prompt traffic, normal P50 ITL | **Prefill-decode interference** (long prefills stalling decodes) | `--enable-chunked-prefill` + tune `--max-num-batched-tokens` |
| High **TTFT**, repeated system prompt / RAG context | **Redundant prefill compute** | `--enable-prefix-caching` (verify hit rate in `/metrics`) |
| High **TPOT** even at `C=1` | **Weight HBM bandwidth bound** | `--quantization fp8` (Hopper FP8) or speculative decoding |
| Low GPU util (`< 60%`) AND low waiting queue | **Under-loaded** or **client/CPU bottleneck** | Increase concurrency, ensure CUDA graphs enabled (no `--enforce-eager`), check tokenizer/client CPU |

---

## Section 7: Reproducible Benchmark Execution Checklist

1. **Local CI & Smoke Verification (No GPU Required):**
   - Run `pytest -v tests/test_unit_core.py` and `bash scripts/run_local_demo.sh` to validate the streaming client, Prometheus parser, SLO evaluator, and comparison generator against the local physics simulator.
2. **Production GPU Benchmarking Workflow:**
   - **Fingerprint Hardware:** Execute `bash scripts/check_h100_env.sh` to record exact GPU SKU, compute capability (`SM75`–`SM120`), NVLink topology, driver, CUDA, and vLLM versions.
   - **Baseline Run:** Launch `00_baseline_bf16` via `python3 scripts/launch_vllm.py --experiment 00_baseline_bf16`, pass `pytest -v tests/test_e2e_vllm.py`, and execute concurrency sweeps via `vllm_lab.runner`.
   - **Single-Variable Ablations:** Progress through `01_kv_memory_tuned` → `05_fp8_weights_and_kv`, re-running the Layer 3 quantization guardrail after enabling FP8, and compare all runs with `python3 -m vllm_lab.compare results/*.json`.
3. **Production Validation Checks:**
   - Identify the concurrency knee where **TPOT P95** crosses `35 ms` and verify `vllm:num_preemptions_total == 0`.
   - Confirm `shared_prefix_rag` achieves `>= 80%` APC hit rate with a sharp TTFT P95 drop and Copy-on-Write KV reduction.
   - Confirm `mixed_long_prefill` shows a clear **ITL P99** reduction under `--enable-chunked-prefill`.
   - Confirm `--quantization=fp8` + `--kv-cache-dtype=fp8` passes all deterministic correctness assertions in `tests/test_e2e_vllm.py`.

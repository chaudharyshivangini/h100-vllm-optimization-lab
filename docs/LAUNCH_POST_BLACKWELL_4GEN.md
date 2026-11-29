# Launch Kit — Empirical Roofline & Serving Economics of vLLM Across 4 NVIDIA GPU Generations

> All metrics in this launch kit come strictly from live hardware Runs 001–005 logged in [benchmarks/README.md](../benchmarks/README.md) and analyzed in [TECHNICAL_REPORT_4_GPU_GENERATIONS.md](TECHNICAL_REPORT_4_GPU_GENERATIONS.md). Repository: `https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench`

---

## 1. LinkedIn Post (Concise · High-Signal · Zero Hype)

Most LLM serving benchmarks report a single peak `tok/s` number on one GPU at one batch size. In production, peak throughput hides SLO failures, KV-cache preemption collapse, and unit serving cost (`$/1M Goodput Tokens`).

I open-sourced an end-to-end vLLM benchmarking & roofline suite and ran 5 controlled single-variable ablations across **4 NVIDIA GPU generations** — **Turing (`T4 SM75`)**, **Ampere (`A100 SM80`)**, **Ada (`L4 SM89`)**, and **96 GB Blackwell (`RTX PRO 6000 SM120`)** — on `Qwen2.5-3B` through `32B` (`vLLM 0.34.0`, `CUDA 13.0`).

Five empirical findings backed by live telemetry:

1. **Decode hits 60%–86.5% of physical memory bandwidth across all 4 generations.** On 96 GB Blackwell, `Qwen2.5-32B` BF16 reached **86.5% MBU** (`1.38 / 1.60 TB/s`) at `C=1`, yet still ran at `47.3 ms/tok` — failing a `35 ms` TPOT SLO (**0% Goodput**). Enabling FP8 Weights + KV cut TPOT `-46.7%` (`25.2 ms`), lifted Goodput **0% → 100%**, and raised `C=48` throughput **+84.5%** (`1,650 tok/s`).
2. **Isolating pure CUDA Graph replay on 32B FP8 (`--enforce-eager` vs. CUDA Graphs):** Removing Python CPU kernel-launch dispatch across 64 layers saved `1.8–2.2 ms/tok`, delivering **+9.0% throughput** (`1,513 → 1,650 tok/s`) and **-8.3% lower cost** with zero numerical change.
3. **Catching & curing real `99.8%` KV-cache thrashing:** At `C=128` unique long prompts (`14B` on Blackwell), BF16 saturated KV blocks and regressed throughput (`294 → 286 tok/s`) due to recomputation preemptions. FP8 Weights + KV dropped KV usage to `52.7%`, zeroed preemptions, and jumped throughput **+226.2% (`3.26×`)**.
4. **Copy-on-Write Prefix Caching + Chunked Prefill:** On `14B` RAG at `C=128`, APC (`97.6%` hit rate) + FP8 delivered **15.0× throughput** (`190 → 2,857 tok/s`), **45.6× faster TTFT** (`25.6s → 561 ms`), and **36.0× smaller KV footprint** (`86.4% → 2.4%`). Chunked Prefill cut worst-case decode freezes (**ITL p99**) by `-52.3%` on T4 and `-59.5%` on Blackwell.
5. **Open-loop Poisson queueing & surprising unit economics:** Dispatching 332 live requests at exponential inter-arrival times ($\lambda = 1 \to 10\text{ req/s}$) validated **Little's Law ($L = \lambda W$)** within ~2% against Prometheus `running + waiting` (`15.5` predicted vs. `15.2` observed). Meanwhile, a `$0.80/hr` FP8 **L4** hit **`$0.19 / 1M goodput tokens`** — beating an unquantized BF16 **A100-80GB** (`$0.25 / 1M`) by 24% under identical latency SLOs.

The repo also includes a GPU-free local physics simulator, CI unit tests, open-loop Poisson + multi-trial 95% bootstrap CI runner, and a ready-to-run **Lab 3** notebook for Blackwell `NVFP4` vs. `FP8`/`BF16` accuracy Pareto (`lm-eval`), `torch.profiler` kernel breakdowns, and bursty trace replay.

Code, raw run reports, and full technical write-up:
https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench

#MLOps #LLMInference #vLLM #GPU #SystemsEngineering #Blackwell

---

## 2. Substack / Medium Article Intro & Structured Outline

### Working Title
**Beyond Peak `tok/s`: Empirical Roofline, KV-Cache Collapse, and Serving Economics of vLLM Across 4 NVIDIA GPU Generations**

### Opening Hook & Thesis (Draft Intro)
If you evaluate an LLM serving stack by its highest throughput bar chart, you can easily ship a deployment that delivers **0% SLO Goodput** in production.

On a 96 GB NVIDIA RTX PRO 6000 Blackwell (`SM120`), `Qwen2.5-32B-Instruct` in native BF16 (`65.5 GB`) streams weights at **86.5% of physical GDDR7 memory bandwidth** (`1.38 TB/s` effective out of `1.60 TB/s`). By hardware-efficiency standards, that is an extraordinary kernel result. Yet at `47.3–50.8 ms/token`, every single user stream violates a standard `35 ms` TPOT interactivity SLO. Throughput is non-zero; **Goodput is 0%**.

Over five controlled experiments spanning **Turing (`T4`)**, **Ampere (`A100-80GB`)**, **Ada (`L4`)**, and **Blackwell (`RTX PRO 6000 96 GB`)**, I stripped away hidden engine defaults (`--no-enable-prefix-caching --no-enable-chunked-prefill`) and toggled one vLLM serving lever at a time — measuring client-side SSE latencies (`TTFT`, `TPOT`, per-token `ITL`), server-side Prometheus counters (`kv_cache_usage_perc`, `num_preemptions_total`, `running + waiting`), and hardware power/SM telemetry.

This post walks through the physics, the failure modes, and the unit economics (`$/1M Goodput Tokens`) that separate toy benchmarks from production capacity planning.

### Article Outline
1. **Why Peak `tok/s` Lies (and What Goodput Actually Measures)**
   - Defining joint SLO Goodput (`TTFT p95 <= 500 ms`, `TPOT p95 <= 35 ms`, `0` errors, `0` KV preemptions) and `$/1M Goodput Tokens`.
   - Eliminating hidden defaults (`00_baseline_bf16`) and why short-sweep telemetry needs synchronous initial counter snapshots.
2. **The Decode Bandwidth Wall Across 4 GPU Generations (60%–86.5% MBU)**
   - Analytical roofline $\text{TPOT}_1 \ge V_W / \text{BW}_{\text{mem}}$ vs. live measurements across T4 (`59.9%`), A100 (`73.2%`), L4 (`80.0%`), and Blackwell (`85.6%` on 14B, `86.5%` on 32B).
   - Why scaling concurrency `C = 1 → 32` on A100 drops cost `25.4×` (`$6.31 → $0.25 / 1M`) while staying at `12.0%` MFU.
3. **When FP8 Moves from "Optimization" to "SLO Requirement" + Pure CUDA Graphs Isolation**
   - `32B` BF16 (`0%` Goodput) → FP8 Weights + KV (`100%` Goodput, `+84.5%` throughput, `4.4×` lower KV utilization).
   - Isolating `--enforce-eager` vs. CUDA Graphs on identical `32B FP8` weights (`-1.8 to -2.2 ms/tok`, `+9.0%` tok/s, `-8.3%` cost).
   - Embed: `benchmarks/assets/run005_g4_32b_lab2/g4_32b_bf16_fp8_cudagraphs.png`.
4. **Watching PagedAttention Thrash at `99.8%` KV Cache — and Rescuing It (`+226%` tok/s)**
   - Live reproduction of throughput regression (`C=64: 294.2 → C=128: 286.1 tok/s`) from recomputation preemptions on `14B` BF16 at `572W`.
   - How FP8 Weights + KV dropped KV usage to `52.7%` and restored `3.26×` throughput (`933.4 tok/s`).
   - Embed: `benchmarks/assets/run004_g4_blackwell/g4_compute_kv_stress.png`.
5. **The 15× RAG Staircase, Chunked Prefill Trade-Offs & Open-Loop Little's Law**
   - Copy-on-Write prefix caching (`97.6%` hit rate) + FP8: `15.0×` throughput, `45.6×` TTFT, `36.0×` KV reduction.
   - Chunked Prefill cutting ITL p99 by `-52.3%` (T4) and `-59.5%` (Blackwell) at a minor `3–6%` TTFT trade-off.
   - Eliminating coordinated omission with $\Delta t \sim \mathrm{Exp}(\lambda)$ open-loop Poisson sweeps and matching Little's Law $L = \lambda W$ (`15.5` predicted vs. `15.2` observed at $\lambda = 10\text{ req/s}$).
   - Embed: `benchmarks/assets/run005_g4_32b_lab2/g4_32b_poisson_littles_law.png`.
6. **Hardware Economics & What Comes Next (Lab 3)**
   - Why an FP8 L4 (`$0.19 / 1M`) beat an unquantized BF16 A100-80GB (`$0.25 / 1M`) under SLOs.
   - Caveats (cloud VM `±3–5%` boost variance, synthetic bottleneck-isolation traces vs. bimodal production traffic).
   - Link to ready-to-run **Lab 3** (`BF16` vs. `FP8` vs. Blackwell `NVFP4` accuracy Pareto via `lm-eval`, `torch.profiler` kernel breakdown, and 3-trial `sharegpt_bursty` 95% bootstrap CIs).

---

## 3. Hacker News (`Show HN`) / `r/LocalLLaMA` Post

### Title
**Show HN: vLLM Multi-Gen Inference Bench — Roofline, KV Thrashing & Little's Law on T4, L4, A100, and 96 GB Blackwell**

### Body
Hi HN / r/LocalLLaMA,

I built a reproducible benchmarking and roofline profiling suite for vLLM and ran 5 single-variable ablation runs across **4 NVIDIA GPU generations** — **T4 (`SM75`)**, **A100-80GB (`SM80`)**, **L4 (`SM89`)**, and **96 GB RTX PRO 6000 Blackwell (`SM120`)** — covering `Qwen2.5-3B` through `Qwen2.5-32B` (`vLLM 0.34.0`, `PyTorch 2.14`, `CUDA 13.0`).

Repo: https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench
Full 4-generation report: https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/docs/TECHNICAL_REPORT_4_GPU_GENERATIONS.md

**Why I built it:**
Most public serving benchmarks run with default flags enabled (masking what prefix caching or chunked prefill actually contributed) and report closed-loop peak `tok/s` without checking latency SLOs, KV preemptions, or quantization sanity. This suite explicitly disables hidden defaults in the baseline (`--no-enable-prefix-caching --no-enable-chunked-prefill`), toggles one lever at a time, scrapes Prometheus `/metrics` + `nvidia-smi` asynchronously, and runs a 4-layer E2E gate (health, SSE streaming, deterministic greedy math/JSON quantization checks, `preemptions == 0`).

**Selected live hardware findings (Runs 001–005):**
- **Roofline MBU across 4 generations:** `C=1` BF16/FP16 decode reached `59.9%` MBU on T4 (`3B`), `73.2%` on A100 (`7B`), `80.0%` on L4 (`3B`), `85.6%` on Blackwell (`14B`), and `86.5%` on Blackwell (`32B`, `1.38 / 1.60 TB/s`).
- **`32B` BF16 hits the SLO wall even at 86.5% MBU:** `Qwen2.5-32B` BF16 (`65.5 GB`) ran at `47.3–50.8 ms/tok` (**0% Goodput** against a `35 ms` TPOT SLO). `--quantization=fp8 --kv-cache-dtype=fp8` cut `C=1` TPOT to `25.2 ms` (**100% Goodput**), raised `C=48` throughput `+84.5%` (`1,650 tok/s`), and shrank KV utilization `4.4×`.
- **Pure CUDA Graphs delta (`--enforce-eager` vs. CUDA Graphs on identical `32B FP8`):** `-1.8 to -2.2 ms/tok` CPU launch latency saved, `+9.0%` throughput (`1,513 → 1,650 tok/s`), `-8.3%` cost.
- **Live KV-cache thrashing rescue (`14B`, `C=128` unique long prompts):** BF16 hit `99.8%` KV cache and regressed (`294.2 → 286.1 tok/s`) under recomputation preemptions; FP8 Weights+KV dropped KV to `52.7%`, eliminated preemptions, and hit `933.4 tok/s` (`+226.2%`).
- **Copy-on-Write APC + FP8 on `14B` RAG (`C=128`):** `15.0×` throughput (`190 → 2,857 tok/s`), `45.6×` faster TTFT (`25.6s → 561 ms`), `36.0×` lower KV usage (`86.4% → 2.4%`) at `97.6%` APC hit rate.
- **Open-loop Poisson + Little's Law (`32B FP8`):** Dispatching 332 requests at $\Delta t \sim \mathrm{Exp}(\lambda)$ ($\lambda = 1 \to 10\text{ req/s}$) matched $L = \lambda W$ within ~2% against Prometheus `running + waiting` (`15.5` predicted vs. `15.2` observed, `82 ms` TTFT p99, `100%` Goodput).
- **Unit economics (`$/1M Goodput`):** An FP8 L4 (`$0.80/hr`) reached `$0.19 / 1M` — 24% cheaper than unquantized BF16 A100-80GB (`$0.25 / 1M` at `$2.20/hr`).

**Honest limitations & what's ready to run next:**
- Runs 001–005 were executed on Colab cloud VMs (`±3–5%` boost-clock variance vs. locked-clock bare metal) using deterministic single-bottleneck workloads and greedy smoke gates.
- The repo now includes a bimodal **`sharegpt_bursty`** workload, **`--trials N`** with 95% bootstrap CIs, **`--arrival-rate`** open-loop Poisson CLI flags, a GPU-free local physics simulator (`bash scripts/run_local_demo.sh`), and a ready-to-run **Lab 3** notebook (`NVFP4` vs. `FP8`/`BF16` accuracy Pareto with `lm-eval`, `torch.profiler` decode kernel breakdown, and 3-trial bursty trace CIs).

Would love feedback from folks running vLLM in production on Blackwell / Hopper — especially on calibrated static FP8 vs. NVFP4 accuracy regressions and multi-GPU TP vs. DP tradeoffs.

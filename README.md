# vLLM Multi-Generation GPU Inference Optimization & Benchmarking Suite

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Serving Engine: vLLM](https://img.shields.io/badge/serving-vLLM%200.34-orange.svg)](https://docs.vllm.ai/)
[![PyTorch & CUDA 13](https://img.shields.io/badge/CUDA-13.0%20%7C%20Blackwell%20SM120-76B900.svg)](https://developer.nvidia.com/)
[![Unit Tests](https://img.shields.io/badge/tests-9%2F9%20passing-brightgreen.svg)](tests/test_unit_core.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A **production-oriented end-to-end LLM inference benchmarking, roofline profiling, and controlled optimization suite** for **vLLM**, empirically validated across **4 NVIDIA GPU architectures** — **Blackwell (`SM120`)**, **Ada (`SM89`)**, **Ampere (`SM80`)**, and **Turing (`SM75`)** — covering models from **3B to 32B parameters**.

Built around **first-principles GPU systems engineering**: analytical roofline validation (**MBU / MFU**), PagedAttention KV-cache capacity & preemption profiling, **CUDA Graphs vs. eager** kernel-launch isolation, **open-loop Poisson arrival queueing (Little's Law $L = \lambda W$)**, **4-layer quantization correctness gates**, and **SLO-constrained Goodput unit economics (`$/1M Goodput Tokens`)**.

> **Featured Technical Report:** Read **[Empirical Roofline & Serving Economics of vLLM Across 4 NVIDIA GPU Generations](docs/TECHNICAL_REPORT_4_GPU_GENERATIONS.md)** for the full cross-architecture analysis (Turing `SM75`, Ampere `SM80`, Ada `SM89`, and 96 GB Blackwell `SM120`).

---

## Executive Summary — 4-Generation Real Hardware Results

> All results below are **raw, live GPU telemetry** from `vLLM 0.34.0` + `PyTorch 2.14` + `CUDA 13.0` (no simulated data). Full hardware fingerprints, flags, and post-mortems live in **[benchmarks/README.md](benchmarks/README.md)**.

| Run | GPU Architecture | Model | Optimization Studied | Measured Headline Result | Roofline & Systems Validation | Report |
| :---: | --- | --- | --- | --- | --- | :---: |
| **005** | **RTX PRO 6000 Blackwell 96 GB** (`SM120`) | `Qwen2.5-32B` | `32B BF16` → `FP8 Eager` → `FP8 CUDA Graphs` + Open-Loop Poisson | **`+84.5%` tok/s (`1,650 tok/s`)** · **`0% → 100%` Goodput** · **`+9.0%` CUDA Graphs** | **86.5% MBU** (`47.3→25.2 ms` TPOT); KV **`4.4×`** smaller; **Little's Law exact** (`15.5` pred vs `15.2` obs at `λ=10 req/s`, `82 ms` TTFT p99) | [Run 005](benchmarks/runs/2026-11-29_g4_blackwell_96gb_32b_cudagraphs_poisson.md) |
| **004** | **RTX PRO 6000 Blackwell 96 GB** (`SM120`) | `Qwen2.5-14B` | `BF16` → `Chunked Prefill` → `APC` → `FP8 Weights+KV` (`C=1..128`) | **`7,221.7 tok/s`** (`+81.9%`, 100% SLO) · **`15.0×` RAG (`+1,403%`)** | **85.6% MBU** (`21.6→12.4 ms`); cured **`99.8%` KV thrashing → `52.7%`** (`+226%` tok/s); Chunked Prefill cut **ITL p99 `-59.5%`**; RAG TTFT **`45.6×`** faster & KV **`36.0×`** smaller | [Run 004](benchmarks/runs/2026-11-29_g4_blackwell_96gb_14b_roofline.md) |
| **003** | **Tesla T4 16 GB** (`SM75`) | `Qwen2.5-3B` | `FP16` → `Chunked Prefill` → `APC` (`C=1..16`) | **`23.9×` faster TTFT** (`32.2s→1.35s`) · **`+675.4%` RAG tok/s** | **97.7% APC hit rate** cut KV **`10.7×`** via Copy-on-Write sharing; Chunked Prefill cut **ITL p99 `-52.3%`** (`2.55s→1.22s`) | [Run 003](benchmarks/runs/2026-11-29_t4_16gb_prefix_caching_chunked_prefill.md) |
| **002** | **NVIDIA L4 24 GB** (`SM89`) | `Qwen2.5-3B` | `BF16` → `FP8 Weights+KV` (`C=1..24`) | **`1,154.9 tok/s`** (`+51.2%`) · **`$0.19 / 1M Goodput`**\* | **80.0% MBU** (`25.8→16.6 ms`); halved KV peak (`0.9%→0.4%`); **24% cheaper/1M tok than A100 BF16** under SLO | [Run 002](benchmarks/runs/2026-11-28_l4_24gb_fp8_ablation.md) |
| **001** | **A100-SXM4-80GB** (`SM80`) | `Qwen2.5-7B` | `BF16` Baseline Concurrency Sweep (`C=1..32`) | **`2,458.4 tok/s`** (**`25.4×`** batch scaling, **`$0.25 / 1M`**\*) | **73.2% MBU** (`10.2 ms` C=1 TPOT), `12.0%` MFU at `C=32`; diagnosed & eliminated `262.6s` cold FlashInfer JIT boot tax | [Run 001](benchmarks/runs/2026-11-28_a100_sxm4_80gb_baseline.md) |

_\*Reference cloud rates (`L4 $0.80/hr`, `A100 $2.20/hr`). SLOs: `TTFT p95 <= 500 ms`, `TPOT p95 <= 35 ms`, `0` errors, `0` KV preemptions._

---

## Visual Highlights (Real Blackwell `SM120` Hardware Telemetry)

### 1. `32B` SLO Rescue (FP8) & Pure CUDA Graphs Speedup (`Run 005`)
`Qwen2.5-32B` in BF16 (`65.5 GB`) fails the `35 ms` TPOT SLO at `47.3–50.8 ms` (**0% Goodput**). Enabling FP8 Weights + KV Cache crosses cleanly below the SLO (**100% Goodput**), and enabling CUDA Graphs over `--enforce-eager` adds another **`+9.0%` throughput** and **`-8.3%` lower serving cost** by eliminating Python CPU kernel-launch latency:

![Blackwell G4 32B BF16 vs FP8 Eager vs FP8 CUDA Graphs](benchmarks/assets/run005_g4_32b_lab2/g4_32b_bf16_fp8_cudagraphs.png)

### 2. Open-Loop Poisson Arrival & Live Little's Law Validation (`Run 005`)
Using true exponential inter-arrival times ($\Delta t \sim \mathrm{Exp}(\lambda)$) to eliminate *coordinated omission*, analytical **Little's Law ($L = \lambda \cdot W$)** matches live Prometheus `running + waiting` across 332 requests (`15.5` predicted vs. `15.2` observed at $\lambda = 10\text{ req/s}$):

![Blackwell G4 32B Open-Loop Poisson Queueing and Little's Law](benchmarks/assets/run005_g4_32b_lab2/g4_32b_poisson_littles_law.png)

### 3. `14B` 3-Stage RAG Optimization Staircase (`15.0×` Throughput, `45.6×` TTFT, `36.0×` KV Reduction — `Run 004`)
![Blackwell G4 Shared Prefix RAG 15x Throughput Staircase](benchmarks/assets/run004_g4_blackwell/g4_shared_prefix_rag.png)

### 4. Real `99.8%` KV-Cache Thrashing Rescue (`+226.2%` Throughput — `Run 004`)
Under `128` concurrent unique long prompts (`572W`), BF16 hit **`99.8%` KV cache** and regressed due to recomputation preemptions (`294 → 286 tok/s`). FP8 Weights + KV halved KV usage to **`52.7%`**, eliminated preemptions, and surged throughput **`3.26×`**:

![Blackwell G4 Compute and KV Stress Thrashing Rescue](benchmarks/assets/run004_g4_blackwell/g4_compute_kv_stress.png)

---

## System Architecture

```mermaid
flowchart LR
    W["Workload Generators\n(Closed-Loop C-Sweeps & Open-Loop Poisson Exp(λ))"] --> C["Async OpenAI SSE Client\n(Exact TTFT · TPOT · per-token ITL)"]
    C --> V["vLLM Serving Engine\n(BF16 · Chunked Prefill · APC · FP8 · CUDA Graphs)"]
    V --> P["Non-Blocking Telemetry Collector\n(Sync Prometheus /metrics + asyncio.to_thread nvidia-smi)"]
    V --> Q["4-Layer E2E Quality & SLO Gate\n(Health · SSE · Greedy Math/JSON · Preemptions=0)"]
    C --> R["Roofline & Economics Analyzer\n(MBU/MFU · Little's Law · $/1M Goodput)"]
    P --> R
    Q --> R
    G["Idle-Only GPU Lifecycle Guard\n(SKU Optimizer · Drive Archive · Auto-Unassign)"] -.-> V
```

---

## Key Engineering Highlights

- **4-Layer Production E2E Verification ([tests/test_e2e_vllm.py](tests/test_e2e_vllm.py)):** Validates `/health`, `/v1/models`, SSE streaming fidelity, **deterministic greedy quantization guardrails** (arithmetic + strict JSON to catch FP8 regressions/NaNs), Prometheus `/metrics` gauges, and SLO goodput with `preemptions == 0`.
- **Jitter-Free Async Telemetry ([src/vllm_lab/metrics_scraper.py](src/vllm_lab/metrics_scraper.py)):** Synchronously awaits initial Prometheus counter snapshots before load dispatch (preventing short-sweep delta skew) and offloads blocking `nvidia-smi` subprocess polling via `asyncio.to_thread`.
- **Controlled Single-Variable Ablation Matrix ([configs/experiments.yaml](configs/experiments.yaml)):** Explicitly disables hidden engine defaults in `00_baseline_bf16` (`--no-enable-prefix-caching --no-enable-chunked-prefill`), then isolates KV headroom, Chunked Prefill, Automatic Prefix Caching, FP8 weights, FP8 KV cache, and CUDA Graphs one variable at a time.
- **Cross-Hardware Resilience & Cost Guardrails ([src/vllm_lab/credit_guard.py](src/vllm_lab/credit_guard.py), [tests/test_unit_core.py](tests/test_unit_core.py)):** Auto-adapts precision, context, attention backends, and chunk budgets safely across `SM75` (`T4`), `SM80` (`A100`), `SM89` (`L4`), `SM90` (`H100`), and `SM120` (`Blackwell G4`), backed by automated unit tests.
- **First-Principles Systems Documentation:** Roofline equations, critical batch size $B^*$, GQA KV-cache byte formulas, 4-regime profiling attribution (`nsys` / `nvidia-smi dmon`), and queueing theory in **[docs/OPTIMIZATION_GUIDE.md](docs/OPTIMIZATION_GUIDE.md)** and **[docs/ROOFLINE_AND_QUEUEING_THEORY.md](docs/ROOFLINE_AND_QUEUEING_THEORY.md)**.

---

## Methodology, Scope & Production Hardening Roadmap

To maintain scientific rigor when interpreting these baselines:
1. **Ablation Workloads vs. Production Traces:** Current benchmarks use deterministic synthetic workloads (`balanced_chat`, `shared_prefix_rag`, `mixed_long_prefill`, `compute_kv_stress`) engineered to isolate one physical bottleneck at a time. For cluster capacity sign-off, extend `workloads.py` with **ShareGPT / BurstGPT** trace replay at `500–1,000+` requests per load point across 3 repeated trials (95% bootstrap CIs).
2. **Cloud VM Variance vs. Bare Metal:** Colab cloud VMs exhibit `±3–5%` host/boost-clock variance; bare-metal H100/B200 deployments should lock clocks (`nvidia-smi -lgc`) for `±1%` repeatability.
3. **Quantization Validation Depth:** Online dynamic FP8 (`--quantization=fp8`) is verified with deterministic greedy math & JSON smoke gates; production promotion should pair this with full `lm-eval` (MMLU / GSM8K / perplexity) regression suites and evaluate calibrated static FP8 / Blackwell native **NVFP4**.
4. **Next Engineering Milestones:** Multi-GPU Tensor Parallelism (`TP=2/4` over NVLink) vs. Data Parallelism replicas, Speculative Decoding (EAGLE / draft models), and Prefill–Decode Disaggregation profiling.

---

## Repository Layout

```text
vllm-blackwell-inference-bench/
├── README.md                                        # Executive summary, verified results & architecture
├── pyproject.toml                                   # Installable Python package & pytest config
├── benchmarks/
│   ├── README.md                                    # Chronological 4-GPU benchmark ledger
│   ├── assets/                                      # Live Matplotlib charts from Runs 002–005
│   └── runs/                                        # Detailed per-run reports & post-mortems
├── configs/experiments.yaml                         # Single-variable vLLM ablation matrix & SLOs
├── docs/
│   ├── TECHNICAL_REPORT_4_GPU_GENERATIONS.md        # Publishable 4-generation empirical roofline & serving report
│   ├── OPTIMIZATION_GUIDE.md                        # Hardware mental model & optimization ladder
│   └── ROOFLINE_AND_QUEUEING_THEORY.md              # Roofline B*, GQA KV math, Little's Law & profiling
├── notebooks/
│   ├── vLLM_Blackwell_MultiGen_Lab1_Optimization.ipynb # Lab 1: Baseline -> Chunked -> APC -> FP8
│   └── G4_Blackwell_Lab2_Advanced_Serving.ipynb     # Lab 2: 32B Wall, CUDA Graphs & Open-Loop Poisson
├── scripts/
│   ├── check_gpu_env.sh                             # GPU / SM / NVLink / CUDA / vLLM fingerprint
│   ├── launch_vllm.py                               # Config-driven vLLM launcher
│   ├── build_colab_notebook.py                      # Reproducible Lab 1 generator
│   ├── build_lab2_notebook.py                       # Reproducible Lab 2 generator
│   └── run_local_demo.sh                            # Zero-GPU local E2E demo via physics simulator
├── src/vllm_lab/                                    # Streaming client, telemetry, runner, compare, credit guard
├── tests/                                           # GPU-free CI unit tests + live E2E serving suite
└── ci/github-actions-ci.yml                         # Ready-to-enable GitHub Actions CI workflow
```

---

## Quickstart

### 1. Run Locally Without a GPU (Unit Tests + Full Simulated E2E Harness)
```bash
pip install -e ".[dev]"
pytest -v tests/test_unit_core.py       # 9/9 unit tests (Prometheus, workloads, economics, multi-SKU guards)
bash scripts/run_local_demo.sh          # End-to-end baseline-vs-FP8 demo on local physics simulator
```

### 2. Run on a Dedicated NVIDIA GPU Server (`Blackwell` / `A100` / `L4` / `T4` / `H100`)
```bash
bash scripts/check_gpu_env.sh
python3 scripts/launch_vllm.py --experiment 00_baseline_bf16
pytest -v tests/test_e2e_vllm.py
python3 -m vllm_lab.runner --experiment 00_baseline_bf16 --workload balanced_chat --concurrencies 1,8,32,64
python3 -m vllm_lab.compare results/*.json --gpu-usd-per-hr 3.50 --out results/comparison.md
```

### 3. Run in Google Colab
Upload [vLLM_Blackwell_MultiGen_Lab1_Optimization.ipynb](notebooks/vLLM_Blackwell_MultiGen_Lab1_Optimization.ipynb) (Lab 1) or [G4_Blackwell_Lab2_Advanced_Serving.ipynb](notebooks/G4_Blackwell_Lab2_Advanced_Serving.ipynb) (Lab 2), select your GPU runtime, and click **Runtime → Run all**.

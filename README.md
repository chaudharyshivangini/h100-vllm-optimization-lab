# vLLM GPU Inference Optimization & Benchmarking Suite (H100 / A100 / L4)

[![CI](https://github.com/chaudharyshivangini/h100-vllm-optimization-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/chaudharyshivangini/h100-vllm-optimization-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Serving Engine: vLLM](https://img.shields.io/badge/serving-vLLM-orange.svg)](https://docs.vllm.ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A **production-grade end-to-end LLM serving benchmark, roofline profiler, and controlled optimization harness** built for **vLLM** on NVIDIA Hopper (`H100`), Ampere (`A100`), and Ada (`L4`) GPUs.

Designed around **first-principles GPU systems engineering** (roofline MBU/MFU analysis, PagedAttention KV-cache capacity modeling, SLO goodput & `$/1M token` unit economics, and 4-layer quantization correctness gates) — not ad-hoc flag tuning.

---

## Headline Verified Hardware Results (4 NVIDIA GPU Generations · 5 Real Runs)

> Full reproducible logs, hardware fingerprints, and systems post-mortems live in **[benchmarks/README.md](benchmarks/README.md)**.

### Run 005 (Lab 2 Flagship) — `32B` BF16 vs. FP8, CUDA Graphs vs. `--enforce-eager` & Open-Loop Poisson Little's Law on `RTX PRO 6000 Blackwell 96 GB` (`SM120`)

![Blackwell G4 32B BF16 vs FP8 Eager vs FP8 CUDA Graphs](benchmarks/assets/run005_g4_32b_lab2/g4_32b_bf16_fp8_cudagraphs.png)
![Blackwell G4 32B Open-Loop Poisson Queueing and Little's Law](benchmarks/assets/run005_g4_32b_lab2/g4_32b_poisson_littles_law.png)

| Experiment (`Qwen/Qwen2.5-32B-Instruct`, `C = 48`) | `C=1` TPOT | `C=48` Out tok/s | vs BF16 | TTFT p95 | TPOT p95 | ITL p99 | KV Peak % | Goodput | CU / 1M Tok |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_32b_bf16_chat` (`65.5 GB`) | **47.3 ms** *(86.5% MBU)* | 894.4 | baseline | 491.6 ms | 50.8 ms *(>35ms SLO)* | 50.9 ms | 9.3% | **0.0%** | ∞ |
| `02_32b_fp8_eager` (`--enforce-eager`) | 27.0 ms | 1,513.0 | +69.2% | 282.3 ms | 28.9 ms | 31.0 ms | **2.1%** (`4.4×` less) | **100.0%** | 2.29 |
| `03_32b_fp8_cudagraphs_chat` | **25.2 ms** (`-46.7%`) | **1,649.9** | **+84.5%** | **277.6 ms** | **26.7 ms** | **29.2 ms** | **2.2%** | **100.0%** | **2.10** (`-8.3%` vs eager) |

- **Open-Loop Poisson Validation (332 requests, $\lambda = 1 \to 10\text{ req/s}$):** **100.0% SLO Goodput** (`TTFT p99 = 82 ms`, `WaitPeak = 0`) with **Little's Law ($L = \lambda \cdot W$)** matching live Prometheus `running + waiting` almost identically (`2.7 vs 2.7`, `5.9 vs 5.7`, `10.7 vs 10.3`, **`15.5 vs 15.2`**). Full report in [Run 005](benchmarks/runs/2026-11-29_g4_blackwell_96gb_32b_cudagraphs_poisson.md).

### Run 004 (Lab 1 Flagship) — `14B` Roofline, KV-Thrashing Rescue & `15×` RAG Speedup on `NVIDIA RTX PRO 6000 Blackwell 96 GB` (Colab G4, `SM120`)

![Blackwell G4 Shared Prefix RAG 15x Throughput Staircase](benchmarks/assets/run004_g4_blackwell/g4_shared_prefix_rag.png)
![Blackwell G4 Compute and KV Stress Thrashing Rescue](benchmarks/assets/run004_g4_blackwell/g4_compute_kv_stress.png)

| Workload (`C = 128`, `Qwen/Qwen2.5-14B-Instruct`) | Experiment | Output tok/s | vs Baseline | TTFT p95 | TPOT p95 | **ITL p99** | **KV Peak %** | Goodput / SLO |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **`balanced_chat`** | `00_baseline_bf16` | 3,971.2 | baseline | 595.9 ms | 29.6 ms *(85.6% MBU at C=1)* | 30.2 ms | 5.9% | 37.5% (FAIL) |
| **`balanced_chat`** | `05_fp8_weights_and_kv` | **7,221.7** | **+81.9%** | **315.9 ms** | **16.2 ms** (`12.4ms` C=1) | **17.5 ms** | **2.2%** | **100.0% (PASS)** |
| **`compute_kv_stress`** | `00_baseline_bf16` | 286.1 | baseline | 37.4 s | 294.3 ms | 611.7 ms | **99.8% (THRASH)** | 0.0% (FAIL) |
| **`compute_kv_stress`** | `05_fp8_weights_and_kv` | **933.4** | **+226.2% (3.26×)** | **9.1 s** (`4.1×`) | **114.0 ms** (`2.6×`) | **224.0 ms** | **52.7% (0 preempt)** | 0.0% (558W) |
| **`mixed_long_prefill`** | `00_baseline_bf16` | 1,025.2 | baseline | 7.46 s | 149.5 ms | 490.3 ms | 35.5% | 0.0% |
| **`mixed_long_prefill`** | `02_chunked_prefill` | 961.8 | `-6.2%` | 8.25 s | 150.0 ms | **198.8 ms (`-59.5%`)** | 31.4% | 0.0% |
| **`shared_prefix_rag`** | `00_baseline_bf16` | 190.1 | baseline | 25.6 s | 637.8 ms | 677.6 ms | 86.4% | 0.0% |
| **`shared_prefix_rag`** | `03_prefix_caching` (`APC=97.6%`) | 1,500.3 | **+689.2% (7.9×)** | **989 ms** (`25.9×`) | **60.4 ms** (`10.6×`) | 220.2 ms | **5.9%** (`14.6×` less) | 0.0% |
| **`shared_prefix_rag`** | `05_fp8_weights_and_kv` (`APC=97.6%`) | **2,857.1** | **+1,402.9% (15.0×!)** | **561 ms (`45.6×`!)** | **33.1 ms (`19.3×`!)** | **146.0 ms** | **2.4% (`36.0×` less!)** | **58.6%** |

_Entire 13.7-minute Blackwell G4 session passed **4/4 E2E correctness guardrails** on BF16 & FP8, archived all JSONs/charts to Drive, and auto-disconnected (`0 CU/hr` idle waste). Full analysis in [Run 004](benchmarks/runs/2026-11-29_g4_blackwell_96gb_14b_roofline.md)._

### Run 001 — Baseline BF16 on `NVIDIA A100-SXM4-80GB` (`Qwen/Qwen2.5-7B-Instruct`, vLLM `0.34.0`)

| Concurrency | Output Throughput | Batch Scaling | TTFT p95 | TPOT p95 | ITL p99 | KV Cache Peak | Est. Cost / 1M Goodput\* | E2E SLO Gate |
| :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `C = 1` | 96.9 tok/s | 1.0× | 24.7 ms | **10.2 ms** *(73.2% MBU)* | 42.7 ms | 0.0% | \$6.31 | **PASS (4/4)** |
| `C = 8` | 721.4 tok/s | **7.4×** | 73.1 ms | **10.6 ms** | 44.5 ms | 0.1% | \$0.85 | **PASS (4/4)** |
| `C = 32` | **2,458.4 tok/s** | **25.4×** | 175.6 ms | **11.4 ms** *(12.0% MFU)* | **47.4 ms** | 0.4% | **\$0.25** | **PASS (4/4)** |

_\*Reference A100 cloud pricing (\$2.20/hr). SLOs: `TTFT p95 <= 500 ms`, `TPOT p95 <= 35 ms`, `0` errors, `0` KV preemptions._

<details>
<summary><strong>Plain-English Metric Glossary</strong> (click to expand: TTFT, TPOT, ITL, p95/p99, KV Peak, APC, MBU/MFU)</summary>

- **`C` (Concurrency):** Simultaneous active users sending requests at once.
- **`out` (`tok/s`):** Total output tokens/sec generated across all active users combined (*higher = better*).
- **`TTFT` (Time To First Token):** Delay from sending prompt → first streamed token (*lower = snappier*).
- **`TPOT` (Time Per Output Token):** Average time per generated token (*lower = faster streaming*; `10 ms ≈ 100 tok/s`).
- **`ITL` (Inter-Token Latency):** Gap between consecutive tokens; **`p99`** exposes sudden streaming stutters.
- **`p50` / `p95` / `p99`:** Median / 95th / 99th percentile latency (95% or 99% of requests are faster than this).
- **`KV Peak %`:** Peak % of vLLM's allocated GPU KV-cache memory used (*keep < 90% to avoid queueing/preemptions*).
- **`APC %`:** Automatic Prefix Cache hit rate (% of repeated prompt prefixes reused without recomputing).
- **`MBU` / `MFU`:** Model Bandwidth Utilization (% of GPU HBM speed) vs. Model FLOPs Utilization (% of Tensor Core compute).

</details>

**Key Production Systems Findings (Run 001):**
- **Roofline Validation:** `C = 1` TPOT of `10.2 ms` measured `1.49 TB/s` effective HBM bandwidth (**73.2% MBU** of A100's 2.04 TB/s peak). Scaling to `C = 32` delivered **25.4× throughput** and **25.4× lower cost per 1M goodput tokens** (`$6.31 → $0.25`) while adding only `+1.2 ms` to TPOT — proving $C = 32 \ll B^* = 153$ remains memory-bandwidth-bound (`12.0% MFU`).
- **Cold-Start JIT Remediation:** Diagnosed a `262.6s` cold boot caused by first-run `flashinfer.jit` compilation; switching to `VLLM_ATTENTION_BACKEND=FLASH_ATTN` + `VLLM_USE_FLASHINFER_SAMPLER=0` + `uv` + `hf_transfer` eliminates cold JIT stalls.
- **Tail-Latency Attribution:** Isolated a `4.2×` decode stutter (`ITL p99 = 47.4 ms` vs `TPOT p95 = 11.4 ms`) caused by unchunked prefills stalling active decode batches — directly targeted by Experiment `02_chunked_prefill`.

### Run 002 — Native FP8 Weights + FP8 KV Cache Ablation on `NVIDIA L4` (`Qwen/Qwen2.5-3B-Instruct`, Ada `SM89`)

![NVIDIA L4 BF16 vs FP8 Scaling Curves](benchmarks/assets/run002_l4/l4_plot_1.png)

| Experiment (`C = 24`, `balanced_chat`) | Output tok/s | vs Baseline | TTFT p95 | TPOT p95 | ITL p99 | KV Peak % | Est. Cost / 1M Goodput\* | E2E Correctness & SLO |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `00_baseline_bf16` | 763.8 | baseline | 199.8 ms | 28.6 ms *(80% MBU at C=1)* | 38.7 ms | 0.9% | \$0.29 | **PASS (4/4)** |
| `05_fp8_weights_and_kv` | **1,154.9** | **+51.2%** | **153.3 ms** (`-23%`) | **18.2 ms** (`-36%`) | **22.9 ms** (`-41%`) | **0.4%** (`-56%`) | **\$0.19** (`-34%`) | **PASS (4/4)** |

_\*Reference L4 cloud pricing (\$0.80/hr). Entire 4-experiment Colab session ran in `12.5 min` (`1.00 CU`) and auto-disconnected via `CreditGuard` (`0 CU/hr` idle waste). Full post-mortem in [Run 002](benchmarks/runs/2026-11-28_l4_24gb_fp8_ablation.md)._

### Run 003 — Prefix Caching (`23.9×` TTFT) & Chunked Prefill (`-52%` ITL p99) on `Tesla T4` (`Qwen/Qwen2.5-3B-Instruct`, Turing `SM75`)

![Tesla T4 Prefix Caching 23.9x TTFT and +675% Throughput](benchmarks/assets/run003_t4/t4_prefix_caching.png)

| Workload & Experiment (`C = 16`) | APC Hit % | Output tok/s | vs Baseline | TTFT p95 | TPOT p95 | **ITL p99** | KV Peak % |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `shared_prefix_rag` — `00_baseline` | 0.0% | 16.7 | baseline | 32,222 ms | 1,374.7 ms | 2,193 ms | 25.6% |
| `shared_prefix_rag` — `03_prefix_caching` | **97.7%** | **129.5** | **+675.4% (7.75×)** | **1,350 ms (`23.9×`)** | **103.6 ms (`13.3×`)** | **723 ms (`-67%`)** | **2.4% (`-91%`)** |
| `mixed_long_prefill` — `00_baseline` | 0.0% | 70.6 | baseline | 10,097 ms | 228.5 ms | 2,552 ms | 7.7% |
| `mixed_long_prefill` — `02_chunked_prefill` | 0.0% | 68.3 | `-3.3%` | 10,392 ms | 222.3 ms | **1,218 ms (`-52.3%`)** | 6.7% |

_Entire 3-experiment T4 session cost **`0.37 CU`** (`11.3 min`), archived all artifacts to Drive, and auto-disconnected cleanly. Full post-mortem in [Run 003](benchmarks/runs/2026-11-29_t4_16gb_prefix_caching_chunked_prefill.md)._

---

## System Architecture

```mermaid
flowchart LR
    W["Workload Generators\n(balanced_chat · shared_prefix_rag · mixed_long_prefill)"] --> C["Async OpenAI SSE Client\n(Exact TTFT · TPOT · per-token ITL)"]
    C --> V["vLLM Serving Engine\n(BF16 · Chunked Prefill · APC · FP8)"]
    V --> P["Async Telemetry Scraper\n(Prometheus /metrics + nvidia-smi)"]
    V --> Q["4-Layer E2E Quality Gate\n(Health · SSE · Math/JSON · Preemptions=0)"]
    C --> R["Roofline & Economics Analyzer\n(MBU/MFU · SLO Goodput · $/1M Tok)"]
    P --> R
    Q --> R
    G["CreditGuard Budget & Auto-Disconnect\n(GPU SKU Optimizer · Hard CU Stop)"] -.-> V
```

---

## Engineering Highlights

- **4-Layer Production E2E Gate ([tests/test_e2e_vllm.py](tests/test_e2e_vllm.py)):** Validates `/health`, `/v1/models`, SSE streaming fidelity, **deterministic greedy quantization guardrails** (arithmetic + strict JSON to catch FP8 NaNs/regressions), Prometheus `/metrics` gauges, and concurrent SLO goodput with `preemptions == 0`.
- **Non-Blocking Telemetry Architecture ([src/vllm_lab/metrics_scraper.py](src/vllm_lab/metrics_scraper.py)):** Synchronously snapshots baseline Prometheus counters before load dispatch and offloads blocking `nvidia-smi` subprocess polling via `asyncio.to_thread` so client latency timers remain jitter-free.
- **Controlled Single-Variable Optimization Ladder ([configs/experiments.yaml](configs/experiments.yaml)):**
  - `00_baseline_bf16` → Clean BF16 reference (`--no-enable-prefix-caching --no-enable-chunked-prefill`)
  - `01_kv_memory_tuned` → PagedAttention KV headroom (`--gpu-memory-utilization=0.92 --max-num-seqs=256`)
  - `02_chunked_prefill` → Eliminates prefill-induced P99 ITL stalls (`--enable-chunked-prefill`)
  - `03_prefix_caching` → Automatic Prefix Caching (`--enable-prefix-caching`) for RAG/shared system prompts
  - `04_fp8_hopper` → Native FP8 weights & GEMM (`--quantization=fp8`) on SM89/SM90
  - `05_fp8_weights_and_kv` → FP8 weights + `--kv-cache-dtype=fp8` (~2× KV capacity)
  - `06_70b_tp2_fp8_reference` → Multi-H100 NVLink Tensor Parallelism (`TP=2`) reference
- **Unit Economics & Cost Guardrails ([src/vllm_lab/credit_guard.py](src/vllm_lab/credit_guard.py), [src/vllm_lab/compare.py](src/vllm_lab/compare.py)):** Computes `$/1M Goodput Tokens` and `CU/1M Goodput Tokens`, enforces hard GPU credit caps before experiment launches, recommends the lowest-cost GPU SKU (`L4` vs `A100` vs `H100`), and auto-archives results to Drive before calling `runtime.unassign()`.
- **Graduate Systems Curriculum:** Full roofline derivations, critical batch size $B^*$, GQA KV-cache byte math, CMU profiling attribution table, and Stanford 100-point grading rubric in **[LESSON.md](LESSON.md)** and **[UNIVERSITY_LAB_GUIDE.md](UNIVERSITY_LAB_GUIDE.md)**.

---

## Repository Structure

```text
h100-vllm-optimization-lab/
├── README.md                          # Executive summary, verified results & architecture
├── LESSON.md                          # End-to-end H100 + vLLM optimization curriculum
├── UNIVERSITY_LAB_GUIDE.md            # MIT 6.5940 · CMU 10-714 · Stanford CS336 rigor guide
├── benchmarks/
│   ├── README.md                      # Chronological hardware benchmark ledger
│   └── runs/                          # Detailed per-run reports, fingerprints & post-mortems
├── configs/
│   └── experiments.yaml               # Declarative single-variable ablation matrix + SLOs
├── notebooks/
│   └── H100_vLLM_Optimization_Lab.ipynb  # Self-contained Colab notebook (Drive save + auto-disconnect)
├── scripts/
│   ├── check_h100_env.sh              # GPU / SM90 / NVLink / CUDA / vLLM hardware fingerprint
│   ├── launch_vllm.py                 # Pedagogical vLLM launcher with flag breakdown
│   ├── build_colab_notebook.py        # Reproducible notebook generator
│   └── run_local_demo.sh              # Zero-GPU local E2E demo via H100 physics simulator
├── src/vllm_lab/
│   ├── client.py                      # Async SSE streaming client (TTFT, TPOT, ITL, E2E)
│   ├── workloads.py                   # balanced_chat, shared_prefix_rag, mixed_long_prefill
│   ├── metrics_scraper.py             # Non-blocking Prometheus /metrics + nvidia-smi collector
│   ├── runner.py                      # Concurrency sweep orchestrator + SLO goodput gate
│   ├── compare.py                     # Baseline-vs-optimized table + $/1M goodput + diagnosis
│   ├── credit_guard.py                # Colab GPU credit limit detector & SKU cost optimizer
│   └── mock_vllm_server.py            # Local H100 physics simulator for CI & Mac testing
├── tests/
│   ├── test_e2e_vllm.py               # 4-layer live vLLM E2E test suite
│   └── test_unit_core.py              # Fast GPU-free unit test suite (GitHub Actions CI)
└── .github/workflows/ci.yml           # Automated CI: unit tests + notebook & YAML validation
```

---

## Quickstart

### 1. Run Locally Without a GPU (Unit Tests + Full Simulated E2E Lab)
```bash
pip install -e ".[dev]"
pytest -v tests/test_unit_core.py       # Fast unit tests (same as CI)
bash scripts/run_local_demo.sh          # Full baseline-vs-FP8 E2E demo on local simulator
```

### 2. Run on Real GPU Hardware (Google Colab — L4 / A100 / H100)
Upload **[notebooks/H100_vLLM_Optimization_Lab.ipynb](notebooks/H100_vLLM_Optimization_Lab.ipynb)** to Google Colab, select an **L4** (lowest credit cost with full FP8), **A100**, or **H100** runtime, and click **Runtime → Run all**. Results and PNG charts auto-archive to Google Drive before `CreditGuard` releases the GPU runtime.

### 3. Run on a Dedicated H100 / A100 Server
```bash
bash scripts/check_h100_env.sh
python3 scripts/launch_vllm.py --experiment 00_baseline_bf16
pytest -v tests/test_e2e_vllm.py
python3 -m vllm_lab.runner --experiment 00_baseline_bf16 --workload balanced_chat --concurrencies 1,8,32,64
python3 -m vllm_lab.compare results/*.json --gpu-usd-per-hr 3.50 --out results/comparison.md
```

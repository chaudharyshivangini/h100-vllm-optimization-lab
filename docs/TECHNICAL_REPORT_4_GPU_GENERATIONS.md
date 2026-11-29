# Empirical Roofline & Serving Economics of vLLM Across 4 NVIDIA GPU Generations
### Turing (`T4 SM75`) · Ampere (`A100 SM80`) · Ada (`L4 SM89`) · Blackwell (`RTX PRO 6000 96 GB SM120`)

*Author: Shivangini Chaudhary · Runtime: `vLLM 0.34.0`, `PyTorch 2.14`, `CUDA 13.0` · Models: `Qwen2.5-3B / 7B / 14B / 32B-Instruct`*

---

## Abstract

Most published LLM serving benchmarks report a single peak throughput number (`tok/s`) on one GPU at one concurrency — obscuring latency SLO violations, KV-cache preemption collapse, and unit serving cost (`$/1M Goodput Tokens`).

In this empirical study, we built a reproducible, 4-layer end-to-end benchmarking and roofline profiling suite for **vLLM** and executed **5 controlled ablation runs across 4 consecutive NVIDIA GPU generations** — including newly available **96 GB NVIDIA RTX PRO 6000 Blackwell Server Edition (`SM120`)** silicon. We isolate five core serving levers (*Continuous Batching, Chunked Prefill, Copy-on-Write Automatic Prefix Caching, Native FP8 Weights & KV Cache, and CUDA Graph Replay*) and validate every hardware observation against analytical roofline bounds (**MBU / MFU**) and queueing theory (**Little's Law $L = \lambda W$**).

---

## Finding 1 — Decoding Hits 73%–86.5% of Physical Memory Bandwidth Across All 4 Generations

For dense Transformer decoding at batch size $C = 1$, every output token streams the full weight matrix $V_W$ from VRAM into SRAM, bounding per-token latency by $\text{TPOT}_1 \ge V_W / \text{BW}_{\text{mem}}$. Measuring real `C = 1` BF16/FP16 decode latency across all 4 GPUs confirms vLLM consistently captures **60%–86.5% of theoretical hardware bandwidth (MBU)**:

| GPU Architecture | Peak Bandwidth | Model (`V_W` BF16/FP16) | Measured `C=1` TPOT | Effective BW | **Measured MBU** |
| --- | :---: | --- | ---: | ---: | :---: |
| **Tesla T4 (`SM75`)** | 0.32 TB/s | `Qwen2.5-3B` (`6.18 GB`) | 32.2 ms | 0.19 TB/s | **59.9%** |
| **A100-SXM4-80GB (`SM80`)** | 2.04 TB/s | `Qwen2.5-7B` (`15.23 GB`) | 10.2 ms | 1.49 TB/s | **73.2%** |
| **NVIDIA L4 (`SM89`)** | 0.30 TB/s | `Qwen2.5-3B` (`6.18 GB`) | 25.8 ms | 0.24 TB/s | **80.0%** |
| **RTX PRO 6000 Blackwell (`SM120`)** | 1.60 TB/s | `Qwen2.5-14B` (`29.54 GB`) | 21.6 ms | 1.37 TB/s | **85.6%** |
| **RTX PRO 6000 Blackwell (`SM120`)** | 1.60 TB/s | `Qwen2.5-32B` (`65.52 GB`) | 47.3 ms | 1.38 TB/s | **86.5%** |

**Takeaway:** Because low-batch decode is strictly memory-bandwidth-bound, scaling concurrency from `C = 1 → 32` on A100-80GB boosted output throughput **25.4×** (`96.9 → 2,458.4 tok/s`) and dropped unit serving cost **25.4×** (`$6.31 → $0.25 / 1M goodput tokens`) while adding only `+1.2 ms` to per-user TPOT (reaching only `12.0%` MFU).

---

## Finding 2 — On `32B` Models, FP8 Is Not Just Faster — It Is Required to Meet Latency SLOs

On 96 GB Blackwell (`SM120`), `Qwen2.5-32B-Instruct` in BF16 (`65.5 GB`) achieved **86.5% MBU** yet still ran at **`47.3–50.8 ms/token`** — failing our `35 ms` TPOT SLO across 100% of requests (**`0.0%` Goodput**).

Enabling **`--quantization=fp8 --kv-cache-dtype=fp8`** (while passing our deterministic arithmetic + JSON correctness guardrail):
- Cut `C = 1` TPOT by **`-46.7%`** (`47.3 → 25.2 ms`), lifting SLO Goodput from **`0.0%` → `100.0%`**.
- Boosted `C = 48` throughput **`+84.5%`** (`894.4 → 1,649.9 tok/s`).
- Reduced KV cache utilization **`4.4×`** (`9.3% → 2.2%`) by simultaneously halving KV block bytes (`256 → 128 KiB/tok`) and freeing `+32.8 GB` of VRAM from model weights.

![Blackwell G4 32B BF16 vs FP8 Eager vs FP8 CUDA Graphs](../benchmarks/assets/run005_g4_32b_lab2/g4_32b_bf16_fp8_cudagraphs.png)

---

## Finding 3 — Isolating Pure CUDA Graph Replay Gain (`+9.0%` Throughput, `-8.3%` Cost)

Comparing **`02_32b_fp8_eager`** (`--enforce-eager`) directly against **`03_32b_fp8_cudagraphs`** on identical `32B FP8` weights on Blackwell isolated the exact Python CPU kernel-launch overhead across a 64-layer Transformer:
- Eliminated **`1.8–2.2 ms/token`** of CPU dispatch latency (`27.0 → 25.2 ms` at `C=1`; `28.9 → 26.7 ms` at `C=48`).
- Delivered **`+9.0%` higher throughput** (`1,513 → 1,649.9 tok/s`), **`-5.8%` lower ITL p99**, and **`-8.3%` lower cost per 1M goodput tokens** (`2.29 → 2.10 CU/1M`) with zero changes to model numerics.

---

## Finding 4 — Catching & Curing Real `99.8%` KV-Cache Preemption Thrashing (`+226%` Throughput)

Under heavy unique long-context concurrency (`compute_kv_stress`, `Qwen2.5-14B` on Blackwell at `572W`), BF16 hit **`99.8%` KV cache** at `C = 128`. Because active decodes ran out of free PagedAttention blocks, vLLM triggered recomputation preemptions — causing system throughput to **regress** from `C = 64` (`294.2 tok/s`) down to `C = 128` (`286.1 tok/s`) as GPU compute was wasted re-prefilling evicted sequences!

Switching to **`05_fp8_weights_and_kv`** halved KV cache usage (`99.8% → 52.7%`), drove preemptions to **zero**, slashed TTFT **`4.1×`** (`37.4s → 9.1s`), and surged throughput **`+226.2%` (`3.26×`, `286.1 → 933.4 tok/s`)**:

![Blackwell G4 Compute and KV Stress Thrashing Rescue](../benchmarks/assets/run004_g4_blackwell/g4_compute_kv_stress.png)

---

## Finding 5 — Copy-on-Write Prefix Caching (`15×` RAG Speedup & `36×` KV Reduction) + Live Little's Law

1. **RAG Optimization Staircase (`Qwen2.5-14B` on Blackwell at `C = 128`):**
   - `00_baseline_bf16` (`190.1 tok/s`, `25.6s` TTFT, `86.4%` KV) → `03_prefix_caching` (`APC = 97.6%`, `1,500.3 tok/s`, `0.99s` TTFT, `5.9%` KV) → `05_fp8_weights_and_kv` (**`2,857.1 tok/s` = `15.0×` speedup**, **`561 ms` TTFT = `45.6×` faster**, **`2.4%` KV = `36.0×` smaller** via PagedAttention Copy-on-Write block sharing!).
2. **Chunked Prefill Pareto Trade-Off:** Slicing long prompts into `1024–2048` token chunks cut worst-case decode freezes (**ITL p99**) by **`-52.3%` on T4** and **`-59.5%` on Blackwell (`490.3 → 198.8 ms`)** at a minor `3–6%` TTFT/throughput trade-off.
3. **Open-Loop Poisson & Little's Law Validation (`32B FP8` on Blackwell):** Across 332 live requests dispatched via $\Delta t \sim \mathrm{Exp}(\lambda)$ ($\lambda = 1 \to 10\text{ req/s}$), analytical **Little's Law ($L = \lambda W$)** matched Prometheus `running + waiting` within ~2% (`2.7 vs 2.7`, `5.9 vs 5.7`, `10.7 vs 10.3`, **`15.5 vs 15.2`**) with **100% SLO Goodput** and `82 ms` TTFT p99.
4. **Unit Economics Surprise:** On `balanced_chat`, a low-cost **FP8 NVIDIA L4 (`$0.80/hr`)** delivered **`$0.19 / 1M goodput tokens`** — beating an unquantized **BF16 A100-80GB (`$2.20/hr`, `$0.25 / 1M`)** by **24%** under identical latency SLOs.

![Blackwell G4 32B Open-Loop Poisson Queueing and Little's Law](../benchmarks/assets/run005_g4_32b_lab2/g4_32b_poisson_littles_law.png)

---

## Reproducibility

Every number, plot, and configuration in this report is reproducible from [benchmarks/README.md](../benchmarks/README.md), [configs/experiments.yaml](../configs/experiments.yaml), and the standalone notebooks in [notebooks/](../notebooks/).

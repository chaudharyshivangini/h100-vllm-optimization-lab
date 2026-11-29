# Run 004 — Heavy `14B` Roofline, KV-Thrashing Rescue & `15×` RAG Speedup on NVIDIA RTX PRO 6000 Blackwell (Colab G4, 96 GB, SM120)

![Blackwell G4 Shared Prefix RAG 15x Throughput Staircase](../assets/run004_g4_blackwell/g4_shared_prefix_rag.png)
![Blackwell G4 Compute and KV Stress Thrashing Rescue](../assets/run004_g4_blackwell/g4_compute_kv_stress.png)

## Environment Fingerprint
- **Date (UTC):** 2026-11-29
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (Colab **G4**, Compute Capability `SM120 / 12.0`, `95.0 GiB` usable GDDR7 VRAM, `~1.60 TB/s` memory bandwidth, `~504 TFLOPS` BF16 / `~2,000 TFLOPS` FP8, measured `578W` peak under stress)
- **Software:** Python `3.13.16`, PyTorch `2.14.0+cu130`, CUDA `13.0`, vLLM `0.34.0`
- **Model:** `Qwen/Qwen2.5-14B-Instruct` ($P = 14.77\text{B}$, BF16 weights $V_W \approx 29.54\text{ GB}$, FP8 weights $\approx 14.77\text{ GB}$, GQA `192 KiB/tok` BF16 KV → `96 KiB/tok` FP8 KV)
- **Session Lifecycle:** `13.7 min` total across 4 experiments + 10 concurrency sweeps (`C = 1, 16, 64, 128`), archived all JSONs/Markdown/PNGs to Google Drive, and auto-disconnected via `runtime.unassign()` → **`0 CU/hr` idle waste**.

---

## 1. End-to-End Correctness & Quantization Guardrail
All **4/4 production verification layers** passed on **both** `00_baseline_bf16` and `05_fp8_weights_and_kv` (arithmetic `17 * 23 = 391`, strict JSON, SSE streaming, Prometheus `/metrics`), with **zero HTTP errors** across all 4 workloads.

---

## 2. Complete Optimization Ladder Results (`C = 128`, `Qwen/Qwen2.5-14B-Instruct`)

| Workload | Experiment | Out tok/s | vs Baseline | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % | APC Hit % | Goodput | SLO |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **`balanced_chat`** | `00_baseline_bf16` | 3,971.2 | baseline | 595.9 | 29.6 | 30.2 | 5.9% | 0.0% | 37.5% | FAIL |
| **`balanced_chat`** | `05_fp8_weights_and_kv` | **7,221.7** | **+81.9%** | **315.9** (`-47%`) | **16.2** (`-45%`) | **17.5** (`-42%`) | **2.2%** (`-63%`) | 0.0% | **100.0%** | **PASS** |
| **`compute_kv_stress`** | `00_baseline_bf16` | 286.1 | baseline | 37,405.8 *(37.4s)* | 294.3 | 611.7 | **99.8% (THRASHING!)** | 0.0% | 0.0% | FAIL |
| **`compute_kv_stress`** | `05_fp8_weights_and_kv` | **933.4** | **+226.2% (3.26×)** | **9,071.4** (`4.1×`) | **114.0** (`2.6×`) | **224.0** (`-63%`) | **52.7%** *(0 preempts!)* | 50.0% | 0.0% | FAIL |
| **`mixed_long_prefill`** | `00_baseline_bf16` | 1,025.2 | baseline | 7,459.5 | 149.5 | 490.3 | 35.5% | 0.0% | 0.0% | FAIL |
| **`mixed_long_prefill`** | `02_chunked_prefill` | 961.8 | `-6.2%` | 8,254.9 | 150.0 | **198.8 (`-59.5%` / 2.47×!)** | 31.4% | 0.0% | 0.0% | FAIL |
| **`mixed_long_prefill`** | `05_fp8_weights_and_kv` | **2,680.0** | **+161.4% (2.61×)** | **2,242.6** (`3.3×`) | **60.2** (`2.5×`) | **201.8** (`-59%`) | **13.6%** (`-62%`) | 47.9% | 0.0% | FAIL |
| **`shared_prefix_rag`** | `00_baseline_bf16` | 190.1 | baseline | 25,612.0 *(25.6s)* | 637.8 | 677.6 | **86.4%** | 0.0% | 0.0% | FAIL |
| **`shared_prefix_rag`** | `03_prefix_caching` | **1,500.3** | **+689.2% (7.9×)** | **989.3** (`25.9×`) | **60.4** (`10.6×`) | **220.2** (`-68%`) | **5.9%** (`14.6×` less!) | **97.6%** | 0.0% | FAIL |
| **`shared_prefix_rag`** | `05_fp8_weights_and_kv` | **2,857.1** | **+1,402.9% (15.0×!!)** | **561.1 (`45.6×`!!)** | **33.1 (`19.3×`!!)** | **146.0 (`-78%`)** | **2.4% (`36.0×` less!!)** | **97.6%** | **58.6%** | near-PASS |

---

## 3. MIT 6.5940 Roofline & Systems Post-Mortem (Exact Blackwell `SM120` Math)

1. **GDDR7 Memory-Bandwidth Ceiling Validated (`85.6% MBU`):**
   - `C = 1` BF16 `TPOT = 21.6 ms` on `29.54 GB` weights $\Rightarrow \text{BW}_{\text{eff}} = 29.54 / 0.0216 = \mathbf{1.37\text{ TB/s}}$ (**85.6% MBU** of Blackwell RTX PRO 6000's `1.60 TB/s` GDDR7 spec!).
   - Enabling FP8 weights dropped `C = 1` TPOT from **`21.6 ms` → `12.4 ms`** (**`1.74×` faster**, `-42.6%`)!
2. **Compute Scaling & Goodput Rescue (`balanced_chat`, `C = 128`):**
   - BF16 `C = 128` (`3,971.2 tok/s`) reached `23.3%` decode MFU (`2 × 14.77B × 3971.2 / 504 TFLOPS`), but violated the 500 ms TTFT SLO (`595.9 ms`, only `37.5%` goodput).
   - **FP8 Weights + FP8 KV Cache** surged throughput **+81.9%** to **`7,221.7 tok/s`**, pulled TTFT down to **`315.9 ms`**, restored **`100.0%` SLO Goodput**, and cut cost per 1M goodput tokens by **4.9×**!
3. **Real KV-Cache Thrashing Captured & Cured (`compute_kv_stress`, `C = 128`):**
   - In BF16, `128` simultaneous unique long prompts drove **`KV Peak = 99.8%`** (`572W` GPU power!) and triggered **real KV preemptions** — causing throughput to **regress** from `C=64` (`294.2 tok/s`) → `C=128` (`286.1 tok/s`)!
   - Switching to **`05_fp8_weights_and_kv`** halved KV footprint (`99.8% → 52.7%`), eliminated preemptions completely, and boosted throughput **`+226.2%` (`3.26×`)**!
4. **3-Stage Optimization Staircase (`shared_prefix_rag`, `C = 128`):**
   - Baseline BF16 (`190.1 tok/s`, `25.6s` TTFT, `86.4%` KV) → Prefix Caching (`1,500.3 tok/s`, `0.99s` TTFT, `5.9%` KV) → Prefix Caching + FP8 Weights & KV (**`2,857.1 tok/s` = `15.0×` speedup**, **`561 ms` TTFT = `45.6×` faster**, **`2.4%` KV = `36.0×` memory reduction**)!

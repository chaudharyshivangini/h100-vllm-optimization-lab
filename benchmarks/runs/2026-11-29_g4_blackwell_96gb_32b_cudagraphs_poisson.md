# Run 005 (Lab 2) — `32B` BF16 vs. FP8, CUDA Graphs vs. `--enforce-eager` & Open-Loop Poisson Little's Law on 96 GB Blackwell G4 (`SM120`)

![Blackwell G4 32B BF16 vs FP8 Eager vs FP8 CUDA Graphs](../assets/run005_g4_32b_lab2/g4_32b_bf16_fp8_cudagraphs.png)
![Blackwell G4 32B Open-Loop Poisson Queueing and Little's Law](../assets/run005_g4_32b_lab2/g4_32b_poisson_littles_law.png)

## Environment Fingerprint
- **Date (UTC):** 2026-11-29
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (Colab **G4**, `SM120`, `95.0 GiB` GDDR7, `1.60 TB/s` peak bandwidth, `504 BF16 / 2,000 FP8 TFLOPS`)
- **Software:** Python `3.13.16`, PyTorch `2.14.0+cu130`, CUDA `13.0`, vLLM `0.34.0`
- **Model:** `Qwen/Qwen2.5-32B-Instruct` ($P = 32.76\text{B}$, BF16 weights $V_W \approx 65.5\text{ GB}$, FP8 weights $\approx 32.8\text{ GB}$)
- **Session Lifecycle:** `13.6 min` total (`~2.84 CU`), archived JSONs/Markdown/PNGs to Google Drive, and auto-disconnected via `runtime.unassign()` → **`0 CU/hr` idle waste**.

---

## 1. Closed-Loop Ablation — `32B` Memory Wall & CUDA Graphs vs. `--enforce-eager` (`C = 48`)

| Experiment | `C=1` TPOT (ms) | `C=48` Out tok/s | vs BF16 | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % | Goodput | CU / 1M Tok |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_32b_bf16_chat` | **47.3** *(86.5% MBU)* | 894.4 | baseline | 491.6 | 50.8 *(>35ms SLO!)* | 50.9 | 9.3% | **0.0%** | ∞ |
| `02_32b_fp8_eager` (`--enforce-eager`) | 27.0 (`-42.9%`) | 1,513.0 | +69.2% | 282.3 | 28.9 | 31.0 | **2.1%** (`4.4×` less) | **100.0%** | 2.29 |
| `03_32b_fp8_cudagraphs_chat` | **25.2 (`-46.7%`!)** | **1,649.9** | **+84.5%** | **277.6** | **26.7** | **29.2** | **2.2%** | **100.0%** | **2.10** |

### Key Systems Findings
1. **32B Roofline Proof (`86.5%` MBU):** At `C = 1`, `65.5 GB / 0.0473 s = 1.38 TB/s` (**86.5% of Blackwell's `1.60 TB/s` GDDR7 spec**). Because `47.3 ms > 35 ms`, `32B` BF16 delivered **0.0% SLO Goodput** — proving quantization isn't just a cost optimization on 32B models, it is required to meet latency SLOs!
2. **Quantization Unlocks `100%` Goodput & `4.4×` KV Capacity:** Switching to `--quantization=fp8 --kv-cache-dtype=fp8` passed the deterministic correctness guardrail (`17 * 23 = 391` + valid JSON), dropped `C = 1` TPOT by **`-46.7%`** (`47.3 → 25.2 ms`), jumped `C = 48` throughput **`+84.5%`**, and cut KV Peak **`4.4×`** (`9.3% → 2.1%`).
3. **Pure CUDA Graph Replay Win (`03` vs `02`):** Eliminating Python CPU kernel-launch overhead (`--enforce-eager` → CUDA Graphs) shaved **`-1.8 ms/token`** at `C = 1`, **`-2.2 ms/token`** at `C = 48` (`28.9 → 26.7 ms`), boosted throughput **`+9.0%`** (`1,513 → 1,650 tok/s`), and cut unit cost **`-8.3%`** (`2.29 → 2.10 CU / 1M`) with zero model changes!

---

## 2. Stanford CS336 Open-Loop Poisson Arrival Sweep & Little's Law Validation (`32B FP8`)

Dispatched **332 requests** via true exponential inter-arrival times ($\Delta t \sim \mathrm{Exp}(\lambda)$, eliminating coordinated omission):

| Arrival Rate $\lambda$ (req/s) | Reqs | Out tok/s | TTFT p50 / p95 / p99 (ms) | TPOT p95 (ms) | Goodput % | **Little's Law $\lambda \cdot W$** | **Prometheus Obs. $L$** | Wait Peak | KV Peak % |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1.0` | 24 | 105.0 | 66 / 78 / 79 | 25.2 | **100.0%** | **2.7** | **2.7** | 0 | 0.2% |
| `3.0` | 57 | 229.7 | 67 / 78 / 78 | 25.4 | **100.0%** | **5.9** | **5.7** | 0 | 0.4% |
| `6.0` | 103 | 413.7 | 66 / 78 / 80 | 25.4 | **100.0%** | **10.7** | **10.3** | 0 | 0.5% |
| `10.0` | 148 | 595.2 | 70 / 80 / 82 | 25.9 | **100.0%** | **15.5** | **15.2** | 0 | 0.7% |

**Queueing Theory Validation:** Across every arrival rate from `1 → 10 req/s`, analytical **Little's Law ($L = \lambda \cdot W$)** tracked live Prometheus `vllm:num_requests_running + waiting` within **~2–3%**, proving zero queueing backlog (`WaitPeak = 0`, `TTFT p99 = 82 ms`, `100%` Goodput) even at `10 req/s` on a `32B` model!

# Run 003 — Prefix Caching (`23.9×` TTFT) & Chunked Prefill (`-52%` ITL p99) on NVIDIA Tesla T4 (Turing SM75)

![Tesla T4 Prefix Caching 23.9x TTFT and +675% Throughput](../assets/run003_t4/t4_prefix_caching.png)

## Environment Fingerprint
- **Date (UTC):** 2026-11-29
- **GPU:** `Tesla T4` (Compute Capability `SM75 / 7.5`, 14.6 GiB usable VRAM, 70W TDP, `0.32 TB/s` GDDR6, `65 TFLOPS` FP16, no BF16/FP8)
- **Software:** Python `3.13.16`, PyTorch `2.14.0+cu130`, CUDA `13.0`, vLLM `0.34.0`
- **Model:** `Qwen/Qwen2.5-3B-Instruct` (`--dtype=half`, `MAX_MODEL_LEN=4096`)
- **Total Session Budget:** `11.3 min` elapsed, **`0.37 CU` burned** — Module 7 archived all JSONs + Markdown + PNGs to Google Drive and auto-disconnected via `runtime.unassign()` → **`0 CU/hr` idle waste**.

---

## 1. End-to-End Verification & Cross-Hardware Resilience
- **T4 `SM75` Compatibility Confirmed:** Auto-selected `--dtype=half` and skipped FlashAttention-2 (which requires `SM80+`), passing all **4/4 E2E layers** (`TTFT=76.9 ms`, arithmetic `17 * 23 = 391`, strict JSON, Prometheus `/metrics`) with **zero HTTP 400 errors** across all 3 workloads.
- **Balanced Chat Baseline (`C = 16`):** **`432.5 tok/s`**, `TTFT p95 = 264.5 ms`, `TPOT p95 = 33.4 ms`, `Goodput = 100.0%` (**SLO PASS**), `1.26 CU / 1M tokens` (`~59.9% MBU` at `C = 1`, `4.1%` decode MFU).

---

## 2. Automatic Prefix Caching (`03_prefix_caching` on `shared_prefix_rag`, `C = 16`)

| Experiment | APC Hit % | Output tok/s | vs Baseline | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `00_baseline_bf16` (`half`) | 0.0% | 16.7 | baseline | 32,222.3 *(32.2s)* | 1,374.7 | 2,193.3 | 25.6% |
| `03_prefix_caching` | **97.7%** | **129.5** | **+675.4% (7.75×)** | **1,349.5 (23.9× faster!)** | **103.6 (13.3× faster!)** | **723.4 (-67%)** | **2.4% (-90.6%!)** |

**Why KV Peak Dropped 10.7× (`25.6% → 2.4%`):**
PagedAttention's Copy-On-Write Prefix Caching hashes shared prompt blocks so all 16 concurrent users share **one physical copy** of the ~1,940-token system handbook in VRAM instead of allocating 16 duplicate KV copies — simultaneously eliminating 97.7% of redundant prefill FLOPs!

---

## 3. Chunked Prefill (`02_chunked_prefill` on `mixed_long_prefill`, `C = 16`)

| Experiment | Output tok/s | TTFT p95 (ms) | TPOT p95 (ms) | **ITL p99 (ms)** | KV Peak % |
| --- | ---: | ---: | ---: | ---: | ---: |
| `00_baseline_bf16` (`half`) | 70.6 | 10,096.5 | 228.5 | 2,552.3 *(2.55s freeze)* | 7.7% |
| `02_chunked_prefill` (`chunk=1024`) | 68.3 (`-3.3%`) | 10,391.6 (`+2.9%`) | 222.3 | **1,217.8 (-52.3% / 2.1× smoother!)** | 6.7% |

**Systems Takeaway (TTFT vs. ITL Pareto Trade-Off):**
Slicing long prompts into `1024`-token chunks cut worst-case streaming stalls (`ITL p99`) **more than in half** (`2.55s → 1.22s` at `C=16`, `2.43s → 1.06s` at `C=8`) at only a `~3%` TTFT/throughput trade-off — textbook continuous-batching scheduler physics!

# Run 002 — BF16 vs. Native FP8 Weights + FP8 KV Cache on NVIDIA L4 (Ada SM89)

![NVIDIA L4 BF16 vs FP8 Scaling Curves](../assets/run002_l4/l4_plot_1.png)

## Environment Fingerprint
- **Date (UTC):** 2026-11-28
- **GPU:** `NVIDIA L4` (Compute Capability `SM89 / 8.9`, 22.0 GiB usable VRAM, 72W TDP, `0.30 TB/s` GDDR6 bandwidth, native FP8 Tensor Cores)
- **Software:** Python `3.13.16`, PyTorch `2.14.0+cu130`, CUDA `13.0`, vLLM `0.34.0`
- **Model:** `Qwen/Qwen2.5-3B-Instruct` ($P = 3.09\text{B}$, BF16 weights $V_W \approx 6.18\text{ GB}$, FP8 weights $\approx 3.09\text{ GB}$)
- **Total Session Budget:** `12.5 min` elapsed, **`1.00 CU`** burned (`CreditGuard` automatically released the GPU via `runtime.unassign()` upon completion → `0 CU/hr` idle waste).

---

## 1. End-to-End Correctness & Quantization Guardrail
All 4 production verification layers passed on **both** `00_baseline_bf16` and `05_fp8_weights_and_kv`:
- **Layer 1 (`/health` & `/v1/models`):** PASS
- **Layer 2 (Non-streaming + SSE Streaming):** PASS (`TTFT = 57.8 ms` BF16 → `39.7 ms` FP8)
- **Layer 3 (Quantization Correctness Guardrail — Arithmetic `17 * 23 = 391` + Strict JSON):** **PASS on FP8!**
- **Layer 4 (Prometheus `/metrics` KV & Scheduler Gauges):** PASS

---

## 2. Headline Results — `balanced_chat` (BF16 vs. FP8 Weights + FP8 KV Cache)

| Experiment | Concurrency | Output tok/s | vs BF16 | TTFT p95 (ms) | TPOT p95 (ms) | ITL p99 (ms) | KV Peak % | Est. Cloud \$/1M\* | Colab CU/1M | SLO |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `00_baseline_bf16` | `C = 1` | 38.5 | baseline | 42.1 | **25.8** *(80.0% MBU)* | 27.1 | 0.0% | \$5.77 | 34.78 | PASS |
| `05_fp8_weights_and_kv` | `C = 1` | **59.7** | **+55.1%** | **32.5** | **16.6** | **19.4** | 0.0% | \$3.72 | 22.43 | PASS |
| `00_baseline_bf16` | `C = 8` | 286.9 | baseline | 111.4 | 26.6 | 32.6 | 0.3% | \$0.77 | 4.67 | PASS |
| `05_fp8_weights_and_kv` | `C = 8` | **444.0** | **+54.8%** | **80.2** | **17.0** | **20.4** | 0.1% | \$0.50 | 3.02 | PASS |
| `00_baseline_bf16` | `C = 24` | 763.8 | baseline | 199.8 | 28.6 | 38.7 | 0.9% | \$0.29 | 1.75 | PASS |
| `05_fp8_weights_and_kv` | `C = 24` | **1,154.9** | **+51.2%** | **153.3** | **18.2** | **22.9** | **0.4%** | **\$0.19** | **1.16** | PASS |

_\*Reference L4 cloud pricing = `\$0.80/hr`; Colab Pro+ L4 burn = `4.82 CU/hr`. SLOs: `TTFT p95 <= 500 ms`, `TPOT p95 <= 35 ms`, `0` errors, `0` preemptions._

---

## 3. Roofline & Production Post-Mortem

1. **Roofline MBU Validation (`80.0%` of Peak GDDR6 Bandwidth!):**
   - At `C = 1`, BF16 `TPOT = 25.8 ms` implies $\text{BW}_{\text{eff}} = 6.18\text{ GB} / 0.0258\text{ s} = \mathbf{0.24\text{ TB/s}}$ (**80.0% MBU** of L4's `0.30 TB/s` spec — hitting the physical memory-bandwidth wall!).
   - Enabling `--quantization=fp8 --kv-cache-dtype=fp8` dropped `C = 1` TPOT by **35.7%** (`25.8 → 16.6 ms`), boosted `C = 24` throughput by **+51.2%** (`763.8 → 1,154.9 tok/s`), cut `KV Peak %` by **55.6%** (`0.9% → 0.4%`), and dropped unit serving cost to **\$0.19 / 1M goodput tokens** — **24% cheaper per million tokens than our Run 001 A100 BF16 baseline (`\$0.25/1M`)!**
2. **Real Production Defect Caught & Fixed (`--max-model-len=4096` Context Rejection):**
   - `shared_prefix_rag` (`0%` goodput) and 25% of `mixed_long_prefill` (`75%` goodput) returned HTTP 400 because `CREDIT_SAVER_MODE` capped `--max-model-len=4096` while the synthetic RAG/log prompts tokenized slightly above `4,096` tokens.
   - **Remediation applied for Run 003 (Tesla T4):** Sized synthetic RAG/log prompts to `~2,000–2,400` tokens, raised default `MAX_MODEL_LEN = 8192`, surfaced HTTP error samples directly in sweep logs, and added `VLLM_USE_FLASHINFER_SAMPLER=0` to eliminate the `248s` first-boot FlashInfer sampler JIT delay.

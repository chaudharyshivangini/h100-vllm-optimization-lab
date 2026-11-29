# Hardware Benchmark Ledger

Every significant real-GPU serving run is logged here with full hardware fingerprints, exact vLLM flags, latency distributions (P50/P95/P99), roofline utilization (MBU/MFU), unit economics (`$/1M Goodput Tokens`), and engineering post-mortems.

| Date (UTC) | Hardware SKU | Model | Experiment(s) | Headline Measured Win | Key Systems Finding | Full Report |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-28 | `NVIDIA A100-SXM4-80GB` (SM80) | `Qwen/Qwen2.5-7B-Instruct` | `00_baseline_bf16` | **2,458.4 tok/s** (`C=32`, **\$0.25/1M**) | **73.2% MBU** at C=1 (10.2ms TPOT); **25.4× batch scaling**; caught 262.6s FlashInfer JIT cold-start & 47.4ms P99 ITL stall | [Run 001](runs/2026-11-28_a100_sxm4_80gb_baseline.md) |
| 2026-11-28 | `NVIDIA L4 24GB` (SM89) | `Qwen/Qwen2.5-3B-Instruct` | `00` → `05_fp8_weights_and_kv` | **1,154.9 tok/s** (**+51.2% FP8**, **\$0.19/1M**) | **80.0% MBU** on BF16; FP8 cut TPOT `-36.4%`, halved KV peak (`0.9%→0.4%`), passed 4/4 correctness gates, auto-disconnected (`1.00 CU`) | [Run 002](runs/2026-11-28_l4_24gb_fp8_ablation.md) |
| 2026-11-29 | `NVIDIA Tesla T4 16GB` (SM75) | `Qwen/Qwen2.5-3B-Instruct` | `00` → `02_chunked_prefill` → `03_prefix_caching` | **23.9× faster TTFT** & **+675.4% tok/s** (`APC=97.7%`) | Copy-on-Write APC slashed KV peak **10.7×** (`25.6%→2.4%`); Chunked Prefill cut **ITL p99 -52.3%** (`2.55s→1.22s`); `0.37 CU` + Drive archive + auto-disconnect | [Run 003](runs/2026-11-29_t4_16gb_prefix_caching_chunked_prefill.md) |
| _Next_ | `NVIDIA H100 SXM5 80GB` (SM90) | `Qwen/Qwen2.5-14B-Instruct` | `00` → `05_fp8_weights_and_kv` | _Planned_ | Heavy `14B` `C=1..128` + `compute_kv_stress` Hopper `3.35 TB/s` HBM3 & `1,979 TFLOPS` FP8 validation | — |

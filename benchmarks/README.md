# Hardware Benchmark Ledger

Every significant real-GPU serving run is logged here with full hardware fingerprints, exact vLLM flags, latency distributions (P50/P95/P99), roofline utilization (MBU/MFU), unit economics (`$/1M Goodput Tokens`), and engineering post-mortems.

| Date (UTC) | Hardware SKU | Model | Experiment(s) | Peak SLO Goodput | Key Finding | Full Report |
| --- | --- | --- | --- | ---: | --- | --- |
| 2026-11-28 | `NVIDIA A100-SXM4-80GB` (SM80) | `Qwen/Qwen2.5-7B-Instruct` | `00_baseline_bf16` | **2,458.4 tok/s** (`C=32`, \$0.25/1M) | 73.2% MBU at C=1 (10.2ms TPOT); 25.4× batch scaling; caught 262.6s FlashInfer JIT cold-start & 47.4ms P99 ITL stall | [Run 001](runs/2026-11-28_a100_sxm4_80gb_baseline.md) |
| 2026-11-28 | `NVIDIA L4 24GB` (SM89) | `Qwen/Qwen2.5-3B-Instruct` | `00_baseline_bf16` → `05_fp8_weights_and_kv` | **1,154.9 tok/s** (`C=24`, **\$0.19/1M**) | **80.0% MBU** on BF16; **FP8 Weights+KV boosted throughput +51.2%**, cut TPOT `-36.4%`, halved KV peak (`0.9%→0.4%`), passed 4/4 correctness gates, auto-disconnected at `1.00 CU` | [Run 002](runs/2026-11-28_l4_24gb_fp8_ablation.md) |
| _Next_ | `NVIDIA H100 SXM5 80GB` (SM90) | `Qwen/Qwen2.5-3B` / `7B` | `00` → `05_fp8_weights_and_kv` | _Planned_ | Full Hopper `3.35 TB/s` HBM3 + 2× FP8 Tensor Core + fixed RAG/Chunked Prefill workloads | — |

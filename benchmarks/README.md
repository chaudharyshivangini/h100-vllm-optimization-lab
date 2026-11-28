# Hardware Benchmark Ledger

Every significant real-GPU serving run is logged here with full hardware fingerprints, exact vLLM flags, latency distributions (P50/P95/P99), roofline utilization (MBU/MFU), unit economics (`$/1M Goodput Tokens`), and engineering post-mortems.

| Date (UTC) | Hardware SKU | Model | Experiment(s) | Peak SLO Goodput | Key Finding | Full Report |
| --- | --- | --- | --- | ---: | --- | --- |
| 2026-11-28 | `NVIDIA A100-SXM4-80GB` (SM80) | `Qwen/Qwen2.5-7B-Instruct` | `00_baseline_bf16` | **2,458.4 tok/s** (`C=32`, \$0.25/1M) | 73.2% MBU at C=1 (10.2ms TPOT); 25.4× batch scaling; caught 262.6s FlashInfer JIT cold-start & 47.4ms P99 ITL stall | [Run 001](runs/2026-11-28_a100_sxm4_80gb_baseline.md) |
| _Next_ | `NVIDIA L4 24GB` (SM89) | `Qwen/Qwen2.5-3B-Instruct` | `00` → `05_fp8_weights_and_kv` | _Pending_ | End-to-end Chunked Prefill + Prefix Caching + FP8 Weights & KV Cache ablation | — |
| _Planned_ | `NVIDIA H100 SXM5 80GB` (SM90) | `Qwen/Qwen2.5-7B-Instruct` | `00` → `05_fp8_weights_and_kv` | _Pending_ | Hopper 2× FP8 Tensor Core & 3.35 TB/s HBM3 roofline validation | — |

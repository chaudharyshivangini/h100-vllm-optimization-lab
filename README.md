# H100 + vLLM End-to-End Baseline & Optimization Lab

A complete, runnable **end-to-end test harness, benchmark suite, and learning lesson** for serving LLMs on NVIDIA H100 GPUs with vLLM.

Start by reading **[LESSON.md](LESSON.md)** for the full step-by-step curriculum.

## Project Layout

```text
h100-vllm-optimization-lab/
├── LESSON.md                     # Structured learning lesson (Modules 0–6)
├── configs/
│   └── experiments.yaml          # Baseline + 5 progressive optimization profiles
├── scripts/
│   ├── check_h100_env.sh         # Pre-flight H100 GPU/CUDA/vLLM hardware fingerprint
│   ├── launch_vllm.py            # Launches vLLM for any experiment profile & explains every flag
│   └── run_local_demo.sh         # Runs a complete baseline vs optimized lab locally (no GPU required)
├── src/vllm_lab/
│   ├── client.py                 # Async OpenAI streaming client (exact TTFT, TPOT/ITL, E2E latency)
│   ├── workloads.py              # 3 workloads: balanced_chat, shared_prefix_rag, mixed_long_prefill
│   ├── metrics_scraper.py        # Scrapes vLLM Prometheus /metrics + nvidia-smi during load
│   ├── runner.py                 # E2E benchmark orchestrator (warmup -> sweep -> SLO goodput -> JSON)
│   ├── compare.py                # Compares baseline vs optimized JSON results + bottleneck diagnosis
│   └── mock_vllm_server.py       # H100 physics simulator for practicing locally without a GPU
└── tests/
    └── test_e2e_vllm.py          # Pytest E2E suite (health, streaming, determinism, SLOs, telemetry)
```

## Quickstart 0: Run on Real GPU Hardware in Google Colab (Recommended!)

A **fully self-contained Google Colab notebook** is ready at **[notebooks/H100_vLLM_Optimization_Lab.ipynb](notebooks/H100_vLLM_Optimization_Lab.ipynb)**:

1. Open [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → select `notebooks/H100_vLLM_Optimization_Lab.ipynb`.
2. Click **Runtime → Change runtime type → Hardware accelerator → H100 GPU** *(automatically adapts if you select A100 or L4)*.
3. Run cells top-to-bottom:
   - Fingerprints your GPU (SM90 Hopper check, VRAM, CUDA, `nvidia-smi`)
   - Installs `vllm` and launches `vllm serve` in the background with clean GPU memory cleanup between runs
   - Executes the 4-layer E2E test suite (including **FP8 quantization correctness guardrails**)
   - Benchmarks `00_baseline_bf16` → `02_chunked_prefill` → `03_prefix_caching` → `05_fp8_weights_and_kv`
   - Renders the comparison table, bottleneck diagnosis, and Matplotlib scaling charts!

## Quickstart 1: Practice Locally Right Now (macOS / No GPU)

Run the end-to-end demo script (uses `mock_vllm_server.py` simulating H100 prefill/decode physics):

```bash
bash scripts/run_local_demo.sh
```

## Quickstart 2: Run on an NVIDIA H100 Node

1. **Install dependencies on your H100 machine**:
   ```bash
   pip install -r requirements.txt
   # Install vLLM if not already present (CUDA 12.x):
   # pip install vllm
   ```

2. **Fingerprint your H100 hardware**:
   ```bash
   bash scripts/check_h100_env.sh
   ```

3. **Terminal 1 — Launch the Baseline vLLM Server**:
   ```bash
   python3 scripts/launch_vllm.py --experiment 00_baseline_bf16
   ```

4. **Terminal 2 — Run the E2E Functional & SLO Test Suite**:
   ```bash
   PYTHONPATH=src pytest -v tests/test_e2e_vllm.py
   ```

5. **Terminal 2 — Run the Concurrency Sweep Benchmark**:
   ```bash
   PYTHONPATH=src python3 -m vllm_lab.runner \
     --experiment 00_baseline_bf16 \
     --workload balanced_chat \
     --concurrencies 1,8,32,64
   ```

6. **Step Up the Optimization Ladder & Compare**:
   Repeat steps 3–5 for `01_kv_memory_tuned`, `02_chunked_prefill`, `03_prefix_caching`, `04_fp8_hopper`, and `05_fp8_weights_and_kv`, then compare everything against your baseline:
   ```bash
   PYTHONPATH=src python3 -m vllm_lab.compare results/*.json
   ```

# Roofline Modeling, Systems Profiling & Queueing Theory Reference

This technical reference formalizes the first-principles models used throughout this benchmark suite:
1. **Hardware Roofline, Critical Batch Size ($B^*$) & GQA KV-Cache Geometry**
2. **Controlled Systems Ablation Discipline & 4-Regime Profiling Attribution**
3. **Open-Loop Poisson Queueing (Little's Law $L = \lambda W$) & Serving Unit Economics**

---

## 1. Roofline Model, Arithmetic Intensity & Critical Batch Size ($B^*$)

For a dense Transformer with $P$ parameters, weight precision $b_w \in \{2\text{ (BF16)},\, 1\text{ (FP8)}\}$ bytes, batch size $B$, and context length $S$, the GPU **machine balance (ridge point)** is:

$$I^* = \frac{F_{\text{peak}}}{\text{BW}_{\text{HBM}}} \quad [\text{FLOP/byte}]$$

- **Prefill ($T = BS$ tokens, GEMM):**
  $$I_{\text{prefill}} \approx \frac{2BS}{b_w} \gg I^* \quad\Longrightarrow\quad \text{Compute-bound}, \quad t_{\text{prefill}} \ge \frac{2PBS}{F_{\text{peak}}}$$
- **Decode ($T = B$ tokens, GEMV / batched-GEMM):**
  $$I_{\text{decode}}(B) = \frac{2PB}{b_w P + B S M_{\text{KV}}} \le \frac{2B}{b_w} \quad\Longrightarrow\quad \text{BW-bound for } B < B^*, \quad \text{TPOT} \ge \frac{b_w P + B S M_{\text{KV}}}{\text{BW}_{\text{HBM}}}$$
- **Critical Batch Size $B^*$** (weight-dominated decode ridge where $I_{\text{decode}}(B^*) = I^*$):
  $$B^* = \frac{b_w}{2} \cdot \frac{F_{\text{peak}}}{\text{BW}_{\text{HBM}}}$$

| GPU Architecture & Precision | Peak Bandwidth | Peak Tensor TFLOPS | Ridge $I^*$ (FLOP/B) | Critical Batch $B^*$ |
| :--- | :---: | :---: | :---: | :---: |
| **Tesla T4 (`SM75`, FP16)** | 0.32 TB/s | 65 TFLOPS | 203.1 | 203 seqs |
| **NVIDIA L4 (`SM89`, BF16 / FP8)** | 0.30 TB/s | 121 / 242 TFLOPS | 403 / 807 | 403 seqs |
| **A100-SXM4-80GB (`SM80`, BF16)** | 2.04 TB/s | 312 TFLOPS | 152.9 | 153 seqs |
| **RTX PRO 6000 Blackwell (`SM120`, BF16 / FP8)** | 1.60 TB/s | 504 / 2,000 TFLOPS | 315 / 1,250 | 315 / 625 seqs |
| **H100 SXM5 (`SM90`, BF16 / FP8)** | 3.35 TB/s | 989 / 1,979 TFLOPS | 295 / 591 | 295 seqs |

### Exact Per-Token KV-Cache Footprint (Grouped-Query Attention)

$$M_{\text{KV}} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times b_{\text{kv}} \quad [\text{bytes/token}]$$

| Model (GQA Ratio) | $(n_L, n_{\text{kv}}, d_{\text{head}})$ | BF16 ($b_{\text{kv}}=2$) | FP8 ($b_{\text{kv}}=1$) | 8K-ctx Seq (BF16 $\to$ FP8) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B-Instruct`** (8:1) | $(36, 2, 128)$ | **36 KiB/tok** | **18 KiB/tok** | 288 MiB $\to$ **144 MiB** |
| **`Qwen2.5-7B-Instruct`** (7:1) | $(28, 4, 128)$ | **56 KiB/tok** | **28 KiB/tok** | 448 MiB $\to$ **224 MiB** |
| **`Qwen2.5-14B-Instruct`** (5:1) | $(48, 8, 128)$ | **192 KiB/tok** | **96 KiB/tok** | 1.50 GiB $\to$ **768 MiB** |
| **`Qwen2.5-32B-Instruct`** (5:1) | $(64, 8, 128)$ | **256 KiB/tok** | **128 KiB/tok** | 2.00 GiB $\to$ **1.00 GiB** |

Maximum concurrent sequences before KV preemption:

$$C_{\max} = \left\lfloor \frac{u V_{\text{GPU}} - V_W - V_{\text{overhead}}}{S \cdot M_{\text{KV}}} \right\rfloor \propto \frac{1}{b_{\text{kv}}}$$

---

## 2. Controlled Systems Ablation Invariants & 4-Regime Profiling

### Five Mandatory Production Benchmarking Invariants
1. **Synchronous Telemetry Sync:** Await the initial Prometheus `/metrics` snapshot *before* dispatching load, and offload `nvidia-smi` polling via `asyncio.to_thread` so the async load generator never stalls.
2. **Warmup & Priming Separation:** Exclude JIT compilation, KV block allocation, CUDA graph capture, and initial prefix priming from timed latency distributions.
3. **CUDA Graph Coverage:** Verify `--enforce-eager` is disabled in production and decode batch sizes span the target sweep.
4. **Cold-Start JIT Accounting:** Track kernel JIT startup overhead (`VLLM_USE_FLASHINFER_SAMPLER=0` vs. default) separately from steady-state serving latency.
5. **Zero-Preemption SLO Gate:** Valid production operating points require `vllm:num_preemptions_total` delta == `0`.

### 4-Regime Bottleneck Attribution Matrix

| Regime | Command / Metric | Proof Criteria |
| :--- | :--- | :--- |
| **Compute-Bound** | `nvidia-smi dmon -s pucm -d 1` + `vllm:time_to_first_token_seconds` | `sm >= 85%`, power near TDP; TTFT scales linearly with prefill tokens. |
| **HBM / GDDR BW-Bound** | `nvidia-smi dmon -s pucm -d 1` + `vllm:time_per_output_token_seconds` | High MBU (`70–87%`) at low $C$; TPOT tracks $(V_W + B S M_{\text{KV}}) / \text{BW}_{\text{mem}}$. |
| **KV-Cache-Bound** | `vllm:kv_cache_usage_perc`, `vllm:num_preemptions_total`, `vllm:num_requests_waiting` | KV usage `> 90%`, `waiting_peak > 0`, or `preemptions > 0` causing throughput regression. |
| **CPU / Scheduler-Bound** | `nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o vllm_trace -- vllm serve ...` | >200µs GPU timeline bubbles between decode kernels (`--enforce-eager` vs. CUDA Graphs). |

---

## 3. Open-Loop Queueing Theory (Little's Law) & Serving Unit Economics

### Eliminating Coordinated Omission
Closed-loop concurrency sweeps (`C = 1, 8, 32, 128`) suffer from **coordinated omission**: when the server stalls, fixed client workers pause before issuing the next request, under-reporting tail queue buildup. Open-loop **Poisson load testing** dispatches requests independently with exponential inter-arrival times ($\Delta t \sim \mathrm{Exp}(\lambda)$) and cross-validates **Little's Law ($L = \lambda W$)** directly against Prometheus:
- **Waiting queue:** $L_{\text{wait}} = \lambda W_{\text{queue}}$ (`vllm:num_requests_waiting`)
- **Active system occupancy:** $L_{\text{sys}} = \lambda W_{\text{e2e}}$ (`vllm:num_requests_running + vllm:num_requests_waiting`)

### Effective Goodput Unit Economics

$$T_{\text{good}} \approx T_{\text{out}} \cdot \frac{\text{goodput\_pct}}{100}, \qquad \text{Cost}_{\$/1\text{M}} = \frac{P_{\text{hr}} \times 10^6}{3600 \cdot T_{\text{good}}}, \qquad \text{Cost}_{\text{CU}/1\text{M}} = \frac{R_{\text{CU}} \times 10^6}{3600 \cdot T_{\text{good}}}$$

### Production Readiness Review Criteria

| Criterion | Production Acceptance Standard |
| :--- | :--- |
| **1. Baseline Reproducibility** | Exact GPU SKU, driver/CUDA/vLLM versions, explicit `--no-enable-*` flags, warmup excluded. |
| **2. Tail Latency Rigor** | Full P50 / P95 / P99 TTFT, TPOT, and ITL under both closed-loop saturation and open-loop Poisson $\lambda$. |
| **3. Quantization Integrity** | Deterministic greedy guardrails + full accuracy evaluation (`lm-eval`) pass with zero NaN or loop regressions. |
| **4. Roofline & Telemetry Attribution** | Every latency/throughput delta linked directly to MBU/MFU bounds and Prometheus `/metrics`. |
| **5. Cost-Goodput Frontier** | Evaluates `$/1M Goodput Tokens` under latency SLOs across candidate GPU SKUs to select the Pareto-optimal hardware. |

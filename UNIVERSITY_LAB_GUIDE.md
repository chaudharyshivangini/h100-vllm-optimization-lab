# Graduate Systems Lab Companion (MIT 6.5940 · CMU 10-714 · Stanford CS336)

This companion elevates the **H100 + vLLM Optimization Lab** to graduate-level systems engineering rigor across three pillars:
1. **MIT 6.5940 / 6.172**: Hardware Roofline, Critical Batch Size ($B^*$), GQA KV-Cache Math & Quantitative Problem Sets.
2. **CMU 15-418 / 10-714**: Controlled Systems Ablations, Autograder Checkpoints & 4-Regime Profiling Attribution.
3. **Stanford CS336 / CS229S**: Open-Loop Queueing Theory (Little's Law), Serving Unit Economics (`$/1M` & `CU/1M` Goodput Tokens), and a 100-Point Lab Report Rubric.

---

## Part 1 — MIT 6.5940 / 6.172: Roofline, Arithmetic Intensity & KV-Cache Math

For a dense Transformer with $P$ parameters, weight precision $b_w \in \{2\text{ (BF16)},\, 1\text{ (FP8)}\}$ bytes, batch size $B$, and context length $S$, the GPU **machine balance (ridge point)** is:

$$I^* = \frac{F_{\text{peak}}}{\text{BW}_{\text{HBM}}} \quad [\text{FLOP/byte}]$$

- **Prefill ($T = BS$ tokens, GEMM):**
  $$I_{\text{prefill}} \approx \frac{2BS}{b_w} \gg I^* \quad\Longrightarrow\quad \text{Compute-bound}, \quad t_{\text{prefill}} \ge \frac{2PBS}{F_{\text{peak}}}$$
- **Decode ($T = B$ tokens, GEMV / batched-GEMM):**
  $$I_{\text{decode}}(B) = \frac{2PB}{b_w P + B S M_{\text{KV}}} \le \frac{2B}{b_w} \quad\Longrightarrow\quad \text{BW-bound for } B < B^*, \quad \text{TPOT} \ge \frac{b_w P + B S M_{\text{KV}}}{\text{BW}_{\text{HBM}}}$$
- **Critical Batch Size $B^*$** (weight-dominated decode ridge where $I_{\text{decode}}(B^*) = I^*$):
  $$B^* = \frac{b_w}{2} \cdot \frac{F_{\text{peak}}}{\text{BW}_{\text{HBM}}}$$

| GPU & Precision | $\text{BW}_{\text{HBM}}$ | $F_{\text{peak}}$ | Ridge $I^*$ (FLOP/B) | Critical Batch $B^*$ |
| :--- | :---: | :---: | :---: | :---: |
| **A100-SXM4-80GB (BF16)** | 2.04 TB/s | 312 TFLOPS | **152.9** | **153 seqs** |
| **H100 SXM5 (BF16)** | 3.35 TB/s | 989 TFLOPS | **295.2** | **295 seqs** |
| **H100 SXM5 (FP8)** | 3.35 TB/s | 1,979 TFLOPS | **590.7** | **295 seqs** |

> **MIT 6.5940 Insight:** Hopper FP8 halves $b_w$ and doubles $F_{\text{peak}}$ simultaneously, delivering up to $2\times$ speedup in **both** memory-bound decode and compute-bound prefill while keeping $B^* \approx 295$ invariant!

### Exact Per-Token KV-Cache Footprint (Grouped-Query Attention)

$$M_{\text{KV}} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times b_{\text{kv}} \quad [\text{bytes/token}]$$

| Model (GQA) | $(n_L, n_{\text{kv}}, d_{\text{head}})$ | BF16 ($b_{\text{kv}}=2$) | FP8 ($b_{\text{kv}}=1$) | 8K-ctx Seq (BF16 $\to$ FP8) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B-Instruct`** (7:1) | $(28, 4, 128)$ | **56 KiB/tok** (57,344 B) | **28 KiB/tok** | 448 MiB $\to$ **224 MiB** |
| **`Qwen2.5-3B-Instruct`** (8:1) | $(36, 2, 128)$ | **36 KiB/tok** (36,864 B) | **18 KiB/tok** | 288 MiB $\to$ **144 MiB** |

Maximum concurrent sequences before KV preemption:

$$C_{\max} = \left\lfloor \frac{u V_{\text{GPU}} - V_W - V_{\text{overhead}}}{S \cdot M_{\text{KV}}} \right\rfloor \propto \frac{1}{b_{\text{kv}}}$$

### MIT Problem Set (Anchored to Your Real A100-SXM4-80GB Baseline!)

Using your measured `Qwen2.5-7B-Instruct` BF16 ($P = 7.62\text{B}$, $V_W = 15.23\text{ GB} \approx 14.18\text{ GiB}$) A100 run (`C=1 TPOT = 10.2 ms`, `C=32 throughput = 2,458.4 tok/s`):

1. **MBU vs. MFU Proof:**
   - Effective HBM bandwidth at $C=1$: $\text{BW}_{\text{eff}} = V_W / \text{TPOT}_1 = 15.23\text{ GB} / 0.0102\text{ s} \approx \mathbf{1.49\text{ TB/s}}$ (**73.2% MBU** vs. 7.47 ms theoretical floor).
   - Implied $\text{TPOT}_{32} = 32 / 2458.4 = \mathbf{13.02\text{ ms}}$ (**78.4% batch scaling efficiency**).
   - Model FLOPs Utilization at $C=32$: $\text{MFU}_{32} = \frac{2P \cdot 2458.4}{312 \times 10^{12}} \approx \mathbf{12.0\%}$ — proving $C=32 \ll B^*=153$ is still deeply **memory-bandwidth-bound**!
2. **KV Preemption Boundary:** With $V_{\text{GPU}} = 74.5\text{ GiB}$ and $V_{\text{overhead}} = 4\text{ GiB}$ at $S=8192$, verify $C_{\max}$ rises from **103** (`00_baseline_bf16`, $u=0.85$) $\to$ **115** (`01_kv_memory_tuned`, $u=0.92$) $\to$ **262** (`05_fp8_weights_and_kv`, or **524** at $S=4096$).
3. **A100 $\to$ H100 Projection:** Holding $\eta_{\text{BW}} = 73.2\%$ constant, project H100 SXM5 `C=1 TPOT`:
   - BF16: $15.23 / (0.732 \times 3350) \approx \mathbf{6.2\text{ ms}}$
   - FP8: $7.62 / (0.732 \times 3350) \approx \mathbf{3.1\text{ ms}}$

---

## Part 2 — CMU 15-418 / 10-714: Systems Ablations, Checkpoints & Profiling

### Five Mandatory Systems Invariants
1. **Synchronous Telemetry Sync:** Await initial `/metrics` snapshot *before* dispatching load, and offload `nvidia-smi` via `asyncio.to_thread` so the load generator never stalls.
2. **Warmup Exclusion:** Exclude JIT, KV block allocation, and CUDA graph capture warmup across every swept concurrency.
3. **CUDA Graph Coverage:** Verify `--enforce-eager` is off and decode batch sizes (`1..64`) are captured in startup logs.
4. **Attention Backend JIT Accounting:** Compare cold-start boot time (`VLLM_ATTENTION_BACKEND=FLASH_ATTN` vs. `FLASHINFER` JIT) separately from steady-state P95 TTFT.
5. **Zero-Preemption Invariant:** Valid SLO operating points require `vllm:num_preemptions_total` delta == `0`.

### CMU Autograder Checkpoints
- **Checkpoint 1 (Continuous Batching Scaling):** On `balanced_chat` (`C=1 -> 32`), verify `out_tps(32) >= 6.0 * out_tps(1)`, `tpot_p95 <= 35 ms`, `preemptions == 0`.
- **Checkpoint 2 (Chunked Prefill ITL Isolation):** Sweep `--max-num-batched-tokens` (`512`, `2048`, `8192`) on `mixed_long_prefill`; verify `itl_p99 <= 0.60 * baseline_itl_p99` while keeping `goodput >= 95%`.
- **Checkpoint 3 (Prefix Caching Hit-Rate Gate):** Prime `shared_prefix_rag` with `--enable-prefix-caching`; verify `prefix_cache_hit_rate_pct >= 80%`, `ttft_p95 <= 0.50 * apc_off_ttft_p95`, and correctness tests pass.

### 4-Regime Profiling Attribution Checklist

| Regime | Command / Metric | Proof Criteria |
| :--- | :--- | :--- |
| **Compute-Bound** | `nvidia-smi dmon -s pucm -d 1` + `vllm:time_to_first_token_seconds` | `sm >= 85%`, power near TDP; TTFT scales linearly with prefill tokens. |
| **HBM-Bound** | `nvidia-smi dmon -s pucm -d 1` + `vllm:time_per_output_token_seconds` | `mem >= 75%`, `sm < 50%` at low $C$; TPOT tracks $(V_W + B S M_{\text{KV}}) / \text{BW}_{\text{HBM}}$. |
| **KV-Bound** | `vllm:kv_cache_usage_perc`, `vllm:num_preemptions_total`, `vllm:num_requests_waiting` | KV usage `> 90%`, `waiting_peak > 0`, or `preemptions > 0` with bimodal ITL spikes. |
| **Scheduler-Bound** | `nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o vllm_trace -- vllm serve ...` | >200µs GPU timeline bubbles between decode kernels, low `sm%`/`mem%`, rising queue time. |

---

## Part 3 — Stanford CS336 / CS229S: Queueing Rigor, Economics & Grading Rubric

### Closed-Loop vs. Open-Loop Poisson Arrivals & Little's Law
Closed-loop concurrency sweeps (`C = 1, 8, 32`) suffer from **coordinated omission**: when the server stalls, client workers wait before sending the next request, masking real queue buildup. Production load testing dispatches requests as an open-loop **Poisson process** ($\Delta t \sim \mathrm{Exp}(\lambda)$) and checks **Little's Law ($L = \lambda W$)** directly against Prometheus:
- **Waiting queue:** $L_{\text{wait}} = \lambda W_{\text{queue}}$ (`vllm:num_requests_waiting` $\leftrightarrow$ queueing delay inside TTFT).
- **Running batch:** $L_{\text{run}} = \lambda W_{\text{service}}$ (`vllm:num_requests_running` $\leftrightarrow$ prefill + decode residence time).

### Serving Unit Economics (Cost per 1M Goodput Output Tokens)

$$T_{\text{good}} \approx T_{\text{out}} \cdot \frac{\text{goodput\_pct}}{100}, \qquad \text{Cost}_{\$/1\text{M}} = \frac{P_{\text{hr}} \times 10^6}{3600 \cdot T_{\text{good}}}, \qquad \text{Cost}_{\text{CU}/1\text{M}} = \frac{R_{\text{CU}} \times 10^6}{3600 \cdot T_{\text{good}}}$$

*Key Stanford Lesson:* An H100 only beats an L4 or A100 on **$/1M Goodput Tokens** when your traffic $\lambda$ + FP8 keeps $T_{\text{good}}$ high enough to amortize the higher hourly GPU rate!

### 100-Point Graduate Lab Report Rubric

| Criterion (20 pts each) | Full-Credit Standard | Reflection Question |
| :--- | :--- | :--- |
| **1. Baseline Reproducibility** | GPU SKU, CUDA/vLLM versions, explicit `--no-enable-*` flags, warmup excluded. | *Could a peer reproduce your `00_baseline_bf16` within $\pm 3\%$ from logs alone?* |
| **2. Statistical Rigor** | P50/P95/P99 across concurrency or open-loop $\lambda$ sweep, zero errors. | *At what load did P99 diverge from P50, and how does $L = \lambda W$ explain it?* |
| **3. Quantization Integrity** | Greedy math + JSON + task guardrails pass with zero NaN/loop regressions on FP8. | *Did any output drift appear when enabling `--quantization fp8` or `--kv-cache-dtype fp8`?* |
| **4. Bottleneck Attribution** | Links every gain to roofline MBU/MFU and `/metrics` (`kv_cache`, `preemptions`, APC). | *Did the flag relieve compute, HBM bandwidth, or KV capacity—and what metric proves it?* |
| **5. Cost-Goodput Frontier** | Computes `$/1M` & `CU/1M` goodput tokens under SLO; selects Pareto-optimal GPU SKU. | *Is H100 cost-justified at your traffic level, or does L4/A100 win on unit economics?* |

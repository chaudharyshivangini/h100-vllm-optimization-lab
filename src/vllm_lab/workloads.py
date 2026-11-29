"""
Deterministic synthetic workload generators for controlled vLLM bottleneck isolation.

Each workload is crafted to expose a specific serving bottleneck:
- balanced_chat:      General mixed chat baseline (medium prompts, medium decode).
- shared_prefix_rag:  Long shared system prompt + RAG context (highlights Prefix Caching).
- mixed_long_prefill: Interleaves long prompts with short decodes (highlights Chunked Prefill).
- compute_kv_stress:  Unique long prompts saturating compute and KV-cache capacity.
- sharegpt_bursty:    Bimodal/trimodal production traffic mix (short chat, medium coding/analysis,
                      and bursty long-context RAG/log dumps with distinct max_tokens).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

WORKLOAD_NAMES: tuple[str, ...] = (
    "balanced_chat",
    "shared_prefix_rag",
    "mixed_long_prefill",
    "compute_kv_stress",
    "sharegpt_bursty",
)


@dataclass(frozen=True)
class PromptSample:
    request_id: str
    messages: list[dict[str, str]]
    max_tokens: int
    tag: str = "standard"


SHARED_SYSTEM_DOCS = (
    "You are a senior distributed systems and GPU performance engineer. "
    "Use the following internal architecture handbook to answer questions accurately and concisely.\n\n"
    + "\n".join(
        f"[Section {i:02d}] H100 SXM5 nodes feature 80GB HBM3 at 3.35 TB/s bandwidth, "
        f"Hopper FP8 Tensor Cores with 1979 TFLOPS dense throughput, and 900 GB/s NVLink 4.0 "
        f"interconnects. PagedAttention partitions KV cache into fixed-size blocks to eliminate "
        f"internal fragmentation and support copy-on-write prefix sharing across concurrent sequences."
        for i in range(1, 28)
    )
)

LONG_CONTEXT_FILLER = "\n".join(
    f"Log line {i:04d}: cluster=h100-prod-us-west node=gpu-{i%8} step={i*10} "
    f"kv_cache_blocks_used={120 + (i % 50)} prefill_tokens={512 + (i % 256)} status=OK"
    for i in range(1, 65)
)


def build_workload(workload_name: str, num_requests: int, max_tokens: int = 128) -> list[PromptSample]:
    """Generate a deterministic list of prompts for the requested workload profile."""
    samples: list[PromptSample] = []

    if workload_name == "balanced_chat":
        topics = [
            "Explain why LLM decode is memory-bandwidth-bound on an H100 GPU.",
            "Compare PagedAttention to contiguous KV cache allocation in 3 bullet points.",
            "What is the difference between TTFT and TPOT in LLM serving SLOs?",
            "Why does increasing batch size improve GPU utilization during token decoding?",
            "Explain how FP8 Tensor Cores on Hopper accelerate both prefill and decode.",
            "When should you prefer Data Parallelism over Tensor Parallelism for an 8B model?",
        ]
        for i in range(num_requests):
            q = topics[i % len(topics)]
            samples.append(
                PromptSample(
                    request_id=f"chat-{i:04d}",
                    messages=[
                        {"role": "system", "content": "You are a concise GPU systems tutor."},
                        {"role": "user", "content": f"(Request #{i}) {q}"},
                    ],
                    max_tokens=max_tokens,
                    tag="balanced",
                )
            )
        return samples

    if workload_name == "shared_prefix_rag":
        questions = [
            "What is the HBM3 bandwidth of an H100 SXM5 according to the handbook?",
            "How does PagedAttention prevent internal KV cache fragmentation?",
            "What is the dense FP8 throughput of Hopper Tensor Cores?",
            "Why does NVLink 4.0 bandwidth matter for Tensor Parallelism?",
        ]
        for i in range(num_requests):
            q = questions[i % len(questions)]
            samples.append(
                PromptSample(
                    request_id=f"rag-{i:04d}",
                    messages=[
                        {"role": "system", "content": SHARED_SYSTEM_DOCS},
                        {"role": "user", "content": f"Question #{i}: {q}"},
                    ],
                    max_tokens=max_tokens,
                    tag="shared_prefix",
                )
            )
        return samples

    if workload_name == "mixed_long_prefill":
        for i in range(num_requests):
            if i % 4 == 0:
                # Heavy prefill request that can stall decode without chunked prefill
                samples.append(
                    PromptSample(
                        request_id=f"long-{i:04d}",
                        messages=[
                            {"role": "system", "content": "Summarize the key anomalies in the cluster logs."},
                            {
                                "role": "user",
                                "content": f"Batch #{i} unique logs:\n{LONG_CONTEXT_FILLER}\nSummarize in 2 sentences.",
                            },
                        ],
                        max_tokens=max(48, max_tokens // 2),
                        tag="long_prefill",
                    )
                )
            else:
                samples.append(
                    PromptSample(
                        request_id=f"short-{i:04d}",
                        messages=[
                            {"role": "system", "content": "Be brief and accurate."},
                            {"role": "user", "content": f"Request #{i}: List 5 facts about CUDA graphs."},
                        ],
                        max_tokens=max_tokens,
                        tag="short_decode",
                    )
                )
        return samples

    if workload_name == "compute_kv_stress":
        for i in range(num_requests):
            unique_logs = "\n".join(
                f"Req={i:04d} Line={j:03d} gpu=h100-sxm5 sm_clock=1980MHz hbm3_bw=3350GBs "
                f"kv_block={((i * 37 + j * 13) % 4096):04d} batch_tokens={2048 + ((i + j) % 512)} ok=true"
                for j in range(1, 55)
            )
            samples.append(
                PromptSample(
                    request_id=f"stress-{i:04d}",
                    messages=[
                        {"role": "system", "content": "Analyze GPU telemetry and summarize bottlenecks concisely."},
                        {"role": "user", "content": f"Telemetry dump #{i}:\n{unique_logs}\nGive a 3-point summary."},
                    ],
                    max_tokens=max_tokens,
                    tag="compute_kv_stress",
                )
            )
        return samples

    if workload_name == "sharegpt_bursty":
        rng = random.Random(42)
        short_queries = [
            "Summarize how PagedAttention reduces internal KV-cache fragmentation compared with contiguous slab allocation when serving concurrent variable-length chat sessions on a single datacenter GPU.",
            "Explain why autoregressive LLM decode is memory-bandwidth-bound at low batch sizes while prefill saturates Tensor Core FLOPS, and give the critical batch size formula.",
            "Compare FP8 dynamic per-tensor quantization with FP8 KV-cache compression in vLLM, focusing on VRAM savings, decode TPOT improvements, and potential numerical edge cases.",
            "How does CUDA Graph replay reduce per-token decode latency relative to eager Python execution in a 64-layer Transformer serving engine under steady batch concurrency?",
        ]
        medium_templates = [
            (
                "Review the following async vLLM client snippet and serving telemetry summary. "
                "Identify potential sources of coordinated omission, tail-latency amplification, "
                "or event-loop stalls during high-concurrency SSE streaming, and propose concrete "
                "fixes with expected P99 TTFT and ITL impact."
            ),
            (
                "Analyze this GPU inference deployment configuration for a 14B-to-32B parameter "
                "GQA Transformer serving mixed RAG and coding workloads. Calculate KV-cache bytes "
                "per token under BF16 vs FP8, estimate safe max_num_seqs headroom, and recommend "
                "chunked prefill batch budgets."
            ),
        ]
        filler_sentences = [
            "Continuous batching schedules newly arrived requests at every decode iteration so completed sequences release PagedAttention blocks immediately without waiting for stragglers.",
            "Chunked prefill caps per-step prefill tokens so long context ingestion overlaps with active decode batches instead of freezing inter-token latency for interactive users.",
            "Open-loop Poisson load generation dispatches requests at exponential inter-arrival intervals so queue buildup follows Little's Law without masking saturation behind client backpressure.",
            "Prefix caching hashes fixed-size KV blocks along shared system instructions and retrieved knowledge passages, converting repeated prompt prefill into near-zero-cost block table lookups.",
            "Hardware roofline analysis compares arithmetic intensity against the compute-to-bandwidth ridge point to verify whether a serving regime is memory-bound or Tensor-Core-bound.",
        ]

        def _fit_words(system_text: str, prefix_text: str, target_total_words: int, req_idx: int, mode: str) -> str:
            sys_words = len(system_text.split())
            user_target = max(16, target_total_words - sys_words)
            chunks: list[str] = [prefix_text]
            step = 0
            while len(" ".join(chunks).split()) < user_target:
                if mode == "long":
                    chunks.append(
                        f"[Trace req={req_idx:04d} seg={step:03d}] gpu=blackwell_sm120 "
                        f"kv_blocks={256 + ((req_idx * 17 + step * 11) % 2048)} "
                        f"prefill_chunk={1024 + ((step * 64) % 1024)} ttft_ms={42 + (step % 90)} "
                        f"tpot_ms={18 + (step % 14)} status=OK {filler_sentences[(req_idx + step) % len(filler_sentences)]}"
                    )
                else:
                    chunks.append(
                        f"(Note {req_idx}-{step}) {filler_sentences[(req_idx + step) % len(filler_sentences)]}"
                    )
                step += 1
            words = " ".join(chunks).split()[:user_target]
            return " ".join(words)

        for i in range(num_requests):
            u = rng.random()
            if u < 0.50:
                # Short interactive query (~40-120 words, max_tokens=48)
                sys_msg = "You are a concise GPU systems assistant. Answer directly in 2-3 sentences."
                target_w = rng.randint(45, 115)
                prompt = _fit_words(
                    sys_msg,
                    f"Interactive query #{i}: {short_queries[i % len(short_queries)]}",
                    target_w,
                    i,
                    "short",
                )
                samples.append(
                    PromptSample(
                        request_id=f"bursty-short-{i:04d}",
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=48,
                        tag="bursty_short",
                    )
                )
            elif u < 0.80:
                # Medium coding/analysis request (~250-600 words, max_tokens=128)
                sys_msg = "You are a Staff ML Infrastructure Engineer performing a detailed systems review."
                target_w = rng.randint(270, 580)
                prompt = _fit_words(
                    sys_msg,
                    f"Analysis request #{i}: {medium_templates[i % len(medium_templates)]}",
                    target_w,
                    i,
                    "medium",
                )
                samples.append(
                    PromptSample(
                        request_id=f"bursty-med-{i:04d}",
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=128,
                        tag="bursty_medium",
                    )
                )
            else:
                # Bursty long-context RAG/log dump (~1,100-1,800 words, max_tokens=192)
                sys_msg = "You are an SRE and inference performance architect analyzing production RAG and cluster traces."
                target_w = rng.randint(1150, 1750)
                prompt = _fit_words(
                    sys_msg,
                    f"Production trace dump #{i}: Summarize root causes of latency jitter and KV pressure across these segments:",
                    target_w,
                    i,
                    "long",
                )
                samples.append(
                    PromptSample(
                        request_id=f"bursty-long-{i:04d}",
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=192,
                        tag="bursty_long",
                    )
                )
        return samples

    raise ValueError(
        f"Unknown workload '{workload_name}'. Choose from: {', '.join(WORKLOAD_NAMES)}"
    )

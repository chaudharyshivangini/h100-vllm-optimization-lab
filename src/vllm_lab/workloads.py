"""
Deterministic synthetic workload generators for controlled vLLM bottleneck isolation.

Each workload is crafted to expose a specific serving bottleneck:
- balanced_chat:      General mixed chat baseline (medium prompts, medium decode).
- shared_prefix_rag:  Long shared system prompt + RAG context (highlights Prefix Caching).
- mixed_long_prefill: Interleaves long prompts with short decodes (highlights Chunked Prefill).
"""

from __future__ import annotations

from dataclasses import dataclass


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

    raise ValueError(
        f"Unknown workload '{workload_name}'. Choose from: balanced_chat, shared_prefix_rag, mixed_long_prefill, compute_kv_stress"
    )

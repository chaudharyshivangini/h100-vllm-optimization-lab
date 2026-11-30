"""
Lightweight Multi-GPU-Gen + vLLM Physics Simulator (No GPU Required).

Lets you run the exact same E2E pytest suite, concurrency benchmark runner,
and comparison reporter locally on macOS/Linux to learn the workflow before
running on a real Blackwell / Multi-Gen GPU (RTX PRO 6000 Blackwell, A100, L4, T4).

Models real Blackwell / Multi-Gen vLLM serving phenomena:
- Baseline BF16: higher weight-read TPOT, long-prefill ITL stalls without chunked
  prefill, full prefill latency without prefix caching, higher KV cache pressure.
- Chunked Prefill: eliminates long-prefill ITL stalls.
- Prefix Caching: slashes TTFT on repeated long prefixes and updates Prometheus
  prefix_cache_hits_total / prefix_cache_queries_total.
- FP8 Weights + KV Cache: lowers TPOT (~1.5x faster), lowers prefill time, and
  cuts KV cache footprint nearly in half.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any


@dataclass
class SimProfile:
    name: str
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    chunked_prefill: bool = False
    prefix_caching: bool = False
    fp8_weights: bool = False
    fp8_kv: bool = False
    gpu_mem_util: float = 0.85


PROFILES: dict[str, SimProfile] = {
    "00_baseline_bf16": SimProfile(
        name="00_baseline_bf16",
        chunked_prefill=False,
        prefix_caching=False,
        fp8_weights=False,
        fp8_kv=False,
        gpu_mem_util=0.85,
    ),
    "01_kv_memory_tuned": SimProfile(
        name="01_kv_memory_tuned",
        chunked_prefill=False,
        prefix_caching=False,
        fp8_weights=False,
        fp8_kv=False,
        gpu_mem_util=0.92,
    ),
    "02_chunked_prefill": SimProfile(
        name="02_chunked_prefill",
        chunked_prefill=True,
        prefix_caching=False,
        fp8_weights=False,
        fp8_kv=False,
        gpu_mem_util=0.92,
    ),
    "03_prefix_caching": SimProfile(
        name="03_prefix_caching",
        chunked_prefill=True,
        prefix_caching=True,
        fp8_weights=False,
        fp8_kv=False,
        gpu_mem_util=0.92,
    ),
    "04_fp8_weights": SimProfile(
        name="04_fp8_weights",
        chunked_prefill=True,
        prefix_caching=True,
        fp8_weights=True,
        fp8_kv=False,
        gpu_mem_util=0.92,
    ),
    "05_fp8_weights_and_kv": SimProfile(
        name="05_fp8_weights_and_kv",
        chunked_prefill=True,
        prefix_caching=True,
        fp8_weights=True,
        fp8_kv=True,
        gpu_mem_util=0.92,
    ),
}


@dataclass
class SimState:
    profile: SimProfile
    running: int = 0
    waiting: int = 0
    preemptions_total: int = 0
    prefix_queries_total: int = 0
    prefix_hits_total: int = 0
    seen_prefixes: set[str] = field(default_factory=set)

    @property
    def kv_capacity_seqs(self) -> float:
        base = 26.0 if self.profile.gpu_mem_util <= 0.86 else 44.0
        if self.profile.fp8_weights:
            base += 10.0
        if self.profile.fp8_kv:
            base *= 1.85
        return base

    @property
    def kv_usage_ratio(self) -> float:
        return min(0.99, self.running / self.kv_capacity_seqs)


def deterministic_reply(messages: list[dict[str, str]], max_tokens: int) -> str:
    """Return accurate, deterministic answers for E2E correctness tests & benchmarks."""
    user_text = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_text = str(m.get("content", ""))
            break

    low = user_text.lower()
    if "17 * 23" in low or "17*23" in low:
        return "391"
    if "valid json" in low and '"status"' in low:
        return '{"status": "ok", "gpu": "Blackwell"}'
    if "capital of france" in low:
        return "Paris"

    base_words = (
        "On NVIDIA Blackwell and multi-generation GPUs vLLM separates compute-bound prefill from "
        "memory-bandwidth-bound decode using PagedAttention continuous batching "
        "FP8 Tensor Cores chunked prefill and automatic prefix caching "
        "to maximize goodput under strict TTFT and TPOT latency SLOs."
    ).split()
    out: list[str] = []
    for i in range(max_tokens):
        out.append(base_words[i % len(base_words)])
    return " ".join(out)


class MockVLLMServer:
    def __init__(self, profile: SimProfile, host: str = "127.0.0.1", port: int = 8000) -> None:
        self.state = SimState(profile=profile)
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None

    def _render_prometheus(self) -> str:
        s = self.state
        return (
            "# HELP vllm:kv_cache_usage_perc KV-cache usage ratio\n"
            "# TYPE vllm:kv_cache_usage_perc gauge\n"
            f"vllm:kv_cache_usage_perc {s.kv_usage_ratio:.4f}\n"
            "# HELP vllm:num_requests_running Number of running requests\n"
            "# TYPE vllm:num_requests_running gauge\n"
            f"vllm:num_requests_running {s.running}\n"
            "# HELP vllm:num_requests_waiting Number of waiting requests\n"
            "# TYPE vllm:num_requests_waiting gauge\n"
            f"vllm:num_requests_waiting {s.waiting}\n"
            "# HELP vllm:num_preemptions_total Cumulative preemptions\n"
            "# TYPE vllm:num_preemptions_total counter\n"
            f"vllm:num_preemptions_total {s.preemptions_total}\n"
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries\n"
            "# TYPE vllm:prefix_cache_queries_total counter\n"
            f"vllm:prefix_cache_queries_total {s.prefix_queries_total}\n"
            "# HELP vllm:prefix_cache_hits_total Prefix cache hits\n"
            "# TYPE vllm:prefix_cache_hits_total counter\n"
            f"vllm:prefix_cache_hits_total {s.prefix_hits_total}\n"
        )

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reason = HTTPStatus(status).phrase
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await writer.drain()

    async def _handle_chat(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        p = self.state.profile
        messages = payload.get("messages") or []
        max_tokens = int(payload.get("max_tokens") or 32)
        stream = bool(payload.get("stream", False))

        full_prompt = "\n".join(str(m.get("content", "")) for m in messages)
        prompt_tokens = max(8, len(full_prompt.split()))
        sys_text = str(messages[0].get("content", "")) if messages else ""
        prefix_hash = hashlib.sha256(sys_text.encode("utf-8")).hexdigest()[:16]

        self.state.running += 1
        try:
            # Simulate KV cache pressure & preemption if overloaded on low-headroom config
            if self.state.running > self.state.kv_capacity_seqs:
                self.state.waiting += 1
                if not p.fp8_kv and self.state.running > self.state.kv_capacity_seqs + 4:
                    self.state.preemptions_total += 1
                await asyncio.sleep(0.06)
                self.state.waiting = max(0, self.state.waiting - 1)

            # Prefix cache simulation (only meaningful for long prefixes > 80 words)
            prefix_hit = False
            if p.prefix_caching and len(sys_text.split()) > 80:
                self.state.prefix_queries_total += 1
                if prefix_hash in self.state.seen_prefixes:
                    self.state.prefix_hits_total += 1
                    prefix_hit = True
                else:
                    self.state.seen_prefixes.add(prefix_hash)

            # Prefill latency (TTFT)
            prefill_ms = 12.0 + (prompt_tokens * (0.045 if p.fp8_weights else 0.085))
            if prefix_hit:
                prefill_ms = 14.0 + (0.015 * max(10, prompt_tokens - len(sys_text.split())))
            # Queueing penalty scales gently with active batch
            prefill_ms += self.state.running * (1.2 if p.fp8_weights else 2.2)

            # Decode latency per token (TPOT)
            base_tpot_ms = 4.2 if p.fp8_weights else 6.8
            batch_slope = 0.16 if p.fp8_kv else (0.24 if p.fp8_weights else 0.38)
            tpot_ms = base_tpot_ms + (self.state.running * batch_slope)

            reply = deterministic_reply(messages, max_tokens=max_tokens)
            tokens = reply.split()
            if len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            await asyncio.sleep(prefill_ms / 1000.0)

            if not stream:
                if len(tokens) > 1:
                    await asyncio.sleep((tpot_ms * (len(tokens) - 1)) / 1000.0)
                body = json.dumps(
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": p.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": " ".join(tokens)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(tokens),
                            "total_tokens": prompt_tokens + len(tokens),
                        },
                    }
                ).encode("utf-8")
                await self._send_response(writer, 200, "application/json", body)
                return

            # SSE streaming response
            headers = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(headers)
            await writer.drain()

            for idx, tok in enumerate(tokens):
                if idx > 0:
                    step_ms = tpot_ms
                    # Without chunked prefill, concurrent long prompts stall decode batches!
                    if not p.chunked_prefill and self.state.running >= 4 and idx == max(1, len(tokens) // 3):
                        step_ms += 65.0
                    await asyncio.sleep(step_ms / 1000.0)

                piece = tok if idx == 0 else f" {tok}"
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": p.model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                writer.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await writer.drain()

            final_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": p.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(tokens),
                    "total_tokens": prompt_tokens + len(tokens),
                },
            }
            writer.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        finally:
            self.state.running = max(0, self.state.running - 1)

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
        except Exception:
            writer.close()
            return

        lines = raw_head.decode("utf-8", errors="replace").split("\r\n")
        if not lines or len(lines[0].split(" ")) < 2:
            writer.close()
            return

        method, path = lines[0].split(" ")[:2]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        content_length = int(headers.get("content-length", "0"))
        body = await reader.readexactly(content_length) if content_length > 0 else b""

        try:
            if method == "GET" and path == "/health":
                await self._send_response(writer, 200, "text/plain", b"OK")
            elif method == "GET" and path == "/v1/models":
                payload = json.dumps(
                    {"object": "list", "data": [{"id": self.state.profile.model, "object": "model"}]}
                ).encode("utf-8")
                await self._send_response(writer, 200, "application/json", payload)
            elif method == "GET" and path == "/metrics":
                await self._send_response(
                    writer, 200, "text/plain; version=0.0.4", self._render_prometheus().encode("utf-8")
                )
            elif method == "POST" and path == "/v1/chat/completions":
                data = json.loads(body.decode("utf-8"))
                await self._handle_chat(writer, data)
            else:
                await self._send_response(writer, 404, "text/plain", b"Not Found")
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            await self._send_response(writer, 500, "application/json", err)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def serve_forever(self) -> None:
        self._server = await asyncio.start_server(self.handle_client, self.host, self.port)
        print(
            f"[mock-vllm] Simulating Multi-GPU-Gen vLLM profile='{self.state.profile.name}' "
            f"at http://{self.host}:{self.port} (model={self.state.profile.model})",
            flush=True,
        )
        async with self._server:
            await self._server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Blackwell / Multi-Gen vLLM physics simulator.")
    parser.add_argument("--profile", default="00_baseline_bf16", choices=sorted(PROFILES.keys()))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = MockVLLMServer(PROFILES[args.profile], host=args.host, port=args.port)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

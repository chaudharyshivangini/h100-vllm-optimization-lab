"""
Async OpenAI-compatible streaming client for accurate LLM serving telemetry.

Measures exact client-observed latencies using monotonic high-resolution timers:
- TTFT (Time To First Token): request dispatch -> first non-empty content chunk
- ITL  (Inter-Token Latency): delta between consecutive streamed content chunks
- TPOT (Time Per Output Token): (e2e_time - ttft) / max(1, output_tokens - 1)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class RequestMetrics:
    request_id: str
    tag: str
    ok: bool
    status_code: int
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    tpot_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    output_text: str = ""
    error: str | None = None


async def discover_model(client: httpx.AsyncClient, base_url: str) -> str:
    """Query /v1/models and return the first served model ID."""
    resp = await client.get(f"{base_url}/v1/models", timeout=15.0)
    resp.raise_for_status()
    data = resp.json()
    models = data.get("data", [])
    if not models:
        raise RuntimeError(f"No models reported by {base_url}/v1/models")
    return str(models[0]["id"])


async def stream_chat_completion(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    request_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 128,
    temperature: float = 0.0,
    tag: str = "standard",
    timeout_s: float = 120.0,
) -> RequestMetrics:
    """Execute one streaming chat completion and measure exact TTFT, ITL, TPOT, and E2E."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.perf_counter()
    t_first_token: float | None = None
    t_prev_token: float | None = None
    itl_list_ms: list[float] = []
    chunks_received = 0
    text_parts: list[str] = []
    prompt_tokens = 0
    output_tokens = 0
    finish_reason: str | None = None

    try:
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=timeout_s,
        ) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                return RequestMetrics(
                    request_id=request_id,
                    tag=tag,
                    ok=False,
                    status_code=resp.status_code,
                    e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                    error=f"HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:300]}",
                )

            async for raw_line in resp.aiter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break

                event = json.loads(data_str)

                usage = event.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    output_tokens = int(usage.get("completion_tokens") or output_tokens)

                choices = event.get("choices") or []
                if not choices:
                    continue

                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])

                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if t_first_token is None:
                        t_first_token = now
                    elif t_prev_token is not None:
                        itl_list_ms.append((now - t_prev_token) * 1000.0)
                    t_prev_token = now
                    chunks_received += 1
                    text_parts.append(content)

        t_end = time.perf_counter()
        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first_token - t_start) * 1000.0) if t_first_token is not None else e2e_ms

        # Fallback to chunk count if server didn't return usage stats
        effective_out_tokens = output_tokens if output_tokens > 0 else chunks_received
        decode_ms = max(0.0, e2e_ms - ttft_ms)
        tpot_ms = (decode_ms / (effective_out_tokens - 1)) if effective_out_tokens > 1 else 0.0

        return RequestMetrics(
            request_id=request_id,
            tag=tag,
            ok=True,
            status_code=200,
            ttft_ms=round(ttft_ms, 3),
            e2e_ms=round(e2e_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            itl_ms=[round(x, 3) for x in itl_list_ms],
            prompt_tokens=prompt_tokens,
            output_tokens=effective_out_tokens,
            finish_reason=finish_reason,
            output_text="".join(text_parts),
        )
    except Exception as exc:
        return RequestMetrics(
            request_id=request_id,
            tag=tag,
            ok=False,
            status_code=0,
            e2e_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
            error=f"{type(exc).__name__}: {exc}",
        )

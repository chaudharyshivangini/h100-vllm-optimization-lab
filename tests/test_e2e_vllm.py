"""
End-to-End Serving Test Suite for Multi-GPU-Gen + vLLM (Blackwell / A100 / L4 / T4).

Validates FOUR layers before you trust any baseline or optimization:
1. Liveness & Model Discovery (/health, /v1/models)
2. OpenAI API Fidelity (non-streaming + SSE streaming + max_tokens adherence)
3. Correctness & Quantization Guardrails (deterministic math, JSON, factual check)
4. Concurrency SLO Goodput & Prometheus /metrics Telemetry Gate

Usage:
    VLLM_BASE_URL=http://127.0.0.1:8000 PYTHONPATH=src pytest -v tests/test_e2e_vllm.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re

import httpx
import pytest

from vllm_lab.client import discover_model, stream_chat_completion
from vllm_lab.metrics_scraper import parse_prometheus_text
from vllm_lab.runner import run_concurrency_level
from vllm_lab.workloads import build_workload

BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SLO_TTFT_P95_MS = float(os.environ.get("VLLM_SLO_TTFT_P95_MS", "500.0"))
SLO_TPOT_P95_MS = float(os.environ.get("VLLM_SLO_TPOT_P95_MS", "40.0"))
E2E_CONCURRENCY = int(os.environ.get("VLLM_E2E_CONCURRENCY", "8"))


def _get_model() -> str:
    resp = httpx.get(f"{BASE_URL}/v1/models", timeout=10.0)
    resp.raise_for_status()
    return str(resp.json()["data"][0]["id"])


def test_01_health_and_model_discovery() -> None:
    """Layer 1: Verify vLLM server is alive and exposing at least one model."""
    health = httpx.get(f"{BASE_URL}/health", timeout=10.0)
    assert health.status_code == 200

    models = httpx.get(f"{BASE_URL}/v1/models", timeout=10.0)
    assert models.status_code == 200
    payload = models.json()
    assert payload.get("data"), "Expected at least one served model in /v1/models"
    assert payload["data"][0]["id"]


def test_02_non_streaming_and_streaming_fidelity() -> None:
    """Layer 2: Verify both non-streaming and SSE streaming responses complete cleanly."""
    model = _get_model()

    # Non-streaming check
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=30.0,
    )
    assert resp.status_code == 200
    body = resp.json()
    content = body["choices"][0]["message"]["content"]
    assert "paris" in content.lower(), f"Unexpected answer: {content!r}"

    # Streaming SSE check
    async def _run_stream():
        async with httpx.AsyncClient() as client:
            m = await discover_model(client, BASE_URL)
            return await stream_chat_completion(
                client=client,
                base_url=BASE_URL,
                model=m,
                request_id="e2e-stream-01",
                messages=[{"role": "user", "content": "List 3 facts about GPU memory bandwidth."}],
                max_tokens=24,
                temperature=0.0,
            )

    metrics = asyncio.run(_run_stream())
    assert metrics.ok, f"Streaming failed: {metrics.error}"
    assert metrics.output_tokens > 0
    assert metrics.ttft_ms > 0
    assert metrics.e2e_ms >= metrics.ttft_ms
    assert metrics.finish_reason in ("stop", "length")


def test_03_quantization_and_correctness_guardrail() -> None:
    """
    Layer 3: Always re-run after enabling FP8 weights or FP8 KV cache!
    Catches broken quantization, NaN logits, or structured-output regressions.
    """
    model = _get_model()

    # Deterministic arithmetic
    r1 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Return only the number."}],
            "max_tokens": 16,
            "temperature": 0.0,
        },
        timeout=30.0,
    )
    assert r1.status_code == 200
    ans1 = r1.json()["choices"][0]["message"]["content"]
    assert "391" in ans1, f"Arithmetic guardrail failed! Got: {ans1!r}"

    # Structured JSON output
    r2 = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": 'Return ONLY valid JSON with keys "status" set to "ok" and "gpu" set to "Blackwell".',
                }
            ],
            "max_tokens": 32,
            "temperature": 0.0,
        },
        timeout=30.0,
    )
    assert r2.status_code == 200
    raw = r2.json()["choices"][0]["message"]["content"].strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    assert match, f"Expected JSON object in response, got: {raw!r}"
    parsed = json.loads(match.group(0))
    assert parsed.get("status") == "ok"


def test_04_prometheus_metrics_observability() -> None:
    """Layer 4a: Verify vLLM Prometheus /metrics exposes KV cache & scheduler gauges."""
    resp = httpx.get(f"{BASE_URL}/metrics", timeout=10.0)
    assert resp.status_code == 200
    parsed = parse_prometheus_text(resp.text)
    has_kv = ("vllm:kv_cache_usage_perc" in parsed) or ("vllm:gpu_cache_usage_perc" in parsed)
    assert has_kv, "Expected vLLM KV cache usage metric on /metrics"
    assert "vllm:num_requests_running" in parsed


def test_05_concurrent_load_slo_and_goodput_gate() -> None:
    """Layer 4b: Drive concurrent streaming traffic and enforce latency + zero-error SLOs."""
    async def _run_load():
        async with httpx.AsyncClient() as client:
            model = await discover_model(client, BASE_URL)
            samples = build_workload("balanced_chat", num_requests=max(12, E2E_CONCURRENCY * 2), max_tokens=32)
            slos = {
                "ttft_p95_ms": SLO_TTFT_P95_MS,
                "tpot_p95_ms": SLO_TPOT_P95_MS,
                "max_error_rate": 0.0,
                "max_preemptions": 0,
            }
            return await run_concurrency_level(
                client=client,
                base_url=BASE_URL,
                model=model,
                samples=samples,
                concurrency=E2E_CONCURRENCY,
                slos=slos,
            )

    summary = asyncio.run(_run_load())
    assert summary["failed_requests"] == 0, f"Request errors observed: {summary['sample_errors']}"
    assert summary["ttft_ms"]["p95"] <= SLO_TTFT_P95_MS, (
        f"TTFT p95 {summary['ttft_ms']['p95']}ms exceeded SLO {SLO_TTFT_P95_MS}ms"
    )
    assert summary["tpot_ms"]["p95"] <= SLO_TPOT_P95_MS, (
        f"TPOT p95 {summary['tpot_ms']['p95']}ms exceeded SLO {SLO_TPOT_P95_MS}ms"
    )
    assert summary["telemetry"]["preemptions_delta"] == 0, "Unexpected KV cache preemptions under target load"

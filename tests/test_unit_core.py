"""
Fast, GPU-free unit test suite for CI validation.

Covers:
- Prometheus /metrics parsing (vLLM v0 & v1 metric names)
- Workload generators (balanced_chat, shared_prefix_rag, mixed_long_prefill)
- CreditGuard budget enforcement & hardware SKU recommender
- Comparison report & $/1M Goodput unit economics calculations
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vllm_lab.compare import compare_reports, diagnose_level
from vllm_lab.credit_guard import CreditBudgetExceeded, CreditGuard
from vllm_lab.metrics_scraper import parse_prometheus_text
from vllm_lab.runner import percentile
from vllm_lab.workloads import build_workload


def test_prometheus_parser_handles_vllm_gauges_and_labels() -> None:
    sample = """
    # HELP vllm:kv_cache_usage_perc KV-cache usage
    vllm:kv_cache_usage_perc{engine="0"} 0.42
    vllm:num_requests_running{engine="0"} 16
    vllm:num_requests_waiting{engine="0"} 2
    vllm:prefix_cache_hits_total{engine="0"} 120
    vllm:prefix_cache_queries_total{engine="0"} 150
    """
    parsed = parse_prometheus_text(sample)
    assert parsed["vllm:kv_cache_usage_perc"] == pytest.approx(0.42)
    assert parsed["vllm:num_requests_running"] == 16.0
    assert parsed["vllm:prefix_cache_hits_total"] == 120.0


@pytest.mark.parametrize("workload", ["balanced_chat", "shared_prefix_rag", "mixed_long_prefill"])
def test_workloads_generate_expected_shapes(workload: str) -> None:
    samples = build_workload(workload, num_requests=8, max_tokens=64)
    assert len(samples) == 8
    assert all(len(s.messages) >= 2 for s in samples)
    if workload == "shared_prefix_rag":
        # All requests share an identical long system prompt to test APC
        sys_prompts = {s.messages[0]["content"] for s in samples}
        assert len(sys_prompts) == 1
        assert len(next(iter(sys_prompts)).split()) > 200


def test_credit_guard_blocks_overspend_and_recommends_l4() -> None:
    guard = CreditGuard(
        gpu_name="NVIDIA H100 80GB HBM3",
        starting_cu=50.0,
        max_session_cu=0.2,
        min_reserve_cu=15.0,
    )
    report = guard.hardware_optimizer_report(need_fp8=True, model_params_b=3.0)
    assert "L4" in report
    assert "BEST CREDIT VALUE" in report

    with pytest.raises(CreditBudgetExceeded):
        guard.check_before_experiment("00_baseline_bf16", est_minutes=5.0)


def test_compare_reports_computes_goodput_unit_economics(tmp_path: Path) -> None:
    base = {
        "schema_version": 1,
        "timestamp_utc": "20261128T000000Z",
        "experiment": "00_baseline_bf16",
        "workload": "balanced_chat",
        "sweep": [
            {
                "concurrency": 32,
                "output_throughput_tps": 1000.0,
                "ttft_ms": {"p50": 50.0, "p95": 150.0, "p99": 200.0},
                "tpot_ms": {"p50": 10.0, "p95": 12.0, "p99": 15.0},
                "itl_ms": {"p50": 10.0, "p95": 15.0, "p99": 55.0},
                "goodput_pct": 100.0,
                "slo_pass": True,
                "telemetry": {
                    "kv_cache_peak_pct": 12.0,
                    "preemptions_delta": 0,
                    "prefix_cache_hit_rate_pct": 0.0,
                },
            }
        ],
    }
    p = tmp_path / "base.json"
    p.write_text(json.dumps(base), encoding="utf-8")
    md = compare_reports([p], gpu_usd_per_hr=3.60)
    # At 1000 tok/s & $3.60/hr: $3.60 / (3.6M tok) = $1.00 / 1M goodput tok
    assert "$1.00" in md
    assert "chunked-prefill" in diagnose_level(base["sweep"][0])


def test_percentile_interpolation() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert percentile([], 95) == 0.0

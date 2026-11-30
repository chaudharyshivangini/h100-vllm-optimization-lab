"""
Fast, GPU-free unit test suite for CI validation.

Covers:
- Prometheus /metrics parsing (vLLM v0 & v1 metric names)
- Workload generators (balanced_chat, shared_prefix_rag, mixed_long_prefill)
- CreditGuard budget enforcement & hardware SKU recommender
- Comparison report & $/1M Goodput unit economics calculations
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from vllm_lab.compare import compare_reports, diagnose_level
from vllm_lab.credit_guard import CreditBudgetExceeded, CreditGuard
from vllm_lab.metrics_scraper import parse_prometheus_text
from vllm_lab.runner import bootstrap_ci95, percentile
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


@pytest.mark.parametrize(
    "workload",
    ["balanced_chat", "shared_prefix_rag", "mixed_long_prefill", "compute_kv_stress", "sharegpt_bursty"],
)
def test_workloads_generate_expected_shapes(workload: str) -> None:
    samples = build_workload(workload, num_requests=8, max_tokens=64)
    assert len(samples) == 8
    assert all(len(s.messages) >= 2 for s in samples)
    max_words = max(len(" ".join(m["content"] for m in s.messages).split()) for s in samples)
    # Conservative tokenizer upper bound (1.6 tok/word) must stay well under 4096 & 8192 max_model_len!
    assert int(max_words * 1.6) + 96 < 3800, f"{workload} prompt too long ({max_words} words)"
    if workload == "shared_prefix_rag":
        # All requests share an identical long system prompt to test APC
        sys_prompts = {s.messages[0]["content"] for s in samples}
        assert len(sys_prompts) == 1
        assert len(next(iter(sys_prompts)).split()) > 200


def test_sharegpt_bursty_bimodal_distribution_and_budget() -> None:
    """Verify sharegpt_bursty reproduces deterministic bimodal prompt/output bands within safe token budget."""
    samples_a = build_workload("sharegpt_bursty", num_requests=24)
    samples_b = build_workload("sharegpt_bursty", num_requests=24)
    assert samples_a == samples_b

    short_words: list[int] = []
    med_words: list[int] = []
    long_words: list[int] = []
    max_tok_set: set[int] = set()

    for s in samples_a:
        w = len(" ".join(m["content"] for m in s.messages).split())
        assert int(w * 1.6) + 96 < 3800, f"Prompt exceeded conservative context bound: {w} words"
        max_tok_set.add(s.max_tokens)
        if s.tag == "bursty_short":
            assert s.max_tokens == 48
            assert 40 <= w <= 120
            short_words.append(w)
        elif s.tag == "bursty_medium":
            assert s.max_tokens == 128
            assert 250 <= w <= 600
            med_words.append(w)
        elif s.tag == "bursty_long":
            assert s.max_tokens == 192
            assert 1100 <= w <= 1800
            long_words.append(w)
        else:
            pytest.fail(f"Unexpected sharegpt_bursty tag: {s.tag}")

    assert short_words and med_words and long_words
    assert max_tok_set == {48, 128, 192}
    assert max(long_words) > 10 * min(short_words)


def test_bootstrap_ci95_bounds_and_edge_cases() -> None:
    """Verify bootstrap_ci95 mathematical invariants and single-element / empty edge cases."""
    empty = bootstrap_ci95([])
    assert empty == {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    single = bootstrap_ci95([42.5])
    assert single == {"mean": 42.5, "ci95_low": 42.5, "ci95_high": 42.5}

    vals = [100.0, 102.5, 98.0, 105.0, 101.5]
    ci_a = bootstrap_ci95(vals, n_resamples=1000, seed=42)
    ci_b = bootstrap_ci95(vals, n_resamples=1000, seed=42)
    assert ci_a == ci_b
    assert ci_a["ci95_low"] <= ci_a["mean"] <= ci_a["ci95_high"]
    assert ci_a["ci95_low"] >= min(vals)
    assert ci_a["ci95_high"] <= max(vals)
    assert ci_a["mean"] == pytest.approx(sum(vals) / len(vals), abs=1e-3)


def test_lab3_notebook_schema_ast_and_safety_invariants() -> None:
    """Verify Lab 3 notebook schema, AST compilation of every code cell, and Blackwell/Colab safety guards."""
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "G4_Blackwell_Lab3_NVFP4_Eval_Profiler.ipynb"
    assert nb_path.exists(), f"Missing Lab 3 notebook at {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7

    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        if not src.lstrip().startswith("%%bash"):
            compile(src, f"<lab3:cell-{idx}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    assert "HARD_BLOCK_EXPERIMENTS = False" in all_code
    assert 'os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")' in all_code
    assert 'os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")' not in all_code
    assert "runtime.unassign()" in all_code
    assert "bootstrap_ci95" in all_code
    assert "torch.profiler" in all_code
    assert "lm_eval" in all_code


def test_colab_notebook_multi_sku_invariants() -> None:
    """Verify generated Colab notebook contains cross-hardware safety guards for T4, L4, A100-40/80GB, Blackwell G4, and H100."""
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "vLLM_Blackwell_MultiGen_Lab1_Optimization.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    # 1. CreditGuard never blocks active sweeps by default
    assert "HARD_BLOCK_EXPERIMENTS = False" in all_code
    assert "guard.mark_busy(True)" in all_code
    # 2. Never hard-force FLASH_ATTN (breaks T4 SM75 and can conflict with FP8 KV cache on SM89/SM90)
    assert 'os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")' not in all_code
    assert 'os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")' in all_code
    assert 'if any("kv-cache-dtype=fp8"' in all_code
    # 3. 4-tier VRAM ladder covers H100/A100-80GB, A100-40GB, L4-24GB, and T4-16GB
    assert "elif vram_gb >= 35:" in all_code
    assert "CHUNKED_BATCH_TOKENS = 2048" in all_code
    assert "FP8_BATCH_TOKENS = 4096" in all_code
    assert "CHUNKED_BATCH_TOKENS = 1024" in all_code
    # 4. Sequential prefix priming before concurrent sweep (clean APC hit rate)
    assert "await stream_chat_completion(client, BASE_URL, model, ws[0].request_id" in all_code
    # 5. T4 peak FLOPS (65.0) handled accurately
    assert "else 65.0" in all_code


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


def test_prod_optimization_ladder_notebook_schema_invariants_and_token_budget() -> None:
    """Verify 6-stage Production Heavy-Workload Optimization Lab AST, safety guards, and 0-HTTP-400 prompt budget."""
    import ast

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "G4_Blackwell_Prod_32B_Optimization_Ladder.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10

    for i, src in enumerate(code_cells, 1):
        if not src.lstrip().startswith("%%bash"):
            compile(src, f"<prod-ladder:cell-{i}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    all_code = "\n".join(code_cells)
    # 1. All 6 single-variable stages present
    for stage_name in (
        "00_prod_naive_bf16",
        "01_add_fp8_weights",
        "02_add_fp8_kv_headroom",
        "03_add_chunked_prefill",
        "04_add_prefix_caching",
        "05_prod_tuned_budget",
    ):
        assert stage_name in all_code, f"Missing stage {stage_name}"

    # 2. Credit & backend safety invariants
    assert "REQUIRE_G4_BLACKWELL = True" in all_code
    assert "HARD_BLOCK_EXPERIMENTS = False" in all_code
    assert 'os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")' in all_code
    assert 'os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")' not in all_code
    assert "--disable-log-requests" not in all_code

    # 3. Execute workload generator snippet and verify all 3 traffic classes stay safely under MAX_MODEL_LEN=4096
    engine_cell = next(c for c in code_cells if "def build_prod_heavy_workload" in c)
    ns: dict = {}
    # Extract everything up to class VLLMServerManager to test pure workload generation without GPU/Colab deps
    wl_code = engine_cell.split("class VLLMServerManager:")[0].replace(
        "RESULTS_DIR.mkdir(parents=True, exist_ok=True)", "pass"
    )
    exec(wl_code, ns)  # noqa: S102
    reqs = ns["build_prod_heavy_workload"](100, seed=42)
    assert len(reqs) == 100
    classes = {r.traffic_class for r in reqs}
    assert classes == {"rag_shared", "code_long", "copilot_short"}
    # Conservative upper bound (1.85 tok/word for code + completion max_tokens) must stay well under 4096
    for r in reqs:
        words = len(" ".join(m["content"] for m in r.messages).split())
        est_total_tok = int(words * 1.85) + r.max_tokens
        assert est_total_tok < 3600, f"{r.req_id} ({r.traffic_class}) too long: {words}w (~{est_total_tok} tok)"

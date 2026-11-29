"""
End-to-End vLLM Benchmark Orchestrator.

Runs:
1. Health check & model discovery
2. Warmup requests (excluded from timing so JIT/CUDA graph init doesn't skew results)
3. Concurrency sweep (e.g., C = 1, 8, 32, 64) with live /metrics + nvidia-smi scraping
4. SLO Goodput evaluation (TTFT P95, TPOT P95, error rate, preemptions)
5. Writes structured JSON results to results/<experiment>_<workload>_<timestamp>.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from .client import RequestMetrics, discover_model, stream_chat_completion
from .metrics_scraper import TelemetryCollector
from .workloads import WORKLOAD_NAMES, PromptSample, build_workload

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT_DIR / "configs" / "experiments.yaml"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(ordered[int(k)], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


def bootstrap_ci95(
    values: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute sample mean and deterministic 95% percentile bootstrap confidence interval."""
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    n = len(values)
    mean_val = round(sum(values) / n, 3)
    if n == 1:
        return {"mean": mean_val, "ci95_low": mean_val, "ci95_high": mean_val}

    rng = random.Random(seed)
    resamples = max(1, int(n_resamples))
    boot_means = [sum(rng.choices(values, k=n)) / n for _ in range(resamples)]
    ci_low = min(percentile(boot_means, 2.5), mean_val)
    ci_high = max(percentile(boot_means, 97.5), mean_val)
    return {
        "mean": mean_val,
        "ci95_low": round(ci_low, 3),
        "ci95_high": round(ci_high, 3),
    }


async def run_concurrency_level(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    samples: list[PromptSample],
    concurrency: int,
    slos: dict[str, float],
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    collector = TelemetryCollector(base_url=base_url, interval_s=0.25)

    async def _worker(sample: PromptSample) -> RequestMetrics:
        async with sem:
            return await stream_chat_completion(
                client=client,
                base_url=base_url,
                model=model,
                request_id=sample.request_id,
                messages=sample.messages,
                max_tokens=sample.max_tokens,
                temperature=0.0,
                tag=sample.tag,
            )

    await collector.start()
    t0 = time.perf_counter()
    results = await asyncio.gather(*(_worker(s) for s in samples))
    wall_s = max(1e-6, time.perf_counter() - t0)
    telemetry = await collector.stop()

    ok_reqs = [r for r in results if r.ok]
    err_reqs = [r for r in results if not r.ok]

    ttfts = [r.ttft_ms for r in ok_reqs]
    tpots = [r.tpot_ms for r in ok_reqs if r.output_tokens > 1]
    e2es = [r.e2e_ms for r in ok_reqs]
    all_itls = [itl for r in ok_reqs for itl in r.itl_ms]
    total_out_tokens = sum(r.output_tokens for r in ok_reqs)
    total_prompt_tokens = sum(r.prompt_tokens for r in ok_reqs)

    # Goodput: fraction of requests meeting BOTH per-request TTFT & TPOT SLOs
    ttft_slo = float(slos.get("ttft_p95_ms", 500.0))
    tpot_slo = float(slos.get("tpot_p95_ms", 35.0))
    good_reqs = [
        r for r in ok_reqs if r.ttft_ms <= ttft_slo and (r.tpot_ms <= tpot_slo or r.output_tokens <= 1)
    ]
    goodput_pct = (len(good_reqs) / len(results) * 100.0) if results else 0.0

    ttft_p95 = percentile(ttfts, 95)
    tpot_p95 = percentile(tpots, 95)
    error_rate = len(err_reqs) / len(results) if results else 1.0
    slo_pass = (
        error_rate <= float(slos.get("max_error_rate", 0.0))
        and ttft_p95 <= ttft_slo
        and tpot_p95 <= tpot_slo
        and telemetry.get("preemptions_delta", 0) <= int(slos.get("max_preemptions", 0))
    )

    return {
        "concurrency": concurrency,
        "num_requests": len(results),
        "ok_requests": len(ok_reqs),
        "failed_requests": len(err_reqs),
        "error_rate": round(error_rate, 4),
        "wall_time_s": round(wall_s, 3),
        "request_throughput_rps": round(len(ok_reqs) / wall_s, 2),
        "output_throughput_tps": round(total_out_tokens / wall_s, 2),
        "total_output_tokens": total_out_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "ttft_ms": {
            "p50": percentile(ttfts, 50),
            "p95": ttft_p95,
            "p99": percentile(ttfts, 99),
        },
        "tpot_ms": {
            "p50": percentile(tpots, 50),
            "p95": tpot_p95,
            "p99": percentile(tpots, 99),
        },
        "itl_ms": {
            "p50": percentile(all_itls, 50),
            "p95": percentile(all_itls, 95),
            "p99": percentile(all_itls, 99),
        },
        "e2e_ms": {
            "p50": percentile(e2es, 50),
            "p95": percentile(e2es, 95),
            "p99": percentile(e2es, 99),
        },
        "goodput_pct": round(goodput_pct, 2),
        "slo_pass": slo_pass,
        "telemetry": telemetry,
        "sample_errors": [r.error for r in err_reqs[:3]],
        "drift_samples": [
            {
                "request_id": r.request_id,
                "prompt": str(samples[idx].messages[-1].get("content", ""))[:240]
                if idx < len(samples) and samples[idx].messages
                else "",
                "output_text": r.output_text,
                "e2e_ms": round(r.e2e_ms, 2),
                "prompt_tokens": r.prompt_tokens,
                "output_tokens": r.output_tokens,
                "finish_reason": r.finish_reason,
                "error": r.error,
            }
            for idx, r in enumerate(results[:12])
        ],
    }


def _aggregate_trial_runs(trial_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated trial runs while preserving compare.py schema and attaching 95% CIs."""
    if len(trial_runs) == 1:
        return trial_runs[0]

    def _mean(vals: list[float], digits: int = 3) -> float:
        return round(sum(vals) / len(vals), digits) if vals else 0.0

    def _agg_pct_block(key: str) -> dict[str, float]:
        return {
            p: _mean([float(r[key][p]) for r in trial_runs], 3)
            for p in ("p50", "p95", "p99")
        }

    tel_keys = [
        "kv_cache_peak_pct",
        "kv_cache_avg_pct",
        "running_peak",
        "running_avg",
        "waiting_peak",
        "waiting_avg",
        "in_system_avg",
        "prefix_cache_hit_rate_pct",
    ]
    agg_tel: dict[str, Any] = {}
    for tk in tel_keys:
        vals = [float(r["telemetry"][tk]) for r in trial_runs if tk in r.get("telemetry", {})]
        if vals:
            agg_tel[tk] = _mean(vals, 2)
    agg_tel["preemptions_delta"] = sum(
        int(r.get("telemetry", {}).get("preemptions_delta", 0)) for r in trial_runs
    )
    for opt_k in ("gpu_sm_util_avg_pct", "gpu_mem_bw_util_avg_pct", "gpu_mem_used_peak_gb", "gpu_power_avg_w"):
        vals = [float(r["telemetry"][opt_k]) for r in trial_runs if opt_k in r.get("telemetry", {})]
        if vals:
            agg_tel[opt_k] = round(max(vals) if "peak" in opt_k else sum(vals) / len(vals), 2)

    base = dict(trial_runs[0])
    base.update(
        {
            "num_requests": int(round(_mean([float(r["num_requests"]) for r in trial_runs], 0))),
            "ok_requests": int(round(_mean([float(r["ok_requests"]) for r in trial_runs], 0))),
            "failed_requests": sum(int(r["failed_requests"]) for r in trial_runs),
            "error_rate": _mean([float(r["error_rate"]) for r in trial_runs], 4),
            "wall_time_s": _mean([float(r["wall_time_s"]) for r in trial_runs], 3),
            "request_throughput_rps": _mean([float(r["request_throughput_rps"]) for r in trial_runs], 2),
            "output_throughput_tps": _mean([float(r["output_throughput_tps"]) for r in trial_runs], 2),
            "total_output_tokens": int(round(_mean([float(r["total_output_tokens"]) for r in trial_runs], 0))),
            "total_prompt_tokens": int(round(_mean([float(r["total_prompt_tokens"]) for r in trial_runs], 0))),
            "ttft_ms": _agg_pct_block("ttft_ms"),
            "tpot_ms": _agg_pct_block("tpot_ms"),
            "itl_ms": _agg_pct_block("itl_ms"),
            "e2e_ms": _agg_pct_block("e2e_ms"),
            "goodput_pct": _mean([float(r["goodput_pct"]) for r in trial_runs], 2),
            "slo_pass": all(bool(r["slo_pass"]) for r in trial_runs),
            "telemetry": agg_tel,
            "sample_errors": [e for r in trial_runs for e in r.get("sample_errors", [])][:3],
            "trials": len(trial_runs),
            "trials_ci95": {
                "output_throughput_tps": bootstrap_ci95([float(r["output_throughput_tps"]) for r in trial_runs]),
                "request_throughput_rps": bootstrap_ci95([float(r["request_throughput_rps"]) for r in trial_runs]),
                "ttft_p50_ms": bootstrap_ci95([float(r["ttft_ms"]["p50"]) for r in trial_runs]),
                "ttft_p95_ms": bootstrap_ci95([float(r["ttft_ms"]["p95"]) for r in trial_runs]),
                "ttft_p99_ms": bootstrap_ci95([float(r["ttft_ms"]["p99"]) for r in trial_runs]),
                "tpot_p95_ms": bootstrap_ci95([float(r["tpot_ms"]["p95"]) for r in trial_runs]),
                "itl_p95_ms": bootstrap_ci95([float(r["itl_ms"]["p95"]) for r in trial_runs]),
                "itl_p99_ms": bootstrap_ci95([float(r["itl_ms"]["p99"]) for r in trial_runs]),
                "goodput_pct": bootstrap_ci95([float(r["goodput_pct"]) for r in trial_runs]),
            },
            "trial_runs": [
                {k: v for k, v in r.items() if k != "drift_samples"} for r in trial_runs
            ],
        }
    )
    if "littles_law" in trial_runs[0]:
        ll_rows = [r["littles_law"] for r in trial_runs]
        base["littles_law"] = {
            "lambda_rps": ll_rows[0]["lambda_rps"],
            "effective_lambda_rps": _mean([float(x["effective_lambda_rps"]) for x in ll_rows], 3),
            "mean_e2e_s": _mean([float(x["mean_e2e_s"]) for x in ll_rows], 4),
            "L_predicted": _mean([float(x["L_predicted"]) for x in ll_rows], 3),
            "L_predicted_effective": _mean([float(x["L_predicted_effective"]) for x in ll_rows], 3),
            "L_observed": _mean([float(x["L_observed"]) for x in ll_rows], 3),
        }
    return base


async def run_poisson_arrival_rate(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    workload: str,
    arrival_rate_rps: float,
    duration_s: float,
    max_tokens: int,
    slos: dict[str, float],
    seed: int = 42,
) -> dict[str, Any]:
    """Open-loop Poisson arrival dispatch (Delta t ~ Exp(lambda)) + Little's Law check."""
    if arrival_rate_rps <= 0:
        raise ValueError(f"arrival_rate_rps must be > 0, got {arrival_rate_rps}")
    rng = random.Random(seed)
    arrivals: list[float] = []
    t_cur = 0.0
    while t_cur < duration_s:
        t_cur += rng.expovariate(arrival_rate_rps)
        if t_cur < duration_s:
            arrivals.append(t_cur)
    if not arrivals:
        arrivals = [0.0]

    samples = build_workload(workload, len(arrivals), max_tokens=max_tokens)
    collector = TelemetryCollector(base_url=base_url, interval_s=0.25)

    await collector.start()
    t0 = time.perf_counter()

    async def _dispatch(delay_s: float, sample: PromptSample) -> RequestMetrics:
        rem = delay_s - (time.perf_counter() - t0)
        if rem > 0:
            await asyncio.sleep(rem)
        return await stream_chat_completion(
            client=client,
            base_url=base_url,
            model=model,
            request_id=sample.request_id,
            messages=sample.messages,
            max_tokens=sample.max_tokens,
            temperature=0.0,
            tag=sample.tag,
        )

    results = await asyncio.gather(*(_dispatch(d, s) for d, s in zip(arrivals, samples)))
    wall_s = max(1e-6, time.perf_counter() - t0)
    telemetry = await collector.stop()

    ok_reqs = [r for r in results if r.ok]
    err_reqs = [r for r in results if not r.ok]

    ttfts = [r.ttft_ms for r in ok_reqs]
    tpots = [r.tpot_ms for r in ok_reqs if r.output_tokens > 1]
    e2es = [r.e2e_ms for r in ok_reqs]
    all_itls = [itl for r in ok_reqs for itl in r.itl_ms]
    total_out_tokens = sum(r.output_tokens for r in ok_reqs)
    total_prompt_tokens = sum(r.prompt_tokens for r in ok_reqs)

    ttft_slo = float(slos.get("ttft_p95_ms", 500.0))
    tpot_slo = float(slos.get("tpot_p95_ms", 35.0))
    good_reqs = [
        r for r in ok_reqs if r.ttft_ms <= ttft_slo and (r.tpot_ms <= tpot_slo or r.output_tokens <= 1)
    ]
    goodput_pct = (len(good_reqs) / len(results) * 100.0) if results else 0.0

    ttft_p95 = percentile(ttfts, 95)
    tpot_p95 = percentile(tpots, 95)
    error_rate = len(err_reqs) / len(results) if results else 1.0
    slo_pass = (
        error_rate <= float(slos.get("max_error_rate", 0.0))
        and ttft_p95 <= ttft_slo
        and tpot_p95 <= tpot_slo
        and telemetry.get("preemptions_delta", 0) <= int(slos.get("max_preemptions", 0))
    )

    mean_e2e_s = (sum(e2es) / len(e2es) / 1000.0) if e2es else 0.0
    eff_lambda_rps = len(ok_reqs) / wall_s
    l_predicted = round(arrival_rate_rps * mean_e2e_s, 3)
    l_predicted_effective = round(eff_lambda_rps * mean_e2e_s, 3)
    l_observed = round(float(telemetry.get("in_system_avg", 0.0)), 3)

    return {
        "arrival_rate_rps": arrival_rate_rps,
        "duration_s": duration_s,
        "num_requests": len(results),
        "ok_requests": len(ok_reqs),
        "failed_requests": len(err_reqs),
        "error_rate": round(error_rate, 4),
        "wall_time_s": round(wall_s, 3),
        "request_throughput_rps": round(eff_lambda_rps, 2),
        "output_throughput_tps": round(total_out_tokens / wall_s, 2),
        "total_output_tokens": total_out_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "ttft_ms": {
            "p50": percentile(ttfts, 50),
            "p95": ttft_p95,
            "p99": percentile(ttfts, 99),
        },
        "tpot_ms": {
            "p50": percentile(tpots, 50),
            "p95": tpot_p95,
            "p99": percentile(tpots, 99),
        },
        "itl_ms": {
            "p50": percentile(all_itls, 50),
            "p95": percentile(all_itls, 95),
            "p99": percentile(all_itls, 99),
        },
        "e2e_ms": {
            "p50": percentile(e2es, 50),
            "p95": percentile(e2es, 95),
            "p99": percentile(e2es, 99),
        },
        "goodput_pct": round(goodput_pct, 2),
        "slo_pass": slo_pass,
        "littles_law": {
            "lambda_rps": arrival_rate_rps,
            "effective_lambda_rps": round(eff_lambda_rps, 3),
            "mean_e2e_s": round(mean_e2e_s, 4),
            "L_predicted": l_predicted,
            "L_predicted_effective": l_predicted_effective,
            "L_observed": l_observed,
        },
        "telemetry": telemetry,
        "sample_errors": [r.error for r in err_reqs[:3]],
    }


async def run_benchmark(
    base_url: str,
    experiment: str,
    workload: str,
    concurrencies: list[int],
    requests_per_level: int,
    max_tokens: int,
    warmup_requests: int,
    output_dir: Path,
    slos: dict[str, float],
    trials: int = 1,
    arrival_rates: list[float] | None = None,
    arrival_duration_s: float = 15.0,
) -> Path:
    trials = max(1, int(trials))
    max_conn = max(max(concurrencies, default=32), 128 if arrival_rates else 32)
    limits = httpx.Limits(max_connections=max_conn + 32, max_keepalive_connections=max_conn + 16)
    async with httpx.AsyncClient(limits=limits) as client:
        # 1. Health check
        health = await client.get(f"{base_url}/health", timeout=10.0)
        health.raise_for_status()
        model = await discover_model(client, base_url)
        print(
            f"[runner] Connected to {base_url} | model={model} | experiment={experiment} | "
            f"workload={workload} | trials={trials}"
        )

        # 2. Warmup
        if warmup_requests > 0:
            print(f"[runner] Running {warmup_requests} warmup requests (excluded from stats)...")
            warmup_samples = build_workload(workload, warmup_requests, max_tokens=min(32, max_tokens))
            await asyncio.gather(
                *(
                    stream_chat_completion(
                        client, base_url, model, s.request_id, s.messages, max_tokens=s.max_tokens
                    )
                    for s in warmup_samples
                )
            )

        # 3. Closed-loop concurrency sweep
        sweep_results: list[dict[str, Any]] = []
        for c in concurrencies:
            n_req = max(requests_per_level, c)
            samples = build_workload(workload, n_req, max_tokens=max_tokens)
            trial_runs: list[dict[str, Any]] = []
            for t_idx in range(1, trials + 1):
                trial_suffix = f" [trial {t_idx}/{trials}]" if trials > 1 else ""
                print(
                    f"[runner] Sweeping concurrency={c:3d} ({n_req} requests, max_tokens={max_tokens}){trial_suffix}..."
                )
                trial_runs.append(await run_concurrency_level(client, base_url, model, samples, c, slos))

            res = _aggregate_trial_runs(trial_runs)
            sweep_results.append(res)
            badge = "PASS" if res["slo_pass"] else "FAIL"
            ci_note = ""
            if "trials_ci95" in res:
                ci = res["trials_ci95"]["output_throughput_tps"]
                ci_note = f" | 95% CI=[{ci['ci95_low']:.1f}, {ci['ci95_high']:.1f}]"
            print(
                f"         -> out_tps={res['output_throughput_tps']:7.1f} tok/s{ci_note} | "
                f"TTFT p50/p95={res['ttft_ms']['p50']:5.1f}/{res['ttft_ms']['p95']:5.1f}ms | "
                f"TPOT p50/p95={res['tpot_ms']['p50']:4.1f}/{res['tpot_ms']['p95']:4.1f}ms | "
                f"ITL p99={res['itl_ms']['p99']:5.1f}ms | "
                f"KV peak={res['telemetry']['kv_cache_peak_pct']:4.1f}% | "
                f"SLO={badge}"
            )

        # 4. Optional Open-loop Poisson arrival sweep (Little's Law validation)
        poisson_results: list[dict[str, Any]] = []
        for lam in arrival_rates or []:
            trial_runs = []
            for t_idx in range(1, trials + 1):
                trial_suffix = f" [trial {t_idx}/{trials}]" if trials > 1 else ""
                print(
                    f"[runner] Open-loop Poisson lambda={lam:5.2f} req/s "
                    f"(window={arrival_duration_s:.1f}s){trial_suffix}..."
                )
                trial_runs.append(
                    await run_poisson_arrival_rate(
                        client=client,
                        base_url=base_url,
                        model=model,
                        workload=workload,
                        arrival_rate_rps=lam,
                        duration_s=arrival_duration_s,
                        max_tokens=max_tokens,
                        slos=slos,
                        seed=42 + t_idx - 1,
                    )
                )
            pres = _aggregate_trial_runs(trial_runs)
            poisson_results.append(pres)
            ll = pres["littles_law"]
            badge = "PASS" if pres["slo_pass"] else "FAIL"
            print(
                f"         -> out_tps={pres['output_throughput_tps']:7.1f} tok/s | "
                f"TTFT p95/p99={pres['ttft_ms']['p95']:5.1f}/{pres['ttft_ms']['p99']:5.1f}ms | "
                f"Little's L(pred/obs)={ll['L_predicted']:.2f}/{ll['L_observed']:.2f} | "
                f"Goodput={pres['goodput_pct']:5.1f}% | SLO={badge}"
            )

    # 5. Save report JSON
    vllm_args: list[str] = []
    if DEFAULT_CONFIG.exists():
        try:
            cfg_all = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
            vllm_args = list(cfg_all.get("experiments", {}).get(experiment, {}).get("vllm_args", []))
        except Exception:
            vllm_args = []

    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = output_dir / f"{experiment}__{workload}__{ts}.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": ts,
        "experiment": experiment,
        "workload": workload,
        "base_url": base_url,
        "model": model,
        "vllm_args": vllm_args,
        "max_tokens": max_tokens,
        "slos": slos,
        "sweep": sweep_results,
    }
    if trials > 1:
        report["trials"] = trials
    if poisson_results:
        report["poisson_sweep"] = poisson_results
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[runner] Saved benchmark report -> {out_path}")
    notify_driftguard(report, out_path)
    return out_path


def notify_driftguard(report: dict[str, Any], report_path: Path) -> None:
    """Automatically push every completed lab run into DriftGuard (HTTP API or sibling SQLite DB)."""
    if os.environ.get("DRIFTGUARD_NOTIFY", "1").lower() in {"0", "false", "no"}:
        return

    payload = {
        "source_key": f"{report_path.parent.name}/{report_path.name}:{int(report_path.stat().st_mtime)}",
        "experiment": report["experiment"],
        "workload": report["workload"],
        "model": report["model"],
        "vllm_args": report.get("vllm_args", []),
        "vllm_version": os.environ.get("VLLM_VERSION", "lab"),
        "gpu_name": os.environ.get("LAB_GPU_NAME", "vLLM-Lab"),
        "endpoint_name": os.environ.get("DRIFTGUARD_ENDPOINT_NAME", "vllm-optimization-lab"),
        "batches": [
            {"concurrency": int(row["concurrency"]), "samples": row.get("drift_samples", [])}
            for row in report.get("sweep", [])
        ],
    }

    api_url = os.environ.get("DRIFTGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        resp = httpx.post(
            f"{api_url}/api/integrations/vllm-lab/ingest",
            json=payload,
            timeout=5.0,
        )
        if resp.status_code == 200:
            res = resp.json()
            print(
                f"[driftguard] Synced via API -> mode={res['tune_mode'].upper()} "
                f"({int(res['sampling_rate']*100)}%) | D(t)={res['current_drift_index']:.3f} | "
                f"dD/dt={res['current_velocity']:+.3f}"
                + (f" | report={res['report_id']}" if res.get("report_id") else "")
            )
            return
    except Exception:
        pass

    # Fallback: write directly into sibling DriftGuard repo's SQLite DB if present
    dg_root = Path(os.environ.get("DRIFTGUARD_PROJECT_DIR", str(ROOT_DIR.parent / "inference-drift-guard")))
    dg_python = dg_root / ".venv" / "bin" / "python3"
    dg_db = dg_root / ".driftguard" / "driftguard.db"
    if dg_python.exists():
        script = (
            "import asyncio, json, sys; "
            "from driftguard.storage import DriftStorage; "
            "from driftguard.lab_sync import LabRunPayload, LabSyncService; "
            "svc = LabSyncService(DriftStorage(sys.argv[1])); "
            "payload = LabRunPayload.model_validate(json.loads(sys.stdin.read())); "
            "res = asyncio.run(svc.ingest_lab_run(payload)); "
            "print(res.model_dump_json())"
        )
        try:
            proc = subprocess.run(
                [str(dg_python), "-c", script, str(dg_db)],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                res = json.loads(proc.stdout.strip().splitlines()[-1])
                print(
                    f"[driftguard] Auto-synced to local DB -> mode={res['tune_mode'].upper()} "
                    f"({int(res['sampling_rate']*100)}%) | D(t)={res['current_drift_index']:.3f} | "
                    f"dD/dt={res['current_velocity']:+.3f}"
                    + (f" | report={res['report_id']}" if res.get("report_id") else "")
                )
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E2E vLLM concurrency & open-loop Poisson benchmark.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="vLLM OpenAI base URL")
    parser.add_argument("--experiment", default="00_baseline_bf16", help="Label for this experiment run")
    parser.add_argument(
        "--workload",
        default="balanced_chat",
        choices=list(WORKLOAD_NAMES),
        help="Workload profile to benchmark",
    )
    parser.add_argument(
        "--concurrencies",
        default="1,8,32",
        help="Comma-separated concurrency levels (pass '' to skip closed-loop sweep when using --arrival-rate)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Repeat each concurrency / arrival-rate point N times and attach 95% bootstrap CIs when N > 1",
    )
    parser.add_argument(
        "--arrival-rate",
        default="",
        help="Comma-separated open-loop Poisson arrival rates lambda (req/s), e.g. '1,2,4'",
    )
    parser.add_argument(
        "--arrival-duration",
        type=float,
        default=15.0,
        help="Open-loop Poisson dispatch window in seconds per arrival rate (default: 15.0)",
    )
    parser.add_argument("--requests-per-level", type=int, default=16, help="Min requests per concurrency level")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max output tokens per request")
    parser.add_argument("--warmup", type=int, default=3, help="Number of warmup requests")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results", help="Output directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Config file for SLO thresholds")
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be >= 1")

    slos = {"ttft_p95_ms": 500.0, "tpot_p95_ms": 35.0, "max_error_rate": 0.0, "max_preemptions": 0}
    if args.config.exists():
        with args.config.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
            slos.update(cfg.get("defaults", {}).get("slos", {}))

    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    arrival_rates = [float(x.strip()) for x in args.arrival_rate.split(",") if x.strip()]
    if not concurrencies and not arrival_rates:
        parser.error("Provide at least one value in --concurrencies or --arrival-rate")

    asyncio.run(
        run_benchmark(
            base_url=args.base_url.rstrip("/"),
            experiment=args.experiment,
            workload=args.workload,
            concurrencies=concurrencies,
            requests_per_level=args.requests_per_level,
            max_tokens=args.max_tokens,
            warmup_requests=args.warmup,
            output_dir=args.output_dir,
            slos=slos,
            trials=args.trials,
            arrival_rates=arrival_rates or None,
            arrival_duration_s=args.arrival_duration,
        )
    )


if __name__ == "__main__":
    main()

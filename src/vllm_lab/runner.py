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
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from .client import RequestMetrics, discover_model, stream_chat_completion
from .metrics_scraper import TelemetryCollector
from .workloads import PromptSample, build_workload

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
) -> Path:
    limits = httpx.Limits(max_connections=max(concurrencies) + 32, max_keepalive_connections=max(concurrencies) + 16)
    async with httpx.AsyncClient(limits=limits) as client:
        # 1. Health check
        health = await client.get(f"{base_url}/health", timeout=10.0)
        health.raise_for_status()
        model = await discover_model(client, base_url)
        print(f"[runner] Connected to {base_url} | model={model} | experiment={experiment} | workload={workload}")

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

        # 3. Concurrency sweep
        sweep_results: list[dict[str, Any]] = []
        for c in concurrencies:
            n_req = max(requests_per_level, c)
            samples = build_workload(workload, n_req, max_tokens=max_tokens)
            print(f"[runner] Sweeping concurrency={c:3d} ({n_req} requests, max_tokens={max_tokens})...")
            res = await run_concurrency_level(client, base_url, model, samples, c, slos)
            sweep_results.append(res)
            badge = "PASS" if res["slo_pass"] else "FAIL"
            print(
                f"         -> out_tps={res['output_throughput_tps']:7.1f} tok/s | "
                f"TTFT p50/p95={res['ttft_ms']['p50']:5.1f}/{res['ttft_ms']['p95']:5.1f}ms | "
                f"TPOT p50/p95={res['tpot_ms']['p50']:4.1f}/{res['tpot_ms']['p95']:4.1f}ms | "
                f"ITL p99={res['itl_ms']['p99']:5.1f}ms | "
                f"KV peak={res['telemetry']['kv_cache_peak_pct']:4.1f}% | "
                f"SLO={badge}"
            )

    # 4. Save report JSON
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
    report = {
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
    parser = argparse.ArgumentParser(description="Run E2E vLLM concurrency sweep benchmark.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="vLLM OpenAI base URL")
    parser.add_argument("--experiment", default="00_baseline_bf16", help="Label for this experiment run")
    parser.add_argument(
        "--workload",
        default="balanced_chat",
        choices=["balanced_chat", "shared_prefix_rag", "mixed_long_prefill", "compute_kv_stress"],
        help="Workload profile to benchmark",
    )
    parser.add_argument("--concurrencies", default="1,8,32", help="Comma-separated concurrency levels")
    parser.add_argument("--requests-per-level", type=int, default=16, help="Min requests per concurrency level")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max output tokens per request")
    parser.add_argument("--warmup", type=int, default=3, help="Number of warmup requests")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results", help="Output directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Config file for SLO thresholds")
    args = parser.parse_args()

    slos = {"ttft_p95_ms": 500.0, "tpot_p95_ms": 35.0, "max_error_rate": 0.0, "max_preemptions": 0}
    if args.config.exists():
        with args.config.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
            slos.update(cfg.get("defaults", {}).get("slos", {}))

    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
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
        )
    )


if __name__ == "__main__":
    main()

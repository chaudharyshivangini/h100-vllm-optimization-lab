"""
Compare baseline vs optimized vLLM benchmark reports and diagnose bottlenecks.

Usage:
    PYTHONPATH=src python3 -m vllm_lab.compare results/*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def diagnose_level(level: dict[str, Any]) -> str:
    tel = level.get("telemetry", {})
    hints: list[str] = []
    if tel.get("preemptions_delta", 0) > 0:
        hints.append("KV thrashing (preemptions>0) -> raise gpu-memory-utilization or enable --kv-cache-dtype=fp8")
    elif tel.get("kv_cache_peak_pct", 0.0) > 90.0:
        hints.append("KV-cache near saturation (>90%) -> enable --kv-cache-dtype=fp8 or lower --max-model-len")
    if level["itl_ms"]["p99"] > max(45.0, level["tpot_ms"]["p50"] * 2.5):
        hints.append("P99 ITL spike (prefill stalling decode) -> enable --enable-chunked-prefill")
    if level["ttft_ms"]["p95"] > 350.0 and tel.get("prefix_cache_hit_rate_pct", 0.0) < 5.0:
        hints.append("High TTFT -> try --enable-prefix-caching (for shared prefixes) or FP8 compute")
    if not hints:
        hints.append("Healthy headroom (within latency & KV targets)")
    return "; ".join(hints)


def format_delta(base: float, curr: float, lower_is_better: bool = True) -> str:
    if base <= 0:
        return "n/a"
    pct = ((curr - base) / base) * 100.0
    sign = "+" if pct >= 0 else ""
    if lower_is_better:
        marker = "BETTER" if pct < -2.0 else ("WORSE" if pct > 2.0 else "~same")
    else:
        marker = "BETTER" if pct > 2.0 else ("WORSE" if pct < -2.0 else "~same")
    return f"{sign}{pct:.1f}% ({marker})"


def compare_reports(
    paths: list[Path],
    target_concurrency: int | None = None,
    gpu_usd_per_hr: float = 3.50,
) -> str:
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    # Sort so baseline (00_*) appears first
    reports.sort(key=lambda r: (r["experiment"], r["workload"], r["timestamp_utc"]))

    # Group by workload so we only compare apples-to-apples
    by_workload: dict[str, list[dict[str, Any]]] = {}
    for rep in reports:
        by_workload.setdefault(rep["workload"], []).append(rep)

    lines: list[str] = [
        "# vLLM GPU Inference Optimization Comparison Report\n",
        f"_Unit economics assume `${gpu_usd_per_hr:.2f}/hr` GPU cost (override with `--gpu-usd-per-hr`)._\n",
    ]

    for workload, group in by_workload.items():
        lines.append(f"## Workload: `{workload}`\n")
        # Pick highest common concurrency if not explicitly specified
        all_concs = sorted({lvl["concurrency"] for rep in group for lvl in rep["sweep"]})
        conc = target_concurrency if target_concurrency in all_concs else all_concs[-1]
        lines.append(f"Comparing at concurrency **`C={conc}`**:\n")

        header = (
            "| Experiment | Out tok/s | vs Base | TTFT p95 (ms) | TPOT p95 (ms) | "
            "ITL p99 (ms) | KV Peak % | APC Hit % | Goodput | $/1M Goodput | SLO |"
        )
        sep = "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        lines.extend([header, sep])

        base_level: dict[str, Any] | None = None
        diagnostics: list[tuple[str, str]] = []

        for rep in group:
            level = next((x for x in rep["sweep"] if x["concurrency"] == conc), None)
            if level is None:
                continue
            if base_level is None:
                base_level = level
                delta_str = "baseline"
            else:
                delta_str = format_delta(
                    base_level["output_throughput_tps"],
                    level["output_throughput_tps"],
                    lower_is_better=False,
                )

            tel = level["telemetry"]
            slo_badge = "PASS" if level["slo_pass"] else "FAIL"
            t_good = level["output_throughput_tps"] * (level["goodput_pct"] / 100.0)
            usd_per_1m = f"${(gpu_usd_per_hr * 1e6) / (3600.0 * t_good):.2f}" if t_good > 0 else "inf"
            lines.append(
                f"| `{rep['experiment']}` | {level['output_throughput_tps']:.1f} | {delta_str} | "
                f"{level['ttft_ms']['p95']:.1f} | {level['tpot_ms']['p95']:.1f} | "
                f"{level['itl_ms']['p99']:.1f} | {tel['kv_cache_peak_pct']:.1f}% | "
                f"{tel['prefix_cache_hit_rate_pct']:.1f}% | {level['goodput_pct']:.1f}% | {usd_per_1m} | {slo_badge} |"
            )
            diagnostics.append((rep["experiment"], diagnose_level(level)))

        lines.append("\n### Automated Bottleneck Diagnosis\n")
        for exp_name, diag in diagnostics:
            lines.append(f"- **`{exp_name}`**: {diag}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare vLLM benchmark JSON reports.")
    parser.add_argument("files", nargs="+", type=Path, help="Benchmark JSON files to compare")
    parser.add_argument("--concurrency", type=int, default=None, help="Specific concurrency level to compare")
    parser.add_argument("--gpu-usd-per-hr", type=float, default=3.50, help="Reference GPU $/hr for $/1M goodput tok")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write Markdown report")
    args = parser.parse_args()

    md = compare_reports(args.files, target_concurrency=args.concurrency, gpu_usd_per_hr=args.gpu_usd_per_hr)
    print(md)
    if args.out is not None:
        args.out.write_text(md, encoding="utf-8")
        print(f"\n[compare] Wrote Markdown report to {args.out}")


if __name__ == "__main__":
    main()

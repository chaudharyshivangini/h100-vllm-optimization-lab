"""
Background telemetry scraper for vLLM Prometheus /metrics and nvidia-smi.

Captures the exact server-side signals needed to diagnose bottlenecks:
- KV cache utilization (vllm:kv_cache_usage_perc / vllm:gpu_cache_usage_perc)
- Running vs waiting queue depth
- Preemptions (KV cache thrashing!)
- Prefix cache hit rate
- NVIDIA GPU SM utilization, memory usage, and power draw (when nvidia-smi is present)
"""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

import httpx

PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?[0-9.eE+-]+)")


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse Prometheus exposition text into summed metric values by metric name."""
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(3))
        except ValueError:
            continue
        metrics[name] = metrics.get(name, 0.0) + val
    return metrics


def _first_present(metrics: dict[str, float], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        if k in metrics:
            return metrics[k]
    return default


def sample_nvidia_smi() -> dict[str, float] | None:
    """Capture instantaneous GPU SM util, memory util, and power draw via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        )
        rows = [r.strip().split(",") for r in out.strip().splitlines() if r.strip()]
        if not rows:
            return None
        gpu_util = sum(float(r[0]) for r in rows) / len(rows)
        mem_bw_util = sum(float(r[1]) for r in rows) / len(rows)
        mem_used_mb = sum(float(r[2]) for r in rows) / len(rows)
        mem_total_mb = sum(float(r[3]) for r in rows) / len(rows)
        power_w = sum(float(r[4]) for r in rows) / len(rows)
        return {
            "gpu_sm_util_pct": round(gpu_util, 2),
            "gpu_mem_bw_util_pct": round(mem_bw_util, 2),
            "gpu_mem_used_gb": round(mem_used_mb / 1024.0, 2),
            "gpu_mem_total_gb": round(mem_total_mb / 1024.0, 2),
            "gpu_power_w": round(power_w, 1),
        }
    except Exception:
        return None


@dataclass
class TelemetryCollector:
    base_url: str
    interval_s: float = 0.5
    kv_cache_samples: list[float] = field(default_factory=list)
    running_samples: list[float] = field(default_factory=list)
    waiting_samples: list[float] = field(default_factory=list)
    gpu_samples: list[dict[str, float]] = field(default_factory=list)
    _start_snapshot: dict[str, float] = field(default_factory=dict)
    _end_snapshot: dict[str, float] = field(default_factory=dict)
    _stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    _task: asyncio.Task[None] | None = None

    async def _fetch_prom(self, client: httpx.AsyncClient) -> dict[str, float]:
        try:
            resp = await client.get(f"{self.base_url}/metrics", timeout=2.0)
            if resp.status_code == 200:
                return parse_prometheus_text(resp.text)
        except httpx.HTTPError:
            pass
        return {}

    async def _loop(self) -> None:
        async with httpx.AsyncClient() as client:
            while not self._stop_event.is_set():
                snap = await self._fetch_prom(client)
                if snap:
                    kv_pct = _first_present(
                        snap,
                        "vllm:kv_cache_usage_perc",
                        "vllm:gpu_cache_usage_perc",
                    )
                    # vLLM reports ratio [0.0, 1.0]; normalize to percentage [0, 100]
                    if kv_pct <= 1.0:
                        kv_pct *= 100.0
                    self.kv_cache_samples.append(kv_pct)
                    self.running_samples.append(_first_present(snap, "vllm:num_requests_running"))
                    self.waiting_samples.append(_first_present(snap, "vllm:num_requests_waiting"))
                    self._end_snapshot = snap

                # Offload blocking nvidia-smi subprocess so the async load generator never stalls
                gpu = await asyncio.to_thread(sample_nvidia_smi)
                if gpu is not None:
                    self.gpu_samples.append(gpu)

                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    pass
            # Final counter snapshot after load finishes
            final = await self._fetch_prom(client)
            if final:
                self._end_snapshot = final

    async def start(self) -> None:
        self._stop_event.clear()
        # Await initial counter snapshot BEFORE load starts so short sweeps never skew deltas
        async with httpx.AsyncClient() as client:
            self._start_snapshot = await self._fetch_prom(client)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._task is not None:
            await self._task

        def _delta(*keys: str) -> float:
            end_v = _first_present(self._end_snapshot, *keys)
            start_v = _first_present(self._start_snapshot, *keys)
            return max(0.0, end_v - start_v)

        preemptions = _delta("vllm:num_preemptions_total", "vllm:num_preemptions")
        prefix_hits = _delta("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
        prefix_queries = _delta("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
        prefix_hit_rate_pct = (prefix_hits / prefix_queries * 100.0) if prefix_queries > 0 else 0.0

        running_avg = (
            sum(self.running_samples) / len(self.running_samples)
            if self.running_samples
            else 0.0
        )
        waiting_avg = (
            sum(self.waiting_samples) / len(self.waiting_samples)
            if self.waiting_samples
            else 0.0
        )

        summary: dict[str, Any] = {
            "kv_cache_peak_pct": round(max(self.kv_cache_samples, default=0.0), 2),
            "kv_cache_avg_pct": round(
                sum(self.kv_cache_samples) / len(self.kv_cache_samples), 2
            )
            if self.kv_cache_samples
            else 0.0,
            "running_peak": round(max(self.running_samples, default=0.0), 1),
            "running_avg": round(running_avg, 2),
            "waiting_peak": round(max(self.waiting_samples, default=0.0), 1),
            "waiting_avg": round(waiting_avg, 2),
            "in_system_avg": round(running_avg + waiting_avg, 2),
            "preemptions_delta": int(round(preemptions)),
            "prefix_cache_hit_rate_pct": round(prefix_hit_rate_pct, 2),
        }

        if self.gpu_samples:
            summary["gpu_sm_util_avg_pct"] = round(
                sum(g["gpu_sm_util_pct"] for g in self.gpu_samples) / len(self.gpu_samples), 1
            )
            summary["gpu_mem_bw_util_avg_pct"] = round(
                sum(g["gpu_mem_bw_util_pct"] for g in self.gpu_samples) / len(self.gpu_samples), 1
            )
            summary["gpu_mem_used_peak_gb"] = round(
                max(g["gpu_mem_used_gb"] for g in self.gpu_samples), 2
            )
            summary["gpu_power_avg_w"] = round(
                sum(g["gpu_power_w"] for g in self.gpu_samples) / len(self.gpu_samples), 1
            )

        return summary

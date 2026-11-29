"""
Colab Credit Limit Detector & GPU Hardware Optimizer (`CreditGuard`).

Tracks live Compute Unit (CU) burn across a Colab session, enforces hard
credit-budget guardrails before launching expensive vLLM runs, detects idle
GPU waste via `nvidia-smi`, and recommends the lowest-cost GPU SKU for each
optimization experiment.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GpuSpec:
    sku: str
    vram_gb: int
    compute_cap: tuple[int, int]
    supports_bf16: bool
    supports_fp8: bool
    est_cu_per_hr: float
    hbm_bw_tb_s: float


COLAB_GPU_CATALOG: tuple[GpuSpec, ...] = (
    GpuSpec("T4",       16, (7, 5),  False, False, 1.96, 0.32),
    GpuSpec("L4",       24, (8, 9),  True,  True,  4.82, 0.30),
    GpuSpec("A100",     80, (8, 0),  True,  False, 11.77, 2.04),
    GpuSpec("RTX PRO",  96, (12, 0), True,  True,  12.50, 1.60),
    GpuSpec("H100",     80, (9, 0),  True,  True,  18.50, 3.35),
)


def match_gpu_spec(gpu_name: str) -> GpuSpec:
    upper = gpu_name.upper()
    for spec in COLAB_GPU_CATALOG:
        if spec.sku in upper:
            return spec
    if "BLACKWELL" in upper or "6000" in upper:
        return GpuSpec("G4-Blackwell", 96, (12, 0), True, True, 12.50, 1.60)
    return GpuSpec(gpu_name, 16, (8, 0), True, False, 8.0, 1.0)


def read_gpu_utilization() -> tuple[float, float] | None:
    """Return (sm_util_pct, mem_used_gb) from nvidia-smi, or None if unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        )
        sm, mem_mb = out.strip().splitlines()[0].split(",")
        return float(sm), float(mem_mb) / 1024.0
    except Exception:
        return None


class CreditBudgetExceeded(RuntimeError):
    """Raised when starting a new experiment would breach your configured CU limit."""


@dataclass
class CreditGuard:
    gpu_name: str
    starting_cu: float | None = None        # Set from Colab Resources pane (e.g. 95.4)
    cu_per_hr_override: float | None = None # Set from Colab Resources pane usage rate
    max_session_cu: float = 3.0             # Hard cap for THIS notebook session
    min_reserve_cu: float = 15.0            # Never let account balance drop below this
    warn_at_pct: float = 0.75               # Warn at 75% of session cap
    start_ts: float = field(default_factory=time.monotonic)
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def spec(self) -> GpuSpec:
        return match_gpu_spec(self.gpu_name)

    @property
    def cu_per_hr(self) -> float:
        return self.cu_per_hr_override if self.cu_per_hr_override is not None else self.spec.est_cu_per_hr

    @property
    def elapsed_minutes(self) -> float:
        return (time.monotonic() - self.start_ts) / 60.0

    @property
    def session_cu_used(self) -> float:
        return (self.elapsed_minutes / 60.0) * self.cu_per_hr

    @property
    def remaining_account_cu(self) -> float | None:
        if self.starting_cu is None:
            return None
        return max(0.0, self.starting_cu - self.session_cu_used)

    @property
    def session_cu_left(self) -> float:
        return max(0.0, self.max_session_cu - self.session_cu_used)

    def status_line(self, stage: str = "") -> str:
        tag = f"[{stage}] " if stage else ""
        acct = (
            f" | Est. Account Left: {self.remaining_account_cu:.2f} CU (reserve={self.min_reserve_cu:.1f})"
            if self.remaining_account_cu is not None
            else ""
        )
        util = read_gpu_utilization()
        idle_warn = ""
        if util is not None and util[0] < 5.0 and self.elapsed_minutes > 2.0:
            idle_warn = f" | [IDLE ALERT: GPU SM={util[0]:.0f}% — disconnect if done!]"
        return (
            f"[CreditGuard] {tag}GPU={self.spec.sku} ({self.cu_per_hr:.2f} CU/hr) | "
            f"Elapsed={self.elapsed_minutes:.1f}m | Session={self.session_cu_used:.2f}/{self.max_session_cu:.2f} CU"
            f"{acct}{idle_warn}"
        )

    def check_before_experiment(self, experiment: str, est_minutes: float = 2.0) -> None:
        """Enforce hard credit budget BEFORE launching a new vLLM server."""
        projected_cost = (est_minutes / 60.0) * self.cu_per_hr
        projected_session = self.session_cu_used + projected_cost

        print(self.status_line(f"Pre-check: {experiment}"))
        if projected_session > self.max_session_cu:
            raise CreditBudgetExceeded(
                f"Blocked '{experiment}': projected session spend ({projected_session:.2f} CU) "
                f"exceeds max_session_cu ({self.max_session_cu:.2f} CU). "
                f"Raise max_session_cu or disconnect runtime to save credits."
            )
        if self.remaining_account_cu is not None:
            projected_rem = self.remaining_account_cu - projected_cost
            if projected_rem < self.min_reserve_cu:
                raise CreditBudgetExceeded(
                    f"Blocked '{experiment}': projected balance ({projected_rem:.2f} CU) "
                    f"would drop below min_reserve_cu ({self.min_reserve_cu:.2f} CU)."
                )
        if self.session_cu_used >= self.max_session_cu * self.warn_at_pct:
            print(
                f"[CreditGuard WARN] You have used {self.session_cu_used:.2f}/{self.max_session_cu:.2f} CU "
                f"({self.session_cu_used / self.max_session_cu * 100:.0f}% of session cap)!"
            )

        self.events.append(
            {
                "stage": experiment,
                "elapsed_min": round(self.elapsed_minutes, 2),
                "session_cu": round(self.session_cu_used, 3),
                "projected_cu": round(projected_cost, 3),
            }
        )

    def hardware_optimizer_report(self, need_fp8: bool = True, model_params_b: float = 3.0) -> str:
        """Recommend the most credit-efficient Colab GPU for the user's workload."""
        lines = [
            "=== Colab Hardware & Credit Optimizer ===",
            f"Target workload: ~{model_params_b:.0f}B model | Requires FP8: {need_fp8}",
            "",
            f"{'GPU':6s} | {'VRAM':6s} | {'FP8':5s} | {'Rate (CU/hr)':12s} | {'Hrs w/ Balance':14s} | Recommendation",
            "-" * 88,
        ]
        min_vram = max(14, int(model_params_b * 2.5))
        eligible: list[GpuSpec] = []
        for spec in COLAB_GPU_CATALOG:
            fits = spec.vram_gb >= min_vram and (spec.supports_fp8 or not need_fp8)
            if fits:
                eligible.append(spec)

        cheapest = min(eligible, key=lambda s: s.est_cu_per_hr) if eligible else None
        for spec in COLAB_GPU_CATALOG:
            hrs_str = (
                f"{(self.remaining_account_cu / spec.est_cu_per_hr):.1f} hrs"
                if self.remaining_account_cu is not None
                else "n/a"
            )
            if cheapest and spec.sku == cheapest.sku:
                rec = "BEST CREDIT VALUE (use for dev & full lab!)"
            elif spec.sku == "H100":
                rec = "Use ONLY for final 5-min production benchmark"
            elif spec.vram_gb < min_vram:
                rec = f"Too small ({spec.vram_gb}GB < ~{min_vram}GB needed)"
            elif not spec.supports_bf16:
                rec = "Cheapest (FP16 only; no BF16/FP8)"
            elif need_fp8 and not spec.supports_fp8:
                rec = "Good for BF16 (Steps 0-3), skips FP8"
            else:
                rec = "Viable (higher credit burn than optimal)"
            lines.append(
                f"{spec.sku:6s} | {spec.vram_gb:4d}GB | {('Yes' if spec.supports_fp8 else 'No'):5s} | "
                f"{spec.est_cu_per_hr:10.2f}/h | {hrs_str:14s} | {rec}"
            )
        return "\n".join(lines)

#!/usr/bin/env python3
"""
Config-Driven vLLM Server Launcher for GPU Optimization Experiments.

Reads an experiment profile from configs/experiments.yaml, prints the exact
`vllm serve` command along with an explanation of every optimization flag,
launches the server, and waits until /health returns 200 OK.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT_DIR / "configs" / "experiments.yaml"


def load_experiment(config_path: Path, experiment_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    defaults = cfg.get("defaults", {})
    experiments = cfg.get("experiments", {})
    if experiment_name not in experiments:
        available = ", ".join(experiments.keys())
        raise SystemExit(f"Unknown experiment '{experiment_name}'. Available: {available}")
    return defaults, experiments[experiment_name]


def wait_for_health(base_url: str, proc: subprocess.Popen[bytes], timeout_s: int = 300) -> None:
    health_url = f"{base_url}/health"
    start = time.monotonic()
    print(f"\n[launcher] Polling {health_url} (timeout={timeout_s}s)...")
    while time.monotonic() - start < timeout_s:
        if proc.poll() is not None:
            raise SystemExit(f"[launcher] vLLM process exited early with code {proc.returncode}.")
        try:
            resp = httpx.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                elapsed = time.monotonic() - start
                print(f"[launcher] Server is READY in {elapsed:.1f}s! ({base_url})")
                return
        except httpx.HTTPError:
            pass
        time.sleep(2.0)
    proc.terminate()
    raise SystemExit(f"[launcher] Timed out waiting for {health_url} after {timeout_s}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch vLLM for a controlled GPU optimization experiment.")
    parser.add_argument("--experiment", default="00_baseline_bf16", help="Experiment name from configs/experiments.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to experiments.yaml")
    parser.add_argument("--model", default=None, help="Override Hugging Face model ID")
    parser.add_argument("--port", type=int, default=None, help="Override server port")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved vllm serve command and experiment notes without launching")
    parser.add_argument("--list", action="store_true", help="List all available experiment profiles")
    args = parser.parse_args()

    if args.list:
        with args.config.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        print("Available experiments:")
        for name, exp in cfg["experiments"].items():
            print(f"  - {name:26s} | {exp['lesson_step']}")
        return

    defaults, exp = load_experiment(args.config, args.experiment)
    model = args.model or exp.get("model_override") or defaults["model"]
    host = defaults.get("host", "0.0.0.0")
    port = args.port or defaults.get("port", 8000)

    cmd = [
        "vllm",
        "serve",
        model,
        f"--host={host}",
        f"--port={port}",
        *exp.get("vllm_args", []),
    ]

    print("=" * 72)
    print(f" Experiment: {args.experiment} — {exp['lesson_step']}")
    print("=" * 72)
    print(f" Goal:       {exp['goal']}")
    print(f" Hypothesis: {exp['hypothesis']}")
    print("\n Flag Breakdown:")
    for flag, note in exp.get("flag_explanations", {}).items():
        print(f"   {flag:34s} -> {note}")
    print("\n Exact Command:")
    print("   " + " \\\n     ".join(cmd))
    print("=" * 72)

    if args.dry_run:
        return

    env = os.environ.copy()
    # Useful for clean PyTorch/CUDA allocator behavior on H100
    env.setdefault("VLLM_LOGGING_LEVEL", "INFO")

    proc = subprocess.Popen(cmd, env=env)

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"\n[launcher] Received signal {signum}, shutting down vLLM cleanly...")
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    wait_for_health(f"http://127.0.0.1:{port}", proc)
    print("[launcher] Server running. Press Ctrl+C to stop.")
    proc.wait()


if __name__ == "__main__":
    main()

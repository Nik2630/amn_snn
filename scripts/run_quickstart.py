from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AMN quickstart via unified experiment runner.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment config yaml")
    parser.add_argument("--output", type=str, default="outputs/quickstart/amn_summary.json")
    parser.add_argument("--epochs-per-task", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runner = Path(__file__).with_name("run_experiment.py")
    cmd = [
        sys.executable,
        str(runner),
        "--config",
        args.config,
        "--method",
        "amn",
        "--output",
        args.output,
        "--epochs-per-task",
        str(args.epochs_per_task),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

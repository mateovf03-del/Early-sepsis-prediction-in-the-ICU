#!/usr/bin/env python3
"""Run all reproducible analysis stages in the documented order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    for script in (
        "01_eda_and_split.py",
        "02_train_eval_main.py",
        "03_cross_hospital.py",
        "04_interpretability.py",
    ):
        command = [
            sys.executable,
            str(ROOT / "scripts" / script),
            "--config",
            args.config,
        ]
        print(f"\n==> {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

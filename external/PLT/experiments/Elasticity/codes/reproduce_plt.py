"""Prepare data, train, and evaluate the Elasticity PLT benchmark."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .plt_config import default_config, load_config, workspace_for
from .data import processed_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_config()))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be combined")
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    if args.prepare_data or not processed_path(config).is_file():
        command = [
            sys.executable, "-m", "experiments.Elasticity.codes.prepare_data",
            "--config", str(config_path),
        ]
        subprocess.run(command, check=True)
    workspace = workspace_for(config)
    if not args.skip_training:
        command = [
            sys.executable, "-m", "experiments.Elasticity.codes.train_plt",
            "--config", str(config_path), "--device", args.device,
        ]
        if args.epochs is not None:
            command.extend(("--epochs", str(args.epochs)))
        if args.resume and (workspace / "checkpoints" / "last.pt").is_file():
            command.append("--resume")
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run(command, check=True)
    if not args.skip_evaluation:
        subprocess.run(
            [
                sys.executable, "-m", "experiments.Elasticity.codes.evaluate_plt",
                "--workspace", str(workspace), "--device", args.device,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()

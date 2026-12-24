"""Prepare, train, and evaluate direct time-conditioned Plasticity PLT."""

from __future__ import annotations

import argparse

from .plt_config import default_config, load_config, resolve_config, workspace_for
from .data import prepare_data, processed_path
from .evaluate_plt import evaluate_workspace
from .train_plt import train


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
    config = resolve_config(
        load_config(args.config), device=args.device, epochs=args.epochs
    )
    if args.prepare_data or not processed_path(config).is_file():
        prepare_data(config)
    workspace = workspace_for(config)
    if not args.skip_training:
        resume = args.resume and (workspace / "checkpoints" / "last.pt").is_file()
        train(config, workspace=workspace, resume=resume, overwrite=args.overwrite)
    if not args.skip_evaluation:
        evaluate_workspace(workspace, device_name=args.device)


if __name__ == "__main__":
    main()

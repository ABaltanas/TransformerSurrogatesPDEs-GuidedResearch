"""Train and evaluate Elasticity attention-component ablations.

The shared training and evaluation loops use variant-specific model builders
within a restoring context.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

from experiments.common import source_tree_fingerprint
from experiments.Elasticity.codes import train_plt, evaluate_plt
from experiments.Elasticity.codes.plt_config import workspace_for
from experiments.Elasticity.codes.data import processed_path
from .config import load_config, resolve_config
from .model import build_model


def experiment_source_fingerprint():
    root = Path(__file__).resolve().parents[3]
    return source_tree_fingerprint(
        (root / "experiments/common", root / "experiments/Elasticity/codes",
         root / "experiments/Elasticity/ablations"), relative_to=root,
    )


@contextmanager
def ablation_runtime(variant):
    """Process-local dependency injection, restored even after an exception."""
    overrides = {
        "build_model": build_model,
        "load_config": load_config,
        "experiment_source_fingerprint": experiment_source_fingerprint,
        "CHECKPOINT_MODEL_NAME": f"ELASTICITY_PLT_ABLATION_{variant.upper()}",
        "EXPERIMENT_FAMILY": f"geo_fno_elasticity_ablation_{variant}",
    }
    originals = []
    try:
        for module in (train_plt, evaluate_plt):
            for name, value in overrides.items():
                originals.append((module, name, getattr(module, name)))
                setattr(module, name, value)
        yield
    finally:
        for module, name, value in reversed(originals):
            setattr(module, name, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be combined")
    if args.skip_training and (args.resume or args.overwrite or args.epochs is not None):
        parser.error("Training controls cannot be used with --skip-training")
    config = resolve_config(load_config(args.config), device=args.device, epochs=args.epochs)
    workspace = workspace_for(config)
    # Require a separately prepared cache so concurrent runs can share it.
    if not processed_path(config).is_file():
        raise FileNotFoundError(
            f"Missing reference cache: {processed_path(config)}. Prepare it separately "
            "before starting concurrent jobs; see ablations/README.md."
        )
    variant = config["model"]["ablation"]
    print(f"Elasticity ablation: {variant}; workspace: {workspace}", flush=True)
    with ablation_runtime(variant):
        if not args.skip_training:
            train_plt.train(config, workspace=workspace, resume=args.resume, overwrite=args.overwrite)
        if not args.skip_evaluation:
            saved = load_config(workspace / "config.resolved.yaml")
            if saved["model"]["ablation"] != variant:
                raise ValueError("Workspace ablation does not match the requested config")
            evaluate_plt.evaluate_workspace(workspace, device_name=args.device)


if __name__ == "__main__":
    main()

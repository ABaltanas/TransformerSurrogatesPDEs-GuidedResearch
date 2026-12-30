"""CLI entry point for unified full-mesh 3D DrivAerML physical evaluation.

Evaluates a trained PLT, uPDEt-KNN, or SMART checkpoint on the locked 60-case
DrivAerML test partition directly against raw full-resolution HDF5 meshes
(``boundary_<id>.h5`` and ``volume_<id>_filtered.h5``) using chunked inference.

Usage:
  python scripts/evaluate_drivaer_model.py \\
      --arch plt \\
      --checkpoint models/PLT/<exp>/<run>/best.pt \\
      --data_dir data/processed/ds_drivaer_aero \\
      --output_dir results/DrivAerEval/<run>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.drivaer import plt_graph_cache_key
from src.evaluation.drivaer_evaluator import DrivAerEvaluator
from src.training.wrappers import PLTModelWrapper, SMARTModelWrapper, UPDEtModelWrapper


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for DrivAerML full-mesh evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a DrivAerML 3D surrogate checkpoint on the locked test split."
    )
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=["plt", "updet", "smart"],
        help="Model architecture family.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint (.pt) containing model_state_dict.",
    )
    parser.add_argument(
        "--model_config",
        type=Path,
        default=None,
        help="Optional path to model_config.json (defaults to sibling of checkpoint).",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_drivaer_aero",
        help="Preprocessed DrivAerML directory.",
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=None,
        help="Optional override path to raw DrivAerML HDF5 root.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for drivaer_eval_summary.json and markdown report.",
    )
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate.")
    parser.add_argument("--query_chunk_size", type=int, default=8192, help="Query chunk size.")
    parser.add_argument("--geo_points", type=int, default=32768, help="Geo support size (SMART/uPDEt).")
    parser.add_argument("--max_cases", type=int, default=None, help="Optional case limit for smoke eval.")
    parser.add_argument("--max_eval_points", type=int, default=None, help="Optional point cap per car.")
    parser.add_argument("--no_volume", action="store_true", help="Skip volume evaluation (Track 1).")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device.",
    )
    return parser.parse_args()


def _build_wrapper(arch: str, cfg: Dict[str, Any], device: str) -> Any:
    """Instantiate the architecture-specific ModelWrapper from saved model config."""
    cfg_copy = dict(cfg)
    if arch == "plt":
        cfg_copy["device"] = device
        return PLTModelWrapper(cfg_copy)
    if arch == "updet":
        cfg_copy["device"] = device
        return UPDEtModelWrapper(cfg_copy)
    if arch == "smart":
        return SMARTModelWrapper(cfg_copy)
    raise ValueError(f"Unsupported architecture '{arch}'.")


def main() -> None:
    """Load checkpoint and execute full-mesh DrivAerML evaluation."""
    args = parse_args()
    cfg_path = (
        args.model_config
        if args.model_config is not None
        else args.checkpoint.parent / "model_config.json"
    )
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Model config JSON not found at {cfg_path}. Pass --model_config explicitly."
        )
    with open(cfg_path, "r", encoding="utf-8") as f:
        model_cfg = json.load(f)

    wrapper = _build_wrapper(args.arch, model_cfg, args.device)
    cond_dim = int(model_cfg.get("cond_dim", model_cfg.get("parameter_channels", 16)))
    plt_nbr_key = (
        plt_graph_cache_key(
            float(model_cfg["radius"]), int(model_cfg["max_neighbors"])
        )
        if args.arch == "plt"
        else None
    )

    evaluator = DrivAerEvaluator(
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        query_chunk_size=args.query_chunk_size,
        geo_points_per_field=args.geo_points,
        eval_volume=not args.no_volume,
    )
    summary = evaluator.evaluate(
        model_wrapper=wrapper,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        split=args.split,
        cond_dim=cond_dim,
        plt_nbr_key=plt_nbr_key,
        max_cases=args.max_cases,
        max_eval_points=args.max_eval_points,
    )
    pm = summary["physical_metrics"]
    print(
        f"[DrivAerEval] {args.arch.upper()} | split={args.split} ({pm['num_cases']} cases) | "
        f"Surf Rel-L2={pm['surface_rel_l2_global_mean']:.4f} | "
        f"Cd MAE={pm['cd_mae']:.4f} (R2={pm['cd_r2']:.4f})"
    )


if __name__ == "__main__":
    main()

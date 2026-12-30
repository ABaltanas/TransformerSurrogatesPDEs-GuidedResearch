#!/usr/bin/env python3
"""Post-hoc FLOPs profiler and telemetry backfill utility for PLT, uPDEt, and SMART.

Measures exact floating-point operations per forward pass and per effective training
optimizer step (forward + native loss + backward, scaled by
``gradient_accumulation_steps``) using ``torch.utils.flop_counter.FlopCounterMode``.

Supports two input modes:
1. Single run directory (``--model_dir``): parses architecture and batch settings
   directly from ``parametros.txt`` and optionally regenerates compute-axis curves
   (``training_compute_curves.png`` and ``training_history.csv``) via
   ``--backfill_metrics``.
2. Sweep YAML/JSON file (``--config``): profiles every planned run combination
   (e.g., P1-P3, U1-U3, or S1-S3) in one invocation.
"""

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.flop_counter import FlopCounterMode

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.training_history import TrainingTelemetryAnalyzer
from src.training.batch_loaders import (
    DieDatasetPointSetBatchLoader,
    DieDatasetSurfVolBatchLoader,
)
from src.training.interfaces import BatchLoader, LossEngine, ModelWrapper
from src.training.losses import (
    PLTPerSampleRelL2LossEngine,
    SMARTCombinedRelL2LossEngine,
    UPDEtChannelRelL2LossEngine,
)
from src.training.wrappers.plt_wrapper import PLTModelWrapper
from src.training.wrappers.smart_wrapper import SMARTModelWrapper
from src.training.wrappers.updet_wrapper import UPDEtModelWrapper


class SyntheticPlasticityDataset(Dataset):
    """Deterministic synthetic dataset matching ``ds_plasticity_temporal`` shapes.

    Parameters
    ----------
    num_samples : int
        Number of synthetic forging snapshots to synthesize.
    nx : int, default=101
        Number of nodes along billet length (axis 1).
    ny : int, default=31
        Number of nodes along billet thickness (axis 2, descending y).
    """

    def __init__(self, num_samples: int, nx: int = 101, ny: int = 31) -> None:
        self.num_samples = int(num_samples)
        self.nx = int(nx)
        self.ny = int(ny)

        x_grid = np.linspace(-49.65, 0.35, self.nx, dtype=np.float32)
        y_grid = np.linspace(14.90, -0.10, self.ny, dtype=np.float32)
        xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
        self._coords_initial = np.stack([xx, yy], axis=-1)

        die_y = (15.5 + 1.5 * np.sin(x_grid / 8.0)).astype(np.float32)
        self._die_boundary = np.stack([x_grid, die_y], axis=-1)

        ux = (0.3 * np.sin(xx / 10.0)).astype(np.float32)
        uy = (-2.0 * (yy + 0.10) / 15.0).astype(np.float32)
        self._displacements = np.stack([ux, uy], axis=-1)

    def __len__(self) -> int:
        """Return total number of synthetic samples."""
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        """Return a single synthetic forging sample dictionary."""
        t_val = np.array([float((idx % 20) / 19.0)], dtype=np.float32)
        return {
            "die_boundary": self._die_boundary,
            "coords_initial": self._coords_initial,
            "displacements": self._displacements,
            "time_params": t_val,
        }


def parse_parametros_txt(param_file: Path) -> Dict[str, Any]:
    """Parse key-value hyperparameters from a training ``parametros.txt`` audit file.

    Parameters
    ----------
    param_file : Path
        Path to ``parametros.txt``.

    Returns
    -------
    Dict[str, Any]
        Dictionary of parsed hyperparameter names and typed Python values.

    Raises
    ------
    FileNotFoundError
        If ``param_file`` does not exist.
    """
    if not param_file.is_file():
        raise FileNotFoundError(f"parametros.txt not found at: {param_file}")

    parsed: Dict[str, Any] = {}
    for raw_line in param_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("=", "-", "*")) or ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key_clean = key.strip()
        val_clean = raw_val.strip()
        if not key_clean or " " in key_clean:
            continue

        # Handle annotations such as "auto (resolved: csr)"
        if "(resolved:" in val_clean:
            val_clean = val_clean.split("(resolved:", 1)[1].rstrip(")").strip()

        if val_clean.lower() in {"none", "null"}:
            parsed[key_clean] = None
            continue
        if val_clean.lower() == "true":
            parsed[key_clean] = True
            continue
        if val_clean.lower() == "false":
            parsed[key_clean] = False
            continue

        try:
            parsed[key_clean] = ast.literal_eval(val_clean)
        except (ValueError, SyntaxError):
            parsed[key_clean] = val_clean

    return parsed


def load_sweep_configs(config_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    """Load run configurations from a YAML or JSON sweep config file.

    Parameters
    ----------
    config_path : Path
        Path to ``sweep_config.yaml`` or ``.json``.

    Returns
    -------
    List[Tuple[str, Dict[str, Any]]]
        List of ``(run_label, merged_config_dict)`` pairs.
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    static_params = dict(data.get("static_parameters") or {})
    combos = data.get("custom_combinations") or [{}]
    results: List[Tuple[str, Dict[str, Any]]] = []
    for idx, combo in enumerate(combos, start=1):
        merged = dict(static_params)
        merged.update(combo)
        results.append((f"run_{idx}", merged))
    return results


def build_components_for_profiling(
    model_name: str,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[ModelWrapper, BatchLoader, BatchLoader, LossEngine]:
    """Instantiate model wrapper, train/eval batch loaders, and native loss engine.

    Parameters
    ----------
    model_name : str
        Architecture name (``'PLT'``, ``'uPDEt'``, or ``'SMART'``).
    cfg : Dict[str, Any]
        Hyperparameter dictionary parsed from ``parametros.txt`` or YAML config.
    device : torch.device
        Target execution device.

    Returns
    -------
    Tuple[ModelWrapper, BatchLoader, BatchLoader, LossEngine]
        Tuple of ``(model_wrapper, train_loader_wrapper, infer_loader_wrapper, loss_engine)``.
    """
    normalized = model_name.strip().lower()
    batch_size = int(cfg.get("batch_size", 4))
    train_dataset = SyntheticPlasticityDataset(num_samples=max(batch_size, 2))
    infer_dataset = SyntheticPlasticityDataset(num_samples=1)

    if normalized == "plt":
        radius = float(cfg.get("radius", 0.075))
        max_neighbors = int(cfg.get("max_neighbors", 48))
        coord_norm = str(cfg.get("coord_normalization", "unit_grid"))
        train_query_points = cfg.get("train_query_points", None)
        if train_query_points is not None:
            train_query_points = int(train_query_points)

        plt_config: Dict[str, Any] = {
            "spatial_dim": int(cfg.get("spatial_dim", 2)),
            "source_channels": int(cfg.get("source_channels", 1)),
            "out_channels": int(cfg.get("out_channels", 2)),
            "cond_dim": int(cfg.get("cond_dim", 1)),
            "hidden_channels": int(cfg.get("hidden_channels", 384)),
            "source_layers": int(cfg.get("source_layers", 4)),
            "layers": int(cfg.get("layers", 4)),
            "heads": int(cfg.get("heads", 8)),
            "qk_channels": int(cfg.get("qk_channels", 192)),
            "radius": radius,
            "decoder_radius": cfg.get("decoder_radius", None),
            "max_neighbors": max_neighbors,
            "global_tokens": int(cfg.get("global_tokens", 16)),
            "global_every": int(cfg.get("global_every", 1)),
            "mlp_ratio": float(cfg.get("mlp_ratio", 2.0)),
            "dropout": float(cfg.get("dropout", 0.0)),
            "attention_backend": str(cfg.get("attention_backend", "auto")),
            "source_execution": str(cfg.get("source_execution", "full")),
            "condition_embedding_dim": int(cfg.get("condition_embedding_dim", 192)),
            "condition_fourier_frequencies": int(
                cfg.get("condition_fourier_frequencies", 32)
            ),
            "condition_max_frequency": float(cfg.get("condition_max_frequency", 32.0)),
            "device": str(device),
        }
        wrapper = PLTModelWrapper(config=plt_config)
        train_loader = DieDatasetPointSetBatchLoader(
            train_samples=train_dataset,
            batch_size=batch_size,
            coord_normalization=coord_norm,
            radius=radius,
            max_neighbors=max_neighbors,
            train_query_points=train_query_points,
            query_seed=int(cfg.get("seed", 42)),
            num_workers=0,
        )
        infer_loader = DieDatasetPointSetBatchLoader(
            test_samples=infer_dataset,
            batch_size=1,
            coord_normalization=coord_norm,
            radius=radius,
            max_neighbors=max_neighbors,
            num_workers=0,
        )
        return wrapper, train_loader, infer_loader, PLTPerSampleRelL2LossEngine()

    if normalized in {"updet", "updet-knn", "updet_knn"}:
        dim = list(cfg.get("dim", [256]))
        strides_raw = cfg.get("strides", [])
        strides = None if len(dim) == 1 else list(strides_raw)
        updet_config: Dict[str, Any] = {
            "spatial_dim": int(cfg.get("spatial_dim", 2)),
            "pad_2d_to_3d": bool(cfg.get("pad_2d_to_3d", False)),
            "in_channels": int(cfg.get("in_channels", 0)),
            "out_channels": int(cfg.get("out_channels", 2)),
            "surface_channels": int(cfg.get("surface_channels", 2)),
            "volume_channels": int(cfg.get("volume_channels", 2)),
            "cond_dim": int(cfg.get("cond_dim", 1)),
            "dim": dim,
            "num_layers": list(cfg.get("num_layers", [8])),
            "num_heads": list(cfg.get("num_heads", [8])),
            "ball_size": list(cfg.get("ball_size", [128])),
            "strides": strides,
            "rotate": bool(cfg.get("rotate", True)),
            "dropout": float(cfg.get("dropout", 0.0)),
            "activation": str(cfg.get("activation", "gelu")),
            "mlp_ratio": float(cfg.get("mlp_ratio", 2.0)),
            "unpool_knn_k": int(cfg.get("unpool_knn_k", 4)),
            "precision": str(cfg.get("precision", "fp32")),
            "attention_backend": str(cfg.get("attention_backend", "sdpa")),
            "device": str(device),
            "use_checkpointing": bool(cfg.get("use_checkpointing", False)),
        }
        wrapper = UPDEtModelWrapper(config=updet_config)
        train_loader = DieDatasetSurfVolBatchLoader(
            train_samples=train_dataset,
            batch_size=batch_size,
            surface_y_index=0,
            num_workers=0,
        )
        infer_loader = DieDatasetSurfVolBatchLoader(
            test_samples=infer_dataset,
            batch_size=1,
            surface_y_index=0,
            num_workers=0,
        )
        return wrapper, train_loader, infer_loader, UPDEtChannelRelL2LossEngine()

    if normalized == "smart":
        smart_config: Dict[str, Any] = {
            "spatial_dim": int(cfg.get("spatial_dim", 2)),
            "surface_channels": int(cfg.get("surface_channels", 2)),
            "volume_channels": int(cfg.get("volume_channels", 2)),
            "parameter_channels": int(cfg.get("parameter_channels", 1)),
            "latent_dim": int(cfg.get("latent_dim", 256)),
            "latent_geometry_points": int(cfg.get("latent_geo_points", 101)),
            "subsampled_geometry_points": int(cfg.get("subsampled_points", 101)),
            "num_encoder_decoder_blocks": int(cfg.get("num_blocks", 8)),
            "num_heads": int(cfg.get("num_heads", 8)),
            "pos_scale_factor": float(cfg.get("pos_scale_factor", 1000.0)),
            "dropout": float(cfg.get("dropout", 0.0)),
        }
        wrapper = SMARTModelWrapper(config=smart_config)
        train_loader = DieDatasetSurfVolBatchLoader(
            train_samples=train_dataset,
            batch_size=batch_size,
            surface_y_index=0,
            num_workers=0,
        )
        infer_loader = DieDatasetSurfVolBatchLoader(
            test_samples=infer_dataset,
            batch_size=1,
            surface_y_index=0,
            num_workers=0,
        )
        return wrapper, train_loader, infer_loader, SMARTCombinedRelL2LossEngine()

    raise ValueError(
        f"Unsupported model_name '{model_name}'. Expected 'PLT', 'uPDEt', or 'SMART'."
    )


def profile_single_config(
    model_name: str,
    cfg: Dict[str, Any],
    device: torch.device,
    steps_per_epoch: int = 562,
) -> Dict[str, Any]:
    """Measure forward-only and training-step FLOPs for one model configuration.

    Parameters
    ----------
    model_name : str
        Architecture identifier (``'PLT'``, ``'uPDEt'``, or ``'SMART'``).
    cfg : Dict[str, Any]
        Model and optimization configuration dictionary.
    device : torch.device
        Execution device (``cuda`` or ``cpu``).
    steps_per_epoch : int, default=562
        Effective optimizer steps per epoch used to compute ``flops_per_epoch``.

    Returns
    -------
    Dict[str, Any]
        Profiling record with parameter counts, forward FLOPs, micro-batch FLOPs,
        effective-step FLOPs, and per-epoch FLOPs.
    """
    wrapper, train_bl, infer_bl, loss_engine = build_components_for_profiling(
        model_name=model_name,
        cfg=cfg,
        device=device,
    )
    module = wrapper.get_torch_module().to(device)
    trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)

    grad_accum = max(1, int(cfg.get("gradient_accumulation_steps", 1)))
    micro_bs = int(cfg.get("batch_size", 4))

    # 1. Inference forward FLOPs (batch_size=1, full 101x31 mesh)
    module.eval()
    infer_batch = next(iter(infer_bl.get_test_loader())).to(device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as infer_fc:
            _ = wrapper.forward(infer_batch)
    forward_flops_per_sample = float(infer_fc.get_total_flops())

    # 2. Training micro-batch FLOPs (forward + native loss + backward)
    module.train()
    module.zero_grad(set_to_none=True)
    train_batch = next(iter(train_bl.get_train_loader())).to(device)
    with FlopCounterMode(display=False) as train_fc:
        preds = wrapper.forward(train_batch)
        preds = train_bl.reconstruct_predictions(preds, train_batch)
        loss, _ = loss_engine.compute(preds, train_batch.targets, train_batch)
        loss.backward()
    train_microbatch_flops = float(train_fc.get_total_flops())
    module.zero_grad(set_to_none=True)

    flops_per_effective_step = train_microbatch_flops * float(grad_accum)
    flops_per_epoch = flops_per_effective_step * float(int(steps_per_epoch))

    return {
        "model_name": model_name,
        "device": str(device),
        "trainable_parameters": int(trainable_params),
        "batch_size": micro_bs,
        "gradient_accumulation_steps": grad_accum,
        "effective_batch_size": micro_bs * grad_accum,
        "steps_per_epoch": int(steps_per_epoch),
        "forward_flops_per_sample": forward_flops_per_sample,
        "train_microbatch_flops": train_microbatch_flops,
        "flops_per_effective_step": flops_per_effective_step,
        "flops_per_epoch": flops_per_epoch,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for post-hoc FLOPs profiling."""
    parser = argparse.ArgumentParser(
        description=(
            "Profile forward and training-step FLOPs for PLT, uPDEt, or SMART "
            "using PyTorch FlopCounterMode and optionally backfill compute curves."
        )
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        choices=["PLT", "uPDEt", "SMART"],
        help="Model family to profile.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--model_dir",
        type=Path,
        default=None,
        help="Trained run directory containing parametros.txt (and optional training_metrics.jsonl).",
    )
    source_group.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Sweep YAML/JSON file to profile all planned run combinations.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=562,
        help="Effective optimizer steps per epoch (default: 562 for 18,000 samples / BS_eff=32).",
    )
    parser.add_argument(
        "--backfill_metrics",
        action="store_true",
        help=(
            "When --model_dir is provided, regenerate training_compute_curves.png "
            "and training_history.csv with reconstructed cumulative_flops."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Destination directory for --backfill_metrics artifacts (defaults to --model_dir).",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Optional path to save measured FLOPs summary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute FLOPs profiling and optional compute-curve backfilling."""
    args = parse_args()
    device = torch.device(args.device)

    all_records: List[Dict[str, Any]] = []

    if args.model_dir is not None:
        cfg = parse_parametros_txt(args.model_dir / "parametros.txt")
        rec = profile_single_config(
            model_name=args.model_name,
            cfg=cfg,
            device=device,
            steps_per_epoch=args.steps_per_epoch,
        )
        rec["run_label"] = args.model_dir.name
        all_records.append(rec)

        if args.backfill_metrics:
            metrics_file = args.model_dir / "training_metrics.jsonl"
            if not metrics_file.is_file():
                raise FileNotFoundError(
                    f"--backfill_metrics requested, but {metrics_file} does not exist."
                )
            out_dir = args.output_dir if args.output_dir is not None else args.model_dir
            analyzer = TrainingTelemetryAnalyzer()
            result = analyzer.analyze_and_export(
                metrics_file=metrics_file,
                output_dir=out_dir,
                checkpoint_dir=args.model_dir,
                flops_per_step=rec["flops_per_effective_step"],
                steps_per_epoch=args.steps_per_epoch,
            )
            print(
                f"[Backfill] Regenerated compute curves & CSV in {out_dir} "
                f"(Total FLOPs: {result['training_kpis']['total_cumulative_flops']:.3e})"
            )
    else:
        for run_label, cfg in load_sweep_configs(args.config):
            rec = profile_single_config(
                model_name=args.model_name,
                cfg=cfg,
                device=device,
                steps_per_epoch=args.steps_per_epoch,
            )
            rec["run_label"] = run_label
            all_records.append(rec)

    print("\n" + "=" * 90)
    print(f"FLOPs PROFILING SUMMARY ({args.model_name} on {device})")
    print("=" * 90)
    for rec in all_records:
        print(
            f"- {rec['run_label']} | Params: {rec['trainable_parameters']:,} | "
            f"BS: {rec['batch_size']}x{rec['gradient_accumulation_steps']}={rec['effective_batch_size']} | "
            f"Fwd(1): {rec['forward_flops_per_sample'] / 1e9:.2f} GFLOPs | "
            f"Step(eff): {rec['flops_per_effective_step'] / 1e12:.3f} TFLOPs | "
            f"Epoch({rec['steps_per_epoch']}st): {rec['flops_per_epoch'] / 1e15:.4f} PFLOPs"
        )
    print("=" * 90)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_records, f, indent=2)
        print(f"Saved FLOPs profile JSON to: {args.output_json}")


if __name__ == "__main__":
    main()

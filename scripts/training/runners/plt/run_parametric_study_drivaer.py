"""Sequential parametric study runner for the 3D PLT surrogate on DrivAerML.

Executes each configuration in ``custom_combinations`` sequentially inside an
isolated subprocess calling ``train_plt_drivaer.py``, ensuring clean CUDA
memory release between runs and generating a consolidated summary leaderboard.

Usage:
  python scripts/training/runners/plt/run_parametric_study_drivaer.py \\
      --config scripts/training/runners/plt/config/sweep_drivaer_15M.yaml [--dry_run]
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.training.runners.cli_helpers import (
    OPTIONAL_DYNAMIC_AND_SAFEGUARD_KEYS,
    append_dynamic_and_safeguard_cli_args,
    validate_dynamic_and_safeguard_config,
)

REQUIRED_PARAMETER_KEYS: FrozenSet[str] = frozenset(
    {
        "spatial_dim",
        "source_channels",
        "out_channels",
        "cond_dim",
        "hidden_channels",
        "source_layers",
        "layers",
        "heads",
        "qk_channels",
        "radius",
        "decoder_radius",
        "max_neighbors",
        "global_tokens",
        "global_every",
        "mlp_ratio",
        "dropout",
        "attention_backend",
        "source_execution",
        "checkpoint_source_blocks",
        "checkpoint_decoder",
        "coord_normalization",
        "source_points_per_field",
        "source_centers_per_field",
        "train_surf_query_points",
        "train_vol_query_points",
        "val_surf_query_points",
        "val_vol_query_points",
        "val_sampling_seed",
        "use_precomputed_graph_cache",
        "condition_embedding_dim",
        "condition_fourier_frequencies",
        "condition_max_frequency",
        "epochs",
        "batch_size",
        "optimizer",
        "lr",
        "min_lr",
        "weight_decay",
        "scheduler",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "convergence_window",
        "convergence_min_rate",
        "convergence_patience",
        "stopping_min_epochs",
        "max_grad_norm",
        "seed",
    }
)

OPTIONAL_PARAMETER_KEYS: FrozenSet[str] = OPTIONAL_DYNAMIC_AND_SAFEGUARD_KEYS | frozenset(
    {"preload_in_memory"}
)
VALID_PARAMETER_KEYS: FrozenSet[str] = REQUIRED_PARAMETER_KEYS | OPTIONAL_PARAMETER_KEYS


def load_sweep_config(
    config_path: Path,
) -> Tuple[Optional[str], List[Dict[str, Any]], Dict[str, Any]]:
    """Load and validate a YAML/JSON DrivAerML PLT sweep configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Sweep config file not found: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text)
    elif config_path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config extension: {config_path.suffix}")

    if not isinstance(data, dict) or not data:
        raise ValueError("Sweep config root must be a non-empty mapping.")

    unknown_top = set(data.keys()) - {"experiment_name", "custom_combinations", "static_parameters"}
    if unknown_top:
        raise ValueError(f"Unknown top-level keys: {sorted(unknown_top)}")

    experiment_name = data.get("experiment_name")
    static_params = dict(data.get("static_parameters") or {})
    unknown_static = set(static_params.keys()) - VALID_PARAMETER_KEYS
    if unknown_static:
        raise ValueError(f"Unknown static_parameters keys: {sorted(unknown_static)}")

    combos = data.get("custom_combinations")
    if combos is None:
        combos = [{}]
    if not isinstance(combos, list) or not all(isinstance(c, dict) for c in combos):
        raise ValueError("'custom_combinations' must be a list of dicts or null.")

    for idx, combo in enumerate(combos):
        unknown_c = set(combo.keys()) - VALID_PARAMETER_KEYS
        if unknown_c:
            raise ValueError(f"Unknown keys in custom_combinations[{idx}]: {sorted(unknown_c)}")
        merged_keys = set(static_params.keys()) | set(combo.keys())
        missing = REQUIRED_PARAMETER_KEYS - merged_keys
        if missing:
            raise ValueError(f"Missing required keys in combination[{idx}]: {sorted(missing)}")

    return experiment_name, combos, static_params


def _format_slug_val(val: Any) -> str:
    """Format a scalar parameter value into a filesystem-safe token."""
    if isinstance(val, float):
        return f"{val:g}".replace(".", "p")
    return str(val).replace(" ", "")


def _build_run_slug(idx: int, combo: Dict[str, Any]) -> str:
    """Build deterministic directory slug for a sweep combination."""
    if not combo:
        return f"run_{idx + 1}"
    parts = [f"P{idx + 1}"]
    for key in sorted(combo.keys()):
        short_key = (
            key.replace("hidden_channels", "h")
            .replace("source_layers", "sL")
            .replace("layers", "L")
            .replace("qk_channels", "qk")
            .replace("decoder_radius", "rdec")
            .replace("radius", "r")
            .replace("max_neighbors", "k")
        )
        parts.append(f"{short_key}_{_format_slug_val(combo[key])}")
    return "_".join(parts)


def build_train_cmd(
    cfg: Dict[str, Any],
    data_dir: Path,
    run_models_dir: Path,
    results_dir: Path,
    device: str,
) -> List[str]:
    """Assemble isolated subprocess CLI invocation for ``train_plt_drivaer.py``."""
    train_script = Path(__file__).resolve().parent / "train_plt_drivaer.py"
    cmd: List[str] = [
        sys.executable,
        str(train_script),
        "--data_dir", str(data_dir),
        "--models_dir", str(run_models_dir),
        "--results_dir", str(results_dir),
        "--device", str(device),
        "--spatial_dim", str(cfg["spatial_dim"]),
        "--source_channels", str(cfg["source_channels"]),
        "--out_channels", str(cfg["out_channels"]),
        "--cond_dim", str(cfg["cond_dim"]),
        "--hidden_channels", str(cfg["hidden_channels"]),
        "--source_layers", str(cfg["source_layers"]),
        "--layers", str(cfg["layers"]),
        "--heads", str(cfg["heads"]),
        "--qk_channels", str(cfg["qk_channels"]),
        "--radius", str(cfg["radius"]),
        "--decoder_radius", str(cfg["decoder_radius"]),
        "--max_neighbors", str(cfg["max_neighbors"]),
        "--global_tokens", str(cfg["global_tokens"]),
        "--global_every", str(cfg["global_every"]),
        "--mlp_ratio", str(cfg["mlp_ratio"]),
        "--dropout", str(cfg["dropout"]),
        "--attention_backend", str(cfg["attention_backend"]),
        "--source_execution", str(cfg["source_execution"]),
        "--checkpoint_source_blocks" if cfg["checkpoint_source_blocks"] else "--no-checkpoint_source_blocks",
        "--checkpoint_decoder" if cfg["checkpoint_decoder"] else "--no-checkpoint_decoder",
        "--coord_normalization", str(cfg["coord_normalization"]),
        "--source_points_per_field", str(cfg["source_points_per_field"]),
        "--source_centers_per_field", str(cfg["source_centers_per_field"]),
        "--train_surf_query_points", str(cfg["train_surf_query_points"]),
        "--train_vol_query_points", str(cfg["train_vol_query_points"]),
        "--val_surf_query_points", str(cfg["val_surf_query_points"]),
        "--val_vol_query_points", str(cfg["val_vol_query_points"]),
        "--val_sampling_seed", str(cfg["val_sampling_seed"]),
        "--use_precomputed_graph_cache" if cfg["use_precomputed_graph_cache"] else "--no-use_precomputed_graph_cache",
        "--condition_embedding_dim", str(cfg["condition_embedding_dim"]),
        "--condition_fourier_frequencies", str(cfg["condition_fourier_frequencies"]),
        "--condition_max_frequency", str(cfg["condition_max_frequency"]),
        "--epochs", str(cfg["epochs"]),
        "--batch_size", str(cfg["batch_size"]),
        "--optimizer", str(cfg["optimizer"]),
        "--lr", str(cfg["lr"]),
        "--min_lr", str(cfg["min_lr"]),
        "--weight_decay", str(cfg["weight_decay"]),
        "--scheduler", str(cfg["scheduler"]),
        "--early-stopping-min-delta", str(cfg["early_stopping_min_delta"]),
        "--convergence-min-rate", str(cfg["convergence_min_rate"]),
        "--convergence-patience", str(cfg["convergence_patience"]),
        "--stopping-min-epochs", str(cfg["stopping_min_epochs"]),
        "--max_grad_norm", str(cfg["max_grad_norm"]),
        "--seed", str(cfg["seed"]),
    ]
    if cfg.get("early_stopping_patience") is not None:
        cmd.extend(["--early-stopping-patience", str(cfg["early_stopping_patience"])])
    if cfg.get("convergence_window") is not None:
        cmd.extend(["--convergence-window", str(cfg["convergence_window"])])
    append_dynamic_and_safeguard_cli_args(cmd, cfg)
    return cmd


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the PLT DrivAerML parametric study runner."""
    parser = argparse.ArgumentParser(
        description="Sequential parametric study runner for 3D PLT on DrivAerML."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_drivaer_aero",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "PLT",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "TrainingAnalysis",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def _write_summary(exp_dir: Path, rows: List[Dict[str, Any]]) -> None:
    """Persist CSV and Markdown parametric study leaderboard."""
    if not rows:
        return
    csv_path = exp_dir / "parametric_study_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        f"# PLT DrivAerML Parametric Study Summary ({exp_dir.name})",
        "",
        "| Run | Status | Duration (h) | Best Val Loss | Directory |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['run_slug']}` | `{r['status']}` | `{r['duration_h']}` | "
            f"`{r['best_val_loss']}` | `{r['models_dir']}` |"
        )
    (exp_dir / "parametric_study_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )


def _read_best_val_loss(metrics_file: Path) -> str:
    """Extract minimum validation loss from ``training_metrics.jsonl`` if present."""
    if not metrics_file.is_file():
        return "N/A"
    best = float("inf")
    with open(metrics_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            val = rec.get("val_metrics", {}).get("loss_total")
            if val is not None and float(val) < best:
                best = float(val)
    return f"{best:.6f}" if best < float("inf") else "N/A"


def main() -> None:
    """Validate sweep configuration and execute runs sequentially."""
    args = parse_args()
    cfg_exp_name, combos, static_params = load_sweep_config(args.config)
    exp_name = args.experiment_name or cfg_exp_name or "PLT_DrivAer_Sweep"
    exp_dir = args.models_dir / exp_name

    planned: List[Tuple[str, Dict[str, Any], Path, List[str]]] = []
    for idx, combo in enumerate(combos):
        run_cfg = {**static_params, **combo}
        validate_dynamic_and_safeguard_config(run_cfg)
        slug = _build_run_slug(idx, combo)
        run_dir = exp_dir / slug
        cmd = build_train_cmd(run_cfg, args.data_dir, run_dir, args.results_dir, args.device)
        planned.append((slug, run_cfg, run_dir, cmd))

    print("=" * 80)
    print(f"PLT DRIVAERML PARAMETRIC STUDY: {exp_name} ({len(planned)} runs)")
    print(f"Config:   {args.config}")
    print(f"Data Dir: {args.data_dir}")
    print(f"Base Out: {exp_dir}")
    print("=" * 80)

    for i, (slug, run_cfg, run_dir, cmd) in enumerate(planned, start=1):
        print(
            f"[{i}/{len(planned)}] {slug} -> h={run_cfg['hidden_channels']}, "
            f"L={run_cfg['source_layers']}+{run_cfg['layers']}, "
            f"k={run_cfg['max_neighbors']}, r={run_cfg['radius']}/{run_cfg['decoder_radius']} "
            f"| out={run_dir}"
        )

    if args.dry_run:
        print("\n[DRY RUN] All combinations validated cleanly. Sample CLI command:")
        print("  " + " ".join(planned[0][3]))
        return

    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []
    any_failed = False

    for i, (slug, _run_cfg, run_dir, cmd) in enumerate(planned, start=1):
        print(f"\n[{datetime.now(timezone.utc).strftime('%F %T UTC')}] Starting PLT run {i}/{len(planned)}: {slug}")
        t0 = time.time()
        proc = subprocess.run(cmd, check=False)
        elapsed_h = (time.time() - t0) / 3600.0
        status = "OK" if proc.returncode == 0 else f"FAILED({proc.returncode})"
        if proc.returncode != 0:
            any_failed = True
        summary_rows.append(
            {
                "run_slug": slug,
                "status": status,
                "duration_h": f"{elapsed_h:.2f}",
                "best_val_loss": _read_best_val_loss(run_dir / "training_metrics.jsonl"),
                "models_dir": str(run_dir),
            }
        )
        _write_summary(exp_dir, summary_rows)

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

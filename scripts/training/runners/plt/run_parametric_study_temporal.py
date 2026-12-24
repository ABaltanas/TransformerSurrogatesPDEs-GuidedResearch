"""Automated sequential parametric study runner for the PLT temporal surrogate model.

Loads all PLT architecture, point-set loader, and optimization hyperparameters
from a required YAML/JSON sweep configuration file (``--config``) defining
``static_parameters`` and explicit per-run overrides in ``custom_combinations``.

Each training run is executed strictly sequentially in an isolated subprocess to
guarantee CUDA memory release and prevent GPU thrashing. Results and checkpoints
are saved into dynamically named directories based on swept parameter values:
    models/PLT/<experiment_name>/<swept_param_1>_<val_1>_.../

Usage:
------
# 1. Preview planned combinations and directories without training:
python scripts/training/runners/plt/run_parametric_study_temporal.py \
    --config scripts/training/runners/plt/config/sweep_config.yaml --dry_run

# 2. Run using the standard sweep configuration YAML:
python scripts/training/runners/plt/run_parametric_study_temporal.py \
    --config scripts/training/runners/plt/config/sweep_config.yaml
"""

import argparse
import csv
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.training.runners.cli_helpers import (
    OPTIONAL_DYNAMIC_AND_SAFEGUARD_KEYS,
    append_dynamic_and_safeguard_cli_args,
    format_dynamic_and_safeguard_audit_lines,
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
        "coord_normalization",
        "train_query_points",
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

OPTIONAL_PARAMETER_KEYS: FrozenSet[str] = OPTIONAL_DYNAMIC_AND_SAFEGUARD_KEYS
VALID_PARAMETER_KEYS: FrozenSet[str] = REQUIRED_PARAMETER_KEYS | OPTIONAL_PARAMETER_KEYS


def _detect_default_device() -> str:
    """Return 'cuda' when CUDA is available, else 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cuda"


def load_sweep_config(
    config_path: Path,
) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Load and validate a YAML or JSON parametric sweep configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Sweep config file not found: {config_path}")

    suffix = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML sweep configs. Install it via 'pip install pyyaml'."
            ) from exc
        data = yaml.safe_load(raw_text)
    elif suffix == ".json":
        data = json.loads(raw_text)
    else:
        raise ValueError(
            f"Unsupported config extension '{suffix}'. Expected '.yaml', '.yml', or '.json'."
        )

    if not isinstance(data, dict) or not data:
        raise ValueError("Sweep config root must be a non-empty mapping (dictionary).")

    allowed_top_keys = {
        "experiment_name",
        "custom_combinations",
        "static_parameters",
    }
    unknown_top_keys = set(data.keys()) - allowed_top_keys
    if unknown_top_keys:
        raise ValueError(
            f"Unknown top-level sweep config keys: {sorted(unknown_top_keys)}. "
            f"Allowed keys: {sorted(allowed_top_keys)}."
        )

    experiment_name = data.get("experiment_name")
    if experiment_name is not None and not isinstance(experiment_name, str):
        raise ValueError("'experiment_name' in sweep config must be a string or null.")

    static_parameters_config = data.get("static_parameters") or {}
    if not isinstance(static_parameters_config, dict):
        raise ValueError("'static_parameters' in sweep config must be a mapping.")

    unknown_static_keys = set(static_parameters_config.keys()) - VALID_PARAMETER_KEYS
    if unknown_static_keys:
        raise ValueError(
            f"Unknown hyperparameter keys in 'static_parameters': {sorted(unknown_static_keys)}."
        )

    custom_combinations = data.get("custom_combinations")
    if custom_combinations is not None:
        if not isinstance(custom_combinations, list) or not all(
            isinstance(item, dict) for item in custom_combinations
        ):
            raise ValueError(
                "'custom_combinations' in sweep config must be a list of dictionaries or null."
            )
        for idx, combo in enumerate(custom_combinations):
            unknown_combo_keys = set(combo.keys()) - VALID_PARAMETER_KEYS
            if unknown_combo_keys:
                raise ValueError(
                    f"Unknown keys in custom_combinations[{idx}]: {sorted(unknown_combo_keys)}."
                )

    runs_to_check = custom_combinations if custom_combinations else [{}]
    for idx, combo in enumerate(runs_to_check):
        provided_keys = set(static_parameters_config.keys()) | set(combo.keys())
        missing_keys = REQUIRED_PARAMETER_KEYS - provided_keys
        if missing_keys:
            scope = (
                f"custom_combinations[{idx}] + static_parameters"
                if custom_combinations
                else "static_parameters"
            )
            raise ValueError(
                f"Missing required hyperparameters in {scope}: {sorted(missing_keys)}."
            )

    return experiment_name, custom_combinations, dict(static_parameters_config)


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the PLT parametric study runner."""
    parser = argparse.ArgumentParser(
        description="Sequential parametric study runner for PLT temporal surrogate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Required YAML/JSON schema for --config "
            "(see scripts/training/runners/plt/config/sweep_config.yaml):\n"
            "  experiment_name: <str>\n"
            "  custom_combinations: [ {<param>: <val>, ...}, ... ]  # or null for a single run\n"
            "  static_parameters:   { <all remaining required hyperparameters> }\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a YAML or JSON sweep configuration file.",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Optional override for the experiment_name specified in the YAML config.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_plasticity_temporal",
        help="Path to directory containing train.npz, val.npz, and statistical_data.json.",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "PLT",
        help="Base parent directory where experiment models will be saved.",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "TrainingAnalysis",
        help="Base directory where training analysis and KPI charts will be stored.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=_detect_default_device(),
        help="Hardware execution device ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate and print planned parameter combinations without training.",
    )
    return parser


def format_value_for_slug(value: Any) -> str:
    """Format a hyperparameter value into a clean filesystem-safe string."""
    if value is None:
        return "full"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value == 0.0:
            return "0.0"
        if abs(value) < 1e-3 or abs(value) >= 1e4:
            s = f"{value:.1e}".replace("e-0", "e-").replace("e+0", "e+")
            return s.replace(".0e", "e") if ".0e" in s else s
        return f"{value:g}"
    return str(value)


def identify_swept_parameters(
    config: Dict[str, Any],
) -> Tuple[List[str], Dict[str, List[Any]], Dict[str, Any]]:
    """Partition static_parameters into swept candidate lists and fixed scalars."""
    swept_keys: List[str] = []
    swept_params: Dict[str, List[Any]] = {}
    fixed_params: Dict[str, Any] = {}

    for key, value in config.items():
        if isinstance(value, (list, tuple)):
            if len(value) > 1:
                swept_keys.append(key)
                swept_params[key] = list(value)
            elif len(value) == 1:
                fixed_params[key] = value[0]
            else:
                raise ValueError(f"Parameter '{key}' has an empty list/tuple.")
        else:
            fixed_params[key] = value

    return swept_keys, swept_params, fixed_params


def resolve_study_combinations(
    static_parameters_config: Dict[str, Any],
    custom_combinations: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[str], Dict[str, List[Any]], List[Dict[str, Any]]]:
    """Resolve the ordered list of complete PLT run configurations."""
    base_swept_keys, base_swept_params, base_fixed_params = identify_swept_parameters(
        static_parameters_config
    )

    if custom_combinations:
        defaults: Dict[str, Any] = dict(base_fixed_params)
        for k, vals in base_swept_params.items():
            defaults[k] = vals[0]

        swept_keys: List[str] = []
        for combo in custom_combinations:
            for k in combo.keys():
                if k not in swept_keys:
                    swept_keys.append(k)

        run_configs: List[Dict[str, Any]] = []
        swept_params: Dict[str, List[Any]] = {k: [] for k in swept_keys}
        for combo in custom_combinations:
            cfg = dict(defaults)
            cfg.update(combo)
            run_configs.append(cfg)
            for k in swept_keys:
                val = cfg[k]
                if val not in swept_params[k]:
                    swept_params[k].append(val)

        return swept_keys, swept_params, run_configs

    if base_swept_keys:
        value_lists = [base_swept_params[k] for k in base_swept_keys]
        run_configs = []
        for combo in itertools.product(*value_lists):
            cfg = dict(base_fixed_params)
            for k, val in zip(base_swept_keys, combo):
                cfg[k] = val
            run_configs.append(cfg)
    else:
        run_configs = [dict(base_fixed_params)]

    return base_swept_keys, base_swept_params, run_configs


def validate_plt_run_config(run_config: Dict[str, Any]) -> None:
    """Validate structural consistency of a single PLT run configuration."""
    hidden = int(run_config["hidden_channels"])
    heads = int(run_config["heads"])
    qk = int(run_config["qk_channels"])
    if hidden < 1 or heads < 1 or hidden % heads != 0:
        raise ValueError(
            f"hidden_channels ({hidden}) must be positive and divisible by heads ({heads})."
        )
    if qk < heads or qk % heads != 0:
        raise ValueError(
            f"qk_channels ({qk}) must be >= heads ({heads}) and divisible by heads."
        )
    if int(run_config["source_layers"]) < 1 or int(run_config["layers"]) < 1:
        raise ValueError("source_layers and layers must both be >= 1.")
    if float(run_config["radius"]) <= 0.0:
        raise ValueError(f"radius must be > 0, got {run_config['radius']}.")
    if run_config.get("decoder_radius") is not None and float(run_config["decoder_radius"]) <= 0.0:
        raise ValueError(
            f"decoder_radius must be > 0 or null, got {run_config['decoder_radius']}."
        )
    if int(run_config["max_neighbors"]) < 1:
        raise ValueError(f"max_neighbors must be >= 1, got {run_config['max_neighbors']}.")
    if (
        run_config.get("train_query_points") is not None
        and int(run_config["train_query_points"]) < 1
    ):
        raise ValueError(
            f"train_query_points must be >= 1 or null, got {run_config['train_query_points']}."
        )

    early_patience = run_config.get("early_stopping_patience")
    conv_window = run_config.get("convergence_window")
    if early_patience is not None and conv_window is not None:
        raise ValueError(
            "Mutually exclusive stopping criteria: configure either "
            "'early_stopping_patience' OR 'convergence_window', not both."
        )

    validate_dynamic_and_safeguard_config(run_config)


def generate_run_slug(swept_keys: List[str], run_config: Dict[str, Any]) -> str:
    """Construct a folder slug derived from swept parameter values."""
    if not swept_keys:
        return "single_run"
    return "_".join(
        f"{key}_{format_value_for_slug(run_config[key])}" for key in swept_keys
    )


def compute_expected_analysis_dir(
    results_dir: Path,
    data_dir: Path,
    models_dir: Path,
    run_config: Dict[str, Any],
) -> Path:
    """Mirror train_plt_temporal.py's output directory layout for dry-run preview."""
    raw_lr_str = f"{float(run_config['lr']):.1e}".replace("e-0", "e-").replace("e+0", "e+")
    lr_str = raw_lr_str.replace(".0e", "e") if ".0e" in raw_lr_str else raw_lr_str
    training_params = (
        f"epochs_{run_config['epochs']}_batch_{run_config['batch_size']}_lr_{lr_str}"
    )
    dataset_name = Path(data_dir).name
    run_name = Path(models_dir).name
    parent_dir = Path(models_dir).resolve().parent
    if parent_dir.name not in ("models", "") and parent_dir != PROJECT_ROOT:
        return (
            Path(results_dir)
            / dataset_name
            / "PLT"
            / parent_dir.name
            / training_params
            / run_name
        )
    return Path(results_dir) / dataset_name / "PLT" / training_params / run_name


def write_parametros_txt(
    file_path: Path,
    run_config: Dict[str, Any],
    swept_keys: List[str],
    experiment_name: str,
    run_slug: str,
    run_index: int,
    total_runs: int,
    results_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Create or update a fallback parametros.txt audit file for a failed PLT run."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "=" * 80,
        "PLT SURROGATE MODEL - PARAMETRIC STUDY CONFIGURATION AUDIT",
        "=" * 80,
        f"Experiment Group:      {experiment_name}",
        f"Run Identifier:        {run_slug} (Run {run_index} of {total_runs})",
        f"Timestamp:             {now_str}",
        "Execution Mode:        Strictly Sequential",
        "-" * 80,
        "SWEPT PARAMETERS (VARIED IN THIS STUDY):",
    ]
    if swept_keys:
        for k in swept_keys:
            lines.append(f"  * {k}: {run_config[k]}")
    else:
        lines.append("  (None - Single configuration run)")

    lines.extend(
        [
            "-" * 80,
            "PLT ARCHITECTURE & LOADER CONFIGURATION:",
            f"  hidden_channels:              {run_config.get('hidden_channels')}",
            f"  source_layers:                {run_config.get('source_layers')}",
            f"  layers:                       {run_config.get('layers')}",
            f"  heads:                        {run_config.get('heads')}",
            f"  qk_channels:                  {run_config.get('qk_channels')}",
            f"  radius:                       {run_config.get('radius')}",
            f"  decoder_radius:               {run_config.get('decoder_radius')}",
            f"  max_neighbors:                {run_config.get('max_neighbors')}",
            f"  global_tokens:                {run_config.get('global_tokens')}",
            f"  global_every:                 {run_config.get('global_every')}",
            f"  mlp_ratio:                    {run_config.get('mlp_ratio')}",
            f"  dropout:                      {run_config.get('dropout')}",
            f"  attention_backend:            {run_config.get('attention_backend')}",
            f"  source_execution:             {run_config.get('source_execution')}",
            f"  coord_normalization:          {run_config.get('coord_normalization')}",
            f"  train_query_points:           {run_config.get('train_query_points')}",
            "-" * 80,
            "OPTIMIZATION & TRAINING CONFIGURATION:",
            f"  epochs:                       {run_config.get('epochs')}",
            f"  batch_size:                   {run_config.get('batch_size')}",
            f"  optimizer:                    {run_config.get('optimizer')}",
            f"  lr:                           {run_config.get('lr')}",
            f"  min_lr:                       {run_config.get('min_lr')}",
            f"  weight_decay:                 {run_config.get('weight_decay')}",
            f"  scheduler:                    {run_config.get('scheduler')}",
            *format_dynamic_and_safeguard_audit_lines(run_config),
            f"  max_grad_norm:                {run_config.get('max_grad_norm')}",
        ]
    )

    if results_summary is not None:
        lines.append("-" * 80)
        lines.append("TRAINING OUTCOME & TELEMETRY:")
        lines.append(f"  Status:                       {results_summary.get('status', 'COMPLETED')}")
        if results_summary.get("error_message"):
            lines.append(f"  Error Message:                {results_summary['error_message']}")

    lines.append("=" * 80 + "\n")
    file_path.write_text("\n".join(lines), encoding="utf-8")


def build_train_command(
    run_config: Dict[str, Any],
    train_script: Optional[Path] = None,
    python_executable: Optional[str] = None,
) -> List[str]:
    """Construct the CLI argument list for scripts/training/runners/plt/train_plt_temporal.py."""
    validate_plt_run_config(run_config)

    if train_script is None:
        train_script = (
            PROJECT_ROOT / "scripts" / "training" / "runners" / "plt" / "train_plt_temporal.py"
        )
    if python_executable is None:
        python_executable = sys.executable

    models_dir = Path(run_config["models_dir"])
    results_dir = Path(run_config["results_dir"])

    cmd: List[str] = [
        python_executable,
        str(train_script),
        "--data_dir", str(run_config["data_dir"]),
        "--models_dir", str(models_dir),
        "--results_dir", str(results_dir),
        "--epochs", str(run_config["epochs"]),
        "--batch_size", str(run_config["batch_size"]),
        "--optimizer", str(run_config.get("optimizer", "adamw")),
        "--lr", str(run_config["lr"]),
        "--min_lr", str(run_config.get("min_lr", 1e-6)),
        "--weight_decay", str(run_config["weight_decay"]),
        "--scheduler", str(run_config["scheduler"]),
        "--max_grad_norm", str(run_config["max_grad_norm"]),
        "--cond_dim", str(run_config.get("cond_dim", 1)),
        "--hidden_channels", str(run_config["hidden_channels"]),
        "--source_layers", str(run_config["source_layers"]),
        "--layers", str(run_config["layers"]),
        "--heads", str(run_config["heads"]),
        "--qk_channels", str(run_config["qk_channels"]),
        "--radius", str(run_config["radius"]),
        "--max_neighbors", str(run_config["max_neighbors"]),
        "--global_tokens", str(run_config["global_tokens"]),
        "--global_every", str(run_config["global_every"]),
        "--mlp_ratio", str(run_config["mlp_ratio"]),
        "--dropout", str(run_config["dropout"]),
        "--attention_backend", str(run_config.get("attention_backend", "auto")),
        "--source_execution", str(run_config.get("source_execution", "full")),
        "--coord_normalization", str(run_config.get("coord_normalization", "unit_grid")),
        "--condition_embedding_dim", str(run_config.get("condition_embedding_dim", 192)),
        "--condition_fourier_frequencies", str(run_config.get("condition_fourier_frequencies", 32)),
        "--condition_max_frequency", str(run_config.get("condition_max_frequency", 32.0)),
        "--device", str(run_config["device"]),
        "--seed", str(run_config.get("seed", 42)),
    ]

    if run_config.get("decoder_radius") is not None:
        cmd.extend(["--decoder_radius", str(run_config["decoder_radius"])])

    if run_config.get("train_query_points") is not None:
        cmd.extend(["--train_query_points", str(run_config["train_query_points"])])

    if run_config.get("early_stopping_patience") is not None:
        cmd.extend([
            "--early-stopping-patience",
            str(run_config["early_stopping_patience"]),
            "--early-stopping-min-delta",
            str(run_config.get("early_stopping_min_delta", 1e-4)),
        ])
    elif run_config.get("convergence_window") is not None:
        cmd.extend([
            "--convergence-window",
            str(run_config["convergence_window"]),
            "--convergence-min-rate",
            str(run_config.get("convergence_min_rate", 0.002)),
            "--convergence-patience",
            str(run_config.get("convergence_patience", 3)),
        ])

    if (
        run_config.get("early_stopping_patience") is not None
        or run_config.get("convergence_window") is not None
    ) and run_config.get("stopping_min_epochs", 0) > 0:
        cmd.extend(["--stopping-min-epochs", str(run_config["stopping_min_epochs"])])

    append_dynamic_and_safeguard_cli_args(cmd, run_config)

    latest_ckpt = models_dir / "latest.pt"
    if latest_ckpt.exists():
        cmd.extend(["--resume", str(latest_ckpt)])

    return cmd


def is_run_already_completed(models_dir: Path, target_epochs: int) -> bool:
    """Return True if a run reached target_epochs or finished cleanly via early stopping."""
    metrics_file = models_dir / "training_metrics.jsonl"
    best_model_file = models_dir / "best_model.pt"
    if not (metrics_file.exists() and best_model_file.exists()):
        return False

    try:
        records = []
        with open(metrics_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        if records and records[-1].get("epoch", 0) >= target_epochs:
            return True
    except Exception:
        return False

    param_txt_path = models_dir / "parametros.txt"
    if param_txt_path.exists():
        try:
            for line in param_txt_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("early_stopped:") and stripped.endswith("True"):
                    return True
        except Exception:
            pass

    return False


def execute_single_training_run(
    run_config: Dict[str, Any],
    swept_keys: List[str],
    experiment_name: str,
    run_slug: str,
    run_index: int,
    total_runs: int,
) -> Dict[str, Any]:
    """Execute a single PLT training run strictly sequentially via an isolated subprocess."""
    models_dir = Path(run_config["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    param_txt_path = models_dir / "parametros.txt"
    metrics_file = models_dir / "training_metrics.jsonl"

    if is_run_already_completed(models_dir, run_config["epochs"]):
        print("\n" + "=" * 80)
        print(f"[{run_index}/{total_runs}] SKIPPING RUN (ALREADY COMPLETED): {run_slug}")
        print(f"Model Directory:   {models_dir}")
        print("=" * 80)
        elapsed_s = 0.0
        status = "SUCCESS"
        error_msg = None
    else:
        cmd = build_train_command(run_config)
        print("\n" + "=" * 80)
        print(f"[{run_index}/{total_runs}] EXECUTING RUN: {run_slug}")
        print(f"Model Directory:   {models_dir}")
        print("=" * 80)

        start_time = time.time()
        status = "SUCCESS"
        error_msg = None
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            status = "FAILED"
            error_msg = f"Training subprocess exited with non-zero returncode {exc.returncode}."
            print(f"\n[ERROR] Run {run_slug} failed: {error_msg}")
        except Exception as exc:
            status = "FAILED"
            error_msg = str(exc)
            print(f"\n[ERROR] Unexpected exception during run {run_slug}: {error_msg}")
        elapsed_s = time.time() - start_time

    run_summary: Dict[str, Any] = {
        "run_slug": run_slug,
        "status": status,
        "duration_seconds": elapsed_s,
        "error_message": error_msg,
    }

    if metrics_file.exists():
        try:
            records = [
                json.loads(line)
                for line in metrics_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if records:
                val_losses = [
                    r["val"].get("loss_total", float("inf"))
                    if isinstance(r.get("val"), dict)
                    else r.get("val_loss", float("inf"))
                    for r in records
                ]
                min_val = min(val_losses)
                run_summary["best_val_loss"] = min_val
                run_summary["best_epoch"] = val_losses.index(min_val) + 1
                last_rec = records[-1]
                run_summary["final_train_loss"] = (
                    last_rec["train"].get("loss_total")
                    if isinstance(last_rec.get("train"), dict)
                    else last_rec.get("train_loss")
                )
                run_summary["final_val_loss"] = (
                    last_rec["val"].get("loss_total")
                    if isinstance(last_rec.get("val"), dict)
                    else last_rec.get("val_loss")
                )
        except Exception as exc:
            print(f"[WARNING] Failed to parse metrics file {metrics_file}: {exc}")

    if status == "FAILED" and not param_txt_path.exists():
        write_parametros_txt(
            file_path=param_txt_path,
            run_config=run_config,
            swept_keys=swept_keys,
            experiment_name=experiment_name,
            run_slug=run_slug,
            run_index=run_index,
            total_runs=total_runs,
            results_summary=run_summary,
        )

    return run_summary


def generate_study_summary(
    experiment_dir: Path,
    experiment_name: str,
    all_results: List[Dict[str, Any]],
    swept_keys: List[str],
) -> None:
    """Generate markdown and CSV synthesis files comparing all runs in the PLT study."""
    experiment_dir.mkdir(parents=True, exist_ok=True)
    summary_md_path = experiment_dir / "parametric_study_summary.md"
    summary_csv_path = experiment_dir / "parametric_study_summary.csv"

    sorted_results = sorted(
        all_results,
        key=lambda x: (
            x.get("best_val_loss", float("inf"))
            if x.get("best_val_loss") is not None
            else float("inf")
        ),
    )

    csv_headers = ["rank", "run_identifier", "status"] + swept_keys + [
        "best_val_loss",
        "best_epoch",
        "final_train_loss",
        "duration_seconds",
    ]
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        for rank, res in enumerate(sorted_results, start=1):
            row: List[str] = [str(rank), res["run_slug"], res["status"]]
            for k in swept_keys:
                val = res.get(k, "")
                row.append("null" if val is None else str(val))
            b_val = (
                f"{res['best_val_loss']:.6e}"
                if res.get("best_val_loss") is not None
                else "N/A"
            )
            b_ep = str(res.get("best_epoch", "N/A"))
            f_tr = (
                f"{res['final_train_loss']:.6e}"
                if res.get("final_train_loss") is not None
                else "N/A"
            )
            dur = f"{res.get('duration_seconds', 0.0):.1f}"
            row.extend([b_val, b_ep, f_tr, dur])
            writer.writerow(row)

    md_lines = [
        f"# PLT Parametric Study Leaderboard: `{experiment_name}`",
        "",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
        f"**Total Sequential Runs:** {len(all_results)}  ",
        (
            f"**Swept Parameters:** `{', '.join(swept_keys)}`"
            if swept_keys
            else "**Swept Parameters:** None (Single Run)"
        ),
        "",
        "---",
        "",
        "### Ranked Results (Sorted by Best Validation Loss)",
        "",
    ]

    table_header = (
        ["Rank", "Run Identifier", "Status"]
        + [f"`{k}`" for k in swept_keys]
        + ["Best Val Loss", "Best Epoch", "Train Loss", "Duration (s)"]
    )
    md_lines.append("| " + " | ".join(table_header) + " |")
    md_lines.append(
        "| "
        + " | ".join([":---:" if i in (0, 2) else ":---" for i in range(len(table_header))])
        + " |"
    )

    for rank, res in enumerate(sorted_results, start=1):
        b_val = (
            f"**{res['best_val_loss']:.4e}**"
            if res.get("best_val_loss") is not None
            else "N/A"
        )
        b_ep = f"Epoch {res.get('best_epoch')}" if res.get("best_epoch") is not None else "N/A"
        f_tr = (
            f"{res['final_train_loss']:.4e}"
            if res.get("final_train_loss") is not None
            else "N/A"
        )
        dur = f"{res.get('duration_seconds', 0.0):.1f}s"
        status_badge = "PASS" if res["status"] == "SUCCESS" else "FAIL"
        row = [
            str(rank),
            f"[`{res['run_slug']}`]({res['run_slug']}/parametros.txt)",
            status_badge,
        ]
        for k in swept_keys:
            val = res.get(k, "")
            row.append("null" if val is None else str(val))
        row.extend([b_val, b_ep, f_tr, dur])
        md_lines.append("| " + " | ".join(row) + " |")

    md_lines.extend(["", "---", f"*Artifacts persisted at `{experiment_dir}`*", ""])
    summary_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 80)
    print("PLT PARAMETRIC STUDY COMPLETED SUCCESSFULLY")
    print(f"Summary Markdown: {summary_md_path}")
    print(f"Summary CSV:      {summary_csv_path}")
    print("=" * 80 + "\n")


def main() -> None:
    """Orchestrate sequential PLT parametric study execution."""
    parser = build_cli_parser()
    cli_args = parser.parse_args()

    try:
        cfg_exp_name, custom_combinations, static_parameters_config = (
            load_sweep_config(cli_args.config)
        )
        experiment_name = cli_args.experiment_name or cfg_exp_name
        if not experiment_name:
            raise ValueError(
                "An 'experiment_name' must be provided either in the YAML config or via --experiment_name."
            )

        swept_keys, swept_params, planned_configs = resolve_study_combinations(
            static_parameters_config=static_parameters_config,
            custom_combinations=custom_combinations,
        )
        for idx, cfg in enumerate(planned_configs, start=1):
            try:
                validate_plt_run_config(cfg)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid PLT configuration at run #{idx}: {exc}"
                ) from exc
    except (FileNotFoundError, ValueError) as exc:
        parser.print_help(sys.stderr)
        print(f"\nConfiguration error: {exc}", file=sys.stderr)
        sys.exit(2)

    total_runs = len(planned_configs)
    print("=" * 80)
    print("SEQUENTIAL PARAMETRIC STUDY ORCHESTRATOR (PLT TEMPORAL)")
    print("=" * 80)
    print(f"Experiment Group Name:   {experiment_name}")
    print(f"Total Sequential Runs:   {total_runs}")
    print(f"Swept Parameters ({len(swept_keys)}):  {swept_keys if swept_keys else 'None'}")
    if swept_keys:
        for k in swept_keys:
            print(f"  * {k}: {swept_params[k]}")
    print("Execution Mode:          Strictly Sequential (1 model at a time)")
    print("=" * 80)

    base_experiment_model_dir = cli_args.models_dir / experiment_name

    if cli_args.dry_run:
        print("\n[DRY RUN MODE] Inspecting planned run configurations:")
        for idx, run_cfg in enumerate(planned_configs, start=1):
            run_slug = generate_run_slug(swept_keys, run_cfg)
            target_model_dir = base_experiment_model_dir / run_slug
            expected_res_dir = compute_expected_analysis_dir(
                results_dir=cli_args.results_dir,
                data_dir=cli_args.data_dir,
                models_dir=target_model_dir,
                run_config=run_cfg,
            )
            print(f"  [{idx:02d}/{total_runs:02d}] Slug: {run_slug}")
            print(f"         Models:  {target_model_dir}")
            print(f"         Results: {expected_res_dir}")
            print(f"         Swept Values: { {k: run_cfg[k] for k in swept_keys} }")
        print("\nDry run complete. No models were trained.")
        return

    all_run_results: List[Dict[str, Any]] = []
    for idx, base_cfg in enumerate(planned_configs, start=1):
        run_cfg = dict(base_cfg)
        run_slug = generate_run_slug(swept_keys, run_cfg)
        target_model_dir = base_experiment_model_dir / run_slug

        run_cfg["models_dir"] = target_model_dir
        run_cfg["results_dir"] = cli_args.results_dir
        run_cfg["data_dir"] = cli_args.data_dir
        run_cfg["device"] = cli_args.device

        result = execute_single_training_run(
            run_config=run_cfg,
            swept_keys=swept_keys,
            experiment_name=experiment_name,
            run_slug=run_slug,
            run_index=idx,
            total_runs=total_runs,
        )
        for k in swept_keys:
            result[k] = run_cfg[k]
        all_run_results.append(result)

    generate_study_summary(
        experiment_dir=base_experiment_model_dir,
        experiment_name=experiment_name,
        all_results=all_run_results,
        swept_keys=swept_keys,
    )
    results_group_dir = (
        cli_args.results_dir / cli_args.data_dir.name / "PLT" / experiment_name
    )
    if results_group_dir.resolve() != base_experiment_model_dir.resolve():
        generate_study_summary(
            experiment_dir=results_group_dir,
            experiment_name=experiment_name,
            all_results=all_run_results,
            swept_keys=swept_keys,
        )


if __name__ == "__main__":
    main()

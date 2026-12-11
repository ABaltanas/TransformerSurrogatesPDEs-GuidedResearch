"""Automated sequential parametric study runner for the uPDEt-KNN temporal surrogate model.

Loads all uPDEt-KNN architecture and optimization hyperparameters from a required
YAML/JSON sweep configuration file (``--config``) defining ``static_parameters`` and
explicit per-run overrides in ``custom_combinations``.

Because uPDEt-KNN uses per-hierarchy-level list hyperparameters (`dim`, `num_layers`,
`num_heads`, `ball_size`, `strides`), the runner distinguishes between:
- A flat list of ints (e.g. `"dim": [64, 128]`) -> fixed single hierarchy configuration.
- A nested list of lists (e.g. `"dim": [[64, 128], [128, 256]]`) -> sweep over candidates.
- For scalar parameters (e.g. `"lr": [1e-4, 5e-5]`) -> any list/tuple of length > 1 sweeps.

Each training run is executed strictly sequentially in an isolated subprocess to guarantee
CUDA memory release and prevent GPU thrashing. Results and checkpoints are saved into
dynamically named directories based on the swept parameter values:
    models/uPDEt/<experiment_name>/<swept_param_1>_<val_1>_<swept_param_2>_<val_2>/

Every run directory includes a dedicated `parametros.txt` audit file detailing the exact
hyperparameters utilized for that execution. Upon completion of all runs, a cross-experiment
benchmark leaderboard (`parametric_study_summary.md` and `.csv`) is generated.

Usage:
------
# 1. Run using the standard sweep configuration YAML:
python scripts/training/runners/updet/run_parametric_study_temporal.py --config scripts/training/runners/updet/config/sweep_config.yaml

# 2. Preview planned combinations and directories without training:
python scripts/training/runners/updet/run_parametric_study_temporal.py --config scripts/training/runners/updet/config/sweep_config.yaml --dry_run

# 3. Override the experiment name defined in the YAML:
python scripts/training/runners/updet/run_parametric_study_temporal.py --config scripts/training/runners/updet/config/sweep_config.yaml --experiment_name updet_experiment1 --dry_run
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
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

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


# ==============================================================================
# SWEEP CONFIGURATION SCHEMA & LOADER
# ==============================================================================
# Hierarchy parameters whose single-run value is itself a list of ints (one per level).
LIST_VALUED_PARAMS: FrozenSet[str] = frozenset(
    {"dim", "num_layers", "num_heads", "ball_size", "strides"}
)

REQUIRED_PARAMETER_KEYS: FrozenSet[str] = frozenset(
    {
        "spatial_dim",
        "in_channels",
        "out_channels",
        "surface_channels",
        "volume_channels",
        "cond_dim",
        "dim",
        "num_layers",
        "num_heads",
        "ball_size",
        "strides",
        "unpool_knn_k",
        "rotate",
        "dropout",
        "mlp_ratio",
        "activation",
        "precision",
        "attention_backend",
        "pad_2d_to_3d",
        "use_checkpointing",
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

VALID_PARAMETER_KEYS: FrozenSet[str] = (
    REQUIRED_PARAMETER_KEYS | OPTIONAL_PARAMETER_KEYS
)


def _detect_default_device() -> str:
    """Return 'cuda' when CUDA is available (uPDEt requires CUDA), else 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cuda"


def load_sweep_config(
    config_path: Path,
) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Load and validate a YAML or JSON parametric sweep configuration.

    Parameters
    ----------
    config_path : Path
        Path to a ``.yaml``, ``.yml``, or ``.json`` sweep configuration file.

    Returns
    -------
    Tuple[Optional[str], Optional[List[Dict[str, Any]]], Dict[str, Any]]
        Tuple of ``(experiment_name, custom_combinations, static_parameters_config)``.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    ImportError
        If a YAML file is requested and ``pyyaml`` is not installed.
    ValueError
        If the file format, top-level keys, or hyperparameter names are invalid.
    """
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

    # Enforce explicit definition of every required hyperparameter (no hidden defaults)
    runs_to_check = custom_combinations if custom_combinations else [{}]
    for idx, combo in enumerate(runs_to_check):
        provided_keys = set(static_parameters_config.keys()) | set(combo.keys())
        missing_keys = REQUIRED_PARAMETER_KEYS - provided_keys
        if missing_keys:
            scope = f"custom_combinations[{idx}] + static_parameters" if custom_combinations else "static_parameters"
            raise ValueError(
                f"Missing required hyperparameters in {scope}: {sorted(missing_keys)}."
            )

    return experiment_name, custom_combinations, dict(static_parameters_config)


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the uPDEt parametric study runner."""
    parser = argparse.ArgumentParser(
        description="Sequential parametric study runner for uPDEt-KNN temporal surrogate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Required YAML/JSON schema for --config (see scripts/training/runners/updet/config/sweep_config.yaml):\n"
            "  experiment_name: <str>\n"
            "  custom_combinations: [ {<param>: <val>, ...}, ... ]  # or null for a single run\n"
            "  static_parameters:   { <all remaining required hyperparameters> }\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a YAML or JSON sweep configuration file (e.g. scripts/training/runners/updet/config/sweep_config.yaml).",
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
        default=PROJECT_ROOT / "models" / "uPDEt",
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
        help="Hardware execution device ('cuda' for Ampere+ FlashAttn or pre-Ampere SDPA, or 'cpu').",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate and print planned parameter combinations without training.",
    )
    return parser


def parse_cli_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the uPDEt parametric study runner."""
    return build_cli_parser().parse_args()


# ==============================================================================
# PARAMETRIC COMBINATIONS, VALIDATION & DIRECTORY NAMING
# ==============================================================================

def _is_nested_sequence(value: Any) -> bool:
    """Return True when value is a non-empty sequence whose elements are sequences/None."""
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return False
    return all(isinstance(item, (list, tuple)) or item is None for item in value)


def format_value_for_slug(value: Any) -> str:
    """Format a hyperparameter value into a clean, filesystem-safe string representation.

    Hierarchy lists such as ``[64, 128]`` are joined with hyphens (``"64-128"``) so folder
    names and CSV entries stay readable and free of spaces, brackets, or commas.

    Parameters
    ----------
    value : Any
        Hyperparameter value (int, float, str, bool, None, or sequence of scalars).

    Returns
    -------
    str
        Clean string representation for directory naming and tables.
    """
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return "none"
        return "-".join(format_value_for_slug(v) for v in value)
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
    list_valued_params: FrozenSet[str] = LIST_VALUED_PARAMS,
) -> Tuple[List[str], Dict[str, List[Any]], Dict[str, Any]]:
    """Partition the configuration into swept parameters and fixed parameters.

    For scalar parameters, any list/tuple with length > 1 triggers a sweep.
    For hierarchy list-valued parameters (``dim``, ``num_layers``, ``num_heads``,
    ``ball_size``, ``strides``), a flat list of ints is treated as a single fixed
    value, whereas a nested list of lists triggers a sweep when length > 1.

    Parameters
    ----------
    config : Dict[str, Any]
        Base configuration mapping parameter keys to fixed values or candidate lists.
    list_valued_params : FrozenSet[str], default=LIST_VALUED_PARAMS
        Keys whose single-run value is itself a sequence of integers.

    Returns
    -------
    Tuple[List[str], Dict[str, List[Any]], Dict[str, Any]]
        - List of keys that are swept.
        - Dictionary mapping each swept key to its list of candidate values.
        - Dictionary mapping each fixed key to its single value.
    """
    swept_keys: List[str] = []
    swept_params: Dict[str, List[Any]] = {}
    fixed_params: Dict[str, Any] = {}

    for key, value in config.items():
        if key in list_valued_params:
            if _is_nested_sequence(value):
                candidates = [
                    list(item) if isinstance(item, (list, tuple)) else item
                    for item in value
                ]
                if len(candidates) > 1:
                    swept_keys.append(key)
                    swept_params[key] = candidates
                else:
                    fixed_params[key] = candidates[0]
            elif isinstance(value, (list, tuple)):
                fixed_params[key] = list(value)
            else:
                fixed_params[key] = value
        else:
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
    """Resolve the ordered list of complete run configurations for the study.

    Supports either explicit ``custom_combinations`` (falling back to fixed values from
    ``static_parameters_config`` for unspecified keys) or a single static run over
    ``static_parameters_config``.

    Parameters
    ----------
    static_parameters_config : Dict[str, Any]
        Fixed hyperparameters shared across runs in the study.
    custom_combinations : Optional[List[Dict[str, Any]]], default=None
        Optional list of explicit override dictionaries per run.

    Returns
    -------
    swept_keys : List[str]
        Names of the hyperparameters varied across runs, in first-seen order
        (e.g. ``["batch_size"]``). Empty ``[]`` for a single static run.
        Used to highlight varied fields in ``parametros.txt``,
        and define the comparison columns in the study summary leaderboard.
    swept_params : Dict[str, List[Any]]
        Unique values tested for each key in ``swept_keys``
        (e.g. ``{"batch_size": [32, 16, 8, 1]}``).
        Used strictly to print the study overview banner before execution and the generate_run_slug.
    planned_configs : List[Dict[str, Any]]
        Complete hyperparameter dictionary for each run, formed by copying
        ``static_parameters_config`` and overriding it with each dict in
        ``custom_combinations``. Iterated directly to validate and launch
        every training subprocess.
    """
    base_swept_keys, base_swept_params, base_fixed_params = identify_swept_parameters(
        static_parameters_config
    )

    if custom_combinations:
        # Build scalar/single-value defaults for keys omitted in any custom combination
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


def validate_updet_run_config(run_config: Dict[str, Any]) -> None:
    """Validate structural consistency of a single uPDEt-KNN run configuration.

    Fails fast before launching GPU subprocesses if hierarchy lengths disagree,
    attention heads do not evenly divide hidden dimensions, or strides do not match
    the number of hierarchy transitions.

    Parameters
    ----------
    run_config : Dict[str, Any]
        Complete hyperparameter dictionary for one uPDEt-KNN run.

    Raises
    ------
    ValueError
        If any uPDEt-KNN architectural constraint is violated.
    """
    dim = run_config.get("dim")
    num_layers = run_config.get("num_layers")
    num_heads = run_config.get("num_heads")
    ball_size = run_config.get("ball_size")
    strides = run_config.get("strides")

    for name, seq in (
        ("dim", dim),
        ("num_layers", num_layers),
        ("num_heads", num_heads),
        ("ball_size", ball_size),
    ):
        if not isinstance(seq, (list, tuple)) or len(seq) == 0:
            raise ValueError(f"uPDEt parameter '{name}' must be a non-empty list of ints, got {seq!r}.")

    n_levels = len(dim)
    for name, seq in (("num_layers", num_layers), ("num_heads", num_heads), ("ball_size", ball_size)):
        if len(seq) != n_levels:
            raise ValueError(
                f"uPDEt hierarchy length mismatch: len({name})={len(seq)} != len(dim)={n_levels} "
                f"({name}={seq}, dim={dim})."
            )

    for lvl, (d, h) in enumerate(zip(dim, num_heads)):
        if h <= 0 or d <= 0:
            raise ValueError(f"Level {lvl}: dim ({d}) and num_heads ({h}) must be positive integers.")
        if d % h != 0:
            raise ValueError(
                f"Level {lvl}: dim ({d}) must be divisible by num_heads ({h}) "
                f"(dim={dim}, num_heads={num_heads})."
            )

    if n_levels == 1:
        if strides not in (None, [], ()):
            raise ValueError(
                f"Single-level uPDEt (len(dim)=1) expects strides=None or [], got {strides!r}."
            )
    else:
        if not isinstance(strides, (list, tuple)) or len(strides) != n_levels - 1:
            raise ValueError(
                f"Multi-level uPDEt (len(dim)={n_levels}) requires len(strides)={n_levels - 1}, "
                f"got strides={strides!r}."
            )

    if run_config.get("unpool_knn_k", 4) < 1:
        raise ValueError(f"unpool_knn_k must be >= 1, got {run_config.get('unpool_knn_k')}.")

    early_patience = run_config.get("early_stopping_patience")
    conv_window = run_config.get("convergence_window")
    if early_patience is not None and conv_window is not None:
        raise ValueError(
            "Mutually exclusive stopping criteria: configure either "
            "'early_stopping_patience' OR 'convergence_window', not both."
        )
    if early_patience is not None and early_patience < 1:
        raise ValueError(f"early_stopping_patience must be >= 1, got {early_patience}.")
    if run_config.get("early_stopping_min_delta", 1e-4) < 0.0:
        raise ValueError(
            f"early_stopping_min_delta must be >= 0.0, got {run_config.get('early_stopping_min_delta')}."
        )
    if conv_window is not None and conv_window < 2:
        raise ValueError(f"convergence_window must be >= 2, got {conv_window}.")
    if run_config.get("convergence_min_rate", 0.002) < 0.0:
        raise ValueError(
            f"convergence_min_rate must be >= 0.0, got {run_config.get('convergence_min_rate')}."
        )
    if run_config.get("convergence_patience", 3) < 1:
        raise ValueError(
            f"convergence_patience must be >= 1, got {run_config.get('convergence_patience')}."
        )
    if run_config.get("stopping_min_epochs", 0) < 0:
        raise ValueError(
            f"stopping_min_epochs must be >= 0, got {run_config.get('stopping_min_epochs')}."
        )

    validate_dynamic_and_safeguard_config(run_config)


def generate_run_slug(swept_keys: List[str], run_config: Dict[str, Any]) -> str:
    """Construct a meaningful folder name derived exclusively from swept parameter values.

    Parameters
    ----------
    swept_keys : List[str]
        List of parameter keys that were varied across the parametric study.
    run_config : Dict[str, Any]
        Active configuration dictionary for this specific training run.

    Returns
    -------
    str
        Folder slug (e.g., ``'dim_64-128_num_layers_2-2'`` or ``'single_run'``).
    """
    if not swept_keys:
        return "single_run"

    parts: List[str] = []
    for key in swept_keys:
        val_str = format_value_for_slug(run_config[key])
        parts.append(f"{key}_{val_str}")
    return "_".join(parts)


def compute_expected_analysis_dir(
    results_dir: Path,
    data_dir: Path,
    models_dir: Path,
    run_config: Dict[str, Any],
) -> Path:
    """Mirror train_updet_temporal.py's output directory layout for dry-run preview."""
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
            / "uPDEt"
            / parent_dir.name
            / training_params
            / run_name
        )
    return Path(results_dir) / dataset_name / "uPDEt" / training_params / run_name


# ==============================================================================
# AUDIT TRAIL LOGGING (parametros.txt)
# ==============================================================================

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
    """Create or update a detailed parametros.txt audit file for a single uPDEt run.

    Parameters
    ----------
    file_path : Path
        Absolute path to the parametros.txt file.
    run_config : Dict[str, Any]
        Active configuration values for this run.
    swept_keys : List[str]
        List of keys that were varied in the parametric study.
    experiment_name : str
        Parent experiment group name.
    run_slug : str
        Run identifier subfolder name.
    run_index : int
        Current run index (1-based).
    total_runs : int
        Total number of runs in the parametric study.
    results_summary : Optional[Dict[str, Any]], default=None
        Telemetry metrics achieved after training completes.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "=" * 80,
        "UPDET-KNN SURROGATE MODEL - PARAMETRIC STUDY CONFIGURATION AUDIT",
        "=" * 80,
        f"Experiment Group:      {experiment_name}",
        f"Run Identifier:        {run_slug} (Run {run_index} of {total_runs})",
        f"Timestamp:             {now_str}",
        "Execution Mode:        Strictly Sequential",
    ]

    # Highlight swept parameters
    lines.append("-" * 80)
    lines.append("SWEPT PARAMETERS (VARIED IN THIS STUDY):")
    if swept_keys:
        for k in swept_keys:
            lines.append(f"  * {k}: {run_config[k]}")
    else:
        lines.append("  (None - Single configuration run)")

    # Architecture configuration
    lines.append("-" * 80)
    lines.append("UPDET-KNN ARCHITECTURE CONFIGURATION:")
    lines.append(f"  spatial_dim:                  {run_config.get('spatial_dim', 2)}")
    lines.append(f"  pad_2d_to_3d:                 {run_config.get('pad_2d_to_3d', False)}")
    lines.append(f"  in_channels:                  {run_config.get('in_channels', 0)}")
    lines.append(f"  out_channels:                 {run_config.get('out_channels', 2)}")
    lines.append(f"  surface_channels:             {run_config.get('surface_channels', 2)}")
    lines.append(f"  volume_channels:              {run_config.get('volume_channels', 2)}")
    lines.append(f"  cond_dim:                     {run_config.get('cond_dim', 1)}")
    lines.append(f"  dim:                          {run_config.get('dim')}")
    lines.append(f"  num_layers:                   {run_config.get('num_layers')}")
    lines.append(f"  num_heads:                    {run_config.get('num_heads')}")
    lines.append(f"  ball_size:                    {run_config.get('ball_size')}")
    lines.append(f"  strides:                      {run_config.get('strides')}")
    lines.append(f"  unpool_knn_k:                 {run_config.get('unpool_knn_k')}")
    lines.append(f"  rotate:                       {run_config.get('rotate', True)}")
    lines.append(f"  dropout:                      {run_config.get('dropout')}")
    lines.append(f"  mlp_ratio:                    {run_config.get('mlp_ratio')}")
    lines.append(f"  activation:                   {run_config.get('activation')}")
    lines.append(f"  precision:                    {run_config.get('precision')}")
    lines.append(
        f"  attention_backend:            {run_config.get('attention_backend', 'auto')}"
    )
    lines.append(f"  use_checkpointing:            {run_config.get('use_checkpointing', False)}")

    # Optimization configuration
    lines.append("-" * 80)
    lines.append("OPTIMIZATION & TRAINING CONFIGURATION:")
    lines.append(f"  epochs:                       {run_config.get('epochs')}")
    lines.append(f"  batch_size:                   {run_config.get('batch_size')}")
    lines.append(f"  optimizer:                    {run_config.get('optimizer')}")
    lines.append(f"  lr:                           {run_config.get('lr')}")
    lines.append(f"  min_lr:                       {run_config.get('min_lr')}")
    lines.append(f"  weight_decay:                 {run_config.get('weight_decay')}")
    lines.append(f"  scheduler:                    {run_config.get('scheduler')}")
    lines.extend(format_dynamic_and_safeguard_audit_lines(run_config))
    lines.append(f"  early_stopping_patience:      {run_config.get('early_stopping_patience')}")
    lines.append(f"  early_stopping_min_delta:     {run_config.get('early_stopping_min_delta', 1e-4)}")
    lines.append(f"  convergence_window:           {run_config.get('convergence_window')}")
    lines.append(f"  convergence_min_rate:         {run_config.get('convergence_min_rate', 0.002)}")
    lines.append(f"  convergence_patience:         {run_config.get('convergence_patience', 3)}")
    lines.append(f"  stopping_min_epochs:          {run_config.get('stopping_min_epochs', 0)}")
    lines.append(f"  max_grad_norm:                {run_config.get('max_grad_norm')}")

    # Environment configuration
    lines.append("-" * 80)
    lines.append("ENVIRONMENT & PATHS:")
    lines.append(f"  device:                       {run_config.get('device')}")
    lines.append(f"  seed:                         {run_config.get('seed')}")
    lines.append(f"  data_dir:                     {run_config.get('data_dir')}")
    lines.append(f"  models_dir:                   {run_config.get('models_dir')}")
    lines.append(f"  results_dir:                  {run_config.get('results_dir')}")

    # Post-training telemetry if available
    if results_summary is not None:
        lines.append("-" * 80)
        lines.append("TRAINING OUTCOME & TELEMETRY:")
        lines.append(f"  Status:                       {results_summary.get('status', 'COMPLETED')}")
        if results_summary.get("best_val_loss") is not None:
            lines.append(f"  Best Validation Loss:         {results_summary['best_val_loss']:.6e}")
        if results_summary.get("best_epoch") is not None:
            lines.append(
                f"  Best Checkpoint Epoch:        {results_summary['best_epoch']} / {run_config.get('epochs')}"
            )
        if results_summary.get("final_train_loss") is not None:
            lines.append(f"  Final Training Loss:          {results_summary['final_train_loss']:.6e}")
        if results_summary.get("final_val_loss") is not None:
            lines.append(f"  Final Validation Loss:        {results_summary['final_val_loss']:.6e}")
        if results_summary.get("duration_seconds") is not None:
            lines.append(f"  Elapsed Wall-Clock Time:      {results_summary['duration_seconds']:.1f} s")
        if results_summary.get("error_message"):
            lines.append(f"  Error Message:                {results_summary['error_message']}")

    lines.append("=" * 80 + "\n")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ==============================================================================
# SUBPROCESS EXECUTION & METRICS EXTRACTION
# ==============================================================================

def build_train_command(
    run_config: Dict[str, Any],
    train_script: Optional[Path] = None,
    python_executable: Optional[str] = None,
) -> List[str]:
    """Construct the CLI argument list for scripts/training/runners/updet/train_updet_temporal.py.

    Parameters
    ----------
    run_config : Dict[str, Any]
        Complete configuration dictionary for a single uPDEt-KNN run.
    train_script : Optional[Path], default=None
        Path to ``train_updet_temporal.py``. Defaults to the repository script.
    python_executable : Optional[str], default=None
        Python interpreter path. Defaults to ``sys.executable``.

    Returns
    -------
    List[str]
        Subprocess command ready for ``subprocess.run``.
    """
    validate_updet_run_config(run_config)

    if train_script is None:
        train_script = (
            PROJECT_ROOT / "scripts" / "training" / "runners" / "updet" / "train_updet_temporal.py"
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
        "--dim", *[str(v) for v in run_config["dim"]],
        "--num_layers", *[str(v) for v in run_config["num_layers"]],
        "--num_heads", *[str(v) for v in run_config["num_heads"]],
        "--ball_size", *[str(v) for v in run_config["ball_size"]],
        "--unpool_knn_k", str(run_config.get("unpool_knn_k", 4)),
        "--dropout", str(run_config.get("dropout", 0.0)),
        "--mlp_ratio", str(run_config.get("mlp_ratio", 2.0)),
        "--activation", str(run_config.get("activation", "gelu")),
        "--precision", str(run_config.get("precision", "bf16")),
        "--attention_backend", str(run_config.get("attention_backend", "auto")),
        "--device", str(run_config["device"]),
        "--seed", str(run_config.get("seed", 42)),
    ]

    if len(run_config["dim"]) > 1 and run_config.get("strides"):
        cmd.extend(["--strides", *[str(v) for v in run_config["strides"]]])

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

    if not run_config.get("rotate", True):
        cmd.append("--no_rotate")

    if run_config.get("pad_2d_to_3d", False):
        cmd.append("--pad_2d_to_3d")

    if run_config.get("use_checkpointing", False):
        cmd.append("--use_checkpointing")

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
            content = param_txt_path.read_text(encoding="utf-8")
            for line in content.splitlines():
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
    """Execute a single uPDEt-KNN training run strictly sequentially via an isolated subprocess.

    Parameters
    ----------
    run_config : Dict[str, Any]
        Complete configuration dictionary for this run.
    swept_keys : List[str]
        List of swept parameter keys.
    experiment_name : str
        Parent experiment group name.
    run_slug : str
        Slug identifying the active combination.
    run_index : int
        Current run index (1-based).
    total_runs : int
        Total run count.

    Returns
    -------
    Dict[str, Any]
        Dictionary with telemetry metrics and execution status.
    """
    models_dir = Path(run_config["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit trail (parametros.txt) is generated automatically by train_updet_temporal.py
    param_txt_path = models_dir / "parametros.txt"

    # 2. Check if run has already completed in a prior execution
    metrics_file = models_dir / "training_metrics.jsonl"
    already_completed = is_run_already_completed(models_dir, run_config["epochs"])

    if already_completed:
        print("\n" + "=" * 80)
        print(f"[{run_index}/{total_runs}] SKIPPING RUN (ALREADY COMPLETED): {run_slug}")
        print(f"Model Directory:   {models_dir}")
        print(f"Parameters Audit:  {param_txt_path}")
        print("=" * 80)
        elapsed_s = 0.0
        status = "SUCCESS"
        error_msg = None
    else:
        cmd = build_train_command(run_config)

        print("\n" + "=" * 80)
        print(f"[{run_index}/{total_runs}] EXECUTING RUN: {run_slug}")
        print(f"Model Directory:   {models_dir}")
        print(f"Parameters Audit:  {param_txt_path}")
        print("=" * 80)

        start_time = time.time()
        status = "SUCCESS"
        error_msg = None

        try:
            # Strictly sequential execution: check=True waits for completion
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            status = "FAILED"
            error_msg = f"Training subprocess exited with non-zero returncode {e.returncode}."
            print(f"\n[ERROR] Run {run_slug} failed: {error_msg}")
        except Exception as e:
            status = "FAILED"
            error_msg = str(e)
            print(f"\n[ERROR] Unexpected exception during run {run_slug}: {error_msg}")

        elapsed_s = time.time() - start_time

    # 3. Extract metrics from output logs if available
    run_summary: Dict[str, Any] = {
        "run_slug": run_slug,
        "status": status,
        "duration_seconds": elapsed_s,
        "error_message": error_msg,
    }

    if metrics_file.exists():
        try:
            records = []
            with open(metrics_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
            if records:
                val_losses = []
                for r in records:
                    if isinstance(r.get("val"), dict):
                        val_losses.append(r["val"].get("loss_total", float("inf")))
                    else:
                        val_losses.append(r.get("val_loss", float("inf")))
                min_val = min(val_losses)
                best_ep = val_losses.index(min_val) + 1
                run_summary["best_val_loss"] = min_val
                run_summary["best_epoch"] = best_ep

                last_rec = records[-1]
                if isinstance(last_rec.get("train"), dict):
                    run_summary["final_train_loss"] = last_rec["train"].get("loss_total")
                else:
                    run_summary["final_train_loss"] = last_rec.get("train_loss")

                if isinstance(last_rec.get("val"), dict):
                    run_summary["final_val_loss"] = last_rec["val"].get("loss_total")
                else:
                    run_summary["final_val_loss"] = last_rec.get("val_loss")
        except Exception as ex:
            print(f"[WARNING] Failed to parse metrics file {metrics_file}: {ex}")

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


# ==============================================================================
# CROSS-RUN LEADERBOARD & SYNTHESIS
# ==============================================================================

def _format_table_value(value: Any) -> str:
    """Format a swept value cleanly for CSV and Markdown leaderboard cells."""
    if isinstance(value, (list, tuple)):
        return format_value_for_slug(value)
    return "" if value is None else str(value)


def generate_study_summary(
    experiment_dir: Path,
    experiment_name: str,
    all_results: List[Dict[str, Any]],
    swept_keys: List[str],
) -> None:
    """Generate markdown and CSV synthesis files comparing all runs in the study.

    Parameters
    ----------
    experiment_dir : Path
        Parent experiment directory (e.g., ``models/uPDEt/updet_experiment1``).
    experiment_name : str
        Experiment group name.
    all_results : List[Dict[str, Any]]
        List of result dictionaries for each completed run.
    swept_keys : List[str]
        Keys that were varied across runs.
    """
    experiment_dir.mkdir(parents=True, exist_ok=True)
    summary_md_path = experiment_dir / "parametric_study_summary.md"
    summary_csv_path = experiment_dir / "parametric_study_summary.csv"

    # Sort results by best validation loss (ascending)
    sorted_results = sorted(
        all_results,
        key=lambda x: (
            x.get("best_val_loss", float("inf"))
            if x.get("best_val_loss") is not None
            else float("inf")
        ),
    )

    # 1. Write CSV summary using csv.writer for safe quoting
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
            row: List[str] = [
                str(rank),
                res["run_slug"],
                res["status"],
            ]
            for k in swept_keys:
                row.append(_format_table_value(res.get(k, "")))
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

    # 2. Write Markdown summary
    md_lines = [
        f"# uPDEt-KNN Parametric Study Leaderboard: `{experiment_name}`",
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
        + " | ".join(
            [":---:" if i in (0, 2) else ":---" for i in range(len(table_header))]
        )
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
        status_badge = "✅ PASS" if res["status"] == "SUCCESS" else "❌ FAIL"

        row = [
            str(rank),
            f"[`{res['run_slug']}`]({res['run_slug']}/parametros.txt)",
            status_badge,
        ]
        for k in swept_keys:
            row.append(_format_table_value(res.get(k, "")))
        row.extend([b_val, b_ep, f_tr, dur])
        md_lines.append("| " + " | ".join(row) + " |")

    md_lines.append("")
    md_lines.append("---")
    md_lines.append(f"*Artifacts persisted at `{experiment_dir}`*")
    md_lines.append("")

    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 80)
    print("UPDET-KNN PARAMETRIC STUDY COMPLETED SUCCESSFULLY")
    print(f"Summary Markdown: {summary_md_path}")
    print(f"Summary CSV:      {summary_csv_path}")
    print("=" * 80 + "\n")
    print("\n".join(md_lines))


# ==============================================================================
# MAIN ORCHESTRATION PIPELINE
# ==============================================================================

def main() -> None:
    """Orchestrate sequential uPDEt-KNN parametric study execution."""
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

        # 1. Resolve and validate all parameter combinations up front
        swept_keys, swept_params, planned_configs = resolve_study_combinations(
            static_parameters_config=static_parameters_config,
            custom_combinations=custom_combinations,
        )
        for idx, cfg in enumerate(planned_configs, start=1):
            try:
                validate_updet_run_config(cfg)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid uPDEt configuration at run #{idx}: {exc}"
                ) from exc
    except (FileNotFoundError, ValueError) as exc:
        parser.print_help(sys.stderr)
        print(f"\nConfiguration error: {exc}", file=sys.stderr)
        sys.exit(2)

    total_runs = len(planned_configs)
    print("=" * 80)
    print("SEQUENTIAL PARAMETRIC STUDY ORCHESTRATOR (UPDET-KNN TEMPORAL)")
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

    # 2. Dry-run inspection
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

    # 3. Strictly sequential execution loop
    all_run_results: List[Dict[str, Any]] = []

    for idx, base_cfg in enumerate(planned_configs, start=1):
        run_cfg = dict(base_cfg)
        run_slug = generate_run_slug(swept_keys, run_cfg)
        target_model_dir = base_experiment_model_dir / run_slug

        # Note: pass base results_dir because train_updet_temporal.py constructs
        # results_dir / <dataset> / uPDEt / <experiment_name> / <training_params> / <run_slug>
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

    # 4. Compile global comparative leaderboard in models directory and results group directory
    generate_study_summary(
        experiment_dir=base_experiment_model_dir,
        experiment_name=experiment_name,
        all_results=all_run_results,
        swept_keys=swept_keys,
    )
    results_group_dir = (
        cli_args.results_dir / cli_args.data_dir.name / "uPDEt" / experiment_name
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

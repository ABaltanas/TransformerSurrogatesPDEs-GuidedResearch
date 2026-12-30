"""Shared CLI argument, validation, builder, and audit helpers for training runners.

Centralizes configuration parsing and object construction for:
- Composable ``DynamicLRScheduler`` + ``PowerLawGainTrigger`` + ``MinLRKillSwitch``
- Compute-budget scheduling & stopping (``WallClockKillSwitch``, ``FLOPsKillSwitch``,
  ``StepKillSwitch``, ``warmup_budget_ratio``, ``sync_cuda_timing``, ``flops_per_step``)
- Opt-in ``RollbackWeightSafeguard`` presets (``val_and_train``, ``val_only``,
  ``divergence_only``, or disabled ``none``)

All training scripts (uPDEt/SMART/PLT x temporal/final-step) and parametric study
runners share these helpers to guarantee uniform CLI flags, validation rules,
and ``parametros.txt`` audit formatting.
"""

from __future__ import annotations

import argparse
import math
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Tuple

if TYPE_CHECKING:
    from src.training import (
        KillSwitch,
        LRReductionTrigger,
        RollbackWeightSafeguard,
    )

SCHEDULER_CHOICES: Tuple[str, ...] = (
    "cosine",
    "plateau",
    "warmup_cosine",
    "warmup_dynamic",
    "dynamic",
    "none",
)

SAFEGUARD_MODE_CHOICES: Tuple[str, ...] = (
    "none",
    "val_and_train",
    "val_only",
    "divergence_only",
)

SAFEGUARD_RESTORE_CHOICES: Tuple[str, ...] = ("best", "latest")

FLOAT32_MATMUL_PRECISION_CHOICES: Tuple[str, ...] = (
    "highest",
    "high",
    "medium",
)

OPTIONAL_BUDGET_KEYS: FrozenSet[str] = frozenset(
    {
        "wall_clock_hours",
        "max_flops",
        "max_steps",
        "warmup_budget_ratio",
        "sync_cuda_timing",
        "flops_per_step",
    }
)

OPTIONAL_ACCUMULATION_KEYS: FrozenSet[str] = frozenset(
    {
        "gradient_accumulation_steps",
        "drop_last",
    }
)

OPTIONAL_PRECISION_KEYS: FrozenSet[str] = frozenset(
    {
        "float32_matmul_precision",
    }
)

OPTIONAL_DYNAMIC_AND_SAFEGUARD_KEYS: FrozenSet[str] = (
    frozenset(
        {
            "warmup_epochs",
            "powerlaw_horizon",
            "powerlaw_min_gain",
            "powerlaw_consecutive",
            "powerlaw_min_shelf",
            "powerlaw_max_window",
            "powerlaw_skip",
            "lr_decay_factor",
            "stop_below_min_lr",
            "safeguard_mode",
            "safeguard_val_median_factor",
            "safeguard_val_best_factor",
            "safeguard_train_median_factor",
            "safeguard_max_rollbacks",
            "safeguard_restore_source",
        }
    )
    | OPTIONAL_BUDGET_KEYS
    | OPTIONAL_ACCUMULATION_KEYS
    | OPTIONAL_PRECISION_KEYS
)


def add_precision_args(parser: argparse.ArgumentParser) -> None:
    """Register float32 matmul precision CLI argument.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Target argument parser to extend in-place.
    """
    parser.add_argument(
        "--float32-matmul-precision",
        "--float32_matmul_precision",
        type=str,
        default="high",
        choices=list(FLOAT32_MATMUL_PRECISION_CHOICES),
        dest="float32_matmul_precision",
        help=(
            "PyTorch float32 matmul precision policy applied uniformly across "
            "all architectures ('high' enables TF32 Tensor Cores on Ampere+ "
            "with FP32 storage; 'highest' forces strict IEEE FP32; default: 'high')."
        ),
    )


def add_accumulation_args(parser: argparse.ArgumentParser) -> None:
    """Register gradient accumulation and ``drop_last`` CLI arguments.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Target argument parser to extend in-place.
    """
    parser.add_argument(
        "--gradient-accumulation-steps",
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        dest="gradient_accumulation_steps",
        help=(
            "Number of micro-batches accumulated per optimizer update (>= 1). "
            "Effective batch size equals batch_size * gradient_accumulation_steps "
            "(default: 1)."
        ),
    )
    parser.add_argument(
        "--drop-last",
        "--drop_last",
        action="store_true",
        default=False,
        dest="drop_last",
        help=(
            "Drop incomplete trailing micro-batch and incomplete trailing "
            "gradient accumulation window each epoch (default: False)."
        ),
    )


def add_budget_args(parser: argparse.ArgumentParser) -> None:
    """Register compute-budget scheduling, stopping, and telemetry CLI arguments.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Target argument parser to extend in-place.
    """
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument(
        "--wall-clock-hours",
        type=float,
        default=None,
        dest="wall_clock_hours",
        help=(
            "Pure training wall-clock time budget in hours (> 0.0). Attaches "
            "WallClockKillSwitch (mutually exclusive with --max-flops and --max-steps)."
        ),
    )
    budget_group.add_argument(
        "--max-flops",
        type=float,
        default=None,
        dest="max_flops",
        help=(
            "Cumulative FLOPs compute budget (> 0.0). Attaches FLOPsKillSwitch "
            "and requires --flops-per-step > 0 (mutually exclusive with "
            "--wall-clock-hours and --max-steps)."
        ),
    )
    budget_group.add_argument(
        "--max-steps",
        type=int,
        default=None,
        dest="max_steps",
        help=(
            "Effective optimizer step budget (>= 1). Attaches StepKillSwitch "
            "and drives step-granular scheduling (mutually exclusive with "
            "--wall-clock-hours and --max-flops)."
        ),
    )
    parser.add_argument(
        "--warmup-budget-ratio",
        type=float,
        default=None,
        dest="warmup_budget_ratio",
        help=(
            "Fraction in (0, 1) scaling the active compute budget (from a "
            "budget KillSwitch or total epochs) into the linear warmup stage "
            "(mutually exclusive with --warmup-epochs)."
        ),
    )
    parser.add_argument(
        "--sync-cuda-timing",
        action="store_true",
        dest="sync_cuda_timing",
        help=(
            "Synchronize CUDA around each pure training step before reading "
            "perf_counter() for accurate GPU wall-clock timing (default: False)."
        ),
    )
    parser.add_argument(
        "--flops-per-step",
        type=float,
        default=0.0,
        dest="flops_per_step",
        help=(
            "Measured or estimated FLOPs per optimizer step (>= 0.0). Forwarded "
            "to TrainingEngine for parallel cumulative_flops telemetry and to "
            "FLOPsKillSwitch (default: 0.0)."
        ),
    )


def add_dynamic_scheduler_and_safeguard_args(
    parser: argparse.ArgumentParser,
    include_min_lr: bool = False,
) -> None:
    """Register dynamic LR scheduler and opt-in rollback safeguard CLI arguments.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Target argument parser to extend in-place.
    include_min_lr : bool, default=False
        If True, also register ``--min_lr`` (used by scripts that did not
        previously expose ``--min_lr``).
    """
    if include_min_lr:
        parser.add_argument(
            "--min_lr",
            type=float,
            default=1e-6,
            help="Minimum learning rate floor for scheduler and safeguard (default: 1e-6).",
        )

    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        dest="warmup_epochs",
        help=(
            "Explicit number of linear warmup epochs for 'warmup_dynamic' or "
            "'warmup_cosine'. Defaults to 10%% of total epochs when omitted."
        ),
    )
    parser.add_argument(
        "--powerlaw-horizon",
        type=int,
        default=20,
        dest="powerlaw_horizon",
        help="Forward projection horizon H (epochs) for PowerLawGainTrigger (default: 20).",
    )
    parser.add_argument(
        "--powerlaw-min-gain",
        type=float,
        default=5.0,
        dest="powerlaw_min_gain",
        help=(
            "Minimum projected percentage loss reduction over H epochs before "
            "reducing LR (default: 5.0)."
        ),
    )
    parser.add_argument(
        "--powerlaw-consecutive",
        type=int,
        default=3,
        dest="powerlaw_consecutive",
        help=(
            "Consecutive epochs below --powerlaw-min-gain required to reduce LR "
            "(default: 3)."
        ),
    )
    parser.add_argument(
        "--powerlaw-min-shelf",
        type=int,
        default=15,
        dest="powerlaw_min_shelf",
        help=(
            "Minimum usable epochs in the current LR shelf before fitting "
            "PowerLawGainTrigger (default: 15)."
        ),
    )
    parser.add_argument(
        "--powerlaw-max-window",
        type=int,
        default=45,
        dest="powerlaw_max_window",
        help=(
            "Rolling shelf history window cap W for PowerLawGainTrigger; "
            "pass <= 0 to disable cap (default: 45)."
        ),
    )
    parser.add_argument(
        "--powerlaw-skip",
        type=int,
        default=2,
        dest="powerlaw_skip",
        help=(
            "Post-drop transient epochs skipped after each LR reduction on "
            "Shelves >= 2 (default: 2)."
        ),
    )
    parser.add_argument(
        "--lr-decay-factor",
        type=float,
        default=0.5,
        dest="lr_decay_factor",
        help=(
            "Multiplicative LR reduction factor for dynamic/plateau schedulers "
            "and rollback safeguard (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--stop-below-min-lr",
        action="store_true",
        dest="stop_below_min_lr",
        help=(
            "Attach MinLRKillSwitch so training stops cleanly once LR drops "
            "strictly below --min_lr."
        ),
    )
    parser.add_argument(
        "--safeguard-mode",
        type=str,
        default="none",
        choices=list(SAFEGUARD_MODE_CHOICES),
        dest="safeguard_mode",
        help=(
            "Opt-in anti-explosion RollbackWeightSafeguard preset: "
            "'none' (disabled, default), 'val_and_train', 'val_only', "
            "or 'divergence_only'."
        ),
    )
    parser.add_argument(
        "--safeguard-val-median-factor",
        type=float,
        default=2.0,
        dest="safeguard_val_median_factor",
        help="Validation spike multiplier vs trailing healthy median (default: 2.0).",
    )
    parser.add_argument(
        "--safeguard-val-best-factor",
        type=float,
        default=2.5,
        dest="safeguard_val_best_factor",
        help="Validation spike multiplier vs historical best loss (default: 2.5).",
    )
    parser.add_argument(
        "--safeguard-train-median-factor",
        type=float,
        default=1.5,
        dest="safeguard_train_median_factor",
        help="Training spike multiplier vs trailing healthy median (default: 1.5).",
    )
    parser.add_argument(
        "--safeguard-max-rollbacks",
        type=int,
        default=5,
        dest="safeguard_max_rollbacks",
        help="Maximum rollbacks permitted before aborting training (default: 5).",
    )
    parser.add_argument(
        "--safeguard-restore-source",
        type=str,
        default="best",
        choices=list(SAFEGUARD_RESTORE_CHOICES),
        dest="safeguard_restore_source",
        help="Checkpoint source restored on rollback: 'best' or 'latest' (default: 'best').",
    )
    add_budget_args(parser)
    add_accumulation_args(parser)
    add_precision_args(parser)


def build_kill_switch_from_args(args: argparse.Namespace) -> Optional[KillSwitch]:
    """Build single or composite ``KillSwitch`` from parsed CLI arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from a training runner script.

    Returns
    -------
    Optional[KillSwitch]
        Configured kill switch instance, or ``None`` if no stopping guards were requested.
    """
    validate_budget_config(args)

    from src.training import (
        CompositeKillSwitch,
        ConvergenceRateKillSwitch,
        EarlyStoppingKillSwitch,
        FLOPsKillSwitch,
        MinLRKillSwitch,
        StepKillSwitch,
        WallClockKillSwitch,
    )

    switches: List[KillSwitch] = []
    if getattr(args, "early_stopping_patience", None) is not None:
        switches.append(
            EarlyStoppingKillSwitch(
                patience=args.early_stopping_patience,
                min_delta=getattr(args, "early_stopping_min_delta", 1e-4),
                min_epochs=getattr(args, "stopping_min_epochs", 0),
            )
        )
    elif getattr(args, "convergence_window", None) is not None:
        switches.append(
            ConvergenceRateKillSwitch(
                window_size=args.convergence_window,
                min_rate=getattr(args, "convergence_min_rate", 0.002),
                patience=getattr(args, "convergence_patience", 3),
                min_epochs=getattr(args, "stopping_min_epochs", 0),
            )
        )

    if getattr(args, "stop_below_min_lr", False):
        switches.append(MinLRKillSwitch(min_lr=getattr(args, "min_lr", 1e-6)))

    wall_clock_hours = getattr(args, "wall_clock_hours", None)
    if wall_clock_hours is not None:
        switches.append(
            WallClockKillSwitch(max_train_seconds=float(wall_clock_hours) * 3600.0)
        )

    max_flops = getattr(args, "max_flops", None)
    if max_flops is not None:
        flops_per_step = float(getattr(args, "flops_per_step", 0.0) or 0.0)
        switches.append(
            FLOPsKillSwitch(
                max_flops=float(max_flops),
                flops_per_step=flops_per_step,
            )
        )

    max_steps = getattr(args, "max_steps", None)
    if max_steps is not None:
        switches.append(StepKillSwitch(max_steps=int(max_steps)))

    if not switches:
        return None
    if len(switches) == 1:
        return switches[0]
    return CompositeKillSwitch(switches)


def build_optimizer_budget_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """Extract validated compute-budget keyword arguments for ``OptimizerFactory.create``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from a training runner script.

    Returns
    -------
    Dict[str, Any]
        Keyword arguments dictionary containing ``warmup_budget_ratio``.
    """
    validate_budget_config(args)
    return {
        "warmup_budget_ratio": _get_field(args, "warmup_budget_ratio", None),
    }


def build_engine_budget_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """Extract validated compute-timing and FLOPs keyword arguments for ``TrainingEngine``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from a training runner script.

    Returns
    -------
    Dict[str, Any]
        Keyword arguments dictionary containing ``sync_cuda_timing`` and
        ``flops_per_step``.
    """
    validate_budget_config(args)
    raw_flops = _get_field(args, "flops_per_step", 0.0)
    return {
        "sync_cuda_timing": bool(_get_field(args, "sync_cuda_timing", False)),
        "flops_per_step": float(raw_flops) if raw_flops is not None else 0.0,
    }


def build_engine_accumulation_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """Extract validated gradient accumulation keyword arguments for ``TrainingEngine``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from a training runner script.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing ``gradient_accumulation_steps``.
    """
    validate_accumulation_config(args)
    raw_accum = _get_field(args, "gradient_accumulation_steps", 1)
    return {
        "gradient_accumulation_steps": int(raw_accum) if raw_accum is not None else 1,
    }


def build_dynamic_trigger_from_args(
    args: argparse.Namespace,
) -> Optional[LRReductionTrigger]:
    """Construct ``PowerLawGainTrigger`` when a dynamic scheduler is requested.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from a training runner script.

    Returns
    -------
    Optional[LRReductionTrigger]
        Configured ``PowerLawGainTrigger`` if ``args.scheduler`` is
        ``'warmup_dynamic'`` or ``'dynamic'``, otherwise ``None``.
    """
    if getattr(args, "scheduler", None) not in ("warmup_dynamic", "dynamic"):
        return None

    from src.training import PowerLawGainTrigger

    raw_max_window = getattr(args, "powerlaw_max_window", 45)
    max_window: Optional[int] = (
        None if raw_max_window is None or int(raw_max_window) <= 0 else int(raw_max_window)
    )
    return PowerLawGainTrigger(
        horizon=int(getattr(args, "powerlaw_horizon", 20)),
        min_gain_pct=float(getattr(args, "powerlaw_min_gain", 5.0)),
        consecutive=int(getattr(args, "powerlaw_consecutive", 3)),
        min_shelf_epochs=int(getattr(args, "powerlaw_min_shelf", 15)),
        post_drop_skip=int(getattr(args, "powerlaw_skip", 2)),
        max_window=max_window,
    )


def build_safeguard_from_args(
    args: argparse.Namespace,
    total_epochs: Optional[int] = None,
) -> Optional[RollbackWeightSafeguard]:
    """Construct an opt-in ``RollbackWeightSafeguard`` from CLI preset flags.

    Returns ``None`` when ``--safeguard-mode`` is ``'none'`` (the default),
    enforcing strict opt-in Dependency Injection.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from a training runner script.
    total_epochs : Optional[int], default=None
        Optional epoch budget used to derive default warmup protection when
        ``--warmup-epochs`` is omitted.

    Returns
    -------
    Optional[RollbackWeightSafeguard]
        Configured safeguard coordinator, or ``None`` if disabled.
    """
    mode = getattr(args, "safeguard_mode", "none")
    if mode in (None, "none"):
        return None

    from src.training import (
        CompositeSafeguardPolicy,
        NumericalDivergencePolicy,
        RollbackWeightSafeguard,
        SafeguardPolicy,
        TrainSpikeSafeguardPolicy,
        ValSpikeSafeguardPolicy,
    )

    warmup_epochs_arg = getattr(args, "warmup_epochs", None)
    warmup_budget_ratio_arg = getattr(args, "warmup_budget_ratio", None)
    has_compute_budget = (
        getattr(args, "wall_clock_hours", None) is not None
        or getattr(args, "max_flops", None) is not None
        or getattr(args, "max_steps", None) is not None
    )
    scheduler_name = getattr(args, "scheduler", None)
    if warmup_epochs_arg is not None:
        warmup_protect = max(0, int(warmup_epochs_arg))
    elif has_compute_budget:
        warmup_protect = max(0, int(getattr(args, "stopping_min_epochs", 0)))
    elif scheduler_name in ("warmup_dynamic", "warmup_cosine"):
        eff_epochs = int(total_epochs if total_epochs is not None else args.epochs)
        if warmup_budget_ratio_arg is not None:
            warmup_protect = max(1, int(round(eff_epochs * float(warmup_budget_ratio_arg))))
        else:
            warmup_protect = max(1, int(eff_epochs * 0.1))
    else:
        warmup_protect = 0

    div_policy = NumericalDivergencePolicy()
    policy: SafeguardPolicy
    if mode == "divergence_only":
        policy = div_policy
    elif mode == "val_only":
        val_policy = ValSpikeSafeguardPolicy(
            median_window=5,
            median_factor=float(getattr(args, "safeguard_val_median_factor", 2.0)),
            best_factor=float(getattr(args, "safeguard_val_best_factor", 2.5)),
            min_epochs=warmup_protect,
        )
        policy = CompositeSafeguardPolicy([div_policy, val_policy], mode="or")
    elif mode == "val_and_train":
        val_policy = ValSpikeSafeguardPolicy(
            median_window=5,
            median_factor=float(getattr(args, "safeguard_val_median_factor", 2.0)),
            best_factor=float(getattr(args, "safeguard_val_best_factor", 2.5)),
            min_epochs=warmup_protect,
        )
        train_policy = TrainSpikeSafeguardPolicy(
            median_window=5,
            median_factor=float(getattr(args, "safeguard_train_median_factor", 1.5)),
            min_epochs=warmup_protect,
        )
        policy = CompositeSafeguardPolicy(
            [
                div_policy,
                CompositeSafeguardPolicy([val_policy, train_policy], mode="and"),
            ],
            mode="or",
        )
    else:
        raise ValueError(
            f"Unsupported safeguard_mode '{mode}'. Expected one of {SAFEGUARD_MODE_CHOICES}."
        )

    min_train_seconds = 0.0
    wall_clock_hours_arg = getattr(args, "wall_clock_hours", None)
    if (
        wall_clock_hours_arg is not None
        and warmup_budget_ratio_arg is not None
        and warmup_epochs_arg is None
    ):
        min_train_seconds = (
            float(wall_clock_hours_arg) * 3600.0 * float(warmup_budget_ratio_arg)
        )

    min_steps = 0
    max_steps_arg = getattr(args, "max_steps", None)
    if (
        max_steps_arg is not None
        and warmup_budget_ratio_arg is not None
        and warmup_epochs_arg is None
    ):
        min_steps = max(
            1,
            int(round(int(max_steps_arg) * float(warmup_budget_ratio_arg))),
        )

    return RollbackWeightSafeguard(
        policy=policy,
        lr_decay_factor=float(getattr(args, "lr_decay_factor", 0.5)),
        max_rollbacks=int(getattr(args, "safeguard_max_rollbacks", 5)),
        min_lr=float(getattr(args, "min_lr", 1e-6)),
        restore_source=getattr(args, "safeguard_restore_source", "best"),
        stop_on_min_lr=bool(getattr(args, "stop_below_min_lr", False)),
        min_train_seconds=min_train_seconds,
        min_steps=min_steps,
    )


def restore_safeguard_state(
    safeguard: Optional[RollbackWeightSafeguard],
    loaded_payload: Dict[str, Any],
) -> None:
    """Restore persisted safeguard state from a checkpoint payload if present.

    Parameters
    ----------
    safeguard : Optional[RollbackWeightSafeguard]
        Active safeguard coordinator (or ``None`` if disabled).
    loaded_payload : Dict[str, Any]
        Checkpoint dictionary returned by ``checkpointer.load_checkpoint``.
    """
    if safeguard is None:
        return
    saved_state = loaded_payload.get("safeguard_state_dict")
    if isinstance(saved_state, dict):
        safeguard.load_state_dict(saved_state)


def restore_compute_telemetry(
    engine: Any,
    loaded_payload: Optional[Dict[str, Any]],
) -> None:
    """Restore persisted pure-training compute counters onto ``TrainingEngine``.

    Parameters
    ----------
    engine : Any
        ``TrainingEngine`` instance exposing ``load_compute_telemetry``.
    loaded_payload : Optional[Dict[str, Any]]
        Checkpoint dictionary returned by ``checkpointer.load_checkpoint``, or
        ``None`` for fresh runs.
    """
    if engine is None or not isinstance(loaded_payload, dict):
        return
    if hasattr(engine, "load_compute_telemetry"):
        engine.load_compute_telemetry(loaded_payload)


def _get_field(source: Any, key: str, default: Any = None) -> Any:
    """Read an attribute from an argparse.Namespace or key from a dict."""
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def format_budget_audit_lines(source: Any) -> List[str]:
    """Format compute-budget and pure-training telemetry settings for ``parametros.txt``.

    Only emits lines when budget or parallel telemetry parameters are active so
    legacy epoch-based run audits remain unchanged.

    Parameters
    ----------
    source : Any
        Either an ``argparse.Namespace`` or a run configuration ``dict``.

    Returns
    -------
    List[str]
        Formatted audit lines ready to append to ``parametros.txt``.
    """
    lines: List[str] = []
    wall_clock_hours = _get_field(source, "wall_clock_hours", None)
    max_flops = _get_field(source, "max_flops", None)
    max_steps = _get_field(source, "max_steps", None)
    warmup_budget_ratio = _get_field(source, "warmup_budget_ratio", None)
    sync_cuda_timing = bool(_get_field(source, "sync_cuda_timing", False))
    raw_flops_per_step = _get_field(source, "flops_per_step", 0.0)
    flops_per_step = float(raw_flops_per_step) if raw_flops_per_step is not None else 0.0

    if wall_clock_hours is not None:
        lines.append(f"  wall_clock_hours:             {wall_clock_hours}")
    if max_flops is not None:
        lines.append(f"  max_flops:                    {max_flops}")
    if max_steps is not None:
        lines.append(f"  max_steps:                    {max_steps}")
    if warmup_budget_ratio is not None:
        lines.append(f"  warmup_budget_ratio:          {warmup_budget_ratio}")
    if sync_cuda_timing or wall_clock_hours is not None:
        lines.append(f"  sync_cuda_timing:             {sync_cuda_timing}")
    if flops_per_step > 0.0 or max_flops is not None:
        lines.append(f"  flops_per_step:               {flops_per_step}")
    return lines


def format_dynamic_and_safeguard_audit_lines(source: Any) -> List[str]:
    """Format dynamic scheduler and safeguard settings for ``parametros.txt``.

    Parameters
    ----------
    source : Any
        Either an ``argparse.Namespace`` or a run configuration ``dict``.

    Returns
    -------
    List[str]
        Formatted audit lines ready to append to ``parametros.txt``.
    """
    lines: List[str] = []
    scheduler = _get_field(source, "scheduler", None)
    warmup_epochs = _get_field(source, "warmup_epochs", None)
    if warmup_epochs is not None or scheduler in ("warmup_dynamic", "dynamic"):
        lines.append(f"  warmup_epochs:                {warmup_epochs}")
    if scheduler in ("warmup_dynamic", "dynamic"):
        lines.extend(
            [
                f"  powerlaw_horizon:             {_get_field(source, 'powerlaw_horizon', 20)}",
                f"  powerlaw_min_gain:            {_get_field(source, 'powerlaw_min_gain', 5.0)}",
                f"  powerlaw_consecutive:         {_get_field(source, 'powerlaw_consecutive', 3)}",
                f"  powerlaw_min_shelf:           {_get_field(source, 'powerlaw_min_shelf', 15)}",
                f"  powerlaw_max_window:          {_get_field(source, 'powerlaw_max_window', 45)}",
                f"  powerlaw_skip:                {_get_field(source, 'powerlaw_skip', 2)}",
            ]
        )
    lr_decay_factor = _get_field(source, "lr_decay_factor", None)
    if lr_decay_factor is not None and (
        scheduler in ("warmup_dynamic", "dynamic", "plateau")
        or _get_field(source, "safeguard_mode", "none") not in (None, "none")
    ):
        lines.append(f"  lr_decay_factor:              {lr_decay_factor}")

    stop_below_min_lr = bool(_get_field(source, "stop_below_min_lr", False))
    if stop_below_min_lr:
        lines.append(f"  stop_below_min_lr:            {stop_below_min_lr}")

    lines.extend(format_budget_audit_lines(source))
    lines.extend(format_accumulation_audit_lines(source))
    lines.extend(format_precision_audit_lines(source))

    safeguard_mode = _get_field(source, "safeguard_mode", "none") or "none"
    lines.append(f"  safeguard_mode:               {safeguard_mode}")
    if safeguard_mode != "none":
        lines.extend(
            [
                f"  safeguard_val_median_factor:  {_get_field(source, 'safeguard_val_median_factor', 2.0)}",
                f"  safeguard_val_best_factor:    {_get_field(source, 'safeguard_val_best_factor', 2.5)}",
                f"  safeguard_train_median_factor:{_get_field(source, 'safeguard_train_median_factor', 1.5)}",
                f"  safeguard_max_rollbacks:      {_get_field(source, 'safeguard_max_rollbacks', 5)}",
                f"  safeguard_restore_source:     {_get_field(source, 'safeguard_restore_source', 'best')}",
            ]
        )
    return lines


def format_accumulation_audit_lines(source: Any) -> List[str]:
    """Format gradient accumulation and ``drop_last`` settings for ``parametros.txt``.

    Only emits lines when ``gradient_accumulation_steps > 1`` or ``drop_last``
    is True so legacy default run audits remain unchanged.

    Parameters
    ----------
    source : Any
        Either an ``argparse.Namespace`` or a run configuration ``dict``.

    Returns
    -------
    List[str]
        Formatted audit lines ready to append to ``parametros.txt``.
    """
    lines: List[str] = []
    raw_accum = _get_field(source, "gradient_accumulation_steps", 1)
    grad_accum = int(raw_accum) if raw_accum is not None else 1
    drop_last = bool(_get_field(source, "drop_last", False))
    if grad_accum > 1 or drop_last:
        lines.append(f"  gradient_accumulation_steps:  {grad_accum}")
        batch_size = _get_field(source, "batch_size", None)
        if batch_size is not None and not isinstance(batch_size, bool):
            lines.append(f"  effective_batch_size:         {int(batch_size) * grad_accum}")
        lines.append(f"  drop_last:                    {drop_last}")
    return lines


def format_precision_audit_lines(source: Any) -> List[str]:
    """Format ``float32_matmul_precision`` setting for ``parametros.txt``."""
    mode = _get_field(source, "float32_matmul_precision", None)
    if mode is None:
        return []
    return [f"  float32_matmul_precision:     {mode}"]


def validate_precision_config(source: Any) -> None:
    """Validate ``float32_matmul_precision`` policy if provided.

    Parameters
    ----------
    source : Any
        Configuration mapping or CLI argument namespace.

    Raises
    ------
    ValueError
        If ``float32_matmul_precision`` is not one of
        ``('highest', 'high', 'medium')``.
    """
    mode = _get_field(source, "float32_matmul_precision", None)
    if mode is not None and str(mode) not in FLOAT32_MATMUL_PRECISION_CHOICES:
        raise ValueError(
            f"Unsupported float32_matmul_precision '{mode}'. "
            f"Expected one of {FLOAT32_MATMUL_PRECISION_CHOICES}."
        )


def apply_float32_matmul_precision(source: Any) -> str:
    """Apply ``torch.set_float32_matmul_precision`` from CLI args or config dict.

    Parameters
    ----------
    source : Any
        Parsed ``argparse.Namespace`` or configuration mapping.

    Returns
    -------
    str
        Applied precision policy string (defaults to ``'high'`` when unset).
    """
    validate_precision_config(source)
    raw_mode = _get_field(source, "float32_matmul_precision", None)
    mode = "high" if raw_mode is None else str(raw_mode)
    import torch

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(mode)
    return mode


def validate_accumulation_config(source: Any) -> None:
    """Validate ``gradient_accumulation_steps`` and ``drop_last`` settings.

    Accepts either a sweep configuration ``dict`` or a parsed
    ``argparse.Namespace``.

    Parameters
    ----------
    source : Any
        Configuration mapping or CLI argument namespace.

    Raises
    ------
    ValueError
        If ``gradient_accumulation_steps`` is not an integer >= 1 or if
        ``drop_last`` is not a boolean.
    """
    grad_accum = _get_field(source, "gradient_accumulation_steps", None)
    if grad_accum is not None:
        if (
            isinstance(grad_accum, bool)
            or not isinstance(grad_accum, int)
            or grad_accum < 1
        ):
            raise ValueError(
                "gradient_accumulation_steps must be an integer >= 1, "
                f"got {grad_accum!r}."
            )

    drop_last = _get_field(source, "drop_last", None)
    if drop_last is not None and not isinstance(drop_last, bool):
        raise ValueError(f"drop_last must be a boolean, got {drop_last!r}.")


def validate_budget_config(source: Any) -> None:
    """Validate compute-budget scheduling, stopping, and telemetry parameters.

    Accepts either a sweep configuration ``dict`` or a parsed
    ``argparse.Namespace``.

    Parameters
    ----------
    source : Any
        Configuration mapping or CLI argument namespace.

    Raises
    ------
    ValueError
        If any budget parameter is out of bounds or mutually inconsistent.
    """
    wall_clock_hours = _get_field(source, "wall_clock_hours", None)
    max_flops = _get_field(source, "max_flops", None)
    max_steps = _get_field(source, "max_steps", None)
    warmup_budget_ratio = _get_field(source, "warmup_budget_ratio", None)
    warmup_epochs = _get_field(source, "warmup_epochs", None)
    sync_cuda_timing = _get_field(source, "sync_cuda_timing", None)
    flops_per_step = _get_field(source, "flops_per_step", None)

    active_budgets = sum(
        val is not None for val in (wall_clock_hours, max_flops, max_steps)
    )
    if active_budgets > 1:
        raise ValueError(
            "Mutually exclusive compute stopping budgets: configure at most one "
            "of 'wall_clock_hours', 'max_flops', or 'max_steps'."
        )

    if wall_clock_hours is not None:
        if isinstance(wall_clock_hours, bool):
            raise ValueError(
                f"wall_clock_hours must be a positive number, got {wall_clock_hours!r}."
            )
        wc_val = float(wall_clock_hours)
        if not math.isfinite(wc_val) or wc_val <= 0.0:
            raise ValueError(
                f"wall_clock_hours must be finite and > 0.0, got {wall_clock_hours}."
            )

    if max_flops is not None:
        if isinstance(max_flops, bool):
            raise ValueError(
                f"max_flops must be a positive number, got {max_flops!r}."
            )
        mf_val = float(max_flops)
        if not math.isfinite(mf_val) or mf_val <= 0.0:
            raise ValueError(
                f"max_flops must be finite and > 0.0, got {max_flops}."
            )

    if max_steps is not None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(
                f"max_steps must be an integer >= 1, got {max_steps!r}."
            )

    if warmup_budget_ratio is not None:
        if isinstance(warmup_budget_ratio, bool):
            raise ValueError(
                f"warmup_budget_ratio must be a float in (0, 1), got {warmup_budget_ratio!r}."
            )
        ratio_val = float(warmup_budget_ratio)
        if not math.isfinite(ratio_val) or not 0.0 < ratio_val < 1.0:
            raise ValueError(
                f"warmup_budget_ratio must be finite and in (0, 1), got {warmup_budget_ratio}."
            )

    if warmup_epochs is not None and warmup_budget_ratio is not None:
        raise ValueError(
            "Mutually exclusive warmup settings: configure either "
            "'warmup_epochs' OR 'warmup_budget_ratio', not both."
        )

    eff_flops_per_step = 0.0
    if flops_per_step is not None:
        if isinstance(flops_per_step, bool):
            raise ValueError(
                f"flops_per_step must be a non-negative number, got {flops_per_step!r}."
            )
        eff_flops_per_step = float(flops_per_step)
        if not math.isfinite(eff_flops_per_step) or eff_flops_per_step < 0.0:
            raise ValueError(
                f"flops_per_step must be finite and >= 0.0, got {flops_per_step}."
            )

    if max_flops is not None and eff_flops_per_step <= 0.0:
        raise ValueError(
            "max_flops requires flops_per_step > 0.0 so cumulative FLOPs advance per step."
        )

    if sync_cuda_timing is not None and not isinstance(sync_cuda_timing, bool):
        raise ValueError(
            f"sync_cuda_timing must be a boolean, got {sync_cuda_timing!r}."
        )

    validate_accumulation_config(source)
    validate_precision_config(source)


def validate_dynamic_and_safeguard_config(run_config: Dict[str, Any]) -> None:
    """Validate optional dynamic scheduler and safeguard parameters in a sweep config.

    Parameters
    ----------
    run_config : Dict[str, Any]
        Single-run configuration dictionary from a parametric study runner.

    Raises
    ------
    ValueError
        If any dynamic scheduler or safeguard hyperparameter is out of bounds.
    """
    scheduler = run_config.get("scheduler")
    if scheduler is not None and scheduler not in SCHEDULER_CHOICES:
        raise ValueError(
            f"Unsupported scheduler '{scheduler}'. Expected one of {SCHEDULER_CHOICES}."
        )

    warmup_epochs = run_config.get("warmup_epochs")
    if warmup_epochs is not None and int(warmup_epochs) < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}.")

    horizon = run_config.get("powerlaw_horizon")
    if horizon is not None and int(horizon) < 1:
        raise ValueError(f"powerlaw_horizon must be >= 1, got {horizon}.")

    min_gain = run_config.get("powerlaw_min_gain")
    if min_gain is not None and float(min_gain) < 0.0:
        raise ValueError(f"powerlaw_min_gain must be >= 0.0, got {min_gain}.")

    consecutive = run_config.get("powerlaw_consecutive")
    if consecutive is not None and int(consecutive) < 1:
        raise ValueError(f"powerlaw_consecutive must be >= 1, got {consecutive}.")

    min_shelf = run_config.get("powerlaw_min_shelf")
    if min_shelf is not None and int(min_shelf) < 4:
        raise ValueError(f"powerlaw_min_shelf must be >= 4, got {min_shelf}.")

    max_window = run_config.get("powerlaw_max_window")
    eff_min_shelf = int(min_shelf) if min_shelf is not None else 15
    if max_window is not None and int(max_window) > 0 and int(max_window) < eff_min_shelf:
        raise ValueError(
            f"powerlaw_max_window ({max_window}) must be >= powerlaw_min_shelf "
            f"({eff_min_shelf}) or <= 0 to disable."
        )

    skip = run_config.get("powerlaw_skip")
    if skip is not None and int(skip) < 0:
        raise ValueError(f"powerlaw_skip must be >= 0, got {skip}.")

    lr_decay_factor = run_config.get("lr_decay_factor")
    if lr_decay_factor is not None and not 0.0 < float(lr_decay_factor) < 1.0:
        raise ValueError(f"lr_decay_factor must be in (0, 1), got {lr_decay_factor}.")

    safeguard_mode = run_config.get("safeguard_mode")
    if safeguard_mode is not None and safeguard_mode not in SAFEGUARD_MODE_CHOICES:
        raise ValueError(
            f"Unsupported safeguard_mode '{safeguard_mode}'. "
            f"Expected one of {SAFEGUARD_MODE_CHOICES}."
        )

    for key in (
        "safeguard_val_median_factor",
        "safeguard_val_best_factor",
        "safeguard_train_median_factor",
    ):
        val = run_config.get(key)
        if val is not None and float(val) <= 1.0:
            raise ValueError(f"{key} must be > 1.0, got {val}.")

    max_rollbacks = run_config.get("safeguard_max_rollbacks")
    if max_rollbacks is not None and int(max_rollbacks) < 0:
        raise ValueError(f"safeguard_max_rollbacks must be >= 0, got {max_rollbacks}.")

    restore_source = run_config.get("safeguard_restore_source")
    if restore_source is not None and restore_source not in SAFEGUARD_RESTORE_CHOICES:
        raise ValueError(
            f"Unsupported safeguard_restore_source '{restore_source}'. "
            f"Expected one of {SAFEGUARD_RESTORE_CHOICES}."
        )

    validate_budget_config(run_config)


def append_budget_cli_args(
    cmd: List[str],
    run_config: Dict[str, Any],
) -> None:
    """Append configured compute-budget CLI flags to a subprocess command list.

    Only emits flags explicitly present (and enabled/non-zero where applicable)
    in ``run_config`` so legacy sweep configs produce identical commands.

    Parameters
    ----------
    cmd : List[str]
        Mutable CLI command token list to extend in-place.
    run_config : Dict[str, Any]
        Single-run configuration dictionary from a parametric study runner.
    """
    for key, flag in (
        ("wall_clock_hours", "--wall-clock-hours"),
        ("max_flops", "--max-flops"),
        ("max_steps", "--max-steps"),
        ("warmup_budget_ratio", "--warmup-budget-ratio"),
    ):
        if run_config.get(key) is not None:
            cmd.extend([flag, str(run_config[key])])

    flops_per_step = run_config.get("flops_per_step")
    if flops_per_step is not None and float(flops_per_step) > 0.0:
        cmd.extend(["--flops-per-step", str(flops_per_step)])

    if run_config.get("sync_cuda_timing", False):
        cmd.append("--sync-cuda-timing")


def append_precision_cli_args(
    cmd: List[str],
    run_config: Dict[str, Any],
) -> None:
    """Append ``--float32-matmul-precision`` when explicitly set in ``run_config``."""
    mode = run_config.get("float32_matmul_precision")
    if mode is not None:
        cmd.extend(["--float32-matmul-precision", str(mode)])


def append_accumulation_cli_args(
    cmd: List[str],
    run_config: Dict[str, Any],
) -> None:
    """Append configured gradient accumulation and ``drop_last`` CLI flags.

    Only emits flags when ``gradient_accumulation_steps > 1`` or ``drop_last``
    is enabled so legacy sweep configs produce identical commands.

    Parameters
    ----------
    cmd : List[str]
        Mutable CLI command token list to extend in-place.
    run_config : Dict[str, Any]
        Single-run configuration dictionary from a parametric study runner.
    """
    grad_accum = run_config.get("gradient_accumulation_steps")
    if grad_accum is not None and int(grad_accum) > 1:
        cmd.extend(["--gradient-accumulation-steps", str(int(grad_accum))])

    if run_config.get("drop_last", False):
        cmd.append("--drop-last")


def append_dynamic_and_safeguard_cli_args(
    cmd: List[str],
    run_config: Dict[str, Any],
) -> None:
    """Append configured dynamic scheduler and safeguard flags to a CLI command list.

    Only emits flags whose keys are explicitly present (and non-None/enabled) in
    ``run_config``, preserving backward compatibility with legacy sweep configs.

    Parameters
    ----------
    cmd : List[str]
        Mutable CLI command token list to extend in-place.
    run_config : Dict[str, Any]
        Single-run configuration dictionary from a parametric study runner.
    """
    value_flag_map: Tuple[Tuple[str, str], ...] = (
        ("warmup_epochs", "--warmup-epochs"),
        ("powerlaw_horizon", "--powerlaw-horizon"),
        ("powerlaw_min_gain", "--powerlaw-min-gain"),
        ("powerlaw_consecutive", "--powerlaw-consecutive"),
        ("powerlaw_min_shelf", "--powerlaw-min-shelf"),
        ("powerlaw_max_window", "--powerlaw-max-window"),
        ("powerlaw_skip", "--powerlaw-skip"),
        ("lr_decay_factor", "--lr-decay-factor"),
    )
    for key, flag in value_flag_map:
        if run_config.get(key) is not None:
            cmd.extend([flag, str(run_config[key])])

    if run_config.get("stop_below_min_lr", False):
        cmd.append("--stop-below-min-lr")

    append_budget_cli_args(cmd, run_config)
    append_accumulation_cli_args(cmd, run_config)
    append_precision_cli_args(cmd, run_config)

    safeguard_mode = run_config.get("safeguard_mode")
    if safeguard_mode is not None and safeguard_mode != "none":
        cmd.extend(["--safeguard-mode", str(safeguard_mode)])
        safeguard_value_flags: Tuple[Tuple[str, str], ...] = (
            ("safeguard_val_median_factor", "--safeguard-val-median-factor"),
            ("safeguard_val_best_factor", "--safeguard-val-best-factor"),
            ("safeguard_train_median_factor", "--safeguard-train-median-factor"),
            ("safeguard_max_rollbacks", "--safeguard-max-rollbacks"),
            ("safeguard_restore_source", "--safeguard-restore-source"),
        )
        for key, flag in safeguard_value_flags:
            if run_config.get(key) is not None:
                cmd.extend([flag, str(run_config[key])])

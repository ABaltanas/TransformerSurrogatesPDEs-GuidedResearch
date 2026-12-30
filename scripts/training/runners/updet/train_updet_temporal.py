"""Training script for the time-conditioned uPDEt-KNN surrogate model on ds_plasticity_temporal.

Mirrors scripts/training/runners/smart/train_smart_temporal.py while adopting uPDEt-KNN configuration and
precision handling from scripts/training/runners/updet/train_updet_final_step.py:
- PlasticityPartitionDataset caches .npz arrays once in memory (avoiding repeated
  lazy decompression on large temporal archives)
- DieDatasetSurfVolBatchLoader for geometry, surface/volume partitioning, and time
  parameter conditioning
- UPDEtModelWrapper housing external/updet/updet.py (PointCloudModel) with cond_dim=1
- UPDEtChannelRelL2LossEngine for uPDEt's native channel-averaged relative L2 loss
- OptimizerFactory managing AdamW / Lion, LR scheduling, and optional KillSwitch
- TorchCheckpointHandler for atomic disk persistence, resume, and fine-tuning
- CliProgressMonitor and JsonMetricsLogger for real-time progress and telemetry
- TrainingTelemetryAnalyzer for post-training telemetry analysis and KPI curves
"""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.training.runners.cli_helpers import (
    SCHEDULER_CHOICES,
    add_dynamic_scheduler_and_safeguard_args,
    apply_float32_matmul_precision,
    build_dynamic_trigger_from_args,
    build_engine_accumulation_kwargs,
    build_engine_budget_kwargs,
    build_kill_switch_from_args,
    build_optimizer_budget_kwargs,
    build_safeguard_from_args,
    format_dynamic_and_safeguard_audit_lines,
    restore_compute_telemetry,
    restore_safeguard_state,
    validate_budget_config,
)
from src.training import (
    CliProgressMonitor,
    CompositeTelemetryLogger,
    DieDatasetSurfVolBatchLoader,
    JsonMetricsLogger,
    OptimizerFactory,
    TorchCheckpointHandler,
    TrainingEngine,
    UPDEtChannelRelL2LossEngine,
    UPDEtModelWrapper,
)


class PlasticityPartitionDataset(Dataset):
    """PyTorch Dataset loading simulation samples from a preprocessed .npz archive.

    Extracts all required arrays once during initialization so indexing never
    triggers repeated zip decompression on large temporal datasets.

    Parameters
    ----------
    npz_path : Path
        Path to train.npz, val.npz, or test.npz.
    """

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"Partition archive not found at: {self.npz_path}")

        with np.load(self.npz_path) as data:
            self.die_boundary: np.ndarray = data["die_boundary"]
            self.coords_initial: np.ndarray = data["coords_initial"]
            self.displacements: np.ndarray = data["displacements"]
            self.time_params: Optional[np.ndarray] = (
                data["time_params"] if "time_params" in data else None
            )
        self.num_samples: int = self.die_boundary.shape[0]

    def __len__(self) -> int:
        """Return the number of simulation samples in this partition."""
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        """Retrieve a single simulation sample dictionary.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary containing 'die_boundary', 'coords_initial', 'displacements',
            and optional 'time_params'.
        """
        item: Dict[str, np.ndarray] = {
            "die_boundary": self.die_boundary[idx],
            "coords_initial": self.coords_initial[idx],
            "displacements": self.displacements[idx],
        }
        if self.time_params is not None:
            item["time_params"] = self.time_params[idx]
        return item


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for temporal uPDEt-KNN training."""
    parser = argparse.ArgumentParser(
        description="Train time-conditioned uPDEt-KNN surrogate on the 2D plasticity trajectory benchmark."
    )
    # Data paths
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_plasticity_temporal",
        help="Directory containing train.npz, val.npz, and statistical_data.json.",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "updet_temporal_experiment_1",
        help="Parent directory where checkpoints and training logs will be saved.",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "TrainingAnalysis",
        help="Base directory where training analysis and KPI charts will be saved.",
    )
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size per training step.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "lion"],
        help="Optimization algorithm ('adamw' or 'lion').",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate.")
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        help="Minimum learning rate floor for scheduler (e.g. 1e-7).",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Optimizer weight decay.")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=list(SCHEDULER_CHOICES),
        help="LR scheduler strategy.",
    )
    add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=False)
    stopping_group = parser.add_mutually_exclusive_group()
    stopping_group.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        dest="early_stopping_patience",
        help="Optional patience (epochs) for EarlyStoppingKillSwitch (mutually exclusive with --convergence-window).",
    )
    stopping_group.add_argument(
        "--convergence-window",
        type=int,
        default=None,
        dest="convergence_window",
        help="Optional rolling window W (epochs) enabling ConvergenceRateKillSwitch (mutually exclusive with --early-stopping-patience).",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        dest="early_stopping_min_delta",
        help="Minimum validation improvement for EarlyStoppingKillSwitch (default: 1e-4).",
    )
    parser.add_argument(
        "--convergence-min-rate",
        type=float,
        default=0.002,
        dest="convergence_min_rate",
        help="Minimum fractional log-loss decay rate per epoch for ConvergenceRateKillSwitch (default: 0.002 = 0.2%%/epoch).",
    )
    parser.add_argument(
        "--convergence-patience",
        type=int,
        default=3,
        dest="convergence_patience",
        help="Consecutive epochs below convergence-min-rate before stopping (default: 3).",
    )
    parser.add_argument(
        "--stopping-min-epochs",
        type=int,
        default=0,
        dest="stopping_min_epochs",
        help="Minimum completed epochs before any stopping KillSwitch can trigger (warmup protection, default: 0).",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm threshold.",
    )
    # uPDEt-KNN Architecture hyperparameters
    parser.add_argument(
        "--cond_dim",
        type=int,
        default=1,
        help="Global conditioning parameter channels (1 for normalized time t in [0, 1]).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        nargs="+",
        default=[64, 128],
        help="Hidden feature dimensions per hierarchy level (e.g. 64 128).",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        nargs="+",
        default=[2, 2],
        help="Transformer blocks per hierarchy level (e.g. 2 2).",
    )
    parser.add_argument(
        "--num_heads",
        type=int,
        nargs="+",
        default=[4, 8],
        help="Attention heads per hierarchy level (e.g. 4 8).",
    )
    parser.add_argument(
        "--ball_size",
        type=int,
        nargs="+",
        default=[32, 32],
        help="Ball partition sizes per hierarchy level (e.g. 32 32).",
    )
    parser.add_argument(
        "--strides",
        type=int,
        nargs="+",
        default=[4],
        help="Down-pooling strides between hierarchy transitions (e.g. 4).",
    )
    parser.add_argument(
        "--unpool_knn_k",
        type=int,
        default=4,
        help="Number of coarse neighbors used in k-NN cross-attention unpooling.",
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate.")
    parser.add_argument("--mlp_ratio", type=float, default=2.0, help="MLP expansion ratio.")
    parser.add_argument(
        "--activation",
        type=str,
        default="gelu",
        choices=["gelu", "relu", "silu", "leaky_relu"],
        help="Non-linearity name.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=["fp32", "bf16", "fp16"],
        help=(
            "Internal PointCloudModel precision mode (TrainingEngine AMP stays disabled). "
            "Automatically downgraded from bf16 to fp32 on pre-Ampere GPUs or CPU."
        ),
    )
    parser.add_argument(
        "--attention_backend",
        type=str,
        default="auto",
        choices=["auto", "flash", "sdpa"],
        help=(
            "Attention backend for uPDEt blocks ('auto' selects FlashAttention on "
            "Ampere+ SM >= 8.0 with flash_attn, else PyTorch SDPA fallback)."
        ),
    )
    parser.add_argument(
        "--no_rotate",
        action="store_true",
        help="Disable alternating rotated ball-tree partitions on odd layers.",
    )
    parser.add_argument(
        "--pad_2d_to_3d",
        action="store_true",
        help="Append a zero z-coordinate inside UPDEtModelWrapper for 3D-only balltree builds.",
    )
    parser.add_argument(
        "--use_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing inside PointCloudModel blocks.",
    )
    # Resume & Fine-tuning
    parser.add_argument(
        "--pretrained_weights",
        type=Path,
        default=None,
        help="Path to checkpoint from which to initialize model weights for fine-tuning.",
    )
    parser.add_argument(
        "--start_epoch",
        type=int,
        default=None,
        help="Optional explicit starting epoch index (e.g. 31).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest.pt",
        default=None,
        help="Resume training from checkpoint (e.g. latest.pt, checkpoint_epoch_0010.pt).",
    )
    # Execution setup
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device ('cuda' for Ampere+ FlashAttn or pre-Ampere SDPA, or 'cpu').",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    return parser.parse_args()


def write_parametros_txt(
    file_path: Path,
    args: argparse.Namespace,
    summary: Optional[Dict[str, Any]] = None,
    kpis: Optional[Dict[str, Any]] = None,
    duration_s: Optional[float] = None,
    effective_precision: Optional[str] = None,
    resolved_attention_backend: Optional[str] = None,
) -> None:
    """Create or update a detailed parametros.txt audit file for a uPDEt temporal run.

    Parameters
    ----------
    file_path : Path
        Destination path for the parametros.txt file.
    args : argparse.Namespace
        Active CLI arguments configured for this training execution.
    summary : Optional[Dict[str, Any]], default=None
        Execution summary dictionary returned by TrainingEngine.
    kpis : Optional[Dict[str, Any]], default=None
        KPI metrics computed by TrainingTelemetryAnalyzer.
    duration_s : Optional[float], default=None
        Elapsed wall-clock training duration in seconds.
    effective_precision : Optional[str], default=None
        Effective precision resolved by UPDEtModelWrapper (e.g., ``'fp32'`` when
        ``'bf16'`` is downgraded on pre-Ampere GPUs).
    resolved_attention_backend : Optional[str], default=None
        Concrete attention backend resolved by UPDEtModelWrapper (``'flash'``
        or ``'sdpa'``).
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "=" * 80,
        "UPDET-KNN SURROGATE MODEL - TEMPORAL TRAINING CONFIGURATION AUDIT",
        "=" * 80,
        f"Timestamp:             {now_str}",
        "Execution Script:      scripts/training/runners/updet/train_updet_temporal.py",
        f"Data Directory:        {args.data_dir}",
        f"Models Directory:      {args.models_dir}",
        f"Results Directory:     {args.results_dir}",
        "-" * 80,
        "TRAINING & OPTIMIZATION CONFIGURATION:",
        f"  epochs:                       {args.epochs}",
        f"  batch_size:                   {args.batch_size}",
        f"  optimizer:                    {args.optimizer}",
        f"  lr:                           {args.lr}",
        f"  min_lr:                       {args.min_lr}",
        f"  weight_decay:                 {args.weight_decay}",
        f"  scheduler:                    {args.scheduler}",
        "  loss_engine:                  UPDEtChannelRelL2LossEngine",
        *format_dynamic_and_safeguard_audit_lines(args),
        f"  early_stopping_patience:      {args.early_stopping_patience}",
        f"  early_stopping_min_delta:     {getattr(args, 'early_stopping_min_delta', 1e-4)}",
        f"  convergence_window:           {getattr(args, 'convergence_window', None)}",
        f"  convergence_min_rate:         {getattr(args, 'convergence_min_rate', 0.002)}",
        f"  convergence_patience:         {getattr(args, 'convergence_patience', 3)}",
        f"  stopping_min_epochs:          {getattr(args, 'stopping_min_epochs', 0)}",
        f"  max_grad_norm:                {args.max_grad_norm}",
        f"  device:                       {args.device}",
        f"  seed:                         {args.seed}",
    ]
    if args.pretrained_weights is not None:
        lines.append(f"  pretrained_weights:           {args.pretrained_weights}")
    if args.start_epoch is not None:
        lines.append(f"  start_epoch:                  {args.start_epoch}")

    precision_str = effective_precision if effective_precision is not None else args.precision
    attention_mode = getattr(args, "attention_backend", "auto")
    resolved_backend_str = (
        resolved_attention_backend
        if resolved_attention_backend is not None
        else attention_mode
    )

    lines.extend(
        [
            "-" * 80,
            "UPDET-KNN ARCHITECTURE CONFIGURATION:",
            "  spatial_dim:                  2",
            f"  pad_2d_to_3d:                 {args.pad_2d_to_3d}",
            "  in_channels:                  0",
            "  out_channels:                 2",
            "  surface_channels:             2",
            "  volume_channels:              2",
            f"  cond_dim:                     {args.cond_dim}",
            f"  dim:                          {args.dim}",
            f"  num_layers:                   {args.num_layers}",
            f"  num_heads:                    {args.num_heads}",
            f"  ball_size:                    {args.ball_size}",
            f"  strides:                      {args.strides}",
            f"  unpool_knn_k:                 {args.unpool_knn_k}",
            f"  rotate:                       {not args.no_rotate}",
            f"  dropout:                      {args.dropout}",
            f"  mlp_ratio:                    {args.mlp_ratio}",
            f"  activation:                   {args.activation}",
            f"  precision:                    {precision_str}",
            f"  attention_backend:            {attention_mode} (resolved: {resolved_backend_str})",
            f"  use_checkpointing:            {args.use_checkpointing}",
        ]
    )

    if summary is not None or kpis is not None:
        lines.append("-" * 80)
        lines.append("TRAINING OUTCOME & TELEMETRY:")
        if summary and "best_val_loss" in summary:
            lines.append(f"  Best Validation Loss:         {summary['best_val_loss']:.6e}")
        if kpis and "best_epoch" in kpis:
            lines.append(f"  Best Checkpoint Epoch:        {kpis['best_epoch']} / {args.epochs}")
        if kpis and "val_loss_reduction_pct" in kpis:
            lines.append(
                f"  Total Val Loss Reduction:     {kpis['val_loss_reduction_pct']:.1f}%"
            )
        if duration_s is not None:
            lines.append(f"  Elapsed Wall-Clock Time:      {duration_s:.1f} s")
        if summary and "elapsed_train_seconds" in summary:
            lines.append(
                f"  Pure Training Time:           {summary['elapsed_train_seconds']:.1f} s"
            )
        if summary and float(summary.get("cumulative_flops", 0.0)) > 0.0:
            lines.append(
                f"  Cumulative FLOPs:             {summary['cumulative_flops']:.4e}"
            )
        if summary and "best_checkpoint" in summary:
            lines.append(f"  Best Checkpoint Path:         {summary['best_checkpoint']}")
        if summary and "rollback_count" in summary:
            lines.append(f"  rollback_count:               {summary['rollback_count']}")
        if summary and summary.get("early_stopped"):
            lines.append(f"  early_stopped:                True")
            if summary.get("stopped_epoch") is not None:
                lines.append(f"  stopped_epoch:                {summary['stopped_epoch']}")
            if summary.get("stop_reason"):
                lines.append(f"  stop_reason:                  {summary['stop_reason']}")

    lines.append("=" * 80 + "\n")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _validate_runtime_requirements(
    device: torch.device,
    attention_backend: str = "auto",
) -> None:
    """Fail fast before loading multi-GB datasets if required extensions are absent.

    ``balltree`` is always required by ``PointCloudModel.prepare_tree``.
    ``flash_attn`` and Ampere+ SM >= 8.0 ``bf16`` are hard requirements only
    when ``attention_backend == 'flash'``; in ``'auto'`` mode, pre-Ampere GPUs
    (e.g., GTX 1080 Ti SM 6.1) and CPU automatically fall back to PyTorch SDPA
    and ``fp32``.
    """
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was requested, but torch.cuda.is_available() is False "
            f"(received device '{device}')."
        )

    if importlib.util.find_spec("balltree") is None:
        raise ImportError(
            "uPDEt-KNN requires the compiled 'balltree' native extension. "
            "Install it in the active environment before launching training."
        )

    has_ampere_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    has_flash_attn = importlib.util.find_spec("flash_attn") is not None

    if attention_backend == "flash":
        if device.type != "cuda" or not has_ampere_bf16:
            raise RuntimeError(
                "attention_backend='flash' requires a CUDA GPU with native bf16 "
                f"support (Ampere SM >= 8.0); received device '{device}'."
            )
        if not has_flash_attn:
            raise ImportError(
                "attention_backend='flash' requires 'flash_attn', which is not "
                "installed in the active environment."
            )
    elif attention_backend == "auto" and (not has_ampere_bf16 or not has_flash_attn):
        print(
            "[INFO] FlashAttention + Ampere bf16 unavailable on this runtime; "
            "UPDEtModelWrapper will use PyTorch SDPA fallback (fp32 on pre-Ampere/CPU)."
        )


def main() -> None:
    """Execute time-conditioned uPDEt-KNN surrogate model training workflow."""
    args = parse_args()
    validate_budget_config(args)

    # 1. Reproducibility & Fail-Fast Hardware/Dependency Validation
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    matmul_precision = apply_float32_matmul_precision(args)

    device = torch.device(args.device)
    _validate_runtime_requirements(device, attention_backend=args.attention_backend)

    device_desc = (
        f"{device} ({torch.cuda.get_device_name(device)})"
        if device.type == "cuda" and torch.cuda.is_available()
        else str(device)
    )
    print("=" * 80)
    print("UPDET-KNN SURROGATE MODEL TRAINING: 2D PLASTICITY TEMPORAL TRAJECTORY")
    print(f"Target Hardware Device: {device_desc}")
    print(f"Data Directory:         {args.data_dir}")
    print(f"Models Save Directory:  {args.models_dir}")
    print(f"Conditioning Params:    cond_dim={args.cond_dim} (time t in [0, 1])")
    print(f"Epochs:                 {args.epochs} (Batch Size: {args.batch_size})")
    if args.gradient_accumulation_steps > 1 or args.drop_last:
        eff_bs = args.batch_size * args.gradient_accumulation_steps
        print(
            f"Effective Batch Size:   {eff_bs} "
            f"(grad_accum={args.gradient_accumulation_steps}, "
            f"drop_last={args.drop_last})"
        )
    print(
        f"Requested Precision:    {args.precision} | "
        f"Attention Backend: {args.attention_backend} (Engine AMP: False)"
    )
    print(f"FP32 Matmul Precision:  {matmul_precision}")
    print("=" * 80)

    # 2. Ingest Normalization Moments
    stats_path = args.data_dir / "statistical_data.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing statistical_data.json at {stats_path}")
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    # 3. Create Datasets and Bidirectional DataModule-style BatchLoader
    train_dataset = PlasticityPartitionDataset(args.data_dir / "train.npz")
    val_dataset = PlasticityPartitionDataset(args.data_dir / "val.npz")

    batch_loader = DieDatasetSurfVolBatchLoader(
        train_samples=train_dataset,
        val_samples=val_dataset,
        batch_size=args.batch_size,
        stats=stats,
        num_workers=0,
        drop_last=args.drop_last,
    )

    print(
        f"Loaded Train Partition: {len(train_dataset)} instances "
        f"({len(batch_loader.get_train_loader())} batches)"
    )
    print(
        f"Loaded Val Partition:   {len(val_dataset)} instances "
        f"({len(batch_loader.get_val_loader())} batches)"
    )

    # 4. Instantiate UPDEtModelWrapper with cond_dim=1
    strides: Optional[List[int]] = None if len(args.dim) == 1 else list(args.strides)
    updet_config: Dict[str, Any] = {
        "spatial_dim": 2,
        "pad_2d_to_3d": args.pad_2d_to_3d,
        "in_channels": 0,
        "out_channels": 2,
        "surface_channels": 2,
        "volume_channels": 2,
        "cond_dim": args.cond_dim,
        "dim": args.dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "ball_size": args.ball_size,
        "strides": strides,
        "rotate": not args.no_rotate,
        "dropout": args.dropout,
        "activation": args.activation,
        "mlp_ratio": args.mlp_ratio,
        "unpool_knn_k": args.unpool_knn_k,
        "precision": args.precision,
        "attention_backend": args.attention_backend,
        "device": args.device,
        "use_checkpointing": args.use_checkpointing,
    }

    model_wrapper = UPDEtModelWrapper(config=updet_config)
    torch_module = model_wrapper.get_torch_module()
    total_params = sum(p.numel() for p in torch_module.parameters())
    print(
        f"Initialized uPDEt-KNN Model: {total_params:,} parameters "
        f"(cond_dim={args.cond_dim}, precision={model_wrapper.precision}, "
        f"attention_backend={model_wrapper.resolved_attention_backend})"
    )

    # 5. Build Training Components & Handle Fine-Tuning / Resume
    loss_engine = UPDEtChannelRelL2LossEngine()
    scheduler_type = None if args.scheduler == "none" else args.scheduler
    kill_switch = build_kill_switch_from_args(args)
    dynamic_trigger = build_dynamic_trigger_from_args(args)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    write_parametros_txt(
        args.models_dir / "parametros.txt",
        args,
        effective_precision=model_wrapper.precision,
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
    )
    checkpointer = TorchCheckpointHandler(checkpoint_dir=args.models_dir, keep_last_n=3)

    start_epoch = 1
    best_val_loss: Optional[float] = None

    if args.pretrained_weights is not None:
        pretrained_path = Path(args.pretrained_weights)
        if not pretrained_path.is_absolute() and not pretrained_path.exists():
            pretrained_path = PROJECT_ROOT / pretrained_path
        if not pretrained_path.exists():
            raise FileNotFoundError(f"Pretrained weights not found at: {pretrained_path}")

        print(f"\n[FINE-TUNING] Loading model weights from: {pretrained_path}")
        loaded_payload = checkpointer.load_checkpoint(pretrained_path, torch_module)
        ckpt_epoch = loaded_payload.get("epoch", 0)

        if args.start_epoch is not None:
            start_epoch = args.start_epoch
        elif ckpt_epoch > 0:
            start_epoch = ckpt_epoch + 1

        if "metrics" in loaded_payload and "loss_total" in loaded_payload["metrics"]:
            best_val_loss = float(loaded_payload["metrics"]["loss_total"])
        else:
            best_val_loss = checkpointer.get_best_val_loss()

        print(f"[FINE-TUNING] Resuming at Start Epoch: {start_epoch} / {args.epochs}")
        print(f"[FINE-TUNING] Benchmark Best Val Loss: {best_val_loss:.6e}\n")

    scheduler_epochs = (
        max(1, args.epochs - start_epoch + 1) if start_epoch > 1 else args.epochs
    )

    optimizer = OptimizerFactory.create(
        optimizer_type=args.optimizer,
        model_parameters=torch_module.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_type=scheduler_type,
        epochs=scheduler_epochs,
        min_lr=args.min_lr,
        use_amp=False,
        kill_switch=kill_switch,
        warmup_epochs=args.warmup_epochs,
        dynamic_trigger=dynamic_trigger,
        lr_decay_factor=args.lr_decay_factor,
        **build_optimizer_budget_kwargs(args),
    )
    safeguard = build_safeguard_from_args(args, total_epochs=scheduler_epochs)

    resumed_payload: Optional[Dict[str, Any]] = None
    if args.resume is not None:
        ckpt_target = Path(args.resume)
        if not ckpt_target.is_absolute() and not ckpt_target.exists():
            ckpt_target = args.models_dir / ckpt_target
        if not ckpt_target.exists():
            latest_found = checkpointer.get_latest_checkpoint_path()
            if latest_found is not None and latest_found.exists():
                ckpt_target = latest_found
            else:
                raise FileNotFoundError(f"Resume checkpoint not found at: {ckpt_target}")

        print(f"\nResuming training from checkpoint: {ckpt_target}")
        loaded_payload = checkpointer.load_checkpoint(ckpt_target, torch_module)
        resumed_payload = loaded_payload
        resumed_epoch = loaded_payload.get("epoch", 0)
        start_epoch = resumed_epoch + 1

        optimizer.load_state(
            loaded_payload, device=device, step_scheduler_to_epoch=resumed_epoch
        )
        restore_safeguard_state(safeguard, loaded_payload)
        best_val_loss = checkpointer.get_best_val_loss()

        print(f"Resumed at Starting Epoch: {start_epoch} / {args.epochs}")
        print(f"Active Learning Rate:     {optimizer.get_learning_rate():.4e}")
        print(f"Historical Best Val Loss: {best_val_loss:.4e}\n")

        if start_epoch > args.epochs:
            print(
                f"Checkpoint is already at epoch {resumed_epoch}, which meets or exceeds "
                f"target epochs {args.epochs}. Nothing to train."
            )
            return

    if best_val_loss is None:
        best_val_loss = checkpointer.get_best_val_loss()

    cli_logger = CliProgressMonitor(batch_size=args.batch_size)
    json_logger = JsonMetricsLogger(log_file=args.models_dir / "training_metrics.jsonl")
    composite_logger = CompositeTelemetryLogger([cli_logger, json_logger])

    # 6. Initialize Orchestrator (keep use_amp=False; PointCloudModel manages precision)
    engine = TrainingEngine(
        model_wrapper=model_wrapper,
        batch_loader=batch_loader,
        loss_engine=loss_engine,
        optimizer=optimizer,
        checkpointer=checkpointer,
        logger=composite_logger,
        use_amp=False,
        safeguard=safeguard,
        **build_engine_budget_kwargs(args),
        **build_engine_accumulation_kwargs(args),
    )
    restore_compute_telemetry(engine, resumed_payload)

    # 7. Execute Training Loop
    training_start_time = time.time()
    summary = engine.train(
        epochs=args.epochs,
        device=device,
        max_grad_norm=args.max_grad_norm,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
    )
    training_duration_s = time.time() - training_start_time

    print("\nTraining completed successfully!")
    print(f"Best Validation Loss: {summary['best_val_loss']:.4e}")
    print(f"Best Checkpoint:      {summary['best_checkpoint']}")

    # 8. Post-Training Telemetry Analysis & KPI Chart Generation
    from src.evaluation.training_history import TrainingTelemetryAnalyzer

    raw_lr_str = f"{args.lr:.1e}".replace("e-0", "e-").replace("e+0", "e+")
    lr_str = raw_lr_str.replace(".0e", "e") if ".0e" in raw_lr_str else raw_lr_str
    training_params = f"epochs_{args.epochs}_batch_{args.batch_size}_lr_{lr_str}"
    dataset_name = args.data_dir.name
    experiment_name = args.models_dir.name

    parent_dir = args.models_dir.resolve().parent
    if parent_dir.name not in ("models", "") and parent_dir != PROJECT_ROOT:
        group_name = parent_dir.name
        analysis_output_dir = (
            args.results_dir
            / dataset_name
            / "uPDEt"
            / group_name
            / training_params
            / experiment_name
        )
    else:
        analysis_output_dir = (
            args.results_dir
            / dataset_name
            / "uPDEt"
            / training_params
            / experiment_name
        )
    analysis_output_dir.mkdir(parents=True, exist_ok=True)

    kpis = None
    metrics_file = args.models_dir / "training_metrics.jsonl"
    if metrics_file.exists():
        print(
            f"\nAnalyzing training dynamics and generating KPI charts in "
            f"{analysis_output_dir}..."
        )
        analyzer = TrainingTelemetryAnalyzer()
        analysis_result = analyzer.analyze_and_export(
            metrics_file=metrics_file,
            output_dir=analysis_output_dir,
        )
        kpis = analysis_result["training_kpis"]
        print(
            f"Optimal Checkpoint Epoch: Epoch {kpis['best_epoch']} "
            f"(Val Rel-L2: {kpis['best_val_loss']:.4e})"
        )
        print(f"Total Val Loss Reduction: {kpis['val_loss_reduction_pct']:.1f}%")
        print(f"Training Artifacts Saved: {analysis_output_dir}")

    # 9. Update Audit Trail (parametros.txt) in models and results directories
    write_parametros_txt(
        file_path=args.models_dir / "parametros.txt",
        args=args,
        summary=summary,
        kpis=kpis,
        duration_s=training_duration_s,
        effective_precision=model_wrapper.precision,
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
    )
    write_parametros_txt(
        file_path=analysis_output_dir / "parametros.txt",
        args=args,
        summary=summary,
        kpis=kpis,
        duration_s=training_duration_s,
        effective_precision=model_wrapper.precision,
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
    )
    print(f"Parameters Audit Saved:   {analysis_output_dir / 'parametros.txt'}")


if __name__ == "__main__":
    main()

"""Training script for the time-conditioned SMART surrogate model on ds_plasticity_temporal.

Utilizes the modular TrainingEngine architecture and component strategies from src.training:
- DieDatasetSurfVolBatchLoader for geometry, surface/volume partitioning, and time parameter conditioning
- SMARTModelWrapper housing the SMART architecture with parameter_channels=1
- SMARTCombinedRelL2LossEngine for SMART's native channel-wise surf+vol relative L2 loss
- StandardOptimizer managing AdamW and CosineAnnealing scheduling
- TorchCheckpointHandler for atomic disk persistence
- CliProgressMonitor and JsonMetricsLogger for real-time progress and telemetry
- TrainingTelemetryAnalyzer for post-training telemetry analysis and KPI curves
"""

import argparse
from datetime import datetime, timezone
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
    OptimizerController,
    OptimizerFactory,
    SMARTCombinedRelL2LossEngine,
    SMARTModelWrapper,
    StandardOptimizer,
    TorchCheckpointHandler,
    TrainingEngine,
)


class PlasticityPartitionDataset(Dataset):
    """PyTorch Dataset loading simulation samples from a preprocessed .npz archive.

    Parameters
    ----------
    npz_path : Path
        Path to train.npz, val.npz, or test.npz.
    """

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"Partition archive not found at: {self.npz_path}")

        data = np.load(self.npz_path)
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
        item = {
            "die_boundary": self.die_boundary[idx],
            "coords_initial": self.coords_initial[idx],
            "displacements": self.displacements[idx],
        }
        if self.time_params is not None:
            item["time_params"] = self.time_params[idx]
        return item


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for temporal SMART training."""
    parser = argparse.ArgumentParser(
        description="Train time-conditioned SMART surrogate on the 2D plasticity trajectory benchmark."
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
        default=PROJECT_ROOT / "models" / "smart_temporal_experiment_1",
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
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW / Lion weight decay.")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=list(SCHEDULER_CHOICES),
        help="LR scheduler.",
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
        "--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm threshold."
    )
    # SMART Architecture hyperparameters
    parser.add_argument("--parameter_channels", type=int, default=1, help="Conditioning parameter channels (time t).")
    parser.add_argument("--latent_dim", type=int, default=128, help="Latent feature dimension.")
    parser.add_argument("--latent_geo_points", type=int, default=64, help="Points in coarse latent geometry.")
    parser.add_argument("--subsampled_points", type=int, default=101, help="Points in subsampled geometry attention.")
    parser.add_argument("--num_blocks", type=int, default=6, help="Number of encoder-decoder transformer blocks.")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads.")
    parser.add_argument(
        "--pos_scale_factor",
        type=float,
        default=1000.0,
        help="Coordinate scaling factor before positional encoding.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Dropout probability applied within attention and feed-forward layers.",
    )
    parser.add_argument(
        "--use_amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic mixed precision (AMP FP16) for GPU training.",
    )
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
        help="Optional explicit starting epoch index (e.g. 151).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest.pt",
        default=None,
        help="Resume training from checkpoint (e.g. latest.pt, checkpoint_epoch_0047.pt).",
    )
    # Execution setup
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Target device."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    return parser.parse_args()


def write_parametros_txt(
    file_path: Path,
    args: argparse.Namespace,
    summary: Optional[Dict[str, Any]] = None,
    kpis: Optional[Dict[str, Any]] = None,
    duration_s: Optional[float] = None,
) -> None:
    """Create or update a detailed parametros.txt audit file for a single training run.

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
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "=" * 80,
        "SMART SURROGATE MODEL - TRAINING CONFIGURATION AUDIT",
        "=" * 80,
        f"Timestamp:             {now_str}",
        f"Execution Script:      scripts/training/runners/smart/train_smart_temporal.py",
        f"Data Directory:        {args.data_dir}",
        f"Models Directory:      {args.models_dir}",
        f"Results Directory:     {args.results_dir}",
    ]

    # Training and Optimization configuration
    lines.append("-" * 80)
    lines.append("TRAINING & OPTIMIZATION CONFIGURATION:")
    lines.append(f"  epochs:                       {args.epochs}")
    lines.append(f"  batch_size:                   {args.batch_size}")
    lines.append(f"  optimizer:                    {args.optimizer}")
    lines.append(f"  lr:                           {args.lr}")
    lines.append(f"  min_lr:                       {getattr(args, 'min_lr', 1e-6)}")
    lines.append(f"  weight_decay:                 {args.weight_decay}")
    lines.append(f"  scheduler:                    {args.scheduler}")
    lines.append("  loss_engine:                  SMARTCombinedRelL2LossEngine")
    lines.extend(format_dynamic_and_safeguard_audit_lines(args))
    lines.append(f"  early_stopping_patience:      {args.early_stopping_patience}")
    lines.append(f"  early_stopping_min_delta:     {getattr(args, 'early_stopping_min_delta', 1e-4)}")
    lines.append(f"  convergence_window:           {getattr(args, 'convergence_window', None)}")
    lines.append(f"  convergence_min_rate:         {getattr(args, 'convergence_min_rate', 0.002)}")
    lines.append(f"  convergence_patience:         {getattr(args, 'convergence_patience', 3)}")
    lines.append(f"  stopping_min_epochs:          {getattr(args, 'stopping_min_epochs', 0)}")
    lines.append(f"  max_grad_norm:                {args.max_grad_norm}")
    lines.append(f"  use_amp:                      {args.use_amp}")
    lines.append(f"  device:                       {args.device}")
    lines.append(f"  seed:                         {args.seed}")
    if getattr(args, "pretrained_weights", None) is not None:
        lines.append(f"  pretrained_weights:           {args.pretrained_weights}")
    if getattr(args, "start_epoch", None) is not None:
        lines.append(f"  start_epoch:                  {args.start_epoch}")

    # SMART Architecture configuration
    lines.append("-" * 80)
    lines.append("SMART ARCHITECTURE CONFIGURATION:")
    lines.append(f"  spatial_dim:                  2")
    lines.append(f"  surface_channels:             2")
    lines.append(f"  volume_channels:              2")
    lines.append(f"  parameter_channels:           {args.parameter_channels}")
    lines.append(f"  latent_dim:                   {args.latent_dim}")
    lines.append(f"  latent_geo_points:            {args.latent_geo_points}")
    lines.append(f"  subsampled_points:            {args.subsampled_points}")
    lines.append(f"  num_blocks:                   {args.num_blocks}")
    lines.append(f"  num_heads:                    {args.num_heads}")
    lines.append(f"  pos_scale_factor:             {args.pos_scale_factor}")
    lines.append(f"  dropout:                      {args.dropout}")

    # Telemetry and outcome
    if summary is not None or kpis is not None:
        lines.append("-" * 80)
        lines.append("TRAINING OUTCOME & TELEMETRY:")
        if summary and "best_val_loss" in summary:
            lines.append(f"  Best Validation Loss:         {summary['best_val_loss']:.6e}")
        if kpis and "best_epoch" in kpis:
            lines.append(f"  Best Checkpoint Epoch:        {kpis['best_epoch']} / {args.epochs}")
        if kpis and "val_loss_reduction_pct" in kpis:
            lines.append(f"  Total Val Loss Reduction:     {kpis['val_loss_reduction_pct']:.1f}%")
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


def main() -> None:
    """Execute time-conditioned surrogate model training workflow."""
    args = parse_args()
    validate_budget_config(args)

    # 1. Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    matmul_precision = apply_float32_matmul_precision(args)

    device = torch.device(args.device)
    print("=" * 80)
    print("SMART SURROGATE MODEL TRAINING: 2D PLASTICITY TEMPORAL TRAJECTORY")
    print(f"Target Hardware Device: {device}")
    print(f"Data Directory:         {args.data_dir}")
    print(f"Models Save Directory:  {args.models_dir}")
    print(f"Conditioning Params:    parameter_channels={args.parameter_channels} (time t in [0, 1])")
    print(f"Epochs:                 {args.epochs} (Batch Size: {args.batch_size})")
    if args.gradient_accumulation_steps > 1 or args.drop_last:
        eff_bs = args.batch_size * args.gradient_accumulation_steps
        print(
            f"Effective Batch Size:   {eff_bs} "
            f"(grad_accum={args.gradient_accumulation_steps}, "
            f"drop_last={args.drop_last})"
        )
    print(f"Mixed Precision (AMP):  {args.use_amp}")
    print(f"FP32 Matmul Precision:  {matmul_precision}")
    print("=" * 80)

    # 2. Ingest Normalization Moments
    stats_path = args.data_dir / "statistical_data.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing statistical_data.json at {stats_path}")
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    # 3. Create Datasets and DataModule-style BatchLoader
    train_npz = args.data_dir / "train.npz"
    val_npz = args.data_dir / "val.npz"

    train_dataset = PlasticityPartitionDataset(train_npz)
    val_dataset = PlasticityPartitionDataset(val_npz)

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

    # 4. Instantiate SMART ModelWrapper with parameter_channels=1
    smart_config = {
        "spatial_dim": 2,
        "surface_channels": 2,
        "volume_channels": 2,
        "parameter_channels": args.parameter_channels,
        "latent_dim": args.latent_dim,
        "latent_geometry_points": args.latent_geo_points,
        "subsampled_geometry_points": args.subsampled_points,
        "num_encoder_decoder_blocks": args.num_blocks,
        "num_heads": args.num_heads,
        "pos_scale_factor": args.pos_scale_factor,
        "dropout": args.dropout,
    }

    model_wrapper = SMARTModelWrapper(config=smart_config)
    torch_module = model_wrapper.get_torch_module()
    total_params = sum(p.numel() for p in torch_module.parameters())
    print(f"Initialized SMART Model: {total_params:,} parameters (parameter_channels={args.parameter_channels})")

    # 5. Build Training Components
    loss_engine = SMARTCombinedRelL2LossEngine()

    scheduler_type = None if args.scheduler == "none" else args.scheduler
    kill_switch = build_kill_switch_from_args(args)
    dynamic_trigger = build_dynamic_trigger_from_args(args)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    write_parametros_txt(args.models_dir / "parametros.txt", args)
    checkpointer = TorchCheckpointHandler(checkpoint_dir=args.models_dir, keep_last_n=3)

    # State restoration / initialization
    start_epoch = 1
    best_val_loss = None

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

    # Determine scheduler duration (e.g. for cosine annealing over remaining fine-tuning epochs)
    if start_epoch > 1:
        scheduler_epochs = max(1, args.epochs - start_epoch + 1)
    else:
        scheduler_epochs = args.epochs

    optimizer = OptimizerFactory.create(
        optimizer_type=args.optimizer,
        model_parameters=torch_module.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_type=scheduler_type,
        epochs=scheduler_epochs,
        min_lr=args.min_lr,
        use_amp=args.use_amp,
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

    # 6. Initialize Orchestrator
    engine = TrainingEngine(
        model_wrapper=model_wrapper,
        batch_loader=batch_loader,
        loss_engine=loss_engine,
        optimizer=optimizer,
        checkpointer=checkpointer,
        logger=composite_logger,
        use_amp=args.use_amp,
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
            / "SMART"
            / group_name
            / training_params
            / experiment_name
        )
    else:
        analysis_output_dir = (
            args.results_dir
            / dataset_name
            / "SMART"
            / training_params
            / experiment_name
        )
    analysis_output_dir.mkdir(parents=True, exist_ok=True)

    kpis = None
    metrics_file = args.models_dir / "training_metrics.jsonl"
    if metrics_file.exists():
        print(f"\nAnalyzing training dynamics and generating KPI charts in {analysis_output_dir}...")
        analyzer = TrainingTelemetryAnalyzer()
        analysis_result = analyzer.analyze_and_export(
            metrics_file=metrics_file,
            output_dir=analysis_output_dir,
        )
        kpis = analysis_result["training_kpis"]
        print(f"Optimal Checkpoint Epoch: Epoch {kpis['best_epoch']} (Val Rel-L2: {kpis['best_val_loss']:.4e})")
        print(f"Total Val Loss Reduction: {kpis['val_loss_reduction_pct']:.1f}%")
        print(f"Training Artifacts Saved: {analysis_output_dir}")

    # 9. Update Audit Trail (parametros.txt) with final outcome in models and results
    write_parametros_txt(
        file_path=args.models_dir / "parametros.txt",
        args=args,
        summary=summary,
        kpis=kpis,
        duration_s=training_duration_s,
    )
    write_parametros_txt(
        file_path=analysis_output_dir / "parametros.txt",
        args=args,
        summary=summary,
        kpis=kpis,
        duration_s=training_duration_s,
    )
    print(f"Parameters Audit Saved:   {analysis_output_dir / 'parametros.txt'}")


if __name__ == "__main__":
    main()

"""Training script for the PLT surrogate model on ds_plasticity_onlyFinalStep.

Utilizes the modular TrainingEngine architecture and component strategies from
src.training:
- DieDatasetPointSetBatchLoader for PointSetBatch assembly, quadrature weights,
  precomputed cKDTree neighbor caching, and full-mesh output reconstruction
- PLTModelWrapper housing external/PLT/src/pointset_transformer (PLT)
- PLTPerSampleRelL2LossEngine for PLT's native per-sample relative Frobenius L2 loss
- OptimizerFactory managing AdamW / Lion, LR scheduling, and optional KillSwitch
- TorchCheckpointHandler for atomic disk persistence
- CliProgressMonitor and JsonMetricsLogger for real-time progress and telemetry
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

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
    validate_budget_config,
)
from src.training import (
    CliProgressMonitor,
    CompositeTelemetryLogger,
    DieDatasetPointSetBatchLoader,
    JsonMetricsLogger,
    OptimizerFactory,
    PLTModelWrapper,
    PLTPerSampleRelL2LossEngine,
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

        with np.load(self.npz_path) as data:
            self.die_boundary: np.ndarray = data["die_boundary"]
            self.coords_initial: np.ndarray = data["coords_initial"]
            self.displacements: np.ndarray = data["displacements"]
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
            Dictionary containing 'die_boundary', 'coords_initial', and
            'displacements'.
        """
        return {
            "die_boundary": self.die_boundary[idx],
            "coords_initial": self.coords_initial[idx],
            "displacements": self.displacements[idx],
        }


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for steady-state PLT training."""
    parser = argparse.ArgumentParser(
        description="Train PLT surrogate on the 2D plasticity steady-state benchmark."
    )
    # Data paths
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_plasticity_onlyFinalStep",
        help="Directory containing train.npz, val.npz, and statistical_data.json.",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "plt_plasticity_onlyFinalStep",
        help="Parent directory where checkpoints and training logs will be saved.",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "TrainingAnalysis",
        help="Base directory where training analysis and KPI charts will be saved.",
    )
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per training step.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "lion"],
        help="Optimization algorithm ('adamw' or 'lion').",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Optimizer weight decay.")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=list(SCHEDULER_CHOICES),
        help="LR scheduler strategy.",
    )
    add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=True)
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
        help="Minimum fractional log-loss decay rate per epoch for ConvergenceRateKillSwitch (default: 0.002).",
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
        help="Minimum completed epochs before any stopping KillSwitch can trigger (default: 0).",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm threshold.",
    )
    # PLT Architecture & Loader hyperparameters
    parser.add_argument("--hidden_channels", type=int, default=128, help="Hidden feature width.")
    parser.add_argument("--source_layers", type=int, default=4, help="Source encoder blocks.")
    parser.add_argument("--layers", type=int, default=4, help="Query decoder blocks.")
    parser.add_argument("--heads", type=int, default=8, help="Attention heads.")
    parser.add_argument("--qk_channels", type=int, default=64, help="Total Q/K projection width.")
    parser.add_argument("--radius", type=float, default=0.075, help="Local neighborhood radius.")
    parser.add_argument(
        "--decoder_radius",
        type=float,
        default=None,
        help="Optional separate center/decoder radius (defaults to --radius).",
    )
    parser.add_argument("--max_neighbors", type=int, default=48, help="Neighbor cap per node.")
    parser.add_argument("--global_tokens", type=int, default=16, help="Global mixer token count.")
    parser.add_argument("--global_every", type=int, default=1, help="Global mixer frequency.")
    parser.add_argument("--mlp_ratio", type=float, default=1.0, help="MLP expansion ratio.")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate.")
    parser.add_argument(
        "--attention_backend",
        type=str,
        default="auto",
        choices=["auto", "csr_fused", "csr"],
        help="CSR attention backend ('auto' selects Triton on SM >= 7.0 else exact PyTorch CSR).",
    )
    parser.add_argument(
        "--source_execution",
        type=str,
        default="full",
        choices=["full", "active_compact"],
        help="PLT source execution strategy ('full' or 'active_compact').",
    )
    parser.add_argument(
        "--coord_normalization",
        type=str,
        default="unit_grid",
        choices=["unit_grid", "bbox"],
        help="Material coordinate normalization mode in DieDatasetPointSetBatchLoader.",
    )
    parser.add_argument(
        "--train_query_points",
        type=int,
        default=None,
        help="Optional random training query subsample size (e.g. 512). Default: None (full mesh).",
    )
    # Execution setup
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target hardware device ('cuda' or 'cpu').",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    return parser.parse_args()


def write_parametros_txt(
    file_path: Path,
    args: argparse.Namespace,
    summary: Optional[Dict[str, Any]] = None,
    kpis: Optional[Dict[str, Any]] = None,
    duration_s: Optional[float] = None,
    resolved_attention_backend: Optional[str] = None,
) -> None:
    """Create or update a detailed parametros.txt audit file for a PLT run."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    resolved_backend_str = (
        resolved_attention_backend
        if resolved_attention_backend is not None
        else args.attention_backend
    )

    lines = [
        "=" * 80,
        "PLT SURROGATE MODEL - TRAINING CONFIGURATION AUDIT",
        "=" * 80,
        f"Timestamp:             {now_str}",
        "Execution Script:      scripts/training/runners/plt/train_plt_final_step.py",
        f"Data Directory:        {args.data_dir}",
        f"Models Directory:      {args.models_dir}",
        f"Results Directory:     {args.results_dir}",
        "-" * 80,
        "TRAINING & OPTIMIZATION CONFIGURATION:",
        f"  epochs:                       {args.epochs}",
        f"  batch_size:                   {args.batch_size}",
        f"  optimizer:                    {args.optimizer}",
        f"  lr:                           {args.lr}",
        f"  min_lr:                       {getattr(args, 'min_lr', 1e-6)}",
        f"  weight_decay:                 {args.weight_decay}",
        f"  scheduler:                    {args.scheduler}",
        "  loss_engine:                  PLTPerSampleRelL2LossEngine",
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
        "-" * 80,
        "PLT ARCHITECTURE & POINT-SET LOADER CONFIGURATION:",
        "  spatial_dim:                  2",
        "  source_channels:              1",
        "  out_channels:                 2",
        "  cond_dim:                     0",
        f"  hidden_channels:              {args.hidden_channels}",
        f"  source_layers:                {args.source_layers}",
        f"  layers:                       {args.layers}",
        f"  heads:                        {args.heads}",
        f"  qk_channels:                  {args.qk_channels}",
        f"  radius:                       {args.radius}",
        f"  decoder_radius:               {args.decoder_radius}",
        f"  max_neighbors:                {args.max_neighbors}",
        f"  global_tokens:                {args.global_tokens}",
        f"  global_every:                 {args.global_every}",
        f"  mlp_ratio:                    {args.mlp_ratio}",
        f"  dropout:                      {args.dropout}",
        f"  attention_backend:            {args.attention_backend} (resolved: {resolved_backend_str})",
        f"  source_execution:             {args.source_execution}",
        f"  coord_normalization:          {args.coord_normalization}",
        f"  train_query_points:           {args.train_query_points}",
    ]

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
            lines.append("  early_stopped:                True")
            if summary.get("stopped_epoch") is not None:
                lines.append(f"  stopped_epoch:                {summary['stopped_epoch']}")
            if summary.get("stop_reason"):
                lines.append(f"  stop_reason:                  {summary['stop_reason']}")

    lines.append("=" * 80 + "\n")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    """Execute steady-state PLT surrogate model training workflow."""
    args = parse_args()
    validate_budget_config(args)

    # 1. Reproducibility & Hardware Validation
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    matmul_precision = apply_float32_matmul_precision(args)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was requested, but torch.cuda.is_available() is False "
            f"(received --device '{args.device}')."
        )

    print("=" * 80)
    print("PLT SURROGATE MODEL TRAINING: 2D PLASTICITY FINAL STEP")
    print(f"Target Hardware Device: {device}")
    print(f"Data Directory:         {args.data_dir}")
    print(f"Models Save Directory:  {args.models_dir}")
    print(f"FP32 Matmul Precision:  {matmul_precision}")
    if args.gradient_accumulation_steps > 1 or args.drop_last:
        eff_bs = args.batch_size * args.gradient_accumulation_steps
        print(
            f"Effective Batch Size:   {eff_bs} "
            f"(grad_accum={args.gradient_accumulation_steps}, "
            f"drop_last={args.drop_last})"
        )
    print("=" * 80)

    # 2. Ingest Normalization Moments
    stats_path = args.data_dir / "statistical_data.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing statistical_data.json at {stats_path}")
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    # 3. Create Datasets and PointSet BatchLoader
    train_dataset = PlasticityPartitionDataset(args.data_dir / "train.npz")
    val_dataset = PlasticityPartitionDataset(args.data_dir / "val.npz")

    batch_loader = DieDatasetPointSetBatchLoader(
        train_samples=train_dataset,
        val_samples=val_dataset,
        batch_size=args.batch_size,
        stats=stats,
        coord_normalization=args.coord_normalization,
        radius=args.radius,
        max_neighbors=args.max_neighbors,
        train_query_points=args.train_query_points,
        query_seed=args.seed,
        num_workers=0,
        drop_last=args.drop_last,
    )

    print(
        f"Loaded Train Partition: {len(train_dataset)} simulations "
        f"({len(batch_loader.get_train_loader())} batches)"
    )
    print(
        f"Loaded Val Partition:   {len(val_dataset)} simulations "
        f"({len(batch_loader.get_val_loader())} batches)"
    )

    # 4. Instantiate PLTModelWrapper (steady-state: cond_dim=0)
    plt_config: Dict[str, Any] = {
        "spatial_dim": 2,
        "source_channels": 1,
        "out_channels": 2,
        "cond_dim": 0,
        "hidden_channels": args.hidden_channels,
        "source_layers": args.source_layers,
        "layers": args.layers,
        "heads": args.heads,
        "qk_channels": args.qk_channels,
        "radius": args.radius,
        "decoder_radius": args.decoder_radius,
        "max_neighbors": args.max_neighbors,
        "global_tokens": args.global_tokens,
        "global_every": args.global_every,
        "mlp_ratio": args.mlp_ratio,
        "dropout": args.dropout,
        "attention_backend": args.attention_backend,
        "source_execution": args.source_execution,
        "device": args.device,
    }

    model_wrapper = PLTModelWrapper(config=plt_config)
    torch_module = model_wrapper.get_torch_module()
    total_params = sum(p.numel() for p in torch_module.parameters())
    print(
        f"Initialized PLT Model: {total_params:,} parameters "
        f"(attention_backend={model_wrapper.resolved_attention_backend})"
    )

    # 5. Build Training Components
    loss_engine = PLTPerSampleRelL2LossEngine()
    scheduler_type = None if args.scheduler == "none" else args.scheduler
    kill_switch = build_kill_switch_from_args(args)
    dynamic_trigger = build_dynamic_trigger_from_args(args)
    safeguard = build_safeguard_from_args(args, total_epochs=args.epochs)

    optimizer = OptimizerFactory.create(
        optimizer_type=args.optimizer,
        model_parameters=torch_module.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_type=scheduler_type,
        epochs=args.epochs,
        min_lr=args.min_lr,
        use_amp=False,
        kill_switch=kill_switch,
        warmup_epochs=args.warmup_epochs,
        dynamic_trigger=dynamic_trigger,
        lr_decay_factor=args.lr_decay_factor,
        **build_optimizer_budget_kwargs(args),
    )

    args.models_dir.mkdir(parents=True, exist_ok=True)
    write_parametros_txt(
        args.models_dir / "parametros.txt",
        args,
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
    )
    checkpointer = TorchCheckpointHandler(checkpoint_dir=args.models_dir, keep_last_n=3)

    cli_logger = CliProgressMonitor(batch_size=args.batch_size)
    json_logger = JsonMetricsLogger(log_file=args.models_dir / "training_metrics.jsonl")
    composite_logger = CompositeTelemetryLogger([cli_logger, json_logger])

    # 6. Initialize Orchestrator (keep use_amp=False for float32 CSR kernels)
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

    # 7. Execute Training Loop
    training_start_time = time.time()
    summary = engine.train(
        epochs=args.epochs,
        device=device,
        max_grad_norm=args.max_grad_norm,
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

    analysis_output_dir = (
        args.results_dir / dataset_name / "PLT" / training_params / experiment_name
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
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
    )
    write_parametros_txt(
        file_path=analysis_output_dir / "parametros.txt",
        args=args,
        summary=summary,
        kpis=kpis,
        duration_s=training_duration_s,
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
    )
    print(f"Parameters Audit Saved:   {analysis_output_dir / 'parametros.txt'}")


if __name__ == "__main__":
    main()

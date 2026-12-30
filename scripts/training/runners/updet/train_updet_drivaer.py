"""Training script for the 3D uPDEt-KNN surrogate model on DrivAerML (Track 1 & Track 2).

Uses the modular TrainingEngine stack:
- ``DrivAerPoolDataset`` + ``DrivAerSurfVolBatchLoader`` with random training
  subsampling and strictly deterministic validation subsampling
- ``UPDEtModelWrapper`` in explicit ``fp32 + sdpa`` mode with gradient
  checkpointing and per-level ``query_percentage``
- ``UPDEtChannelRelL2LossEngine`` for uPDEt's native channel-averaged relative L2 loss
- ``OptimizerFactory`` (Lion / AdamW, WallClockBudget warmup_cosine, KillSwitch)
- ``RollbackWeightSafeguard`` and ``TorchCheckpointHandler``
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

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
from src.evaluation.training_history import TrainingTelemetryAnalyzer
from src.training import (
    CliProgressMonitor,
    CompositeTelemetryLogger,
    DrivAerPoolDataset,
    DrivAerSurfVolBatchLoader,
    JsonMetricsLogger,
    OptimizerFactory,
    TorchCheckpointHandler,
    TrainingEngine,
    UPDEtChannelRelL2LossEngine,
    UPDEtModelWrapper,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 3D DrivAerML uPDEt-KNN training."""
    parser = argparse.ArgumentParser(
        description="Train 3D uPDEt-KNN surrogate on DrivAerML (Track 1 / Track 2)."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_drivaer_aero",
        help="Preprocessed DrivAerML directory.",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "uPDEt" / "drivaer_single_run",
        help="Directory for checkpoints, model_config.json, and metrics.",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "TrainingAnalysis",
        help="Directory for post-training telemetry analysis.",
    )
    # Optimization & Schedule
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--optimizer", type=str, default="lion", choices=["adamw", "lion"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="warmup_cosine", choices=list(SCHEDULER_CHOICES))
    add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=False)
    stopping_group = parser.add_mutually_exclusive_group()
    stopping_group.add_argument("--early-stopping-patience", type=int, default=None, dest="early_stopping_patience")
    stopping_group.add_argument("--convergence-window", type=int, default=None, dest="convergence_window")
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4, dest="early_stopping_min_delta")
    parser.add_argument("--convergence-min-rate", type=float, default=0.002, dest="convergence_min_rate")
    parser.add_argument("--convergence-patience", type=int, default=3, dest="convergence_patience")
    parser.add_argument("--stopping-min-epochs", type=int, default=8, dest="stopping_min_epochs")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    # 3D uPDEt-KNN Architecture & Loader
    parser.add_argument("--spatial_dim", type=int, default=3)
    parser.add_argument("--in_channels", type=int, default=0)
    parser.add_argument("--out_channels", type=int, default=4)
    parser.add_argument("--surface_channels", type=int, default=4)
    parser.add_argument("--volume_channels", type=int, default=4)
    parser.add_argument("--cond_dim", type=int, default=16)
    parser.add_argument("--dim", type=int, nargs="+", default=[256, 256, 256])
    parser.add_argument("--num_layers", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--num_heads", type=int, nargs="+", default=[4, 4, 4])
    parser.add_argument("--ball_size", type=int, nargs="+", default=[128, 256, 2048])
    parser.add_argument("--strides", type=int, nargs="+", default=[4, 4])
    parser.add_argument("--query_percentage", type=float, nargs="+", default=[0.125, 0.25, 1.0])
    parser.add_argument("--unpool_knn_k", type=int, default=4)
    parser.add_argument("--rotate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--mlp_ratio", type=float, default=2.0)
    parser.add_argument("--activation", type=str, default="gelu", choices=["gelu", "relu", "silu", "leaky_relu"])
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--attention_backend", type=str, default="sdpa", choices=["auto", "flash", "sdpa"])
    parser.add_argument("--pad_2d_to_3d", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_checkpointing", action=argparse.BooleanOptionalAction, default=True)

    # 3D Subsampling
    parser.add_argument("--geo_points_per_field", type=int, default=32768)
    parser.add_argument("--train_surf_query_points", type=int, default=4096)
    parser.add_argument("--train_vol_query_points", type=int, default=4096)
    parser.add_argument("--val_surf_query_points", type=int, default=4096)
    parser.add_argument("--val_vol_query_points", type=int, default=4096)
    parser.add_argument("--val_sampling_seed", type=int, default=42)
    parser.add_argument("--preload_in_memory", action=argparse.BooleanOptionalAction, default=True)

    # Resume / Fine-tuning / Device
    parser.add_argument("--pretrained_weights", type=Path, default=None)
    parser.add_argument("--start_epoch", type=int, default=None)
    parser.add_argument("--resume", nargs="?", const="latest.pt", default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def write_parametros_txt(
    file_path: Path,
    args: argparse.Namespace,
    resolved_backend: str,
    effective_precision: str,
    total_params: int,
    summary: Optional[Dict[str, Any]] = None,
    kpis: Optional[Dict[str, Any]] = None,
    duration_s: Optional[float] = None,
) -> None:
    """Write or update parametros.txt audit file for a DrivAerML uPDEt run."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "=" * 80,
        "uPDEt-KNN 3D DRIVAERML SURROGATE - TRAINING CONFIGURATION AUDIT",
        "=" * 80,
        f"Timestamp:                    {now_str}",
        "Execution Script:             scripts/training/runners/updet/train_updet_drivaer.py",
        f"Data Directory:               {args.data_dir}",
        f"Models Directory:             {args.models_dir}",
        f"Results Directory:            {args.results_dir}",
        f"Total Parameters:             {total_params:,} ({total_params / 1e6:.3f}M)",
        "-" * 80,
        "uPDEt-KNN 3D ARCHITECTURE & LOADER:",
        f"  spatial_dim / in_ch:        {args.spatial_dim} / {args.in_channels}",
        f"  surf_ch / vol_ch / cond:    {args.surface_channels} / {args.volume_channels} / {args.cond_dim}",
        f"  dim:                        {args.dim}",
        f"  num_layers:                 {args.num_layers}",
        f"  num_heads:                  {args.num_heads}",
        f"  ball_size:                  {args.ball_size}",
        f"  strides:                    {args.strides}",
        f"  query_percentage:           {args.query_percentage}",
        f"  unpool_knn_k / rotate:      {args.unpool_knn_k} / {args.rotate}",
        f"  precision / backend:        {effective_precision} / {resolved_backend}",
        f"  use_checkpointing:          {args.use_checkpointing}",
        f"  geo_points_per_field:       {args.geo_points_per_field}",
        f"  train_queries (surf/vol):   {args.train_surf_query_points} / {args.train_vol_query_points}",
        f"  val_queries (surf/vol):     {args.val_surf_query_points} / {args.val_vol_query_points}",
        f"  val_sampling_seed:          {args.val_sampling_seed}",
        "-" * 80,
        "OPTIMIZATION, BUDGET & SAFEGUARD:",
        f"  epochs / batch_size:        {args.epochs} / {args.batch_size}",
        f"  optimizer / lr / min_lr:    {args.optimizer} / {args.lr} / {args.min_lr}",
        f"  weight_decay / scheduler:   {args.weight_decay} / {args.scheduler}",
        f"  max_grad_norm / seed:       {args.max_grad_norm} / {args.seed}",
    ]
    lines.extend(format_dynamic_and_safeguard_audit_lines(args))
    if summary is not None:
        lines.append("-" * 80)
        lines.append("EXECUTION SUMMARY:")
        lines.append(f"  best_val_loss:              {summary.get('best_val_loss')}")
        lines.append(f"  best_checkpoint:            {summary.get('best_checkpoint')}")
        lines.append(f"  early_stopped:              {summary.get('early_stopped')}")
        lines.append(f"  stop_reason:                {summary.get('stop_reason')}")
        if duration_s is not None:
            lines.append(f"  wall_duration_s:            {duration_s:.2f}")
    if kpis:
        lines.append("-" * 80)
        lines.append("TRAINING KPIS:")
        for key, val in kpis.items():
            lines.append(f"  {key}: {val}")
    lines.append("=" * 80)
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Execute 3D DrivAerML uPDEt-KNN training workflow."""
    args = parse_args()
    validate_budget_config(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    matmul_precision = apply_float32_matmul_precision(args.float32_matmul_precision)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    stats_path = args.data_dir / "statistical_data.json"
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    train_dataset = DrivAerPoolDataset(
        data_dir=args.data_dir,
        split="train",
        load_plt_cache=False,
        preload_in_memory=args.preload_in_memory,
    )
    val_dataset = DrivAerPoolDataset(
        data_dir=args.data_dir,
        split="val",
        load_plt_cache=False,
        preload_in_memory=args.preload_in_memory,
    )

    batch_loader = DrivAerSurfVolBatchLoader(
        stats=stats,
        train_samples=train_dataset,
        val_samples=val_dataset,
        batch_size=args.batch_size,
        geo_points_per_field=args.geo_points_per_field,
        train_surf_query_points=args.train_surf_query_points,
        train_vol_query_points=args.train_vol_query_points,
        val_surf_query_points=args.val_surf_query_points,
        val_vol_query_points=args.val_vol_query_points,
        cond_dim=args.cond_dim,
        val_sampling_seed=args.val_sampling_seed,
        seed=args.seed,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=args.drop_last,
    )

    updet_config: Dict[str, Any] = {
        "spatial_dim": args.spatial_dim,
        "in_channels": args.in_channels,
        "out_channels": args.out_channels,
        "surface_channels": args.surface_channels,
        "volume_channels": args.volume_channels,
        "cond_dim": args.cond_dim,
        "dim": list(args.dim),
        "num_layers": list(args.num_layers),
        "num_heads": list(args.num_heads),
        "ball_size": list(args.ball_size),
        "strides": list(args.strides),
        "query_percentage": list(args.query_percentage),
        "unpool_knn_k": args.unpool_knn_k,
        "rotate": args.rotate,
        "dropout": args.dropout,
        "mlp_ratio": args.mlp_ratio,
        "activation": args.activation,
        "precision": args.precision,
        "attention_backend": args.attention_backend,
        "pad_2d_to_3d": args.pad_2d_to_3d,
        "use_checkpointing": args.use_checkpointing,
        "device": str(device),
    }

    model_wrapper = UPDEtModelWrapper(config=updet_config)
    torch_module = model_wrapper.get_torch_module()
    total_params = sum(p.numel() for p in torch_module.parameters())

    print("=" * 80)
    print("uPDEt-KNN 3D DRIVAERML SURROGATE TRAINING (ALL-FP32)")
    print(f"Device: {device} | Matmul Precision: {matmul_precision}")
    print(
        f"Model Params: {total_params:,} ({total_params / 1e6:.3f}M) | "
        f"Backend: {model_wrapper.resolved_attention_backend} | "
        f"Precision: {model_wrapper.precision}"
    )
    print(
        f"Dataset: train={len(train_dataset)}, val={len(val_dataset)} | "
        f"BS_eff={args.batch_size * args.gradient_accumulation_steps} "
        f"(micro={args.batch_size} x accum={args.gradient_accumulation_steps}, drop_last={args.drop_last})"
    )
    print("=" * 80)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    with open(args.models_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(updet_config, f, indent=2)

    write_parametros_txt(
        args.models_dir / "parametros.txt",
        args,
        resolved_backend=model_wrapper.resolved_attention_backend,
        effective_precision=model_wrapper.precision,
        total_params=total_params,
    )

    loss_engine = UPDEtChannelRelL2LossEngine(eps=1e-8)
    scheduler_type = None if args.scheduler == "none" else args.scheduler
    kill_switch = build_kill_switch_from_args(args)
    dynamic_trigger = build_dynamic_trigger_from_args(args)
    checkpointer = TorchCheckpointHandler(checkpoint_dir=args.models_dir, keep_last_n=3)

    start_epoch = 1
    best_val_loss: Optional[float] = None
    if args.pretrained_weights is not None:
        loaded = checkpointer.load_checkpoint(args.pretrained_weights, torch_module)
        start_epoch = (
            args.start_epoch
            if args.start_epoch is not None
            else int(loaded.get("epoch", 0)) + 1
        )
        best_val_loss = checkpointer.get_best_val_loss()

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
        resumed_payload = checkpointer.load_checkpoint(ckpt_target, torch_module)
        resumed_epoch = int(resumed_payload.get("epoch", 0))
        start_epoch = resumed_epoch + 1
        optimizer.load_state(
            resumed_payload, device=device, step_scheduler_to_epoch=resumed_epoch
        )
        restore_safeguard_state(safeguard, resumed_payload)
        best_val_loss = checkpointer.get_best_val_loss()

    if best_val_loss is None:
        best_val_loss = checkpointer.get_best_val_loss()

    composite_logger = CompositeTelemetryLogger(
        [
            CliProgressMonitor(batch_size=args.batch_size),
            JsonMetricsLogger(log_file=args.models_dir / "training_metrics.jsonl"),
        ]
    )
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

    t0 = time.time()
    summary = engine.train(
        epochs=args.epochs,
        device=device,
        max_grad_norm=args.max_grad_norm,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
    )
    duration_s = time.time() - t0

    kpis: Optional[Dict[str, Any]] = None
    metrics_file = args.models_dir / "training_metrics.jsonl"
    if metrics_file.is_file():
        analysis_dir = args.results_dir / "uPDEt_DrivAer" / args.models_dir.name
        try:
            analyzer = TrainingTelemetryAnalyzer()
            tdata = analyzer.analyze_and_export(
                metrics_file=metrics_file,
                output_dir=analysis_dir,
                checkpoint_dir=args.models_dir,
            )
            kpis = tdata.get("training_kpis")
        except Exception as exc:
            print(f"[Warning] Telemetry analysis failed: {exc}")

    write_parametros_txt(
        args.models_dir / "parametros.txt",
        args,
        resolved_backend=model_wrapper.resolved_attention_backend,
        effective_precision=model_wrapper.precision,
        total_params=total_params,
        summary=summary,
        kpis=kpis,
        duration_s=duration_s,
    )
    print(
        f"[Done] uPDEt-KNN DrivAerML run finished in {duration_s / 3600:.2f}h | "
        f"best_val_loss={summary['best_val_loss']:.5f}"
    )


if __name__ == "__main__":
    main()

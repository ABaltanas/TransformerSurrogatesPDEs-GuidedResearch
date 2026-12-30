"""Training script for the 3D PLT surrogate model on DrivAerML (Track 1 & Track 2).

Uses the modular TrainingEngine stack:
- ``DrivAerPoolDataset`` + ``DrivAerPointSetBatchLoader`` with offline CPU
  stratified FPS + cKDTree radius-graph cache and deterministic validation queries
- ``PLTModelWrapper`` with ``spatial_dim=3``, ``center_compress``,
  ``active_compact``, ``checkpoint_source_blocks``, and ``checkpoint_decoder``
- ``PLTPerSampleRelL2LossEngine`` for PLT's native per-sample relative Frobenius L2 loss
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
    DrivAerPointSetBatchLoader,
    DrivAerPoolDataset,
    JsonMetricsLogger,
    OptimizerFactory,
    PLTModelWrapper,
    PLTPerSampleRelL2LossEngine,
    TorchCheckpointHandler,
    TrainingEngine,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 3D DrivAerML PLT training."""
    parser = argparse.ArgumentParser(
        description="Train 3D PLT surrogate on DrivAerML (Track 1 / Track 2)."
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
        default=PROJECT_ROOT / "models" / "PLT" / "drivaer_single_run",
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
    parser.add_argument("--stopping-min-epochs", type=int, default=6, dest="stopping_min_epochs")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    # 3D PLT Architecture & Loader
    parser.add_argument("--spatial_dim", type=int, default=3)
    parser.add_argument("--source_channels", type=int, default=1)
    parser.add_argument("--out_channels", type=int, default=8)
    parser.add_argument("--cond_dim", type=int, default=16)
    parser.add_argument("--hidden_channels", type=int, default=384)
    parser.add_argument("--source_layers", type=int, default=5)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--qk_channels", type=int, default=192)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--decoder_radius", type=float, default=0.14)
    parser.add_argument("--max_neighbors", type=int, default=32)
    parser.add_argument("--global_tokens", type=int, default=16)
    parser.add_argument("--global_every", type=int, default=1)
    parser.add_argument("--mlp_ratio", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attention_backend", type=str, default="auto", choices=["auto", "csr_fused", "csr"])
    parser.add_argument("--source_execution", type=str, default="active_compact", choices=["full", "active_compact"])
    parser.add_argument("--checkpoint_source_blocks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint_decoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--coord_normalization", type=str, default="isotropic_unit_box")
    parser.add_argument("--source_points_per_field", type=int, default=32768)
    parser.add_argument("--source_centers_per_field", type=int, default=4096)
    parser.add_argument("--train_surf_query_points", type=int, default=2048)
    parser.add_argument("--train_vol_query_points", type=int, default=2048)
    parser.add_argument("--val_surf_query_points", type=int, default=2048)
    parser.add_argument("--val_vol_query_points", type=int, default=2048)
    parser.add_argument("--val_sampling_seed", type=int, default=42)
    parser.add_argument("--use_precomputed_graph_cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--condition_embedding_dim", type=int, default=192)
    parser.add_argument("--condition_fourier_frequencies", type=int, default=32)
    parser.add_argument("--condition_max_frequency", type=float, default=32.0)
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
    resolved_attention_backend: str,
    total_params: int,
    summary: Optional[Dict[str, Any]] = None,
    kpis: Optional[Dict[str, Any]] = None,
    duration_s: Optional[float] = None,
) -> None:
    """Write or update parametros.txt audit file for a DrivAerML PLT run."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "=" * 80,
        "PLT 3D DRIVAERML SURROGATE - TRAINING CONFIGURATION AUDIT",
        "=" * 80,
        f"Timestamp:                    {now_str}",
        "Execution Script:             scripts/training/runners/plt/train_plt_drivaer.py",
        f"Data Directory:               {args.data_dir}",
        f"Models Directory:             {args.models_dir}",
        f"Results Directory:            {args.results_dir}",
        f"Total Parameters:             {total_params:,} ({total_params / 1e6:.3f}M)",
        "-" * 80,
        "PLT 3D ARCHITECTURE & LOADER:",
        f"  spatial_dim:                {args.spatial_dim}",
        f"  source_channels:            {args.source_channels}",
        f"  out_channels:               {args.out_channels}",
        f"  cond_dim:                   {args.cond_dim}",
        f"  hidden_channels:            {args.hidden_channels}",
        f"  source_layers / layers:     {args.source_layers} / {args.layers}",
        f"  heads / qk_channels:        {args.heads} / {args.qk_channels}",
        f"  radius / decoder_radius:    {args.radius} / {args.decoder_radius}",
        f"  max_neighbors:              {args.max_neighbors}",
        f"  global_tokens / every:      {args.global_tokens} / {args.global_every}",
        f"  mlp_ratio / dropout:        {args.mlp_ratio} / {args.dropout}",
        f"  attention_backend:          {args.attention_backend} (resolved: {resolved_attention_backend})",
        f"  source_execution:           {args.source_execution}",
        f"  ckpt_src / ckpt_dec:        {args.checkpoint_source_blocks} / {args.checkpoint_decoder}",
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
    """Execute 3D DrivAerML PLT training workflow."""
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
        load_plt_cache=True,
        plt_radius=args.radius,
        plt_max_neighbors=args.max_neighbors,
        preload_in_memory=args.preload_in_memory,
    )
    val_dataset = DrivAerPoolDataset(
        data_dir=args.data_dir,
        split="val",
        load_plt_cache=True,
        plt_radius=args.radius,
        plt_max_neighbors=args.max_neighbors,
        preload_in_memory=args.preload_in_memory,
    )

    batch_loader = DrivAerPointSetBatchLoader(
        stats=stats,
        train_samples=train_dataset,
        val_samples=val_dataset,
        batch_size=args.batch_size,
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

    plt_config: Dict[str, Any] = {
        "spatial_dim": args.spatial_dim,
        "source_channels": args.source_channels,
        "out_channels": args.out_channels,
        "cond_dim": args.cond_dim,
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
        "checkpoint_source_blocks": args.checkpoint_source_blocks,
        "checkpoint_decoder": args.checkpoint_decoder,
        "condition_embedding_dim": args.condition_embedding_dim,
        "condition_fourier_frequencies": args.condition_fourier_frequencies,
        "condition_max_frequency": args.condition_max_frequency,
        "device": str(device),
    }

    model_wrapper = PLTModelWrapper(config=plt_config)
    torch_module = model_wrapper.get_torch_module()
    total_params = sum(p.numel() for p in torch_module.parameters())

    print("=" * 80)
    print("PLT 3D DRIVAERML SURROGATE TRAINING (ALL-FP32)")
    print(f"Device: {device} | Matmul Precision: {matmul_precision}")
    print(
        f"Model Params: {total_params:,} ({total_params / 1e6:.3f}M) | "
        f"Backend: {model_wrapper.resolved_attention_backend}"
    )
    print(
        f"Dataset: train={len(train_dataset)}, val={len(val_dataset)} | "
        f"BS_eff={args.batch_size * args.gradient_accumulation_steps} "
        f"(micro={args.batch_size} x accum={args.gradient_accumulation_steps}, drop_last={args.drop_last})"
    )
    print("=" * 80)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    with open(args.models_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(plt_config, f, indent=2)

    write_parametros_txt(
        args.models_dir / "parametros.txt",
        args,
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
        total_params=total_params,
    )

    loss_engine = PLTPerSampleRelL2LossEngine(eps=1e-8)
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
        analysis_dir = args.results_dir / "PLT_DrivAer" / args.models_dir.name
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
        resolved_attention_backend=model_wrapper.resolved_attention_backend,
        total_params=total_params,
        summary=summary,
        kpis=kpis,
        duration_s=duration_s,
    )
    print(
        f"[Done] PLT DrivAerML run finished in {duration_s / 3600:.2f}h | "
        f"best_val_loss={summary['best_val_loss']:.5f}"
    )


if __name__ == "__main__":
    main()

"""Checkpointable learning-rate schedules advanced once per optimizer update."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from .config import positive_float, positive_int


def validate_batch_scheduler(training: Mapping[str, Any]) -> None:
    """Validate schedule choices, without fixing experiment hyperparameters."""
    scheduler = training["scheduler"]
    name = str(scheduler.get("name", "")).lower()
    if name == "one_cycle_lr":
        positive_float(scheduler["max_learning_rate"], "scheduler.max_learning_rate")
        if not 0.0 < float(scheduler.get("pct_start", 0.3)) < 1.0:
            raise ValueError("scheduler.pct_start must lie in (0,1)")
        return
    if name != "warmup_cosine_lr":
        raise ValueError("scheduler.name must be 'one_cycle_lr' or 'warmup_cosine_lr'")

    epochs = positive_int(training["epochs"], "training.epochs")
    warmup = positive_int(
        scheduler["warmup_epochs"], "scheduler.warmup_epochs", allow_zero=True
    )
    if warmup != float(scheduler["warmup_epochs"]):
        raise ValueError("scheduler.warmup_epochs must be an integer")
    if warmup >= epochs:
        raise ValueError("scheduler.warmup_epochs must be less than training.epochs")
    peak_lr = float(training["optimizer"]["learning_rate"])
    start_lr = float(scheduler["warmup_start_learning_rate"])
    min_lr = float(scheduler["min_learning_rate"])
    if not all(math.isfinite(value) for value in (peak_lr, start_lr, min_lr)):
        raise ValueError("Warmup-cosine learning rates must be finite")
    if not 0.0 < start_lr <= peak_lr:
        raise ValueError("warmup_start_learning_rate must be positive and <= optimizer.learning_rate")
    if not 0.0 <= min_lr <= peak_lr:
        raise ValueError("min_learning_rate must be non-negative and <= optimizer.learning_rate")


def build_batch_scheduler(
    optimizer: torch.optim.Optimizer,
    training: Mapping[str, Any],
    *,
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build a scheduler to call immediately after each ``optimizer.step()``.

    ``warmup_cosine_lr`` linearly warms up to ``optimizer.learning_rate``, then
    uses PyTorch's CosineAnnealingLR to reach ``min_learning_rate`` at the final
    update. Durations are configured in epochs and converted to update counts.
    With zero warmup epochs, cosine decay starts at the optimizer's initial LR.
    Adam/AdamW betas are left unchanged. Standard optimizer and scheduler state
    dictionaries suffice for resuming with the same configuration and loader.
    """
    validate_batch_scheduler(training)
    epochs = positive_int(training["epochs"], "training.epochs")
    steps_per_epoch = positive_int(steps_per_epoch, "steps_per_epoch")
    scheduler = training["scheduler"]
    if str(scheduler["name"]).lower() == "one_cycle_lr":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(scheduler["max_learning_rate"]),
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=float(scheduler.get("pct_start", 0.3)),
            anneal_strategy=str(scheduler.get("anneal_strategy", "cos")),
            div_factor=float(scheduler.get("div_factor", 25.0)),
            final_div_factor=float(scheduler.get("final_div_factor", 10_000.0)),
        )

    warmup_steps = int(scheduler["warmup_epochs"]) * steps_per_epoch
    cosine_steps = epochs * steps_per_epoch - warmup_steps
    min_lr = float(scheduler["min_learning_rate"])
    if warmup_steps == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_steps, eta_min=min_lr
        )

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=(
            float(scheduler["warmup_start_learning_rate"])
            / float(training["optimizer"]["learning_rate"])
        ),
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_steps, eta_min=min_lr
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )


__all__ = ["build_batch_scheduler", "validate_batch_scheduler"]

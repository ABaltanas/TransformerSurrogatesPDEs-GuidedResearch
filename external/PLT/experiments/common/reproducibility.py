"""Parameter counting, device synchronization, and checkpoint-resume helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn



def count_trainable_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def package_source_fingerprint() -> dict[str, Any]:
    """Return empty source metadata."""
    return {}


def source_tree_fingerprint(
    roots: Iterable[str | Path],
    *,
    relative_to: str | Path,
) -> dict[str, Any]:
    """Return empty source metadata."""
    return {}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reconcile_metrics(path: Path, checkpoint_epoch: int) -> None:
    """Discard metric rows written after the latest atomic checkpoint."""

    if not path.exists():
        return
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retained = [row for row in rows if int(row.get("epoch", -1)) <= checkpoint_epoch]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in retained:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def decode_pointwise_values(
    normalized_values: torch.Tensor,
    indices: torch.Tensor,
    output_normalizer: Any,
) -> torch.Tensor:
    """Decode pointwise-normalized values at selected spatial indices."""

    if normalized_values.ndim != 3 or normalized_values.shape[-1] != 1:
        raise ValueError("normalized_values must have shape [batch, points, 1]")
    if indices.shape != normalized_values.shape[:2]:
        raise ValueError("indices must have shape [batch, points]")
    flattened_mean = output_normalizer.mean.reshape(-1)
    flattened_std = output_normalizer.std.reshape(-1)
    sampled_mean = flattened_mean[indices][..., None]
    sampled_std = flattened_std[indices][..., None]
    return normalized_values * (sampled_std + output_normalizer.eps) + sampled_mean


__all__ = [
    "count_trainable_parameters",
    "decode_pointwise_values",
    "package_source_fingerprint",
    "reconcile_metrics",
    "source_tree_fingerprint",
    "synchronize",
]

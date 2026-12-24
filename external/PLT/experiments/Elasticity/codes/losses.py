"""Published Elasticity relative-L2 metric."""

from __future__ import annotations

import torch


def per_sample_relative_l2(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    batch = prediction.shape[0]
    numerator = torch.linalg.vector_norm(
        (prediction - target).reshape(batch, -1), dim=1
    )
    denominator = torch.linalg.vector_norm(target.reshape(batch, -1), dim=1)
    return numerator / denominator


__all__ = ["per_sample_relative_l2"]

"""Shared adapter contract for one controlled training-step profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class ProfileBatch:
    """One deterministic point cloud and its fixed sampled rows."""

    source_coordinates: torch.Tensor
    source_values: torch.Tensor
    source_weights: torch.Tensor
    query_indices: torch.Tensor
    source_center_indices: torch.Tensor
    global_source_indices: torch.Tensor
    source_neighbors: torch.Tensor
    query_neighbors: torch.Tensor
    upt_center_indices: torch.Tensor
    upt_neighbors: torch.Tensor
    target: torch.Tensor

    @property
    def points(self) -> int:
        return int(self.source_coordinates.shape[1])

    @property
    def queries(self) -> int:
        return int(self.query_indices.shape[1])

    def to(self, device: torch.device) -> "ProfileBatch":
        return type(self)(
            **{
                name: value.to(device=device, non_blocking=True)
                for name, value in self.__dict__.items()
            }
        )


class ProfileAdapter(nn.Module):
    """Uniform wrapper around a model's point-cloud forward pass."""

    implementation: str = "unspecified"

    def forward(self, batch: ProfileBatch) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def training_loss(self, prediction: torch.Tensor, batch: ProfileBatch) -> torch.Tensor:
        """Default supervised objective; JEPA adapters also include latent losses."""
        return torch.nn.functional.mse_loss(prediction, batch.target)

    def supplemental_training_flops(self, batch: ProfileBatch) -> int:
        """FLOPs invisible to PyTorch's dispatcher-based counter."""

        return 0

    def profile_metadata(self, batch: ProfileBatch) -> dict[str, Any]:
        return {"implementation": self.implementation}


def trainable_parameters(module: nn.Module) -> int:
    return sum(value.numel() for value in module.parameters() if value.requires_grad)


__all__ = ["ProfileAdapter", "ProfileBatch", "trainable_parameters"]

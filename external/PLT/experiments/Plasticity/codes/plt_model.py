"""Time conditioning and PLT model construction for Plasticity."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pointset_transformer import BoxDomain
from pointset_transformer import PLT
from experiments.common import (
    build_plt,
    count_trainable_parameters,
    package_source_fingerprint,
    source_tree_fingerprint,
)


class ScalarTimeEncoder(nn.Module):
    """Encode normalized continuous query time with Fourier features and an MLP."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        frequencies: int = 32,
        max_frequency: float = 32.0,
    ) -> None:
        super().__init__()
        if embedding_dim < 1 or frequencies < 1 or max_frequency <= 0.0:
            raise ValueError("Invalid scalar-time encoder dimensions")
        frequency_values = torch.exp(
            torch.linspace(0.0, math.log(float(max_frequency)), frequencies)
        )
        self.register_buffer("frequencies", frequency_values, persistent=True)
        feature_dim = 1 + 2 * frequencies
        self.network = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        if time.ndim == 1:
            time = time[:, None]
        if time.ndim != 2 or time.shape[1] != 1:
            raise ValueError("query time must have shape [batch, 1]")
        angles = 2.0 * math.pi * time * self.frequencies[None].to(time)
        features = torch.cat((time, angles.sin(), angles.cos()), dim=-1)
        return self.network(features)


def experiment_source_fingerprint() -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[3]
    return source_tree_fingerprint(
        (
            repository_root / "experiments" / "common",
            repository_root / "experiments" / "structured_common",
            repository_root / "experiments" / "Plasticity" / "codes",
        ),
        relative_to=repository_root,
    )


def build_model(model_config: Mapping[str, Any]) -> PLT:
    encoder = ScalarTimeEncoder(
        int(model_config["condition_embedding_dim"]),
        frequencies=int(model_config["condition_fourier_frequencies"]),
        max_frequency=float(model_config["condition_max_frequency"]),
    )
    return build_plt(
        model_config,
        domain=BoxDomain.unit(2, periodic=False),
        condition_encoder=encoder,
    )


__all__ = [
    "ScalarTimeEncoder", "build_model", "count_trainable_parameters",
    "experiment_source_fingerprint", "package_source_fingerprint",
]

"""Optional external condition encoders for adaptive normalization."""

from __future__ import annotations

import torch
from torch import nn


class ConditionEmbedding(nn.Module):
    """Validate and optionally encode one condition vector per field."""

    def __init__(
        self,
        *,
        mode: str = "none",
        embedding_dim: int | None = None,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        mode = str(mode).lower()
        if mode not in {"none", "zero_adanorm"}:
            raise ValueError("conditioning must be 'none' or 'zero_adanorm'")
        if mode == "zero_adanorm" and (
            embedding_dim is None or int(embedding_dim) < 1
        ):
            raise ValueError(
                "zero_adanorm requires a positive condition_embedding_dim"
            )
        self.mode = mode
        self.embedding_dim = (
            None if embedding_dim is None else int(embedding_dim)
        )
        self.encoder = encoder

    @property
    def enabled(self) -> bool:
        return self.mode == "zero_adanorm"

    def forward(self, condition: torch.Tensor | None) -> torch.Tensor | None:
        if not self.enabled:
            if condition is not None:
                raise ValueError(
                    "condition was supplied but conditioning='none'"
                )
            return None
        if condition is None:
            raise ValueError(
                "condition is required when conditioning='zero_adanorm'"
            )
        if condition.ndim == 1:
            condition = condition[:, None]
        if condition.ndim != 2:
            raise ValueError(
                "condition must have shape [batch, condition_features]"
            )
        embedding = (
            self.encoder(condition) if self.encoder is not None else condition
        )
        if embedding.ndim != 2 or embedding.shape[-1] != self.embedding_dim:
            raise ValueError(
                "condition encoder must return "
                f"[batch, {self.embedding_dim}], got {tuple(embedding.shape)}"
            )
        return embedding


__all__ = ["ConditionEmbedding"]

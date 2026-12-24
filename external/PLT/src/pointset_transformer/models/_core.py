"""PLT source encoding, query decoding, and memory-efficient execution."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..compaction import build_active_source_plan, select_query_rows
from ..conditioning import ConditionEmbedding
from ..csr_attention import csr_weighted_attention
from ..domains import BoxDomain
from ..geometry import (
    BatchedRaggedNeighborhood,
    Neighborhood,
    build_neighborhood,
    gather_neighbors,
    neighborhood_to_batched_csr,
)
from .common import (
    ContinuousSincosEmbedding,
    WeightEstimatorMixin,
    batch_mask,
    expand_batch,
    point_tensor,
    resolve_domain,
)


class LocalSourceAttention(nn.Module):
    """Local attention from center states to neighboring source states.

    Queries, keys, and values share one projection matrix. Query/key and value
    widths are configured independently. Quadrature weights enter the local
    softmax.
    """

    def __init__(
        self,
        channels: int,
        heads: int,
        spatial_dim: int,
        *,
        qk_channels: int,
        relative_hidden_channels: int = 32,
        dropout: float = 0.0,
        normalization: str = "softmax",
        attention_backend: str = "padded",
    ) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        if qk_channels < heads or qk_channels % heads:
            raise ValueError("qk_channels must be positive and divisible by heads")
        if spatial_dim not in {1, 2, 3}:
            raise ValueError("spatial_dim must be 1, 2, or 3")
        normalization = str(normalization).lower()
        if normalization not in {"softmax", "integral"}:
            raise ValueError("normalization must be 'softmax' or 'integral'")
        attention_backend = str(attention_backend).lower()
        if attention_backend not in {"padded", "csr", "csr_fused"}:
            raise ValueError(
                "attention_backend must be 'padded', 'csr', or 'csr_fused'"
            )
        self.channels = int(channels)
        self.heads = int(heads)
        self.spatial_dim = int(spatial_dim)
        self.qk_channels = int(qk_channels)
        self.qk_head_channels = self.qk_channels // self.heads
        self.value_head_channels = self.channels // self.heads
        self.scale = self.qk_head_channels**-0.5
        self.normalization = normalization
        self.attention_backend = attention_backend
        self.resolved_attention_backend: str | None = None

        # Project Q, K, and V together. Adjacent K/V channels allow their
        # neighborhood features to be gathered in one operation.
        self.to_query_key_value = nn.Linear(
            channels, 2 * self.qk_channels + channels
        )
        self.relative_bias = nn.Sequential(
            nn.Linear(spatial_dim + 1, relative_hidden_channels),
            nn.GELU(),
            nn.Linear(relative_hidden_channels, heads),
        )
        self.output = nn.Linear(channels, channels)
        self.attention_dropout = (
            nn.Identity() if dropout == 0.0 else nn.Dropout(dropout)
        )
        self.output_dropout = (
            nn.Identity() if dropout == 0.0 else nn.Dropout(dropout)
        )

    def _relative_bias(
        self,
        geometry: Neighborhood,
        *,
        start: int,
        stop: int,
        batch_size: int,
    ) -> torch.Tensor:
        if (
            geometry.unique_relative_features is not None
            and geometry.relative_indices is not None
        ):
            table_features = geometry.unique_relative_features
            if table_features.ndim != 3 or table_features.shape[0] != 1:
                raise ValueError(
                    "unique_relative_features must have shape [1, offsets, features]"
                )
            table = self.relative_bias(table_features[0])
            relative_indices = geometry.relative_indices[:, start:stop]
            if relative_indices.shape[0] == 1 and batch_size > 1:
                relative_indices = relative_indices.expand(batch_size, -1, -1)
            return table[relative_indices].permute(0, 3, 1, 2)
        relative = geometry.relative_features[:, start:stop]
        if relative.shape[0] == 1 and batch_size > 1:
            relative = relative.expand(batch_size, -1, -1, -1)
        return self.relative_bias(relative).permute(0, 3, 1, 2)

    def forward(
        self,
        hidden: torch.Tensor,
        geometry: Neighborhood | BatchedRaggedNeighborhood,
        *,
        query_indices: torch.Tensor | None = None,
        query_chunk_size: int | None = None,
        project_queries_once: bool = False,
        project_output: bool = True,
        prepared_projection: torch.Tensor | None = None,
        prepared_relative_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prepared_relative_bias is not None and not isinstance(geometry, BatchedRaggedNeighborhood):
            raise ValueError("prepared_relative_bias requires CSR geometry")
        if hidden.ndim != 3 or hidden.shape[-1] != self.channels:
            raise ValueError("hidden must have shape [batch, points, channels]")
        batch_size, n_points, _ = hidden.shape
        if query_indices is None:
            n_queries = n_points
            if geometry.n_queries != n_points:
                raise ValueError("geometry must contain one query per hidden point")
        else:
            query_indices = torch.as_tensor(
                query_indices, dtype=torch.long, device=hidden.device
            )
            if query_indices.ndim == 1:
                query_indices = query_indices[None]
            if query_indices.shape[0] == 1 and batch_size > 1:
                query_indices = query_indices.expand(batch_size, -1)
            if query_indices.ndim != 2 or query_indices.shape[0] != batch_size:
                raise ValueError(
                    "query_indices must have shape [batch or 1, queries]"
                )
            if bool(((query_indices < 0) | (query_indices >= n_points)).any()):
                raise ValueError("query_indices are out of bounds")
            n_queries = int(query_indices.shape[1])
            if geometry.n_queries != n_queries:
                raise ValueError(
                    "geometry query count must match query_indices"
                )

        def select_queries(values: torch.Tensor) -> torch.Tensor:
            if query_indices is None:
                return values
            return values.gather(
                1,
                query_indices[..., None].expand(
                    -1, -1, values.shape[-1]
                ),
            )

        if query_indices is None or project_queries_once or prepared_projection is not None:
            projected = (
                self.to_query_key_value(hidden)
                if prepared_projection is None else prepared_projection
            )
            if projected.shape != (batch_size, n_points, 2 * self.qk_channels + self.channels):
                raise ValueError("prepared self-attention projection has inconsistent shape")
            query, key, value = projected.split(
                (self.qk_channels, self.qk_channels, self.channels),
                dim=-1,
            )
            query = select_queries(query)
        else:
            projection = self.to_query_key_value
            query = F.linear(
                select_queries(hidden),
                projection.weight[: self.qk_channels],
                projection.bias[: self.qk_channels],
            )
            key_value = F.linear(
                hidden,
                projection.weight[self.qk_channels :],
                projection.bias[self.qk_channels :],
            )
            key, value = key_value.split(
                (self.qk_channels, self.channels), dim=-1
            )

        if isinstance(geometry, BatchedRaggedNeighborhood):
            if (
                geometry.batch_size != batch_size
                or geometry.sources_per_batch != n_points
                or geometry.queries_per_batch != n_queries
            ):
                raise ValueError(
                    "CSR geometry is inconsistent with the hidden point cloud"
                )
            query = query.reshape(
                geometry.n_flat_queries,
                self.heads,
                self.qk_head_channels,
            )
            key = key.reshape(
                geometry.n_flat_sources,
                self.heads,
                self.qk_head_channels,
            )
            value = value.reshape(
                geometry.n_flat_sources,
                self.heads,
                self.value_head_channels,
            )
            if prepared_relative_bias is not None:
                bias = prepared_relative_bias
            elif geometry.unique_relative_features is None:
                bias = self.relative_bias(geometry.relative_features)
            else:
                if geometry.relative_indices is None:
                    raise ValueError(
                        "compressed relative features require relative_indices"
                    )
                bias = self.relative_bias(geometry.unique_relative_features)
            update, resolved = csr_weighted_attention(
                query,
                key,
                value,
                geometry,
                bias,
                scale=self.scale,
                normalization=self.normalization,
                dropout_p=(
                    0.0
                    if isinstance(self.attention_dropout, nn.Identity)
                    else float(self.attention_dropout.p)
                ),
                training=self.training,
                prefer_fused=self.attention_backend == "csr_fused",
            )
            self.resolved_attention_backend = resolved
            update = update.reshape(batch_size, n_queries, self.channels)
            if project_output:
                update = self.output_dropout(self.output(update))
            return update * geometry.query_mask[..., None]

        self.resolved_attention_backend = "padded"

        query = query.reshape(
            batch_size, n_queries, self.heads, self.qk_head_channels
        )
        key_value = torch.cat((key, value), dim=-1)
        chunk_size = n_queries if query_chunk_size is None else max(
            1, int(query_chunk_size)
        )
        raw_updates: list[torch.Tensor] = []
        for start in range(0, n_queries, chunk_size):
            stop = min(n_queries, start + chunk_size)
            indices = geometry.source_indices[:, start:stop]
            neighbors = gather_neighbors(key_value, indices)
            key, value = neighbors.split(
                (self.qk_channels, self.channels), dim=-1
            )
            key = key.reshape(
                batch_size,
                stop - start,
                geometry.n_neighbors,
                self.heads,
                self.qk_head_channels,
            )
            value = value.reshape(
                batch_size,
                stop - start,
                geometry.n_neighbors,
                self.heads,
                self.value_head_channels,
            )
            logits = torch.einsum(
                "bqhd,bqkhd->bhqk", query[:, start:stop], key
            ) * self.scale
            logits = logits + self._relative_bias(
                geometry,
                start=start,
                stop=stop,
                batch_size=batch_size,
            )
            valid = geometry.valid_mask[:, None, start:stop]
            if valid.shape[0] == 1 and batch_size > 1:
                valid = valid.expand(batch_size, -1, -1, -1)
            log_weights = geometry.log_weights[:, None, start:stop]
            if log_weights.shape[0] == 1 and batch_size > 1:
                log_weights = log_weights.expand(batch_size, -1, -1, -1)
            if self.normalization == "softmax":
                weighted_logits = (logits + log_weights).masked_fill(
                    ~valid, torch.finfo(logits.dtype).min
                )
                coefficients = weighted_logits.softmax(dim=-1)
                coefficients = torch.where(
                    valid, coefficients, torch.zeros_like(coefficients)
                )
            else:
                coefficients = torch.tanh(logits) * log_weights.exp() * valid
            coefficients = self.attention_dropout(coefficients)
            update = torch.einsum(
                "bhqk,bqkhd->bqhd", coefficients, value
            ).reshape(batch_size, stop - start, self.channels)
            raw_updates.append(update)

        update = torch.cat(raw_updates, dim=1)
        if project_output:
            update = self.output_dropout(self.output(update))
        query_mask = geometry.query_mask
        if query_mask.shape[0] == 1 and batch_size > 1:
            query_mask = query_mask.expand(batch_size, -1)
        return update * query_mask[..., None]


class LocalQueryAttention(nn.Module):
    """Local cross-attention from output queries to encoded centers.

    Source and query point counts are independent. The CSR path indexes
    encoded center features directly for each query neighborhood.
    """

    def __init__(
        self,
        channels: int,
        heads: int,
        spatial_dim: int,
        *,
        qk_channels: int,
        relative_hidden_channels: int = 32,
        dropout: float = 0.0,
        normalization: str = "softmax",
        attention_backend: str = "padded",
    ) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        if qk_channels < heads or qk_channels % heads:
            raise ValueError("qk_channels must be positive and divisible by heads")
        if spatial_dim not in {1, 2, 3}:
            raise ValueError("spatial_dim must be 1, 2, or 3")
        normalization = str(normalization).lower()
        if normalization not in {"softmax", "integral"}:
            raise ValueError("normalization must be 'softmax' or 'integral'")
        attention_backend = str(attention_backend).lower()
        if attention_backend not in {"padded", "csr", "csr_fused"}:
            raise ValueError(
                "attention_backend must be 'padded', 'csr', or 'csr_fused'"
            )
        self.channels = int(channels)
        self.heads = int(heads)
        self.spatial_dim = int(spatial_dim)
        self.qk_channels = int(qk_channels)
        self.qk_head_channels = self.qk_channels // self.heads
        self.value_head_channels = self.channels // self.heads
        self.scale = self.qk_head_channels**-0.5
        self.normalization = normalization
        self.attention_backend = attention_backend
        self.resolved_attention_backend: str | None = None

        self.to_query = nn.Linear(channels, self.qk_channels)
        self.to_key_value = nn.Linear(
            channels, self.qk_channels + channels
        )
        self.relative_bias = nn.Sequential(
            nn.Linear(spatial_dim + 1, relative_hidden_channels),
            nn.GELU(),
            nn.Linear(relative_hidden_channels, heads),
        )
        self.output = nn.Linear(channels, channels)
        self.attention_dropout = (
            nn.Identity() if dropout == 0.0 else nn.Dropout(dropout)
        )
        self.output_dropout = (
            nn.Identity() if dropout == 0.0 else nn.Dropout(dropout)
        )

    def _padded_relative_bias(
        self,
        geometry: Neighborhood,
        *,
        start: int,
        stop: int,
        batch_size: int,
    ) -> torch.Tensor:
        if (
            geometry.unique_relative_features is not None
            and geometry.relative_indices is not None
        ):
            table_features = geometry.unique_relative_features
            if table_features.ndim == 3 and table_features.shape[0] == 1:
                table_features = table_features[0]
            table = self.relative_bias(table_features)
            relative_indices = geometry.relative_indices[:, start:stop]
            if relative_indices.shape[0] == 1 and batch_size > 1:
                relative_indices = relative_indices.expand(batch_size, -1, -1)
            return table[relative_indices].permute(0, 3, 1, 2)
        relative = geometry.relative_features[:, start:stop]
        if relative.shape[0] == 1 and batch_size > 1:
            relative = relative.expand(batch_size, -1, -1, -1)
        return self.relative_bias(relative).permute(0, 3, 1, 2)

    def forward(
        self,
        query_hidden: torch.Tensor,
        source_hidden: torch.Tensor | None,
        geometry: Neighborhood | BatchedRaggedNeighborhood,
        *,
        query_chunk_size: int | None = None,
        prepared_key_value: torch.Tensor | None = None,
        prepared_relative_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prepared_relative_bias is not None and not isinstance(geometry, BatchedRaggedNeighborhood):
            raise ValueError("prepared_relative_bias requires CSR geometry")
        if query_hidden.ndim != 3 or query_hidden.shape[-1] != self.channels:
            raise ValueError(
                "query_hidden must have shape [batch, queries, channels]"
            )
        if prepared_key_value is None and (
            source_hidden is None or source_hidden.ndim != 3
            or source_hidden.shape[-1] != self.channels
        ):
            raise ValueError(
                "source_hidden must have shape [batch, sources, channels]"
            )
        batch_size, n_queries, _ = query_hidden.shape
        if prepared_key_value is None and source_hidden.shape[0] != batch_size:
            raise ValueError("source and query batch sizes must match")
        if geometry.n_queries != n_queries:
            raise ValueError("geometry query count is inconsistent")

        query = self.to_query(query_hidden).reshape(
            batch_size * n_queries, self.heads, self.qk_head_channels
        )
        key_value = (
            self.to_key_value(source_hidden)
            if prepared_key_value is None else prepared_key_value
        )
        if (key_value.ndim != 3 or key_value.shape[0] != batch_size
                or key_value.shape[-1] != self.qk_channels + self.channels):
            raise ValueError("prepared keys/values have inconsistent shape")
        n_sources = key_value.shape[1]

        if isinstance(geometry, BatchedRaggedNeighborhood):
            if (
                geometry.batch_size != batch_size
                or geometry.queries_per_batch != n_queries
                or geometry.sources_per_batch != n_sources
            ):
                raise ValueError(
                    "CSR geometry is inconsistent with source/query point clouds"
                )
            key, value = key_value.reshape(
                geometry.n_flat_sources,
                self.qk_channels + self.channels,
            ).split((self.qk_channels, self.channels), dim=-1)
            key = key.reshape(
                geometry.n_flat_sources,
                self.heads,
                self.qk_head_channels,
            )
            value = value.reshape(
                geometry.n_flat_sources,
                self.heads,
                self.value_head_channels,
            )
            if prepared_relative_bias is not None:
                bias = prepared_relative_bias
            elif geometry.unique_relative_features is None:
                bias = self.relative_bias(geometry.relative_features)
            else:
                if geometry.relative_indices is None:
                    raise ValueError(
                        "compressed relative features require relative_indices"
                    )
                bias = self.relative_bias(geometry.unique_relative_features)
            update, resolved = csr_weighted_attention(
                query,
                key,
                value,
                geometry,
                bias,
                scale=self.scale,
                normalization=self.normalization,
                dropout_p=(
                    0.0
                    if isinstance(self.attention_dropout, nn.Identity)
                    else float(self.attention_dropout.p)
                ),
                training=self.training,
                prefer_fused=self.attention_backend == "csr_fused",
            )
            self.resolved_attention_backend = resolved
            update = update.reshape(batch_size, n_queries, self.channels)
            return self.output_dropout(self.output(update)) * (
                geometry.query_mask[..., None]
            )

        self.resolved_attention_backend = "padded"
        query = query.reshape(
            batch_size, n_queries, self.heads, self.qk_head_channels
        )
        chunk_size = n_queries if query_chunk_size is None else max(
            1, int(query_chunk_size)
        )
        raw_updates: list[torch.Tensor] = []
        for start in range(0, n_queries, chunk_size):
            stop = min(n_queries, start + chunk_size)
            indices = geometry.source_indices[:, start:stop]
            neighbors = gather_neighbors(key_value, indices)
            key, value = neighbors.split(
                (self.qk_channels, self.channels), dim=-1
            )
            key = key.reshape(
                batch_size,
                stop - start,
                geometry.n_neighbors,
                self.heads,
                self.qk_head_channels,
            )
            value = value.reshape(
                batch_size,
                stop - start,
                geometry.n_neighbors,
                self.heads,
                self.value_head_channels,
            )
            logits = torch.einsum(
                "bqhd,bqkhd->bhqk", query[:, start:stop], key
            ) * self.scale
            logits = logits + self._padded_relative_bias(
                geometry,
                start=start,
                stop=stop,
                batch_size=batch_size,
            )
            valid = geometry.valid_mask[:, None, start:stop]
            log_weights = geometry.log_weights[:, None, start:stop]
            if valid.shape[0] == 1 and batch_size > 1:
                valid = valid.expand(batch_size, -1, -1, -1)
                log_weights = log_weights.expand(batch_size, -1, -1, -1)
            if self.normalization == "softmax":
                weighted_logits = (logits + log_weights).masked_fill(
                    ~valid, torch.finfo(logits.dtype).min
                )
                coefficients = weighted_logits.softmax(dim=-1)
                coefficients = torch.where(
                    valid, coefficients, torch.zeros_like(coefficients)
                )
            else:
                coefficients = torch.tanh(logits) * log_weights.exp() * valid
            coefficients = self.attention_dropout(coefficients)
            raw_updates.append(
                torch.einsum(
                    "bhqk,bqkhd->bqhd", coefficients, value
                ).reshape(batch_size, stop - start, self.channels)
            )
        update = self.output_dropout(self.output(torch.cat(raw_updates, dim=1)))
        query_mask = geometry.query_mask
        if query_mask.shape[0] == 1 and batch_size > 1:
            query_mask = query_mask.expand(batch_size, -1)
        return update * query_mask[..., None]


class QuadratureGlobalMixer(nn.Module):
    """Global communication through quadrature-weighted token pooling."""

    def __init__(
        self,
        channels: int,
        tokens: int,
        *,
        weighting: str = "quadrature",
    ) -> None:
        super().__init__()
        if tokens < 1:
            raise ValueError("tokens must be positive")
        weighting = str(weighting).lower()
        if weighting not in {"quadrature", "uniform"}:
            raise ValueError("weighting must be 'quadrature' or 'uniform'")
        self.channels = int(channels)
        self.tokens = int(tokens)
        self.weighting = weighting
        self.source_scores = nn.Linear(channels, tokens)
        self.query_scores = nn.Linear(channels, tokens)
        self.channel_scale = nn.Parameter(torch.ones(channels))

    def forward(
        self,
        hidden: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = self.source_scores(hidden)
        if self.weighting == "quadrature":
            scores = scores + weights.clamp_min(
                torch.finfo(weights.dtype).tiny
            ).log()[..., None]
        scores = scores.masked_fill(
            ~mask[..., None], torch.finfo(scores.dtype).min
        )
        source_coefficients = scores.softmax(dim=1)
        source_coefficients = torch.where(
            mask[..., None], source_coefficients, torch.zeros_like(source_coefficients)
        )
        tokens = torch.einsum("bnt,bnc->btc", source_coefficients, hidden)
        query_coefficients = self.query_scores(hidden).softmax(dim=-1)
        update = torch.einsum("bnt,btc->bnc", query_coefficients, tokens)
        return update * self.channel_scale * mask[..., None]

    def forward_cross(
        self,
        source_hidden: torch.Tensor | None,
        query_hidden: torch.Tensor,
        source_weights: torch.Tensor,
        source_mask: torch.Tensor,
        query_mask: torch.Tensor,
        *,
        prepared_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mix pooled global tokens into the supplied query states."""

        tokens = (
            self.pool_source(source_hidden, source_weights, source_mask)
            if prepared_tokens is None else prepared_tokens
        )
        query_coefficients = self.query_scores(query_hidden).softmax(dim=-1)
        update = torch.einsum("bqt,btc->bqc", query_coefficients, tokens)
        return update * self.channel_scale * query_mask[..., None]

    def pool_source(
        self, source_hidden: torch.Tensor, source_weights: torch.Tensor,
        source_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool query-independent global tokens from the supplied sources."""

        scores = self.source_scores(source_hidden)
        if self.weighting == "quadrature":
            scores = scores + source_weights.clamp_min(
                torch.finfo(source_weights.dtype).tiny
            ).log()[..., None]
        scores = scores.masked_fill(
            ~source_mask[..., None], torch.finfo(scores.dtype).min
        )
        source_coefficients = scores.softmax(dim=1)
        source_coefficients = torch.where(
            source_mask[..., None],
            source_coefficients,
            torch.zeros_like(source_coefficients),
        )
        return torch.einsum(
            "bst,bsc->btc", source_coefficients, source_hidden
        )


def _gather_global_sources(
    hidden: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather a shared source subset used only by the global mixer."""

    indices = torch.as_tensor(indices, dtype=torch.long, device=hidden.device)
    if indices.ndim == 1:
        indices = indices[None]
    if indices.shape[0] == 1 and hidden.shape[0] > 1:
        indices = indices.expand(hidden.shape[0], -1)
    if indices.ndim != 2 or indices.shape[0] != hidden.shape[0]:
        raise ValueError(
            "global_source_indices must have shape [batch or 1, sources]"
        )
    gather_hidden = indices[..., None].expand(-1, -1, hidden.shape[-1])
    return (
        hidden.gather(1, gather_hidden),
        weights.gather(1, indices),
        mask.gather(1, indices),
    )


class _SourceBlock(nn.Module):
    """PLT encoder block with local attention, global mixing, and an MLP."""

    def __init__(
        self,
        channels: int,
        heads: int,
        spatial_dim: int,
        *,
        qk_channels: int,
        condition_embedding_dim: int | None = None,
        conditioning: str = "none",
        global_tokens: int = 0,
        global_weighting: str = "quadrature",
        mlp_ratio: float = 1.0,
        relative_hidden_channels: int = 32,
        dropout: float = 0.0,
        attention_normalization: str = "softmax",
        attention_backend: str = "padded",
    ) -> None:
        super().__init__()
        conditioning = str(conditioning).lower()
        if conditioning not in {"none", "zero_adanorm"}:
            raise ValueError("conditioning must be 'none' or 'zero_adanorm'")
        if conditioning == "zero_adanorm" and condition_embedding_dim is None:
            raise ValueError("zero_adanorm requires condition_embedding_dim")
        hidden_channels = round(channels * mlp_ratio)
        if hidden_channels < 1:
            raise ValueError("mlp_ratio produces an empty hidden layer")
        self.conditioning = conditioning
        self.attention_norm = nn.LayerNorm(
            channels, elementwise_affine=conditioning == "none"
        )
        self.local_attention = LocalSourceAttention(
            channels,
            heads,
            spatial_dim,
            qk_channels=qk_channels,
            relative_hidden_channels=relative_hidden_channels,
            dropout=dropout,
            normalization=attention_normalization,
            attention_backend=attention_backend,
        )
        self.global_mixer = (
            QuadratureGlobalMixer(
                channels, global_tokens, weighting=global_weighting
            )
            if global_tokens > 0
            else None
        )
        self.mlp_norm = nn.LayerNorm(
            channels, elementwise_affine=conditioning == "none"
        )
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
        )
        self.modulation = None
        if conditioning == "zero_adanorm":
            self.modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(int(condition_embedding_dim), 6 * channels),
            )
            nn.init.zeros_(self.modulation[-1].weight)
            nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self,
        hidden: torch.Tensor,
        geometry: Neighborhood | BatchedRaggedNeighborhood,
        *,
        weights: torch.Tensor,
        mask: torch.Tensor,
        center_indices: torch.Tensor | None = None,
        global_source_indices: torch.Tensor | None = None,
        condition_embedding: torch.Tensor | None = None,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor:
        normalized = self.attention_norm(hidden)
        if self.conditioning == "zero_adanorm":
            if condition_embedding is None or self.modulation is None:
                raise ValueError("condition embedding is required by this block")
            (
                shift_attention,
                scale_attention,
                gate_attention,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.modulation(condition_embedding).chunk(6, dim=-1)
            normalized = (
                normalized * (1.0 + scale_attention[:, None])
                + shift_attention[:, None]
            )
        if center_indices is not None:
            center_indices = torch.as_tensor(
                center_indices, dtype=torch.long, device=hidden.device
            )
            if center_indices.ndim == 1:
                center_indices = center_indices[None]
            if center_indices.shape[0] == 1 and hidden.shape[0] > 1:
                center_indices = center_indices.expand(hidden.shape[0], -1)
            if center_indices.ndim != 2 or center_indices.shape[0] != hidden.shape[0]:
                raise ValueError(
                    "center_indices must have shape [batch or 1, centers]"
                )
            gather_hidden = center_indices[..., None].expand(
                -1, -1, hidden.shape[-1]
            )
            selected_hidden = hidden.gather(1, gather_hidden)
            selected_normalized = normalized.gather(1, gather_hidden)
            selected_mask = mask.gather(1, center_indices)
            update = self.local_attention(
                normalized,
                geometry,
                query_indices=center_indices,
                query_chunk_size=query_chunk_size,
            )
            if self.global_mixer is not None:
                global_source = normalized
                global_weights = weights
                global_mask = mask
                if global_source_indices is not None:
                    global_source, global_weights, global_mask = (
                        _gather_global_sources(
                            normalized,
                            weights,
                            mask,
                            global_source_indices,
                        )
                    )
                update = update + self.global_mixer.forward_cross(
                    global_source,
                    selected_normalized,
                    global_weights,
                    global_mask,
                    selected_mask,
                )
            if self.conditioning == "zero_adanorm":
                selected_hidden = (
                    selected_hidden + gate_attention[:, None] * update
                )
                normalized_mlp = self.mlp_norm(selected_hidden)
                normalized_mlp = (
                    normalized_mlp * (1.0 + scale_mlp[:, None])
                    + shift_mlp[:, None]
                )
                selected_hidden = (
                    selected_hidden
                    + gate_mlp[:, None] * self.mlp(normalized_mlp)
                )
            else:
                selected_hidden = selected_hidden + update
                selected_hidden = selected_hidden + self.mlp(
                    self.mlp_norm(selected_hidden)
                )
            selected_hidden = selected_hidden * selected_mask[..., None]
            hidden = hidden.scatter(1, gather_hidden, selected_hidden)
            return hidden * mask[..., None]

        update = self.local_attention(
            normalized, geometry, query_chunk_size=query_chunk_size
        )
        if self.global_mixer is not None:
            if global_source_indices is None:
                update = update + self.global_mixer(normalized, weights, mask)
            else:
                global_source, global_weights, global_mask = (
                    _gather_global_sources(
                        normalized,
                        weights,
                        mask,
                        global_source_indices,
                    )
                )
                update = update + self.global_mixer.forward_cross(
                    global_source,
                    normalized,
                    global_weights,
                    global_mask,
                    mask,
                )
        if self.conditioning == "zero_adanorm":
            hidden = hidden + gate_attention[:, None] * update
            normalized_mlp = self.mlp_norm(hidden)
            normalized_mlp = (
                normalized_mlp * (1.0 + scale_mlp[:, None])
                + shift_mlp[:, None]
            )
            hidden = hidden + gate_mlp[:, None] * self.mlp(normalized_mlp)
        else:
            hidden = hidden + update
            hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return hidden * mask[..., None]


@dataclass(frozen=True)
class _PreparedDecoderSource:
    """Per-layer source context scoped to one forward pass."""

    key_value: torch.Tensor
    global_tokens: torch.Tensor | None
    modulation: tuple[torch.Tensor, ...] | None


class _SourceQueryCoreBlock(nn.Module):
    """PLT decoder block with independent query updates."""

    def __init__(
        self,
        channels: int,
        heads: int,
        spatial_dim: int,
        *,
        qk_channels: int,
        condition_embedding_dim: int | None = None,
        conditioning: str = "none",
        global_tokens: int = 0,
        global_weighting: str = "quadrature",
        mlp_ratio: float = 1.0,
        relative_hidden_channels: int = 32,
        dropout: float = 0.0,
        attention_normalization: str = "softmax",
        attention_backend: str = "padded",
    ) -> None:
        super().__init__()
        conditioning = str(conditioning).lower()
        if conditioning not in {"none", "zero_adanorm"}:
            raise ValueError("conditioning must be 'none' or 'zero_adanorm'")
        if conditioning == "zero_adanorm" and condition_embedding_dim is None:
            raise ValueError("zero_adanorm requires condition_embedding_dim")
        hidden_channels = round(channels * mlp_ratio)
        if hidden_channels < 1:
            raise ValueError("mlp_ratio produces an empty hidden layer")
        self.conditioning = conditioning
        self.source_norm = nn.LayerNorm(channels)
        self.query_norm = nn.LayerNorm(
            channels, elementwise_affine=conditioning == "none"
        )
        self.local_attention = LocalQueryAttention(
            channels,
            heads,
            spatial_dim,
            qk_channels=qk_channels,
            relative_hidden_channels=relative_hidden_channels,
            dropout=dropout,
            normalization=attention_normalization,
            attention_backend=attention_backend,
        )
        self.global_mixer = (
            QuadratureGlobalMixer(
                channels, global_tokens, weighting=global_weighting
            )
            if global_tokens > 0
            else None
        )
        self.mlp_norm = nn.LayerNorm(
            channels, elementwise_affine=conditioning == "none"
        )
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
        )
        self.modulation = None
        if conditioning == "zero_adanorm":
            self.modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(int(condition_embedding_dim), 6 * channels),
            )
            nn.init.zeros_(self.modulation[-1].weight)
            nn.init.zeros_(self.modulation[-1].bias)

    def prepare_source(
        self, source_hidden: torch.Tensor, *, source_weights: torch.Tensor,
        source_mask: torch.Tensor, global_source_indices: torch.Tensor | None,
        condition_embedding: torch.Tensor | None,
    ) -> _PreparedDecoderSource:
        """Prepare this layer's source dependencies once for inference chunks."""

        normalized = self.source_norm(source_hidden)
        key_value = self.local_attention.to_key_value(normalized)
        tokens = None
        if self.global_mixer is not None:
            global_source, weights, mask = normalized, source_weights, source_mask
            if global_source_indices is not None:
                global_source, weights, mask = _gather_global_sources(
                    normalized, weights, mask, global_source_indices,
                )
            tokens = self.global_mixer.pool_source(global_source, weights, mask)
        modulation = None
        if self.conditioning == "zero_adanorm":
            if condition_embedding is None or self.modulation is None:
                raise ValueError("condition embedding is required by this block")
            modulation = self.modulation(condition_embedding).chunk(6, dim=-1)
        return _PreparedDecoderSource(key_value, tokens, modulation)

    def forward(
        self,
        query_hidden: torch.Tensor,
        source_hidden: torch.Tensor,
        geometry: Neighborhood | BatchedRaggedNeighborhood,
        *,
        source_weights: torch.Tensor,
        source_mask: torch.Tensor,
        query_mask: torch.Tensor,
        global_source_indices: torch.Tensor | None = None,
        condition_embedding: torch.Tensor | None = None,
        query_chunk_size: int | None = None,
        prepared_source: _PreparedDecoderSource | None = None,
    ) -> torch.Tensor:
        normalized_source = (
            self.source_norm(source_hidden) if prepared_source is None else None
        )
        normalized_query = self.query_norm(query_hidden)
        if self.conditioning == "zero_adanorm":
            if condition_embedding is None or self.modulation is None:
                raise ValueError("condition embedding is required by this block")
            (
                shift_attention,
                scale_attention,
                gate_attention,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = (
                self.modulation(condition_embedding).chunk(6, dim=-1)
                if prepared_source is None else prepared_source.modulation
            )
            normalized_query = (
                normalized_query * (1.0 + scale_attention[:, None])
                + shift_attention[:, None]
            )
        update = self.local_attention(
            normalized_query,
            normalized_source,
            geometry,
            query_chunk_size=query_chunk_size,
            prepared_key_value=(
                None if prepared_source is None else prepared_source.key_value
            ),
        )
        if self.global_mixer is not None:
            global_source = normalized_source
            global_weights = source_weights
            global_mask = source_mask
            if global_source_indices is not None and prepared_source is None:
                global_source, global_weights, global_mask = (
                    _gather_global_sources(
                        normalized_source,
                        source_weights,
                        source_mask,
                        global_source_indices,
                    )
                )
            update = update + self.global_mixer.forward_cross(
                global_source,
                normalized_query,
                global_weights,
                global_mask,
                query_mask,
                prepared_tokens=(
                    None if prepared_source is None else prepared_source.global_tokens
                ),
            )
        if self.conditioning == "zero_adanorm":
            query_hidden = query_hidden + gate_attention[:, None] * update
            normalized_mlp = self.mlp_norm(query_hidden)
            normalized_mlp = (
                normalized_mlp * (1.0 + scale_mlp[:, None])
                + shift_mlp[:, None]
            )
            query_hidden = (
                query_hidden + gate_mlp[:, None] * self.mlp(normalized_mlp)
            )
        else:
            query_hidden = query_hidden + update
            query_hidden = query_hidden + self.mlp(
                self.mlp_norm(query_hidden)
            )
        return query_hidden * query_mask[..., None]


class _SourceQueryCore(nn.Module, WeightEstimatorMixin):
    """Shared source-encoder and independent-query execution primitives.

    PLT compresses fine sources into centers after its first source block.
    Later encoder blocks and the decoder use only the retained centers.
    """

    def __init__(
        self,
        *,
        source_channels: int,
        out_channels: int,
        spatial_dim: int,
        hidden_channels: int = 192,
        layers: int = 4,
        source_layers: int = 4,
        source_processing: str = "center_compress",
        decoder_source_mode: str = "centers",
        heads: int = 4,
        qk_channels: int = 64,
        radius: float = 0.2,
        max_neighbors: int | None = 32,
        global_tokens: int = 4,
        global_every: int = 2,
        global_weighting: str = "quadrature",
        mlp_ratio: float = 1.0,
        relative_hidden_channels: int = 32,
        dropout: float = 0.0,
        attention_normalization: str = "softmax",
        domain: BoxDomain | None = None,
        volume_estimator: str = "auto",
        cutoff_power: float | None = None,
        attention_backend: str = "csr",
        position_encoding: str = "none",
        position_encoding_scale: float = 200.0,
        position_encoding_max_wavelength: float = 10_000.0,
        conditioning: str = "none",
        condition_embedding_dim: int | None = None,
        condition_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if source_channels < 0 or out_channels < 1:
            raise ValueError(
                "source_channels must be non-negative and out_channels positive"
            )
        if layers < 1:
            raise ValueError("layers must be positive")
        if source_layers < 1:
            raise ValueError("source_layers must be positive")
        if global_every < 1:
            raise ValueError("global_every must be positive")
        self.source_channels = int(source_channels)
        self.out_channels = int(out_channels)
        self.spatial_dim = int(spatial_dim)
        self.hidden_channels = int(hidden_channels)
        self.source_layers = int(source_layers)
        self.source_processing = str(source_processing).lower()
        if self.source_processing != "center_compress":
            raise ValueError("PLT requires source_processing='center_compress'")
        self.decoder_source_mode = str(decoder_source_mode).lower()
        if self.decoder_source_mode != "centers":
            raise ValueError("PLT requires decoder_source_mode='centers'")
        self.radius = float(radius)
        self.max_neighbors = max_neighbors
        self.cutoff_power = cutoff_power
        self.attention_backend = str(attention_backend).lower()
        if self.attention_backend not in {"csr", "csr_fused"}:
            raise ValueError("center_compress requires a CSR attention backend")
        self.position_encoding = str(position_encoding).lower()
        if self.position_encoding not in {"none", "sine_cosine"}:
            raise ValueError(
                "position_encoding must be 'none' or 'sine_cosine'"
            )
        self.conditioning = str(conditioning).lower()
        self.condition_embedding = ConditionEmbedding(
            mode=self.conditioning,
            embedding_dim=condition_embedding_dim,
            encoder=condition_encoder,
        )
        self.domain = resolve_domain(domain, spatial_dim)
        self.volume_estimator = volume_estimator
        self._initialize_weight_cache()
        self.source_lift = nn.Linear(
            spatial_dim + source_channels, hidden_channels
        )
        self.query_lift = nn.Linear(spatial_dim, hidden_channels)
        self.position_embedding = (
            ContinuousSincosEmbedding(
                hidden_channels,
                spatial_dim,
                coordinate_scale=position_encoding_scale,
                max_wavelength=position_encoding_max_wavelength,
            )
            if self.position_encoding == "sine_cosine"
            else None
        )
        self.source_blocks = nn.ModuleList(
            _SourceBlock(
                hidden_channels,
                heads,
                spatial_dim,
                qk_channels=qk_channels,
                condition_embedding_dim=condition_embedding_dim,
                conditioning=self.conditioning,
                global_tokens=(
                    global_tokens if block_index % global_every == 0 else 0
                ),
                global_weighting=global_weighting,
                mlp_ratio=mlp_ratio,
                relative_hidden_channels=relative_hidden_channels,
                dropout=dropout,
                attention_normalization=attention_normalization,
                attention_backend=self.attention_backend,
            )
            for block_index in range(source_layers)
        )
        self.blocks = nn.ModuleList(
            _SourceQueryCoreBlock(
                hidden_channels,
                heads,
                spatial_dim,
                qk_channels=qk_channels,
                condition_embedding_dim=condition_embedding_dim,
                conditioning=self.conditioning,
                global_tokens=(
                    global_tokens
                    if (source_layers + block_index) % global_every == 0
                    else 0
                ),
                global_weighting=global_weighting,
                mlp_ratio=mlp_ratio,
                relative_hidden_channels=relative_hidden_channels,
                dropout=dropout,
                attention_normalization=attention_normalization,
                attention_backend=self.attention_backend,
            )
            for block_index in range(layers)
        )
        self.project_norm = nn.LayerNorm(hidden_channels)
        self.project = nn.Linear(hidden_channels, out_channels)

    @property
    def resolved_attention_backends(self) -> tuple[str | None, ...]:
        """Resolved local execution backend for every PLT block."""

        source_backends = tuple(
            block.local_attention.resolved_attention_backend
            for block in self.source_blocks
        )
        cross_backends = tuple(
            block.local_attention.resolved_attention_backend
            for block in self.blocks
        )
        return source_backends + cross_backends

    def _position_features(self, coordinates: torch.Tensor) -> torch.Tensor:
        if self.position_embedding is None:
            return coordinates.new_zeros(
                *coordinates.shape[:-1], self.hidden_channels
            )
        bounds = coordinates.new_tensor(self.domain.bounds)
        lower = bounds[:, 0]
        lengths = bounds[:, 1] - lower
        normalized = (self.domain.wrap(coordinates) - lower) / lengths
        return self.position_embedding(normalized)

    def forward(
        self,
        source_values: torch.Tensor | None,
        source_coordinates: torch.Tensor,
        query_coordinates: torch.Tensor,
        *,
        source_weights: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        query_chunk_size: int | None = None,
        neighborhood: Neighborhood | BatchedRaggedNeighborhood | None = None,
        source_neighborhood: (
            Neighborhood | BatchedRaggedNeighborhood | None
        ) = None,
        center_neighborhood: BatchedRaggedNeighborhood | None = None,
        source_center_indices: torch.Tensor | None = None,
        global_source_indices: torch.Tensor | None = None,
        center_global_source_indices: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
        source_condition: torch.Tensor | None = None,
        query_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source_coordinates = point_tensor(
            source_coordinates,
            name="source_coordinates",
            final_dim=self.spatial_dim,
        )
        query_coordinates = point_tensor(
            query_coordinates,
            name="query_coordinates",
            final_dim=self.spatial_dim,
        )
        if source_values is not None:
            source_values = point_tensor(
                source_values,
                name="source_values",
                final_dim=self.source_channels,
            )
            if source_values.shape[1] != source_coordinates.shape[1]:
                raise ValueError(
                    "source_values and source_coordinates must contain the same points"
                )
        elif self.source_channels != 0:
            raise ValueError("source_values are required when source_channels > 0")

        geometry_batch = 1
        if isinstance(neighborhood, Neighborhood):
            geometry_batch = neighborhood.source_indices.shape[0]
        elif isinstance(neighborhood, BatchedRaggedNeighborhood):
            geometry_batch = neighborhood.batch_size
        batch_size = max(
            source_coordinates.shape[0],
            query_coordinates.shape[0],
            1 if source_values is None else source_values.shape[0],
            geometry_batch,
        )
        source_coordinates = expand_batch(
            source_coordinates, batch_size, name="source_coordinates"
        )
        query_coordinates = expand_batch(
            query_coordinates, batch_size, name="query_coordinates"
        )
        if source_values is not None:
            source_values = expand_batch(
                source_values, batch_size, name="source_values"
            )
        if condition is not None and (
            source_condition is not None or query_condition is not None
        ):
            raise ValueError(
                "condition cannot be combined with source_condition or "
                "query_condition"
            )

        def prepare_condition(
            value: torch.Tensor | None, *, name: str
        ) -> torch.Tensor | None:
            if value is None:
                return None
            if value.ndim == 1:
                value = value[:, None]
            if value.ndim != 2:
                raise ValueError(
                    f"{name} must have shape [batch or 1, condition_features]"
                )
            return expand_batch(
                value.to(
                    device=source_coordinates.device,
                    dtype=source_coordinates.dtype,
                ),
                batch_size,
                name=name,
            )

        if condition is not None:
            shared_condition = prepare_condition(condition, name="condition")
            shared_embedding = self.condition_embedding(shared_condition)
            source_condition_embedding = shared_embedding
            query_condition_embedding = shared_embedding
        elif source_condition is not None or query_condition is not None:
            prepared_source_condition = prepare_condition(
                source_condition, name="source_condition"
            )
            prepared_query_condition = prepare_condition(
                query_condition, name="query_condition"
            )
            if self.source_blocks and prepared_source_condition is None:
                raise ValueError(
                    "source_condition is required when conditioned source "
                    "blocks are present"
                )
            if prepared_query_condition is None:
                raise ValueError(
                    "query_condition is required for conditioned cross blocks"
                )
            source_condition_embedding = (
                None
                if prepared_source_condition is None
                else self.condition_embedding(prepared_source_condition)
            )
            query_condition_embedding = self.condition_embedding(
                prepared_query_condition
            )
        else:
            # Zero-AdaNorm requires a condition,
            # while an unconditioned model accepts no condition at all.
            shared_embedding = self.condition_embedding(None)
            source_condition_embedding = shared_embedding
            query_condition_embedding = shared_embedding
        n_sources = source_coordinates.shape[1]
        n_queries = query_coordinates.shape[1]
        source_mask = batch_mask(
            source_mask,
            batch_size=batch_size,
            n_points=n_sources,
            device=source_coordinates.device,
        )
        query_mask = batch_mask(
            query_mask,
            batch_size=batch_size,
            n_points=n_queries,
            device=query_coordinates.device,
        )
        if global_source_indices is not None:
            global_source_indices = torch.as_tensor(
                global_source_indices,
                dtype=torch.long,
                device=source_coordinates.device,
            )
            if global_source_indices.ndim == 1:
                global_source_indices = global_source_indices[None]
            if (
                global_source_indices.shape[0] == 1
                and batch_size > 1
            ):
                global_source_indices = global_source_indices.expand(
                    batch_size, -1
                )
            if (
                global_source_indices.ndim != 2
                or global_source_indices.shape[0] != batch_size
                or global_source_indices.shape[1] < 1
            ):
                raise ValueError(
                    "global_source_indices must have shape "
                    "[batch or 1, sources] with at least one source"
                )
            if bool(
                (
                    (global_source_indices < 0)
                    | (global_source_indices >= n_sources)
                ).any()
            ):
                raise ValueError("global_source_indices are out of bounds")
        if source_weights is None:
            physical_weights = self._weights(
                source_coordinates, None, source_mask
            )
        else:
            if source_weights.ndim == 1:
                source_weights = source_weights[None]
            if source_weights.shape[0] not in {1, batch_size} or (
                source_weights.shape[1] != n_sources
            ):
                raise ValueError(
                    "source_weights must have shape [batch or 1, sources]"
                )
            physical_weights = source_weights.to(
                device=source_coordinates.device,
                dtype=source_coordinates.dtype,
            ).expand(batch_size, -1) * source_mask

        source_geometry = source_neighborhood
        if source_center_indices is not None and not self.source_blocks:
            raise ValueError(
                "source_center_indices require at least one source block"
            )
        if self.source_blocks:
            if source_center_indices is not None:
                source_center_indices = torch.as_tensor(
                    source_center_indices,
                    dtype=torch.long,
                    device=source_coordinates.device,
                )
                if source_center_indices.ndim == 1:
                    source_center_indices = source_center_indices[None]
                if (
                    source_center_indices.shape[0] == 1
                    and batch_size > 1
                ):
                    source_center_indices = source_center_indices.expand(
                        batch_size, -1
                    )
                if (
                    source_center_indices.ndim != 2
                    or source_center_indices.shape[0] != batch_size
                ):
                    raise ValueError(
                        "source_center_indices must have shape "
                        "[batch or 1, centers]"
                    )
                if bool(
                    (
                        (source_center_indices < 0)
                        | (source_center_indices >= n_sources)
                    ).any()
                ):
                    raise ValueError("source_center_indices are out of bounds")
            if source_geometry is None:
                if source_center_indices is not None:
                    raise ValueError(
                        "source_neighborhood is required when source centers "
                        "are sampled"
                    )
                source_geometry = build_neighborhood(
                    source_coordinates,
                    source_coordinates,
                    physical_weights,
                    domain=self.domain,
                    radius=self.radius,
                    max_neighbors=self.max_neighbors,
                    source_mask=source_mask,
                    query_mask=source_mask,
                    cutoff_power=self.cutoff_power,
                )
            expected_source_queries = (
                n_sources
                if source_center_indices is None
                else int(source_center_indices.shape[1])
            )
            if source_geometry.n_queries != expected_source_queries:
                raise ValueError(
                    "source_neighborhood query count is inconsistent with "
                    "the active source centers"
                )
            if self.attention_backend in {"csr", "csr_fused"}:
                if isinstance(source_geometry, Neighborhood):
                    source_geometry = neighborhood_to_batched_csr(
                        source_geometry,
                        batch_size=batch_size,
                        n_sources=n_sources,
                        compact=self.attention_backend != "csr_fused",
                    )
            elif isinstance(source_geometry, BatchedRaggedNeighborhood):
                raise ValueError(
                    "attention_backend='padded' cannot consume batched CSR "
                    "source geometry"
                )

        decoder_coordinates = source_coordinates
        decoder_weights = physical_weights
        decoder_mask = source_mask
        retain_centers = source_center_indices is not None
        if retain_centers:
            if source_center_indices.shape[1] < 1:
                raise ValueError("center-only decoding requires at least one retained center")
            gather = source_center_indices[..., None].expand(-1, -1, self.spatial_dim)
            decoder_coordinates = source_coordinates.gather(1, gather)
            decoder_weights = physical_weights.gather(1, source_center_indices)
            decoder_mask = source_mask.gather(1, source_center_indices)
        # These indices address retained-center order, not fine-source order.
        # None uses the complete-center global pool.
        if center_global_source_indices is not None:
            center_global_source_indices = torch.as_tensor(
                center_global_source_indices, dtype=torch.long,
                device=source_coordinates.device,
            )
            if center_global_source_indices.ndim == 1:
                center_global_source_indices = center_global_source_indices[None]
            if (center_global_source_indices.ndim != 2
                or center_global_source_indices.shape[0] not in (1, batch_size)
                or center_global_source_indices.shape[1] < 1):
                raise ValueError("center_global_source_indices must have shape [batch or 1, points]")
            if bool(((center_global_source_indices < 0) | (
                center_global_source_indices >= decoder_coordinates.shape[1]
            )).any()):
                raise ValueError("center_global_source_indices are out of bounds")
            center_global_source_indices = center_global_source_indices.expand(batch_size, -1)
        geometry = neighborhood
        if geometry is None:
            geometry = build_neighborhood(
                query_coordinates, decoder_coordinates, decoder_weights,
                domain=self.domain, radius=self.radius,
                max_neighbors=self.max_neighbors, source_mask=decoder_mask,
                query_mask=query_mask, cutoff_power=self.cutoff_power,
                ensure_nearest=False,
            )
        elif geometry.n_queries != n_queries:
            raise ValueError("neighborhood query count is inconsistent")
        if isinstance(geometry, Neighborhood):
            invalid = (geometry.source_indices < 0) | (geometry.source_indices >= decoder_coordinates.shape[1])
            if bool((geometry.valid_mask & invalid).any()):
                raise ValueError("decoder neighborhood must index the retained source memory")
        if self.attention_backend in {"csr", "csr_fused"}:
            if isinstance(geometry, Neighborhood):
                geometry = neighborhood_to_batched_csr(
                    geometry, batch_size=batch_size,
                    n_sources=decoder_coordinates.shape[1],
                    compact=self.attention_backend != "csr_fused",
                )
            elif geometry.sources_per_batch != decoder_coordinates.shape[1]:
                raise ValueError("decoder neighborhood must index the retained source memory")
        elif isinstance(geometry, BatchedRaggedNeighborhood):
            raise ValueError(
                "attention_backend='padded' cannot consume batched CSR geometry"
            )

        source_inputs = (
            source_coordinates
            if source_values is None
            else torch.cat((source_coordinates, source_values), dim=-1)
        )
        source_hidden = self.source_lift(source_inputs)
        if self.position_embedding is not None:
            source_hidden = source_hidden + self._position_features(
                source_coordinates
            )
        source_hidden = source_hidden * source_mask[..., None]
        if center_neighborhood is None:
            raise ValueError(f"{self.source_processing} requires center_neighborhood at the center-processing radius")
        if (
            not isinstance(center_neighborhood, BatchedRaggedNeighborhood)
            or center_neighborhood.batch_size != batch_size
            or center_neighborhood.sources_per_batch != decoder_coordinates.shape[1]
            or center_neighborhood.n_queries != decoder_coordinates.shape[1]
        ):
            raise ValueError("center_neighborhood must index only the retained center states")
        for block_index, block in enumerate(self.source_blocks):
            assert source_geometry is not None
            on_centers = block_index > 0
            source_hidden = self._run_source_block(
                block,
                source_hidden,
                center_neighborhood if on_centers else source_geometry,
                weights=decoder_weights if on_centers else physical_weights,
                mask=decoder_mask if on_centers else source_mask,
                center_indices=None if on_centers else source_center_indices,
                global_source_indices=(
                    center_global_source_indices if on_centers else global_source_indices
                ),
                condition_embedding=source_condition_embedding,
                query_chunk_size=query_chunk_size,
            )
            if block_index == 0 and retain_centers:
                # Retain center states after the first encoder block.
                gather = source_center_indices[..., None].expand(-1, -1, source_hidden.shape[-1])
                source_hidden = source_hidden.gather(1, gather)
        return self._decode_queries(
            source_hidden,
            query_coordinates,
            geometry,
            source_weights=decoder_weights,
            source_mask=decoder_mask,
            query_mask=query_mask,
            global_source_indices=center_global_source_indices,
            condition_embedding=query_condition_embedding,
            query_chunk_size=query_chunk_size,
        )

    def _run_source_block(self, block, hidden, geometry, **kwargs):
        """Execute one encoder block."""

        return block(hidden, geometry, **kwargs)

    def _decode_queries(
        self,
        source_hidden: torch.Tensor,
        query_coordinates: torch.Tensor,
        geometry: Neighborhood | BatchedRaggedNeighborhood,
        *,
        source_weights: torch.Tensor,
        source_mask: torch.Tensor,
        query_mask: torch.Tensor,
        global_source_indices: torch.Tensor | None,
        condition_embedding: torch.Tensor | None,
        query_chunk_size: int | None,
    ) -> torch.Tensor:
        query_hidden = self.query_lift(query_coordinates)
        if self.position_embedding is not None:
            query_hidden = query_hidden + self._position_features(query_coordinates)
        query_hidden = query_hidden * query_mask[..., None]
        for block in self.blocks:
            query_hidden = block(
                query_hidden,
                source_hidden,
                geometry,
                source_weights=source_weights,
                source_mask=source_mask,
                query_mask=query_mask,
                global_source_indices=global_source_indices,
                condition_embedding=condition_embedding,
                query_chunk_size=query_chunk_size,
            )
        return self.project(self.project_norm(query_hidden)) * query_mask[..., None]


class _CompactExecutionCore(_SourceQueryCore):
    """PLT execution with active-source compaction and query chunking.

    The encoder gathers sources referenced by its graph, retained centers,
    and sampled global pool, then remaps the graph to the compact source
    array. Decoder neighborhoods index retained centers separately. Compaction
    is skipped when indexed neighborhoods or explicit centers are unavailable,
    or when global pooling requires the complete source cloud.

    Optional activation checkpointing recomputes source blocks or decoder
    chunks during backward. All chunks reference the same encoded centers.
    Chunking preserves predictions up to floating-point roundoff when dropout
    is inactive. Reordering queries can change active dropout draws.

    ``decoder_execution='layer_major'`` prepares source K/V, global tokens,
    and conditioning once per decoder layer during evaluation without
    gradients. Query states persist between layers while attention, MLP, and
    projection intermediates are processed in chunks.
    """

    def __init__(
        self,
        *,
        checkpoint_source_blocks: bool = False,
        checkpoint_decoder: bool = False,
        decoder_chunk_size: int | None = None,
        compact_decoder_sources: bool = False,
        decoder_order: str = "input",
        decoder_execution: str = "chunk_major",
        **model_options,
    ) -> None:
        super().__init__(**model_options)
        if decoder_chunk_size is not None and int(decoder_chunk_size) < 1:
            raise ValueError("decoder_chunk_size must be positive or None")
        if decoder_order not in {"input", "spatial"}:
            raise ValueError("decoder_order must be 'input' or 'spatial'")
        if decoder_execution not in {"chunk_major", "layer_major"}:
            raise ValueError("decoder_execution must be 'chunk_major' or 'layer_major'")
        self.checkpoint_source_blocks = bool(checkpoint_source_blocks)
        self.checkpoint_decoder = bool(checkpoint_decoder)
        self.decoder_chunk_size = (
            None if decoder_chunk_size is None else int(decoder_chunk_size)
        )
        self.compact_decoder_sources = bool(compact_decoder_sources)
        self.decoder_order = decoder_order
        self.decoder_execution = decoder_execution
        self._last_decoder_source_counts: tuple[int, ...] = ()

    @property
    def last_decoder_source_counts(self) -> tuple[int, ...]:
        """Padded source count used by each chunk in the latest forward."""

        return self._last_decoder_source_counts

    def _run_source_block(self, block, hidden, geometry, **kwargs):
        if self.checkpoint_source_blocks and torch.is_grad_enabled():
            return checkpoint(
                block, hidden, geometry, use_reentrant=False, **kwargs
            )
        return super()._run_source_block(block, hidden, geometry, **kwargs)

    def _decode_queries(
        self, source_hidden, query_coordinates, geometry, *, source_weights,
        source_mask, query_mask, global_source_indices, condition_embedding,
        query_chunk_size,
    ):
        if self.decoder_execution == "layer_major":
            if self.training or torch.is_grad_enabled():
                raise ValueError(
                    "layer_major decoding is inference-only; use model.eval() "
                    "with torch.no_grad() or torch.inference_mode()"
                )
            return self._decode_queries_layerwise(
                source_hidden, query_coordinates, geometry,
                source_weights=source_weights, source_mask=source_mask,
                query_mask=query_mask, global_source_indices=global_source_indices,
                condition_embedding=condition_embedding, query_chunk_size=query_chunk_size,
            )
        if self.decoder_execution != "chunk_major":
            raise ValueError("decoder_execution must be 'chunk_major' or 'layer_major'")
        batch_size, n_queries, _ = query_coordinates.shape
        chunk_size = self.decoder_chunk_size or max(1, n_queries)
        needs_checkpoint = self.checkpoint_decoder and torch.is_grad_enabled()
        if (
            self.decoder_chunk_size is None
            and not needs_checkpoint
            and not self.compact_decoder_sources
        ) or n_queries == 0:
            self._last_decoder_source_counts = (int(source_hidden.shape[1]),)
            return super()._decode_queries(
                source_hidden, query_coordinates, geometry,
                source_weights=source_weights, source_mask=source_mask,
                query_mask=query_mask, global_source_indices=global_source_indices,
                condition_embedding=condition_embedding,
                query_chunk_size=query_chunk_size,
            )

        order = torch.arange(n_queries, device=query_coordinates.device)[None]
        order = order.expand(batch_size, -1)
        if self.decoder_order == "spatial" and n_queries > chunk_size:
            # Lexicographic spatial order works for arbitrary point clouds in
            # any dimension and groups overlapping balls without changing them.
            for dimension in reversed(range(query_coordinates.shape[-1])):
                coordinate = query_coordinates[..., dimension].detach().gather(1, order)
                order = order.gather(1, coordinate.argsort(dim=1, stable=True))

        has_global = any(block.global_mixer is not None for block in self.blocks)
        # Complete-source global pooling must retain every original source. A
        # sampled global pool instead joins the local sources in every plan.
        can_compact = self.compact_decoder_sources and (
            not has_global or global_source_indices is not None
        )
        outputs = []
        counts = []
        for start in range(0, n_queries, chunk_size):
            rows = order[:, start:start + chunk_size]
            chunk_geometry = select_query_rows(geometry, rows)
            plan = (
                build_active_source_plan(
                    chunk_geometry, batch_size=batch_size,
                    n_sources=source_hidden.shape[1],
                    global_source_indices=global_source_indices if has_global else None,
                )
                if can_compact else None
            )
            counts.append(
                int(source_hidden.shape[1]) if plan is None else plan.compact_sources
            )

            def decode_chunk(
                hidden, coordinates, weights, condition,
                *, rows=rows, chunk_geometry=chunk_geometry, plan=plan,
            ):
                # Gather INSIDE the checkpoint. Otherwise every chunk would
                # retain its large gathered source features until backward.
                mask = source_mask
                globals_ = global_source_indices
                if plan is not None:
                    hidden = plan.gather(hidden)
                    mask = plan.gather(mask) & plan.source_mask
                    weights = plan.gather(weights) * mask
                    chunk_geometry = plan.neighborhood
                    globals_ = plan.global_source_indices
                chunk_coordinates = coordinates.gather(
                    1, rows[..., None].expand(-1, -1, coordinates.shape[-1])
                )
                return super(_CompactExecutionCore, self)._decode_queries(
                    hidden, chunk_coordinates, chunk_geometry,
                    source_weights=weights, source_mask=mask,
                    query_mask=query_mask.gather(1, rows),
                    global_source_indices=globals_, condition_embedding=condition,
                    query_chunk_size=query_chunk_size,
                )

            arguments = (
                source_hidden, query_coordinates, source_weights, condition_embedding
            )
            outputs.append(
                checkpoint(decode_chunk, *arguments, use_reentrant=False)
                if needs_checkpoint else decode_chunk(*arguments)
            )
        self._last_decoder_source_counts = tuple(counts)
        result = torch.cat(outputs, dim=1)
        inverse = order.argsort(dim=1)
        return result.gather(1, inverse[..., None].expand(-1, -1, result.shape[-1]))

    def _decode_queries_layerwise(
        self, source_hidden, query_coordinates, geometry, *, source_weights,
        source_mask, query_mask, global_source_indices, condition_embedding,
        query_chunk_size,
    ):
        """Layer-major inference with two query buffers and one source context.

        Contexts never outlive this call. Optional per-chunk source compaction
        gathers already-projected KV without repeating normalization/pooling.
        Chunk geometry is selected on demand, avoiding an additional full set
        of resident CSR graphs. Learned attention still uses the normal module
        forward, so backend reporting and FLOP instrumentation remain active.
        """

        batch_size, n_queries, _ = query_coordinates.shape
        if n_queries == 0:
            self._last_decoder_source_counts = ()
            return self.project(self.project_norm(self.query_lift(query_coordinates)))
        chunk_size = self.decoder_chunk_size or n_queries
        order = torch.arange(n_queries, device=query_coordinates.device)[None]
        order = order.expand(batch_size, -1)
        if self.decoder_order == "spatial" and n_queries > chunk_size:
            for dimension in reversed(range(query_coordinates.shape[-1])):
                coordinate = query_coordinates[..., dimension].gather(1, order)
                order = order.gather(1, coordinate.argsort(dim=1, stable=True))

        query_hidden = None
        for start in range(0, n_queries, chunk_size):
            rows = order[:, start:start + chunk_size]
            coordinates = query_coordinates.gather(
                1, rows[..., None].expand(-1, -1, query_coordinates.shape[-1]),
            )
            hidden = self.query_lift(coordinates)
            if self.position_embedding is not None:
                hidden = hidden + self._position_features(coordinates)
            hidden = hidden * query_mask.gather(1, rows)[..., None]
            if query_hidden is None:
                query_hidden = hidden.new_empty(batch_size, n_queries, hidden.shape[-1])
            query_hidden[:, start:start + rows.shape[1]].copy_(hidden)
        del hidden, coordinates

        has_global = any(block.global_mixer is not None for block in self.blocks)
        can_compact = self.compact_decoder_sources and (
            not has_global or global_source_indices is not None
        )
        for block in self.blocks:
            prepared = block.prepare_source(
                source_hidden, source_weights=source_weights, source_mask=source_mask,
                global_source_indices=global_source_indices,
                condition_embedding=condition_embedding,
            )
            next_hidden = None
            counts = []
            for start in range(0, n_queries, chunk_size):
                rows = order[:, start:start + chunk_size]
                chunk_geometry = select_query_rows(geometry, rows)
                context = prepared
                if can_compact:
                    plan = build_active_source_plan(
                        chunk_geometry, batch_size=batch_size,
                        n_sources=source_hidden.shape[1],
                        global_source_indices=global_source_indices if has_global else None,
                    )
                    context = replace(prepared, key_value=plan.gather(prepared.key_value))
                    chunk_geometry = plan.neighborhood
                    del plan
                counts.append(int(context.key_value.shape[1]))
                hidden = block(
                    query_hidden[:, start:start + rows.shape[1]], source_hidden,
                    chunk_geometry, source_weights=source_weights,
                    source_mask=source_mask, query_mask=query_mask.gather(1, rows),
                    global_source_indices=global_source_indices,
                    condition_embedding=condition_embedding,
                    query_chunk_size=query_chunk_size, prepared_source=context,
                )
                if next_hidden is None:
                    next_hidden = hidden.new_empty(batch_size, n_queries, hidden.shape[-1])
                next_hidden[:, start:start + rows.shape[1]].copy_(hidden)
                del context, chunk_geometry, hidden
            query_hidden = next_hidden
            self._last_decoder_source_counts = tuple(counts)
            del next_hidden, prepared

        result = None
        for start in range(0, n_queries, chunk_size):
            rows = order[:, start:start + chunk_size]
            prediction = self.project(self.project_norm(
                query_hidden[:, start:start + rows.shape[1]],
            )) * query_mask.gather(1, rows)[..., None]
            if result is None:
                result = prediction.new_empty(batch_size, n_queries, prediction.shape[-1])
            result.scatter_(1, rows[..., None].expand_as(prediction), prediction)
        return result

    @property
    def last_source_counts(self) -> tuple[int, int] | None:
        """Return ``(full, compact)`` source counts from the latest forward."""

        return getattr(self, "_last_source_counts", None)

    def forward(
        self,
        source_values: torch.Tensor | None,
        source_coordinates: torch.Tensor,
        query_coordinates: torch.Tensor,
        *,
        source_weights: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        query_chunk_size: int | None = None,
        neighborhood: Neighborhood | BatchedRaggedNeighborhood | None = None,
        source_neighborhood: (
            Neighborhood | BatchedRaggedNeighborhood | None
        ) = None,
        center_neighborhood: BatchedRaggedNeighborhood | None = None,
        source_center_indices: torch.Tensor | None = None,
        global_source_indices: torch.Tensor | None = None,
        center_global_source_indices: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
        source_condition: torch.Tensor | None = None,
        query_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        original_coordinates = point_tensor(
            source_coordinates,
            name="source_coordinates",
            final_dim=self.spatial_dim,
        )
        original_sources = int(original_coordinates.shape[1])

        # Decoder edges index retained centers. Compact fine sources using
        # the encoder graph, then gather centers in their original order. The
        # decoder graph already indexes that order and must not be remapped.
        compaction_geometry = source_neighborhood
        has_complete_global_pool = global_source_indices is None and any(
            block.global_mixer is not None
            for block in self.source_blocks
        )
        can_compact = (
            compaction_geometry is not None
            and not has_complete_global_pool
            and source_center_indices is not None
        )
        if not can_compact:
            self._last_source_counts = (original_sources, original_sources)
            return super().forward(
                source_values,
                source_coordinates,
                query_coordinates,
                source_weights=source_weights,
                source_mask=source_mask,
                query_mask=query_mask,
                query_chunk_size=query_chunk_size,
                neighborhood=neighborhood,
                source_neighborhood=source_neighborhood,
                center_neighborhood=center_neighborhood,
                source_center_indices=source_center_indices,
                global_source_indices=global_source_indices,
                center_global_source_indices=center_global_source_indices,
                condition=condition,
                source_condition=source_condition,
                query_condition=query_condition,
            )

        original_queries = point_tensor(
            query_coordinates,
            name="query_coordinates",
            final_dim=self.spatial_dim,
        )
        prepared_values = None
        if source_values is not None:
            prepared_values = point_tensor(
                source_values,
                name="source_values",
                final_dim=self.source_channels,
            )
            if prepared_values.shape[1] != original_sources:
                raise ValueError(
                    "source_values and source_coordinates must contain the same points"
                )
        elif self.source_channels != 0:
            raise ValueError("source_values are required when source_channels > 0")

        def geometry_batch_size(
            geometry: Neighborhood | BatchedRaggedNeighborhood | None,
        ) -> int:
            if isinstance(geometry, Neighborhood):
                return int(geometry.source_indices.shape[0])
            if isinstance(geometry, BatchedRaggedNeighborhood):
                return int(geometry.batch_size)
            return 1

        def row_batch_size(rows: torch.Tensor | None) -> int:
            if rows is None or rows.ndim == 1:
                return 1
            return int(rows.shape[0])

        batch_size = max(
            original_coordinates.shape[0],
            original_queries.shape[0],
            1 if prepared_values is None else prepared_values.shape[0],
            geometry_batch_size(neighborhood),
            geometry_batch_size(source_neighborhood),
            row_batch_size(source_center_indices),
            row_batch_size(global_source_indices),
        )
        original_coordinates = expand_batch(
            original_coordinates, batch_size, name="source_coordinates"
        )
        if prepared_values is not None:
            prepared_values = expand_batch(
                prepared_values, batch_size, name="source_values"
            )
        full_mask = batch_mask(
            source_mask,
            batch_size=batch_size,
            n_points=original_sources,
            device=original_coordinates.device,
        )
        if source_weights is None:
            full_weights = self._weights(original_coordinates, None, full_mask)
        else:
            if source_weights.ndim == 1:
                source_weights = source_weights[None]
            if source_weights.shape[0] not in {1, batch_size} or (
                source_weights.shape[1] != original_sources
            ):
                raise ValueError(
                    "source_weights must have shape [batch or 1, sources]"
                )
            full_weights = source_weights.to(
                device=original_coordinates.device,
                dtype=original_coordinates.dtype,
            ).expand(batch_size, -1) * full_mask

        def prepare_index_rows(rows: torch.Tensor | None) -> torch.Tensor | None:
            if rows is None:
                return None
            return torch.as_tensor(
                rows,
                dtype=torch.long,
                device=original_coordinates.device,
            )

        assert compaction_geometry is not None
        plan = build_active_source_plan(
            compaction_geometry,
            batch_size=batch_size,
            n_sources=original_sources,
            source_neighborhood=None,
            source_center_indices=prepare_index_rows(source_center_indices),
            global_source_indices=prepare_index_rows(global_source_indices),
        )
        compact_coordinates = plan.gather(original_coordinates)
        compact_values = (
            None if prepared_values is None else plan.gather(prepared_values)
        )
        compact_mask = plan.gather(full_mask) & plan.source_mask
        compact_weights = plan.gather(full_weights) * compact_mask
        self._last_source_counts = (original_sources, plan.compact_sources)

        return super().forward(
            compact_values,
            compact_coordinates,
            query_coordinates,
            source_weights=compact_weights,
            source_mask=compact_mask,
            query_mask=query_mask,
            query_chunk_size=query_chunk_size,
            neighborhood=neighborhood,
            source_neighborhood=plan.neighborhood,
            center_neighborhood=center_neighborhood,
            source_center_indices=plan.source_center_indices,
            global_source_indices=plan.global_source_indices,
            center_global_source_indices=center_global_source_indices,
            condition=condition,
            source_condition=source_condition,
            query_condition=query_condition,
        )


__all__ = [
    "_SourceQueryCore",
    "_CompactExecutionCore",
    "_SourceBlock",
    "LocalSourceAttention",
    "QuadratureGlobalMixer",
]

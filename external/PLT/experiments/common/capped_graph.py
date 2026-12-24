"""Materialize batched PLT neighborhoods from cached capped graph rows."""

from __future__ import annotations

import torch

from pointset_transformer import BoxDomain, InducedCrossPointCloudBatch, Neighborhood


def capped_graph_batch(
    coordinates: torch.Tensor,
    weights: torch.Tensor,
    neighbor_indices: torch.Tensor,
    *,
    domain: BoxDomain,
    radius: float,
    query_indices: torch.Tensor | None = None,
    cutoff_power: float | None = None,
    source_indices: torch.Tensor | None = None,
) -> InducedCrossPointCloudBatch:
    """Reconstruct one disjoint batched graph from cached neighbor indices.

    The cache stores only source indices, using ``-1`` for padding. Relative
    offsets and quadrature log-weights are reconstructed from the current
    sample's coordinates and physical measures. This representation is compact
    and works when every item in a field batch has a different geometry.

    When ``source_indices`` selects a source subset, cached neighbor rows must
    already index that subset locally. They must be constructed against the
    subset itself, not obtained by filtering a capped full-source graph.
    """

    coordinates = torch.as_tensor(coordinates)
    weights = torch.as_tensor(weights, device=coordinates.device)
    neighbor_indices = torch.as_tensor(
        neighbor_indices, device=coordinates.device, dtype=torch.long
    )
    if coordinates.ndim != 3 or coordinates.shape[-1] != domain.dimension:
        raise ValueError(
            "coordinates must have shape [batch, points, domain.dimension]"
        )
    batch_size, n_sources, dimension = coordinates.shape
    if weights.shape != (batch_size, n_sources):
        raise ValueError("weights must have shape [batch, points]")
    if neighbor_indices.ndim != 3 or neighbor_indices.shape[:2] != (
        batch_size,
        n_sources,
    ):
        raise ValueError(
            "neighbor_indices must have shape [batch, points, neighbors]"
        )
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if bool((weights <= 0).any()):
        raise ValueError("physical weights must be positive")

    if query_indices is None:
        query_indices = torch.arange(
            n_sources, device=coordinates.device, dtype=torch.long
        )[None].expand(batch_size, -1)
    else:
        query_indices = torch.as_tensor(
            query_indices, device=coordinates.device, dtype=torch.long
        )
        if query_indices.ndim == 1:
            query_indices = query_indices[None]
        if query_indices.shape[0] == 1 and batch_size > 1:
            query_indices = query_indices.expand(batch_size, -1)
        if query_indices.ndim != 2 or query_indices.shape[0] != batch_size:
            raise ValueError("query_indices must have shape [batch, queries]")
        if bool(((query_indices < 0) | (query_indices >= n_sources)).any()):
            raise ValueError("query_indices are out of bounds")

    n_queries = query_indices.shape[1]
    batch_rows = torch.arange(batch_size, device=coordinates.device)[:, None]
    subset_sources = source_indices is not None
    if source_indices is None:
        source_indices = torch.arange(n_sources, device=coordinates.device)[None].expand(batch_size, -1)
        retained_coordinates = coordinates
        retained_weights = weights
    else:
        source_indices = torch.as_tensor(source_indices, device=coordinates.device, dtype=torch.long)
        if source_indices.ndim == 1:
            source_indices = source_indices[None]
        if source_indices.shape[0] == 1:
            source_indices = source_indices.expand(batch_size, -1)
        if source_indices.ndim != 2 or source_indices.shape[0] != batch_size or source_indices.shape[1] < 1:
            raise ValueError("source_indices must have shape [batch, retained sources]")
        if bool(((source_indices < 0) | (source_indices >= n_sources)).any()):
            raise ValueError("source_indices are out of bounds")
        retained_coordinates = coordinates[batch_rows, source_indices]
        retained_weights = weights[batch_rows, source_indices]
        n_sources = source_indices.shape[1]
    rows = neighbor_indices[batch_rows, query_indices]
    if subset_sources and bool((rows >= n_sources).any()):
        raise ValueError("neighbor indices must address the retained source subset")
    valid = rows >= 0
    safe_rows = rows.clamp_min(0)

    edge_batches = torch.arange(
        batch_size, device=coordinates.device
    )[:, None, None].expand_as(safe_rows)
    source_coordinates = retained_coordinates[edge_batches, safe_rows]
    query_coordinates = coordinates[batch_rows, query_indices]
    displacement = domain.minimum_image(
        source_coordinates - query_coordinates[..., None, :]
    )
    normalized_displacement = displacement / float(radius)
    normalized_distance = normalized_displacement.norm(dim=-1)
    relative_features = torch.cat(
        (normalized_displacement, normalized_distance[..., None]), dim=-1
    )

    source_weights_at_edges = retained_weights[edge_batches, safe_rows]
    effective_weights = source_weights_at_edges
    if cutoff_power is not None:
        if cutoff_power <= 0.0:
            raise ValueError("cutoff_power must be positive")
        cutoff = (1.0 - normalized_distance.square()).clamp_min(0.0).pow(
            float(cutoff_power)
        )
        effective_weights = effective_weights * cutoff
        valid = valid & (effective_weights > 0)

    relative_features = torch.where(
        valid[..., None], relative_features, torch.zeros_like(relative_features)
    )
    log_weights = torch.where(
        valid,
        effective_weights.clamp_min(torch.finfo(weights.dtype).tiny).log(),
        torch.zeros_like(effective_weights),
    )
    source_mask = torch.ones(
        batch_size, n_sources, dtype=torch.bool, device=coordinates.device
    )
    query_mask = torch.ones(
        batch_size, n_queries, dtype=torch.bool, device=coordinates.device
    )
    return InducedCrossPointCloudBatch(
        source_indices=source_indices,
        query_indices=query_indices,
        source_coordinates=retained_coordinates,
        query_coordinates=query_coordinates,
        source_weights=retained_weights,
        query_weights=weights[batch_rows, query_indices],
        source_mask=source_mask,
        query_mask=query_mask,
        neighborhood=Neighborhood(
            source_indices=safe_rows,
            relative_features=relative_features,
            valid_mask=valid,
            log_weights=log_weights,
            query_mask=query_mask,
        ),
    )


__all__ = ["capped_graph_batch"]

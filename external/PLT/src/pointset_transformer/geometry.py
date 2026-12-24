"""Weighted local-neighborhood construction."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Sequence

import torch

from .domains import BoxDomain


@dataclass(frozen=True)
class Neighborhood:
    """A batched weighted query-to-source neighborhood."""

    source_indices: torch.Tensor
    relative_features: torch.Tensor
    valid_mask: torch.Tensor
    log_weights: torch.Tensor
    query_mask: torch.Tensor
    # Optional compressed representation of repeated relative offsets.  The
    # dense features remain available for generic kernels, while specialized
    # kernels can evaluate their bias network once per unique offset.
    unique_relative_features: torch.Tensor | None = None
    relative_indices: torch.Tensor | None = None

    @property
    def n_queries(self) -> int:
        return int(self.source_indices.shape[1])

    @property
    def n_neighbors(self) -> int:
        return int(self.source_indices.shape[2])


@dataclass(frozen=True)
class RaggedNeighborhood:
    """CSR-style weighted query-to-source neighborhood.

    The geometry is shared across a batch of fields. ``row_ptr`` delimits the
    flattened edges owned by each query, while ``edge_queries`` makes segmented
    attention possible without padding every physical ball to the largest one.
    """

    row_ptr: torch.Tensor
    source_indices: torch.Tensor
    edge_queries: torch.Tensor
    relative_features: torch.Tensor
    log_weights: torch.Tensor
    query_mask: torch.Tensor

    @property
    def n_queries(self) -> int:
        return int(self.row_ptr.numel() - 1)

    @property
    def n_edges(self) -> int:
        return int(self.source_indices.numel())

    @property
    def n_neighbors(self) -> int:
        if self.n_queries < 1:
            return 0
        return int((self.row_ptr[1:] - self.row_ptr[:-1]).max().item())

    def to(
        self,
        *,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "RaggedNeighborhood":
        """Move an immutable plan while preserving index and mask dtypes."""

        device = torch.device(device)
        floating_dtype = self.relative_features.dtype if dtype is None else dtype
        return RaggedNeighborhood(
            row_ptr=self.row_ptr.to(device=device),
            source_indices=self.source_indices.to(device=device),
            edge_queries=self.edge_queries.to(device=device),
            relative_features=self.relative_features.to(
                device=device, dtype=floating_dtype
            ),
            log_weights=self.log_weights.to(device=device, dtype=floating_dtype),
            query_mask=self.query_mask.to(device=device),
        )


@dataclass(frozen=True)
class BatchedRaggedNeighborhood:
    """CSR neighborhood for a batch of independently sampled point clouds.

    Nodes from all samples are flattened into one disjoint graph. ``row_ptr``
    has one row per flattened query, and ``source_indices`` addresses the
    flattened source tensor.  No edge can cross a batch boundary.  This form
    permits every sample to have different coordinates, connectivity, and
    neighbor counts while exposing one regular launch domain to sparse GPU
    kernels.
    """

    row_ptr: torch.Tensor
    source_indices: torch.Tensor
    edge_queries: torch.Tensor
    relative_features: torch.Tensor
    log_weights: torch.Tensor
    query_mask: torch.Tensor
    batch_size: int
    queries_per_batch: int
    sources_per_batch: int
    max_neighbors: int
    # Optional exact table of repeated relative features. ``relative_indices``
    # addresses this table once per stored CSR edge. Fused kernels can then
    # evaluate the learned positional-bias MLP once per unique feature rather
    # than once per edge.
    unique_relative_features: torch.Tensor | None = None
    relative_indices: torch.Tensor | None = None

    @property
    def n_queries(self) -> int:
        """Number of queries per batch sample."""

        return int(self.queries_per_batch)

    @property
    def n_flat_queries(self) -> int:
        return int(self.batch_size * self.queries_per_batch)

    @property
    def n_flat_sources(self) -> int:
        return int(self.batch_size * self.sources_per_batch)

    @property
    def n_edges(self) -> int:
        return int(self.source_indices.numel())

    def to(
        self,
        *,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "BatchedRaggedNeighborhood":
        """Move an immutable batched plan while preserving index dtypes."""

        device = torch.device(device)
        floating_dtype = self.relative_features.dtype if dtype is None else dtype
        return BatchedRaggedNeighborhood(
            row_ptr=self.row_ptr.to(device=device),
            source_indices=self.source_indices.to(device=device),
            edge_queries=self.edge_queries.to(device=device),
            relative_features=self.relative_features.to(
                device=device, dtype=floating_dtype
            ),
            log_weights=self.log_weights.to(
                device=device, dtype=floating_dtype
            ),
            query_mask=self.query_mask.to(device=device),
            batch_size=self.batch_size,
            queries_per_batch=self.queries_per_batch,
            sources_per_batch=self.sources_per_batch,
            max_neighbors=self.max_neighbors,
            unique_relative_features=(
                None
                if self.unique_relative_features is None
                else self.unique_relative_features.to(
                    device=device, dtype=floating_dtype
                )
            ),
            relative_indices=(
                None
                if self.relative_indices is None
                else self.relative_indices.to(device=device)
            ),
        )


def neighborhood_to_batched_csr(
    neighborhood: Neighborhood,
    *,
    batch_size: int,
    n_sources: int,
    compact: bool = True,
) -> BatchedRaggedNeighborhood:
    """Compact a padded neighborhood into an exact disjoint batched CSR graph.

    Shared geometry with batch dimension one is expanded logically for every
    field. With ``compact=True``, invalid padding slots and masked queries are
    omitted. With ``compact=False``, every row retains its fixed padded width
    and invalid slots receive negative-infinite log weights. The latter avoids
    a dynamic ``nonzero`` compaction and is intended for the fused CUDA kernel,
    whose launch already spans the configured maximum neighbor count.
    Conversion is differentiability-neutral because geometry is non-trainable.
    """

    if neighborhood.source_indices.ndim != 3:
        raise ValueError("neighborhood source_indices must have rank three")
    geometry_batch, n_queries, max_neighbors = neighborhood.source_indices.shape
    if geometry_batch not in {1, batch_size}:
        raise ValueError("neighborhood batch must be one or match batch_size")
    if n_sources < 1:
        raise ValueError("n_sources must be positive")
    expected = (geometry_batch, n_queries, max_neighbors)
    if neighborhood.valid_mask.shape != expected:
        raise ValueError("neighborhood valid_mask has an incompatible shape")
    if neighborhood.log_weights.shape != expected:
        raise ValueError("neighborhood log_weights has an incompatible shape")
    if neighborhood.relative_features.shape[:3] != expected:
        raise ValueError("neighborhood relative_features has an incompatible shape")
    if neighborhood.query_mask.shape != (geometry_batch, n_queries):
        raise ValueError("neighborhood query_mask has an incompatible shape")

    def expand(tensor: torch.Tensor) -> torch.Tensor:
        return (
            tensor.expand(batch_size, *tensor.shape[1:])
            if geometry_batch == 1
            else tensor
        )

    has_relative_table = neighborhood.unique_relative_features is not None
    if has_relative_table != (neighborhood.relative_indices is not None):
        raise ValueError(
            "unique_relative_features and relative_indices must be supplied together"
        )
    relative_table = None
    relative_indices = None
    if has_relative_table:
        assert neighborhood.unique_relative_features is not None
        assert neighborhood.relative_indices is not None
        relative_table = neighborhood.unique_relative_features
        if relative_table.ndim == 3 and relative_table.shape[0] == 1:
            relative_table = relative_table[0]
        if relative_table.ndim != 2 or relative_table.shape[1] != (
            neighborhood.relative_features.shape[-1]
        ):
            raise ValueError("unique_relative_features has an incompatible shape")
        if neighborhood.relative_indices.shape != expected:
            raise ValueError("relative_indices has an incompatible shape")
        relative_indices = expand(neighborhood.relative_indices)

    source_indices = expand(neighborhood.source_indices)
    relative_features = expand(neighborhood.relative_features)
    valid_mask = expand(neighborhood.valid_mask)
    log_weights = expand(neighborhood.log_weights)
    query_mask = expand(neighborhood.query_mask)
    valid_mask = valid_mask & query_mask[..., None]

    if not compact:
        batch_offsets = (
            torch.arange(
                batch_size,
                device=source_indices.device,
                dtype=source_indices.dtype,
            )[:, None, None]
            * n_sources
        )
        flat_sources = (source_indices + batch_offsets).reshape(-1)
        flat_queries = torch.arange(
            batch_size * n_queries,
            device=source_indices.device,
            dtype=torch.int32,
        ).repeat_interleave(max_neighbors)
        row_ptr = torch.arange(
            batch_size * n_queries + 1,
            device=source_indices.device,
            dtype=torch.int32,
        ) * max_neighbors
        return BatchedRaggedNeighborhood(
            row_ptr=row_ptr,
            source_indices=flat_sources.to(torch.int32).contiguous(),
            edge_queries=flat_queries.contiguous(),
            relative_features=torch.where(
                valid_mask[..., None],
                relative_features,
                torch.zeros_like(relative_features),
            ).reshape(-1, relative_features.shape[-1]).contiguous(),
            log_weights=torch.where(
                valid_mask,
                log_weights,
                torch.full_like(log_weights, -torch.inf),
            ).reshape(-1).contiguous(),
            query_mask=query_mask.contiguous(),
            batch_size=int(batch_size),
            queries_per_batch=int(n_queries),
            sources_per_batch=int(n_sources),
            max_neighbors=int(max_neighbors),
            unique_relative_features=relative_table,
            relative_indices=(
                None
                if relative_indices is None
                else relative_indices.reshape(-1).to(torch.int32).contiguous()
            ),
        )

    edge_locations = valid_mask.nonzero(as_tuple=False)
    batch_indices = edge_locations[:, 0]
    query_indices = edge_locations[:, 1]
    neighbor_indices = edge_locations[:, 2]
    local_sources = source_indices[
        batch_indices, query_indices, neighbor_indices
    ]
    if bool(((local_sources < 0) | (local_sources >= n_sources)).any()):
        raise ValueError("neighborhood source indices are out of bounds")

    flat_queries = batch_indices * n_queries + query_indices
    flat_sources = batch_indices * n_sources + local_sources
    counts = valid_mask.sum(dim=-1).reshape(-1)
    row_ptr = torch.empty(
        batch_size * n_queries + 1,
        device=valid_mask.device,
        dtype=torch.int32,
    )
    row_ptr[0] = 0
    torch.cumsum(counts, dim=0, dtype=torch.int32, out=row_ptr[1:])
    return BatchedRaggedNeighborhood(
        row_ptr=row_ptr,
        source_indices=flat_sources.to(torch.int32).contiguous(),
        edge_queries=flat_queries.to(torch.int32).contiguous(),
        relative_features=relative_features[
            batch_indices, query_indices, neighbor_indices
        ].contiguous(),
        log_weights=log_weights[
            batch_indices, query_indices, neighbor_indices
        ].contiguous(),
        query_mask=query_mask.contiguous(),
        batch_size=int(batch_size),
        queries_per_batch=int(n_queries),
        sources_per_batch=int(n_sources),
        max_neighbors=int(max_neighbors),
        unique_relative_features=relative_table,
        relative_indices=(
            None
            if relative_indices is None
            else relative_indices[
                batch_indices, query_indices, neighbor_indices
            ].to(torch.int32).contiguous()
        ),
    )


class RadiusSearchIndex:
    """Reusable fixed-radius search index for a shared 1-D or 2-D point cloud.

    The spatial tree is constructed once on the CPU. Selected query balls are
    materialized lazily as :class:`RaggedNeighborhood` objects, so a refined
    point cloud does not require storing the neighborhoods of every possible
    collocation center simultaneously.
    """

    def __init__(
        self,
        source_coordinates: torch.Tensor,
        source_weights: torch.Tensor,
        *,
        domain: BoxDomain,
        radius: float,
        cutoff_power: float | None = None,
    ) -> None:
        if source_coordinates.ndim != 2:
            raise ValueError("source_coordinates must have shape [points, dimension]")
        if source_coordinates.shape[1] != domain.dimension:
            raise ValueError("source coordinate dimension does not match the domain")
        if source_weights.ndim != 1 or source_weights.numel() != source_coordinates.shape[0]:
            raise ValueError("source_weights must contain one value per source point")
        if not source_coordinates.dtype.is_floating_point:
            raise ValueError("source coordinates must use a floating dtype")
        if radius <= 0.0:
            raise ValueError("radius must be positive")
        if cutoff_power is not None and cutoff_power <= 0.0:
            raise ValueError("cutoff_power must be positive")
        if bool((source_weights <= 0).any()):
            raise ValueError("source weights must be strictly positive")

        from scipy.spatial import cKDTree

        self.source_coordinates = source_coordinates.detach().cpu().contiguous()
        self.source_weights = source_weights.detach().cpu().to(
            dtype=source_coordinates.dtype
        ).contiguous()
        self.domain = domain
        self.radius = float(radius)
        self.cutoff_power = (
            None if cutoff_power is None else float(cutoff_power)
        )

        coordinates = self.source_coordinates.double().numpy()
        shifts = []
        for dimension, periodic in enumerate(domain.periodic):
            length = domain.lengths[dimension]
            shifts.append((-length, 0.0, length) if periodic else (0.0,))
        tiled_coordinates = []
        tiled_indices = []
        for shift in itertools.product(*shifts):
            translated = coordinates.copy()
            for dimension, amount in enumerate(shift):
                translated[:, dimension] += amount
            tiled_coordinates.append(translated)
            tiled_indices.append(torch.arange(coordinates.shape[0], dtype=torch.long))
        import numpy as np

        self._tree_coordinates = np.concatenate(tiled_coordinates, axis=0)
        self._tree_source_indices = torch.cat(tiled_indices).numpy()
        self._tree = cKDTree(self._tree_coordinates)

    @property
    def n_source(self) -> int:
        return int(self.source_coordinates.shape[0])

    def query_indices(self, indices: torch.Tensor | Sequence[int]) -> RaggedNeighborhood:
        indices = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        if indices.ndim != 1 or indices.numel() < 1:
            raise ValueError("query indices must be a non-empty one-dimensional tensor")
        if bool(((indices < 0) | (indices >= self.n_source)).any()):
            raise ValueError("query indices are out of bounds")
        return self.query_coordinates(self.source_coordinates[indices])

    def query_coordinates(self, coordinates: torch.Tensor) -> RaggedNeighborhood:
        """Return exact physical-radius balls for the supplied coordinates."""

        import numpy as np

        coordinates = torch.as_tensor(
            coordinates,
            dtype=self.source_coordinates.dtype,
            device="cpu",
        )
        if coordinates.ndim != 2 or coordinates.shape[1] != self.domain.dimension:
            raise ValueError("query coordinates have an inconsistent shape")
        coordinates = self.domain.wrap(coordinates)
        candidates = self._tree.query_ball_point(
            coordinates.double().numpy(), self.radius
        )
        row_ptr = [0]
        source_rows: list[torch.Tensor] = []
        relative_rows: list[torch.Tensor] = []
        log_weight_rows: list[torch.Tensor] = []
        tolerance = (
            128.0
            * torch.finfo(self.source_coordinates.dtype).eps
            * max(self.domain.lengths)
        )
        safe_radius = max(
            self.radius, torch.finfo(self.source_coordinates.dtype).eps
        )
        for query, candidate in zip(coordinates, candidates, strict=True):
            mapped = self._tree_source_indices[np.asarray(candidate, dtype=np.int64)]
            mapped = torch.as_tensor(mapped, dtype=torch.long)
            if mapped.numel():
                mapped = torch.unique(mapped, sorted=True)
                displacement = self.domain.minimum_image(
                    self.source_coordinates[mapped] - query[None]
                )
                distance = displacement.norm(dim=-1)
                valid = distance <= self.radius + tolerance
                mapped = mapped[valid]
                displacement = displacement[valid]
                distance = distance[valid]
            if mapped.numel() == 0:
                displacement_all = self.domain.minimum_image(
                    self.source_coordinates - query[None]
                )
                distance_all = displacement_all.norm(dim=-1)
                mapped = distance_all.argmin()[None]
                displacement = displacement_all[mapped]
                distance = distance_all[mapped]
            # Stable physical order: distance first and source index second.
            order = np.lexsort((mapped.numpy(), distance.double().numpy()))
            order = torch.as_tensor(order, dtype=torch.long)
            mapped = mapped[order]
            displacement = displacement[order]
            distance = distance[order]
            normalized_distance = distance / safe_radius
            relative = torch.cat(
                (
                    displacement / safe_radius,
                    normalized_distance[:, None],
                ),
                dim=-1,
            )
            weights = self.source_weights[mapped]
            if self.cutoff_power is not None:
                cutoff = (1.0 - normalized_distance.square()).clamp_min(0.0).pow(
                    self.cutoff_power
                )
                weights = weights * cutoff
                positive = weights > 0
                mapped = mapped[positive]
                relative = relative[positive]
                weights = weights[positive]
            source_rows.append(mapped)
            relative_rows.append(relative)
            log_weight_rows.append(weights.log())
            row_ptr.append(row_ptr[-1] + mapped.numel())

        source_indices = torch.cat(source_rows)
        relative_features = torch.cat(relative_rows)
        log_weights = torch.cat(log_weight_rows)
        row_ptr_tensor = torch.as_tensor(row_ptr, dtype=torch.long)
        counts = row_ptr_tensor[1:] - row_ptr_tensor[:-1]
        edge_queries = torch.arange(coordinates.shape[0]).repeat_interleave(counts)
        return RaggedNeighborhood(
            row_ptr=row_ptr_tensor,
            source_indices=source_indices,
            edge_queries=edge_queries,
            relative_features=relative_features,
            log_weights=log_weights,
            query_mask=torch.ones(coordinates.shape[0], dtype=torch.bool),
        )


def _point_batch(tensor: torch.Tensor, *, name: str, dimension: int) -> torch.Tensor:
    if tensor.ndim == 2:
        tensor = tensor[None]
    if tensor.ndim != 3 or tensor.shape[-1] != dimension:
        raise ValueError(f"{name} must have shape [batch or 1, points, {dimension}]")
    return tensor


def _match_batch(tensor: torch.Tensor, batch_size: int, *, name: str) -> torch.Tensor:
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    raise ValueError(f"{name} batch size must be 1 or {batch_size}")


def build_neighborhood(
    query_coordinates: torch.Tensor,
    source_coordinates: torch.Tensor,
    source_weights: torch.Tensor,
    *,
    domain: BoxDomain,
    radius: float,
    max_neighbors: int | None = None,
    source_mask: torch.Tensor | None = None,
    query_mask: torch.Tensor | None = None,
    cutoff_power: float | None = None,
    ensure_nearest: bool = True,
) -> Neighborhood:
    """Build a physical-radius neighborhood with explicit source measures."""

    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if cutoff_power is not None and cutoff_power <= 0.0:
        raise ValueError("cutoff_power must be positive")
    query_coordinates = _point_batch(
        query_coordinates, name="query_coordinates", dimension=domain.dimension
    )
    source_coordinates = _point_batch(
        source_coordinates, name="source_coordinates", dimension=domain.dimension
    )
    if source_weights.ndim == 1:
        source_weights = source_weights[None]
    candidate_batches = [
        query_coordinates.shape[0],
        source_coordinates.shape[0],
        source_weights.shape[0],
    ]
    if source_mask is not None:
        candidate_batches.append(1 if source_mask.ndim == 1 else source_mask.shape[0])
    if query_mask is not None:
        candidate_batches.append(1 if query_mask.ndim == 1 else query_mask.shape[0])
    batch_size = max(candidate_batches)
    query_coordinates = _match_batch(query_coordinates, batch_size, name="query_coordinates")
    source_coordinates = _match_batch(source_coordinates, batch_size, name="source_coordinates")
    n_source = source_coordinates.shape[1]
    if n_source < 1:
        raise ValueError("source point cloud cannot be empty")

    source_weights = _match_batch(source_weights, batch_size, name="source_weights")
    if source_weights.shape[1] != n_source:
        raise ValueError("source_weights must contain one weight per source point")
    if bool((source_weights < 0).any()):
        raise ValueError("source_weights cannot be negative")

    if source_mask is None:
        source_mask = torch.ones(
            batch_size, n_source, dtype=torch.bool, device=source_coordinates.device
        )
    else:
        if source_mask.ndim == 1:
            source_mask = source_mask[None]
        source_mask = _match_batch(source_mask, batch_size, name="source_mask").bool()
    n_query = query_coordinates.shape[1]
    if query_mask is None:
        query_mask = torch.ones(
            batch_size, n_query, dtype=torch.bool, device=query_coordinates.device
        )
    else:
        if query_mask.ndim == 1:
            query_mask = query_mask[None]
        query_mask = _match_batch(query_mask, batch_size, name="query_mask").bool()

    displacement = source_coordinates[:, None] - query_coordinates[:, :, None]
    displacement = domain.minimum_image(displacement)
    distances = displacement.norm(dim=-1)
    selectable = source_mask[:, None] & (source_weights[:, None] > 0)
    selection_distances = distances.masked_fill(~selectable, torch.inf)
    if max_neighbors is None:
        radius_candidates = selectable & (distances <= radius)
        if cutoff_power is not None:
            radius_candidates &= distances < radius
        k = max(1, int(radius_candidates.sum(dim=-1).max().item()))
    else:
        k = min(n_source, int(max_neighbors))
    if k < 1:
        raise ValueError("max_neighbors must be positive")
        # Stable sorting makes the neighbor cap deterministic for equal
        # distances. Lower source indices win ties.
    source_indices = torch.argsort(
        selection_distances, dim=-1, stable=True
    )[..., :k]
    neighbor_distances = selection_distances.gather(2, source_indices)
    gather_index = source_indices[..., None].expand(-1, -1, -1, domain.dimension)
    neighbor_displacement = displacement.gather(2, gather_index)
    valid = torch.isfinite(neighbor_distances) & (neighbor_distances <= radius)
    if ensure_nearest:
        has_source = selectable.any(dim=-1).squeeze(1)
        valid[..., 0] |= has_source[:, None]
    valid &= query_mask[..., None]

    safe_radius = max(float(radius), torch.finfo(query_coordinates.dtype).eps)
    normalized_distance = neighbor_distances / safe_radius
    relative_features = torch.cat(
        (neighbor_displacement / safe_radius, normalized_distance[..., None]), dim=-1
    )
    neighbor_weights = source_weights[:, None, :].expand(-1, n_query, -1).gather(
        2, source_indices
    )
    if cutoff_power is not None:
        cutoff = (1.0 - normalized_distance.square()).clamp_min(0.0).pow(cutoff_power)
        neighbor_weights = neighbor_weights * cutoff
        valid &= neighbor_weights > 0
    # Masked sources can have infinite selection distances. Do not feed these
    # padding features through a learned bias MLP: even a zero attention
    # coefficient can otherwise leave NaN parameter gradients (0 * inf).
    relative_features = torch.where(
        valid[..., None], relative_features, torch.zeros_like(relative_features)
    )
    tiny = torch.finfo(source_weights.dtype).tiny
    log_weights = neighbor_weights.clamp_min(tiny).log()
    return Neighborhood(
        source_indices=source_indices,
        relative_features=relative_features,
        valid_mask=valid,
        log_weights=log_weights,
        query_mask=query_mask,
    )


def gather_neighbors(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather ``[B, source, ...]`` values into ``[B, query, neighbor, ...]``."""

    if values.ndim < 3 or indices.ndim != 3:
        raise ValueError("values and indices must be batched tensors")
    if indices.shape[0] == 1 and values.shape[0] > 1:
        indices = indices.expand(values.shape[0], -1, -1)
    if indices.shape[0] != values.shape[0]:
        raise ValueError("values and indices batch dimensions are inconsistent")
    batch = torch.arange(values.shape[0], device=values.device)[:, None, None]
    return values[batch, indices]

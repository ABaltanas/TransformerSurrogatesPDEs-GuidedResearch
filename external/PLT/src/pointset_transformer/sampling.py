"""Checkpointable point sampling and reusable induced radius graphs."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import torch

from .domains import BoxDomain
from .geometry import (
    BatchedRaggedNeighborhood,
    Neighborhood,
    RadiusSearchIndex,
)


@dataclass(frozen=True)
class InducedPointCloud:
    """One selected point cloud and its induced self-attention geometry."""

    indices: torch.Tensor
    coordinates: torch.Tensor
    weights: torch.Tensor
    neighborhood: Neighborhood


@dataclass(frozen=True)
class InducedPointCloudBatch:
    """Selected point clouds from potentially different discretizations.

    ``indices`` contains indices into each sample's original discretization and
    uses ``-1`` for padding. All other tensors and the neighborhood use the
    shared padded point dimension. The explicit mask makes this representation
    directly consumable by PLT. Equal-size accelerated
    batches may instead carry a flattened :class:`BatchedRaggedNeighborhood`;
    the point tensors retain their ordinary batched shape.
    """

    indices: torch.Tensor
    coordinates: torch.Tensor
    weights: torch.Tensor
    mask: torch.Tensor
    neighborhood: Neighborhood | BatchedRaggedNeighborhood


@dataclass(frozen=True)
class InducedCrossPointCloudBatch:
    """Two sampled point clouds and their induced query-to-source geometry.

    Source and query indices refer to the same original discretization but are
    sampled independently. The neighborhood contains only physical-radius
    edges from the selected queries to the selected sources; it never inserts
    a source outside the configured radius.
    """

    source_indices: torch.Tensor
    query_indices: torch.Tensor
    source_coordinates: torch.Tensor
    query_coordinates: torch.Tensor
    source_weights: torch.Tensor
    query_weights: torch.Tensor
    source_mask: torch.Tensor
    query_mask: torch.Tensor
    neighborhood: Neighborhood | BatchedRaggedNeighborhood


class RadiusGraphIndex:
    """Precompute one discretization's graph and induce sampled subgraphs.

    Coordinates and physical point measures belong to one particular sample.
    Construct one index per distinct geometry/discretization and reuse it when
    different point subsets are drawn from that sample. The stored graph is
    linear in the number of physical radius edges; inducing a subset avoids a
    dense pairwise-distance calculation.
    """

    def __init__(
        self,
        coordinates: torch.Tensor,
        weights: torch.Tensor,
        *,
        domain: BoxDomain,
        radius: float,
        cutoff_power: float | None = None,
        compress_relative_offsets: bool | str = False,
    ) -> None:
        coordinates = torch.as_tensor(coordinates)
        weights = torch.as_tensor(weights)
        if coordinates.ndim != 2 or coordinates.shape[1] != domain.dimension:
            raise ValueError(
                "coordinates must have shape [points, domain.dimension]"
            )
        if weights.ndim != 1 or weights.numel() != coordinates.shape[0]:
            raise ValueError("weights must contain one value per point")
        if coordinates.shape[0] < 1:
            raise ValueError("a radius graph requires at least one point")
        if not coordinates.dtype.is_floating_point:
            raise ValueError("coordinates must use a floating dtype")
        weights = weights.to(dtype=coordinates.dtype, device=coordinates.device)
        if bool((weights <= 0).any()):
            raise ValueError("weights must be strictly positive")

        self.coordinates = coordinates.detach().cpu().contiguous()
        self.weights = weights.detach().cpu().contiguous()
        self.domain = domain
        self.radius = float(radius)
        self.cutoff_power = (
            None if cutoff_power is None else float(cutoff_power)
        )
        if isinstance(compress_relative_offsets, str):
            relative_compression = compress_relative_offsets.lower()
            if relative_compression not in {"none", "exact", "quantized"}:
                raise ValueError(
                    "compress_relative_offsets must be false, true, 'exact', "
                    "or 'quantized'"
                )
        else:
            # A true boolean selects quantized relative-offset compression.
            relative_compression = (
                "quantized" if compress_relative_offsets else "none"
            )
        self.relative_offset_compression = relative_compression
        self.compress_relative_offsets = relative_compression != "none"
        search = RadiusSearchIndex(
            self.coordinates,
            self.weights,
            domain=domain,
            radius=self.radius,
            cutoff_power=self.cutoff_power,
        )
        self._full_graph = search.query_indices(
            torch.arange(self.coordinates.shape[0], dtype=torch.long)
        )
        counts = self._full_graph.row_ptr[1:] - self._full_graph.row_ptr[:-1]
        n_neighbors = int(counts.max())
        self._source_indices = torch.empty(
            (self.n_points, n_neighbors), dtype=torch.long
        )
        self._relative_features = torch.zeros(
            (self.n_points, n_neighbors, domain.dimension + 1),
            dtype=self.coordinates.dtype,
        )
        self._log_weights = torch.zeros(
            (self.n_points, n_neighbors), dtype=self.coordinates.dtype
        )
        self._valid_mask = torch.zeros(
            (self.n_points, n_neighbors), dtype=torch.bool
        )
        for query in range(self.n_points):
            start = int(self._full_graph.row_ptr[query])
            stop = int(self._full_graph.row_ptr[query + 1])
            count = stop - start
            self._source_indices[query] = query
            self._source_indices[query, :count] = (
                self._full_graph.source_indices[start:stop]
            )
            self._relative_features[query, :count] = (
                self._full_graph.relative_features[start:stop]
            )
            self._log_weights[query, :count] = (
                self._full_graph.log_weights[start:stop]
            )
            self._valid_mask[query, :count] = True

        self._unique_relative_features: torch.Tensor | None = None
        self._relative_indices: torch.Tensor | None = None
        if self.relative_offset_compression == "exact":
            # Exact floating-point identity preserves bitwise relative inputs.
            # Repeated offsets are discovered once on the precomputed graph.
            flat = self._relative_features.reshape(
                -1, self.domain.dimension + 1
            )
            self._unique_relative_features, inverse = torch.unique(
                flat, dim=0, sorted=True, return_inverse=True
            )
            self._unique_relative_features = (
                self._unique_relative_features.contiguous()
            )
            self._relative_indices = inverse.reshape_as(
                self._valid_mask
            ).contiguous()
        elif self.relative_offset_compression == "quantized":
            # Quantizing only at floating-point roundoff identifies translated
            # copies of the same regular-grid offset without merging distinct
            # physical offsets.  Irregular meshes remain valid; they simply
            # receive a larger table.
            tolerance = 64.0 * torch.finfo(self.coordinates.dtype).eps
            flat = self._relative_features.reshape(
                -1, self.domain.dimension + 1
            )
            valid = self._valid_mask.reshape(-1)
            keys = torch.round(flat / tolerance).to(torch.int64)
            keys = torch.where(valid[:, None], keys, torch.zeros_like(keys))
            unique_keys, inverse = torch.unique(
                keys, dim=0, sorted=True, return_inverse=True
            )
            self._unique_relative_features = (
                unique_keys.to(self.coordinates.dtype) * tolerance
            ).contiguous()
            self._relative_indices = inverse.reshape_as(self._valid_mask).contiguous()
        self._device_cache: dict[
            tuple[str, int | None, torch.dtype], tuple[torch.Tensor, ...]
        ] = {}
        self._csr_pattern_cache: dict[
            tuple[str, int | None, int, int, int],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}

    @property
    def n_points(self) -> int:
        """Number of points in the indexed discretization."""

        return int(self.coordinates.shape[0])

    @property
    def n_edges(self) -> int:
        """Number of directed edges in the complete physical-radius graph."""

        return self._full_graph.n_edges

    @property
    def n_unique_relative_features(self) -> int | None:
        """Size of the optional exact or quantized relative-feature table."""

        if self._unique_relative_features is None:
            return None
        return int(self._unique_relative_features.shape[0])

    def induce(
        self,
        indices: torch.Tensor | Sequence[int],
        *,
        max_neighbors: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> InducedPointCloud:
        """Return the graph induced by selected points of this discretization."""

        indices = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        if indices.ndim != 1 or indices.numel() < 1:
            raise ValueError("indices must be a non-empty one-dimensional tensor")
        if bool(((indices < 0) | (indices >= self.n_points)).any()):
            raise ValueError("sampled point indices are out of bounds")
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError("sampled point indices must be unique")
        if max_neighbors is not None and int(max_neighbors) < 1:
            raise ValueError("max_neighbors must be positive or None")

        n_selected = int(indices.numel())
        global_to_local = torch.full((self.n_points,), -1, dtype=torch.long)
        global_to_local[indices] = torch.arange(n_selected, dtype=torch.long)
        row_ptr = self._full_graph.row_ptr
        local_rows: list[torch.Tensor] = []
        relative_rows: list[torch.Tensor] = []
        log_weight_rows: list[torch.Tensor] = []
        for local_query, global_query in enumerate(indices.tolist()):
            start = int(row_ptr[global_query])
            stop = int(row_ptr[global_query + 1])
            global_sources = self._full_graph.source_indices[start:stop]
            local_sources = global_to_local[global_sources]
            keep = local_sources >= 0
            local_sources = local_sources[keep]
            relative = self._full_graph.relative_features[start:stop][keep]
            log_weights = self._full_graph.log_weights[start:stop][keep]
            if local_sources.numel() == 0:
                # The selected query is always an admissible source, but keep a
                # defensive fallback for custom domains and numerical edge cases.
                local_sources = torch.tensor([local_query], dtype=torch.long)
                relative = torch.zeros(
                    (1, self.domain.dimension + 1),
                    dtype=self.coordinates.dtype,
                )
                log_weights = self.weights[indices[local_query]].log()[None]

            # Match build_neighborhood: distance first, then selected-source
            # order for deterministic ties.
            local_order = torch.argsort(local_sources, stable=True)
            distance_order = torch.argsort(
                relative[local_order, -1], stable=True
            )
            order = local_order[distance_order]
            if max_neighbors is not None:
                order = order[: int(max_neighbors)]
            local_rows.append(local_sources[order])
            relative_rows.append(relative[order])
            log_weight_rows.append(log_weights[order])

        n_neighbors = max(int(row.numel()) for row in local_rows)
        source_indices = torch.empty(
            (1, n_selected, n_neighbors), dtype=torch.long
        )
        relative_features = torch.zeros(
            (1, n_selected, n_neighbors, self.domain.dimension + 1),
            dtype=self.coordinates.dtype,
        )
        valid_mask = torch.zeros(
            (1, n_selected, n_neighbors), dtype=torch.bool
        )
        log_weights = torch.zeros(
            (1, n_selected, n_neighbors), dtype=self.coordinates.dtype
        )
        for query, (sources, relative, source_log_weights) in enumerate(
            zip(local_rows, relative_rows, log_weight_rows, strict=True)
        ):
            count = int(sources.numel())
            source_indices[0, query] = query
            source_indices[0, query, :count] = sources
            relative_features[0, query, :count] = relative
            valid_mask[0, query, :count] = True
            log_weights[0, query, :count] = source_log_weights

        requested_device = torch.device("cpu" if device is None else device)
        requested_dtype = self.coordinates.dtype if dtype is None else dtype
        neighborhood = Neighborhood(
            source_indices=source_indices.to(requested_device),
            relative_features=relative_features.to(
                device=requested_device, dtype=requested_dtype
            ),
            valid_mask=valid_mask.to(requested_device),
            log_weights=log_weights.to(
                device=requested_device, dtype=requested_dtype
            ),
            query_mask=torch.ones(
                (1, n_selected), dtype=torch.bool, device=requested_device
            ),
        )
        return InducedPointCloud(
            indices=indices.to(requested_device),
            coordinates=self.coordinates[indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            weights=self.weights[indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            neighborhood=neighborhood,
        )

    def induce_batch(
        self,
        indices: torch.Tensor,
        *,
        max_neighbors: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> InducedPointCloudBatch:
        """Vectorized induction for equal-size subsets of one discretization."""

        indices = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        if indices.ndim != 2 or indices.shape[1] < 1:
            raise ValueError("indices must have shape [batch, selected points]")
        if bool(((indices < 0) | (indices >= self.n_points)).any()):
            raise ValueError("sampled point indices are out of bounds")
        if any(torch.unique(row).numel() != row.numel() for row in indices):
            raise ValueError("sampled point indices must be unique within each sample")
        if max_neighbors is not None and int(max_neighbors) < 1:
            raise ValueError("max_neighbors must be positive or None")

        batch_size, n_selected = indices.shape
        global_to_local = torch.full(
            (batch_size, self.n_points), -1, dtype=torch.long
        )
        local_points = torch.arange(n_selected, dtype=torch.long)[None].expand(
            batch_size, -1
        )
        global_to_local.scatter_(1, indices, local_points)
        global_sources = self._source_indices[indices]
        local_sources = global_to_local.gather(
            1, global_sources.reshape(batch_size, -1)
        ).reshape_as(global_sources)
        valid = self._valid_mask[indices] & (local_sources >= 0)
        relative = self._relative_features[indices]
        log_weights = self._log_weights[indices]

        # Compact valid sources while matching build_neighborhood's stable
        # distance-then-selected-index ordering.
        sentinel = n_selected
        source_order = torch.argsort(
            local_sources.masked_fill(~valid, sentinel), dim=-1, stable=True
        )
        ordered_distance = relative[..., -1].gather(-1, source_order)
        ordered_valid = valid.gather(-1, source_order)
        distance_order = torch.argsort(
            ordered_distance.masked_fill(~ordered_valid, torch.inf),
            dim=-1,
            stable=True,
        )
        order = source_order.gather(-1, distance_order)
        available = int(order.shape[-1])
        sampled_maximum = max(1, int(valid.sum(dim=-1).max()))
        n_neighbors = min(available, sampled_maximum)
        if max_neighbors is not None:
            n_neighbors = min(n_neighbors, int(max_neighbors))
        order = order[..., :n_neighbors]
        local_sources = local_sources.gather(-1, order)
        valid = valid.gather(-1, order)
        relative = relative.gather(
            -2, order[..., None].expand(-1, -1, -1, relative.shape[-1])
        )
        log_weights = log_weights.gather(-1, order)
        local_sources = torch.where(
            valid, local_sources, local_points[..., None]
        )
        relative = relative * valid[..., None]
        log_weights = log_weights * valid

        requested_device = torch.device("cpu" if device is None else device)
        requested_dtype = self.coordinates.dtype if dtype is None else dtype
        mask = torch.ones(
            (batch_size, n_selected), dtype=torch.bool, device=requested_device
        )
        return InducedPointCloudBatch(
            indices=indices.to(requested_device),
            coordinates=self.coordinates[indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            weights=self.weights[indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            mask=mask,
            neighborhood=Neighborhood(
                source_indices=local_sources.to(requested_device),
                relative_features=relative.to(
                    device=requested_device, dtype=requested_dtype
                ),
                valid_mask=valid.to(requested_device),
                log_weights=log_weights.to(
                    device=requested_device, dtype=requested_dtype
                ),
                query_mask=mask,
            ),
        )

    def _cached_device_graph(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, ...]:
        cache_key = (device.type, device.index, dtype)
        cached = self._device_cache.get(cache_key)
        if cached is not None:
            return cached
        fields: list[torch.Tensor] = [
            self.coordinates.to(device=device, dtype=dtype),
            self.weights.to(device=device, dtype=dtype),
            self._source_indices.to(device=device),
            self._relative_features.to(device=device, dtype=dtype),
            self._log_weights.to(device=device, dtype=dtype),
            self._valid_mask.to(device=device),
        ]
        if self._unique_relative_features is not None:
            assert self._relative_indices is not None
            fields.extend(
                (
                    self._unique_relative_features.to(
                        device=device, dtype=dtype
                    ),
                    self._relative_indices.to(device=device),
                )
            )
        cached = tuple(fields)
        self._device_cache[cache_key] = cached
        return cached

    def induce_batch_fast(
        self,
        indices: torch.Tensor,
        *,
        max_neighbors: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        fixed_width: bool = True,
        validate_indices: bool = True,
    ) -> InducedPointCloudBatch:
        """Induce a batch using the graph's precomputed physical ordering.

        Unlike :meth:`induce_batch`, this path performs compaction on the
        requested execution device, reuses cached graph tensors, and does not
        repeat the distance/source tie sorts.  Full graph rows are already
        sorted by distance and global source index.  Consequently the only
        possible semantic difference is which globally equidistant source is
        retained when ``max_neighbors`` truncates a tie.

        ``fixed_width=True`` always emits the configured padded width.  This
        keeps accelerator shapes static across randomly sampled batches and is
        preferable for compiled/fused model execution.
        """

        cpu_indices = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        if cpu_indices.ndim != 2 or cpu_indices.shape[1] < 1:
            raise ValueError("indices must have shape [batch, selected points]")
        if validate_indices:
            if bool(((cpu_indices < 0) | (cpu_indices >= self.n_points)).any()):
                raise ValueError("sampled point indices are out of bounds")
            if any(torch.unique(row).numel() != row.numel() for row in cpu_indices):
                raise ValueError(
                    "sampled point indices must be unique within each sample"
                )
        if max_neighbors is not None and int(max_neighbors) < 1:
            raise ValueError("max_neighbors must be positive or None")

        requested_device = torch.device("cpu" if device is None else device)
        requested_dtype = self.coordinates.dtype if dtype is None else dtype
        cached = self._cached_device_graph(requested_device, requested_dtype)
        coordinates, weights, sources, relative, log_weights, graph_valid = cached[:6]
        relative_table = cached[6] if len(cached) == 8 else None
        graph_relative_indices = cached[7] if len(cached) == 8 else None
        selected = cpu_indices.to(device=requested_device, non_blocking=True)
        batch_size, n_selected = selected.shape
        global_to_local = torch.full(
            (batch_size, self.n_points),
            -1,
            dtype=torch.long,
            device=requested_device,
        )
        local_points = torch.arange(
            n_selected, dtype=torch.long, device=requested_device
        )[None].expand(batch_size, -1)
        global_to_local.scatter_(1, selected, local_points)

        global_sources = sources[selected]
        local_sources = global_to_local.gather(
            1, global_sources.reshape(batch_size, -1)
        ).reshape_as(global_sources)
        valid = graph_valid[selected] & (local_sources >= 0)
        selected_relative = relative[selected]
        selected_log_weights = log_weights[selected]
        selected_relative_indices = (
            None
            if graph_relative_indices is None
            else graph_relative_indices[selected]
        )

        # Full graph rows already have the required physical-distance order.
        # Unique positional priorities allow top-k to compact the nearest
        # selected sources without repeating the distance and index sorts.
        available = int(valid.shape[-1])
        if max_neighbors is None:
            width = available
        else:
            width = min(available, int(max_neighbors))
        if not fixed_width:
            width = min(width, max(1, int(valid.sum(dim=-1).max())))
        positions = torch.arange(
            available, dtype=torch.long, device=requested_device
        )
        priorities = torch.where(
            valid,
            available - positions,
            torch.full_like(positions, -1),
        )
        order = priorities.topk(
            width, dim=-1, largest=True, sorted=True
        ).indices
        local_sources = local_sources.gather(-1, order)
        valid = valid.gather(-1, order)
        selected_relative = selected_relative.gather(
            -2,
            order[..., None].expand(
                -1, -1, -1, selected_relative.shape[-1]
            ),
        )
        selected_log_weights = selected_log_weights.gather(-1, order)
        if selected_relative_indices is not None:
            selected_relative_indices = selected_relative_indices.gather(-1, order)
        local_sources = torch.where(valid, local_sources, local_points[..., None])
        selected_relative = selected_relative * valid[..., None]
        selected_log_weights = selected_log_weights * valid
        if selected_relative_indices is not None:
            selected_relative_indices = selected_relative_indices * valid

        mask = torch.ones(
            (batch_size, n_selected),
            dtype=torch.bool,
            device=requested_device,
        )
        return InducedPointCloudBatch(
            indices=selected,
            coordinates=coordinates[selected],
            weights=weights[selected],
            mask=mask,
            neighborhood=Neighborhood(
                source_indices=local_sources,
                relative_features=selected_relative,
                valid_mask=valid,
                log_weights=selected_log_weights,
                query_mask=mask,
                unique_relative_features=(
                    None if relative_table is None else relative_table[None]
                ),
                relative_indices=selected_relative_indices,
            ),
        )

    def induce_batch_csr_fast(
        self,
        indices: torch.Tensor,
        *,
        max_neighbors: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        validate_indices: bool = True,
    ) -> InducedPointCloudBatch:
        """Induce a fixed-width batched CSR graph directly on its device.

        This is the fused-attention counterpart of :meth:`induce_batch_fast`.
        It performs the same selected-source intersection and physical-order
        compaction, but emits flattened batch-offset source indices and cached
        CSR row/query patterns immediately. No padded ``Neighborhood`` is
        constructed and no dynamic edge compaction is required.
        """

        cpu_indices = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        if cpu_indices.ndim != 2 or cpu_indices.shape[1] < 1:
            raise ValueError("indices must have shape [batch, selected points]")
        if validate_indices:
            if bool(((cpu_indices < 0) | (cpu_indices >= self.n_points)).any()):
                raise ValueError("sampled point indices are out of bounds")
            if any(
                torch.unique(row).numel() != row.numel()
                for row in cpu_indices
            ):
                raise ValueError(
                    "sampled point indices must be unique within each sample"
                )
        width = int(max_neighbors)
        if width < 1:
            raise ValueError("max_neighbors must be positive")

        requested_device = torch.device("cpu" if device is None else device)
        requested_dtype = self.coordinates.dtype if dtype is None else dtype
        cached = self._cached_device_graph(requested_device, requested_dtype)
        coordinates, weights, sources, relative, log_weights, graph_valid = cached[:6]
        relative_table = cached[6] if len(cached) == 8 else None
        graph_relative_indices = cached[7] if len(cached) == 8 else None
        available = int(sources.shape[-1])
        width = min(width, available)

        selected = cpu_indices.to(device=requested_device, non_blocking=True)
        batch_size, n_selected = selected.shape
        global_to_local = torch.full(
            (batch_size, self.n_points),
            -1,
            dtype=torch.long,
            device=requested_device,
        )
        local_points = torch.arange(
            n_selected, dtype=torch.long, device=requested_device
        )[None].expand(batch_size, -1)
        global_to_local.scatter_(1, selected, local_points)

        global_sources = sources[selected]
        local_sources = global_to_local.gather(
            1, global_sources.reshape(batch_size, -1)
        ).reshape_as(global_sources)
        valid = graph_valid[selected] & (local_sources >= 0)
        selected_relative = relative[selected]
        selected_log_weights = log_weights[selected]
        selected_relative_indices = (
            None
            if graph_relative_indices is None
            else graph_relative_indices[selected]
        )

        positions = torch.arange(
            available, dtype=torch.long, device=requested_device
        )
        priorities = torch.where(
            valid,
            available - positions,
            torch.full_like(positions, -1),
        )
        order = priorities.topk(
            width, dim=-1, largest=True, sorted=True
        ).indices
        local_sources = local_sources.gather(-1, order)
        valid = valid.gather(-1, order)
        selected_relative = selected_relative.gather(
            -2,
            order[..., None].expand(
                -1, -1, -1, selected_relative.shape[-1]
            ),
        )
        selected_log_weights = selected_log_weights.gather(-1, order)
        if selected_relative_indices is not None:
            selected_relative_indices = selected_relative_indices.gather(
                -1, order
            )

        local_sources = torch.where(
            valid, local_sources, local_points[..., None]
        )
        selected_relative = torch.where(
            valid[..., None],
            selected_relative,
            torch.zeros_like(selected_relative),
        )
        selected_log_weights = torch.where(
            valid,
            selected_log_weights,
            torch.full_like(selected_log_weights, -torch.inf),
        )
        if selected_relative_indices is not None:
            selected_relative_indices = torch.where(
                valid,
                selected_relative_indices,
                torch.zeros_like(selected_relative_indices),
            )

        pattern_key = (
            requested_device.type,
            requested_device.index,
            batch_size,
            n_selected,
            width,
        )
        pattern = self._csr_pattern_cache.get(pattern_key)
        if pattern is None:
            row_ptr = torch.arange(
                batch_size * n_selected + 1,
                device=requested_device,
                dtype=torch.int32,
            ) * width
            edge_queries = torch.arange(
                batch_size * n_selected,
                device=requested_device,
                dtype=torch.int32,
            ).repeat_interleave(width)
            pattern = (row_ptr, edge_queries)
            self._csr_pattern_cache[pattern_key] = pattern
        row_ptr, edge_queries = pattern

        batch_offsets = (
            torch.arange(
                batch_size,
                device=requested_device,
                dtype=local_sources.dtype,
            )[:, None, None]
            * n_selected
        )
        flat_sources = local_sources + batch_offsets
        mask = torch.ones(
            (batch_size, n_selected),
            dtype=torch.bool,
            device=requested_device,
        )
        neighborhood = BatchedRaggedNeighborhood(
            row_ptr=row_ptr,
            source_indices=flat_sources.reshape(-1).to(torch.int32).contiguous(),
            edge_queries=edge_queries,
            relative_features=selected_relative.reshape(
                -1, selected_relative.shape[-1]
            ).contiguous(),
            log_weights=selected_log_weights.reshape(-1).contiguous(),
            query_mask=mask,
            batch_size=batch_size,
            queries_per_batch=n_selected,
            sources_per_batch=n_selected,
            max_neighbors=width,
            unique_relative_features=relative_table,
            relative_indices=(
                None
                if selected_relative_indices is None
                else selected_relative_indices.reshape(-1)
                .to(torch.int32)
                .contiguous()
            ),
        )
        return InducedPointCloudBatch(
            indices=selected,
            coordinates=coordinates[selected],
            weights=weights[selected],
            mask=mask,
            neighborhood=neighborhood,
        )

    def induce_full_source_cross_batch_csr_fast(
        self,
        query_indices: torch.Tensor,
        *,
        max_neighbors: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        validate_indices: bool = True,
    ) -> InducedCrossPointCloudBatch:
        """Select query rows while retaining the complete source point cloud.

        This is the exact sampled-query geometry for local cross-attention.
        Every row is copied directly from the precomputed full radius graph;
        only its query index and batch source offset change. Consequently a
        query has identical local sources, relative features, and quadrature
        weights whether evaluated alone, in a random subset, or as part of the
        complete field.
        """

        cpu_queries = torch.as_tensor(
            query_indices, dtype=torch.long, device="cpu"
        )
        if cpu_queries.ndim == 1:
            cpu_queries = cpu_queries[None]
        if cpu_queries.ndim != 2 or cpu_queries.shape[1] < 1:
            raise ValueError(
                "query_indices must have shape [batch, selected queries]"
            )
        if validate_indices:
            if bool(((cpu_queries < 0) | (cpu_queries >= self.n_points)).any()):
                raise ValueError("query indices are out of bounds")
            if any(
                torch.unique(row).numel() != row.numel()
                for row in cpu_queries
            ):
                raise ValueError("query indices must be unique within each sample")
        width = int(max_neighbors)
        if width < 1:
            raise ValueError("max_neighbors must be positive")

        requested_device = torch.device("cpu" if device is None else device)
        requested_dtype = self.coordinates.dtype if dtype is None else dtype
        cached = self._cached_device_graph(requested_device, requested_dtype)
        coordinates, weights, sources, relative, log_weights, graph_valid = cached[:6]
        relative_table = cached[6] if len(cached) == 8 else None
        graph_relative_indices = cached[7] if len(cached) == 8 else None
        width = min(width, int(sources.shape[-1]))

        queries = cpu_queries.to(
            device=requested_device, non_blocking=True
        )
        batch_size, n_queries = queries.shape
        selected_sources = sources[queries, :width]
        selected_relative = relative[queries, :width]
        selected_log_weights = log_weights[queries, :width]
        valid = graph_valid[queries, :width]
        selected_relative_indices = (
            None
            if graph_relative_indices is None
            else graph_relative_indices[queries, :width]
        )

        # Fixed-width rows avoid dynamic edge compaction. Invalid tail slots
        # receive negative-infinite log weights and therefore no attention mass.
        selected_sources = torch.where(
            valid, selected_sources, queries[..., None]
        )
        selected_relative = torch.where(
            valid[..., None],
            selected_relative,
            torch.zeros_like(selected_relative),
        )
        selected_log_weights = torch.where(
            valid,
            selected_log_weights,
            torch.full_like(selected_log_weights, -torch.inf),
        )
        if selected_relative_indices is not None:
            selected_relative_indices = torch.where(
                valid,
                selected_relative_indices,
                torch.zeros_like(selected_relative_indices),
            )

        pattern_key = (
            requested_device.type,
            requested_device.index,
            batch_size,
            n_queries,
            width,
        )
        pattern = self._csr_pattern_cache.get(pattern_key)
        if pattern is None:
            row_ptr = torch.arange(
                batch_size * n_queries + 1,
                device=requested_device,
                dtype=torch.int32,
            ) * width
            edge_queries = torch.arange(
                batch_size * n_queries,
                device=requested_device,
                dtype=torch.int32,
            ).repeat_interleave(width)
            pattern = (row_ptr, edge_queries)
            self._csr_pattern_cache[pattern_key] = pattern
        row_ptr, edge_queries = pattern

        batch_offsets = (
            torch.arange(
                batch_size,
                device=requested_device,
                dtype=selected_sources.dtype,
            )[:, None, None]
            * self.n_points
        )
        flat_sources = selected_sources + batch_offsets
        source_mask = torch.ones(
            (batch_size, self.n_points),
            dtype=torch.bool,
            device=requested_device,
        )
        query_mask = torch.ones(
            (batch_size, n_queries),
            dtype=torch.bool,
            device=requested_device,
        )
        full_indices = torch.arange(
            self.n_points, device=requested_device, dtype=torch.long
        )[None].expand(batch_size, -1)
        return InducedCrossPointCloudBatch(
            source_indices=full_indices,
            query_indices=queries,
            source_coordinates=coordinates[None].expand(batch_size, -1, -1),
            query_coordinates=coordinates[queries],
            source_weights=weights[None].expand(batch_size, -1),
            query_weights=weights[queries],
            source_mask=source_mask,
            query_mask=query_mask,
            neighborhood=BatchedRaggedNeighborhood(
                row_ptr=row_ptr,
                source_indices=flat_sources.reshape(-1)
                .to(torch.int32)
                .contiguous(),
                edge_queries=edge_queries,
                relative_features=selected_relative.reshape(
                    -1, selected_relative.shape[-1]
                ).contiguous(),
                log_weights=selected_log_weights.reshape(-1).contiguous(),
                query_mask=query_mask,
                batch_size=batch_size,
                queries_per_batch=n_queries,
                sources_per_batch=self.n_points,
                max_neighbors=width,
                unique_relative_features=relative_table,
                relative_indices=(
                    None
                    if selected_relative_indices is None
                    else selected_relative_indices.reshape(-1)
                    .to(torch.int32)
                    .contiguous()
                ),
            ),
        )

    def supported_queries(
        self,
        source_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Return which original points have a selected source in their ball.

        ``source_indices`` has shape ``[batch, selected_sources]``. The result
        has shape ``[batch, n_points]`` and is computed only from the stored
        graph, without a new spatial search.
        """

        source_indices = torch.as_tensor(
            source_indices, dtype=torch.long, device="cpu"
        )
        if source_indices.ndim == 1:
            source_indices = source_indices[None]
        if source_indices.ndim != 2 or source_indices.shape[1] < 1:
            raise ValueError(
                "source_indices must have shape [batch, selected sources]"
            )
        if bool(
            ((source_indices < 0) | (source_indices >= self.n_points)).any()
        ):
            raise ValueError("sampled source indices are out of bounds")
        if any(
            torch.unique(row).numel() != row.numel()
            for row in source_indices
        ):
            raise ValueError("sampled source indices must be unique")

        batch_size = source_indices.shape[0]
        selected = torch.zeros(
            (batch_size, self.n_points), dtype=torch.bool
        )
        selected.scatter_(1, source_indices, True)
        full_sources = self._source_indices.reshape(1, -1).expand(
            batch_size, -1
        )
        selected_neighbors = selected.gather(1, full_sources).reshape(
            batch_size, self.n_points, -1
        )
        return (selected_neighbors & self._valid_mask[None]).any(dim=-1)

    def induce_cross_batch(
        self,
        source_indices: torch.Tensor,
        query_indices: torch.Tensor,
        *,
        max_neighbors: int | None = None,
        allow_unsupported: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> InducedCrossPointCloudBatch:
        """Induce batched query-to-source graphs from independent samples.

        By default, every query must have a selected source in its physical
        ball. With ``allow_unsupported=True``, empty query rows are retained
        with an all-invalid neighborhood and therefore receive a zero local
        attention update.
        """

        source_indices = torch.as_tensor(
            source_indices, dtype=torch.long, device="cpu"
        )
        query_indices = torch.as_tensor(
            query_indices, dtype=torch.long, device="cpu"
        )
        if source_indices.ndim == 1:
            source_indices = source_indices[None]
        if query_indices.ndim == 1:
            query_indices = query_indices[None]
        if (
            source_indices.ndim != 2
            or query_indices.ndim != 2
            or source_indices.shape[0] != query_indices.shape[0]
            or source_indices.shape[1] < 1
            or query_indices.shape[1] < 1
        ):
            raise ValueError(
                "source_indices and query_indices must have matching batch "
                "dimensions and non-empty point dimensions"
            )
        for name, indices in (
            ("source", source_indices),
            ("query", query_indices),
        ):
            if bool(((indices < 0) | (indices >= self.n_points)).any()):
                raise ValueError(f"sampled {name} indices are out of bounds")
            if any(torch.unique(row).numel() != row.numel() for row in indices):
                raise ValueError(f"sampled {name} indices must be unique")
        if max_neighbors is not None and int(max_neighbors) < 1:
            raise ValueError("max_neighbors must be positive or None")

        batch_size, n_source = source_indices.shape
        n_query = query_indices.shape[1]
        global_to_local = torch.full(
            (batch_size, self.n_points), -1, dtype=torch.long
        )
        local_source_points = torch.arange(n_source, dtype=torch.long)[
            None
        ].expand(batch_size, -1)
        global_to_local.scatter_(1, source_indices, local_source_points)

        global_sources = self._source_indices[query_indices]
        local_sources = global_to_local.gather(
            1, global_sources.reshape(batch_size, -1)
        ).reshape_as(global_sources)
        valid = self._valid_mask[query_indices] & (local_sources >= 0)
        unsupported = valid.sum(dim=-1) == 0
        if not allow_unsupported and bool(unsupported.any()):
            counts = unsupported.sum(dim=-1).tolist()
            raise ValueError(
                "Every query must have a sampled source inside the physical "
                f"radius; unsupported query counts by batch: {counts}"
            )

        relative = self._relative_features[query_indices]
        log_weights = self._log_weights[query_indices]
        relative_indices = (
            None
            if self._relative_indices is None
            else self._relative_indices[query_indices]
        )
        sentinel = n_source
        source_order = torch.argsort(
            local_sources.masked_fill(~valid, sentinel), dim=-1, stable=True
        )
        ordered_distance = relative[..., -1].gather(-1, source_order)
        ordered_valid = valid.gather(-1, source_order)
        distance_order = torch.argsort(
            ordered_distance.masked_fill(~ordered_valid, torch.inf),
            dim=-1,
            stable=True,
        )
        order = source_order.gather(-1, distance_order)
        available = int(order.shape[-1])
        n_neighbors = max(1, int(valid.sum(dim=-1).max()))
        n_neighbors = min(available, n_neighbors)
        if max_neighbors is not None:
            n_neighbors = min(n_neighbors, int(max_neighbors))
        order = order[..., :n_neighbors]

        local_sources = local_sources.gather(-1, order)
        valid = valid.gather(-1, order)
        relative = relative.gather(
            -2, order[..., None].expand(-1, -1, -1, relative.shape[-1])
        )
        log_weights = log_weights.gather(-1, order)
        if relative_indices is not None:
            relative_indices = relative_indices.gather(-1, order)
        local_sources = torch.where(valid, local_sources, torch.zeros_like(local_sources))
        relative = relative * valid[..., None]
        log_weights = log_weights * valid
        if relative_indices is not None:
            relative_indices = torch.where(
                valid, relative_indices, torch.zeros_like(relative_indices)
            )

        requested_device = torch.device("cpu" if device is None else device)
        requested_dtype = self.coordinates.dtype if dtype is None else dtype
        source_mask = torch.ones(
            (batch_size, n_source), dtype=torch.bool, device=requested_device
        )
        query_mask = torch.ones(
            (batch_size, n_query), dtype=torch.bool, device=requested_device
        )
        return InducedCrossPointCloudBatch(
            source_indices=source_indices.to(requested_device),
            query_indices=query_indices.to(requested_device),
            source_coordinates=self.coordinates[source_indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            query_coordinates=self.coordinates[query_indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            source_weights=self.weights[source_indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            query_weights=self.weights[query_indices].to(
                device=requested_device, dtype=requested_dtype
            ),
            source_mask=source_mask,
            query_mask=query_mask,
            neighborhood=Neighborhood(
                source_indices=local_sources.to(requested_device),
                relative_features=relative.to(
                    device=requested_device, dtype=requested_dtype
                ),
                valid_mask=valid.to(requested_device),
                log_weights=log_weights.to(
                    device=requested_device, dtype=requested_dtype
                ),
                query_mask=query_mask,
                unique_relative_features=(
                    None
                    if self._unique_relative_features is None
                    else self._unique_relative_features.to(
                        device=requested_device, dtype=requested_dtype
                    )[None]
                ),
                relative_indices=(
                    None
                    if relative_indices is None
                    else relative_indices.to(requested_device)
                ),
            ),
        )


def batch_induced_point_clouds(
    graphs: Sequence[RadiusGraphIndex],
    selections: Sequence[torch.Tensor | Sequence[int]],
    *,
    max_neighbors: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> InducedPointCloudBatch:
    """Batch induced point clouds from sample-specific discretizations.

    Point counts, full geometries, physical weights, and neighborhood sizes may
    differ across samples. They must share the same spatial dimension so they
    can be consumed by one PLT model.
    """

    if len(graphs) < 1 or len(graphs) != len(selections):
        raise ValueError("graphs and selections must have the same non-zero length")
    dimension = graphs[0].domain.dimension
    if any(graph.domain.dimension != dimension for graph in graphs):
        raise ValueError("all point clouds in a batch must share a dimension")
    requested_device = torch.device("cpu" if device is None else device)
    requested_dtype = graphs[0].coordinates.dtype if dtype is None else dtype
    selection_tensors = [
        torch.as_tensor(selection, dtype=torch.long, device="cpu")
        for selection in selections
    ]
    if all(graph is graphs[0] for graph in graphs) and len(
        {int(selection.numel()) for selection in selection_tensors}
    ) == 1:
        return graphs[0].induce_batch(
            torch.stack(selection_tensors),
            max_neighbors=max_neighbors,
            device=requested_device,
            dtype=requested_dtype,
        )
    samples = [
        graph.induce(
            selection,
            max_neighbors=max_neighbors,
            device="cpu",
            dtype=requested_dtype,
        )
        for graph, selection in zip(graphs, selection_tensors, strict=True)
    ]
    batch_size = len(samples)
    n_points = max(int(sample.indices.numel()) for sample in samples)
    n_neighbors = max(sample.neighborhood.n_neighbors for sample in samples)

    indices = torch.full((batch_size, n_points), -1, dtype=torch.long)
    coordinates = torch.zeros(
        (batch_size, n_points, dimension), dtype=requested_dtype
    )
    weights = torch.zeros((batch_size, n_points), dtype=requested_dtype)
    mask = torch.zeros((batch_size, n_points), dtype=torch.bool)
    source_indices = torch.zeros(
        (batch_size, n_points, n_neighbors), dtype=torch.long
    )
    relative_features = torch.zeros(
        (batch_size, n_points, n_neighbors, dimension + 1),
        dtype=requested_dtype,
    )
    valid_mask = torch.zeros(
        (batch_size, n_points, n_neighbors), dtype=torch.bool
    )
    log_weights = torch.zeros(
        (batch_size, n_points, n_neighbors), dtype=requested_dtype
    )
    for batch, sample in enumerate(samples):
        count = int(sample.indices.numel())
        neighbors = sample.neighborhood.n_neighbors
        indices[batch, :count] = sample.indices
        coordinates[batch, :count] = sample.coordinates
        weights[batch, :count] = sample.weights
        mask[batch, :count] = True
        source_indices[batch, :count, :neighbors] = (
            sample.neighborhood.source_indices[0]
        )
        relative_features[batch, :count, :neighbors] = (
            sample.neighborhood.relative_features[0]
        )
        valid_mask[batch, :count, :neighbors] = (
            sample.neighborhood.valid_mask[0]
        )
        log_weights[batch, :count, :neighbors] = (
            sample.neighborhood.log_weights[0]
        )

    return InducedPointCloudBatch(
        indices=indices.to(requested_device),
        coordinates=coordinates.to(requested_device),
        weights=weights.to(requested_device),
        mask=mask.to(requested_device),
        neighborhood=Neighborhood(
            source_indices=source_indices.to(requested_device),
            relative_features=relative_features.to(requested_device),
            valid_mask=valid_mask.to(requested_device),
            log_weights=log_weights.to(requested_device),
            query_mask=mask.to(requested_device),
        ),
    )


class RandomPointSampler:
    """Draw independent uniform point subsets without replacement.

    A dedicated, serializable CPU generator preserves the spatial sample
    sequence when training resumes from a checkpoint.
    """

    STATE_VERSION = 1

    def __init__(self, n_points: int, points_per_sample: int, *, seed: int) -> None:
        self.n_points = int(n_points)
        self.points_per_sample = int(points_per_sample)
        self.seed = int(seed)
        if self.n_points < 1:
            raise ValueError("n_points must be positive")
        if not 1 <= self.points_per_sample <= self.n_points:
            raise ValueError("points_per_sample must lie in [1, n_points]")
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(self.seed)
        self._samples_drawn = 0

    @property
    def samples_drawn(self) -> int:
        return self._samples_drawn

    def sample(self, batch_size: int = 1) -> torch.Tensor:
        """Return ``[batch, points_per_sample]`` independent random subsets."""

        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rows = [
            torch.randperm(self.n_points, generator=self._generator)[
                : self.points_per_sample
            ]
            for _ in range(batch_size)
        ]
        self._samples_drawn += batch_size
        return torch.stack(rows)

    def sample_eligible(self, eligible: torch.Tensor) -> torch.Tensor:
        """Sample uniformly without replacement from each eligibility mask.

        A complete random permutation is generated independently for each row,
        then filtered by that row's mask. This is rejection sampling from the
        sampler's own checkpointable random stream.
        """

        eligible = torch.as_tensor(eligible, dtype=torch.bool, device="cpu")
        if eligible.ndim == 1:
            eligible = eligible[None]
        if eligible.ndim != 2 or eligible.shape[1] != self.n_points:
            raise ValueError(
                "eligible must have shape [batch, sampler.n_points]"
            )
        counts = eligible.sum(dim=1)
        if bool((counts < self.points_per_sample).any()):
            raise ValueError(
                "Not enough eligible points for the requested sample size; "
                f"eligible counts={counts.tolist()}, "
                f"requested={self.points_per_sample}"
            )
        rows = []
        for row in eligible:
            proposals = torch.randperm(
                self.n_points, generator=self._generator
            )
            rows.append(proposals[row[proposals]][: self.points_per_sample])
        self._samples_drawn += int(eligible.shape[0])
        return torch.stack(rows)

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": self.STATE_VERSION,
            "n_points": self.n_points,
            "points_per_sample": self.points_per_sample,
            "seed": self.seed,
            "rng_state": self._generator.get_state().clone(),
            "samples_drawn": self._samples_drawn,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        required = {
            "version",
            "n_points",
            "points_per_sample",
            "seed",
            "rng_state",
            "samples_drawn",
        }
        if set(state) != required:
            raise ValueError("sampler state fields are incompatible")
        expected = {
            "version": self.STATE_VERSION,
            "n_points": self.n_points,
            "points_per_sample": self.points_per_sample,
            "seed": self.seed,
        }
        for key, value in expected.items():
            if int(state[key]) != int(value):
                raise ValueError(f"sampler state {key} does not match")
        samples_drawn = int(state["samples_drawn"])
        if samples_drawn < 0:
            raise ValueError("sampler state samples_drawn is invalid")
        generator = torch.Generator(device="cpu")
        try:
            generator.set_state(torch.as_tensor(state["rng_state"]).cpu())
        except (TypeError, RuntimeError) as error:
            raise ValueError("sampler RNG state is invalid") from error
        self._generator = generator
        self._samples_drawn = samples_drawn


class ShuffledPointSampler:
    """Draw point indices from consecutive random permutations.

    A draw never contains duplicate indices, including when it crosses a
    permutation boundary. The full stream state is serializable, which makes
    interrupted training exactly resumable.
    """

    STATE_VERSION = 1

    def __init__(self, n_points: int, points_per_step: int, *, seed: int) -> None:
        self.n_points = int(n_points)
        self.points_per_step = int(points_per_step)
        self.seed = int(seed)
        if self.n_points < 1:
            raise ValueError("n_points must be positive")
        if self.points_per_step < 1 or self.points_per_step > self.n_points:
            raise ValueError("points_per_step must lie in [1, n_points]")
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(self.seed)
        self._permutation = torch.empty(0, dtype=torch.long)
        self._cursor = 0
        self._cycles_started = 0
        self._samples_drawn = 0
        self._reshuffle()

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def cycles_started(self) -> int:
        return self._cycles_started

    @property
    def samples_drawn(self) -> int:
        return self._samples_drawn

    def _reshuffle(self, *, avoid: torch.Tensor | None = None) -> None:
        permutation = torch.randperm(self.n_points, generator=self._generator)
        if avoid is not None and avoid.numel():
            excluded = torch.zeros(self.n_points, dtype=torch.bool)
            excluded[avoid] = True
            duplicate = excluded[permutation]
            permutation = torch.cat((permutation[~duplicate], permutation[duplicate]))
        self._permutation = permutation
        self._cursor = 0
        self._cycles_started += 1

    def sample(self, count: int | None = None) -> torch.Tensor:
        """Draw one unique set of point indices on the CPU."""

        requested = self.points_per_step if count is None else int(count)
        if requested < 1 or requested > self.n_points:
            raise ValueError("sample count must lie in [1, n_points]")
        chunks: list[torch.Tensor] = []
        remaining = requested
        while remaining:
            if self._cursor == self.n_points:
                self._reshuffle(avoid=torch.cat(chunks) if chunks else None)
            take = min(remaining, self.n_points - self._cursor)
            chunks.append(self._permutation[self._cursor : self._cursor + take])
            self._cursor += take
            self._samples_drawn += take
            remaining -= take
        return torch.cat(chunks).clone()

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": self.STATE_VERSION,
            "n_points": self.n_points,
            "points_per_step": self.points_per_step,
            "seed": self.seed,
            "rng_state": self._generator.get_state().clone(),
            "permutation": self._permutation.clone(),
            "cursor": self._cursor,
            "cycles_started": self._cycles_started,
            "samples_drawn": self._samples_drawn,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        required = {
            "version",
            "n_points",
            "points_per_step",
            "seed",
            "rng_state",
            "permutation",
            "cursor",
            "cycles_started",
            "samples_drawn",
        }
        if set(state) != required:
            raise ValueError("sampler state fields are incompatible")
        if int(state["version"]) != self.STATE_VERSION:
            raise ValueError("unsupported sampler state version")
        if int(state["n_points"]) != self.n_points:
            raise ValueError("sampler state n_points does not match")
        if int(state["points_per_step"]) != self.points_per_step:
            raise ValueError("sampler state points_per_step does not match")
        if int(state["seed"]) != self.seed:
            raise ValueError("sampler state seed does not match")
        permutation = torch.as_tensor(state["permutation"], dtype=torch.long).cpu()
        if permutation.shape != (self.n_points,) or not torch.equal(
            permutation.sort().values, torch.arange(self.n_points)
        ):
            raise ValueError("sampler state permutation is invalid")
        cursor = int(state["cursor"])
        cycles_started = int(state["cycles_started"])
        samples_drawn = int(state["samples_drawn"])
        if not 0 <= cursor <= self.n_points:
            raise ValueError("sampler state cursor is invalid")
        if cycles_started < 1 or samples_drawn < 0:
            raise ValueError("sampler state counters are invalid")
        generator = torch.Generator(device="cpu")
        try:
            generator.set_state(torch.as_tensor(state["rng_state"]).cpu())
        except (TypeError, RuntimeError) as error:
            raise ValueError("sampler RNG state is invalid") from error
        self._generator = generator
        self._permutation = permutation.clone()
        self._cursor = cursor
        self._cycles_started = cycles_started
        self._samples_drawn = samples_drawn

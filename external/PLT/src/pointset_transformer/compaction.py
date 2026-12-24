"""Exact active-source compaction for indexed PLT execution plans."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .geometry import BatchedRaggedNeighborhood, Neighborhood


IndexedNeighborhood = Neighborhood | BatchedRaggedNeighborhood


def select_query_rows(
    geometry: IndexedNeighborhood, rows: torch.Tensor
) -> IndexedNeighborhood:
    """Select/reorder query rows without changing any row's edges or measure.

    ``rows`` is [batch, queries]. Source addresses keep their original batch
    offsets until active-source compaction remaps them. Bias tables are trimmed
    to the offsets used in the selected rows, including their original values.
    """

    if rows.ndim != 2:
        raise ValueError("query rows must have shape [batch, queries]")
    batch_size, queries = rows.shape

    def gather_rows(value: torch.Tensor) -> torch.Tensor:
        value = _expand_batch(value, batch_size, name="query tensor")
        index = rows.reshape(*rows.shape, *([1] * (value.ndim - 2)))
        return value.gather(1, index.expand(*rows.shape, *value.shape[2:]))

    def bias_table(indices: torch.Tensor | None):
        table = geometry.unique_relative_features
        if indices is None or table is None:
            return table, indices
        used, inverse = torch.unique(indices.long(), sorted=True, return_inverse=True)
        return table[used], inverse.reshape(indices.shape).to(indices.dtype)

    if isinstance(geometry, Neighborhood):
        table, indices = bias_table(
            None if geometry.relative_indices is None
            else gather_rows(geometry.relative_indices)
        )
        return Neighborhood(
            source_indices=gather_rows(geometry.source_indices),
            relative_features=gather_rows(geometry.relative_features),
            valid_mask=gather_rows(geometry.valid_mask),
            log_weights=gather_rows(geometry.log_weights),
            query_mask=gather_rows(geometry.query_mask),
            unique_relative_features=table,
            relative_indices=indices,
        )

    if geometry.batch_size != batch_size:
        raise ValueError("CSR query rows have an incompatible batch size")
    flat_rows = (
        rows + torch.arange(batch_size, device=rows.device)[:, None]
        * geometry.queries_per_batch
    ).reshape(-1)
    old_starts = geometry.row_ptr[flat_rows].long()
    lengths = geometry.row_ptr[flat_rows + 1].long() - old_starts
    row_ptr = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    total = int(row_ptr[-1].item())
    edge_queries = torch.repeat_interleave(
        torch.arange(flat_rows.numel(), device=rows.device), lengths,
        output_size=total,
    )
    edges = (
        torch.arange(total, device=rows.device)
        + (old_starts - row_ptr[:-1])[edge_queries]
    )
    table, indices = bias_table(
        None if geometry.relative_indices is None else geometry.relative_indices[edges]
    )
    return BatchedRaggedNeighborhood(
        row_ptr=row_ptr.to(geometry.row_ptr.dtype),
        source_indices=geometry.source_indices[edges],
        edge_queries=edge_queries.to(geometry.edge_queries.dtype),
        relative_features=geometry.relative_features[edges],
        log_weights=geometry.log_weights[edges],
        query_mask=gather_rows(geometry.query_mask),
        batch_size=batch_size,
        queries_per_batch=queries,
        sources_per_batch=geometry.sources_per_batch,
        max_neighbors=geometry.max_neighbors,
        unique_relative_features=table,
        relative_indices=indices,
    )


def _expand_batch(tensor: torch.Tensor, batch_size: int, *, name: str) -> torch.Tensor:
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    raise ValueError(f"{name} batch size must be one or {batch_size}")


def _geometry_batch_size(geometry: IndexedNeighborhood) -> int:
    if isinstance(geometry, Neighborhood):
        return int(geometry.source_indices.shape[0])
    return int(geometry.batch_size)


def _local_geometry_sources(
    geometry: IndexedNeighborhood,
    *,
    batch_index: int,
    batch_size: int,
    n_sources: int,
) -> torch.Tensor:
    """Return the valid, sample-local source indices referenced by a graph."""

    if isinstance(geometry, Neighborhood):
        source_indices = _expand_batch(
            geometry.source_indices, batch_size, name="neighborhood"
        )
        valid_mask = _expand_batch(
            geometry.valid_mask, batch_size, name="neighborhood valid_mask"
        )
        query_mask = _expand_batch(
            geometry.query_mask, batch_size, name="neighborhood query_mask"
        )
        valid = valid_mask[batch_index] & query_mask[batch_index, :, None]
        result = source_indices[batch_index][valid].long()
    else:
        if geometry.batch_size != batch_size:
            raise ValueError("CSR neighborhood batch size is inconsistent")
        edge_queries = geometry.edge_queries.long()
        edge_batches = torch.div(
            edge_queries,
            geometry.queries_per_batch,
            rounding_mode="floor",
        )
        query_valid = geometry.query_mask.reshape(-1)[edge_queries]
        edge_valid = torch.isfinite(geometry.log_weights) & query_valid
        selected = (edge_batches == batch_index) & edge_valid
        result = (
            geometry.source_indices.long()[selected]
            - batch_index * n_sources
        )
    if result.numel() and bool(((result < 0) | (result >= n_sources)).any()):
        raise ValueError("neighborhood source indices are out of bounds")
    return result


def _remap_rows(
    rows: torch.Tensor,
    active_rows: tuple[torch.Tensor, ...],
    *,
    name: str,
) -> torch.Tensor:
    result = torch.empty_like(rows)
    for batch_index, active in enumerate(active_rows):
        positions = torch.searchsorted(active, rows[batch_index])
        if bool(
            (positions >= active.numel()).any()
            or (active[positions] != rows[batch_index]).any()
        ):
            raise ValueError(f"{name} references a source outside the active set")
        result[batch_index] = positions
    return result


def _remap_geometry(
    geometry: IndexedNeighborhood,
    active_rows: tuple[torch.Tensor, ...],
    *,
    batch_size: int,
    n_sources: int,
    compact_sources: int,
) -> IndexedNeighborhood:
    if isinstance(geometry, Neighborhood):
        source_indices = _expand_batch(
            geometry.source_indices, batch_size, name="neighborhood"
        )
        valid_mask = _expand_batch(
            geometry.valid_mask, batch_size, name="neighborhood valid_mask"
        )
        query_mask = _expand_batch(
            geometry.query_mask, batch_size, name="neighborhood query_mask"
        )
        valid = valid_mask & query_mask[..., None]
        remapped = torch.zeros_like(source_indices)
        for batch_index, active in enumerate(active_rows):
            selected = source_indices[batch_index][valid[batch_index]].long()
            positions = torch.searchsorted(active, selected)
            if selected.numel() and bool(
                (positions >= active.numel()).any()
                or (active[positions] != selected).any()
            ):
                raise ValueError("neighborhood references an inactive source")
            remapped[batch_index][valid[batch_index]] = positions.to(
                remapped.dtype
            )
        relative_indices = geometry.relative_indices
        if relative_indices is not None:
            relative_indices = _expand_batch(
                relative_indices, batch_size, name="relative_indices"
            )
        return Neighborhood(
            source_indices=remapped,
            relative_features=_expand_batch(
                geometry.relative_features,
                batch_size,
                name="neighborhood relative_features",
            ),
            valid_mask=valid_mask,
            log_weights=_expand_batch(
                geometry.log_weights, batch_size, name="neighborhood log_weights"
            ),
            query_mask=query_mask,
            unique_relative_features=geometry.unique_relative_features,
            relative_indices=relative_indices,
        )

    if geometry.batch_size != batch_size:
        raise ValueError("CSR neighborhood batch size is inconsistent")
    edge_queries = geometry.edge_queries.long()
    edge_batches = torch.div(
        edge_queries,
        geometry.queries_per_batch,
        rounding_mode="floor",
    )
    query_valid = geometry.query_mask.reshape(-1)[edge_queries]
    edge_valid = torch.isfinite(geometry.log_weights) & query_valid
    remapped_local = torch.zeros_like(geometry.source_indices, dtype=torch.long)
    for batch_index, active in enumerate(active_rows):
        selected_edges = (edge_batches == batch_index) & edge_valid
        selected = (
            geometry.source_indices.long()[selected_edges]
            - batch_index * n_sources
        )
        positions = torch.searchsorted(active, selected)
        if selected.numel() and bool(
            (positions >= active.numel()).any()
            or (active[positions] != selected).any()
        ):
            raise ValueError("CSR neighborhood references an inactive source")
        remapped_local[selected_edges] = positions
    remapped_sources = remapped_local + edge_batches * compact_sources
    return BatchedRaggedNeighborhood(
        row_ptr=geometry.row_ptr,
        source_indices=remapped_sources.to(torch.int32).contiguous(),
        edge_queries=geometry.edge_queries,
        relative_features=geometry.relative_features,
        log_weights=geometry.log_weights,
        query_mask=geometry.query_mask,
        batch_size=geometry.batch_size,
        queries_per_batch=geometry.queries_per_batch,
        sources_per_batch=int(compact_sources),
        max_neighbors=geometry.max_neighbors,
        unique_relative_features=geometry.unique_relative_features,
        relative_indices=geometry.relative_indices,
    )


@dataclass(frozen=True)
class ActiveSourcePlan:
    """A lossless remapping from a full source cloud to referenced sources."""

    source_indices: torch.Tensor
    source_mask: torch.Tensor
    neighborhood: IndexedNeighborhood
    source_neighborhood: IndexedNeighborhood | None
    source_center_indices: torch.Tensor | None
    global_source_indices: torch.Tensor | None
    original_sources: int

    @property
    def compact_sources(self) -> int:
        return int(self.source_indices.shape[1])

    def gather(self, values: torch.Tensor) -> torch.Tensor:
        """Gather a batched point tensor using this plan."""

        if values.ndim not in {2, 3}:
            raise ValueError("source values must have rank two or three")
        if values.shape[0] not in {1, self.source_indices.shape[0]}:
            raise ValueError("source values have an incompatible batch size")
        if values.shape[1] != self.original_sources:
            raise ValueError("source values have an incompatible point count")
        values = _expand_batch(
            values, self.source_indices.shape[0], name="source values"
        )
        if values.ndim == 2:
            return values.gather(1, self.source_indices)
        return values.gather(
            1,
            self.source_indices[..., None].expand(-1, -1, values.shape[-1]),
        )


def build_active_source_plan(
    neighborhood: IndexedNeighborhood,
    *,
    batch_size: int,
    n_sources: int,
    source_neighborhood: IndexedNeighborhood | None = None,
    source_center_indices: torch.Tensor | None = None,
    global_source_indices: torch.Tensor | None = None,
) -> ActiveSourcePlan:
    """Build the exact union of sources referenced by PLT execution.

    The ordering inside every neighborhood row is unchanged. Only source
    addresses are mapped into a sorted, sample-local compact source tensor.
    Different samples may have different active counts; shorter samples are
    padded with a masked duplicate of their first active source.
    """

    if batch_size < 1 or n_sources < 1:
        raise ValueError("batch_size and n_sources must be positive")
    for name, geometry in (
        ("neighborhood", neighborhood),
        ("source_neighborhood", source_neighborhood),
    ):
        if geometry is not None and _geometry_batch_size(geometry) not in {
            1,
            batch_size,
        }:
            raise ValueError(f"{name} batch size is inconsistent")

    def prepare_rows(rows: torch.Tensor | None, *, name: str) -> torch.Tensor | None:
        if rows is None:
            return None
        rows = torch.as_tensor(rows, dtype=torch.long)
        if rows.ndim == 1:
            rows = rows[None]
        if rows.ndim != 2 or rows.shape[0] not in {1, batch_size}:
            raise ValueError(f"{name} must have shape [batch or 1, points]")
        rows = _expand_batch(rows, batch_size, name=name)
        if bool(((rows < 0) | (rows >= n_sources)).any()):
            raise ValueError(f"{name} are out of bounds")
        return rows

    source_center_indices = prepare_rows(
        source_center_indices, name="source_center_indices"
    )
    global_source_indices = prepare_rows(
        global_source_indices, name="global_source_indices"
    )
    active_rows_list: list[torch.Tensor] = []
    for batch_index in range(batch_size):
        parts = [
            _local_geometry_sources(
                neighborhood,
                batch_index=batch_index,
                batch_size=batch_size,
                n_sources=n_sources,
            )
        ]
        if source_neighborhood is not None:
            parts.append(
                _local_geometry_sources(
                    source_neighborhood,
                    batch_index=batch_index,
                    batch_size=batch_size,
                    n_sources=n_sources,
                )
            )
        if source_center_indices is not None:
            parts.append(source_center_indices[batch_index])
        if global_source_indices is not None:
            parts.append(global_source_indices[batch_index])
        active = torch.unique(torch.cat(parts), sorted=True)
        active_rows_list.append(active)

    active_rows = tuple(active_rows_list)
    # A fully unsupported query chunk still has valid residual/MLP outputs.
    # Keep one masked storage row without introducing any artificial edges.
    compact_sources = max(1, max(int(rows.numel()) for rows in active_rows))
    source_indices = torch.empty(
        batch_size,
        compact_sources,
        dtype=torch.long,
        device=active_rows[0].device,
    )
    source_mask = torch.zeros(
        batch_size,
        compact_sources,
        dtype=torch.bool,
        device=active_rows[0].device,
    )
    for batch_index, active in enumerate(active_rows):
        amount = int(active.numel())
        source_indices[batch_index, :amount] = active
        source_indices[batch_index, amount:] = active[0] if amount else 0
        source_mask[batch_index, :amount] = True

    return ActiveSourcePlan(
        source_indices=source_indices,
        source_mask=source_mask,
        neighborhood=_remap_geometry(
            neighborhood,
            active_rows,
            batch_size=batch_size,
            n_sources=n_sources,
            compact_sources=compact_sources,
        ),
        source_neighborhood=(
            None
            if source_neighborhood is None
            else _remap_geometry(
                source_neighborhood,
                active_rows,
                batch_size=batch_size,
                n_sources=n_sources,
                compact_sources=compact_sources,
            )
        ),
        source_center_indices=(
            None
            if source_center_indices is None
            else _remap_rows(
                source_center_indices,
                active_rows,
                name="source_center_indices",
            )
        ),
        global_source_indices=(
            None
            if global_source_indices is None
            else _remap_rows(
                global_source_indices,
                active_rows,
                name="global_source_indices",
            )
        ),
        original_sources=int(n_sources),
    )


__all__ = ["ActiveSourcePlan", "build_active_source_plan", "select_query_rows"]

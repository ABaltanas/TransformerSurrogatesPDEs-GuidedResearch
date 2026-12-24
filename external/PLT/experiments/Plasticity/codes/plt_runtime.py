"""Fixed-material-grid geometry and conditioned PLT forwarding."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from pointset_transformer import BoxDomain, neighborhood_to_batched_csr
from experiments.common import capped_graph_batch

from .plt_config import resolve_decoder_radius

DOMAIN = BoxDomain.unit(2, periodic=False)


def expand_geometry(
    coordinates: torch.Tensor,
    weights: torch.Tensor,
    neighbor_indices: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        coordinates[None].expand(batch_size, -1, -1),
        weights[None].expand(batch_size, -1),
        neighbor_indices[None].expand(batch_size, -1, -1),
    )


def build_graph_batch(
    coordinates: torch.Tensor,
    weights: torch.Tensor,
    neighbor_indices: torch.Tensor,
    query_indices: torch.Tensor | None,
    *,
    radius: float,
    cutoff_power: float | None,
):
    return capped_graph_batch(
        coordinates,
        weights,
        neighbor_indices,
        domain=DOMAIN,
        radius=radius,
        query_indices=query_indices,
        cutoff_power=cutoff_power,
    )


def model_forward(
    model: torch.nn.Module,
    source_values: torch.Tensor,
    query_times: torch.Tensor,
    source,
    cross,
    *,
    source_center_indices: torch.Tensor | None,
    global_source_indices: torch.Tensor | None,
    center_neighborhood=None,
) -> torch.Tensor:
    return model(
        source_values,
        source.source_coordinates,
        cross.query_coordinates,
        source_weights=source.source_weights,
        source_mask=source.source_mask,
        query_mask=cross.query_mask,
        neighborhood=cross.neighborhood,
        source_neighborhood=source.neighborhood,
        source_center_indices=source_center_indices,
        global_source_indices=global_source_indices,
        center_neighborhood=center_neighborhood,
        condition=query_times,
    )


def _center_neighbor_rows(coordinates, centers, *, radius, cap):
    """Query retained sources directly, never filter an already capped graph.

    Plasticity has a fixed material grid. Reuse rows within the batch when
    center sets agree. Retaining all points as centers takes the cached path
    in build_processor_graphs and performs no neighbor search here.
    """
    points = coordinates.detach().cpu().double().numpy()
    ids = centers.detach().cpu().numpy()
    rows, cache = [], {}
    for xyz, selected in zip(points, ids, strict=True):
        key = (xyz.tobytes(), selected.tobytes())
        if key not in cache:
            tree = cKDTree(xyz[selected])
            _, indices = tree.query(xyz, k=min(cap, len(selected)),
                                    distance_upper_bound=radius, workers=1)
            if indices.ndim == 1:
                indices = indices[:, None]
            neighbors = np.full((len(xyz), cap), -1, dtype=np.int64)
            neighbors[:, :indices.shape[1]] = np.where(indices < len(selected), indices, -1)
            cache[key] = neighbors
        rows.append(cache[key])
    return torch.from_numpy(np.stack(rows)).to(coordinates.device)


def build_processor_graphs(config, coordinates, weights, neighbors, queries, centers):
    """Construct first-block, center-only, and decoder graphs consistently.

    Return explicit center indices even when all points are retained, so the
    model takes its center-compression path.
    """
    settings = config["model"]
    radius = float(settings["radius"])
    cutoff = settings["cutoff_power"]
    batch_size, n_points = coordinates.shape[:2]
    implicit_all = centers is None
    if implicit_all:
        centers = torch.arange(n_points, device=coordinates.device)[None].expand(batch_size, -1)
    source = build_graph_batch(coordinates, weights, neighbors, centers,
                               radius=radius, cutoff_power=cutoff)
    if centers.ndim != 2 or centers.shape[0] != batch_size:
        raise ValueError("Expected one center-index vector per batch item")
    if centers.shape[1] != int(config["sampling"]["source_centers_per_field"]):
        raise ValueError("Center count differs from configuration")
    coarse_radius = resolve_decoder_radius(config)
    if implicit_all and coarse_radius == radius:
        coarse_neighbors = neighbors
    else:
        coarse_neighbors = _center_neighbor_rows(
            coordinates, centers, radius=coarse_radius, cap=int(settings["max_neighbors"]),
        )
    cross = capped_graph_batch(
        coordinates, weights, coarse_neighbors, domain=DOMAIN, radius=coarse_radius,
        query_indices=queries, cutoff_power=cutoff, source_indices=centers,
    )
    coarse = source if implicit_all and coarse_radius == radius else capped_graph_batch(
        coordinates, weights, coarse_neighbors, domain=DOMAIN, radius=coarse_radius,
        query_indices=centers, cutoff_power=cutoff, source_indices=centers,
    )
    center_neighborhood = neighborhood_to_batched_csr(
        coarse.neighborhood, batch_size=batch_size, n_sources=centers.shape[1],
        compact=str(settings["attention_backend"]).lower() != "csr_fused",
    )
    return source, cross, centers, center_neighborhood


def fixed_indices(
    batch_size: int,
    n_points: int,
    count: int,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor | None:
    if count >= n_points:
        return None
    generator = torch.Generator(device="cpu").manual_seed(seed)
    row = torch.randperm(n_points, generator=generator)[:count]
    return row[None].expand(batch_size, -1).to(device)


__all__ = [
    "DOMAIN", "build_graph_batch", "build_processor_graphs", "expand_geometry", "fixed_indices",
    "model_forward",
]

"""Build sample-specific cached PLT graphs for Elasticity batches."""

from __future__ import annotations

import torch

from pointset_transformer import BoxDomain
from pointset_transformer.geometry import neighborhood_to_batched_csr
from experiments.common import capped_graph_batch

from .plt_config import resolve_decoder_radius

DOMAIN = BoxDomain.unit(2, periodic=False)


def move_batch(batch, device: torch.device):
    coordinates, targets, weights, neighbors = (
        tensor.to(device, non_blocking=True) for tensor in batch[:4]
    )
    centers = batch[4].to(device, non_blocking=True) if len(batch) >= 5 else None
    return coordinates, targets, weights, neighbors, centers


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
    source,
    cross,
    *,
    source_center_indices: torch.Tensor | None = None,
    global_source_indices: torch.Tensor | None = None,
    center_neighborhood=None,
) -> torch.Tensor:
    return model(
        None,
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
    )


def build_decoder_graph(config, coordinates, weights, neighbors, queries, centers, *, batch):
    """Use a dedicated center-local cache without filtering capped source rows."""
    if centers is None or len(batch) != 6:
        raise ValueError("Elasticity decoding requires cached FPS centers and decoder rows")
    neighbors = batch[5].to(coordinates.device, non_blocking=True)
    retained = centers
    return capped_graph_batch(
        coordinates, weights, neighbors, domain=DOMAIN,
        radius=resolve_decoder_radius(config), query_indices=queries,
        cutoff_power=config["model"]["cutoff_power"], source_indices=retained,
    )


def build_center_neighborhood(config, coordinates, weights, neighbors, centers, *, batch):
    """Select center query rows from the cached query-to-center graph.

    Both later source blocks and the decoder use the same scaled-radius support
    and local center indexing. No neighbor search is performed in the batch loop.
    """
    if centers is None:
        raise ValueError("center_compress requires cached FPS centers")
    graph = build_decoder_graph(config, coordinates, weights, neighbors, centers, centers, batch=batch)
    return neighborhood_to_batched_csr(
        graph.neighborhood, batch_size=coordinates.shape[0], n_sources=centers.shape[1],
        compact=str(config["model"]["attention_backend"]).lower() != "csr_fused",
    )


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


__all__ = ["DOMAIN", "build_graph_batch", "build_decoder_graph", "build_center_neighborhood", "fixed_indices", "model_forward", "move_batch"]

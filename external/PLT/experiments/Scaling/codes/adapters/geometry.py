"""Cached edge construction for the UPT scaling adapter."""

import torch
from .base import ProfileBatch

def upt_edges(batch: ProfileBatch, amount: int) -> torch.Tensor:
    centers = batch.upt_center_indices[0, :amount]
    neighbors = batch.upt_neighbors[0, :amount]
    if centers.shape[0] != amount:
        raise ValueError(
            f"cached UPT graph has {centers.shape[0]} rows, expected {amount}"
        )
    destinations = centers[:, None].expand_as(neighbors)
    return torch.stack((destinations.reshape(-1), neighbors.reshape(-1)), dim=-1)

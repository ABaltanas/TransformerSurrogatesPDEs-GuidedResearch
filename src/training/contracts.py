"""Typed batch data contracts decoupling BatchLoaders from ModelWrappers."""

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


@dataclass
class SurfVolBatch:
    """Typed tensor container for Surface/Volume neural operator architectures.

    Encapsulates partitioned boundary geometry, surface/volume query points,
    optional global conditioning parameters, training targets, and auxiliary
    metadata tensors alongside device-transfer mechanics.

    Attributes
    ----------
    geo : torch.Tensor
        Normalized boundary geometry point cloud, shape (B, N_geo, D).
    surf_query_pos : torch.Tensor
        Normalized surface query coordinates, shape (B, N_surf, D).
    vol_query_pos : torch.Tensor
        Normalized interior volume query coordinates, shape (B, N_vol, D).
    params : Optional[torch.Tensor], default=None
        Optional conditioning parameter tensor, shape (B, cond_dim) or
        (B, 1, cond_dim).
    targets : Dict[str, torch.Tensor], default_factory=dict
        Target tensors keyed by field name (e.g., 'surf_data', 'vol_data',
        'displacements').
    metadata : Dict[str, torch.Tensor], default_factory=dict
        Auxiliary tensors not consumed by the neural network forward pass
        (e.g., 'coords_initial', 'die_boundary_raw').
    """

    geo: torch.Tensor
    surf_query_pos: torch.Tensor
    vol_query_pos: torch.Tensor
    params: Optional[torch.Tensor] = None
    targets: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        """Return the number of samples B in this batch.

        Returns
        -------
        int
            Leading batch dimension size inferred from ``geo``.
        """
        return int(self.geo.shape[0])

    def to(
        self,
        device: torch.device,
        non_blocking: bool = False,
    ) -> "SurfVolBatch":
        """Move all tensors in the batch contract to the target hardware device.

        Parameters
        ----------
        device : torch.device
            Target device (e.g., ``torch.device('cuda')`` or ``torch.device('cpu')``).
        non_blocking : bool, default=False
            If True and source tensors are in pinned memory, transfer asynchronously.

        Returns
        -------
        SurfVolBatch
            New SurfVolBatch instance with all tensors resident on ``device``.
        """
        return SurfVolBatch(
            geo=self.geo.to(device, non_blocking=non_blocking),
            surf_query_pos=self.surf_query_pos.to(device, non_blocking=non_blocking),
            vol_query_pos=self.vol_query_pos.to(device, non_blocking=non_blocking),
            params=(
                self.params.to(device, non_blocking=non_blocking)
                if self.params is not None
                else None
            ),
            targets={
                k: v.to(device, non_blocking=non_blocking)
                if isinstance(v, torch.Tensor)
                else v
                for k, v in self.targets.items()
            },
            metadata={
                k: v.to(device, non_blocking=non_blocking)
                if isinstance(v, torch.Tensor)
                else v
                for k, v in self.metadata.items()
            },
        )

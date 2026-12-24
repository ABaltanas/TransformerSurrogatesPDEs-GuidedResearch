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


@dataclass
class PointSetBatch:
    """Typed tensor container for Source-to-Query point-set neural operators (e.g., PLT).

    Encapsulates normalized source/query point clouds, optional nodal input
    fields, physical quadrature weights, global conditioning parameters,
    optional precomputed radius-neighborhood index caches, targets, and
    auxiliary metadata alongside unified device-transfer mechanics.

    Attributes
    ----------
    source_coords : torch.Tensor
        Normalized source point coordinates, shape ``(B, N_src, D)``.
    query_coords : torch.Tensor
        Normalized query point coordinates, shape ``(B, N_qry, D)``.
    source_values : Optional[torch.Tensor], default=None
        Optional nodal input field values at source points, shape
        ``(B, N_src, C_in)``.
    source_weights : Optional[torch.Tensor], default=None
        Optional strictly positive physical quadrature weights per source
        point, shape ``(B, N_src)`` or ``(1, N_src)``.
    condition : Optional[torch.Tensor], default=None
        Optional global conditioning parameter tensor (e.g., normalized time),
        shape ``(B, cond_dim)`` or ``(B, 1, cond_dim)``.
    source_mask : Optional[torch.Tensor], default=None
        Optional boolean validity mask for source points, shape ``(B, N_src)``.
    query_mask : Optional[torch.Tensor], default=None
        Optional boolean validity mask for query points, shape ``(B, N_qry)``.
    source_neighbor_indices : Optional[torch.Tensor], default=None
        Optional precomputed ``-1``-padded capped radius neighbor indices into
        ``source_coords``, shape ``(1, N_src, K)`` or ``(B, N_src, K)``.
    query_indices : Optional[torch.Tensor], default=None
        Optional indices selecting ``query_coords`` rows from ``source_coords``
        (used for O(1) CSR row slicing and subsampled training queries), shape
        ``(B, N_qry)``.
    source_center_indices : Optional[torch.Tensor], default=None
        Optional retained source center indices for center-compression blocks,
        shape ``(B, N_centers)`` or ``(1, N_centers)``.
    global_source_indices : Optional[torch.Tensor], default=None
        Optional source subset indices for global quadrature mixing, shape
        ``(B, N_global)`` or ``(1, N_global)``.
    targets : Dict[str, torch.Tensor], default_factory=dict
        Target tensors keyed by field name (e.g., ``'displacements'``,
        ``'raw_displacements'``).
    metadata : Dict[str, torch.Tensor], default_factory=dict
        Auxiliary tensors not consumed by the neural network forward pass
        (e.g., ``'coords_initial'``, ``'die_boundary_raw'``).
    """

    source_coords: torch.Tensor
    query_coords: torch.Tensor
    source_values: Optional[torch.Tensor] = None
    source_weights: Optional[torch.Tensor] = None
    condition: Optional[torch.Tensor] = None
    source_mask: Optional[torch.Tensor] = None
    query_mask: Optional[torch.Tensor] = None
    source_neighbor_indices: Optional[torch.Tensor] = None
    query_indices: Optional[torch.Tensor] = None
    source_center_indices: Optional[torch.Tensor] = None
    global_source_indices: Optional[torch.Tensor] = None
    targets: Dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: Dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        """Return the number of samples B in this batch.

        Returns
        -------
        int
            Leading batch dimension size inferred from ``source_coords``.
        """
        return int(self.source_coords.shape[0])

    def to(
        self,
        device: torch.device,
        non_blocking: bool = False,
    ) -> "PointSetBatch":
        """Move all tensors in the batch contract to the target hardware device.

        Parameters
        ----------
        device : torch.device
            Target device (e.g., ``torch.device('cuda')`` or ``torch.device('cpu')``).
        non_blocking : bool, default=False
            If True and source tensors are in pinned memory, transfer asynchronously.

        Returns
        -------
        PointSetBatch
            New PointSetBatch instance with all tensors resident on ``device``.
        """

        def _move_optional(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return (
                tensor.to(device, non_blocking=non_blocking)
                if tensor is not None
                else None
            )

        moved_source_coords = self.source_coords.to(
            device,
            non_blocking=non_blocking,
        )
        moved_query_coords = (
            moved_source_coords
            if self.query_coords is self.source_coords
            else self.query_coords.to(device, non_blocking=non_blocking)
        )

        return PointSetBatch(
            source_coords=moved_source_coords,
            query_coords=moved_query_coords,
            source_values=_move_optional(self.source_values),
            source_weights=_move_optional(self.source_weights),
            condition=_move_optional(self.condition),
            source_mask=_move_optional(self.source_mask),
            query_mask=_move_optional(self.query_mask),
            source_neighbor_indices=_move_optional(self.source_neighbor_indices),
            query_indices=_move_optional(self.query_indices),
            source_center_indices=_move_optional(self.source_center_indices),
            global_source_indices=_move_optional(self.global_source_indices),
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

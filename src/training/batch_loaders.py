"""Concrete BatchLoader implementations for surrogate model training pipelines.

This module implements the Template Method hierarchy bridging raw simulation
sample collections into typed PyTorch batch contracts required by neural
operator architectures.
"""

from abc import abstractmethod
from typing import Any, ClassVar, Dict, FrozenSet, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.utils.data import DataLoader

from src.training.contracts import PointSetBatch, SurfVolBatch
from src.training.interfaces import BatchLoader, SampleCollection


class SurfVolBatchLoader(BatchLoader):
    """Abstract Template Method BatchLoader producing ``SurfVolBatch`` contracts.

    Delegates dataset-specific array extraction, partitioning, and scaling to
    subclasses via ``_extract_surf_vol(samples)``, then handles uniform
    ``torch.float32`` conversion and ``SurfVolBatch`` assembly inside
    ``_collate_batch``.
    """

    BATCH_TYPE: ClassVar[type] = SurfVolBatch

    _CORE_KEYS: ClassVar[FrozenSet[str]] = frozenset(
        {"geo", "surf_query_pos", "vol_query_pos", "params"}
    )
    _TARGET_KEYS: ClassVar[FrozenSet[str]] = frozenset(
        {"surf_data", "vol_data", "displacements"}
    )

    def _collate_batch(self, samples: Sequence[Dict[str, Any]]) -> SurfVolBatch:
        """Collate raw sample dicts into a validated CPU ``SurfVolBatch``.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of sample dictionaries sampled by the PyTorch DataLoader.

        Returns
        -------
        SurfVolBatch
            Typed tensor contract containing geometry, surface/volume query
            positions, optional conditioning parameters, targets, and metadata.
        """
        extracted = self._extract_surf_vol(samples)

        geo = torch.from_numpy(np.asarray(extracted["geo"], dtype=np.float32))
        surf_query_pos = torch.from_numpy(
            np.asarray(extracted["surf_query_pos"], dtype=np.float32)
        )
        vol_query_pos = torch.from_numpy(
            np.asarray(extracted["vol_query_pos"], dtype=np.float32)
        )

        raw_params = extracted.get("params")
        params = (
            torch.from_numpy(np.asarray(raw_params, dtype=np.float32))
            if raw_params is not None
            else None
        )

        targets: Dict[str, torch.Tensor] = {}
        metadata: Dict[str, torch.Tensor] = {}
        for key, value in extracted.items():
            if key in self._CORE_KEYS:
                continue
            tensor_val = torch.from_numpy(np.asarray(value, dtype=np.float32))
            if key in self._TARGET_KEYS:
                targets[key] = tensor_val
            else:
                metadata[key] = tensor_val

        return SurfVolBatch(
            geo=geo,
            surf_query_pos=surf_query_pos,
            vol_query_pos=vol_query_pos,
            params=params,
            targets=targets,
            metadata=metadata,
        )

    def reconstruct_predictions(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Optional[SurfVolBatch] = None,
    ) -> Dict[str, torch.Tensor]:
        """Unpack surface/volume predictions and delegate to ``_reconstruct_surf_vol``.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Model output dictionary containing ``surf_pred`` and ``vol_pred``.
        batch : Optional[SurfVolBatch], default=None
            Input ``SurfVolBatch`` providing optional mesh metadata for dynamic
            shape inference.

        Returns
        -------
        Dict[str, torch.Tensor]
            Non-mutating shallow copy of ``predictions`` merged with the
            reconstructed canonical fields returned by ``_reconstruct_surf_vol``.
        """
        surf_pred = predictions["surf_pred"]
        vol_pred = predictions["vol_pred"]
        reconstructed = self._reconstruct_surf_vol(
            surf_pred=surf_pred,
            vol_pred=vol_pred,
            batch=batch,
        )
        return {**predictions, **reconstructed}

    @abstractmethod
    def _extract_surf_vol(
        self,
        samples: Sequence[Dict[str, Any]],
    ) -> Dict[str, np.ndarray]:
        """Extract and normalize dataset-specific NumPy arrays for a mini-batch.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of raw sample dictionaries drawn by the DataLoader.

        Returns
        -------
        Dict[str, np.ndarray]
            Flat dictionary of prepared NumPy arrays containing at minimum
            ``geo``, ``surf_query_pos``, and ``vol_query_pos``, plus target
            arrays (``surf_data``, ``vol_data``, ``displacements``), optional
            ``params``, and any auxiliary metadata arrays.
        """
        pass

    @abstractmethod
    def _reconstruct_surf_vol(
        self,
        surf_pred: torch.Tensor,
        vol_pred: torch.Tensor,
        batch: Optional[SurfVolBatch] = None,
    ) -> Dict[str, torch.Tensor]:
        """Invert ``_extract_surf_vol`` by stitching surface and volume predictions.

        Parameters
        ----------
        surf_pred : torch.Tensor
            Surface predictions of shape ``(B, N_surf, C_surf)``.
        vol_pred : torch.Tensor
            Interior volume predictions of shape ``(B, N_vol, C_vol)``.
        batch : Optional[SurfVolBatch], default=None
            Optional input batch contract providing spatial metadata.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary of canonical reconstructed physical fields (differentiable).
        """
        pass


class DieDatasetSurfVolBatchLoader(SurfVolBatchLoader):
    """Concrete ``SurfVolBatchLoader`` for the 2D elastoplastic die-forging dataset.

    Translates raw forging simulation samples (``die_boundary``,
    ``coords_initial``, ``displacements``, and optional ``time_params`` /
    ``params``) into bounding-box normalized surface/volume geometry and
    standardized target displacement arrays.

    Parameters
    ----------
    train_samples : Optional[SampleCollection], default=None
        Training split samples or PyTorch Dataset.
    val_samples : Optional[SampleCollection], default=None
        Validation split samples or PyTorch Dataset.
    test_samples : Optional[SampleCollection], default=None
        Test split samples or PyTorch Dataset.
    batch_size : int, default=32
        Number of samples per mini-batch.
    stats : Optional[Dict[str, Any]], default=None
        Statistical moments from ``statistical_data.json`` used to standardize
        target displacement fields. If None, unstandardized displacements are used.
    min_pos : Optional[Sequence[float]], default=None
        Lower spatial coordinate bounds ``[x_min, y_min]`` in mm for scaling
        positions to ``[0, 1]``. Defaults to ``[-50.0, 0.0]``.
    max_pos : Optional[Sequence[float]], default=None
        Upper spatial coordinate bounds ``[x_max, y_max]`` in mm for scaling
        positions to ``[0, 1]``. Defaults to ``[1.0, 27.0]``.
    surface_channels : int, default=2
        Number of physical displacement channels extracted along the top
        contacting surface boundary (``1`` for ``u_y`` only, or ``2`` for
        ``(u_x, u_y)``).
    surface_y_index : int, default=0
        Axis-2 index corresponding to the top contacting surface boundary.
        Defaults to ``0`` (matching the descending y-coordinate ordering of
        ``ds_plasticity_*``). Pass ``-1`` only when evaluating legacy
        checkpoints trained with the old bottom-index slice.
    num_workers : int, default=0
        Number of worker subprocesses used by PyTorch DataLoader.
    pin_memory : bool, default=False
        If True, DataLoader pins CPU memory for faster GPU transfer.
    drop_last : bool, default=False
        If True, drop the last incomplete batch in the training loader.

    Raises
    ------
    ValueError
        If ``surface_y_index`` is not ``0`` or ``-1``.
    """

    def __init__(
        self,
        train_samples: Optional[SampleCollection] = None,
        val_samples: Optional[SampleCollection] = None,
        test_samples: Optional[SampleCollection] = None,
        batch_size: int = 32,
        stats: Optional[Dict[str, Any]] = None,
        min_pos: Optional[Sequence[float]] = None,
        max_pos: Optional[Sequence[float]] = None,
        surface_channels: int = 2,
        surface_y_index: int = 0,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> None:
        if isinstance(surface_y_index, bool) or int(surface_y_index) not in (0, -1):
            raise ValueError(
                f"surface_y_index must be 0 or -1, got {surface_y_index!r}."
            )
        self._stats: Optional[Dict[str, Any]] = stats
        self._min_pos: np.ndarray = np.array(
            min_pos if min_pos is not None else [-50.0, 0.0],
            dtype=np.float32,
        )
        self._max_pos: np.ndarray = np.array(
            max_pos if max_pos is not None else [1.0, 27.0],
            dtype=np.float32,
        )
        self._pos_span: np.ndarray = self._max_pos - self._min_pos
        self._surface_channels: int = int(surface_channels)
        self._surface_y_index: int = int(surface_y_index)

        super().__init__(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    def _extract_surf_vol(
        self,
        samples: Sequence[Dict[str, Any]],
    ) -> Dict[str, np.ndarray]:
        """Stack, normalize, and partition forging samples into surface/volume arrays.

        Normalizes the full spatial coordinate and displacement arrays first,
        then slices the top contacting boundary (``self._surface_y_index``:
        ``0`` by default for descending y-coordinates, or ``-1`` for legacy
        checkpoints) and the remaining interior continuum volume nodes.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of sample dictionaries containing ``die_boundary``,
            ``coords_initial``, ``displacements``, and optional ``time_params``
            or ``params``.

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary of prepared ``np.float32`` arrays ready for tensor
            packaging by ``SurfVolBatchLoader._collate_batch``.
        """
        batch_size = len(samples)

        # 1. Stack raw sample fields along the leading batch dimension
        stacked_die_boundary = np.stack(
            [np.asarray(s["die_boundary"], dtype=np.float32) for s in samples],
            axis=0,
        )  # (B, 101, 2)
        stacked_coordinates = np.stack(
            [np.asarray(s["coords_initial"], dtype=np.float32) for s in samples],
            axis=0,
        )  # (B, 101, 31, 2)
        stacked_displacement = np.stack(
            [np.asarray(s["displacements"], dtype=np.float32) for s in samples],
            axis=0,
        )  # (B, 101, 31, 2)

        # 2. Normalize full spatial coordinate arrays into [0, 1] bounding box
        norm_die_boundary = (stacked_die_boundary - self._min_pos) / self._pos_span
        norm_coordinates = (stacked_coordinates - self._min_pos) / self._pos_span

        # 3. Standardize full displacement field using statistical moments if available
        if self._stats is not None and "displacements" in self._stats:
            displacement_stats = self._stats["displacements"]["per_channel"]
            displacement_mean = np.array(
                displacement_stats["mean"],
                dtype=np.float32,
            )
            displacement_std = np.array(
                displacement_stats["std"],
                dtype=np.float32,
            )
            std_displacements = (stacked_displacement - displacement_mean) / (
                displacement_std + 1e-8
            )
        else:
            std_displacements = stacked_displacement

        # 4. Partition normalized coordinates and standardized targets into surf/vol
        if self._surface_y_index == 0:
            # Top contacting boundary nodes (y_idx = 0 in descending-y ds_plasticity_*)
            norm_surface_coordinates = norm_coordinates[:, :, 0, :]
            norm_volume_coordinates = norm_coordinates[:, :, 1:, :].reshape(
                batch_size,
                -1,
                2,
            )
            if self._surface_channels == 1:
                std_surface_displacement = std_displacements[:, :, 0, 1:2]
            else:
                std_surface_displacement = std_displacements[:, :, 0, :]
            std_volume_displacement = std_displacements[:, :, 1:, :].reshape(
                batch_size,
                -1,
                2,
            )
        else:
            # Legacy slice (y_idx = -1) retained solely for older checkpoints
            norm_surface_coordinates = norm_coordinates[:, :, -1, :]
            norm_volume_coordinates = norm_coordinates[:, :, :-1, :].reshape(
                batch_size,
                -1,
                2,
            )
            if self._surface_channels == 1:
                std_surface_displacement = std_displacements[:, :, -1, 1:2]
            else:
                std_surface_displacement = std_displacements[:, :, -1, :]
            std_volume_displacement = std_displacements[:, :, :-1, :].reshape(
                batch_size,
                -1,
                2,
            )

        extracted: Dict[str, np.ndarray] = {
            "geo": norm_die_boundary,
            "surf_query_pos": norm_surface_coordinates,
            "vol_query_pos": norm_volume_coordinates,
            "surf_data": std_surface_displacement,
            "vol_data": std_volume_displacement,
            "displacements": stacked_displacement,
            "coords_initial": stacked_coordinates,
            "die_boundary_raw": stacked_die_boundary,
        }

        # 5. Extract optional global conditioning parameter vector (e.g., time t)
        if batch_size > 0 and "time_params" in samples[0]:
            stacked_params = np.stack(
                [np.asarray(s["time_params"], dtype=np.float32) for s in samples],
                axis=0,
            )
            if stacked_params.ndim == 1:
                stacked_params = stacked_params[:, None]
            extracted["params"] = stacked_params
        elif batch_size > 0 and "params" in samples[0]:
            stacked_params = np.stack(
                [np.asarray(s["params"], dtype=np.float32) for s in samples],
                axis=0,
            )
            if stacked_params.ndim == 1:
                stacked_params = stacked_params[:, None]
            extracted["params"] = stacked_params

        return extracted

    def _reconstruct_surf_vol(
        self,
        surf_pred: torch.Tensor,
        vol_pred: torch.Tensor,
        batch: Optional[SurfVolBatch] = None,
    ) -> Dict[str, torch.Tensor]:
        """Stitch surface and volume forging predictions into ``(B, nx, ny, 2)`` mesh.

        Parameters
        ----------
        surf_pred : torch.Tensor
            Predicted displacements along top contacting boundary, shape
            ``(B, nx, C_surf)``.
        vol_pred : torch.Tensor
            Predicted displacements in interior continuum, shape
            ``(B, nx * (ny - 1), C_vol)``.
        batch : Optional[SurfVolBatch], default=None
            Optional input batch carrying ``metadata['coords_initial']`` for
            exact ``(nx, ny)`` shape resolution.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing ``'displacements'`` of shape ``(B, nx, ny, 2)``.

        Raises
        ------
        ValueError
            If ``batch`` lacks ``coords_initial`` and ``vol_pred.shape[1]`` is
            not divisible by ``nx``.
        """
        if batch is not None and "coords_initial" in batch.metadata:
            batch_size, nx, ny, _ = batch.metadata["coords_initial"].shape
            batch_size = int(batch_size)
            nx = int(nx)
            ny_interior = int(ny) - 1
        else:
            batch_size = int(surf_pred.shape[0])
            nx = int(surf_pred.shape[1])
            if vol_pred.shape[1] % nx != 0:
                raise ValueError(
                    f"Cannot infer interior grid height: vol_pred length "
                    f"{vol_pred.shape[1]} is not divisible by nx={nx}."
                )
            ny_interior = int(vol_pred.shape[1] // nx)

        vol_mesh = vol_pred.reshape(batch_size, nx, ny_interior, -1)

        if self._surface_channels == 2:
            surf_mesh = surf_pred.unsqueeze(2)
        elif self._surface_channels == 1:
            surf_ux = torch.zeros(
                (batch_size, nx, 1, 1),
                device=surf_pred.device,
                dtype=surf_pred.dtype,
            )
            surf_uy = surf_pred.unsqueeze(2)
            surf_mesh = torch.cat([surf_ux, surf_uy], dim=-1)
        else:
            surf_mesh = surf_pred[:, :, :2].unsqueeze(2)

        if self._surface_y_index == 0:
            full_u = torch.cat(
                [surf_mesh[:, :, :, :2], vol_mesh[:, :, :, :2]],
                dim=2,
            )
        else:
            full_u = torch.cat(
                [vol_mesh[:, :, :, :2], surf_mesh[:, :, :, :2]],
                dim=2,
            )
        return {"displacements": full_u}


class StandardBatchLoader(BatchLoader):
    """BatchLoader for grid-based neural operators (e.g., FNO, UNet).

    Maintains the 2D structured mesh dimensions ``(B, nx, ny, C)`` without
    partitioning nodes into surface and volume subsets, producing dictionary
    batches (``BATCH_TYPE = dict``).

    Parameters
    ----------
    train_samples : Optional[SampleCollection], default=None
        Training split samples or PyTorch Dataset.
    val_samples : Optional[SampleCollection], default=None
        Validation split samples or PyTorch Dataset.
    test_samples : Optional[SampleCollection], default=None
        Test split samples or PyTorch Dataset.
    batch_size : int, default=32
        Number of samples per mini-batch.
    stats : Optional[Dict[str, Any]], default=None
        Statistical moments from ``statistical_data.json`` for target scaling.
    num_workers : int, default=0
        Number of worker subprocesses used by PyTorch DataLoader.
    pin_memory : bool, default=False
        If True, DataLoader pins CPU memory for faster GPU transfer.
    drop_last : bool, default=False
        If True, drop the last incomplete batch in the training loader.
    """

    BATCH_TYPE: ClassVar[type] = dict

    def __init__(
        self,
        train_samples: Optional[SampleCollection] = None,
        val_samples: Optional[SampleCollection] = None,
        test_samples: Optional[SampleCollection] = None,
        batch_size: int = 32,
        stats: Optional[Dict[str, Any]] = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> None:
        self._stats: Optional[Dict[str, Any]] = stats
        super().__init__(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    def _collate_batch(self, samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate simulation samples into structured 2D grid tensor dictionaries.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of sample dictionaries containing ``coords_initial``,
            ``displacements``, and ``die_boundary``.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing ``coords_initial``, ``die_boundary``, and
            ``targets`` sub-dictionary formatted as 4D tensors.
        """
        raw_x0 = np.stack(
            [np.asarray(s["coords_initial"], dtype=np.float32) for s in samples],
            axis=0,
        )
        raw_u = np.stack(
            [np.asarray(s["displacements"], dtype=np.float32) for s in samples],
            axis=0,
        )
        raw_die = np.stack(
            [np.asarray(s["die_boundary"], dtype=np.float32) for s in samples],
            axis=0,
        )

        norm_u = raw_u
        if self._stats is not None and "displacements" in self._stats:
            u_stats = self._stats["displacements"]["per_channel"]
            u_mean = np.array(u_stats["mean"], dtype=np.float32)
            u_std = np.array(u_stats["std"], dtype=np.float32)
            norm_u = (raw_u - u_mean) / (u_std + 1e-8)

        return {
            "coords_initial": torch.from_numpy(raw_x0),
            "die_boundary": torch.from_numpy(raw_die),
            "targets": {
                "displacements": torch.from_numpy(norm_u),
                "raw_displacements": torch.from_numpy(raw_u),
            },
        }


def _compute_quad_lumped_weights(
    points: np.ndarray,
    grid_shape: Tuple[int, int],
) -> np.ndarray:
    """Compute normalized lumped quadrilateral quadrature weights on a 2D mesh.

    Splits every structured quadrilateral cell into two triangles, sums their
    areas, distributes one quarter of each cell area to its four corner nodes,
    and normalizes the nodal measures so their sum equals 1.0.

    Parameters
    ----------
    points : np.ndarray
        Flattened 2D mesh coordinates of shape ``(nx * ny, 2)``.
    grid_shape : Tuple[int, int]
        Structured grid dimensions ``(nx, ny)``.

    Returns
    -------
    np.ndarray
        Strictly positive nodal quadrature weights of shape ``(nx * ny,)``
        and dtype ``np.float32`` summing to 1.0.
    """
    grid = np.asarray(points, dtype=np.float64).reshape(*grid_shape, 2)
    p00 = grid[:-1, :-1]
    p10 = grid[1:, :-1]
    p11 = grid[1:, 1:]
    p01 = grid[:-1, 1:]

    cross_a = np.abs(
        (p10[..., 0] - p00[..., 0]) * (p01[..., 1] - p00[..., 1])
        - (p10[..., 1] - p00[..., 1]) * (p01[..., 0] - p00[..., 0])
    )
    cross_b = np.abs(
        (p11[..., 0] - p10[..., 0]) * (p01[..., 1] - p10[..., 1])
        - (p11[..., 1] - p10[..., 1]) * (p01[..., 0] - p10[..., 0])
    )
    cell_area = 0.5 * (cross_a + cross_b)

    nodal = np.zeros(grid_shape, dtype=np.float64)
    contribution = 0.25 * cell_area
    nodal[:-1, :-1] += contribution
    nodal[1:, :-1] += contribution
    nodal[1:, 1:] += contribution
    nodal[:-1, 1:] += contribution

    flat_weights = nodal.reshape(-1)
    positive = flat_weights[flat_weights > 0.0]
    if positive.size != flat_weights.size:
        flat_weights[flat_weights <= 0.0] = (
            float(positive.min()) if positive.size else 1.0
        )
    normalized = flat_weights / float(flat_weights.sum())
    return normalized.astype(np.float32)


def _compute_capped_radius_neighbors(
    points: np.ndarray,
    radius: float,
    max_neighbors: int,
) -> np.ndarray:
    """Compute nearest ``max_neighbors`` indices within a physical radius ball.

    Parameters
    ----------
    points : np.ndarray
        Point coordinates of shape ``(N, D)``.
    radius : float
        Euclidean search radius (must be strictly positive).
    max_neighbors : int
        Maximum number of neighbors stored per query row (padded with ``-1``).

    Returns
    -------
    np.ndarray
        Neighbor index table of shape ``(N, max_neighbors)`` and dtype
        ``np.int64``, with ``-1`` denoting absent neighbors.

    Raises
    ------
    ValueError
        If any point is missing from its own radius ball.
    """
    pts = np.asarray(points, dtype=np.float64)
    n_points = int(pts.shape[0])
    k = min(int(max_neighbors), n_points)
    tree = cKDTree(pts)
    _distances, indices = tree.query(
        pts,
        k=k,
        distance_upper_bound=float(radius),
    )
    if indices.ndim == 1:
        indices = indices[:, None]

    output = np.full((n_points, int(max_neighbors)), -1, dtype=np.int64)
    valid = indices < n_points
    width = int(indices.shape[1])
    output[:, :width] = np.where(valid, indices, -1)
    if np.any(output[:, 0] < 0):
        raise ValueError("Every source point must be present in its own radius ball.")
    return output


class DieDatasetPointSetBatchLoader(BatchLoader):
    """Concrete ``BatchLoader`` producing ``PointSetBatch`` contracts for 2D forging.

    Translates raw elastoplastic forging samples (``die_boundary``,
    ``coords_initial``, ``displacements``, and optional ``time_params`` /
    ``params``) into PLT's native Source-to-Query point-set representation:

    - Full 2D billet material grid (e.g., ``101 x 31 = 3,131`` nodes) normalized
      to ``[0, 1]^2`` as ``source_coords`` and ``query_coords``.
    - Standardized vertical die contour ``S_d(x)`` broadcast across workpiece
      depth as nodal ``source_values`` of shape ``(B, 3131, 1)``.
    - Precomputed lumped quadrilateral quadrature weights and capped radius
      neighbor indices cached once for the fixed reference mesh.
    - Optional random query subsampling during training (``train_query_points``),
      while validation and test splits always evaluate the full ``101 x 31`` mesh.

    Parameters
    ----------
    train_samples : Optional[SampleCollection], default=None
        Training split samples or PyTorch Dataset.
    val_samples : Optional[SampleCollection], default=None
        Validation split samples or PyTorch Dataset.
    test_samples : Optional[SampleCollection], default=None
        Test split samples or PyTorch Dataset.
    batch_size : int, default=32
        Number of samples per mini-batch.
    stats : Optional[Dict[str, Any]], default=None
        Statistical moments from ``statistical_data.json`` used to standardize
        ``die_boundary`` (input load channel) and ``displacements`` (targets).
    coord_normalization : str, default='unit_grid'
        Spatial normalization mode for material coordinates: ``'unit_grid'``
        (per-axis linear scaling of ``coords_initial`` into ``[0, 1]^2``,
        matching PLT's calibrated radius ``0.075``) or ``'bbox'`` (explicit
        bounding box via ``min_pos`` and ``max_pos``).
    min_pos : Optional[Sequence[float]], default=None
        Lower coordinate bounds used when ``coord_normalization == 'bbox'``.
        Defaults to ``[-50.0, 0.0]``.
    max_pos : Optional[Sequence[float]], default=None
        Upper coordinate bounds used when ``coord_normalization == 'bbox'``.
        Defaults to ``[1.0, 27.0]``.
    radius : float, default=0.075
        Physical neighborhood search radius in normalized coordinates.
    max_neighbors : int, default=48
        Neighbor cap per node for the cached radius graph.
    train_query_points : Optional[int], default=None
        Optional number of random query nodes sampled per training sample
        (e.g., ``512``). If ``None``, trains on all grid nodes. Validation and
        test loaders always query the complete mesh.
    query_seed : int, default=0
        Random seed for deterministic training query subsampling.
    num_workers : int, default=0
        Number of worker subprocesses used by PyTorch DataLoader.
    pin_memory : bool, default=False
        If True, DataLoader pins CPU memory for faster GPU transfer.
    drop_last : bool, default=False
        If True, drop the last incomplete batch in the training loader.

    Raises
    ------
    ValueError
        If ``coord_normalization``, ``radius``, ``max_neighbors``, or
        ``train_query_points`` are invalid.
    """

    BATCH_TYPE: ClassVar[type] = PointSetBatch

    def __init__(
        self,
        train_samples: Optional[SampleCollection] = None,
        val_samples: Optional[SampleCollection] = None,
        test_samples: Optional[SampleCollection] = None,
        batch_size: int = 32,
        stats: Optional[Dict[str, Any]] = None,
        coord_normalization: str = "unit_grid",
        min_pos: Optional[Sequence[float]] = None,
        max_pos: Optional[Sequence[float]] = None,
        radius: float = 0.075,
        max_neighbors: int = 48,
        train_query_points: Optional[int] = None,
        query_seed: int = 0,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> None:
        normalized_mode = str(coord_normalization).strip().lower()
        if normalized_mode not in {"unit_grid", "bbox"}:
            raise ValueError(
                f"Unsupported coord_normalization '{coord_normalization}'. "
                "Expected 'unit_grid' or 'bbox'."
            )
        if float(radius) <= 0.0:
            raise ValueError(f"radius must be positive, got {radius}.")
        if int(max_neighbors) < 1:
            raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}.")
        if train_query_points is not None and int(train_query_points) < 1:
            raise ValueError(
                f"train_query_points must be >= 1 or None, got {train_query_points}."
            )

        self._stats: Optional[Dict[str, Any]] = stats
        self._coord_normalization: str = normalized_mode
        self._min_pos: np.ndarray = np.array(
            min_pos if min_pos is not None else [-50.0, 0.0],
            dtype=np.float32,
        )
        self._max_pos: np.ndarray = np.array(
            max_pos if max_pos is not None else [1.0, 27.0],
            dtype=np.float32,
        )
        self._pos_span: np.ndarray = self._max_pos - self._min_pos
        self._radius: float = float(radius)
        self._max_neighbors: int = int(max_neighbors)
        self._train_query_points: Optional[int] = (
            None if train_query_points is None else int(train_query_points)
        )
        self._rng: np.random.Generator = np.random.default_rng(int(query_seed))

        # Single-entry geometry cache for the fixed reference material mesh
        self._geom_cache_key: Optional[Tuple[int, int, bytes]] = None
        self._cached_norm_coords: Optional[np.ndarray] = None
        self._cached_quad_weights: Optional[np.ndarray] = None
        self._cached_neighbor_indices: Optional[np.ndarray] = None
        self._last_grid_shape: Optional[Tuple[int, int]] = None

        super().__init__(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

        # Wire training loader to subsampling collator when train_query_points is set
        if self._train_query_points is not None and train_samples is not None:
            self._train_loader = DataLoader(
                train_samples,  # type: ignore[arg-type]
                batch_size=self._batch_size,
                shuffle=True,
                collate_fn=self._collate_train_batch,
                num_workers=self._num_workers,
                pin_memory=self._pin_memory,
                drop_last=self._drop_last,
            )

    def _normalize_mesh_coords(self, coords_2d: np.ndarray) -> np.ndarray:
        """Normalize a single 2D reference mesh ``(nx, ny, 2)`` into ``(nx * ny, 2)``."""
        nx, ny, _ = coords_2d.shape
        flat = coords_2d.reshape(nx * ny, 2).astype(np.float32)
        if self._coord_normalization == "unit_grid":
            mins = flat.min(axis=0)
            spans = flat.max(axis=0) - mins
            safe_spans = np.where(spans > 0.0, spans, 1.0)
            return ((flat - mins) / safe_spans).astype(np.float32)
        return ((flat - self._min_pos) / self._pos_span).astype(np.float32)

    def _get_or_build_geometry(
        self,
        coords_2d: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return cached normalized coords, lumped quad weights, and neighbor rows."""
        nx, ny, _ = coords_2d.shape
        key = (int(nx), int(ny), coords_2d.tobytes())
        if (
            self._geom_cache_key != key
            or self._cached_norm_coords is None
            or self._cached_quad_weights is None
            or self._cached_neighbor_indices is None
        ):
            norm_coords = self._normalize_mesh_coords(coords_2d)
            quad_weights = _compute_quad_lumped_weights(norm_coords, (int(nx), int(ny)))
            neighbor_indices = _compute_capped_radius_neighbors(
                norm_coords,
                radius=self._radius,
                max_neighbors=self._max_neighbors,
            )
            self._geom_cache_key = key
            self._cached_norm_coords = norm_coords
            self._cached_quad_weights = quad_weights
            self._cached_neighbor_indices = neighbor_indices
        return (
            self._cached_norm_coords,
            self._cached_quad_weights,
            self._cached_neighbor_indices,
        )

    def _standardize_die_profile(self, die_y: np.ndarray) -> np.ndarray:
        """Standardize vertical die boundary height ``S_d(x)`` using training stats."""
        if (
            self._stats is not None
            and "die_boundary" in self._stats
            and "per_channel" in self._stats["die_boundary"]
        ):
            die_stats = self._stats["die_boundary"]["per_channel"]
            mean_y = float(die_stats["mean"][1])
            std_y = float(die_stats["std"][1])
            return ((die_y - mean_y) / (std_y + 1e-8)).astype(np.float32)
        return die_y.astype(np.float32)

    def _standardize_displacements(self, displacements: np.ndarray) -> np.ndarray:
        """Standardize displacement tensor channel-wise using training moments."""
        if (
            self._stats is not None
            and "displacements" in self._stats
            and "per_channel" in self._stats["displacements"]
        ):
            u_stats = self._stats["displacements"]["per_channel"]
            u_mean = np.array(u_stats["mean"], dtype=np.float32)
            u_std = np.array(u_stats["std"], dtype=np.float32)
            return ((displacements - u_mean) / (u_std + 1e-8)).astype(np.float32)
        return displacements.astype(np.float32)

    def _build_point_set_batch(
        self,
        samples: Sequence[Dict[str, Any]],
        query_points: Optional[int],
    ) -> PointSetBatch:
        """Assemble a CPU ``PointSetBatch`` from raw forging sample dictionaries."""
        batch_size = len(samples)
        stacked_die = np.stack(
            [np.asarray(s["die_boundary"], dtype=np.float32) for s in samples],
            axis=0,
        )  # (B, nx, 2)
        stacked_coords = np.stack(
            [np.asarray(s["coords_initial"], dtype=np.float32) for s in samples],
            axis=0,
        )  # (B, nx, ny, 2)
        stacked_disp = np.stack(
            [np.asarray(s["displacements"], dtype=np.float32) for s in samples],
            axis=0,
        )  # (B, nx, ny, 2)

        nx = int(stacked_coords.shape[1])
        ny = int(stacked_coords.shape[2])
        n_points = nx * ny
        self._last_grid_shape = (nx, ny)

        # Build or reuse geometry (fast shared path when initial mesh is fixed)
        shared_mesh = batch_size == 1 or bool(
            np.all(stacked_coords[1:] == stacked_coords[:1])
        )
        if shared_mesh:
            norm_coords_single, weights_single, neighbors_single = (
                self._get_or_build_geometry(stacked_coords[0])
            )
            source_coords_np = np.broadcast_to(
                norm_coords_single[None, :, :],
                (batch_size, n_points, 2),
            ).copy()
            source_weights_np = np.broadcast_to(
                weights_single[None, :],
                (batch_size, n_points),
            ).copy()
            neighbor_indices_np = neighbors_single[None, :, :].copy()  # (1, N, K)
        else:
            coords_list = []
            weights_list = []
            neighbors_list = []
            for idx in range(batch_size):
                nc = self._normalize_mesh_coords(stacked_coords[idx])
                qw = _compute_quad_lumped_weights(nc, (nx, ny))
                nb = _compute_capped_radius_neighbors(
                    nc,
                    radius=self._radius,
                    max_neighbors=self._max_neighbors,
                )
                coords_list.append(nc)
                weights_list.append(qw)
                neighbors_list.append(nb)
            source_coords_np = np.stack(coords_list, axis=0)
            source_weights_np = np.stack(weights_list, axis=0)
            neighbor_indices_np = np.stack(neighbors_list, axis=0)  # (B, N, K)

        # Broadcast standardized vertical die profile S_d(x) across workpiece depth
        std_die_y = self._standardize_die_profile(stacked_die[:, :, 1])  # (B, nx)
        source_values_np = np.repeat(
            std_die_y[:, :, None],
            ny,
            axis=2,
        ).reshape(batch_size, n_points, 1)

        # Standardize displacement targets
        std_disp = self._standardize_displacements(stacked_disp)  # (B, nx, ny, 2)

        source_coords_tensor = torch.from_numpy(source_coords_np)

        # Optional random query subsampling (training only)
        if query_points is not None and query_points < n_points:
            q_idx_rows = [
                self._rng.choice(n_points, size=query_points, replace=False)
                for _ in range(batch_size)
            ]
            query_indices_np = np.stack(q_idx_rows, axis=0).astype(np.int64)
            batch_rows = np.arange(batch_size)[:, None]
            query_coords_tensor = torch.from_numpy(
                source_coords_np[batch_rows, query_indices_np]
            )
            flat_std_disp = std_disp.reshape(batch_size, n_points, -1)
            target_disp_np = flat_std_disp[batch_rows, query_indices_np]
            query_indices_tensor: Optional[torch.Tensor] = torch.from_numpy(
                query_indices_np
            )
        else:
            query_coords_tensor = source_coords_tensor
            target_disp_np = std_disp
            query_indices_tensor = None

        # Optional global conditioning vector (e.g., normalized time t)
        condition_tensor: Optional[torch.Tensor] = None
        if batch_size > 0 and "time_params" in samples[0]:
            stacked_cond = np.stack(
                [np.asarray(s["time_params"], dtype=np.float32) for s in samples],
                axis=0,
            )
            if stacked_cond.ndim == 1:
                stacked_cond = stacked_cond[:, None]
            condition_tensor = torch.from_numpy(stacked_cond)
        elif batch_size > 0 and "params" in samples[0]:
            stacked_cond = np.stack(
                [np.asarray(s["params"], dtype=np.float32) for s in samples],
                axis=0,
            )
            if stacked_cond.ndim == 1:
                stacked_cond = stacked_cond[:, None]
            condition_tensor = torch.from_numpy(stacked_cond)

        return PointSetBatch(
            source_coords=source_coords_tensor,
            query_coords=query_coords_tensor,
            source_values=torch.from_numpy(source_values_np),
            source_weights=torch.from_numpy(source_weights_np),
            condition=condition_tensor,
            source_neighbor_indices=torch.from_numpy(neighbor_indices_np),
            query_indices=query_indices_tensor,
            targets={
                "displacements": torch.from_numpy(target_disp_np),
                "raw_displacements": torch.from_numpy(stacked_disp),
            },
            metadata={
                "coords_initial": torch.from_numpy(stacked_coords),
                "die_boundary_raw": torch.from_numpy(stacked_die),
            },
        )

    def _collate_batch(self, samples: Sequence[Dict[str, Any]]) -> PointSetBatch:
        """Collate raw sample dictionaries into a full-mesh CPU ``PointSetBatch``.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of raw forging sample dictionaries drawn by the DataLoader.

        Returns
        -------
        PointSetBatch
            Full-mesh ``PointSetBatch`` querying all ``nx * ny`` material nodes.
        """
        return self._build_point_set_batch(samples, query_points=None)

    def _collate_train_batch(self, samples: Sequence[Dict[str, Any]]) -> PointSetBatch:
        """Collate training samples with configured ``train_query_points`` subsampling.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of raw forging sample dictionaries drawn by the training DataLoader.

        Returns
        -------
        PointSetBatch
            Training ``PointSetBatch`` with ``train_query_points`` sampled queries.
        """
        return self._build_point_set_batch(
            samples,
            query_points=self._train_query_points,
        )

    def reconstruct_predictions(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Optional[PointSetBatch] = None,
    ) -> Dict[str, torch.Tensor]:
        """Reconstruct flat point-set predictions into canonical ``(B, nx, ny, C)`` fields.

        When ``batch.query_indices`` is present (subsampled training queries),
        maps ``field_pred`` directly to ``displacements`` with shape
        ``(B, N_qry, C)`` matching ``batch.targets['displacements']``. For full
        mesh evaluation, reshapes ``field_pred`` to ``(B, nx, ny, C)`` while
        preserving the PyTorch autograd graph.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Model output dictionary containing ``'field_pred'`` of shape
            ``(B, N_qry, C)``.
        batch : Optional[PointSetBatch], default=None
            Corresponding input ``PointSetBatch`` providing mesh metadata.

        Returns
        -------
        Dict[str, torch.Tensor]
            Non-mutating shallow copy of ``predictions`` augmented with
            ``'displacements'``.

        Raises
        ------
        ValueError
            If full-grid dimensions ``(nx, ny)`` cannot be resolved or do not
            match ``field_pred.shape[1]``.
        """
        field_pred = predictions["field_pred"]
        if batch is not None and batch.query_indices is not None:
            return {**predictions, "displacements": field_pred}

        if batch is not None and "coords_initial" in batch.metadata:
            batch_size, nx, ny, _ = batch.metadata["coords_initial"].shape
            batch_size, nx, ny = int(batch_size), int(nx), int(ny)
        elif self._last_grid_shape is not None:
            batch_size = int(field_pred.shape[0])
            nx, ny = self._last_grid_shape
        else:
            raise ValueError(
                "Cannot reconstruct 2D mesh: batch lacks metadata['coords_initial'] "
                "and no prior grid shape has been observed."
            )

        if int(field_pred.shape[1]) != nx * ny:
            raise ValueError(
                f"Expected field_pred with {nx * ny} points for ({nx}, {ny}) mesh, "
                f"got {field_pred.shape[1]}."
            )

        full_u = field_pred.reshape(batch_size, nx, ny, -1)
        return {**predictions, "displacements": full_u}

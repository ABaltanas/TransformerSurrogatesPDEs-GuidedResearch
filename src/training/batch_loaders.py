"""Concrete BatchLoader implementations for surrogate model training pipelines.

This module implements the Template Method hierarchy bridging raw simulation
sample collections into typed PyTorch batch contracts required by neural
operator architectures.
"""

from abc import abstractmethod
from typing import Any, ClassVar, Dict, FrozenSet, Optional, Sequence

import numpy as np
import torch

from src.training.contracts import SurfVolBatch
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
    num_workers : int, default=0
        Number of worker subprocesses used by PyTorch DataLoader.
    pin_memory : bool, default=False
        If True, DataLoader pins CPU memory for faster GPU transfer.
    drop_last : bool, default=False
        If True, drop the last incomplete batch in the training loader.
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
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> None:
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
        then slices the top contacting boundary (``y = -1``, 101 nodes) and
        interior continuum volume (``y < -1``, flattened to 3030 nodes).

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
        # Surface partition: top boundary nodes (y = -1), shape (B, 101, 2)
        norm_surface_coordinates = norm_coordinates[:, :, -1, :]
        # Volume partition: interior continuum nodes (y < -1), shape (B, 3030, 2)
        norm_volume_coordinates = norm_coordinates[:, :, :-1, :].reshape(
            batch_size,
            -1,
            2,
        )

        if self._surface_channels == 1:
            # Vertical displacement u_y only along contacting boundary: (B, 101, 1)
            std_surface_displacement = std_displacements[:, :, -1, 1:2]
        else:
            # Full displacement vector (u_x, u_y) along contacting boundary: (B, 101, 2)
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

        full_u = torch.cat([vol_mesh[:, :, :, :2], surf_mesh[:, :, :, :2]], dim=2)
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

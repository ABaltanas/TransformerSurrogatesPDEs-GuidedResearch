"""3D DrivAerML Datasets and BatchLoaders for SMART, uPDEt-KNN, and PLT.

Provides:
- ``DrivAerPoolDataset``: Loads preprocessed per-car pools (``pools/run_<id>.npz``)
  and optional offline PLT hybrid support + cKDTree graph caches
  (``plt_cache/run_<id>.npz``), with optional full-RAM preloading.
- ``DrivAerSurfVolBatchLoader``: Concrete ``SurfVolBatchLoader`` producing
  ``SurfVolBatch`` contracts for SMART and uPDEt-KNN with random training
  subsampling and strictly deterministic validation subsampling.
- ``DrivAerPointSetBatchLoader``: Concrete ``BatchLoader`` producing
  ``PointSetBatch`` contracts for Track-2 coupled Surface+Volume PLT training
  with precomputed stratified FPS centers, quadrature weights, and cKDTree
  radius neighbors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.utils.data import Dataset

from src.data.drivaer import normalize_coords_isotropic, plt_graph_cache_key
from src.training.batch_loaders import SurfVolBatchLoader
from src.training.contracts import PointSetBatch, SurfVolBatch
from src.training.interfaces import BatchLoader, SampleCollection


def _load_drivaer_split_ids(data_dir: Path, split: str) -> List[int]:
    """Load integer run IDs for a named partition from ``split_manifest.json``."""
    manifest_path = Path(data_dir) / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"DrivAerML split manifest not found: {manifest_path}"
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    splits = manifest.get("splits", {})
    if split not in splits:
        raise ValueError(
            f"Split '{split}' not found in {manifest_path}. "
            f"Available: {sorted(splits.keys())}."
        )
    return [int(x) for x in splits[split]]


class DrivAerPoolDataset(Dataset):
    """PyTorch Dataset serving preprocessed DrivAerML surface/volume point pools.

    Parameters
    ----------
    data_dir : Path
        Preprocessed directory containing ``split_manifest.json``, ``pools/``,
        and optional ``plt_cache/``.
    split : str
        Partition name: ``'train'``, ``'val'``, or ``'test'``.
    load_plt_cache : bool, default=False
        If True, also load offline PLT hybrid support cloud, FPS centers, and
        cKDTree radius neighbor indices from ``plt_cache/run_<id>.npz``.
    plt_radius : float, default=0.05
        PLT local source radius used to look up cached neighbor tables.
    plt_max_neighbors : int, default=32
        PLT neighbor cap used to look up cached neighbor tables.
    preload_in_memory : bool, default=True
        If True, preload all partition arrays into host RAM once at init to
        eliminate disk I/O during multi-epoch training.
    """

    def __init__(
        self,
        data_dir: Path,
        split: str,
        load_plt_cache: bool = False,
        plt_radius: float = 0.05,
        plt_max_neighbors: int = 32,
        preload_in_memory: bool = True,
    ) -> None:
        self.data_dir: Path = Path(data_dir)
        self.split: str = str(split)
        self.load_plt_cache: bool = bool(load_plt_cache)
        self.plt_radius: float = float(plt_radius)
        self.plt_max_neighbors: int = int(plt_max_neighbors)
        self.preload_in_memory: bool = bool(preload_in_memory)

        self.run_ids: List[int] = _load_drivaer_split_ids(self.data_dir, self.split)
        self._pools_dir: Path = self.data_dir / "pools"
        self._cache_dir: Path = self.data_dir / "plt_cache"
        self._nbr_key: str = plt_graph_cache_key(
            self.plt_radius, self.plt_max_neighbors
        )

        self._items: Optional[List[Dict[str, Any]]] = None
        if self.preload_in_memory:
            self._items = [self._read_single_run(rid) for rid in self.run_ids]

    def _read_single_run(self, run_id: int) -> Dict[str, Any]:
        """Read one car's pool arrays (and optional PLT cache) from disk."""
        pool_path = self._pools_dir / f"run_{run_id}.npz"
        if not pool_path.is_file():
            raise FileNotFoundError(f"Missing DrivAerML pool file: {pool_path}")

        with np.load(pool_path) as data:
            item: Dict[str, Any] = {
                "run_id": int(run_id),
                "split": self.split,
                "surf_coords": np.array(data["surf_coords"], dtype=np.float32),
                "surf_fields": np.array(data["surf_fields"], dtype=np.float32),
                "vol_coords": np.array(data["vol_coords"], dtype=np.float32),
                "vol_fields": np.array(data["vol_fields"], dtype=np.float32),
                "params": np.array(data["params"], dtype=np.float32),
            }

        if self.load_plt_cache:
            cache_path = self._cache_dir / f"run_{run_id}.npz"
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"Missing PLT offline graph cache file: {cache_path}"
                )
            with np.load(cache_path) as cdata:
                src_coords = np.array(cdata["source_coords"], dtype=np.float32)
                src_values = np.array(cdata["source_values"], dtype=np.float32)
                src_weights = np.array(cdata["source_weights"], dtype=np.float32)
                n_centers = int(cdata["n_centers"])

                if self._nbr_key in cdata:
                    nbr_indices = np.array(cdata[self._nbr_key], dtype=np.int32)
                else:
                    tree = cKDTree(src_coords)
                    dists, idx = tree.query(
                        src_coords[:n_centers],
                        k=self.plt_max_neighbors,
                        distance_upper_bound=self.plt_radius,
                        workers=1,
                    )
                    if idx.ndim == 1:
                        idx = idx[:, None]
                        dists = dists[:, None]
                    invalid = (~np.isfinite(dists)) | (idx >= len(src_coords))
                    nbr_indices = np.where(invalid, -1, idx).astype(np.int32)

            item["plt_source_coords"] = src_coords
            item["plt_source_values"] = src_values
            item["plt_source_weights"] = src_weights
            item["plt_n_centers"] = n_centers
            item["plt_neighbor_indices"] = nbr_indices

        return item

    def __len__(self) -> int:
        """Return number of cars in this partition."""
        return len(self.run_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return dictionary for sample ``idx``."""
        if self._items is not None:
            return self._items[idx]
        return self._read_single_run(self.run_ids[idx])


class DrivAerSurfVolBatchLoader(SurfVolBatchLoader):
    """Concrete ``SurfVolBatchLoader`` for 3D DrivAerML (SMART & uPDEt-KNN).

    Produces isotropic ``[0, 1]^3`` normalized ``SurfVolBatch`` instances with:
    - Random per-epoch point subsampling during training.
    - Strictly deterministic per-car subsampling seeded by
      ``(val_sampling_seed, run_id)`` during validation/testing to eliminate
      validation variance for ``RollbackWeightSafeguard``.

    Parameters
    ----------
    stats : Dict[str, Any]
        Normalization statistics dictionary loaded from ``statistical_data.json``.
    train_samples : Optional[SampleCollection], default=None
        Training split ``DrivAerPoolDataset`` or sequence of sample dicts.
    val_samples : Optional[SampleCollection], default=None
        Validation split ``DrivAerPoolDataset`` or sequence of sample dicts.
    test_samples : Optional[SampleCollection], default=None
        Test split ``DrivAerPoolDataset`` or sequence of sample dicts.
    batch_size : int, default=1
        Micro-batch size per forward pass.
    geo_points_per_field : int, default=32768
        Number of car surface points sampled into ``batch.geo``.
    train_surf_query_points : int, default=4096
        Number of surface query points sampled per car during training.
    train_vol_query_points : int, default=4096
        Number of volume query points sampled per car during training (0 for Track 1).
    val_surf_query_points : int, default=4096
        Number of deterministic surface query points per car in val/test.
    val_vol_query_points : int, default=4096
        Number of deterministic volume query points per car in val/test.
    cond_dim : int, default=16
        Number of CAD conditioning parameters (16 or 0).
    val_sampling_seed : int, default=42
        Deterministic seed mixed with ``run_id`` for validation subsampling.
    seed : int, default=42
        Base seed for training subsampling RNG.
    num_workers : int, default=0
        DataLoader worker count.
    pin_memory : bool, default=False
        Whether to pin host memory for faster CUDA transfers.
    drop_last : bool, default=True
        Whether to drop incomplete trailing training micro-batches.
    """

    def __init__(
        self,
        stats: Dict[str, Any],
        train_samples: Optional[SampleCollection] = None,
        val_samples: Optional[SampleCollection] = None,
        test_samples: Optional[SampleCollection] = None,
        batch_size: int = 1,
        geo_points_per_field: int = 32768,
        train_surf_query_points: int = 4096,
        train_vol_query_points: int = 4096,
        val_surf_query_points: int = 4096,
        val_vol_query_points: int = 4096,
        cond_dim: int = 16,
        val_sampling_seed: int = 42,
        seed: int = 42,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = True,
    ) -> None:
        self._coord_origin: np.ndarray = np.asarray(
            stats["coord_origin"], dtype=np.float32
        )
        self._coord_scale: float = float(stats["coord_scale"])
        self._surf_mean: np.ndarray = np.asarray(
            stats["surface_mean"], dtype=np.float32
        )
        self._surf_std: np.ndarray = np.maximum(
            np.asarray(stats["surface_std"], dtype=np.float32), 1e-8
        )
        self._vol_mean: np.ndarray = np.asarray(
            stats["volume_mean"], dtype=np.float32
        )
        self._vol_std: np.ndarray = np.maximum(
            np.asarray(stats["volume_std"], dtype=np.float32), 1e-8
        )
        self._param_mean: np.ndarray = np.asarray(
            stats["param_mean"], dtype=np.float32
        )
        self._param_std: np.ndarray = np.maximum(
            np.asarray(stats["param_std"], dtype=np.float32), 1e-8
        )

        self._geo_points: int = int(geo_points_per_field)
        self._train_surf_q: int = int(train_surf_query_points)
        self._train_vol_q: int = int(train_vol_query_points)
        self._val_surf_q: int = int(val_surf_query_points)
        self._val_vol_q: int = int(val_vol_query_points)
        self._cond_dim: int = int(cond_dim)
        self._val_sampling_seed: int = int(val_sampling_seed)
        self._train_rng: np.random.Generator = np.random.default_rng(int(seed))

        super().__init__(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    @staticmethod
    def _sample_indices(
        rng: np.random.Generator,
        pool_size: int,
        n_select: int,
    ) -> np.ndarray:
        """Draw ``n_select`` indices without replacement (or with replacement if needed)."""
        replace = n_select > pool_size
        return rng.choice(pool_size, size=n_select, replace=replace)

    def _extract_surf_vol(
        self,
        samples: Sequence[Dict[str, Any]],
    ) -> Dict[str, np.ndarray]:
        """Extract normalized 3D geometry, surface/volume queries, params, and targets."""
        geo_list: List[np.ndarray] = []
        surf_pos_list: List[np.ndarray] = []
        surf_tgt_list: List[np.ndarray] = []
        vol_pos_list: List[np.ndarray] = []
        vol_tgt_list: List[np.ndarray] = []
        params_list: List[np.ndarray] = []
        run_ids: List[int] = []

        is_train = str(samples[0].get("split", "train")) == "train"
        n_surf_q = self._train_surf_q if is_train else self._val_surf_q
        n_vol_q = self._train_vol_q if is_train else self._val_vol_q

        for sample in samples:
            run_id = int(sample.get("run_id", 0))
            run_ids.append(run_id)
            rng = (
                self._train_rng
                if is_train
                else np.random.default_rng(self._val_sampling_seed + run_id * 9973)
            )

            s_coords = sample["surf_coords"]
            s_fields = sample["surf_fields"]
            v_coords = sample["vol_coords"]
            v_fields = sample["vol_fields"]

            geo_idx = self._sample_indices(rng, len(s_coords), self._geo_points)
            sq_idx = self._sample_indices(rng, len(s_coords), n_surf_q)

            geo_norm = normalize_coords_isotropic(
                s_coords[geo_idx], self._coord_origin, self._coord_scale
            )
            sq_norm = normalize_coords_isotropic(
                s_coords[sq_idx], self._coord_origin, self._coord_scale
            )
            s_tgt = (s_fields[sq_idx] - self._surf_mean) / self._surf_std

            geo_list.append(geo_norm)
            surf_pos_list.append(sq_norm)
            surf_tgt_list.append(s_tgt.astype(np.float32, copy=False))

            if n_vol_q > 0:
                vq_idx = self._sample_indices(rng, len(v_coords), n_vol_q)
                vq_norm = normalize_coords_isotropic(
                    v_coords[vq_idx], self._coord_origin, self._coord_scale
                )
                v_tgt = (v_fields[vq_idx] - self._vol_mean) / self._vol_std
                vol_pos_list.append(vq_norm)
                vol_tgt_list.append(v_tgt.astype(np.float32, copy=False))
            else:
                vol_pos_list.append(np.zeros((0, 3), dtype=np.float32))
                vol_tgt_list.append(np.zeros((0, 4), dtype=np.float32))

            if self._cond_dim > 0:
                p_raw = np.asarray(sample["params"][: self._cond_dim], dtype=np.float32)
                p_norm = (
                    p_raw - self._param_mean[: self._cond_dim]
                ) / self._param_std[: self._cond_dim]
                params_list.append(p_norm.astype(np.float32, copy=False))

        extracted: Dict[str, np.ndarray] = {
            "geo": np.stack(geo_list, axis=0),
            "surf_query_pos": np.stack(surf_pos_list, axis=0),
            "vol_query_pos": np.stack(vol_pos_list, axis=0),
            "surf_data": np.stack(surf_tgt_list, axis=0),
            "run_ids": np.asarray(run_ids, dtype=np.int64),
        }
        if n_vol_q > 0:
            extracted["vol_data"] = np.stack(vol_tgt_list, axis=0)
        if self._cond_dim > 0:
            extracted["params"] = np.stack(params_list, axis=0)

        return extracted

    def _reconstruct_surf_vol(
        self,
        surf_pred: torch.Tensor,
        vol_pred: torch.Tensor,
        batch: Optional[SurfVolBatch] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return empty dict; partitioned ``surf_pred`` and ``vol_pred`` are canonical."""
        del surf_pred, vol_pred, batch
        return {}


class DrivAerPointSetBatchLoader(BatchLoader):
    """Concrete ``BatchLoader`` producing ``PointSetBatch`` contracts for 3D PLT.

    Supports Track 2 coupled Surface + Volume training by:
    1. Loading each car's offline precomputed hybrid support cloud
       (``16,384`` surface + ``16,384`` volume points) with binary indicator
       ``source_values`` (``1.0``=surface, ``0.0``=volume), physical quadrature
       ``source_weights``, stratified FPS center indices ``[0 .. N_c - 1]``,
       and precomputed cKDTree ``source_neighbor_indices``.
    2. Concatenating ``N_surf`` surface queries followed by ``N_vol`` volume
       queries into ``query_coords (B, N_surf + N_vol, 3)``.
    3. Reconstructing PLT's 8-channel query output ``field_pred`` into separate
       dedicated surface predictions ``field_pred[:, :N_surf, :4]`` and volume
       predictions ``field_pred[:, N_surf:, 4:8]``, plus concatenated
       ``displacements (B, N_surf + N_vol, 4)`` for ``PLTPerSampleRelL2LossEngine``.

    Parameters
    ----------
    stats : Dict[str, Any]
        Normalization statistics dictionary loaded from ``statistical_data.json``.
    train_samples : Optional[SampleCollection], default=None
        Training split ``DrivAerPoolDataset`` (created with ``load_plt_cache=True``).
    val_samples : Optional[SampleCollection], default=None
        Validation split ``DrivAerPoolDataset`` (created with ``load_plt_cache=True``).
    test_samples : Optional[SampleCollection], default=None
        Test split ``DrivAerPoolDataset`` (created with ``load_plt_cache=True``).
    batch_size : int, default=1
        Micro-batch size per forward pass.
    train_surf_query_points : int, default=2048
        Number of surface query points per car in training.
    train_vol_query_points : int, default=2048
        Number of volume query points per car in training (0 for Track 1).
    val_surf_query_points : int, default=2048
        Number of deterministic surface query points per car in val/test.
    val_vol_query_points : int, default=2048
        Number of deterministic volume query points per car in val/test.
    cond_dim : int, default=16
        Number of CAD conditioning parameters (16 or 0).
    val_sampling_seed : int, default=42
        Deterministic seed mixed with ``run_id`` for validation query sampling.
    seed : int, default=42
        Base seed for training query subsampling RNG.
    num_workers : int, default=0
        DataLoader worker count.
    pin_memory : bool, default=False
        Whether to pin host memory for faster CUDA transfers.
    drop_last : bool, default=True
        Whether to drop incomplete trailing training micro-batches.
    """

    BATCH_TYPE: ClassVar[type] = PointSetBatch

    def __init__(
        self,
        stats: Dict[str, Any],
        train_samples: Optional[SampleCollection] = None,
        val_samples: Optional[SampleCollection] = None,
        test_samples: Optional[SampleCollection] = None,
        batch_size: int = 1,
        train_surf_query_points: int = 2048,
        train_vol_query_points: int = 2048,
        val_surf_query_points: int = 2048,
        val_vol_query_points: int = 2048,
        cond_dim: int = 16,
        val_sampling_seed: int = 42,
        seed: int = 42,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = True,
    ) -> None:
        self._coord_origin: np.ndarray = np.asarray(
            stats["coord_origin"], dtype=np.float32
        )
        self._coord_scale: float = float(stats["coord_scale"])
        self._surf_mean: np.ndarray = np.asarray(
            stats["surface_mean"], dtype=np.float32
        )
        self._surf_std: np.ndarray = np.maximum(
            np.asarray(stats["surface_std"], dtype=np.float32), 1e-8
        )
        self._vol_mean: np.ndarray = np.asarray(
            stats["volume_mean"], dtype=np.float32
        )
        self._vol_std: np.ndarray = np.maximum(
            np.asarray(stats["volume_std"], dtype=np.float32), 1e-8
        )
        self._param_mean: np.ndarray = np.asarray(
            stats["param_mean"], dtype=np.float32
        )
        self._param_std: np.ndarray = np.maximum(
            np.asarray(stats["param_std"], dtype=np.float32), 1e-8
        )

        self._train_surf_q: int = int(train_surf_query_points)
        self._train_vol_q: int = int(train_vol_query_points)
        self._val_surf_q: int = int(val_surf_query_points)
        self._val_vol_q: int = int(val_vol_query_points)
        self._cond_dim: int = int(cond_dim)
        self._val_sampling_seed: int = int(val_sampling_seed)
        self._train_rng: np.random.Generator = np.random.default_rng(int(seed))

        super().__init__(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    @staticmethod
    def _sample_indices(
        rng: np.random.Generator,
        pool_size: int,
        n_select: int,
    ) -> np.ndarray:
        """Draw ``n_select`` indices without replacement (or with replacement if needed)."""
        replace = n_select > pool_size
        return rng.choice(pool_size, size=n_select, replace=replace)

    def _collate_batch(self, samples: Sequence[Dict[str, Any]]) -> PointSetBatch:
        """Collate DrivAerML samples into a CPU ``PointSetBatch``."""
        is_train = str(samples[0].get("split", "train")) == "train"
        n_surf_q = self._train_surf_q if is_train else self._val_surf_q
        n_vol_q = self._train_vol_q if is_train else self._val_vol_q

        src_coords_list: List[np.ndarray] = []
        src_vals_list: List[np.ndarray] = []
        src_weights_list: List[np.ndarray] = []
        nbr_list: List[np.ndarray] = []
        qry_coords_list: List[np.ndarray] = []
        surf_tgt_list: List[np.ndarray] = []
        vol_tgt_list: List[np.ndarray] = []
        cond_list: List[np.ndarray] = []
        run_ids: List[int] = []
        n_centers = int(samples[0]["plt_n_centers"])

        for sample in samples:
            run_id = int(sample.get("run_id", 0))
            run_ids.append(run_id)
            rng = (
                self._train_rng
                if is_train
                else np.random.default_rng(self._val_sampling_seed + run_id * 9973)
            )

            src_coords_list.append(sample["plt_source_coords"])
            src_vals_list.append(sample["plt_source_values"])
            src_weights_list.append(sample["plt_source_weights"])
            nbr_list.append(sample["plt_neighbor_indices"])

            s_coords = sample["surf_coords"]
            s_fields = sample["surf_fields"]
            sq_idx = self._sample_indices(rng, len(s_coords), n_surf_q)
            sq_norm = normalize_coords_isotropic(
                s_coords[sq_idx], self._coord_origin, self._coord_scale
            )
            s_tgt = ((s_fields[sq_idx] - self._surf_mean) / self._surf_std).astype(
                np.float32, copy=False
            )
            surf_tgt_list.append(s_tgt)

            if n_vol_q > 0:
                v_coords = sample["vol_coords"]
                v_fields = sample["vol_fields"]
                vq_idx = self._sample_indices(rng, len(v_coords), n_vol_q)
                vq_norm = normalize_coords_isotropic(
                    v_coords[vq_idx], self._coord_origin, self._coord_scale
                )
                v_tgt = ((v_fields[vq_idx] - self._vol_mean) / self._vol_std).astype(
                    np.float32, copy=False
                )
                vol_tgt_list.append(v_tgt)
                qry_coords_list.append(np.concatenate([sq_norm, vq_norm], axis=0))
            else:
                qry_coords_list.append(sq_norm)

            if self._cond_dim > 0:
                p_raw = np.asarray(sample["params"][: self._cond_dim], dtype=np.float32)
                p_norm = (
                    p_raw - self._param_mean[: self._cond_dim]
                ) / self._param_std[: self._cond_dim]
                cond_list.append(p_norm.astype(np.float32, copy=False))

        batch_size = len(samples)
        source_coords = torch.from_numpy(np.stack(src_coords_list, axis=0))
        source_values = torch.from_numpy(np.stack(src_vals_list, axis=0))
        source_weights = torch.from_numpy(np.stack(src_weights_list, axis=0))
        source_neighbor_indices = torch.from_numpy(np.stack(nbr_list, axis=0))
        source_center_indices = (
            torch.arange(n_centers, dtype=torch.long)[None]
            .expand(batch_size, -1)
            .clone()
        )
        query_coords = torch.from_numpy(np.stack(qry_coords_list, axis=0))

        surf_data = torch.from_numpy(np.stack(surf_tgt_list, axis=0))
        targets: Dict[str, torch.Tensor] = {"surf_data": surf_data}
        if n_vol_q > 0:
            vol_data = torch.from_numpy(np.stack(vol_tgt_list, axis=0))
            targets["vol_data"] = vol_data
            targets["displacements"] = torch.cat([surf_data, vol_data], dim=1)
        else:
            targets["displacements"] = surf_data

        condition = (
            torch.from_numpy(np.stack(cond_list, axis=0))
            if self._cond_dim > 0
            else None
        )

        return PointSetBatch(
            source_coords=source_coords,
            query_coords=query_coords,
            source_values=source_values,
            source_weights=source_weights,
            condition=condition,
            source_neighbor_indices=source_neighbor_indices,
            source_center_indices=source_center_indices,
            targets=targets,
            metadata={
                "n_surf_queries": torch.tensor(n_surf_q, dtype=torch.long),
                "n_vol_queries": torch.tensor(n_vol_q, dtype=torch.long),
                "run_ids": torch.tensor(run_ids, dtype=torch.long),
            },
        )

    def reconstruct_predictions(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Optional[PointSetBatch] = None,
    ) -> Dict[str, torch.Tensor]:
        """Slice PLT's output channels into dedicated surface and volume fields.

        For Track 2 (``out_channels == 8`` and ``n_vol_queries > 0``):
        - ``surf_pred = field_pred[:, :n_surf, :4]``
        - ``vol_pred  = field_pred[:, n_surf:, 4:8]``
        - ``displacements = cat([surf_pred, vol_pred], dim=1)``

        For Track 1 (``n_vol_queries == 0``):
        - ``surf_pred = field_pred[:, :, :4]``
        - ``displacements = surf_pred``

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Raw PLT wrapper output dictionary containing ``'field_pred'``.
        batch : Optional[PointSetBatch], default=None
            Input batch carrying ``n_surf_queries`` / ``n_vol_queries`` metadata.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing ``surf_pred``, optional ``vol_pred``, and
            ``displacements`` aligned with ``batch.targets['displacements']``.
        """
        field_pred = predictions["field_pred"]
        n_surf = (
            int(batch.metadata["n_surf_queries"].item())
            if batch is not None and "n_surf_queries" in batch.metadata
            else int(field_pred.shape[1])
        )
        n_vol = (
            int(batch.metadata["n_vol_queries"].item())
            if batch is not None and "n_vol_queries" in batch.metadata
            else 0
        )

        if n_vol > 0:
            if int(field_pred.shape[-1]) < 8:
                raise ValueError(
                    f"Track-2 PLT requires out_channels >= 8 to separate 4 surface "
                    f"and 4 volume heads, got shape {tuple(field_pred.shape)}."
                )
            surf_pred = field_pred[:, :n_surf, :4]
            vol_pred = field_pred[:, n_surf : n_surf + n_vol, 4:8]
            displacements = torch.cat([surf_pred, vol_pred], dim=1)
            return {
                **predictions,
                "surf_pred": surf_pred,
                "vol_pred": vol_pred,
                "displacements": displacements,
            }

        surf_pred = field_pred[:, :n_surf, :4]
        return {
            **predictions,
            "surf_pred": surf_pred,
            "displacements": surf_pred,
        }

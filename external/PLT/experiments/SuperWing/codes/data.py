"""Prepare and load the structured SuperWing surface-flow benchmark.

The 22.7 GiB flow array is never copied into a PyTorch checkpoint.  Full runs
memory-map the official arrays during preparation, caching one quadrature
measure and one exact Euclidean radius graph per distinct wing geometry.
Training can stream fields or share a float32 CPU-RAM preload across splits.
A compact NPZ backend uses the identical code path for local smoke tests.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from experiments.structured_common.google_drive import sha256_file

from .paths import resolve_experiment_path


CANONICAL_LFS_OBJECTS = {
    "data.npy": {
        "bytes": 22_693_281_920,
        "sha256": "f5c32ac57a7de4b0460c81ac360de785c721d1a0749839682134e98ca445bf4d",
    },
    "geom0.npy": {
        "bytes": 3_333_685_376,
        "sha256": "99b82c5c8145f22f73777c572d2c148af70735f85ecb3b524702f0677ddc66a0",
    },
    "origingeom.npy": {
        "bytes": 3_372_853_736,
        "sha256": "74dc08f26e92c00c8c59b4abd562e58ced9cefbf737ec55702ab02aadaf70cff",
    },
    "index.npy": {
        "bytes": 2_770_304,
        "sha256": "6028984561df7a4f377a757ada1edc4edfeb724d45c4b522e70c8ccc0f6c1671",
    },
}


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size > 1024:
        return False
    return path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1")


def _require_materialized(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if _is_lfs_pointer(path):
        raise FileNotFoundError(
            f"{path} is only a Git-LFS pointer. Pull the structured surface files "
            "before preparing the full benchmark."
        )


def raw_paths(config: dict[str, Any]) -> dict[str, Path]:
    data = config["data"]
    if str(data["backend"]).lower() == "sample_npz":
        return {"sample": resolve_experiment_path(data["sample_file"])}
    root = resolve_experiment_path(data["raw_root"])
    return {
        "geometry": root / str(data["geometry_file"]),
        "vertices": root / str(data["vertex_geometry_file"]),
        "target": root / str(data["target_file"]),
        "index": root / str(data["index_file"]),
        "training_indices": root / str(data["training_index_file"]),
    }


def processed_directory(config: dict[str, Any]) -> Path:
    data = config["data"]
    model = config["model"]
    radius = f"{float(model['radius']):.8g}".replace(".", "p")
    backend = str(data["backend"]).lower()
    suffix = "full" if backend == "full" else Path(data["sample_file"]).stem
    return resolve_experiment_path(data["processed_root"]) / (
        f"superwing_{suffix}_r{radius}_k{int(model['max_neighbors'])}"
    )


def processed_path(config: dict[str, Any]) -> Path:
    return processed_directory(config) / "metadata.pt"


def surface_cell_areas(vertices: np.ndarray) -> np.ndarray:
    """Return one normalized physical area for every structured surface cell."""

    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError("vertices must have shape [rows + 1, columns + 1, 3]")
    p00 = vertices[:-1, :-1]
    p10 = vertices[1:, :-1]
    p11 = vertices[1:, 1:]
    p01 = vertices[:-1, 1:]
    first = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1)
    second = 0.5 * np.linalg.norm(np.cross(p11 - p10, p01 - p10), axis=-1)
    areas = (first + second).reshape(-1)
    positive = areas[areas > 0.0]
    if positive.size != areas.size:
        if positive.size == 0:
            raise ValueError("The surface geometry has zero area")
        areas[areas <= 0.0] = positive.min()
    return areas / areas.sum()


def capped_radius_neighbors(points: np.ndarray, radius: float, cap: int) -> np.ndarray:
    """Select the nearest ``cap`` points inside each exact Euclidean ball."""

    points = np.asarray(points, dtype=np.float64)
    tree = cKDTree(points)
    _, indices = tree.query(
        points,
        k=min(int(cap), points.shape[0]),
        distance_upper_bound=float(radius),
        workers=-1,
    )
    if indices.ndim == 1:
        indices = indices[:, None]
    output = np.full((points.shape[0], int(cap)), -1, dtype=np.int16)
    valid = indices < points.shape[0]
    width = indices.shape[1]
    output[:, :width] = np.where(valid, indices, -1).astype(np.int16)
    if np.any(output[:, 0] < 0):
        raise ValueError("Every point must be present in its own radius ball")
    return output


def _transpose_points(array: np.ndarray) -> np.ndarray:
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError(f"Expected a channel-first 3D surface, got {array.shape}")
    return np.moveaxis(array, 0, -1).reshape(-1, 3)


def _transpose_vertices(array: np.ndarray) -> np.ndarray:
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError(f"Expected channel-first surface vertices, got {array.shape}")
    return np.moveaxis(array, 0, -1)


def _full_arrays(config: dict[str, Any]) -> dict[str, Any]:
    paths = raw_paths(config)
    for path in paths.values():
        _require_materialized(path)
    return {
        "geometry": np.load(paths["geometry"], mmap_mode="r"),
        "vertices": np.load(paths["vertices"], mmap_mode="r"),
        "target": np.load(paths["target"], mmap_mode="r"),
        "index": np.load(paths["index"], mmap_mode="r"),
        "training_indices": np.loadtxt(paths["training_indices"], dtype=np.int64),
    }


def _sample_arrays(config: dict[str, Any]) -> dict[str, Any]:
    path = raw_paths(config)["sample"]
    _require_materialized(path)
    sample = np.load(path)
    required = {
        "sample_indices", "geometry_indices", "coordinates", "vertices",
        "targets", "conditions", "is_train",
    }
    missing = sorted(required.difference(sample.files))
    if missing:
        raise ValueError(f"Sample fixture is missing arrays: {missing}")
    return {
        "geometry": sample["coordinates"],
        "vertices": sample["vertices"],
        "target": sample["targets"],
        "conditions": sample["conditions"],
        "sample_indices": sample["sample_indices"],
        "geometry_indices": sample["geometry_indices"],
        "is_train": sample["is_train"].astype(bool),
        "npz": sample,
    }


def _split_and_mapping(config: dict[str, Any], arrays: dict[str, Any]) -> dict[str, Any]:
    backend = str(config["data"]["backend"]).lower()
    if backend == "full":
        index = np.asarray(arrays["index"])
        train = np.asarray(arrays["training_indices"], dtype=np.int64).reshape(-1)
        train = np.unique(train)
        mask = np.ones(index.shape[0], dtype=bool)
        mask[train] = False
        test = np.flatnonzero(mask)
        geometry_ids = index[:, 0].astype(np.int64)
        conditions = np.asarray(index[:, 2:4], dtype=np.float64)
        sample_indices = np.arange(index.shape[0], dtype=np.int64)
    else:
        train = np.flatnonzero(arrays["is_train"])
        test = np.flatnonzero(~arrays["is_train"])
        geometry_ids = np.asarray(arrays["geometry_indices"], dtype=np.int64)
        conditions = np.asarray(arrays["conditions"], dtype=np.float64)
        sample_indices = np.asarray(arrays["sample_indices"], dtype=np.int64)
    expected_train = int(config["data"]["train_samples"])
    expected_test = int(config["data"]["test_samples"])
    if (train.size, test.size) != (expected_train, expected_test):
        raise ValueError(
            f"Configured train/test counts {(expected_train, expected_test)} do not "
            f"match the data {(train.size, test.size)}"
        )
    unique_geometry_ids = np.unique(geometry_ids)
    slots = {int(value): slot for slot, value in enumerate(unique_geometry_ids.tolist())}
    graph_slots = np.asarray([slots[int(value)] for value in geometry_ids], dtype=np.int64)
    return {
        "train_indices": train,
        "test_indices": test,
        "geometry_ids": geometry_ids,
        "unique_geometry_ids": unique_geometry_ids,
        "graph_slots": graph_slots,
        "conditions": conditions,
        "sample_indices": sample_indices,
    }


def _geometry_for_id(
    config: dict[str, Any], arrays: dict[str, Any], mapping: dict[str, Any], geometry_id: int
) -> tuple[np.ndarray, np.ndarray]:
    backend = str(config["data"]["backend"]).lower()
    if backend == "full":
        return (
            _transpose_points(np.asarray(arrays["geometry"][geometry_id])),
            _transpose_vertices(np.asarray(arrays["vertices"][geometry_id])),
        )
    row = int(np.flatnonzero(mapping["geometry_ids"] == geometry_id)[0])
    points = np.asarray(arrays["geometry"][row], dtype=np.float64).reshape(-1, 3)
    vertices = np.asarray(arrays["vertices"][row], dtype=np.float64)
    return points, vertices


def _coordinate_bounds(
    config: dict[str, Any], arrays: dict[str, Any], mapping: dict[str, Any]
) -> tuple[np.ndarray, float]:
    train_geometry_ids = np.unique(mapping["geometry_ids"][mapping["train_indices"]])
    lower = np.full(3, np.inf, dtype=np.float64)
    upper = np.full(3, -np.inf, dtype=np.float64)
    for geometry_id in train_geometry_ids.tolist():
        points, _ = _geometry_for_id(config, arrays, mapping, int(geometry_id))
        lower = np.minimum(lower, points.min(axis=0))
        upper = np.maximum(upper, points.max(axis=0))
    scale = float(np.max(upper - lower))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Invalid training-geometry coordinate extent")
    return lower, scale


def _target_for_row(config: dict[str, Any], arrays: dict[str, Any], row: int) -> np.ndarray:
    target = np.asarray(arrays["target"][row])
    if str(config["data"]["backend"]).lower() == "full":
        return _transpose_points(target)
    return target.reshape(-1, 3)


def _representative_channel_ranges(
    config: dict[str, Any], arrays: dict[str, Any], rows: np.ndarray
) -> np.ndarray:
    total = np.zeros(3, dtype=np.float64)
    for count, row in enumerate(rows.tolist(), start=1):
        target = _target_for_row(config, arrays, int(row))
        total += target.max(axis=0) - target.min(axis=0)
        if count % 1000 == 0:
            print(f"Scanned target ranges: {count}/{rows.size}", flush=True)
    ranges = total / rows.size
    if np.any(~np.isfinite(ranges)) or np.any(ranges <= 0.0):
        raise ValueError(f"Invalid representative target ranges: {ranges}")
    return ranges


def _raw_provenance(config: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    if str(config["data"]["backend"]).lower() == "sample_npz":
        path = paths["sample"]
        return {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        }
    result: dict[str, Any] = {}
    verify = bool(config["data"].get("verify_large_file_hashes", False))
    for key, path in paths.items():
        known = CANONICAL_LFS_OBJECTS.get(path.name)
        size = path.stat().st_size
        if known is not None and size != int(known["bytes"]):
            raise ValueError(
                f"Unexpected size for {path.name}: {size}; expected {known['bytes']}"
            )
        digest = sha256_file(path) if verify or known is None else known["sha256"]
        result[key] = {
            "path": path.name,
            "bytes": size,
            "sha256": digest,
            "hash_source": "computed" if verify or known is None else "git_lfs_manifest",
        }
    return result


def _prepare_geometry_cache(
    config: dict[str, Any], arrays: dict[str, Any], mapping: dict[str, Any],
    *, lower: np.ndarray, scale: float,
) -> dict[str, Any]:
    destination = processed_directory(config)
    destination.mkdir(parents=True, exist_ok=True)
    n_geometries = int(mapping["unique_geometry_ids"].size)
    n_points = int(config["data"]["points_per_field"])
    cap = int(config["model"]["max_neighbors"])
    radius = float(config["model"]["radius"])
    graph_path = destination / "neighbor_indices.npy"
    weight_path = destination / "weights.npy"
    complete_path = destination / "geometry_complete.npy"
    expected_graph_shape = (n_geometries, n_points, cap)
    expected_weight_shape = (n_geometries, n_points)

    if graph_path.is_file():
        graphs = np.load(graph_path, mmap_mode="r+")
        weights = np.load(weight_path, mmap_mode="r+")
        complete = np.load(complete_path, mmap_mode="r+")
        if graphs.shape != expected_graph_shape or weights.shape != expected_weight_shape:
            raise ValueError("Existing SuperWing geometry cache has incompatible shapes")
    else:
        graphs = np.lib.format.open_memmap(
            graph_path, mode="w+", dtype=np.int16, shape=expected_graph_shape
        )
        weights = np.lib.format.open_memmap(
            weight_path, mode="w+", dtype=np.float32, shape=expected_weight_shape
        )
        complete = np.lib.format.open_memmap(
            complete_path, mode="w+", dtype=np.bool_, shape=(n_geometries,)
        )
        complete[:] = False
        complete.flush()

    for slot, geometry_id in enumerate(mapping["unique_geometry_ids"].tolist()):
        if bool(complete[slot]):
            continue
        points, vertices = _geometry_for_id(
            config, arrays, mapping, int(geometry_id)
        )
        normalized = (points - lower) / scale
        graphs[slot] = capped_radius_neighbors(normalized, radius, cap)
        weights[slot] = surface_cell_areas(vertices).astype(np.float32)
        complete[slot] = True
        if (slot + 1) % 25 == 0 or slot + 1 == n_geometries:
            graphs.flush()
            weights.flush()
            complete.flush()
            print(f"Prepared wing geometries: {slot + 1}/{n_geometries}", flush=True)
    counts_total = 0
    saturated = 0
    minimum = cap
    maximum = 0
    for slot in range(n_geometries):
        counts = np.count_nonzero(graphs[slot] >= 0, axis=1)
        counts_total += int(counts.sum())
        saturated += int(np.count_nonzero(counts == cap))
        minimum = min(minimum, int(counts.min()))
        maximum = max(maximum, int(counts.max()))
    return {
        "neighbor_indices_file": graph_path.name,
        "weights_file": weight_path.name,
        "graph_stats": {
            "minimum_neighbors": minimum,
            "mean_neighbors": counts_total / (n_geometries * n_points),
            "maximum_neighbors": maximum,
            "cap_saturation_fraction": saturated / (n_geometries * n_points),
        },
    }


def prepare_data(config: dict[str, Any], *, overwrite: bool = False) -> Path:
    destination = processed_path(config)
    if destination.is_file() and not overwrite:
        load_processed(config)
        print(f"Using existing processed data: {destination}")
        return destination
    if overwrite and destination.parent.is_dir():
        shutil.rmtree(destination.parent)
    arrays = (
        _full_arrays(config)
        if str(config["data"]["backend"]).lower() == "full"
        else _sample_arrays(config)
    )
    mapping = _split_and_mapping(config, arrays)
    shape = tuple(int(value) for value in config["data"]["grid_shape"])
    expected_geometry_shape = (int(config["data"]["points_per_field"]), 3)
    probe_geometry, probe_vertices = _geometry_for_id(
        config, arrays, mapping, int(mapping["unique_geometry_ids"][0])
    )
    if probe_geometry.shape != expected_geometry_shape:
        raise ValueError(
            f"Unexpected geometry shape {probe_geometry.shape}; expected {expected_geometry_shape}"
        )
    if probe_vertices.shape != (*tuple(int(v) for v in config["data"]["vertex_grid_shape"]), 3):
        raise ValueError(f"Unexpected vertex geometry shape {probe_vertices.shape}")
    statistics_path = destination.parent / "statistics.json"
    if statistics_path.is_file():
        statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
        lower = np.asarray(statistics["coordinate_lower"], dtype=np.float64)
        scale = float(statistics["coordinate_scale"])
        ranges = np.asarray(statistics["channel_ranges_scaled"], dtype=np.float64)
        print(f"Using cached dataset statistics: {statistics_path}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        lower, scale = _coordinate_bounds(config, arrays, mapping)
        ranges = _representative_channel_ranges(
            config, arrays, np.arange(mapping["geometry_ids"].size, dtype=np.int64)
        )
        statistics = {
            "coordinate_lower": lower.tolist(),
            "coordinate_scale": scale,
            "channel_ranges_scaled": ranges.tolist(),
        }
        temporary_statistics = statistics_path.with_suffix(".json.tmp")
        temporary_statistics.write_text(
            json.dumps(statistics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_statistics, statistics_path)
    cache = _prepare_geometry_cache(
        config, arrays, mapping, lower=lower, scale=scale
    )
    condition_bounds = np.asarray(config["data"]["condition_bounds"], dtype=np.float64)
    preparation = {
        "backend": str(config["data"]["backend"]).lower(),
        "grid_shape": list(shape),
        "points_per_field": int(config["data"]["points_per_field"]),
        "coordinate_lower": lower.tolist(),
        "coordinate_scale": scale,
        "coordinate_normalization": str(config["data"]["coordinate_normalization"]),
        "condition_bounds": condition_bounds.tolist(),
        "condition_normalization": str(config["data"]["condition_normalization"]),
        "channel_ranges_scaled": ranges.tolist(),
        "target_names": list(config["data"]["target_names"]),
        "target_scale_factors": list(config["data"]["target_scale_factors"]),
        "measure_estimator": str(config["data"]["measure_estimator"]),
        "radius": float(config["model"]["radius"]),
        "max_neighbors": int(config["model"]["max_neighbors"]),
    }
    payload = {
        "schema_version": 1,
        "protocol": str(config["experiment"]["protocol"]),
        "raw_files": _raw_provenance(config, raw_paths(config)),
        "preparation": preparation,
        "train_indices": torch.from_numpy(mapping["train_indices"]),
        "test_indices": torch.from_numpy(mapping["test_indices"]),
        "geometry_ids": torch.from_numpy(mapping["geometry_ids"]),
        "graph_slots": torch.from_numpy(mapping["graph_slots"]),
        "sample_indices": torch.from_numpy(mapping["sample_indices"]),
        "conditions": torch.from_numpy(mapping["conditions"].astype(np.float32)),
        "unique_geometry_ids": torch.from_numpy(mapping["unique_geometry_ids"]),
        **cache,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    manifest = {
        "metadata_file": destination.name,
        "metadata_sha256": sha256_file(destination),
        "raw_files": payload["raw_files"],
        "preparation": preparation,
        "graph_stats": cache["graph_stats"],
        "train_samples": int(mapping["train_indices"].size),
        "test_samples": int(mapping["test_indices"].size),
        "unique_geometries": int(mapping["unique_geometry_ids"].size),
    }
    (destination.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {destination}")
    return destination


def load_processed(config: dict[str, Any]) -> dict[str, Any]:
    path = processed_path(config)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m experiments.SuperWing.codes.prepare_data "
            f"--config {config.get('_config_path', 'experiments/SuperWing/configs/plt.yaml')}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "backend": str(config["data"]["backend"]).lower(),
        "grid_shape": [int(value) for value in config["data"]["grid_shape"]],
        "points_per_field": int(config["data"]["points_per_field"]),
        "coordinate_normalization": str(config["data"]["coordinate_normalization"]),
        "condition_bounds": [
            [float(value) for value in pair] for pair in config["data"]["condition_bounds"]
        ],
        "condition_normalization": str(config["data"]["condition_normalization"]),
        "target_names": list(config["data"]["target_names"]),
        "target_scale_factors": [float(value) for value in config["data"]["target_scale_factors"]],
        "measure_estimator": str(config["data"]["measure_estimator"]),
        "radius": float(config["model"]["radius"]),
        "max_neighbors": int(config["model"]["max_neighbors"]),
    }
    actual = payload.get("preparation", {})
    mismatches = {
        key: (actual.get(key), value)
        for key, value in expected.items()
        if actual.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Processed SuperWing parameters do not match config: {mismatches}")
    return payload


class SuperWingDataset(Dataset[tuple[torch.Tensor, ...]]):
    """A split view of streamed or shared, preloaded shape-specific fields."""

    def __init__(
        self, config: dict[str, Any], processed: dict[str, Any], split: str,
        *, store=None,
    ) -> None:
        self.config = config
        self.processed = processed
        self.rows = processed[f"{split}_indices"].numpy().astype(np.int64)
        self.backend = str(config["data"]["backend"]).lower()
        self._arrays: dict[str, Any] | None = None
        self._graphs: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        if store is None and (
            config["data"].get("preload", False)
            or config["sampling"].get("center_policy") == "fps"
        ):
            from .loading import SuperWingDataStore
            store = SuperWingDataStore(config, processed)
        self.store = store

    def __len__(self) -> int:
        return int(self.rows.size)

    def __getstate__(self) -> dict[str, Any]:
        if self.store is not None and self.store.preloaded:
            raise RuntimeError("Use num_workers=0 with the shared CPU-RAM data store")
        state = self.__dict__.copy()
        state["_arrays"] = None
        state["_graphs"] = None
        state["_weights"] = None
        return state

    def _open(self) -> None:
        if self._arrays is None:
            self._arrays = (
                _full_arrays(self.config)
                if self.backend == "full"
                else _sample_arrays(self.config)
            )
        if self._graphs is None:
            root = processed_directory(self.config)
            self._graphs = np.load(
                root / self.processed["neighbor_indices_file"], mmap_mode="r"
            )
            self._weights = np.load(
                root / self.processed["weights_file"], mmap_mode="r"
            )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        row = int(self.rows[index])
        graph_slot = int(self.processed["graph_slots"][row])
        if self.store is not None and self.store.preloaded:
            return self._with_centers(self.store.sample(row, graph_slot), graph_slot)
        self._open()
        assert self._arrays is not None and self._graphs is not None
        assert self._weights is not None
        if self.backend == "full":
            geometry_id = int(self.processed["geometry_ids"][row])
            points = _transpose_points(np.asarray(self._arrays["geometry"][geometry_id]))
        else:
            points = np.asarray(self._arrays["geometry"][row]).reshape(-1, 3)
        lower = np.asarray(self.processed["preparation"]["coordinate_lower"])
        scale = float(self.processed["preparation"]["coordinate_scale"])
        coordinates = ((points - lower) / scale).astype(np.float32)
        targets = _target_for_row(self.config, self._arrays, row).astype(np.float32)
        bounds = np.asarray(self.processed["preparation"]["condition_bounds"], dtype=np.float32)
        condition = np.asarray(self.processed["conditions"][row], dtype=np.float32)
        condition = 2.0 * (condition - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1.0
        return self._with_centers((
            torch.from_numpy(coordinates),
            torch.from_numpy(targets),
            torch.from_numpy(condition),
            torch.from_numpy(np.asarray(self._weights[graph_slot]).copy()),
            torch.from_numpy(np.asarray(self._graphs[graph_slot]).copy()),
        ), graph_slot)

    def _with_centers(self, sample, graph_slot):
        if self.store is not None and self.store.centers is not None:
            sample = (*sample, torch.from_numpy(self.store.centers[graph_slot]))
            if self.store.decoder_neighbors is not None:
                rows = self.store.decoder_neighbors[graph_slot]
                if not rows.flags.writeable:
                    rows = rows.copy()
                sample = (*sample, torch.from_numpy(rows))
        return sample


__all__ = [
    "CANONICAL_LFS_OBJECTS", "SuperWingDataset", "capped_radius_neighbors",
    "load_processed", "prepare_data", "processed_directory", "processed_path",
    "raw_paths", "surface_cell_areas",
]

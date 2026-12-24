"""Shared CPU-RAM fields and a persistent per-wing FPS center cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.common.fps import farthest_point_indices
from experiments.structured_common.google_drive import sha256_file

from .plt_config import resolve_decoder_radius
from .data import (
    _full_arrays, _sample_arrays, _geometry_for_id, _target_for_row,
    processed_directory, processed_path,
)


class SuperWingDataStore:
    """One host-memory copy for both dataset splits, never one copy per field.

    Targets are float32 per flow sample. Coordinates, physical weights, and
    int16 neighborhoods are stored once per geometry. The vertex mesh is only
    needed by preprocessing and is not retained in RAM. With ``preload=False``
    fields are streamed from disk. FPS centers and decoder graphs are cached
    separately from the field data.
    """

    def __init__(self, config: dict[str, Any], processed: dict[str, Any]) -> None:
        self.preloaded = bool(config["data"].get("preload", False))
        self.coordinates = self.targets = self.conditions = None
        self.weights = self.neighbors = self.centers = None
        self.decoder_neighbors = None
        self.preload_bytes = 0
        uses_fps = config["sampling"].get("center_policy") == "fps"
        if not self.preloaded and not uses_fps:
            return
        arrays = (
            _full_arrays(config) if config["data"]["backend"] == "full"
            else _sample_arrays(config)
        )
        lower = np.asarray(processed["preparation"]["coordinate_lower"])
        scale = float(processed["preparation"]["coordinate_scale"])
        mapping = {
            "geometry_ids": processed["geometry_ids"].numpy(),
        }
        ids = processed["unique_geometry_ids"].tolist()

        def normalized_coordinates(slot: int) -> np.ndarray:
            if self.coordinates is not None:
                return self.coordinates[slot]
            points, _ = _geometry_for_id(config, arrays, mapping, int(ids[slot]))
            return ((points - lower) / scale).astype(np.float32)

        if self.preloaded:
            root = processed_directory(config)
            neighbors = np.load(root / processed["neighbor_indices_file"], mmap_mode="r")
            weights = np.load(root / processed["weights_file"], mmap_mode="r")
            n_fields = len(processed["geometry_ids"])
            n_points = int(config["data"]["points_per_field"])
            self.preload_bytes = (
                (n_fields * n_points * 3 + len(ids) * n_points * 3 + n_fields * 2) * 4
                + neighbors.nbytes + weights.nbytes
            )
            print(
                f"Preloading SuperWing into CPU RAM: {self.preload_bytes / 2**30:.2f} GiB "
                f"for {n_fields} fields / {len(ids)} geometries (shared train/test)",
                flush=True,
            )
            # Fill a local array first: normalized_coordinates must not see an
            # allocated but uninitialized self.coordinates array.
            coordinates = np.empty((len(ids), n_points, 3), dtype=np.float32)
            self.neighbors = np.empty(neighbors.shape, dtype=neighbors.dtype)
            self.weights = np.empty(weights.shape, dtype=np.float32)
            for slot in range(len(ids)):
                coordinates[slot] = normalized_coordinates(slot)
                self.neighbors[slot] = neighbors[slot]
                self.weights[slot] = weights[slot]
                if (slot + 1) % 250 == 0 or slot + 1 == len(ids):
                    print(f"Preloaded geometry/graphs: {slot + 1}/{len(ids)}", flush=True)
            self.coordinates = coordinates
            self.targets = np.empty((n_fields, n_points, 3), dtype=np.float32)
            for row in range(n_fields):
                self.targets[row] = _target_for_row(config, arrays, row)
                if (row + 1) % 1000 == 0 or row + 1 == n_fields:
                    print(f"Preloaded target fields: {row + 1}/{n_fields}", flush=True)
            bounds = np.asarray(processed["preparation"]["condition_bounds"], dtype=np.float32)
            conditions = processed["conditions"].numpy().astype(np.float32)
            self.conditions = (
                2.0 * (conditions - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1.0
            )
            print("CPU-RAM preload complete; no field/graph disk reads during epochs.", flush=True)
        if uses_fps:
            self.centers = _load_fps_cache(config, processed, normalized_coordinates)
        if config["model"].get("decoder_source_mode", "full") == "centers":
            self.decoder_neighbors = _load_center_decoder_cache(
                config, processed, normalized_coordinates, self.centers,
            )
            if self.preloaded:
                self.preload_bytes += self.decoder_neighbors.nbytes
                print(f"Total CPU-RAM preload including decoder graphs: "
                      f"{self.preload_bytes / 2**30:.2f} GiB", flush=True)
        # Raw memmaps/vertices are local to initialization, not retained in RAM.

    def sample(self, row: int, slot: int) -> tuple[torch.Tensor, ...]:
        if not self.preloaded:
            raise RuntimeError("sample() requires a preloaded store")
        return tuple(torch.from_numpy(value) for value in (
            self.coordinates[slot], self.targets[row], self.conditions[row],
            self.weights[slot], self.neighbors[slot],
        ))


def _load_fps_cache(config, processed, coordinates_for_slot) -> np.ndarray:
    """Resume one-time FPS preprocessing; geometry metadata identifies the cache."""

    count = int(config["sampling"]["source_centers_per_field"])
    seed = int(config["experiment"]["seed"])
    ids = processed["unique_geometry_ids"].tolist()
    digest = sha256_file(processed_path(config))[:16]
    root = processed_directory(config)
    prefix = f"fps_v1_c{count}_s{seed}_{digest}"
    path = root / f"{prefix}.npy"
    complete_path = root / f"{prefix}_complete.npy"
    shape = (len(ids), count)
    if path.is_file() and complete_path.is_file():
        centers = np.load(path, mmap_mode="r+")
        complete = np.load(complete_path, mmap_mode="r+")
        if centers.shape != shape or complete.shape != (len(ids),):
            raise ValueError("FPS cache shape mismatch")
    else:
        centers = np.lib.format.open_memmap(path, mode="w+", dtype=np.int64, shape=shape)
        complete = np.lib.format.open_memmap(
            complete_path, mode="w+", dtype=np.bool_, shape=(len(ids),)
        )
        complete[:] = False
        complete.flush()
    pending = np.flatnonzero(~complete).tolist()
    if pending:
        workers = int(config["sampling"].get("fps_workers", 1))
        print(
            f"Preparing FPS centers: {count} per wing, {len(pending)} uncached "
            f"geometries, workers={workers}; train/evaluation share these centers",
            flush=True,
        )

        def prepare(slot):
            geometry_seed = int(np.random.SeedSequence([seed, int(ids[slot])]).generate_state(1)[0])
            return slot, farthest_point_indices(
                coordinates_for_slot(slot), count, seed=geometry_seed
            )

        # Process bounded groups so neither futures nor returned arrays grow
        # with all geometries. Flush centers before marking rows complete.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(pending), max(1, workers * 2)):
                completed = []
                for slot, indices in pool.map(prepare, pending[start:start + workers * 2]):
                    centers[slot] = indices
                    completed.append(slot)
                centers.flush()
                complete[completed] = True
                complete.flush()
                print(f"Cached FPS geometries: {int(complete.sum())}/{len(ids)}", flush=True)
    else:
        print(f"Using cached FPS centers: {path}", flush=True)
    # Small compared with the field cache; detach from the writable memmap.
    return np.array(centers, copy=True)


def center_decoder_rows(points, centers, radius, cap) -> np.ndarray:
    """Query all surface points against centers, with center-local column IDs.

    Search the retained support directly before applying the cap. Filtering a
    capped full-source graph can discard centers that should be available.
    Empty radius balls remain empty, without an outside-radius nearest edge.
    """
    points = np.asarray(points, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.int64)
    if centers.ndim != 1 or len(centers) == 0 or cap <= 0 or radius <= 0:
        raise ValueError("Expected nonempty center rows, positive radius and cap")
    support = points[centers]
    width = min(int(cap), len(centers))
    dtype = np.int16 if len(centers) <= 32768 else np.int32
    rows = np.full((len(points), width), -1, dtype=dtype)
    tree = cKDTree(support)
    # Bound the temporary Python neighbor lists even for large radius balls.
    for start in range(0, len(points), 1024):
        candidates = tree.query_ball_point(points[start:start + 1024], radius)
        for offset, neighbors in enumerate(candidates):
            indices = np.asarray(neighbors, dtype=np.int64)
            distance2 = ((support[indices] - points[start + offset]) ** 2).sum(axis=-1)
            selected = indices[np.lexsort((indices, distance2))[:width]]
            rows[start + offset, :len(selected)] = selected
    return rows


def _load_center_decoder_cache(config, processed, coordinates_for_slot, centers):
    """Resume per-geometry center graphs and optionally preload them in RAM."""
    if centers is None:
        raise ValueError("Center-only decoder graphs require cached FPS centers")
    radius = resolve_decoder_radius(config)
    cap = int(config["model"]["max_neighbors"])
    identity = {
        "processed_sha256": sha256_file(processed_path(config)),
        "centers_sha256": hashlib.sha256(centers.tobytes()).hexdigest(),
        "radius": radius, "cap": cap,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    root = processed_directory(config)
    path = root / f"center_decoder_v1_{digest}.npy"
    complete_path = root / f"center_decoder_v1_{digest}_complete.npy"
    shape = (len(centers), int(config["data"]["points_per_field"]), min(cap, centers.shape[1]))
    dtype = np.dtype(np.int16 if centers.shape[1] <= 32768 else np.int32)
    if path.is_file() and complete_path.is_file():
        rows = np.load(path, mmap_mode="r+")
        complete = np.load(complete_path, mmap_mode="r+")
        if rows.shape != shape or rows.dtype != dtype or complete.shape != (shape[0],):
            raise ValueError("Center-only decoder cache shape/dtype mismatch")
    else:
        rows = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        complete = np.lib.format.open_memmap(complete_path, mode="w+", dtype=np.bool_, shape=(shape[0],))
        complete[:] = False
        complete.flush()
    pending = np.flatnonzero(~complete).tolist()
    if pending:
        workers = int(config["sampling"].get("fps_workers", 1))
        print(f"Preparing center-only decoder graphs: {len(pending)} uncached wings, "
              f"radius={radius}, cap={cap}, workers={workers}", flush=True)

        def prepare(slot):
            return slot, center_decoder_rows(coordinates_for_slot(slot), centers[slot], radius, cap)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(pending), workers * 2):
                completed = []
                for slot, indices in pool.map(prepare, pending[start:start + workers * 2]):
                    rows[slot] = indices
                    completed.append(slot)
                rows.flush()
                complete[completed] = True
                complete.flush()
                print(f"Cached center-only decoder geometries: {int(complete.sum())}/{shape[0]}", flush=True)
    else:
        print(f"Using cached center-only decoder graphs: {path}", flush=True)
    # Diagnostics only. Do not resample centers or add edges to unsupported queries.
    edges = empty = 0
    for row in rows:
        degrees = np.count_nonzero(row >= 0, axis=-1)
        edges += int(degrees.sum())
        empty += int(np.count_nonzero(degrees == 0))
    queries = shape[0] * shape[1]
    print(f"Center-only decoder: mean neighbors={edges / queries:.2f}, "
          f"empty queries={empty / queries:.2%}", flush=True)
    if config["data"].get("preload", False):
        return np.array(rows, copy=True)
    return np.load(path, mmap_mode="r")


__all__ = ["SuperWingDataStore", "center_decoder_rows"]

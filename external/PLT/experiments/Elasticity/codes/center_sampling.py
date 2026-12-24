"""Cached per-geometry FPS centers, independent of loader order and batching."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.common.fps import farthest_point_indices

from .plt_config import resolve_decoder_radius
from .plt_runtime import fixed_indices
from .data import ElasticityDataset
from .paths import resolve_experiment_path


def center_decoder_rows(points, centers, radius: float, cap: int) -> np.ndarray:
    """True query-to-center radius search, with no nearest-outside fallback."""
    points = np.asarray(points, dtype=np.float64)
    source = points[np.asarray(centers)]
    width = min(cap, len(source))
    rows = np.full((len(points), width), -1, dtype=np.int16)
    for query, candidates in enumerate(cKDTree(source).query_ball_point(points, radius)):
        candidates = np.asarray(candidates, dtype=np.int64)
        distances = np.linalg.norm(source[candidates] - points[query], axis=1)
        selected = candidates[np.lexsort((candidates, distances))[:width]]
        rows[query, :len(selected)] = selected
    return rows


def _save_cache(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_dataset(config: dict, processed: dict, split: str) -> ElasticityDataset:
    """Use the four-tensor dataset unless cached FPS centers are requested."""
    if str(config["sampling"].get("center_policy", "random")).lower() != "fps":
        return ElasticityDataset(processed[split])
    coordinates = processed[split]["coordinates"].cpu().contiguous().numpy()
    geometry_ids = np.asarray(processed[f"{split}_indices"], dtype=np.int64)
    if geometry_ids.shape != (len(coordinates),):
        raise ValueError("FPS requires one original geometry ID per dataset row")
    count = int(config["sampling"]["source_centers_per_field"])
    seed = int(config["experiment"]["seed"])
    # Hash only coordinates and IDs, not targets or graphs. Changing the radius
    # or cap need not recompute FPS. Count, seed, and algorithm version do.
    digest = hashlib.sha256()
    digest.update(f"fps_v1:{count}:{seed}:{coordinates.shape}:{coordinates.dtype}".encode())
    digest.update(coordinates.tobytes())
    digest.update(geometry_ids.tobytes())
    path = resolve_experiment_path(config["data"]["processed_root"]) / (
        f"elasticity_fps_v1_c{count}_s{seed}_{digest.hexdigest()}.pt"
    )
    if path.is_file():
        centers = torch.load(path, map_location="cpu", weights_only=True)
        print(f"Loaded FPS centers ({split}): {path}", flush=True)
    else:
        print(f"Preparing {count} FPS centers for {len(coordinates)} {split} geometries...", flush=True)
        rows = []
        for points, geometry_id in zip(coordinates, geometry_ids, strict=True):
            geometry_seed = int(np.random.SeedSequence([seed, int(geometry_id)]).generate_state(1)[0])
            rows.append(farthest_point_indices(points, count, seed=geometry_seed))
        centers = torch.from_numpy(np.stack(rows))
        # Concurrent jobs may prepare the same deterministic cache safely.
        _save_cache(centers, path)
        print(f"Cached FPS centers ({split}): {path}", flush=True)
    if centers.shape != (len(coordinates), count) or centers.dtype != torch.int64:
        raise ValueError(f"Invalid FPS cache: {path}")
    if bool(((centers < 0) | (centers >= coordinates.shape[1])).any()):
        raise ValueError(f"FPS cache contains invalid point indices: {path}")
    decoder_rows = None
    if str(config.get("model", {}).get("decoder_source_mode", "full")).lower() == "centers":
        radius = resolve_decoder_radius(config)
        cap = int(config["model"]["max_neighbors"])
        key = hashlib.sha256(f"decoder_v1:{digest.hexdigest()}:{radius}:{cap}".encode()).hexdigest()
        decoder_path = path.parent / f"elasticity_center_decoder_{key}.pt"
        if decoder_path.is_file():
            decoder_rows = torch.load(decoder_path, map_location="cpu", weights_only=True)
        else:
            print(f"Preparing query-to-center radius graphs ({split})...", flush=True)
            decoder_rows = torch.from_numpy(np.stack([
                center_decoder_rows(points, row.numpy(), radius, cap)
                for points, row in zip(coordinates, centers, strict=True)
            ]))
            _save_cache(decoder_rows, decoder_path)
        expected = (len(coordinates), coordinates.shape[1], min(cap, count))
        if decoder_rows.shape != expected or decoder_rows.dtype != torch.int16:
            raise ValueError(f"Invalid decoder graph cache: {decoder_path}")
        if bool(((decoder_rows < -1) | (decoder_rows >= count)).any()):
            raise ValueError(f"Decoder cache indices must address retained centers: {decoder_path}")
        degrees = (decoder_rows >= 0).sum(-1)
        print(
            f"Center-only decoder ({split}): centers={count}, radius={radius:.8g}, "
            f"neighbors={float(degrees.float().mean()):.2f}, "
            f"empty_query_rows={int((degrees == 0).sum())}/{degrees.numel()}", flush=True,
        )
    return ElasticityDataset(
        processed[split], source_center_indices=centers,
        decoder_neighbor_indices=decoder_rows,
    )


def source_centers(config: dict, coordinates: torch.Tensor, cached=None, *, sampler=None):
    """Select cached FPS centers or seeded random centers for the batch."""
    if str(config["sampling"].get("center_policy", "random")).lower() == "fps":
        if cached is None:
            raise ValueError("FPS center policy requires cached per-geometry dataset centers")
        return cached
    if sampler is not None:
        return sampler.sample(coordinates.shape[0]).to(coordinates.device)
    return fixed_indices(
        coordinates.shape[0], coordinates.shape[1],
        int(config["sampling"]["source_centers_per_field"]),
        seed=int(config["experiment"]["seed"]) + 67_003,
        device=coordinates.device,
    )

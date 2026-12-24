"""Model-specific geometry caches for the point-cloud scaling benchmark.

The common archive contains only coordinates and output queries. No model
loads another model's unused graphs onto its GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from .adapters.base import ProfileBatch
from .config import point_count, resolve_model_settings, resolve_path


PLT_MODELS = {"plt_center_compress", "plt_center_compress_fixed_centers"}


@dataclass(frozen=True)
class CenterCompressBatch(ProfileBatch):
    center_neighbors: torch.Tensor
    center_global_source_indices: torch.Tensor
    graph_statistics: torch.Tensor


def _signature(spec) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _common_spec(config, scale):
    p = config["profile"]
    return dict(version=1, scale=scale, **{
        key: p[key] for key in (
            "seed", "base_points", "base_shape", "query_points", "jitter_fraction"
        )
    })


def _path(config, scale):
    return resolve_path(config["profile"]["cloud_cache_root"]) / f"scale_{scale:03d}.npz"


def _check(path, signature):
    with np.load(path, allow_pickle=False) as data:
        if "signature" not in data or str(data["signature"].item()) != signature:
            raise ValueError(f"Stale or incompatible cloud cache {path}; use a new cache root or explicitly prepare --overwrite")


def _save(path, signature, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, signature=np.asarray(signature), **arrays)
    temporary.replace(path)


def prepare_common(config, scale, *, overwrite=False):
    from .clouds import grid_shape

    path = _path(config, scale)
    signature = _signature(_common_spec(config, scale))
    if path.is_file() and not overwrite:
        _check(path, signature)
        return path
    p = config["profile"]
    shape = grid_shape(tuple(p["base_shape"]), scale)
    n = point_count(config, scale)
    if shape[0] * shape[1] != n:
        raise ValueError("base_shape and base_points are inconsistent")
    rng = np.random.default_rng(int(p["seed"]) + 10_007 * scale)
    x, y = np.meshgrid(np.arange(shape[0], dtype=np.float32),
                       np.arange(shape[1], dtype=np.float32), indexing="ij")
    jitter = float(p["jitter_fraction"])
    x = (x + .5 + rng.uniform(-jitter, jitter, shape)) / shape[0]
    y = (y + .5 + rng.uniform(-jitter, jitter, shape)) / shape[1]
    coordinates = np.stack((x, y), -1).reshape(-1, 2).astype(np.float32)
    coordinates = coordinates[rng.permutation(n)]
    queries = rng.choice(n, int(p["query_points"]), replace=False).astype(np.int32)
    _save(path, signature, coordinates=coordinates, query_indices=queries)
    return path


def _reference_center_count(config, scale):
    counts = [int(config["profile"]["source_centers"])]
    for name in config["_enabled_models"]:
        settings = resolve_model_settings(config, name, scale)
        if name in PLT_MODELS:
            counts.append(int(settings["source_centers"]))
        elif name == "upt":
            counts.append(int(settings["supernodes"]))
    return max(counts)


def _graph_spec(config, scale, name):
    s = resolve_model_settings(config, name, scale)
    keys = (("source_centers", "global_source_points", "max_neighbors", "center_max_neighbors",
             "decoder_max_neighbors", "radius", "decoder_radius") if name in PLT_MODELS
            else ("supernodes", "max_neighbors"))
    for key in keys:
        if not isinstance(s[key], (int, float)) or not np.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f"{name}.{key} must be positive and numeric")
    return dict(common=_common_spec(config, scale), model=name,
                reference_centers=_reference_center_count(config, scale),
                settings={key: s[key] for key in keys})


def _neighbors(tree, queries, sources, cap, radius):
    """Capped nearest neighbors, with physical-radius diagnostics, in chunks."""
    cap = min(int(cap), len(sources))
    if cap < 1:
        raise ValueError("neighbor caps must be positive")
    indices = np.empty((len(queries), cap), dtype=np.int32)
    degrees = np.empty(len(queries), dtype=np.int64)
    truncated = 0
    covered = np.zeros(len(sources), dtype=bool)
    for start in range(0, len(queries), 1024):
        q = queries[start:start + 1024]
        _, ids = tree.query(q, k=cap, workers=-1)
        ids = np.asarray(ids).reshape(len(q), cap)
        if radius is None:
            valid = np.ones_like(ids, dtype=bool)
        else:
            # Use the same float32 distance convention as the online geometry.
            relative = (sources[ids] - q[:, None]) / np.float32(radius)
            valid = np.linalg.norm(relative, axis=-1) <= 1
            counts = tree.query_ball_point(q, float(radius), return_length=True, workers=-1)
            truncated += int(np.count_nonzero(counts > cap))
        indices[start:start + len(q)] = ids
        degrees[start:start + len(q)] = valid.sum(axis=1)
        covered[ids[valid]] = True
    statistics = np.asarray([degrees.sum(), degrees.mean(), np.mean(degrees == 0),
                             truncated / len(queries), covered.mean()], dtype=np.float64)
    return indices, statistics


def prepare_graph(config, scale, name, *, overwrite=False):
    common = prepare_common(config, scale)
    if name not in PLT_MODELS | {"upt"}:
        return common
    path = common.parent / name / common.name
    signature = _signature(_graph_spec(config, scale, name))
    if path.is_file() and not overwrite:
        _check(path, signature)
        return path
    s = resolve_model_settings(config, name, scale)
    seed = int(config["profile"]["seed"]) + 10_007 * scale
    with np.load(common, allow_pickle=False) as data:
        coords, queries = data["coordinates"], data["query_indices"]
    n = len(coords)
    reference_count = _reference_center_count(config, scale)
    if reference_count > n:
        raise ValueError("center/supernode count exceeds the input point count")
    reference = np.random.default_rng(seed + 31_337).choice(n, reference_count, replace=False)
    nc = int(s["supernodes"] if name == "upt" else s["source_centers"])
    centers = reference[:nc].astype(np.int32)
    fine, fine_stats = _neighbors(cKDTree(coords), coords[centers], coords,
                                  s["max_neighbors"], None if name == "upt" else s["radius"])
    arrays = dict(source_center_indices=centers, source_neighbors=fine)
    if name in PLT_MODELS:
        ng = int(s["global_source_points"])
        if ng < 1 or ng > min(n, nc):
            raise ValueError("global_source_points must fit both fine and center populations")
        center_coords = coords[centers]
        tree = cKDTree(center_coords)
        coarse, coarse_stats = _neighbors(tree, center_coords, center_coords,
                                           s["center_max_neighbors"], s["decoder_radius"])
        cross, cross_stats = _neighbors(tree, coords[queries], center_coords,
                                         s["decoder_max_neighbors"], s["decoder_radius"])
        arrays.update(
            center_neighbors=coarse, query_neighbors=cross,
            global_source_indices=np.random.default_rng(seed + 59_021).choice(n, ng, replace=False).astype(np.int32),
            center_global_source_indices=np.random.default_rng(seed + 71_033).choice(nc, ng, replace=False).astype(np.int32),
            graph_statistics=np.stack((fine_stats, coarse_stats, cross_stats)),
        )
    else:
        arrays["graph_statistics"] = fine_stats[None]
    _save(path, signature, **arrays)
    return path


def load_batch(config, scale, name, *, prepare=True):
    if name is None:
        raise ValueError("The center-compress profile requires an explicit model_name")
    common = prepare_common(config, scale) if prepare else _path(config, scale)
    _check(common, _signature(_common_spec(config, scale)))
    with np.load(common, allow_pickle=False) as data:
        coords = torch.from_numpy(data["coordinates"])[None]
        queries = torch.from_numpy(data["query_indices"].astype(np.int64))[None]
    empty = torch.empty((1, 0), dtype=torch.long)
    empty_graph = torch.empty((1, 0, 0), dtype=torch.long)
    extra = dict(source_center_indices=empty, global_source_indices=empty,
                 source_neighbors=empty_graph, query_neighbors=empty_graph,
                 upt_center_indices=empty, upt_neighbors=empty_graph,
                 center_neighbors=empty_graph, center_global_source_indices=empty,
                 graph_statistics=torch.empty((0, 5), dtype=torch.float64))
    if name in PLT_MODELS | {"upt"}:
        path = prepare_graph(config, scale, name) if prepare else common.parent / name / common.name
        _check(path, _signature(_graph_spec(config, scale, name)))
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if key == "signature":
                    continue
                if key == "graph_statistics":
                    extra[key] = torch.from_numpy(data[key])
                    continue
                dest = ({"source_center_indices": "upt_center_indices", "source_neighbors": "upt_neighbors"}
                        .get(key, key) if name == "upt" else key)
                extra[dest] = torch.from_numpy(data[key].astype(np.int64))[None]
    x, y = coords[..., 0], coords[..., 1]
    features = torch.stack((torch.sin(2 * torch.pi * x), torch.cos(2 * torch.pi * y),
                            torch.sin(2 * torch.pi * (x + y)), x * y), -1)
    channels = int(config["profile"]["input_channels"])
    if channels > 4 or channels < 1:
        raise ValueError("the deterministic field generator supports 1 to 4 input channels")
    q = coords[:, queries[0]]
    target = torch.sin(3 * torch.pi * q[..., :1]) * torch.cos(2 * torch.pi * q[..., 1:2])
    target = target.expand(-1, -1, int(config["profile"]["output_channels"])).contiguous()
    return CenterCompressBatch(
        source_coordinates=coords, source_values=features[..., :channels].contiguous(),
        source_weights=torch.full((1, coords.shape[1]), 1. / coords.shape[1]),
        query_indices=queries, target=target, **extra,
    )

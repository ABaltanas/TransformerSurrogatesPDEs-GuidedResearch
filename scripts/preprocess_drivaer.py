"""Preprocess raw DrivAerML HDF5 runs into leakage-free pools and PLT graph caches.

Performs two parallel CPU passes across all 484 valid DrivAerML cases in
``data/raw/drivaer_data/``:

Pass 1 — Split, Per-Car Subsampled Pools & Train-Only Statistics:
  - Builds a deterministic stratified split by ``cd`` (default: 384/40/60) and
    persists ``split_manifest.json``.
  - Extracts ``65,536`` uniformly subsampled surface points (coords, 4 fields,
    areas, normals) and ``65,536`` valid volume points (coords, 4 fields) per
    car into ``pools/run_<id>.npz`` (~1.8 GB total across 484 runs).
  - Accumulates exact train-only bounding-box limits and per-channel mean/std
    statistics strictly over the training split and writes ``statistical_data.json``.

Pass 2 — Offline CPU PLT Support Cloud & cKDTree Graph Cache:
  - Normalizes each car's pool into isotropic ``[0, 1]^3`` using train-only
    ``(coord_origin, coord_scale)``.
  - Constructs a hybrid ``32,768``-point support cloud (16,384 surface + 16,384
    volume) with stratified ``4,096`` FPS centers placed at indices ``0..4095``,
    physical quadrature weights, and precomputed cKDTree neighbor index tables
    for ``(r=0.05, k=32)`` and ``(r=0.06, k=48)`` saved to ``plt_cache/run_<id>.npz``.

Usage:
  python scripts/preprocess_drivaer.py \\
      --raw_dir data/raw/drivaer_data \\
      --output_dir data/processed/ds_drivaer_aero \\
      --workers 6
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.drivaer import (
    DEFAULT_PLT_GRAPH_SPECS,
    DRIVAER_CONST_REF_AREA,
    DRIVAER_Q_KIN,
    DRIVAER_U_INF,
    SURFACE_CHANNEL_NAMES,
    VOLUME_CHANNEL_NAMES,
    build_plt_hybrid_support_and_cache,
    compute_isotropic_box_params,
    load_drivaer_boundary_h5,
    load_drivaer_metadata,
    load_drivaer_volume_h5,
    normalize_coords_isotropic,
    save_json,
    stratified_cd_split,
)


def _process_pool_worker(
    args: Tuple[int, str, str, int, int, int, bool, np.ndarray],
) -> Dict[str, Any]:
    """Worker extracting per-car surface/volume pools and optional train moments."""
    (
        run_id,
        raw_dir_str,
        pools_dir_str,
        pool_surf_points,
        pool_vol_points,
        seed,
        is_train,
        cad_params,
    ) = args
    raw_dir = Path(raw_dir_str)
    pool_path = Path(pools_dir_str) / f"run_{run_id}.npz"

    boundary = load_drivaer_boundary_h5(raw_dir / f"run_{run_id}" / f"boundary_{run_id}.h5")
    volume = load_drivaer_volume_h5(raw_dir / f"run_{run_id}" / f"volume_{run_id}_filtered.h5")

    rng = np.random.default_rng(int(seed) + int(run_id) * 1009)
    n_surf_raw = len(boundary["coords"])
    n_vol_raw = len(volume["coords"])

    s_idx = rng.choice(
        n_surf_raw,
        size=min(pool_surf_points, n_surf_raw),
        replace=False,
    )
    v_idx = rng.choice(
        n_vol_raw,
        size=min(pool_vol_points, n_vol_raw),
        replace=False,
    )

    s_coords = boundary["coords"][s_idx]
    s_fields = boundary["fields"][s_idx]
    s_areas = boundary["areas"][s_idx]
    s_normals = boundary["normals"][s_idx]

    v_coords = volume["coords"][v_idx]
    v_fields = volume["fields"][v_idx]

    np.savez(
        pool_path,
        run_id=np.int32(run_id),
        surf_coords=s_coords,
        surf_fields=s_fields,
        surf_areas=s_areas,
        surf_normals=s_normals,
        vol_coords=v_coords,
        vol_fields=v_fields,
        params=np.asarray(cad_params, dtype=np.float32),
    )

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "is_train": is_train,
        "n_surf_raw": n_surf_raw,
        "n_vol_raw": n_vol_raw,
    }
    if is_train:
        s_f64 = s_fields.astype(np.float64)
        v_f64 = v_fields.astype(np.float64)
        summary["coord_min"] = np.minimum(s_coords.min(axis=0), v_coords.min(axis=0))
        summary["coord_max"] = np.maximum(s_coords.max(axis=0), v_coords.max(axis=0))
        summary["surf_count"] = len(s_f64)
        summary["surf_sum"] = s_f64.sum(axis=0)
        summary["surf_sum_sq"] = np.sum(s_f64 * s_f64, axis=0)
        summary["vol_count"] = len(v_f64)
        summary["vol_sum"] = v_f64.sum(axis=0)
        summary["vol_sum_sq"] = np.sum(v_f64 * v_f64, axis=0)

    return summary


def _process_plt_cache_worker(
    args: Tuple[int, str, str, np.ndarray, float, int, int, int, int, int],
) -> int:
    """Worker building hybrid Track-2 PLT FPS support cloud and cKDTree caches."""
    (
        run_id,
        pools_dir_str,
        cache_dir_str,
        coord_origin,
        coord_scale,
        n_surf_support,
        n_vol_support,
        n_surf_centers,
        n_vol_centers,
        seed,
    ) = args
    pool_path = Path(pools_dir_str) / f"run_{run_id}.npz"
    cache_path = Path(cache_dir_str) / f"run_{run_id}.npz"

    with np.load(pool_path) as data:
        surf_coords = data["surf_coords"]
        surf_areas = data["surf_areas"]
        vol_coords = data["vol_coords"]

    surf_norm = normalize_coords_isotropic(surf_coords, coord_origin, coord_scale)
    vol_norm = normalize_coords_isotropic(vol_coords, coord_origin, coord_scale)

    cache_payload = build_plt_hybrid_support_and_cache(
        surf_coords_norm=surf_norm,
        surf_areas=surf_areas,
        vol_coords_norm=vol_norm,
        n_surf_support=n_surf_support,
        n_vol_support=n_vol_support,
        n_surf_centers=n_surf_centers,
        n_vol_centers=n_vol_centers,
        graph_specs=DEFAULT_PLT_GRAPH_SPECS,
        seed=int(seed) + int(run_id) * 313,
    )
    np.savez(cache_path, **cache_payload)
    return run_id


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for DrivAerML preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess DrivAerML HDF5 runs into pools, stats, and PLT caches."
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "drivaer_data",
        help="Path to raw DrivAerML HDF5 directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ds_drivaer_aero",
        help="Output directory for pools, PLT caches, manifest, and statistical_data.json.",
    )
    parser.add_argument("--n_train", type=int, default=384, help="Training split size.")
    parser.add_argument("--n_val", type=int, default=40, help="Validation split size.")
    parser.add_argument("--n_test", type=int, default=60, help="Locked test split size.")
    parser.add_argument("--n_bins", type=int, default=10, help="Stratification quantile bins.")
    parser.add_argument(
        "--pool_surf_points",
        type=int,
        default=65536,
        help="Subsampled surface pool size per car.",
    )
    parser.add_argument(
        "--pool_vol_points",
        type=int,
        default=65536,
        help="Subsampled valid volume pool size per car.",
    )
    parser.add_argument(
        "--plt_surf_support",
        type=int,
        default=16384,
        help="Surface support points in PLT hybrid cloud.",
    )
    parser.add_argument(
        "--plt_vol_support",
        type=int,
        default=16384,
        help="Volume support points in PLT hybrid cloud.",
    )
    parser.add_argument(
        "--plt_surf_centers",
        type=int,
        default=2048,
        help="Surface FPS centers in PLT hybrid cloud.",
    )
    parser.add_argument(
        "--plt_vol_centers",
        type=int,
        default=2048,
        help="Volume FPS centers in PLT hybrid cloud.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel CPU workers.")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed.")
    return parser.parse_args()


def main() -> None:
    """Execute full DrivAerML preprocessing pipeline."""
    args = parse_args()
    t0 = time.perf_counter()

    output_dir = args.output_dir.resolve()
    pools_dir = output_dir / "pools"
    cache_dir = output_dir / "plt_cache"
    pools_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Discovering valid DrivAerML runs in {args.raw_dir}...")
    valid_ids, force_map, param_map, param_names = load_drivaer_metadata(args.raw_dir)
    print(f"      Found {len(valid_ids)} complete runs with boundary+volume HDF5 & metadata.")

    splits = stratified_cd_split(
        run_ids=valid_ids,
        force_map=force_map,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        n_bins=args.n_bins,
        seed=args.seed,
    )
    train_set = set(splits["train"])
    print(
        f"      Stratified split (seed={args.seed}, bins={args.n_bins}): "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )

    # Pass 1: Extract pools & accumulate train-only stats
    print(
        f"[2/3] Extracting per-car pools ({args.pool_surf_points} surf + "
        f"{args.pool_vol_points} vol) with {args.workers} workers..."
    )
    pool_tasks = [
        (
            rid,
            str(args.raw_dir.resolve()),
            str(pools_dir),
            int(args.pool_surf_points),
            int(args.pool_vol_points),
            int(args.seed),
            rid in train_set,
            param_map[rid],
        )
        for rid in valid_ids
    ]

    coord_min = np.full(3, np.inf, dtype=np.float64)
    coord_max = np.full(3, -np.inf, dtype=np.float64)
    surf_count = 0
    surf_sum = np.zeros(4, dtype=np.float64)
    surf_sum_sq = np.zeros(4, dtype=np.float64)
    vol_count = 0
    vol_sum = np.zeros(4, dtype=np.float64)
    vol_sum_sq = np.zeros(4, dtype=np.float64)

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futures = [ex.submit(_process_pool_worker, task) for task in pool_tasks]
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            if res["is_train"]:
                coord_min = np.minimum(coord_min, res["coord_min"])
                coord_max = np.maximum(coord_max, res["coord_max"])
                surf_count += int(res["surf_count"])
                surf_sum += res["surf_sum"]
                surf_sum_sq += res["surf_sum_sq"]
                vol_count += int(res["vol_count"])
                vol_sum += res["vol_sum"]
                vol_sum_sq += res["vol_sum_sq"]
            if done % 100 == 0 or done == len(valid_ids):
                print(f"      Pools: {done}/{len(valid_ids)} ({time.perf_counter() - t0:.1f}s)")

    # Finalize train-only normalization statistics
    coord_origin, coord_scale = compute_isotropic_box_params(coord_min, coord_max, margin_ratio=0.01)

    surf_mean = surf_sum / float(surf_count)
    surf_var = np.maximum(surf_sum_sq / float(surf_count) - surf_mean ** 2, 1e-12)
    surf_std = np.sqrt(surf_var)

    vol_mean = vol_sum / float(vol_count)
    vol_var = np.maximum(vol_sum_sq / float(vol_count) - vol_mean ** 2, 1e-12)
    vol_std = np.sqrt(vol_var)

    train_params = np.stack([param_map[rid] for rid in splits["train"]], axis=0).astype(np.float64)
    param_mean = train_params.mean(axis=0)
    param_std = np.maximum(train_params.std(axis=0), 1e-6)

    stats_payload: Dict[str, Any] = {
        "dataset": "drivaer_aero_track2",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_dir": str(args.raw_dir.resolve()),
        "coord_normalization": "isotropic_unit_box",
        "coord_min_train": [float(x) for x in coord_min],
        "coord_max_train": [float(x) for x in coord_max],
        "coord_origin": [float(x) for x in coord_origin],
        "coord_scale": float(coord_scale),
        "surface_channels": list(SURFACE_CHANNEL_NAMES),
        "surface_mean": [float(x) for x in surf_mean],
        "surface_std": [float(x) for x in surf_std],
        "volume_channels": list(VOLUME_CHANNEL_NAMES),
        "volume_mean": [float(x) for x in vol_mean],
        "volume_std": [float(x) for x in vol_std],
        "param_names": param_names,
        "param_mean": [float(x) for x in param_mean],
        "param_std": [float(x) for x in param_std],
        "physics": {
            "u_inf": DRIVAER_U_INF,
            "q_kin": DRIVAER_Q_KIN,
            "const_ref_area": DRIVAER_CONST_REF_AREA,
        },
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    save_json(output_dir / "statistical_data.json", stats_payload)

    manifest_payload: Dict[str, Any] = {
        "dataset": "drivaer_aero_track2",
        "raw_dir": str(args.raw_dir.resolve()),
        "seed": int(args.seed),
        "n_bins": int(args.n_bins),
        "splits": splits,
        "forces": {str(rid): force_map[rid] for rid in valid_ids},
    }
    save_json(output_dir / "split_manifest.json", manifest_payload)
    print(
        f"      Saved statistical_data.json & split_manifest.json "
        f"(coord_origin={np.round(coord_origin, 3).tolist()}, coord_scale={coord_scale:.4f})"
    )

    # Pass 2: Precompute offline CPU PLT hybrid support cloud + FPS + cKDTree caches
    t1 = time.perf_counter()
    print(
        f"[3/3] Precomputing PLT FPS + cKDTree caches "
        f"({args.plt_surf_support}+{args.plt_vol_support} src, "
        f"{args.plt_surf_centers}+{args.plt_vol_centers} centers)..."
    )
    cache_tasks = [
        (
            rid,
            str(pools_dir),
            str(cache_dir),
            coord_origin,
            coord_scale,
            int(args.plt_surf_support),
            int(args.plt_vol_support),
            int(args.plt_surf_centers),
            int(args.plt_vol_centers),
            int(args.seed),
        )
        for rid in valid_ids
    ]

    done_cache = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futures = [ex.submit(_process_plt_cache_worker, task) for task in cache_tasks]
        for fut in as_completed(futures):
            _ = fut.result()
            done_cache += 1
            if done_cache % 100 == 0 or done_cache == len(valid_ids):
                print(
                    f"      PLT cache: {done_cache}/{len(valid_ids)} "
                    f"({time.perf_counter() - t1:.1f}s)"
                )

    print(
        f"[Done] DrivAerML preprocessing completed in {time.perf_counter() - t0:.1f}s "
        f"-> {output_dir}"
    )


if __name__ == "__main__":
    main()

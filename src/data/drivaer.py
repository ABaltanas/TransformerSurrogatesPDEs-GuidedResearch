"""DrivAerML 3D aerodynamic dataset ingestion, stratification, and caching utilities.

Provides leakage-free preprocessing for the 484-case DrivAerML HDF5 dataset:
- Stratified train/val/test partitioning by drag coefficient ``cd``
- Train-only isotropic unit-box coordinate normalization preserving aspect ratio
- Train-only per-channel standardization for surface fields (p_s, tau_x, tau_y,
  tau_z), volume fields (u_x, u_y, u_z, p_v), and 16 CAD morphing parameters
- Compact per-car subsampled point pools for fast multi-epoch GPU training
- Offline CPU farthest-point sampling (FPS) + cKDTree radius-graph cache for PLT
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy.spatial import cKDTree

DRIVAER_U_INF: float = 38.889
DRIVAER_Q_KIN: float = 0.5 * (DRIVAER_U_INF ** 2)
DRIVAER_CONST_REF_AREA: float = 2.17

SURFACE_CHANNEL_NAMES: Tuple[str, ...] = ("p_s", "tau_x", "tau_y", "tau_z")
VOLUME_CHANNEL_NAMES: Tuple[str, ...] = ("u_x", "u_y", "u_z", "p_v")

DEFAULT_PLT_GRAPH_SPECS: Tuple[Tuple[float, int], ...] = (
    (0.05, 32),
    (0.06, 48),
)


def plt_graph_cache_key(radius: float, max_neighbors: int) -> str:
    """Return canonical NPZ key name for a cached PLT neighbor table.

    Parameters
    ----------
    radius : float
        Physical normalized radius in ``[0, 1]^3``.
    max_neighbors : int
        Maximum capped neighbors per center.

    Returns
    -------
    str
        Deterministic alphanumeric key, e.g. ``'nbr_r0p0500_k32'``.
    """
    radius_tag = f"{float(radius):.4f}".replace(".", "p")
    return f"nbr_r{radius_tag}_k{int(max_neighbors)}"


def load_drivaer_metadata(
    raw_dir: Path,
) -> Tuple[List[int], Dict[int, Dict[str, float]], Dict[int, np.ndarray], List[str]]:
    """Discover valid DrivAerML runs and load aerodynamic forces and CAD parameters.

    Parameters
    ----------
    raw_dir : Path
        Root directory containing ``run_<id>/``, ``force_mom_all.csv``,
        ``force_mom_constref_all.csv``, and ``geo_parameters_all.csv``.

    Returns
    -------
    Tuple[List[int], Dict[int, Dict[str, float]], Dict[int, np.ndarray], List[str]]
        Tuple of ``(valid_run_ids, force_map, param_map, param_names)`` sorted
        by integer ``run_id``.

    Raises
    ------
    FileNotFoundError
        If required CSV metadata files or ``raw_dir`` do not exist.
    ValueError
        If no complete runs with both boundary and volume HDF5 files are found.
    """
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        raise FileNotFoundError(f"DrivAerML raw directory not found: {raw_path}")

    force_all_path = raw_path / "force_mom_all.csv"
    force_const_path = raw_path / "force_mom_constref_all.csv"
    geo_params_path = raw_path / "geo_parameters_all.csv"
    for required in (force_all_path, force_const_path, geo_params_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing DrivAerML metadata file: {required}")

    force_all: Dict[int, Dict[str, float]] = {}
    with open(force_all_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = int(row["run"].strip())
            force_all[rid] = {
                "cd": float(row["cd"]),
                "cl": float(row["cl"]),
                "clf": float(row["clf"]),
                "clr": float(row["clr"]),
                "cs": float(row["cs"]),
            }

    force_const: Dict[int, Dict[str, float]] = {}
    with open(force_const_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = int(row["run"].strip())
            force_const[rid] = {
                "cd_constref": float(row["cd"]),
                "cl_constref": float(row["cl"]),
            }

    param_map: Dict[int, np.ndarray] = {}
    param_names: List[str] = []
    with open(geo_params_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or len(reader.fieldnames) < 2:
            raise ValueError(f"Malformed geo_parameters_all.csv at {geo_params_path}")
        raw_cols = [col.strip() for col in reader.fieldnames]
        run_col = reader.fieldnames[0]
        param_cols = reader.fieldnames[1:]
        param_names = [col.strip() for col in param_cols]
        for row in reader:
            rid = int(row[run_col].strip())
            vals = np.array(
                [float(row[col].strip()) for col in param_cols],
                dtype=np.float32,
            )
            param_map[rid] = vals

    valid_run_ids: List[int] = []
    force_map: Dict[int, Dict[str, float]] = {}
    for rid in sorted(force_all.keys()):
        rdir = raw_path / f"run_{rid}"
        b_path = rdir / f"boundary_{rid}.h5"
        v_path = rdir / f"volume_{rid}_filtered.h5"
        if b_path.is_file() and v_path.is_file() and rid in param_map:
            valid_run_ids.append(rid)
            entry = dict(force_all[rid])
            if rid in force_const:
                entry.update(force_const[rid])
            force_map[rid] = entry

    if not valid_run_ids:
        raise ValueError(f"No valid DrivAerML runs found under {raw_path}.")

    return valid_run_ids, force_map, param_map, param_names


def load_drivaer_boundary_h5(boundary_path: Path) -> Dict[str, np.ndarray]:
    """Load full-resolution DrivAerML surface mesh fields from ``boundary_<id>.h5``.

    Parameters
    ----------
    boundary_path : Path
        Path to ``boundary_<id>.h5``.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary containing ``coords (N, 3)``, ``fields (N, 4)`` ordered as
        ``(p_s, tau_x, tau_y, tau_z)``, ``areas (N,)``, and ``normals (N, 3)``
        as ``float32`` arrays.
    """
    with h5py.File(boundary_path, "r") as f:
        coords = np.asarray(f["coords"][:], dtype=np.float32)
        areas = np.asarray(f["areas"][:], dtype=np.float32)
        normals = np.asarray(f["normals"][:], dtype=np.float32)
        p_s = np.asarray(f["pMeanTrim"][:], dtype=np.float32)
        tau_x = np.asarray(f["wallShearStressMeanTrim_x"][:], dtype=np.float32)
        tau_y = np.asarray(f["wallShearStressMeanTrim_y"][:], dtype=np.float32)
        tau_z = np.asarray(f["wallShearStressMeanTrim_z"][:], dtype=np.float32)

    fields = np.stack([p_s, tau_x, tau_y, tau_z], axis=-1).astype(np.float32, copy=False)
    return {
        "coords": coords,
        "fields": fields,
        "areas": areas,
        "normals": normals,
    }


def load_drivaer_volume_h5(volume_path: Path) -> Dict[str, np.ndarray]:
    """Load full-resolution valid fluid volume points from ``volume_<id>_filtered.h5``.

    Filters entries strictly by the boolean ``mask`` dataset stored in the HDF5 file.

    Parameters
    ----------
    volume_path : Path
        Path to ``volume_<id>_filtered.h5``.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary containing ``coords (M, 3)`` and ``fields (M, 4)`` ordered as
        ``(u_x, u_y, u_z, p_v)`` as ``float32`` arrays.
    """
    with h5py.File(volume_path, "r") as f:
        mask = np.asarray(f["mask"][:], dtype=bool)
        coords = np.asarray(f["coords"][:], dtype=np.float32)[mask]
        vel = np.asarray(f["UMeanTrim"][:], dtype=np.float32)[mask]
        p_v = np.asarray(f["pMeanTrim"][:], dtype=np.float32)[mask]

    fields = np.concatenate([vel, p_v[:, None]], axis=-1).astype(np.float32, copy=False)
    return {
        "coords": coords,
        "fields": fields,
    }


def integrate_aerodynamic_coefficients(
    surface_fields: np.ndarray,
    areas: np.ndarray,
    normals: np.ndarray,
    q_kin: float = DRIVAER_Q_KIN,
    ref_area: float = DRIVAER_CONST_REF_AREA,
) -> Tuple[float, float]:
    """Integrate kinematic surface pressure and wall shear stress into ``(C_d, C_l)``.

    Uses the exact OpenFOAM DrivAerML sign convention verified against
    ``force_mom_constref_all.csv``:
    ``F / rho = sum_i (p_i * n_i - tau_{w,i}) * A_i``.

    Parameters
    ----------
    surface_fields : np.ndarray
        Physical surface fields of shape ``(N, 4)`` ordered as
        ``(p_s, tau_x, tau_y, tau_z)``.
    areas : np.ndarray
        Cell face areas of shape ``(N,)`` in square meters.
    normals : np.ndarray
        Unit inward surface normal vectors of shape ``(N, 3)``.
    q_kin : float, default=DRIVAER_Q_KIN
        Kinematic dynamic pressure ``0.5 * U_inf^2``.
    ref_area : float, default=DRIVAER_CONST_REF_AREA
        Reference frontal area in square meters.

    Returns
    -------
    Tuple[float, float]
        Integrated ``(c_d, c_l)`` coefficients.
    """
    p_s = np.asarray(surface_fields[:, 0], dtype=np.float64)
    tau_x = np.asarray(surface_fields[:, 1], dtype=np.float64)
    tau_z = np.asarray(surface_fields[:, 3], dtype=np.float64)
    a = np.asarray(areas, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)

    fx = float(np.sum((p_s * n[:, 0] - tau_x) * a))
    fz = float(np.sum((p_s * n[:, 2] - tau_z) * a))
    denom = float(q_kin) * float(ref_area)
    return fx / denom, fz / denom


def stratified_cd_split(
    run_ids: Sequence[int],
    force_map: Dict[int, Dict[str, float]],
    n_train: int = 384,
    n_val: int = 40,
    n_test: int = 60,
    n_bins: int = 10,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Create a deterministic train/val/test split stratified by drag coefficient ``cd``.

    Parameters
    ----------
    run_ids : Sequence[int]
        Valid DrivAerML integer run IDs.
    force_map : Dict[int, Dict[str, float]]
        Mapping from ``run_id`` to force metrics containing ``'cd'``.
    n_train : int, default=384
        Number of training cases.
    n_val : int, default=40
        Number of validation cases.
    n_test : int, default=60
        Number of locked test cases.
    n_bins : int, default=10
        Number of drag-coefficient quantile strata.
    seed : int, default=42
        Random seed controlling within-stratum shuffling.

    Returns
    -------
    Dict[str, List[int]]
        Dictionary with sorted ``'train'``, ``'val'``, and ``'test'`` run ID lists.

    Raises
    ------
    ValueError
        If ``n_train + n_val + n_test != len(run_ids)``.
    """
    ids = list(run_ids)
    total = len(ids)
    if n_train + n_val + n_test != total:
        raise ValueError(
            f"Split counts ({n_train} + {n_val} + {n_test} = {n_train + n_val + n_test}) "
            f"must equal total valid runs ({total})."
        )

    rng = np.random.default_rng(int(seed))
    sorted_by_cd = sorted(ids, key=lambda r: (force_map[r]["cd"], r))
    effective_bins = max(1, min(int(n_bins), total))
    strata = np.array_split(np.array(sorted_by_cd, dtype=np.int64), effective_bins)

    val_frac = n_val / float(total)
    test_frac = n_test / float(total)

    train_ids: List[int] = []
    val_ids: List[int] = []
    test_ids: List[int] = []

    val_remainders: List[Tuple[float, int]] = []
    test_remainders: List[Tuple[float, int]] = []
    val_alloc: List[int] = []
    test_alloc: List[int] = []

    for b_idx, stratum in enumerate(strata):
        sz = len(stratum)
        v_exact = sz * val_frac
        t_exact = sz * test_frac
        v_cnt = int(np.floor(v_exact))
        t_cnt = int(np.floor(t_exact))
        val_alloc.append(v_cnt)
        test_alloc.append(t_cnt)
        val_remainders.append((v_exact - v_cnt, b_idx))
        test_remainders.append((t_exact - t_cnt, b_idx))

    # Distribute remaining val and test slots via largest-remainder method
    val_rem = n_val - sum(val_alloc)
    for _, b_idx in sorted(val_remainders, key=lambda x: (-x[0], x[1]))[:val_rem]:
        val_alloc[b_idx] += 1

    test_rem = n_test - sum(test_alloc)
    for _, b_idx in sorted(test_remainders, key=lambda x: (-x[0], x[1]))[:test_rem]:
        test_alloc[b_idx] += 1

    for b_idx, stratum in enumerate(strata):
        perm = rng.permutation(stratum)
        v_cnt = val_alloc[b_idx]
        t_cnt = test_alloc[b_idx]
        val_ids.extend(int(x) for x in perm[:v_cnt])
        test_ids.extend(int(x) for x in perm[v_cnt : v_cnt + t_cnt])
        train_ids.extend(int(x) for x in perm[v_cnt + t_cnt :])

    assert len(train_ids) == n_train
    assert len(val_ids) == n_val
    assert len(test_ids) == n_test
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0

    return {
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
    }


def farthest_point_sample(
    coords: np.ndarray,
    num_samples: int,
    seed: int = 0,
) -> np.ndarray:
    """Select ``num_samples`` spatially well-distributed points via greedy FPS.

    Parameters
    ----------
    coords : np.ndarray
        Point coordinates of shape ``(N, 3)``.
    num_samples : int
        Number of centers to sample (``1 <= num_samples <= N``).
    seed : int, default=0
        Deterministic seed for selecting the initial point.

    Returns
    -------
    np.ndarray
        Selected integer indices of shape ``(num_samples,)`` with dtype ``int64``.
    """
    pts = np.asarray(coords, dtype=np.float32)
    n_pts = int(pts.shape[0])
    if num_samples <= 0 or num_samples > n_pts:
        raise ValueError(
            f"num_samples must be in [1, {n_pts}], got {num_samples}."
        )
    if num_samples == n_pts:
        return np.arange(n_pts, dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    selected = np.empty(num_samples, dtype=np.int64)
    min_dist_sq = np.full(n_pts, np.inf, dtype=np.float32)
    farthest = int(rng.integers(0, n_pts))

    for i in range(num_samples):
        selected[i] = farthest
        diff = pts - pts[farthest]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_dist_sq, dist_sq, out=min_dist_sq)
        min_dist_sq[farthest] = -1.0
        farthest = int(np.argmax(min_dist_sq))

    return selected


def build_plt_hybrid_support_and_cache(
    surf_coords_norm: np.ndarray,
    surf_areas: np.ndarray,
    vol_coords_norm: np.ndarray,
    n_surf_support: int = 16384,
    n_vol_support: int = 16384,
    n_surf_centers: int = 2048,
    n_vol_centers: int = 2048,
    graph_specs: Sequence[Tuple[float, int]] = DEFAULT_PLT_GRAPH_SPECS,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Build hybrid Track-2 surface+volume support cloud and PLT cKDTree caches.

    Orders the ``N_src = n_surf_support + n_vol_support`` support points so that
    indices ``[0 .. N_c - 1]`` are the exact stratified FPS centers
    (``n_surf_centers`` surface + ``n_vol_centers`` volume). Because center
    indices are ``0..N_c-1``, cached ``source_neighbor_indices`` only require
    shape ``(N_c, K)`` while indexing into all ``N_src`` support nodes.

    Parameters
    ----------
    surf_coords_norm : np.ndarray
        Normalized surface pool coordinates in ``[0, 1]^3``, shape ``(N_s, 3)``.
    surf_areas : np.ndarray
        Positive physical cell areas for the surface pool, shape ``(N_s,)``.
    vol_coords_norm : np.ndarray
        Normalized volume pool coordinates in ``[0, 1]^3``, shape ``(N_v, 3)``.
    n_surf_support : int, default=16384
        Number of surface points retained in the PLT support cloud.
    n_vol_support : int, default=16384
        Number of volume points retained in the PLT support cloud.
    n_surf_centers : int, default=2048
        Number of FPS centers drawn from surface support points.
    n_vol_centers : int, default=2048
        Number of FPS centers drawn from volume support points.
    graph_specs : Sequence[Tuple[float, int]], default=DEFAULT_PLT_GRAPH_SPECS
        Sequence of ``(radius, max_neighbors)`` specs to precompute via cKDTree.
    seed : int, default=42
        Deterministic per-car seed for support subsampling and FPS init.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary containing ``source_coords (N_src, 3)``,
        ``source_values (N_src, 1)`` (1.0=surface, 0.0=volume),
        ``source_weights (N_src,)`` (strictly positive, summing to 1.0),
        ``n_centers`` scalar array, and one ``int32 (N_c, K)`` neighbor index
        array per entry in ``graph_specs``.
    """
    rng = np.random.default_rng(int(seed))
    s_idx = rng.choice(len(surf_coords_norm), size=n_surf_support, replace=False)
    v_idx = rng.choice(len(vol_coords_norm), size=n_vol_support, replace=False)

    s_coords = np.asarray(surf_coords_norm[s_idx], dtype=np.float32)
    s_areas = np.maximum(np.asarray(surf_areas[s_idx], dtype=np.float64), 1e-12)
    v_coords = np.asarray(vol_coords_norm[v_idx], dtype=np.float32)

    s_center_local = farthest_point_sample(s_coords, n_surf_centers, seed=seed + 1)
    v_center_local = farthest_point_sample(v_coords, n_vol_centers, seed=seed + 2)

    s_is_center = np.zeros(n_surf_support, dtype=bool)
    s_is_center[s_center_local] = True
    s_rest_local = np.flatnonzero(~s_is_center)

    v_is_center = np.zeros(n_vol_support, dtype=bool)
    v_is_center[v_center_local] = True
    v_rest_local = np.flatnonzero(~v_is_center)

    # Order: [surf_centers, vol_centers, surf_rest, vol_rest]
    # => indices [0 .. n_surf_centers + n_vol_centers - 1] are the exact FPS centers
    s_weights_all = (0.5 * s_areas / np.sum(s_areas)).astype(np.float32)
    v_weights_all = np.full(
        n_vol_support, 0.5 / float(n_vol_support), dtype=np.float32
    )

    source_coords = np.concatenate(
        [
            s_coords[s_center_local],
            v_coords[v_center_local],
            s_coords[s_rest_local],
            v_coords[v_rest_local],
        ],
        axis=0,
    ).astype(np.float32, copy=False)

    source_values = np.concatenate(
        [
            np.ones((n_surf_centers, 1), dtype=np.float32),
            np.zeros((n_vol_centers, 1), dtype=np.float32),
            np.ones((len(s_rest_local), 1), dtype=np.float32),
            np.zeros((len(v_rest_local), 1), dtype=np.float32),
        ],
        axis=0,
    )

    source_weights = np.concatenate(
        [
            s_weights_all[s_center_local],
            v_weights_all[v_center_local],
            s_weights_all[s_rest_local],
            v_weights_all[v_rest_local],
        ],
        axis=0,
    ).astype(np.float32, copy=False)

    n_centers = int(n_surf_centers + n_vol_centers)
    n_sources = int(source_coords.shape[0])
    center_coords = source_coords[:n_centers]

    tree = cKDTree(source_coords)
    payload: Dict[str, np.ndarray] = {
        "source_coords": source_coords,
        "source_values": source_values,
        "source_weights": source_weights,
        "n_centers": np.array(n_centers, dtype=np.int32),
    }

    for radius, max_neighbors in graph_specs:
        dists, nbr_idx = tree.query(
            center_coords,
            k=int(max_neighbors),
            distance_upper_bound=float(radius),
            workers=1,
        )
        if nbr_idx.ndim == 1:
            nbr_idx = nbr_idx[:, None]
            dists = dists[:, None]
        invalid = (~np.isfinite(dists)) | (nbr_idx >= n_sources)
        nbr_arr = np.where(invalid, -1, nbr_idx).astype(np.int32)
        payload[plt_graph_cache_key(radius, max_neighbors)] = nbr_arr

    return payload


def compute_isotropic_box_params(
    coord_min: np.ndarray,
    coord_max: np.ndarray,
    margin_ratio: float = 0.01,
) -> Tuple[np.ndarray, float]:
    """Compute isotropic bounding-box origin and scalar span mapping into ``[0, 1]^3``.

    Parameters
    ----------
    coord_min : np.ndarray
        Component-wise minimum coordinate across training cases, shape ``(3,)``.
    coord_max : np.ndarray
        Component-wise maximum coordinate across training cases, shape ``(3,)``.
    margin_ratio : float, default=0.01
        Fractional safety padding added around the box so unseen val/test points
        remain strictly inside ``[0, 1]^3``.

    Returns
    -------
    Tuple[np.ndarray, float]
        ``(origin, scale)`` such that ``coords_norm = (coords - origin) / scale``.
    """
    c_min = np.asarray(coord_min, dtype=np.float64)
    c_max = np.asarray(coord_max, dtype=np.float64)
    raw_span = float(np.max(c_max - c_min))
    pad = max(raw_span * float(margin_ratio), 1e-4)
    origin = (c_min - pad).astype(np.float32)
    scale = float(raw_span + 2.0 * pad)
    return origin, scale


def normalize_coords_isotropic(
    coords: np.ndarray,
    origin: Sequence[float],
    scale: float,
    clip_unit_box: bool = True,
) -> np.ndarray:
    """Apply isotropic unit-box normalization ``(coords - origin) / scale``.

    Parameters
    ----------
    coords : np.ndarray
        Physical 3D coordinates of shape ``(..., 3)``.
    origin : Sequence[float]
        3-element box origin vector.
    scale : float
        Positive scalar isotropic length scale.
    clip_unit_box : bool, default=True
        If True, clip output strictly to ``[0.0, 1.0]`` to guarantee
        compatibility with PLT's ``BoxDomain.unit(3, periodic=False)``.

    Returns
    -------
    np.ndarray
        Normalized ``float32`` coordinates of matching shape.
    """
    orig = np.asarray(origin, dtype=np.float32)
    normed = (np.asarray(coords, dtype=np.float32) - orig) / np.float32(scale)
    if clip_unit_box:
        normed = np.clip(normed, 0.0, 1.0)
    return normed.astype(np.float32, copy=False)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON dictionary to disk with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)

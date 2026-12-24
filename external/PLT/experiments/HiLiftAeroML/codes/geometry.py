"""Offline capped searches and exact active-source reduction before GPU upload."""
from __future__ import annotations

import hashlib
import json
import zlib

import numpy as np
from scipy.spatial import cKDTree

from experiments.common.fps import farthest_point_indices
from .config import decoder_radius, path
from .prepare_data import native_directory, native_contract
from .fields import target_file


def case_seed(c, case, offset=0):
    return (int(c['experiment']['seed']) + zlib.crc32(case.encode()) + offset) % 2**32


def support_contract(c):
    return {'version': 1, 'native': native_contract(c), 'seed': c['experiment']['seed'],
            'sampling': {k: c['sampling'][k] for k in ['source_points_per_field',
                         'source_centers_per_field', 'global_source_points_per_field', 'center_policy']},
            'radius': c['model']['radius'], 'decoder_radius': c['model']['decoder_radius'],
            'max_neighbors': c['model']['max_neighbors']}


def support_directory(c, case):
    digest = hashlib.sha256(json.dumps(support_contract(c), sort_keys=True).encode()).hexdigest()[:16]
    return path(c['data']['processed_root']) / 'support' / digest / case


def native_arrays(c, case):
    root = native_directory(c, case)
    info = json.loads((root / 'metadata.json').read_text())
    if info['contract'] != native_contract(c):
        raise ValueError('Native cache does not match the data contract')
    xyz = np.load(root / 'coordinates.npy', mmap_mode='r', allow_pickle=False)
    cp = np.load(root / target_file(c), mmap_mode='r', allow_pickle=False)
    weights = np.load(path(c['data']['raw_root']) / case / f'boundary_dual_area_{case}.npy',
                      mmap_mode='r', allow_pickle=False)
    count = info['native_points']
    shape = (count,)
    if xyz.shape != (count, 3) or cp.shape != shape or weights.shape != (count,):
        raise ValueError('Mismatched native row arrays')
    return xyz, cp, weights


def positive_support_rows(weights, count, rng):
    """Uniform without replacement over positive-area native rows.

    Zero-area native points have no quadrature mass. They stay in the final
    query set but cannot be centers or keys. Avoid an N-row permutation when
    the requested source subset is small relative to the native mesh.
    """
    if count == 'all':
        return np.flatnonzero(weights > 0)
    count = int(count)
    if count > len(weights):
        raise ValueError('Requested support exceeds native row count')
    draw = min(len(weights), count + max(4096, count // 100))
    while True:
        ids = rng.choice(len(weights), size=draw, replace=False)
        positive = ids[weights[ids] > 0]
        if len(positive) >= count:
            return np.sort(positive[:count])
        if draw == len(weights):
            raise ValueError('Not enough positive-area points for requested support')
        draw = min(len(weights), draw * 2)


def neighbor_rows(tree, queries, *, radius, cap):
    _, ids = tree.query(queries, k=cap, distance_upper_bound=radius, workers=1)
    ids = np.asarray(ids).reshape(len(queries), cap)
    return np.where(ids < tree.n, ids, -1).astype(np.int32)


def prepare_support(c, case):
    output = support_directory(c, case)
    ready = output / 'metadata.json'
    if ready.is_file():
        info = json.loads(ready.read_text())
        if info['contract'] != support_contract(c):
            raise ValueError('Support-cache contract mismatch')
        return output
    xyz, _, weights = native_arrays(c, case)
    rng = np.random.default_rng(case_seed(c, case))
    ids = positive_support_rows(weights, c['sampling']['source_points_per_field'], rng)
    points = np.asarray(xyz[ids])
    count = c['sampling']['source_centers_per_field']
    if count > len(points) or c['sampling']['global_source_points_per_field'] > len(points):
        raise ValueError('More centers/global sources than input support')
    print(f'{case}: exact FPS, {count:,} centers from {len(points):,} input points', flush=True)
    centers = farthest_point_indices(points, count, seed=case_seed(c, case, 101))
    global_ids = rng.choice(len(points), size=c['sampling']['global_source_points_per_field'], replace=False)
    cap = c['model']['max_neighbors']
    tree = cKDTree(points)
    rows = neighbor_rows(tree, points[centers], radius=c['model']['radius'], cap=cap)
    del tree
    center_radius = decoder_radius(c, len(points))
    cc = points[centers]
    center_rows = neighbor_rows(cKDTree(cc), cc, radius=center_radius, cap=cap)
    # The complete graph support is searched first. Only then gather its union.
    # This is exact for the current source/global operators, not subsampling
    # the neighbors of a compacted cloud after the fact.
    active = np.unique(np.concatenate([rows[rows >= 0], centers, global_ids]))
    remapped = np.where(rows >= 0, np.searchsorted(active, rows.clip(min=0)), -1).astype(np.int32)
    output.mkdir(parents=True, exist_ok=True)
    arrays = dict(active_native_ids=ids[active], source_native_ids=ids,
                  coordinates=points[active], weights=np.asarray(weights[ids[active]]),
                  source_rows=remapped, center_rows=center_rows,
                  centers=np.searchsorted(active, centers).astype(np.int64),
                  global_indices=np.searchsorted(active, global_ids).astype(np.int64))
    for name, array in arrays.items():
        np.save(output / f'{name}.npy', array, allow_pickle=False)
    info = {'case_id': case, 'contract': support_contract(c), 'native_points': len(xyz),
            'source_support_points': len(points), 'active_source_points': len(active),
            'centers': count, 'decoder_radius': center_radius,
            'source_mean_neighbors': float((rows >= 0).sum(1).mean()),
            'center_mean_neighbors': float((center_rows >= 0).sum(1).mean()),
            'zero_area_native_rows_excluded_from_support': True}
    ready.write_text(json.dumps(info, indent=2) + '\n')
    print(f'{case}: {len(active):,} active sources, decoder radius={center_radius:.6g}', flush=True)
    return output


def load_support(c, case):
    root = support_directory(c, case)
    info = json.loads((root / 'metadata.json').read_text())
    if info['contract'] != support_contract(c):
        raise ValueError('Support metadata mismatch. Run prepare_data.')
    arrays = {name: np.load(root / f'{name}.npy', allow_pickle=False)
              for name in ('coordinates', 'weights', 'source_rows', 'center_rows', 'centers', 'global_indices')}
    return arrays, info

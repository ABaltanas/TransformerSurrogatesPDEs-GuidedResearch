"""Offline uniform center sampling/kNN on the shared scaling clouds."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.spatial import cKDTree
import torch

from .adapters.base import ProfileBatch
from .center_compress_clouds import (
    _check, _common_spec, _path, _save, _signature, load_batch as load_common,
    prepare_common,
)
from .config import point_count, resolve_model_settings


@dataclass(frozen=True)
class AeroJEPABatch(ProfileBatch):
    context_centers: torch.Tensor
    context_clusters: torch.Tensor
    context_knn: torch.Tensor
    target_centers: torch.Tensor
    target_clusters: torch.Tensor
    target_knn: torch.Tensor
    predictor_knn: torch.Tensor
    decoder_knn: torch.Tensor
    coverage_counts: torch.Tensor


def _spec(config, scale):
    s = resolve_model_settings(config, 'aerojepa', scale)
    keys = ('tokens', 'cluster_size', 'encoder_neighbors', 'predictor_neighbors', 'decoder_neighbors')
    if any(not isinstance(s[key], int) or s[key] < 1 for key in keys):
        raise ValueError('AeroJEPA token and neighbor counts must be positive integers')
    policy = s.get('center_policy', 'uniform_without_replacement')
    if policy != 'uniform_without_replacement':
        raise ValueError('AeroJEPA scaling center_policy must be uniform_without_replacement')
    # Upstream max_point_tokens is a capacity, not a requirement to invent
    # tokens (or labels) when the input population is smaller.
    return dict(version=3, common=_common_spec(config, scale),
                settings={key: s[key] for key in keys},
                context_tokens=min(s['tokens'], point_count(config, scale)),
                target_tokens=min(s['tokens'], int(config['profile']['query_points'])),
                target_points='shared_supervised_queries', center_policy=policy,
                context_seed_offset=31_337, target_seed_offset=97_031)


def _knn(points, queries, k):
    k = min(int(k), len(points))
    _, ids = cKDTree(points).query(queries, k=k, workers=-1)
    return np.asarray(ids, dtype=np.int32).reshape(len(queries), k)


def prepare_graph(config, scale, *, overwrite=False):
    common = prepare_common(config, scale)
    path = common.parent / 'aerojepa' / common.name
    spec = _spec(config, scale)
    signature = _signature(spec)
    if path.exists() and not overwrite:
        _check(path, signature)
        return path
    with np.load(common, allow_pickle=False) as data:
        coords = data['coordinates']
        queries = coords[data['query_indices']]
    s = spec['settings']
    nc, nt = spec['context_tokens'], spec['target_tokens']
    seed = int(config['profile']['seed']) + 10_007 * scale
    print(f'AeroJEPA scale={scale}: uniform sampling of {len(coords):,} context points to {nc:,} tokens; '
          f'{nt:,} target tokens from {len(queries):,} supervised points', flush=True)
    # Same seed and choice call as growing-center PLT/UPT. With matching
    # center counts this selects the identical physical context points.
    context = (np.arange(len(coords)) if len(coords) == nc else
               np.random.default_rng(seed + spec['context_seed_offset']).choice(len(coords), nc, replace=False))
    target = (np.arange(len(queries)) if len(queries) == nt else
              np.random.default_rng(seed + spec['target_seed_offset']).choice(len(queries), nt, replace=False))
    context_pos, target_pos = coords[context], queries[target]
    # The native tokenizer is identity when the point count fits the tokens.
    context_clusters = (context[:, None].astype(np.int32) if len(coords) == nc
                        else _knn(coords, context_pos, s['cluster_size']))
    target_clusters = (target[:, None].astype(np.int32) if len(queries) == nt
                       else _knn(queries, target_pos, s['cluster_size']))
    arrays = dict(
        context_centers=context.astype(np.int32), context_clusters=context_clusters,
        context_knn=_knn(context_pos, context_pos, s['encoder_neighbors']),
        target_centers=target.astype(np.int32), target_clusters=target_clusters,
        target_knn=_knn(target_pos, target_pos, max(s['encoder_neighbors'], s['predictor_neighbors'])),
        predictor_knn=_knn(context_pos, target_pos, s['predictor_neighbors']),
        decoder_knn=_knn(target_pos, queries, s['decoder_neighbors']),
        coverage_counts=np.asarray([np.unique(context_clusters).size,
                                    np.unique(target_clusters).size], dtype=np.int64),
    )
    _save(path, signature, **arrays)
    print(f'AeroJEPA scale={scale}: cached graphs; {arrays["coverage_counts"][0]:,} distinct context contributors', flush=True)
    return path


def load_batch(config, scale, *, prepare=True):
    path = (prepare_graph(config, scale) if prepare
            else _path(config, scale).parent / 'aerojepa' / _path(config, scale).name)
    _check(path, _signature(_spec(config, scale)))
    base = load_common(config, scale, 'aerojepa', prepare=False)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: torch.from_numpy(data[key].astype(np.int64))
                  for key in data.files if key != 'signature'}
    return AeroJEPABatch(**{f.name: getattr(base, f.name) for f in fields(ProfileBatch)}, **arrays)

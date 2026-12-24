"""Offline exact query replay and eager RAM loading, with no native reads in training.

Preparation scans bounded contiguous native blocks. Each epoch caches its
independently sampled queries, including zero-area points. Training replays
the sampling sequence and checks the cached query IDs. Full-field test data
are streamed separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid

import numpy as np
from scipy.spatial import cKDTree

from experiments.common.config import config_fingerprint
from .config import load_config, path, split_cases
from .geometry import case_seed, load_support, native_arrays, support_directory
from .prepare_data import native_directory
from .fields import field_names


def data_provenance(c, cases):
    return {case: config_fingerprint({
        'native': json.loads((native_directory(c, case) / 'metadata.json').read_text()),
        'support': json.loads((support_directory(c, case) / 'metadata.json').read_text()),
    }) for case in cases}


def cache_contract(c, splits):
    cases = splits['train'] + splits['val']
    return {
        'version': 1, 'sampler': 'numpy_pcg64_epoch_permutation_then_choice_v1',
        'numpy_version': np.__version__, 'seed': c['experiment']['seed'],
        'epochs': c['training']['epochs'],
        'training_queries': c['sampling']['query_points_per_field'],
        'validation_queries': c['evaluation']['validation_query_points'],
        'train': list(splits['train']), 'val': list(splits['val']),
        'native_points': {case: int(json.loads(
            (native_directory(c, case) / 'metadata.json').read_text())['native_points']) for case in cases},
        'data_provenance': data_provenance(c, cases),
    }


def cache_directory(c, contract):
    root = path(c['data'].get('training_cache_root', str(path(c['data']['processed_root']) / 'training_queries')))
    return root / config_fingerprint(contract)[:20]


def query_schedule(contract):
    """Exactly the draws made by the uncached trainer, including case order."""
    epochs = contract['epochs']
    cases = contract['train']
    result = {case: np.empty((epochs, min(contract['training_queries'], contract['native_points'][case])),
                            dtype=np.int64) for case in cases}
    rng = np.random.default_rng(contract['seed'])
    for epoch in range(epochs):
        for position in rng.permutation(len(cases)):
            case = cases[position]
            result[case][epoch] = rng.choice(contract['native_points'][case],
                                            result[case].shape[1], replace=False)
    return result


def _checksum(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def _atomic_json(filename, value):
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_name(f'.{filename.name}.{uuid.uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        os.replace(temporary, filename)
    finally:
        temporary.unlink(missing_ok=True)


def _save_array(filename, array):
    temporary = filename.with_name(f'.{filename.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.save(stream, array, allow_pickle=False)
        os.replace(temporary, filename)
    finally:
        temporary.unlink(missing_ok=True)
    return {'shape': list(array.shape), 'dtype': str(array.dtype),
            'nbytes': array.nbytes, 'sha256': _checksum(array)}


def _read_arrays(directory, record):
    result = {}
    for name in ('query_ids', 'query_values'):
        array = np.load(directory / f'{name}.npy', allow_pickle=False)  # Deliberately no mmap.
        expected = record['arrays'][name]
        if (list(array.shape) != expected['shape'] or str(array.dtype) != expected['dtype']
                or array.nbytes != expected['nbytes'] or _checksum(array) != expected['sha256']):
            raise ValueError(f'Training cache integrity mismatch: {directory / name}')
        result[name] = array
    return result


def gather_native_queries(c, case, ids, *, chunk_points=1048576):
    """Read native arrays in increasing contiguous blocks, scatter into draw order."""
    xyz, cp, weights = native_arrays(c, case)
    flat = ids.reshape(-1)
    if (flat < 0).any() or (flat >= len(xyz)).any():
        raise ValueError('Cached query ID outside the native field')
    order = np.argsort(flat, kind='stable')
    ordered = flat[order]
    channels = len(field_names(c))
    width = 4 + channels  # XYZ, target channels, area.
    values = np.empty((flat.size, width), dtype=np.float32)
    cursor = 0
    for start in range(0, len(xyz), chunk_points):
        stop = min(start + chunk_points, len(xyz))
        end = int(np.searchsorted(ordered, stop))
        if end > cursor:
            local = ordered[cursor:end] - start
            destination = order[cursor:end]
            # Force sequential reads into bounded RAM buffers before indexing.
            values[destination, :3] = np.array(xyz[start:stop], copy=True)[local]
            values[destination, 3:3 + channels] = np.array(cp[start:stop], copy=True).reshape(-1, channels)[local]
            values[destination, -1] = np.array(weights[start:stop], copy=True)[local]
        cursor = end
        if start == 0 or stop == len(xyz) or (start // chunk_points + 1) % 16 == 0:
            print(f'{case}: query-cache scan {stop:,}/{len(xyz):,} native rows', flush=True)
    if cursor != flat.size or not np.isfinite(values).all() or (values[:, -1] < 0).any():
        raise ValueError(f'Invalid gathered query values for {case}')
    return values.reshape(*ids.shape, width)


def prepare_training_cache(c, *, splits=None, chunk_points=1048576):
    if chunk_points < 1:
        raise ValueError('chunk_points must be positive')
    splits = split_cases(c) if splits is None else splits
    contract = cache_contract(c, splits)
    root = cache_directory(c, contract)
    root.mkdir(parents=True, exist_ok=True)
    print(f'Training query cache: {root}', flush=True)
    print(f'Planning {contract["epochs"]} epochs of exact query draws (CPU only)...', flush=True)
    schedule = query_schedule(contract)
    records = {}
    for role in ('train', 'val'):
        for index, case in enumerate(splits[role], 1):
            print(f'Preparing {role} query cache {index}/{len(splits[role])}: {case}', flush=True)
            if role == 'train':
                ids = schedule.pop(case)
            else:
                n = contract['native_points'][case]
                ids = np.sort(np.random.default_rng(case_seed(c, case, 9001)).choice(
                    n, min(n, contract['validation_queries']), replace=False))
            directory = root / case
            marker = directory / 'metadata.json'
            identity = {'contract_sha256': config_fingerprint(contract), 'case_id': case, 'role': role}
            if marker.is_file():
                record = json.loads(marker.read_text())
                if any(record.get(k) != v for k, v in identity.items()):
                    raise ValueError(f'Query cache identity mismatch: {marker}')
                restored = _read_arrays(directory, record)
                if not np.array_equal(ids, restored['query_ids']):
                    raise ValueError('Prepared query schedule does not match RNG replay')
                del restored
                print(f'{case}: reusing verified query cache', flush=True)
            else:
                directory.mkdir(parents=True, exist_ok=True)
                values = gather_native_queries(c, case, ids, chunk_points=chunk_points)
                record = {**identity, 'arrays': {
                    'query_ids': _save_array(directory / 'query_ids.npy', ids),
                    'query_values': _save_array(directory / 'query_values.npy', values),
                }}
                _atomic_json(marker, record)  # Publish only after both arrays are complete.
                del values
            records[case] = record
    manifest = {'contract': contract, 'cases': records,
                'query_bytes': sum(a['nbytes'] for r in records.values() for a in r['arrays'].values())}
    _atomic_json(root / 'manifest.json', manifest)
    print(f'Query cache complete: {manifest["query_bytes"] / 2**30:.3f} GiB, {root}', flush=True)
    return root


class PreloadedTrainingData:
    """Own all train/validation arrays in CPU RAM. Never fall back to native I/O."""

    def __init__(self, c, splits):
        contract = cache_contract(c, splits)
        root = cache_directory(c, contract)
        marker = root / 'manifest.json'
        if not marker.is_file():
            raise FileNotFoundError(f'Missing complete RAM-training cache: {marker}. '
                                    'Run experiments.HiLiftAeroML.codes.training_cache on a CPU node first.')
        manifest = json.loads(marker.read_text())
        if manifest['contract'] != contract or set(manifest['cases']) != set(contract['native_points']):
            raise ValueError('Training cache contract/split mismatch')
        self.identity = {'contract_sha256': config_fingerprint(contract),
                         'manifest_sha256': config_fingerprint(manifest)}
        cases = splits['train'] + splits['val']
        names = ('coordinates', 'weights', 'source_rows', 'center_rows', 'centers', 'global_indices')
        query_bytes = sum(a['nbytes'] for r in manifest['cases'].values() for a in r['arrays'].values())
        support_bytes = sum((support_directory(c, case) / f'{name}.npy').stat().st_size
                            for case in cases for name in names)
        estimate = query_bytes + support_bytes
        # Reserve conservative space for KD trees and per-case load/check buffers.
        if 1.25 * estimate > float(c['training'].get('preload_max_gib', 32)) * 2**30:
            raise MemoryError(f'Preload estimate with headroom is {1.25 * estimate / 2**30:.2f} GiB, '
                              'above training.preload_max_gib')
        print(f'Preloading {len(cases)} train/validation cases into CPU RAM: '
              f'{estimate / 2**30:.3f} GiB of arrays, excluding KD trees', flush=True)
        self.cases = {}
        self.nbytes = 0
        for i, case in enumerate(cases, 1):
            print(f'RAM preload {i}/{len(cases)}: {case}', flush=True)
            record = manifest['cases'][case]
            role = 'train' if case in splits['train'] else 'val'
            if (record['case_id'] != case or record['role'] != role
                    or record['contract_sha256'] != self.identity['contract_sha256']):
                raise ValueError(f'Invalid cached case identity: {case}')
            arrays = _read_arrays(root / case, record)
            n = min(contract['training_queries' if role == 'train' else 'validation_queries'],
                    contract['native_points'][case])
            shape = (contract['epochs'], n) if role == 'train' else (n,)
            if (arrays['query_ids'].shape != shape or arrays['query_ids'].dtype != np.int64
                    or arrays['query_values'].shape != (*shape, 4 + len(field_names(c))) or arrays['query_values'].dtype != np.float32):
                raise ValueError(f'Unexpected query cache shape/dtype: {case}')
            support, info = load_support(c, case)
            tree = cKDTree(support['coordinates'][support['centers']])
            self.cases[case] = {**arrays, 'support': support, 'info': info, 'tree': tree}
            self.nbytes += sum(x.nbytes for x in arrays.values()) + sum(x.nbytes for x in support.values())
        print(f'RAM preload complete: {self.nbytes / 2**30:.3f} GiB of arrays. '
              'No native-field reads in training or sampled validation.', flush=True)

    def training_queries(self, case, epoch, expected_ids):
        entry = self.cases[case]
        if not np.array_equal(entry['query_ids'][epoch - 1], expected_ids):
            raise ValueError(f'RNG/query-cache mismatch in {case}, epoch {epoch}')
        return entry['query_values'][epoch - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--chunk-points', type=int, default=1048576)
    args = parser.parse_args()
    prepare_training_cache(load_config(args.config), chunk_points=args.chunk_points)


if __name__ == '__main__':
    main()

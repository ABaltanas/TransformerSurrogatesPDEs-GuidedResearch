"""Stream native coordinates/Cp into disk arrays, then cache compact supports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile

import numpy as np

from .config import DEFAULT_CONFIG, load_config, metadata_file, path, split_cases
from .fields import target_file
from .vtu import extract_arrays


def sha256_file(filename):
    h = hashlib.sha256()
    with filename.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def native_contract(c):
    contract = {k: c['data'][k] for k in ('revision', 'target', 'pressure_array',
                                      'reference_pressure', 'coordinate_normalization')}
    return contract


def native_directory(c, case):
    return path(c['data']['processed_root']) / 'native' / case


def prepare_case(c, case):
    if case not in sum(split_cases(c).values(), []):
        raise ValueError('Case is outside the official split')
    output = native_directory(c, case)
    metadata = output / 'metadata.json'
    if metadata.is_file():
        saved = json.loads(metadata.read_text())
        if saved['contract'] != native_contract(c):
            raise ValueError('Native cache contract changed; use a separate processed_root')
        for name in ('coordinates.npy', target_file(c)):
            if not (output / name).is_file():
                raise FileNotFoundError(output / name)
        return output
    raw = path(c['data']['raw_root']) / case
    archive = raw / f'boundary_{case}.vtu.tgz'
    area_file = raw / f'boundary_dual_area_{case}.npy'
    for filename in (archive, area_file):
        if not filename.is_file() or filename.stat().st_size < 256:
            raise FileNotFoundError(f'Missing/materialization required: {filename}. Run download_data.')
    record = json.loads(metadata_file(c, f'surface_dual_areas/cases/{case}.json').read_text())
    print(f'{case}: verify native area sidecar', flush=True)
    if sha256_file(area_file) != record['payload']['sha256']:
        raise ValueError('Native area sidecar checksum mismatch')
    weights = np.load(area_file, mmap_mode='r', allow_pickle=False)
    if weights.shape != tuple(record['payload']['shape']) or weights.dtype != np.dtype('<f4'):
        raise ValueError('Native area sidecar shape/dtype mismatch')
    for begin in range(0, len(weights), 1048576):
        block = weights[begin:begin + 1048576]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError('Invalid native area weights')
    with metadata_file(c, f'{case}/ref_values_{case}.csv').open(newline='') as stream:
        reference = next(csv.DictReader(stream))
    if float(reference['alphaRef']) != float(case.rsplit('_AoA_', 1)[1]):
        raise ValueError(f"Reference angle does not match {c['data']['split']} case {case}")
    qref = float(reference['qRef'])
    output.mkdir(parents=True, exist_ok=True)
    print(f"{case}: stream coordinates and {c['data']['target']} (no mesh topology allocation)", flush=True)
    with tarfile.open(archive, mode='r|gz', bufsize=8 * 1024 * 1024) as tar:
        for member in tar:
            if member.isfile() and member.name.rsplit('/', 1)[-1] == f'boundary_{case}.vtu':
                with tar.extractfile(member) as stream:
                    info = extract_arrays(stream, output, c['data']['pressure_array'],
                                          reference_pressure=c['data']['reference_pressure'], q_ref=qref)
                break
        else:
            raise ValueError('Boundary VTU is absent from the archive')
    if info['native_points'] != len(weights):
        raise ValueError('Area weights do not match native VTU row count')
    info.update(case_id=case, contract=native_contract(c), q_ref=qref,
                area_sha256=record['payload']['sha256'], native_row_order_preserved=True,
                archive_size_bytes=archive.stat().st_size)
    metadata.write_text(json.dumps(info, indent=2) + '\n')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--case', action='append')
    parser.add_argument('--partition', action='append', choices=['train', 'val', 'test'])
    args = parser.parse_args()
    c = load_config(args.config)
    from .geometry import prepare_support
    splits = split_cases(c)
    for case in args.case or [x for p in (args.partition or splits) for x in splits[p]]:
        prepare_case(c, case)
        prepare_support(c, case)


if __name__ == '__main__':
    main()

"""Download only boundary flow fields for the requested official split.

No volume, STL, CAD, or cases outside the selected split are downloaded. Downloads are
resumable through Hugging Face Hub and do not require git-lfs.
"""
from __future__ import annotations

import argparse
import re

from .config import DEFAULT_CONFIG, load_config, path, split_cases


def files_for_case(case):
    if re.fullmatch(r'geo_LHC\d{3}_AoA_(4|6|8|10|12|14|16|18|20|22)', case) is None:
        raise ValueError(f'Invalid supported case ID: {case}')
    return [f'{case}/boundary_{case}.vtu.tgz',
            f'{case}/boundary_dual_area_{case}.npy',
            f'{case}/ref_values_{case}.csv', f'{case}/geo_values_{case}.csv',
            f'surface_dual_areas/cases/{case}.json']


def download(c, cases=None, partitions=('train', 'val', 'test'), dry_run=False):
    from huggingface_hub import hf_hub_download
    root = path(c['data']['raw_root'])
    def fetch(relative):
        print(f'Download {relative}', flush=True)
        return hf_hub_download(
            repo_id=c['data']['repo_id'], repo_type='dataset',
            revision=c['data']['revision'], filename=relative, local_dir=root,
        )
    if not dry_run:
        fetch('splits/manifest.json')
    splits = split_cases(c)
    chosen = list(cases) if cases else [x for p in partitions for x in splits[p]]
    if not set(chosen).issubset(set(sum(splits.values(), []))):
        raise ValueError('Requested case is outside the official split')
    for case in chosen:
        for relative in files_for_case(case):
            if dry_run:
                print(relative)
            else:
                fetch(relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--case', action='append', help='Repeat for explicit case IDs')
    parser.add_argument('--partition', action='append', choices=['train', 'val', 'test'])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    download(load_config(args.config), args.case, args.partition or ('train', 'val', 'test'), args.dry_run)


if __name__ == '__main__':
    main()

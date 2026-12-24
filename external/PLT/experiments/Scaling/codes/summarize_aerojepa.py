"""Aggregate AeroJEPA and the other configured scaling measurements.

Read both result directories and write combined summaries to a new directory.
"""
from __future__ import annotations

import argparse

from .config import load_config, resolve_path
from .summarize import _write_summary, aggregate


def combined_rows(base, addon):
    ignored = {'cloud_cache_root', 'result_root'}
    for key in set(base['profile']) | set(addon['profile']):
        if key not in ignored and base['profile'].get(key) != addon['profile'].get(key):
            raise ValueError(f'Incompatible scaling profiles: {key}')
    if set(base['_enabled_models']) & set(addon['_enabled_models']):
        raise ValueError('Base and add-on model names must be disjoint')
    return aggregate(base) + aggregate(addon)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-config', default='experiments/Scaling/configs/irregular.yaml')
    parser.add_argument('--aerojepa-config', default='experiments/Scaling/configs/irregular_aerojepa.yaml')
    parser.add_argument('--base-results', help='Read existing records from a different checkout')
    parser.add_argument('--aerojepa-results', help='Read AeroJEPA records from a different checkout')
    parser.add_argument('--output', default='experiments/Scaling/results/irregular_center_compress/with_aerojepa')
    args = parser.parse_args()
    base, addon = load_config(args.base_config), load_config(args.aerojepa_config)
    if args.base_results:
        base['profile']['result_root'] = args.base_results
    if args.aerojepa_results:
        addon['profile']['result_root'] = args.aerojepa_results
    output = resolve_path(args.output).resolve()
    if output in {resolve_path(c['profile']['result_root']).resolve() for c in (base, addon)}:
        raise ValueError('Use a separate summary directory to preserve existing results')
    rows = combined_rows(base, addon)
    _write_summary(output, rows)
    print(f'Wrote combined numerical summary under {output}', flush=True)


if __name__ == '__main__':
    main()

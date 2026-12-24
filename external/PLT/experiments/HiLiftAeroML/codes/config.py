"""Explicit, revision-pinned surface benchmark contracts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml
from experiments.common.schedulers import validate_batch_scheduler

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'experiments/HiLiftAeroML/configs/single_aoa_4.yaml'
REVISION = 'bbec30bcfc6103309c1375c5228b3ad0a586bfaf'
SPLIT_ANGLES = {'single_aoa_4': 4, 'single_aoa_12': 12, 'single_aoa_22': 22}


def path(value):
    result = Path(value)
    return result if result.is_absolute() else ROOT / result


def load_config(filename=DEFAULT_CONFIG):
    with path(filename).open() as stream:
        config = yaml.safe_load(stream)
    validate(config)
    return config


def split_angle(c):
    split = c['data']['split']
    if split not in SPLIT_ANGLES:
        raise ValueError(f'Unsupported split {split!r}. Expected one of {tuple(SPLIT_ANGLES)}')
    return SPLIT_ANGLES[split]


def validate(c):
    split_angle(c)
    if c['data']['revision'] != REVISION:
        raise ValueError('The data and split protocol is revision-pinned')
    if c['data']['target'] != 'Cp' or c['model']['source_channels'] != 0:
        raise ValueError('Expected geometry-only input and surface Cp targets')
    if c['model']['spatial_dim'] != 3 or c['model']['out_channels'] != 1:
        raise ValueError('Expected three-dimensional coordinates and one Cp output')
    if c['model']['conditioning'] != 'none':
        raise ValueError('Single-angle benchmarks use geometry alone')
    if c['model']['decoder_source_mode'] != 'centers':
        raise ValueError('This runner decodes from retained centers')
    if c['model']['source_processing'] != 'center_compress' or c['model']['source_layers'] < 1:
        raise ValueError('PLT requires center_compress with at least one source block')
    if c['model']['attention_backend'] not in {'csr', 'csr_fused'}:
        raise ValueError('A CSR attention backend is required')
    if c['model']['source_execution'] != 'active_compact':
        raise ValueError('This large-surface experiment uses active_compact execution')
    if c['model']['cutoff_power'] is not None:
        raise ValueError('The cached-graph protocol uses no radial cutoff taper')
    if c['model']['attention_normalization'] != 'softmax':
        raise ValueError('This benchmark uses quadrature-weighted softmax')
    if c['data']['coordinate_normalization'] != 'per_geometry_isotropic_bbox':
        raise ValueError('Unsupported coordinate normalization')
    if not math.isfinite(float(c['data']['reference_pressure'])):
        raise ValueError('Finite solver-unit reference pressure required')
    if c['sampling']['center_policy'] != 'fps':
        raise ValueError('This experiment uses deterministic FPS centers')
    for name in ['source_centers_per_field', 'global_source_points_per_field', 'query_points_per_field']:
        if not isinstance(c['sampling'][name], int) or c['sampling'][name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    n = c['sampling']['source_points_per_field']
    if n != 'all' and (not isinstance(n, int) or n < c['sampling']['source_centers_per_field']
                      or n < c['sampling']['global_source_points_per_field']):
        raise ValueError('Source support must contain the centers and global sample')
    if c['model']['radius'] <= 0 or c['model']['max_neighbors'] < 1:
        raise ValueError('Positive radius and neighbor cap required')
    if c['training']['field_batch_size'] != 1:
        raise ValueError('Variable-size native surfaces use field_batch_size=1')
    if c['training']['epochs'] < 1 or c['evaluation']['query_chunk_size'] < 1:
        raise ValueError('Positive epochs and evaluation query chunk size required')
    if c['sampling']['query_policy'] != 'independent_uniform_without_replacement':
        raise ValueError('Unsupported query policy')
    loss = 'area_weighted_relative_l2'
    if c['training']['loss'] != loss or c['training']['optimizer']['name'] != 'adamw':
        raise ValueError(f'Expected {loss} and AdamW')
    if c['evaluation']['validate_every'] < 1 or c['evaluation']['validation_query_points'] < 1:
        raise ValueError('Positive validation interval and query count required')
    if c['evaluation']['checkpoint'] != 'best_validation':
        raise ValueError('Checkpoint selection must use validation, not test')
    if c['evaluation']['final_query_points'] != 'all':
        raise ValueError('Final benchmark evaluation must cover all native surface points')
    if not isinstance(c['training'].get('preload_data', False), bool):
        raise ValueError('training.preload_data must be a boolean')
    if not math.isfinite(float(c['training'].get('preload_max_gib', 32))) or float(c['training'].get('preload_max_gib', 32)) <= 0:
        raise ValueError('training.preload_max_gib must be finite and positive')
    if not isinstance(c['training'].get('log_every_cases', 0), int) or c['training'].get('log_every_cases', 0) < 0:
        raise ValueError('training.log_every_cases must be a nonnegative integer')
    validate_batch_scheduler(c['training'])


def metadata_file(c, relative):
    for base in (c['data']['raw_root'], c['data']['metadata_root']):
        candidate = path(base) / relative
        if candidate.is_file():
            with candidate.open('rb') as stream:
                if not stream.read(80).startswith(b'version https://git-lfs'):
                    return candidate
    if relative == 'splits/manifest.json':
        # Exact selected entries from the pinned official manifest. Enables
        # dry-run and unit tests on a clean checkout without a dataset clone.
        return Path(__file__).parents[1] / 'metadata' / f"{c['data']['split']}.json"
    raise FileNotFoundError(f'Missing metadata {relative}. Run download_data first.')


def split_cases(c):
    split = c['data']['split']
    angle = split_angle(c)
    manifest = json.loads(metadata_file(c, 'splits/manifest.json').read_text())
    result = {s: manifest[f'{split}_{s}'] for s in ('train', 'val', 'test')}
    if [len(result[s]) for s in result] != [126, 18, 36]:
        raise ValueError(f'Unexpected {split} split sizes')
    combined = sum(result.values(), [])
    if len(set(combined)) != len(combined) or any(not x.endswith(f'_AoA_{angle}') for x in combined):
        raise ValueError('Split IDs overlap or have the wrong angle of attack')
    canonical = json.loads((Path(__file__).parents[1] / 'metadata' / f'{split}.json').read_text())
    if any(result[s] != canonical[f'{split}_{s}'] for s in result):
        raise ValueError('Split IDs/order differ from the pinned official manifest')
    return result


def decoder_radius(c, sources):
    setting = c['model']['decoder_radius']
    if setting == 'sqrt_density':
        return c['model']['radius'] * (sources / c['sampling']['source_centers_per_field']) ** .5
    value = float(setting)
    if value <= 0:
        raise ValueError('Positive decoder radius required')
    return value

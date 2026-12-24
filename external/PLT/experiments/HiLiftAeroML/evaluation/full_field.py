"""Evaluate every native surface point and optionally export selected cases.

Run with the workspace's saved configuration and prepared test data. --resume
reuses completed cases and restarts an interrupted case from its first query.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from experiments.common.config import config_fingerprint
from experiments.common.reproducibility import source_tree_fingerprint
from experiments.structured_common.run_artifacts import environment_metadata, seed_everything
from experiments.HiLiftAeroML.codes import runtime
from experiments.HiLiftAeroML.codes.config import ROOT, load_config, path, split_cases
from experiments.HiLiftAeroML.codes.geometry import support_contract, support_directory
from experiments.HiLiftAeroML.codes.metrics import make_metrics, metric_summary
from experiments.HiLiftAeroML.codes.fields import field_names, target_file, physical_prediction
from experiments.HiLiftAeroML.codes.model import build_model, query_graph, encode_for_inference, decode_cached
from experiments.HiLiftAeroML.codes.prepare_data import native_contract, native_directory, sha256_file
from experiments.HiLiftAeroML.codes.training_cache import data_provenance
from .compatibility import check_checkpoint
from .exports import SampleWriter, atomic_json, check_export


DEFAULT_CONFIG = 'experiments/HiLiftAeroML/workspaces/single_aoa_4/config.resolved.yaml'
METRICS = ('area_relative_l2', 'area_relative_l1', 'area_rmse', 'area_mae')


def select_samples(cases, count=3, explicit=None):
    if explicit is None:
        if count < 0 or count > len(cases):
            raise ValueError('Sample count must be between zero and the number of test cases')
        return list(cases[:count])
    chosen = list(explicit)
    if len(chosen) != len(set(chosen)) or not set(chosen).issubset(cases):
        raise ValueError('Visualization sample IDs must be distinct held-out test cases')
    return chosen


def checkpoint_preflight(c):
    filename = path(c['experiment']['workspace_root']) / 'checkpoints/best.pt'
    if not filename.is_file():
        raise FileNotFoundError(f'Missing {filename}. Wait for training before evaluating.')
    # Project training checkpoints include optimizer/NumPy RNG state. Load only trusted run files.
    saved = torch.load(filename, map_location='cpu', mmap=True, weights_only=False)
    splits = split_cases(c)
    audit = check_checkpoint(saved, c, splits, runtime.provenance())
    return filename, saved, splits, audit


def check_test_data(c, cases):
    runtime.require_cases(c, cases)
    counts = {}
    for case in cases:
        native = native_directory(c, case)
        info = json.loads((native / 'metadata.json').read_text())
        if info['contract'] != native_contract(c):
            raise ValueError(f'Native data contract mismatch: {case}')
        support = json.loads((support_directory(c, case) / 'metadata.json').read_text())
        if support['contract'] != support_contract(c):
            raise ValueError(f'Support data contract mismatch: {case}')
        if support['native_points'] != info['native_points']:
            raise ValueError(f'Native/support point counts differ: {case}')
        for name in ('coordinates', 'weights', 'source_rows', 'center_rows', 'centers', 'global_indices'):
            filename = support_directory(c, case) / f'{name}.npy'
            if not filename.is_file():
                raise FileNotFoundError(filename)
        # Shape checks via mmap do not scan the huge field arrays into RAM.
        for filename, shape in (
            (native / 'coordinates.npy', (info['native_points'], 3)),
            (native / target_file(c), (info['native_points'],)),
            (path(c['data']['raw_root']) / case / f'boundary_dual_area_{case}.npy', (info['native_points'],)),
        ):
            array = np.load(filename, mmap_mode='r', allow_pickle=False)
            valid = array.shape == shape and array.dtype == np.dtype('float32')
            array._mmap.close()
            if not valid:
                raise ValueError(f'Wrong native shape/dtype: {filename}')
        counts[case] = int(info['native_points'])
    return counts


@torch.no_grad()
def evaluate_case(model, c, case, device, directory, *, export_sample, log_every_chunks):
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    xyz, target, weights, data, info, tree = runtime.load_case(c, case, device)
    writer = None
    try:
        encoded = encode_for_inference(model, data)
        n = len(xyz)
        chunk = c['evaluation']['query_chunk_size']
        metric = make_metrics(c)
        if export_sample:
            writer = SampleWriter(directory, n, field_names(c))
        for step, start in enumerate(range(0, n, chunk)):
            stop = min(start + chunk, n)
            # Bounded sequential copies also avoid a second slow mmap read for exports.
            coordinates = np.array(xyz[start:stop], copy=True)
            truth = np.array(target[start:stop], copy=True)
            area = np.array(weights[start:stop], copy=True)
            query, graph = query_graph(data, coordinates, info, c, tree)
            prediction = physical_prediction(decode_cached(model, data, encoded, query, graph), data).cpu().numpy()
            metric.update(prediction, truth, area)
            if writer is not None:
                writer.write(start, coordinates, truth, prediction, area)
            if step == 0 or (step + 1) % log_every_chunks == 0 or stop == n:
                print(f'{case}: {stop:,}/{n:,} native queries, '
                      f'{time.perf_counter()-started:.1f}s elapsed', flush=True)
        export = None
        if writer is not None:
            metadata = json.loads((native_directory(c, case) / 'metadata.json').read_text())
            export = writer.finish(metadata, c)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return {
            'case_id': case, **metric.result(), 'native_points': n,
            'source_support_points': info['source_support_points'],
            'active_source_points': info['active_source_points'],
            'decoder_radius': info['decoder_radius'],
            'seconds_including_source_processing': time.perf_counter() - started,
            'timing_scope': 'Native input I/O, source processing, query graphs, decoding, metrics, and sample export',
            'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None,
            'environment': environment_metadata(device), 'full_field_sample': export,
        }
    finally:
        if writer is not None:
            writer.close()
        for array in (xyz, target, weights):
            if isinstance(array, np.memmap):
                array._mmap.close()


def read_complete_case(directory, case, identity, count, export_sample):
    record = json.loads((directory / 'result.json').read_text())
    if (record.get('run_identity') != identity or record.get('case_id') != case
            or record.get('native_points') != count or record.get('query_points') != count
            or (record.get('full_field_sample') is not None) != export_sample):
        raise ValueError(f'Completed case has a different/incomplete evaluation contract: {directory}')
    entries = record['fields'].values() if 'fields' in record else [record]
    if any(not np.isfinite(entry[k]) for entry in entries for k in METRICS):
        raise ValueError(f'Non-finite saved metrics: {directory}')
    if export_sample:
        check_export(directory, record['full_field_sample'])
    return record


def evaluate(c, *, device='cuda', output=None, resume=False, sample_count=3,
             sample_cases=None, check_only=False, log_every_chunks=256):
    if log_every_chunks < 1:
        raise ValueError('log_every_chunks must be positive')
    checkpoint, saved, splits, audit = checkpoint_preflight(c)
    cases = splits['test']
    chosen = select_samples(cases, sample_count, sample_cases)
    counts = check_test_data(c, cases)
    output = path(output) if output is not None else path(c['experiment']['workspace_root']) / 'full_field'
    data_version = data_provenance(c, cases)
    evaluator_source = source_tree_fingerprint([Path(__file__).parent], relative_to=ROOT)
    # Never include timestamps or the evaluator file location in the resume identity.
    contract = {
        'version': 1, 'config_sha256': config_fingerprint(c),
        'checkpoint_sha256': sha256_file(checkpoint), 'checkpoint_epoch': saved['epoch'],
        'compatibility': audit, 'evaluator_source': evaluator_source,
        'test_cases': cases, 'test_native_points': counts, 'test_data_provenance': data_version,
        'sample_cases': chosen, 'sample_selection': 'explicit_test_ids' if sample_cases is not None else 'first_test_ids_in_manifest_order',
        'query_chunk_size': c['evaluation']['query_chunk_size'],
    }
    bytes_per_point = 4 * (4 + 3 * len(field_names(c)))  # XYZ, area, truth, prediction, error.
    ready = {
        'checkpoint_epoch': saved['epoch'], 'split': c['data']['split'],
        'test_cases': len(cases), 'test_queries': sum(counts.values()),
        'sample_cases': chosen, 'sample_array_gib': bytes_per_point * sum(counts[k] for k in chosen) / 2**30,
        'compatibility': audit['mode'], 'output': str(output),
    }
    print(json.dumps(ready, indent=2), flush=True)
    if check_only:
        return ready  # CPU-only preflight, no output directories, model allocation, or GPU required.
    device = torch.device(device)
    if device.type == 'cuda':
        from pointset_transformer import triton_csr_attention_available
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        if c['model']['attention_backend'] == 'csr_fused' and not triton_csr_attention_available():
            raise RuntimeError('CUDA/Triton csr_fused backend is unavailable')
    # Refuse to reuse case timings across different execution environments.
    env = environment_metadata(device)
    contract['execution'] = {k: env[k] for k in ('torch', 'numpy', 'accelerator')}
    identity = config_fingerprint(contract)
    manifest = {'run_identity': identity, **contract}
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(f'{output} is nonempty. Use --resume or a separate --output, not overwrite.')
        if json.loads((output / 'manifest.json').read_text()) != manifest:
            raise ValueError('Evaluation resume contract mismatch. Use a separate --output directory.')
    output.mkdir(parents=True, exist_ok=True)
    case_root = output / 'cases'
    case_root.mkdir(exist_ok=True)
    atomic_json(output / 'manifest.json', manifest)
    needed = bytes_per_point * sum(counts[k] for k in chosen if not (case_root / k / 'result.json').is_file())
    if shutil.disk_usage(output).free < 1.1 * needed:
        raise OSError(f'Not enough free disk space for approximately {needed / 2**30:.2f} GiB of sample arrays')
    seed_everything(c['experiment']['seed'], deterministic=c['experiment']['deterministic'])
    model = build_model(c).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    del saved
    results = []
    for case in cases:
        directory = case_root / case
        if directory.exists():
            record = read_complete_case(directory, case, identity, counts[case], case in chosen)
            print(f'Reusing complete test case {case}', flush=True)
        else:
            # Commit the metrics and optional five sample arrays together, only after all rows.
            with tempfile.TemporaryDirectory(prefix=f'.{case}.', dir=case_root) as temporary:
                record = evaluate_case(model, c, case, device, temporary,
                                       export_sample=case in chosen, log_every_chunks=log_every_chunks)
                record['run_identity'] = identity
                atomic_json(Path(temporary) / 'result.json', record)
                os.replace(temporary, directory)
        results.append(record)
        print(f"{case}: full-field area_relative_l2={record['area_relative_l2']:.6e}", flush=True)
    report = {
        'scope': 'full_native_surface', 'target': c['data']['target'], 'split': c['data']['split'],
        'aggregation': 'mean_of_per_case_area_weighted_metrics', 'percent_multiplier': 1,
        'checkpoint': str(checkpoint), 'checkpoint_epoch': contract['checkpoint_epoch'],
        'run_identity': identity, 'compatibility': audit, 'evaluator_source': evaluator_source,
        'config_sha256': contract['config_sha256'], 'data_provenance': data_version,
        'sample_cases': chosen, 'cases': results,
        **metric_summary(results, c),
    }
    atomic_json(output / 'evaluation.json', report)
    print(f'Saved {output / "evaluation.json"}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG, help='Prefer workspace/config.resolved.yaml')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', help='Defaults to workspace/full_field; never rewrites training files')
    parser.add_argument('--resume', action='store_true', help='Reuse complete evaluation cases, not training resume')
    parser.add_argument('--save-samples', type=int, default=3)
    parser.add_argument('--sample-case', action='append', help='Explicit test IDs to export instead of first three')
    parser.add_argument('--check-only', action='store_true', help='CPU-only checkpoint/data preflight, no output writes')
    parser.add_argument('--log-every-chunks', type=int, default=256)
    args = parser.parse_args()
    evaluate(load_config(args.config), device=args.device, output=args.output, resume=args.resume,
             sample_count=args.save_samples, sample_cases=args.sample_case, check_only=args.check_only,
             log_every_chunks=args.log_every_chunks)


if __name__ == '__main__':
    main()

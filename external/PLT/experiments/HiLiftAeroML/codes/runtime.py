"""Case-wise training and encode-once, full-native-surface evaluation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from experiments.common.config import config_fingerprint
from experiments.common.reproducibility import package_source_fingerprint, source_tree_fingerprint
from experiments.common.schedulers import build_batch_scheduler
from experiments.structured_common.run_artifacts import (
    atomic_torch_save, capture_rng_state, restore_rng_state, seed_everything, environment_metadata,
)
from .config import DEFAULT_CONFIG, ROOT, load_config, path, split_cases
from .geometry import case_seed, load_support, native_arrays, support_directory
from .metrics import make_metrics, metric_summary, training_loss
from .fields import unpack_queries, physical_prediction, normalize_target
from .model import build_model, device_support, query_graph, forward, encode_for_inference, decode_cached
from .training_cache import PreloadedTrainingData, data_provenance


def provenance():
    return {'package': package_source_fingerprint(), 'experiment': source_tree_fingerprint(
        [Path(__file__).parent, ROOT / 'experiments/common'], relative_to=ROOT)}


def require_cases(c, cases):
    missing = [case for case in cases if not (support_directory(c, case) / 'metadata.json').is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} cases need prepare_data, starting with {missing[0]}. '
                                'Missing cases are never silently dropped from a split.')


def load_case(c, case, device):
    xyz, target, weights = native_arrays(c, case)
    support, info = load_support(c, case)
    data = device_support(support, info, c, device)
    tree = cKDTree(support['coordinates'][support['centers']])
    return xyz, target, weights, data, info, tree


@torch.no_grad()
def evaluate_cases(model, c, cases, *, device, all_queries, preloaded=None):
    model.eval()
    results = []
    for case in cases:
        started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        if preloaded is not None and not all_queries:
            entry = preloaded.cases[case]
            values = entry['query_values']
            xyz, target, weights = unpack_queries(values, c)
            info, tree = entry['info'], entry['tree']
            data = device_support(entry['support'], info, c, device)
        else:
            xyz, target, weights, data, info, tree = load_case(c, case, device)
        encoded = encode_for_inference(model, data)
        rows = None
        if not all_queries and preloaded is None:
            n = min(len(xyz), c['evaluation']['validation_query_points'])
            rows = np.sort(np.random.default_rng(case_seed(c, case, 9001)).choice(len(xyz), n, replace=False))
        count = len(xyz) if rows is None else len(rows)
        metric = make_metrics(c)
        chunk = c['evaluation']['query_chunk_size']
        for start in range(0, count, chunk):
            index = slice(start, min(start + chunk, count)) if rows is None else rows[start:start + chunk]
            query, graph = query_graph(data, xyz[index], info, c, tree)
            prediction = physical_prediction(decode_cached(model, data, encoded, query, graph), data).cpu().numpy()
            metric.update(prediction, target[index], weights[index])
            if all_queries and (start == 0 or (start // chunk + 1) % 1000 == 0):
                print(f'{case}: evaluated {min(start + chunk, count):,}/{count:,} native queries', flush=True)
        result = {'case_id': case, **metric.result(), 'native_points': info['native_points'],
                  'source_support_points': info['source_support_points'],
                  'active_source_points': info['active_source_points'],
                  'decoder_radius': info['decoder_radius'],
                  'seconds_including_source_processing': time.perf_counter() - started,
                  'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None}
        results.append(result)
        print(f"{case}: area_relative_l2={result['area_relative_l2']:.6e}", flush=True)
    return {'scope': 'full_native_surface' if all_queries else 'fixed_uniform_native_query_estimate',
            'aggregation': 'mean_of_per_case_area_weighted_metrics',
            'percent_multiplier': 1, 'cases': results,
            **metric_summary(results, c)}


def train(c, *, device, resume=False):
    splits = split_cases(c)
    require_cases(c, splits['train'] + splits['val'])
    workspace = path(c['experiment']['workspace_root'])
    last_path = workspace / 'checkpoints/last.pt'
    if workspace.exists() and any(workspace.iterdir()) and not resume:
        raise FileExistsError(f'{workspace} is nonempty. Use --resume or a new workspace, not implicit overwrite.')
    if resume and not last_path.is_file():
        raise FileNotFoundError(f'No checkpoint to resume: {last_path}')
    preloaded = PreloadedTrainingData(c, splits) if c['training'].get('preload_data', False) else None
    cache_identity = None if preloaded is None else preloaded.identity
    seed_everything(c['experiment']['seed'], deterministic=c['experiment']['deterministic'])
    rng = np.random.default_rng(c['experiment']['seed'])
    model = build_model(c).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['training']['optimizer']['learning_rate'],
                                  weight_decay=c['training']['optimizer']['weight_decay'])
    scheduler = build_batch_scheduler(optimizer, c['training'], steps_per_epoch=len(splits['train']))
    source_version = provenance()
    data_version = data_provenance(c, splits['train'] + splits['val'])
    start, best = 1, float('inf')
    if resume:
        checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
        if (checkpoint['config'] != c
                or checkpoint['splits'] != splits or checkpoint['data_provenance'] != data_version):
            raise ValueError('Checkpoint config, data, or split mismatch')
        if checkpoint.get('training_cache') != cache_identity:
            raise ValueError('Checkpoint training-cache provenance mismatch')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        rng.bit_generator.state = checkpoint['sampling_rng']
        restore_rng_state(checkpoint['rng_state'])
        start, best = checkpoint['epoch'] + 1, checkpoint['best_validation']
        # Discard log records beyond the latest successfully saved checkpoint.
        metrics = workspace / 'metrics.jsonl'
        if metrics.exists():
            records = [json.loads(line) for line in metrics.read_text().splitlines() if line]
            metrics.write_text(''.join(json.dumps(r) + '\n' for r in records if r['epoch'] < start))
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / 'config.resolved.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    (workspace / 'splits.json').write_text(json.dumps(splits, indent=2) + '\n')
    (workspace / 'environment.json').write_text(json.dumps(environment_metadata(device), indent=2) + '\n')
    parameters = sum(p.numel() for p in model.parameters())
    print(f"HiLiftAeroML {c['data']['split']}: {parameters:,} parameters, {model.source_processing}, device={device}", flush=True)
    log_every = c['training'].get('log_every_cases', 0)

    def clock():
        # Synchronize phase timings to measure execution rather than enqueue time.
        if log_every and device.type == 'cuda':
            torch.cuda.synchronize(device)
        return time.perf_counter()

    for epoch in range(start, c['training']['epochs'] + 1):
        model.train()
        started = time.perf_counter()
        losses = []
        totals = dict(load_seconds=0., query_seconds=0., forward_seconds=0.,
                      backward_seconds=0., optimizer_seconds=0.)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for case_number, position in enumerate(rng.permutation(len(splits['train'])), 1):
            case = splits['train'][position]
            log_case = log_every and (case_number == 1 or case_number % log_every == 0)
            if log_case:
                print(f'epoch {epoch:04d} case {case_number}/{len(splits["train"])} {case}: loading '
                      f'{"from RAM" if preloaded is not None else "from disk"}', flush=True)
            optimizer.zero_grad(set_to_none=True)
            t0 = clock()
            if preloaded is None:
                xyz, target, weights, data, info, tree = load_case(c, case, device)
            else:
                entry = preloaded.cases[case]
                info, tree = entry['info'], entry['tree']
                data = device_support(entry['support'], info, c, device)
            t1 = clock()
            n = min(c['sampling']['query_points_per_field'], info['native_points'])
            rows = rng.choice(info['native_points'], n, replace=False)
            if preloaded is None:
                query_xyz, query_target, query_weights = xyz[rows], target[rows], weights[rows]
            else:
                values = preloaded.training_queries(case, epoch, rows)
                query_xyz, query_target, query_weights = unpack_queries(values, c)
            query, graph = query_graph(data, query_xyz, info, c, tree)
            truth = torch.tensor(np.asarray(query_target), device=device)
            area = torch.tensor(np.asarray(query_weights), device=device)
            t2 = clock()
            if log_case:
                print(f'epoch {epoch:04d} {case}: forward/backward', flush=True)
            prediction = forward(model, data, query, graph)
            prediction = prediction.flatten()
            loss = training_loss(prediction, normalize_target(truth, data), area)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite training loss in {case}')
            t3 = clock()
            loss.backward()
            t4 = clock()
            optimizer.step()
            scheduler.step()
            t5 = clock()
            losses.append(float(loss.detach()))
            timings = dict(zip(totals, (t1-t0, t2-t1, t3-t2, t4-t3, t5-t4)))
            for key, value in timings.items():
                totals[key] += value
            if log_case:
                print(json.dumps({'epoch': epoch, 'case': case, 'case_number': case_number,
                                  'train_area_l2_sampled': losses[-1], **timings}), flush=True)
        record = {'epoch': epoch, 'train_area_l2_sampled': float(np.mean(losses)),
                  'learning_rate': optimizer.param_groups[0]['lr']}
        if log_every:
            record.update(training_phase_seconds=totals, timing_cuda_synchronized=device.type == 'cuda')
        improved = False
        if epoch % c['evaluation']['validate_every'] == 0 or epoch == c['training']['epochs']:
            val = evaluate_cases(model, c, splits['val'], device=device, all_queries=False, preloaded=preloaded)
            score = val['mean']['area_relative_l2']
            record['val_area_l2_sampled'] = score
            if 'fields' in val:
                record['val_fields'] = val['fields']
            improved = score < best
            best = min(best, score)
        record.update(best_validation=best if np.isfinite(best) else None, seconds=time.perf_counter() - started)
        checkpoint = {'config': c, 'config_sha256': config_fingerprint(c), 'splits': splits,
                      'provenance': source_version, 'data_provenance': data_version,
                      'training_cache': cache_identity,
                      'epoch': epoch, 'best_validation': best,
                      'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict(), 'sampling_rng': rng.bit_generator.state,
                      'rng_state': capture_rng_state()}
        if improved:
            atomic_torch_save(checkpoint, workspace / 'checkpoints/best.pt')
        atomic_torch_save(checkpoint, last_path)
        with (workspace / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
    (workspace / 'summary.json').write_text(json.dumps({
        'epochs_completed': c['training']['epochs'], 'parameters': parameters,
        'best_validation_area_l2_sampled': best,
        'selection': 'validation_only', 'final_test': 'run evaluate_plt for native full-field metrics',
        'training_cache': cache_identity,
        'preloaded_array_bytes': None if preloaded is None else preloaded.nbytes,
    }, indent=2) + '\n')
    return model


def evaluate(c, *, device):
    checkpoint_path = path(c['experiment']['workspace_root']) / 'checkpoints/best.pt'
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if saved['config'] != c or saved['splits'] != split_cases(c):
        raise ValueError('Checkpoint config or split provenance mismatch')
    model = build_model(c).to(device)
    model.load_state_dict(saved['model'], strict=True)
    cases = split_cases(c)['test']
    require_cases(c, cases)
    result = evaluate_cases(model, c, cases, device=device, all_queries=True)
    result.update(checkpoint='best.pt', checkpoint_epoch=saved['epoch'], config_sha256=config_fingerprint(c),
                  environment=environment_metadata(device), data_provenance=data_provenance(c, cases))
    output = path(c['experiment']['workspace_root']) / 'evaluation.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Saved {output}', flush=True)
    return result


def main(mode='reproduce'):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    c = load_config(args.config)
    device = torch.device(args.device)
    if device.type == 'cuda':
        from pointset_transformer import triton_csr_attention_available
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable')
        if c['model']['attention_backend'] == 'csr_fused' and not triton_csr_attention_available():
            raise RuntimeError('Install a CUDA-compatible PyTorch/Triton environment for csr_fused')
    if mode == 'reproduce':
        require_cases(c, sum(split_cases(c).values(), []))
    if mode != 'evaluate':
        train(c, device=device, resume=args.resume)
    if mode != 'train':
        evaluate(c, device=device)

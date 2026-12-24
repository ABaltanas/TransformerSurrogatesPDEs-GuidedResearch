"""One training-case implementation check, never a benchmark error estimate."""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import torch

from .config import DEFAULT_CONFIG, load_config, path, split_angle, split_cases
from .geometry import prepare_support
from .metrics import training_loss
from .fields import normalize_target
from .model import build_model, forward, query_graph, encode_for_inference, decode_cached
from .runtime import load_case


def run(c, case=None, device='cpu'):
    if case is None:
        case = f'geo_LHC019_AoA_{split_angle(c)}'
    if case not in split_cases(c)['train']:
        raise ValueError('A smoke case must come from the training split')
    c = copy.deepcopy(c)
    # Keep all architectural widths/depths/heads. Reduce geometry only.
    c['sampling'].update(source_points_per_field=8192, source_centers_per_field=128,
                         global_source_points_per_field=128, query_points_per_field=256)
    c['model']['radius'] = .04
    device = torch.device(device)
    prepare_support(c, case)
    xyz, cp, w, data, info, tree = load_case(c, case, device)
    rows = np.random.default_rng(17).choice(len(xyz), 256, replace=False)
    query, graph = query_graph(data, xyz[rows], info, c, tree)
    model = build_model(c).to(device)
    prediction = forward(model, data, query, graph)
    prediction = prediction.flatten()
    truth = normalize_target(torch.tensor(cp[rows], device=device), data)
    loss = training_loss(prediction, truth, torch.tensor(w[rows], device=device))
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise AssertionError('Non-finite output/gradient or disconnected trainable parameter')
    model.eval()
    with torch.no_grad():
        full = forward(model, data, query, graph)
        context = encode_for_inference(model, data)
        chunks = []
        for i in range(0, len(rows), 64):
            q, g = query_graph(data, xyz[rows[i:i + 64]], info, c, tree)
            chunks.append(decode_cached(model, data, context, q, g))
        chunked = torch.cat(chunks, dim=1)
        torch.testing.assert_close(full, chunked, atol=2e-5, rtol=2e-4)
    return {'case_id': case, 'status': 'passed', 'scope': 'implementation_smoke_not_benchmark_accuracy',
            'native_points': len(xyz), 'smoke_source_support': 8192, 'smoke_centers': 128,
            'smoke_queries': len(rows), 'source_processing': model.source_processing,
            'parameters': sum(p.numel() for p in model.parameters()),
            'device': str(device), 'forward_backward_finite': True,
            'max_chunked_prediction_difference': float((full - chunked).abs().max()),
            'resolved_attention_backends': model.resolved_attention_backends}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--case', help='Defaults to a training case in the configured split')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output')
    args = parser.parse_args()
    result = run(load_config(args.config), args.case, args.device)
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        output = path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

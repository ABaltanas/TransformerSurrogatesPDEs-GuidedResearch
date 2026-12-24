"""PLT construction and streaming inference on native aircraft surfaces."""
from __future__ import annotations

import numpy as np
import torch

from pointset_transformer import BoxDomain
from pointset_transformer.geometry import Neighborhood, neighborhood_to_batched_csr
from experiments.common.plt import build_plt
from .geometry import neighbor_rows
from .fields import attach_case_metadata

DOMAIN = BoxDomain.unit(3)


def build_model(c):
    return build_plt(c['model'], domain=DOMAIN)


def csr_graph(source, weights, queries, rows, radius):
    rows = torch.as_tensor(rows, device=source.device, dtype=torch.long)
    if rows.ndim == 2:
        rows = rows[None]
    valid = rows >= 0
    safe = rows.clamp_min(0)
    batch = torch.arange(source.shape[0], device=source.device)[:, None, None]
    rel = (source[batch, safe] - queries[:, :, None]) / radius
    features = torch.cat((rel, rel.norm(dim=-1, keepdim=True)), -1)
    edge_weights = weights[batch, safe]
    valid = valid & (edge_weights > 0)
    graph = Neighborhood(
        source_indices=safe,
        relative_features=torch.where(valid[..., None], features, torch.zeros_like(features)),
        log_weights=edge_weights.clamp_min(torch.finfo(weights.dtype).tiny).log(),
        valid_mask=valid,
        query_mask=torch.ones(queries.shape[:2], device=source.device, dtype=torch.bool),
    )
    return neighborhood_to_batched_csr(graph, batch_size=source.shape[0], n_sources=source.shape[1], compact=True)


def device_support(arrays, info, c, device):
    data = {k: torch.as_tensor(v, device=device)[None] for k, v in arrays.items()}
    coords, weights = data['coordinates'], data['weights']
    data['center_coordinates'] = coords[:, data['centers'][0]]
    data['center_weights'] = weights[:, data['centers'][0]]
    data['source_graph'] = csr_graph(coords, weights, data['center_coordinates'],
                                     data['source_rows'], c['model']['radius'])
    data['center_graph'] = csr_graph(data['center_coordinates'], data['center_weights'],
                                     data['center_coordinates'], data['center_rows'], info['decoder_radius'])
    attach_case_metadata(data, info, c, device)
    return data


def query_graph(data, query_xyz, info, c, tree):
    rows = neighbor_rows(tree, query_xyz, radius=info['decoder_radius'], cap=c['model']['max_neighbors'])
    query = torch.as_tensor(np.array(query_xyz, copy=True), device=data['coordinates'].device)[None]
    graph = csr_graph(data['center_coordinates'], data['center_weights'], query, rows, info['decoder_radius'])
    return query, graph


def forward(model, data, query, graph):
    return model(None, data['coordinates'], query, source_weights=data['weights'],
                 source_center_indices=data['centers'], global_source_indices=data['global_indices'],
                 source_neighborhood=data['source_graph'], neighborhood=graph,
                 center_neighborhood=data['center_graph'], condition=None)


@torch.no_grad()
def encode_for_inference(model, data):
    """Encode source geometry once for reuse across query chunks.

    Inputs are compacted on the CPU before GPU upload. The encoded center
    states supply fixed source information throughout full-field inference.
    """
    if model.training:
        raise ValueError('Cached inference requires a model in eval mode')
    condition = model.condition_embedding(data.get('condition'))
    coords, weights = data['coordinates'], data['weights']
    mask = weights > 0
    centers = data['centers']
    hidden = (model.source_lift(coords) + model._position_features(coords)) * mask[..., None]
    for i, block in enumerate(model.source_blocks):
        coarse = i > 0
        hidden = block(hidden, data['center_graph'] if coarse else data['source_graph'],
                       weights=data['center_weights'] if coarse else weights,
                       mask=(data['center_weights'] > 0) if coarse else mask,
                       center_indices=None if coarse else centers,
                       global_source_indices=None if coarse else data['global_indices'],
                       condition_embedding=condition)
        if i == 0:
            hidden = hidden[:, centers[0]]
    contexts = [block.prepare_source(
        hidden, source_weights=data['center_weights'], source_mask=data['center_weights'] > 0,
        global_source_indices=None, condition_embedding=condition,
    ) for block in model.blocks]
    return hidden, contexts


@torch.no_grad()
def decode_cached(model, data, encoded, query, graph):
    source, contexts = encoded
    condition = model.condition_embedding(data.get('condition'))
    hidden = model.query_lift(query) + model._position_features(query)
    for block, context in zip(model.blocks, contexts, strict=True):
        hidden = block(hidden, source, graph, source_weights=data['center_weights'],
                       source_mask=data['center_weights'] > 0, query_mask=graph.query_mask,
                       prepared_source=context, condition_embedding=condition)
    return model.project(model.project_norm(hidden)) * graph.query_mask[..., None]

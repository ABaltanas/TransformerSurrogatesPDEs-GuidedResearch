"""PLT attention-component variants for Elasticity ablations."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from experiments.Elasticity.codes.plt_model import build_model as build_reference


MODEL_NAME = "ELASTICITY_PLT_ABLATION"
VARIANTS = {"global_only", "plain_attention"}


class ZeroRelativeBias(nn.Module):
    """Remove the entire relative-position MLP, including its affine biases."""

    def __init__(self, heads: int):
        super().__init__()
        self.heads = heads

    def forward(self, features):
        return features.new_zeros((*features.shape[:-1], self.heads))


def _unweighted(geometry):
    # Preserve edges, masks and query order; never mutate a shared cached graph.
    return replace(geometry, log_weights=torch.zeros_like(geometry.log_weights))


class PlainSourceAttention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.attention.relative_bias = ZeroRelativeBias(attention.heads)

    @property
    def resolved_attention_backend(self):
        return self.attention.resolved_attention_backend

    def forward(self, hidden, geometry, **kwargs):
        kwargs.pop("prepared_relative_bias", None)
        return self.attention(hidden, _unweighted(geometry), **kwargs)


class PlainQueryAttention(PlainSourceAttention):
    @property
    def to_key_value(self):
        return self.attention.to_key_value

    def forward(self, query_hidden, source_hidden, geometry, **kwargs):
        kwargs.pop("prepared_relative_bias", None)
        return self.attention(query_hidden, source_hidden, _unweighted(geometry), **kwargs)


class DisabledSourceAttention(nn.Module):
    """No projections, relative features, attention kernel, or local parameters."""

    resolved_attention_backend = "disabled"

    def forward(self, hidden, geometry, *, query_indices=None, **kwargs):
        count = hidden.shape[1] if query_indices is None else query_indices.shape[-1]
        return hidden.new_zeros((hidden.shape[0], count, hidden.shape[-1]))


class EmptyKeyValue(nn.Module):
    def forward(self, hidden):
        # Decoder source preparation can still cache global tokens, but no K/V.
        return hidden.new_empty((*hidden.shape[:-1], 0))


class DisabledQueryAttention(nn.Module):
    resolved_attention_backend = "disabled"

    def __init__(self):
        super().__init__()
        self.to_key_value = EmptyKeyValue()

    def forward(self, query_hidden, source_hidden, geometry, **kwargs):
        return torch.zeros_like(query_hidden)


def build_model(model_config):
    variant = model_config.get("ablation")
    if model_config.get("name") != MODEL_NAME or variant not in VARIANTS:
        raise ValueError("Use an explicit Elasticity ablation model/config")
    if (model_config.get("source_processing") != "center_compress"
            or model_config.get("source_execution") != "full"
            or model_config.get("attention_normalization") != "softmax"):
        raise ValueError("These ablations require full-execution center_compress with softmax")
    expected_weighting = "uniform" if variant == "plain_attention" else "quadrature"
    if model_config.get("global_weighting") != expected_weighting:
        raise ValueError(f"{variant} requires global_weighting={expected_weighting}")

    # Construct the complete reference first: shared parameters and RNG state
    # match the reference initialization at the same seed, despite removals.
    model = build_reference({**model_config, "name": "PLT_LIT"})
    for block in model.source_blocks:
        block.local_attention = (
            DisabledSourceAttention() if variant == "global_only"
            else PlainSourceAttention(block.local_attention)
        )
    for block in model.blocks:
        block.local_attention = (
            DisabledQueryAttention() if variant == "global_only"
            else PlainQueryAttention(block.local_attention)
        )
    return model

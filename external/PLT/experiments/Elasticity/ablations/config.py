"""Configuration contract for the attention-component ablations."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from experiments.Elasticity.codes.plt_config import validate_config as validate_reference
from experiments.Elasticity.codes.plt_config import workspace_for
from .model import MODEL_NAME, VARIANTS


def _merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = (
            _merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def validate_config(config):
    model = config["model"]
    variant = model.get("ablation")
    if model.get("name") != MODEL_NAME or variant not in VARIANTS:
        raise ValueError("An explicit Elasticity ablation model and variant are required")
    reference = copy.deepcopy(config)
    reference["model"]["name"] = "PLT_LIT"
    validate_reference(reference)
    expected_weighting = "uniform" if variant == "plain_attention" else "quadrature"
    if model.get("global_weighting") != expected_weighting:
        raise ValueError(f"{variant} requires global_weighting={expected_weighting}")
    for key, expected in {"source_processing": "center_compress", "source_execution": "full",
                          "attention_normalization": "softmax", "cutoff_power": None}.items():
        if model.get(key) != expected:
            raise ValueError(f"This ablation requires model.{key}={expected}")
    if model["global_tokens"] < 1:
        raise ValueError("Both requested ablations retain the global path")
    name = workspace_for(config).name
    if variant == "global_only":
        separate = name.startswith("global_only_nc")
    else:
        separate = name == "no_weights_bias" or name.startswith("no_weights_bias_")
    if not separate:
        raise ValueError("Use a separate global_only_nc* or no_weights_bias workspace")


def load_config(path):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    if "extends" in config:
        reference = yaml.safe_load((path.parent / config.pop("extends")).read_text())
        if not isinstance(reference, dict) or "extends" in reference:
            raise ValueError("extends must identify one self-contained reference config")
        config = _merge(reference, config)
    config["_config_path"] = str(path)
    validate_config(config)
    return config


def resolve_config(config, *, device="auto", epochs=None):
    config = copy.deepcopy(config)
    config["training"]["device"] = device
    if epochs is not None:
        config["training"]["epochs"] = epochs
        config["experiment"]["debug_epochs"] = epochs
    validate_config(config)
    return config

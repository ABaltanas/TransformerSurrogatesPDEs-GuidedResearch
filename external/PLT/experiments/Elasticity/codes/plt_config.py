"""Configuration contract for PLT on the standard Elasticity benchmark."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from experiments.common import (
    config_fingerprint,
    dump_config,
    positive_float,
    positive_int,
    serializable_config,
    validate_batch_scheduler,
)

from .paths import EXPERIMENT_ROOT, resolve_experiment_path


MODEL_NAME = "PLT_LIT"
CHECKPOINT_MODEL_NAME = "ELASTICITY_PLT_LIT"
EXPERIMENT_FAMILY = "geo_fno_elasticity_plt_lit"


def default_config() -> Path:
    return EXPERIMENT_ROOT / "configs" / "plt.yaml"


def resolve_decoder_radius(config: Mapping[str, Any]) -> float:
    """Radius for retained-center processing and decoding, leaving input support fixed."""
    model = config["model"]
    radius = float(model["radius"])
    setting = model.get("decoder_radius")
    if setting is not None:
        if str(model.get("decoder_source_mode", "full")).lower() != "centers":
            raise ValueError("model.decoder_radius requires decoder_source_mode='centers'")
        if setting == "sqrt_density":
            sampling = config["sampling"]
            sources = positive_int(
                sampling["source_points_per_field"], "sampling.source_points_per_field",
            )
            centers = positive_int(
                sampling["source_centers_per_field"], "sampling.source_centers_per_field",
            )
            radius *= math.sqrt(sources / centers)
        else:
            if isinstance(setting, bool):
                raise ValueError("model.decoder_radius must not be a boolean")
            try:
                radius = float(setting)
            except (TypeError, ValueError) as error:
                raise ValueError("model.decoder_radius must be null, positive, or 'sqrt_density'") from error
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("model.decoder_radius must resolve to a finite positive value")
    return radius


def validate_config(config: Mapping[str, Any]) -> None:
    required = {"experiment", "data", "model", "sampling", "training", "evaluation"}
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")
    experiment = config["experiment"]
    data = config["data"]
    model = config["model"]
    sampling = config["sampling"]
    training = config["training"]
    evaluation = config["evaluation"]

    if str(experiment.get("name", "")).lower() != "plt":
        raise ValueError("experiment.name must be 'plt'")
    if str(experiment.get("protocol")) != "first_1000_last_200":
        raise ValueError("Only the published first-1000/last-200 protocol is implemented")
    positive_int(experiment.get("seed", 0), "experiment.seed", allow_zero=True)

    if str(data.get("split")) != "first_train_last_test":
        raise ValueError("data.split must be 'first_train_last_test'")
    for key in ("total_samples", "points_per_field", "train_samples", "test_samples"):
        positive_int(data[key], f"data.{key}")
    if int(data["total_samples"]) != 2000 or int(data["points_per_field"]) != 972:
        raise ValueError("The published arrays contain 2000 samples with 972 points")
    if int(data["train_samples"]) != 1000 or int(data["test_samples"]) != 200:
        raise ValueError("The published split uses 1000 train and 200 test samples")
    if data.get("coordinate_domain") != [[0.0, 1.0], [0.0, 1.0]]:
        raise ValueError("The Elasticity coordinates use the non-periodic unit square")
    if str(data.get("output_normalization")) != "global_unit_gaussian":
        raise ValueError("The reference protocol uses global unit-Gaussian targets")
    if str(data.get("measure_estimator")) != "knn":
        raise ValueError("Only the cached kNN physical-volume estimator is implemented")
    positive_int(data.get("measure_neighbors", 8), "data.measure_neighbors")
    positive_float(data.get("normalization_epsilon", 1.0e-8), "data.normalization_epsilon")

    if str(model.get("name", "")).upper() != MODEL_NAME:
        raise ValueError(f"model.name must be {MODEL_NAME}")
    if int(model.get("source_channels", -1)) != 0:
        raise ValueError("Elasticity is a geometry-to-stress map and uses source_channels=0")
    for key in (
        "out_channels", "spatial_dim", "hidden_channels", "source_layers", "layers",
        "heads", "qk_channels", "max_neighbors", "global_every",
        "relative_hidden_channels",
    ):
        positive_int(model[key], f"model.{key}")
    positive_int(model.get("global_tokens", 0), "model.global_tokens", allow_zero=True)
    for key in ("radius", "mlp_ratio"):
        positive_float(model[key], f"model.{key}")
    positive_float(model.get("dropout", 0.0), "model.dropout", allow_zero=True)
    if str(model.get("attention_backend", "")).lower() not in {"csr", "csr_fused"}:
        raise ValueError("model.attention_backend must be 'csr' or 'csr_fused'")
    if str(model.get("source_processing", "")).lower() != "center_compress":
        raise ValueError("model.source_processing must be 'center_compress'")
    decoder_source_mode = str(model.get("decoder_source_mode", "")).lower()
    if decoder_source_mode != "centers":
        raise ValueError("model.decoder_source_mode must be 'centers'")
    if str(model.get("source_execution", "full")).lower() not in {"full", "active_compact"}:
        raise ValueError("model.source_execution must be 'full' or 'active_compact'")
    if decoder_source_mode == "centers" and str(sampling.get("center_policy", "random")).lower() != "fps":
        raise ValueError("The Elasticity center-only adapter requires cached FPS centers")

    n_points = int(data["points_per_field"])
    center_policy = str(sampling.get("center_policy", "random")).lower()
    if center_policy not in {"random", "fps"}:
        raise ValueError("sampling.center_policy must be 'random' or 'fps'")
    evaluation_center_policy = str(sampling.get("evaluation_center_policy", center_policy)).lower()
    if evaluation_center_policy != center_policy:
        raise ValueError("Elasticity uses the same cached center_policy for training and evaluation")
    for key in (
        "source_points_per_field", "query_points_per_field",
        "source_centers_per_field", "global_source_points_per_field",
    ):
        value = positive_int(sampling[key], f"sampling.{key}")
        if value > n_points:
            raise ValueError(f"sampling.{key} cannot exceed {n_points}")
    if int(sampling["source_points_per_field"]) != n_points:
        raise ValueError("This benchmark keeps every geometry point as a source")
    if int(sampling["source_centers_per_field"]) > int(sampling["source_points_per_field"]):
        raise ValueError("source centers cannot exceed source points")
    if int(sampling["global_source_points_per_field"]) > int(sampling["source_points_per_field"]):
        raise ValueError("global source points cannot exceed source points")
    resolve_decoder_radius(config)
    if str(sampling.get("geometry")) != "sample_specific_precomputed_radius_graph_csr":
        raise ValueError("Unsupported sampling.geometry")

    positive_int(training["field_batch_size"], "training.field_batch_size")
    positive_int(training["epochs"], "training.epochs")
    positive_int(training["evaluate_every"], "training.evaluate_every")
    if str(training.get("loss")) != "relative_l2":
        raise ValueError("Only relative_l2 training is implemented")
    optimizer = training["optimizer"]
    if str(optimizer.get("name", "")).lower() not in {"adam", "adamw"}:
        raise ValueError("optimizer must be Adam or AdamW")
    positive_float(optimizer["learning_rate"], "optimizer.learning_rate")
    positive_float(optimizer.get("weight_decay", 0.0), "optimizer.weight_decay", allow_zero=True)
    validate_batch_scheduler(training)
    if str(evaluation.get("metric")) != "relative_l2":
        raise ValueError("evaluation.metric must be relative_l2")
    positive_int(evaluation["field_batch_size"], "evaluation.field_batch_size")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = (default_config() if path is None else Path(path)).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {config_path}")
    result = copy.deepcopy(config)
    result["_config_path"] = str(config_path)
    validate_config(result)
    return result


def resolve_config(
    config: Mapping[str, Any],
    *,
    device: str | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    result = copy.deepcopy(dict(config))
    result["training"]["device"] = "auto" if device is None else str(device)
    if epochs is not None:
        result["training"]["epochs"] = int(epochs)
        result["experiment"]["debug_epochs"] = int(epochs)
    validate_config(result)
    return result


def workspace_for(config: Mapping[str, Any]) -> Path:
    return resolve_experiment_path(config["experiment"]["workspace_root"])


__all__ = [
    "CHECKPOINT_MODEL_NAME", "EXPERIMENT_FAMILY", "MODEL_NAME",
    "config_fingerprint", "default_config", "dump_config", "load_config",
    "resolve_config", "resolve_decoder_radius", "serializable_config", "validate_config", "workspace_for",
]

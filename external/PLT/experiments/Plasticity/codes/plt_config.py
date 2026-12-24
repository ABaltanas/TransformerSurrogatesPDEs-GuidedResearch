"""Configuration contract for direct time-conditioned Plasticity PLT."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from experiments.common import dump_config, positive_float, positive_int

from .paths import EXPERIMENT_ROOT, resolve_experiment_path


MODEL_NAME = "PLT_LIT"
CHECKPOINT_MODEL_NAME = "PLASTICITY_PLT_LIT_ZERO_ADANORM"
EXPERIMENT_FAMILY = "geo_fno_plasticity_direct_time_conditioned_plt_lit"


def default_config() -> Path:
    return EXPERIMENT_ROOT / "configs" / "plt.yaml"


def resolve_decoder_radius(config: Mapping[str, Any]) -> float:
    """Radius for retained-center processing/decoding on the 2D material grid."""
    model = config["model"]
    setting = model.get("decoder_radius")
    radius = float(model["radius"])
    if setting is not None:
        if str(model.get("decoder_source_mode", "full")).lower() != "centers":
            raise ValueError("decoder_radius requires decoder_source_mode='centers'")
        if setting == "sqrt_density":
            sampling = config["sampling"]
            sources = positive_int(sampling["source_points_per_field"], "source_points_per_field")
            centers = positive_int(sampling["source_centers_per_field"], "source_centers_per_field")
            radius *= math.sqrt(sources / centers)
        else:
            try:
                radius = float(setting)
            except (TypeError, ValueError) as error:
                raise ValueError("decoder_radius must be null, positive, or 'sqrt_density'") from error
            if isinstance(setting, bool):
                raise ValueError("decoder_radius must not be a boolean")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Resolved decoder_radius must be finite and positive")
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
    positive_int(experiment.get("seed", 0), "experiment.seed", allow_zero=True)

    shape = tuple(int(value) for value in data["grid_shape"])
    if len(shape) != 2 or any(value < 2 for value in shape):
        raise ValueError("data.grid_shape must contain two sizes >= 2")
    n_points = shape[0] * shape[1]
    if int(data["points_per_field"]) != n_points:
        raise ValueError("data.points_per_field must equal the grid-shape product")
    for key in (
        "total_samples", "train_samples", "test_samples", "timesteps",
        "deformation_channels",
    ):
        positive_int(data[key], f"data.{key}")
    if int(data["train_samples"]) + int(data["test_samples"]) > int(
        data["total_samples"]
    ):
        raise ValueError("train_samples + test_samples exceeds total_samples")
    if str(data.get("split")) != "first_train_last_test":
        raise ValueError("data.split must be first_train_last_test")
    if len(data["time_domain"]) != 2 or not (
        float(data["time_domain"][1]) > float(data["time_domain"][0])
    ):
        raise ValueError("data.time_domain must contain increasing bounds")
    if str(data.get("input_normalization")) != "global_unit_gaussian":
        raise ValueError("input_normalization must be global_unit_gaussian")
    if str(data.get("output_normalization")) != "channelwise_unit_gaussian":
        raise ValueError("output_normalization must be channelwise_unit_gaussian")
    positive_float(data.get("normalization_epsilon", 1.0e-8), "data.normalization_epsilon")

    if str(model.get("name", "")).upper() != MODEL_NAME:
        raise ValueError(f"model.name must be {MODEL_NAME}")
    for key in (
        "source_channels", "out_channels", "spatial_dim", "hidden_channels",
        "source_layers", "layers", "heads", "qk_channels", "max_neighbors",
        "global_every", "relative_hidden_channels", "condition_embedding_dim",
        "condition_fourier_frequencies",
    ):
        positive_int(model[key], f"model.{key}")
    if int(model["source_channels"]) != 1:
        raise ValueError("Plasticity uses one load channel")
    if int(model["out_channels"]) != int(data["deformation_channels"]):
        raise ValueError("model.out_channels must match deformation_channels")
    if int(model["spatial_dim"]) != 2:
        raise ValueError("Plasticity material coordinates are two-dimensional")
    positive_int(model.get("global_tokens", 0), "model.global_tokens", allow_zero=True)
    for key in ("radius", "mlp_ratio", "condition_max_frequency"):
        positive_float(model[key], f"model.{key}")
    positive_float(model.get("dropout", 0.0), "model.dropout", allow_zero=True)
    if str(model.get("conditioning", "")).lower() != "zero_adanorm":
        raise ValueError("Plasticity direct-time PLT uses conditioning=zero_adanorm")
    if str(model.get("condition_encoder", "")).lower() != "sinusoidal_mlp":
        raise ValueError("condition_encoder must be sinusoidal_mlp")
    if str(model.get("attention_backend", "")).lower() not in {"csr", "csr_fused"}:
        raise ValueError("attention_backend must be csr or csr_fused")
    if str(model.get("source_processing", "")).lower() != "center_compress":
        raise ValueError("model.source_processing must be 'center_compress'")
    decoder_source_mode = str(model.get("decoder_source_mode", "")).lower()
    if decoder_source_mode != "centers":
        raise ValueError("model.decoder_source_mode must be 'centers'")
    if str(model.get("source_execution", "full")).lower() not in {"full", "active_compact"}:
        raise ValueError("source_execution must be full or active_compact")

    for key in (
        "source_points_per_field", "query_points_per_field",
        "source_centers_per_field", "global_source_points_per_field",
    ):
        count = positive_int(sampling[key], f"sampling.{key}")
        if count > n_points:
            raise ValueError(f"sampling.{key} cannot exceed {n_points}")
    if int(sampling["source_points_per_field"]) != n_points:
        raise ValueError("The direct operator retains every material point as source")
    resolve_decoder_radius(config)

    positive_int(training["field_batch_size"], "training.field_batch_size")
    positive_int(training["epochs"], "training.epochs")
    positive_int(training["evaluate_every"], "training.evaluate_every")
    sampled_times = positive_int(training["times_per_field"], "training.times_per_field")
    if sampled_times > int(data["timesteps"]):
        raise ValueError("training.times_per_field cannot exceed data.timesteps")
    if str(training.get("loss")) != "relative_l2":
        raise ValueError("Only relative_l2 training is implemented")
    optimizer = training["optimizer"]
    if str(optimizer.get("name", "")).lower() not in {"adam", "adamw"}:
        raise ValueError("optimizer must be Adam or AdamW")
    positive_float(optimizer["learning_rate"], "optimizer.learning_rate")
    positive_float(optimizer.get("weight_decay", 0.0), "optimizer.weight_decay", allow_zero=True)
    scheduler = training["scheduler"]
    if str(scheduler.get("name", "")).lower() != "one_cycle_lr":
        raise ValueError("The Plasticity runner uses OneCycleLR")
    positive_float(scheduler["max_learning_rate"], "scheduler.max_learning_rate")
    pct_start = float(scheduler.get("pct_start", 0.3))
    if not 0.0 < pct_start < 1.0:
        raise ValueError("scheduler.pct_start must lie in (0,1)")

    positive_int(evaluation["field_batch_size"], "evaluation.field_batch_size")
    positive_int(evaluation["time_batch_size"], "evaluation.time_batch_size")
    if str(evaluation.get("selection_metric")) not in {
        "mean_time_relative_l2", "full_trajectory_relative_l2"
    }:
        raise ValueError("Unsupported evaluation.selection_metric")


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
    config: Mapping[str, Any], *, device: str | None = None,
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
    "default_config", "dump_config", "load_config", "resolve_config", "resolve_decoder_radius",
    "validate_config", "workspace_for",
]

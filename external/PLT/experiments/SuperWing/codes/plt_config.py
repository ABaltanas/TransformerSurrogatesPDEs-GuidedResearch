"""Configuration contract for PLT on the SuperWing surface benchmark."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from experiments.common import dump_config, positive_float, positive_int
from experiments.common.schedulers import validate_batch_scheduler

from .paths import EXPERIMENT_ROOT, resolve_experiment_path


MODEL_NAME = "PLT_LIT"
CHECKPOINT_MODEL_NAME = "SUPERWING_SURFACE_PLT_LIT"
EXPERIMENT_FAMILY = "superwing_surface_plt_lit"


def default_config() -> Path:
    return EXPERIMENT_ROOT / "configs" / "plt.yaml"


def resolve_decoder_radius(config: Mapping[str, Any]) -> float:
    """Resolve the experiment's center-decoder graph radius in normalized units.

    Missing/null preserves the encoder radius. A number selects an explicit
    radius. ``sqrt_density`` compensates for subsampling a 2D surface, not a
    3D volume. It does not change fine-source graphs, centers, or the neighbor
    cap. Later encoder blocks use the same radius between centers.
    """
    model = config["model"]
    setting = model.get("decoder_radius")
    radius = float(model["radius"])
    if setting is not None:
        if str(model.get("decoder_source_mode", "full")).lower() != "centers":
            raise ValueError("model.decoder_radius requires decoder_source_mode='centers'")
        if setting == "sqrt_density":
            sampling = config["sampling"]
            n_sources = positive_int(sampling["source_points_per_field"], "sampling.source_points_per_field")
            n_centers = positive_int(sampling["source_centers_per_field"], "sampling.source_centers_per_field")
            if n_centers > n_sources:
                raise ValueError("source_centers_per_field cannot exceed source_points_per_field")
            radius *= math.sqrt(n_sources / n_centers)
        else:
            try:
                radius = float(setting)
            except (TypeError, ValueError) as error:
                raise ValueError("model.decoder_radius must be null, a positive number, or 'sqrt_density'") from error
            if isinstance(setting, bool):
                raise ValueError("model.decoder_radius must not be a boolean")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("The resolved decoder_radius must be finite and positive")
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

    backend = str(data.get("backend", "")).lower()
    if backend not in {"full", "sample_npz"}:
        raise ValueError("data.backend must be full or sample_npz")
    shape = tuple(int(value) for value in data["grid_shape"])
    vertex_shape = tuple(int(value) for value in data["vertex_grid_shape"])
    if len(shape) != 2 or any(value < 2 for value in shape):
        raise ValueError("data.grid_shape must contain two sizes >= 2")
    if vertex_shape != (shape[0] + 1, shape[1] + 1):
        raise ValueError("vertex_grid_shape must be one larger along both axes")
    n_points = shape[0] * shape[1]
    if int(data["points_per_field"]) != n_points:
        raise ValueError("data.points_per_field must equal the grid-shape product")
    for key in ("train_samples", "test_samples"):
        positive_int(data[key], f"data.{key}")
    if backend == "full":
        for key in (
            "raw_root", "geometry_file", "vertex_geometry_file", "target_file",
            "index_file", "training_index_file",
        ):
            if not str(data.get(key, "")):
                raise ValueError(f"data.{key} is required for the full backend")
    elif not str(data.get("sample_file", "")):
        raise ValueError("data.sample_file is required for sample_npz")
    if list(data.get("target_names", [])) != ["Cp", "Cf_tau", "Cf_z"]:
        raise ValueError("target_names must be [Cp, Cf_tau, Cf_z]")
    if len(data.get("target_scale_factors", [])) != 3:
        raise ValueError("target_scale_factors must contain three values")
    bounds = data.get("condition_bounds", [])
    if len(bounds) != 2 or any(len(pair) != 2 or pair[1] <= pair[0] for pair in bounds):
        raise ValueError("condition_bounds must contain increasing AoA and Mach bounds")
    if str(data.get("measure_estimator")) != "structured_surface_cell_area":
        raise ValueError("SuperWing uses structured_surface_cell_area measures")
    if str(data.get("coordinate_normalization")) != "training_isotropic_unit_box":
        raise ValueError("coordinate_normalization must be training_isotropic_unit_box")
    if str(data.get("metric_normalization")) not in {
        "per_sample_target_channel_range",
        "representative_channel_range",
    }:
        raise ValueError(
            "metric_normalization must be per_sample_target_channel_range"
        )

    if str(model.get("name", "")).upper() != MODEL_NAME:
        raise ValueError(f"model.name must be {MODEL_NAME}")
    for key in (
        "out_channels", "spatial_dim", "hidden_channels",
        "source_layers", "layers", "heads", "qk_channels", "max_neighbors",
        "global_every", "relative_hidden_channels",
    ):
        positive_int(model[key], f"model.{key}")
    positive_int(model["source_channels"], "model.source_channels", allow_zero=True)
    if int(model["source_channels"]) not in {0, 2}:
        raise ValueError("source_channels must be 0 (geometry only) or 2 (AoA and Mach)")
    if int(model["out_channels"]) != 3:
        raise ValueError("SuperWing predicts three surface-flow channels")
    if int(model["spatial_dim"]) != 3:
        raise ValueError("SuperWing surface coordinates are three-dimensional")
    positive_int(model.get("global_tokens", 0), "model.global_tokens", allow_zero=True)
    positive_float(model["radius"], "model.radius")
    positive_float(model["mlp_ratio"], "model.mlp_ratio")
    positive_float(model.get("dropout", 0.0), "model.dropout", allow_zero=True)
    if str(model.get("attention_backend", "")).lower() not in {"csr", "csr_fused"}:
        raise ValueError("attention_backend must be csr or csr_fused")
    conditioning = str(model.get("conditioning", "none"))
    if conditioning not in {"none", "zero_adanorm"}:
        raise ValueError("conditioning must be none or zero_adanorm")
    if conditioning == "zero_adanorm":
        positive_int(model.get("condition_embedding_dim"), "model.condition_embedding_dim")
    if int(model["source_channels"]) == 0 and conditioning != "zero_adanorm":
        raise ValueError("Geometry-only lifting requires zero_adanorm operating-condition injection")
    if str(model.get("source_processing", "")).lower() != "center_compress":
        raise ValueError("model.source_processing must be 'center_compress'")
    decoder_source_mode = str(model.get("decoder_source_mode", "")).lower()
    if decoder_source_mode != "centers":
        raise ValueError("model.decoder_source_mode must be 'centers'")
    if str(model.get("source_execution", "full")) not in {"full", "active_compact"}:
        raise ValueError("source_execution must be full or active_compact")

    for key in (
        "source_points_per_field", "query_points_per_field",
        "source_centers_per_field", "global_source_points_per_field",
    ):
        count = positive_int(sampling[key], f"sampling.{key}")
        if count > n_points:
            raise ValueError(f"sampling.{key} cannot exceed {n_points}")
    if int(sampling["source_points_per_field"]) != n_points:
        raise ValueError("The complete surface is retained as source support")
    resolve_decoder_radius(config)
    if str(sampling.get("geometry")) != "shape_specific_precomputed_radius_graph_csr":
        raise ValueError("Unsupported sampling.geometry")
    center_policy = str(sampling.get("center_policy", "independent_uniform_without_replacement"))
    if center_policy not in {"independent_uniform_without_replacement", "fps"}:
        raise ValueError("center_policy must be independent_uniform_without_replacement or fps")
    if decoder_source_mode == "centers" and center_policy != "fps":
        raise ValueError("Center-only SuperWing decoding requires cached FPS centers")
    expected_evaluation = "fps" if center_policy == "fps" else "fixed_seed_uniform_without_replacement"
    if str(sampling.get("evaluation_center_policy", expected_evaluation)) != expected_evaluation:
        raise ValueError("Training and evaluation must use matching source-center policies")
    positive_int(sampling.get("fps_workers", 1), "sampling.fps_workers")
    if not isinstance(data.get("preload", False), bool):
        raise ValueError("data.preload must be a boolean")
    if data.get("preload", False) and any(
        int(section.get("num_workers", 0)) != 0 for section in (training, evaluation)
    ):
        raise ValueError("CPU-RAM preloading requires train/evaluation num_workers=0")

    positive_int(training["field_batch_size"], "training.field_batch_size")
    positive_int(training["epochs"], "training.epochs")
    positive_int(training["evaluate_every"], "training.evaluate_every")
    if str(training.get("loss")).lower() != "mse":
        raise ValueError("The published SuperWing training objective is MSE")
    optimizer = training["optimizer"]
    if str(optimizer.get("name", "")).lower() not in {"adam", "adamw"}:
        raise ValueError("optimizer must be Adam or AdamW")
    positive_float(optimizer["learning_rate"], "optimizer.learning_rate")
    positive_float(optimizer.get("weight_decay", 0.0), "optimizer.weight_decay", allow_zero=True)
    validate_batch_scheduler(training)

    positive_int(evaluation["field_batch_size"], "evaluation.field_batch_size")
    if str(evaluation.get("selection_metric")) != "mean_channel_normalized_mae":
        raise ValueError("selection_metric must be mean_channel_normalized_mae")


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
    "CHECKPOINT_MODEL_NAME", "EXPERIMENT_FAMILY", "MODEL_NAME", "default_config",
    "dump_config", "load_config", "resolve_config", "resolve_decoder_radius",
    "validate_config", "workspace_for",
]

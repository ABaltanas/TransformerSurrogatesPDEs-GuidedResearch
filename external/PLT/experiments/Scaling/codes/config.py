"""Configuration validation for the irregular scaling study."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("scaling config must be a mapping")
    profile = config.get("profile")
    models = config.get("models")
    if not isinstance(profile, dict) or not isinstance(models, dict):
        raise ValueError("config requires profile and models mappings")
    scales = [int(value) for value in profile.get("scales", [])]
    if not scales or any(value < 1 or value & (value - 1) for value in scales):
        raise ValueError("profile.scales must contain positive powers of two")
    if int(profile.get("batch_size", 0)) != 1:
        raise ValueError("the controlled study requires batch_size: 1")
    if str(profile.get("dtype", "")).lower() != "float32":
        raise ValueError("the controlled study requires dtype: float32")
    if bool(profile.get("compile", False)):
        raise ValueError("torch.compile is disabled in the controlled study")
    if bool(profile.get("activation_checkpointing", False)):
        raise ValueError(
            "A global checkpointing wrapper is not supported; use model-specific "
            "execution options instead"
        )
    if str(profile.get("optimizer", "")).lower() != "adamw":
        raise ValueError("the controlled study requires optimizer: adamw")
    if int(profile.get("warmup_steps", -1)) < 1:
        raise ValueError("profile.warmup_steps must be positive")
    if int(profile.get("measured_steps", 0)) < 1:
        raise ValueError("profile.measured_steps must be positive")
    if int(profile.get("repeats", 0)) < 1:
        raise ValueError("profile.repeats must be positive")
    target_parameters = profile.get("target_parameters")
    if target_parameters is not None:
        target_parameters = int(target_parameters)
        if target_parameters < 1:
            raise ValueError("profile.target_parameters must be positive")
        tolerance = float(profile.get("parameter_tolerance_fraction", -1.0))
        if tolerance < 0.0:
            raise ValueError(
                "profile.parameter_tolerance_fraction must be non-negative"
            )
    base_points = int(profile.get("base_points", 0))
    for key in ("query_points", "source_centers", "global_source_points"):
        amount = int(profile.get(key, 0))
        if amount < 1 or amount > base_points:
            raise ValueError(f"profile.{key} must be in [1, base_points]")
    enabled = [
        name for name, value in models.items() if bool(value.get("enabled", True))
    ]
    if not enabled:
        raise ValueError("at least one model must be enabled")
    config["_config_path"] = str(path)
    config["_enabled_models"] = enabled
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def point_count(config: dict[str, Any], scale: int) -> int:
    return int(config["profile"]["base_points"]) * int(scale)


def resolve_model_settings(
    config: dict[str, Any], model_name: str, scale: int = 1
) -> dict[str, Any]:
    """Resolve model settings whose sizes follow the point-cloud scale."""

    scale = int(scale)
    if scale < 1:
        raise ValueError("scale must be positive")
    name = str(model_name).lower()
    try:
        settings = dict(config["models"][name])
    except KeyError as error:
        raise KeyError(f"unknown model {model_name!r}") from error
    scaled_keys = settings.get("scale_with_profile", [])
    if not isinstance(scaled_keys, list):
        raise ValueError(f"models.{name}.scale_with_profile must be a list")
    for key in scaled_keys:
        if key not in settings:
            raise ValueError(
                f"models.{name}.scale_with_profile references missing key {key!r}"
            )
        base_value = int(settings[key])
        if base_value < 1:
            raise ValueError(f"models.{name}.{key} must be positive")
        settings[key] = base_value * scale
    return settings


__all__ = [
    "REPOSITORY_ROOT",
    "load_config",
    "point_count",
    "resolve_model_settings",
    "resolve_path",
]

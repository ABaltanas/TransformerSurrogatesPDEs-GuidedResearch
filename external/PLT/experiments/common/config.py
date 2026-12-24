"""Small configuration primitives shared by benchmark runners."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def serializable_config(config: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(config))
    result.pop("_config_path", None)
    result.get("training", {}).pop("device", None)
    return result


def config_fingerprint(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        serializable_config(config), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    result = int(value)
    minimum = 0 if allow_zero else 1
    if result < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def positive_float(value: Any, name: str, *, allow_zero: bool = False) -> float:
    result = float(value)
    valid = result >= 0.0 if allow_zero else result > 0.0
    if not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def configured_resolution(config: Mapping[str, Any]) -> int:
    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("data must be a mapping")
    if "resolution" in data:
        return int(data["resolution"])
    resolutions = [int(value) for value in data.get("resolutions", [])]
    if len(resolutions) != 1:
        raise ValueError("data.resolutions must contain exactly one resolution")
    return resolutions[0]


def dump_config(config: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(serializable_config(config), stream, sort_keys=False)


__all__ = [
    "config_fingerprint",
    "configured_resolution",
    "dump_config",
    "positive_float",
    "positive_int",
    "serializable_config",
]

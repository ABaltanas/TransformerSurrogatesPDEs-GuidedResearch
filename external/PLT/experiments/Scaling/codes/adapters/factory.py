"""Construct one model adapter from the controlled scaling configuration."""

from __future__ import annotations

from typing import Any

from ..config import resolve_model_settings
from .base import ProfileAdapter
from .center_compress import CenterCompressAdapter
from .transolver import TransolverAdapter, TransolverPlusAdapter
from .upt import UPTAdapter


_ADAPTERS: dict[str, type[ProfileAdapter]] = {
    "plt_center_compress": CenterCompressAdapter,
    "plt_center_compress_fixed_centers": CenterCompressAdapter,
    "transolver_l": TransolverAdapter,
    "transolver_plus_l": TransolverPlusAdapter,
    "upt": UPTAdapter,
}


def build_adapter(
    config: dict[str, Any], model_name: str, *, scale: int = 1
) -> ProfileAdapter:
    """Build an enabled adapter without importing unrelated baselines."""

    name = str(model_name).lower()
    if name not in config["models"]:
        raise KeyError(f"unknown model {model_name!r}")
    settings = resolve_model_settings(config, name, scale)
    if not bool(settings.get("enabled", True)):
        raise ValueError(f"model {name!r} is disabled in the configuration")
    if name == 'aerojepa':
        from .aerojepa import AeroJEPAAdapter
        return AeroJEPAAdapter(config['profile'], settings)
    try:
        adapter_type = _ADAPTERS[name]
    except KeyError as error:
        available = ", ".join(sorted(_ADAPTERS))
        raise KeyError(f"no adapter for {name!r}; available: {available}") from error
    return adapter_type(config["profile"], settings)


__all__ = ["build_adapter"]

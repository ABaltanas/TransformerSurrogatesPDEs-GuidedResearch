"""Synthetic cloud preparation and model-specific graph loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from .adapters.base import ProfileBatch


def grid_shape(base_shape: tuple[int, int], scale: int) -> tuple[int, int]:
    """Double the shorter grid axis until the requested power-of-two scale."""

    if scale < 1 or scale & (scale - 1):
        raise ValueError("scale must be a positive power of two")
    rows, columns = map(int, base_shape)
    remaining = int(scale)
    while remaining > 1:
        if rows <= columns:
            rows *= 2
        else:
            columns *= 2
        remaining //= 2
    return rows, columns


def prepare_cloud(config: dict[str, Any], scale: int, *, overwrite: bool = False) -> Path:
    from .center_compress_clouds import prepare_common
    return prepare_common(config, scale, overwrite=overwrite)


def prepare_model_cloud(config: dict[str, Any], scale: int, model_name: str,
                        *, overwrite: bool = False) -> Path:
    if model_name == 'aerojepa':
        from .aerojepa_clouds import prepare_graph
        return prepare_graph(config, scale, overwrite=overwrite)
    from .center_compress_clouds import prepare_graph
    return prepare_graph(config, scale, model_name, overwrite=overwrite)


def load_cloud(config: dict[str, Any], scale: int, *, model_name: str | None = None,
               prepare: bool = True) -> ProfileBatch:
    if model_name == 'aerojepa':
        from .aerojepa_clouds import load_batch
        return load_batch(config, scale, prepare=prepare)
    from .center_compress_clouds import load_batch
    return load_batch(config, scale, model_name, prepare=prepare)


__all__ = ["grid_shape", "load_cloud", "prepare_cloud", "prepare_model_cloud"]

"""Model adapters used by the controlled scaling benchmark."""

from typing import Any

from .base import ProfileAdapter, ProfileBatch


def build_adapter(
    config: dict[str, Any], model_name: str, *, scale: int = 1
) -> ProfileAdapter:
    """Load optional baseline dependencies only when a model is constructed."""

    from .factory import build_adapter as _build_adapter

    return _build_adapter(config, model_name, scale=scale)

__all__ = ["ProfileAdapter", "ProfileBatch", "build_adapter"]

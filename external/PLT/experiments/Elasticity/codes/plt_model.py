"""PLT model construction for the Elasticity benchmark."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pointset_transformer import BoxDomain
from pointset_transformer import PLT
from experiments.common import (
    build_plt,
    count_trainable_parameters,
    package_source_fingerprint,
    source_tree_fingerprint,
)


def experiment_source_fingerprint() -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[3]
    return source_tree_fingerprint(
        (
            repository_root / "experiments" / "common",
            repository_root / "experiments" / "Elasticity" / "codes",
        ),
        relative_to=repository_root,
    )


def build_model(model_config: Mapping[str, Any]) -> PLT:
    return build_plt(model_config, domain=BoxDomain.unit(2, periodic=False))


__all__ = [
    "build_model", "count_trainable_parameters", "experiment_source_fingerprint",
    "package_source_fingerprint",
]

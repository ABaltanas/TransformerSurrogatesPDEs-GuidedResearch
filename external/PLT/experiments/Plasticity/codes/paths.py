"""Repository-relative paths for the Plasticity experiment."""

from __future__ import annotations

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = REPOSITORY_ROOT / "experiments" / "Plasticity"


def resolve_experiment_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPOSITORY_ROOT / path


__all__ = ["EXPERIMENT_ROOT", "REPOSITORY_ROOT", "resolve_experiment_path"]

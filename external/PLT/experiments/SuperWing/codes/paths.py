"""Repository-relative paths for the SuperWing experiment."""

from __future__ import annotations

from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = EXPERIMENT_ROOT.parents[1]


def resolve_experiment_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPOSITORY_ROOT / path


__all__ = ["EXPERIMENT_ROOT", "REPOSITORY_ROOT", "resolve_experiment_path"]


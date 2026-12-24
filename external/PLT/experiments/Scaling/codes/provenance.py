"""Configuration digest for scaling measurements."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def source_provenance(config_path: str | Path) -> dict[str, Any]:
    return {"config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest()}


__all__ = ["source_provenance"]

"""Aggregate isolated scaling profiles into numerical JSON and CSV summaries."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return statistics.median(values) if values else None


def aggregate(config: dict[str, Any]) -> list[dict[str, Any]]:
    root = resolve_path(config["profile"]["result_root"])
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(root.glob("*/scale_*/repeat_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        grouped[(str(record["model"]), int(record["scale"]))].append(record)

    summary: list[dict[str, Any]] = []
    for model in config["_enabled_models"]:
        for scale in [int(value) for value in config["profile"]["scales"]]:
            records = grouped.get((model, scale), [])
            successful = [row for row in records if row.get("status") == "ok"]
            if successful:
                status = "ok"
            elif any(row.get("status") == "oom" for row in records):
                status = "oom"
            elif records:
                status = "error"
            else:
                status = "missing"
            environment_rows = [
                row.get("environment", {}) for row in records if row.get("environment")
            ]
            gpu_totals = [
                int(row["gpu_total_bytes"])
                for row in environment_rows
                if row.get("gpu_total_bytes") is not None
            ]
            summary.append(
                {
                    "model": model,
                    "scale": scale,
                    "points": int(config["profile"]["base_points"]) * scale,
                    "status": status,
                    "completed_repeats": len(successful),
                    "attempted_repeats": len(records),
                    "parameters": _median(successful, "parameters"),
                    "peak_allocated_bytes": _median(
                        successful, "peak_allocated_bytes"
                    ),
                    "peak_reserved_bytes": _median(successful, "peak_reserved_bytes"),
                    "step_seconds": _median(successful, "median_step_seconds"),
                    "training_flops": _median(successful, "training_flops"),
                    "gpu_total_bytes": (
                        statistics.median(gpu_totals) if gpu_totals else None
                    ),
                }
            )
    return summary


def _write_summary(root: Path, rows: list[dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    columns = list(rows[0]) if rows else []
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="experiments/Scaling/configs/irregular.yaml"
    )
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    rows = aggregate(config)
    root = resolve_path(config["profile"]["result_root"])
    _write_summary(root, rows)
    counts = defaultdict(int)
    for row in rows:
        counts[row["status"]] += 1
    print(
        "Wrote "
        f"{root / 'summary.csv'} and {root / 'summary.json'}; "
        + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())),
        flush=True,
    )


if __name__ == "__main__":
    main()

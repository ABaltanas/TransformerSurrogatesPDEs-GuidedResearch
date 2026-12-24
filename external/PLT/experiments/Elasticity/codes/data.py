"""Data preparation for the Geo-FNO standard Elasticity benchmark."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from .paths import resolve_experiment_path


CANONICAL_RAW_SHA256 = {
    "Random_UnitCell_XY_10.npy": "29c615b7c8b0ef94252e4def4cd9999653b8759104619eb728b91a1cac5b665f",
    "Random_UnitCell_sigma_10.npy": "eb8102b580001bab80ee99bfc33289f727491e1d8edab2a4a94abc37a348fa1a",
}


def sha256_file(path: Path, *, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ScalarNormalizer:
    mean: torch.Tensor
    std: torch.Tensor
    eps: float

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean.to(values)) / (self.std.to(values) + self.eps)

    def decode(self, values: torch.Tensor) -> torch.Tensor:
        return values * (self.std.to(values) + self.eps) + self.mean.to(values)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.cpu(), "std": self.std.cpu(), "eps": self.eps}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ScalarNormalizer":
        return cls(
            torch.as_tensor(state["mean"], dtype=torch.float32),
            torch.as_tensor(state["std"], dtype=torch.float32),
            float(state["eps"]),
        )


class ElasticityDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self, split: dict[str, torch.Tensor], *,
        source_center_indices: torch.Tensor | None = None,
        decoder_neighbor_indices: torch.Tensor | None = None,
    ) -> None:
        self.coordinates = split["coordinates"].contiguous()
        self.targets = split["targets"].contiguous()
        self.weights = split["weights"].contiguous()
        self.neighbor_indices = split["neighbor_indices"].contiguous()
        self.source_center_indices = source_center_indices
        self.decoder_neighbor_indices = decoder_neighbor_indices
        if decoder_neighbor_indices is not None and (
            source_center_indices is None
            or decoder_neighbor_indices.ndim != 3
            or decoder_neighbor_indices.shape[:2] != self.coordinates.shape[:2]
        ):
            raise ValueError("Decoder neighbor rows require per-geometry centers and one row per point")
        if source_center_indices is not None and (
            source_center_indices.ndim != 2
            or source_center_indices.shape[0] != len(self.coordinates)
        ):
            raise ValueError("Source centers must have one row per geometry")

    def __len__(self) -> int:
        return int(self.coordinates.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        sample = (
            self.coordinates[index],
            self.targets[index],
            self.weights[index],
            self.neighbor_indices[index],
        )
        if self.source_center_indices is not None:
            if self.decoder_neighbor_indices is not None:
                return (*sample, self.source_center_indices[index], self.decoder_neighbor_indices[index])
            return (*sample, self.source_center_indices[index])
        return sample


def raw_paths(config: dict[str, Any]) -> tuple[Path, Path]:
    data = config["data"]
    root = resolve_experiment_path(data["raw_root"])
    return root / str(data["coordinate_file"]), root / str(data["target_file"])


def processed_path(config: dict[str, Any]) -> Path:
    data = config["data"]
    model = config["model"]
    radius_tag = f"{float(model['radius']):.8g}".replace(".", "p")
    filename = (
        f"elasticity_plt_r{radius_tag}_k{int(model['max_neighbors'])}_"
        f"n{int(data['train_samples'])}_t{int(data['test_samples'])}.pt"
    )
    return resolve_experiment_path(data["processed_root"]) / filename


def _knn_weights(points: np.ndarray, neighbors: int) -> np.ndarray:
    tree = cKDTree(points)
    k = min(max(1, int(neighbors)), points.shape[0] - 1)
    distances, _ = tree.query(points, k=k + 1)
    radius = distances[:, k]
    volumes = np.pi * np.maximum(radius, np.finfo(np.float64).eps) ** 2 / k
    return volumes / volumes.sum()


def _neighbor_rows(points: np.ndarray, radius: float, cap: int) -> np.ndarray:
    tree = cKDTree(points)
    candidates = tree.query_ball_point(points, radius)
    rows = np.full((points.shape[0], cap), -1, dtype=np.int16)
    for query, candidate in enumerate(candidates):
        sources = np.asarray(candidate, dtype=np.int64)
        distances = np.linalg.norm(points[sources] - points[query], axis=1)
        order = np.lexsort((sources, distances))[:cap]
        selected = sources[order]
        rows[query, : selected.size] = selected.astype(np.int16)
    if np.any(rows[:, 0] < 0):
        raise ValueError("Every elasticity point must have a non-empty radius ball")
    return rows


def _prepare_split(
    coordinates: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    *,
    radius: float,
    max_neighbors: int,
    measure_neighbors: int,
    label: str,
) -> dict[str, torch.Tensor]:
    n_samples = int(indices.size)
    n_points = int(coordinates.shape[1])
    output_coordinates = np.empty((n_samples, n_points, 2), dtype=np.float32)
    output_targets = np.empty((n_samples, n_points), dtype=np.float32)
    output_weights = np.empty((n_samples, n_points), dtype=np.float32)
    output_neighbors = np.empty(
        (n_samples, n_points, max_neighbors), dtype=np.int16
    )
    for local, original in enumerate(indices.tolist()):
        points = np.asarray(coordinates[original], dtype=np.float64)
        output_coordinates[local] = points
        output_targets[local] = targets[original]
        output_weights[local] = _knn_weights(points, measure_neighbors)
        output_neighbors[local] = _neighbor_rows(points, radius, max_neighbors)
        if (local + 1) % 100 == 0 or local + 1 == n_samples:
            print(f"Prepared {label}: {local + 1}/{n_samples}", flush=True)
    return {
        "coordinates": torch.from_numpy(output_coordinates),
        "targets": torch.from_numpy(output_targets),
        "weights": torch.from_numpy(output_weights),
        "neighbor_indices": torch.from_numpy(output_neighbors),
    }


def prepare_data(config: dict[str, Any], *, overwrite: bool = False) -> Path:
    destination = processed_path(config)
    if destination.is_file() and not overwrite:
        load_processed(config)
        print(f"Using existing processed data: {destination}")
        return destination
    coordinate_path, target_path = raw_paths(config)
    for path in (coordinate_path, target_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    data = config["data"]
    raw_coordinates = np.load(coordinate_path, mmap_mode="r")
    raw_targets = np.load(target_path, mmap_mode="r")
    expected_coordinates = (
        int(data["points_per_field"]), 2, int(data["total_samples"])
    )
    expected_targets = (
        int(data["points_per_field"]), int(data["total_samples"])
    )
    if raw_coordinates.shape != expected_coordinates:
        raise ValueError(
            f"Unexpected coordinate shape {raw_coordinates.shape}; expected {expected_coordinates}"
        )
    if raw_targets.shape != expected_targets:
        raise ValueError(
            f"Unexpected target shape {raw_targets.shape}; expected {expected_targets}"
        )
    coordinates = np.asarray(raw_coordinates.transpose(2, 0, 1))
    targets = np.asarray(raw_targets.transpose(1, 0))
    n_train = int(data["train_samples"])
    n_test = int(data["test_samples"])
    train_indices = np.arange(n_train, dtype=np.int64)
    test_indices = np.arange(
        int(data["total_samples"]) - n_test,
        int(data["total_samples"]),
        dtype=np.int64,
    )
    training_targets = targets[train_indices]
    normalizer = ScalarNormalizer(
        mean=torch.tensor(float(training_targets.mean()), dtype=torch.float32),
        std=torch.tensor(float(training_targets.std(ddof=1)), dtype=torch.float32),
        eps=float(data["normalization_epsilon"]),
    )
    preparation = dict(
        radius=float(config["model"]["radius"]),
        max_neighbors=int(config["model"]["max_neighbors"]),
        measure_neighbors=int(data["measure_neighbors"]),
    )
    raw_hashes = {
        coordinate_path.name: sha256_file(coordinate_path),
        target_path.name: sha256_file(target_path),
    }
    if raw_hashes != CANONICAL_RAW_SHA256:
        raise ValueError(
            "Raw Elasticity hashes do not match the canonical Geo-FNO arrays: "
            f"{raw_hashes}"
        )
    preparation.update(
        measure_estimator=str(data["measure_estimator"]),
        normalization_epsilon=float(data["normalization_epsilon"]),
    )
    payload = {
        "schema_version": 1,
        "protocol": "first_1000_last_200",
        "raw_files": raw_hashes,
        "preparation": preparation,
        "train_indices": torch.from_numpy(train_indices),
        "test_indices": torch.from_numpy(test_indices),
        "normalizer": normalizer.state_dict(),
        "train": _prepare_split(
            coordinates,
            targets,
            train_indices,
            label="train",
            radius=preparation["radius"],
            max_neighbors=preparation["max_neighbors"],
            measure_neighbors=preparation["measure_neighbors"],
        ),
        "test": _prepare_split(
            coordinates,
            targets,
            test_indices,
            label="test",
            radius=preparation["radius"],
            max_neighbors=preparation["max_neighbors"],
            measure_neighbors=preparation["measure_neighbors"],
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    manifest = {
        "processed_file": destination.name,
        "processed_sha256": sha256_file(destination),
        "raw_files": payload["raw_files"],
        "preparation": preparation,
        "train_indices": [0, n_train - 1],
        "test_indices": [int(test_indices[0]), int(test_indices[-1])],
    }
    manifest_path = destination.parent / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {destination}")
    return destination


def load_processed(config: dict[str, Any]) -> dict[str, Any]:
    path = processed_path(config)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m experiments.Elasticity.codes.prepare_data "
            f"--config {config.get('_config_path', 'experiments/Elasticity/configs/plt.yaml')}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "radius": float(config["model"]["radius"]),
        "max_neighbors": int(config["model"]["max_neighbors"]),
        "measure_neighbors": int(config["data"]["measure_neighbors"]),
        "measure_estimator": str(config["data"]["measure_estimator"]),
        "normalization_epsilon": float(config["data"]["normalization_epsilon"]),
    }
    if payload.get("preparation") != expected:
        raise ValueError("Processed graph parameters do not match the config")
    coordinate_path, target_path = raw_paths(config)
    current_hashes = {
        coordinate_path.name: sha256_file(coordinate_path),
        target_path.name: sha256_file(target_path),
    }
    if current_hashes != payload.get("raw_files") or current_hashes != CANONICAL_RAW_SHA256:
        raise ValueError(
            "Processed data provenance does not match the current canonical raw files"
        )
    return payload


__all__ = [
    "CANONICAL_RAW_SHA256", "ElasticityDataset", "ScalarNormalizer",
    "load_processed", "prepare_data", "processed_path", "raw_paths", "sha256_file",
]

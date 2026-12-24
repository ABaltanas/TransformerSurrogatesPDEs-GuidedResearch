"""Prepare the Geo-FNO/Transolver Plasticity trajectory dataset."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset

from experiments.structured_common.google_drive import sha256_file
from experiments.structured_common.structured_geometry import (
    capped_radius_neighbors,
    structured_quad_lumped_weights,
)

from .paths import resolve_experiment_path


CANONICAL_RAW_SHA256 = (
    "b58681e7777531b34889da46b506d2f18845c5d7b194859394dfd958cf28178f"
)


@dataclass(frozen=True)
class AffineNormalizer:
    """Scalar or channelwise unit-Gaussian normalization."""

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
    def from_state_dict(cls, state: dict[str, Any]) -> "AffineNormalizer":
        return cls(
            torch.as_tensor(state["mean"], dtype=torch.float32),
            torch.as_tensor(state["std"], dtype=torch.float32),
            float(state["eps"]),
        )


class PlasticityDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Static loads paired with complete deformation trajectories."""

    def __init__(self, split: dict[str, torch.Tensor]) -> None:
        self.source_values = split["source_values"].contiguous()
        self.targets = split["targets"].contiguous()

    def __len__(self) -> int:
        return int(self.source_values.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.source_values[index], self.targets[index]


def raw_path(config: dict[str, Any]) -> Path:
    data = config["data"]
    return resolve_experiment_path(data["raw_root"]) / str(data["raw_file"])


def processed_path(config: dict[str, Any]) -> Path:
    data = config["data"]
    model = config["model"]
    radius_tag = f"{float(model['radius']):.8g}".replace(".", "p")
    filename = (
        f"plasticity_plt_r{radius_tag}_k{int(model['max_neighbors'])}_"
        f"n{int(data['train_samples'])}_t{int(data['test_samples'])}.pt"
    )
    return resolve_experiment_path(data["processed_root"]) / filename


def _normalizer(
    values: np.ndarray,
    *,
    eps: float,
    channelwise: bool,
    chunk_size: int = 16,
) -> AffineNormalizer:
    channels = int(values.shape[-1]) if channelwise else 1
    count = 0
    total = np.zeros(channels, dtype=np.float64)
    total_square = np.zeros(channels, dtype=np.float64)
    for start in range(0, values.shape[0], chunk_size):
        chunk = np.asarray(values[start : start + chunk_size], dtype=np.float64)
        if channelwise:
            flat = chunk.reshape(-1, channels)
        else:
            flat = chunk.reshape(-1, 1)
        count += int(flat.shape[0])
        total += flat.sum(axis=0)
        total_square += np.square(flat).sum(axis=0)
    mean = total / count
    variance = np.maximum(
        (total_square - count * np.square(mean)) / max(count - 1, 1), 0.0
    )
    return AffineNormalizer(
        torch.from_numpy(mean.astype(np.float32)),
        torch.from_numpy(np.sqrt(variance).astype(np.float32)),
        eps,
    )


def _reference_geometry(
    shape: tuple[int, int], *, radius: float, max_neighbors: int
) -> dict[str, torch.Tensor | dict[str, float]]:
    x = np.linspace(0.0, 1.0, shape[0], dtype=np.float64)
    y = np.linspace(0.0, 1.0, shape[1], dtype=np.float64)
    grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
    coordinates = np.stack((grid_x, grid_y), axis=-1).reshape(-1, 2)
    weights = structured_quad_lumped_weights(coordinates, shape)
    neighbors = capped_radius_neighbors(coordinates, radius, max_neighbors)
    counts = np.count_nonzero(neighbors >= 0, axis=1)
    return {
        "coordinates": torch.from_numpy(coordinates.astype(np.float32)),
        "weights": torch.from_numpy(weights.astype(np.float32)),
        "neighbor_indices": torch.from_numpy(neighbors),
        "graph_stats": {
            "minimum_neighbors": int(counts.min()),
            "mean_neighbors": float(counts.mean()),
            "maximum_neighbors": int(counts.max()),
            "cap_saturation_fraction": float(np.mean(counts == max_neighbors)),
        },
    }


def prepare_data(config: dict[str, Any], *, overwrite: bool = False) -> Path:
    destination = processed_path(config)
    if destination.is_file() and not overwrite:
        load_processed(config)
        print(f"Using existing processed data: {destination}")
        return destination
    source_path = raw_path(config)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    digest = sha256_file(source_path)
    if digest != CANONICAL_RAW_SHA256:
        raise ValueError(
            f"Unexpected Plasticity data SHA256: {digest}; "
            f"expected {CANONICAL_RAW_SHA256}"
        )

    data = config["data"]
    shape = tuple(int(value) for value in data["grid_shape"])
    n_points = int(np.prod(shape))
    total_samples = int(data["total_samples"])
    n_train = int(data["train_samples"])
    n_test = int(data["test_samples"])
    timesteps = int(data["timesteps"])
    channels = int(data["deformation_channels"])
    input_key = str(data["input_key"])
    output_key = str(data["output_key"])

    input_array = scipy.io.loadmat(
        source_path, variable_names=(input_key,)
    )[input_key]
    expected_input = (total_samples, shape[0])
    if input_array.shape != expected_input:
        raise ValueError(
            f"{input_key} must have shape {expected_input}, got {input_array.shape}"
        )
    expanded_input = np.repeat(input_array[:, :, None], shape[1], axis=2)
    expanded_input = expanded_input.reshape(total_samples, n_points, 1)

    output_array = scipy.io.loadmat(
        source_path, variable_names=(output_key,)
    )[output_key]
    expected_output = (total_samples, *shape, timesteps, channels)
    if output_array.shape != expected_output:
        raise ValueError(
            f"{output_key} must have shape {expected_output}, got {output_array.shape}"
        )
    output_array = output_array.reshape(
        total_samples, n_points, timesteps, channels
    )

    train_indices = np.arange(n_train, dtype=np.int64)
    test_indices = np.arange(total_samples - n_test, total_samples, dtype=np.int64)
    eps = float(data["normalization_epsilon"])
    input_normalizer = _normalizer(
        expanded_input[:n_train], eps=eps, channelwise=False
    )
    output_normalizer = _normalizer(
        output_array[:n_train], eps=eps, channelwise=True
    )
    train_source = input_normalizer.encode(
        torch.from_numpy(
            np.asarray(expanded_input[:n_train], dtype=np.float32)
        )
    )
    test_source = input_normalizer.encode(
        torch.from_numpy(
            np.asarray(expanded_input[-n_test:], dtype=np.float32)
        )
    )
    train_targets = torch.from_numpy(
        np.asarray(output_array[:n_train], dtype=np.float32)
    )
    test_targets = torch.from_numpy(
        np.asarray(output_array[-n_test:], dtype=np.float32)
    )
    geometry = _reference_geometry(
        shape,
        radius=float(config["model"]["radius"]),
        max_neighbors=int(config["model"]["max_neighbors"]),
    )
    time_bounds = [float(value) for value in data["time_domain"]]
    time_coordinates = torch.linspace(
        time_bounds[0], time_bounds[1], timesteps, dtype=torch.float32
    )
    preparation = {
        "grid_shape": list(shape),
        "points_per_field": n_points,
        "timesteps": timesteps,
        "deformation_channels": channels,
        "time_domain": time_bounds,
        "input_normalization": str(data["input_normalization"]),
        "output_normalization": str(data["output_normalization"]),
        "normalization_epsilon": eps,
        "radius": float(config["model"]["radius"]),
        "max_neighbors": int(config["model"]["max_neighbors"]),
    }
    provenance = {
        source_path.name: {
            "bytes": source_path.stat().st_size,
            "sha256": digest,
        }
    }
    payload = {
        "schema_version": 1,
        "protocol": str(config["experiment"]["protocol"]),
        "raw_files": provenance,
        "preparation": preparation,
        "train_indices": torch.from_numpy(train_indices),
        "test_indices": torch.from_numpy(test_indices),
        "input_normalizer": input_normalizer.state_dict(),
        "output_normalizer": output_normalizer.state_dict(),
        "time_coordinates": time_coordinates,
        "geometry": geometry,
        "train": {"source_values": train_source, "targets": train_targets},
        "test": {"source_values": test_source, "targets": test_targets},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    manifest = {
        "processed_file": destination.name,
        "processed_sha256": sha256_file(destination),
        "raw_files": provenance,
        "preparation": preparation,
        "graph_stats": geometry["graph_stats"],
        "train_indices": [0, n_train - 1],
        "test_indices": [total_samples - n_test, total_samples - 1],
    }
    (destination.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Graph statistics: {geometry['graph_stats']}")
    print(f"Wrote {destination}")
    return destination


def load_processed(config: dict[str, Any]) -> dict[str, Any]:
    path = processed_path(config)
    if not path.is_file():
        raise FileNotFoundError(f"Missing processed cache {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    data = config["data"]
    expected = {
        "grid_shape": [int(value) for value in data["grid_shape"]],
        "points_per_field": int(data["points_per_field"]),
        "timesteps": int(data["timesteps"]),
        "deformation_channels": int(data["deformation_channels"]),
        "time_domain": [float(value) for value in data["time_domain"]],
        "input_normalization": str(data["input_normalization"]),
        "output_normalization": str(data["output_normalization"]),
        "normalization_epsilon": float(data["normalization_epsilon"]),
        "radius": float(config["model"]["radius"]),
        "max_neighbors": int(config["model"]["max_neighbors"]),
    }
    if payload.get("preparation") != expected:
        raise ValueError(
            f"Processed parameters do not match config: "
            f"{payload.get('preparation')} != {expected}"
        )
    source = raw_path(config)
    metadata = payload["raw_files"].get(source.name)
    if (
        metadata is None
        or not source.is_file()
        or source.stat().st_size != int(metadata["bytes"])
    ):
        raise ValueError(f"Raw Plasticity file changed or is missing: {source}")
    return payload


__all__ = [
    "AffineNormalizer", "CANONICAL_RAW_SHA256", "PlasticityDataset",
    "load_processed", "prepare_data", "processed_path", "raw_path",
]

"""Evaluate Plasticity PLT on every material point and all 20 times."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from experiments.common import config_fingerprint, serializable_config
from experiments.structured_common.metrics import per_sample_relative_l2
from experiments.structured_common.run_artifacts import resolve_device, write_json

from .plt_config import (
    CHECKPOINT_MODEL_NAME,
    EXPERIMENT_FAMILY,
    load_config,
    workspace_for,
)
from .plt_model import (
    build_model,
    count_trainable_parameters,
    experiment_source_fingerprint,
    package_source_fingerprint,
)
from .plt_runtime import (
    build_processor_graphs,
    expand_geometry,
    fixed_indices,
    model_forward,
)
from .data import AffineNormalizer, PlasticityDataset, load_processed
from .train_plt import expand_time_batch


def _statistics(values: torch.Tensor) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=True)),
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


@torch.no_grad()
def evaluate_workspace(
    workspace: Path,
    *,
    device_name: str = "auto",
    checkpoint_name: str = "last.pt",
) -> dict[str, Any]:
    config = load_config(workspace / "config.resolved.yaml")
    device = resolve_device(device_name)
    processed = load_processed(config)
    checkpoint = torch.load(
        workspace / "checkpoints" / checkpoint_name,
        map_location="cpu",
        weights_only=False,
    )
    expected = {
        "experiment_family": EXPERIMENT_FAMILY,
        "model_name": CHECKPOINT_MODEL_NAME,
        "resolved_config_sha256": config_fingerprint(config),
        "resolved_config": serializable_config(config),
        "raw_files": processed["raw_files"],
        "preparation": processed["preparation"],
    }
    mismatches = {
        key: (checkpoint.get(key), value)
        for key, value in expected.items()
        if checkpoint.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Checkpoint provenance mismatch: {mismatches}")
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device).eval()
    normalizer = AffineNormalizer.from_state_dict(checkpoint["output_normalizer"])
    dataset = PlasticityDataset(processed["test"])
    loader = DataLoader(
        dataset,
        batch_size=int(config["evaluation"]["field_batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    geometry = processed["geometry"]
    coordinates = geometry["coordinates"].to(device)
    weights = geometry["weights"].to(device)
    neighbors = geometry["neighbor_indices"].to(device)
    times = processed["time_coordinates"].to(device)
    n_points = int(config["data"]["points_per_field"])
    center_count = int(config["sampling"]["source_centers_per_field"])
    global_count = int(config["sampling"]["global_source_points_per_field"])
    time_batch_size = int(config["evaluation"]["time_batch_size"])
    step_errors: list[torch.Tensor] = []
    full_errors: list[torch.Tensor] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for source_values, targets in loader:
        source_values = source_values.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = source_values.shape[0]
        prediction_chunks: list[torch.Tensor] = []
        for start in range(0, times.numel(), time_batch_size):
            stop = min(start + time_batch_size, times.numel())
            count = stop - start
            time_indices = torch.arange(start, stop, device=device)[None].expand(
                batch_size, -1
            )
            expanded_source, _, query_times = expand_time_batch(
                source_values, targets, times, time_indices
            )
            effective_batch = batch_size * count
            batch_coordinates, batch_weights, batch_neighbors = expand_geometry(
                coordinates, weights, neighbors, effective_batch
            )
            centers = fixed_indices(
                effective_batch, n_points, center_count,
                seed=int(config["experiment"]["seed"]) + 67_003,
                device=device,
            )
            global_indices = fixed_indices(
                effective_batch, n_points, global_count,
                seed=int(config["experiment"]["seed"]) + 79_019,
                device=device,
            )
            source, cross, centers, center_neighborhood = build_processor_graphs(
                config, batch_coordinates, batch_weights, batch_neighbors, None, centers,
            )
            normalized = model_forward(
                model,
                expanded_source,
                query_times,
                source,
                cross,
                source_center_indices=centers,
                global_source_indices=global_indices,
                center_neighborhood=center_neighborhood,
            )
            prediction_chunks.append(
                normalizer.decode(normalized).reshape(
                    batch_size, count, n_points, -1
                )
            )
        predictions = torch.cat(prediction_chunks, dim=1).permute(0, 2, 1, 3)
        step_errors.append(
            per_sample_relative_l2(
                predictions.permute(0, 2, 1, 3).reshape(
                    batch_size * times.numel(), n_points, -1
                ),
                targets.permute(0, 2, 1, 3).reshape(
                    batch_size * times.numel(), n_points, -1
                ),
            ).cpu()
        )
        full_errors.append(per_sample_relative_l2(predictions, targets).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    per_time = torch.cat(step_errors)
    per_trajectory = torch.cat(full_errors)
    result = {
        "benchmark": "Geo-FNO Plasticity",
        "model": CHECKPOINT_MODEL_NAME,
        "trajectories": len(dataset),
        "points_per_time": n_points,
        "timesteps": int(times.numel()),
        "parameters_trainable": count_trainable_parameters(model),
        "mean_time_relative_l2": _statistics(per_time),
        "full_trajectory_relative_l2": _statistics(per_trajectory),
        "elapsed_seconds": elapsed,
        "seconds_per_trajectory": elapsed / len(dataset),
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda" else None
        ),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "selection_metric": checkpoint["selection_metric"],
        "plt_source": checkpoint["plt_source"],
        "experiment_source": checkpoint["experiment_source"],
        "raw_files": checkpoint["raw_files"],
    }
    write_json(workspace / "evaluation.json", result)
    torch.save(
        {
            "per_time_relative_l2": per_time.reshape(len(dataset), -1),
            "per_trajectory_relative_l2": per_trajectory,
        },
        workspace / "per_sample_relative_l2.pt",
    )
    print(
        "Plasticity PLT mean-time/full-trajectory relative L2: "
        f"{result['mean_time_relative_l2']['mean']:.8f} / "
        f"{result['full_trajectory_relative_l2']['mean']:.8f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace")
    parser.add_argument("--config")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default="last.pt")
    args = parser.parse_args()
    if args.workspace:
        workspace = Path(args.workspace).expanduser().resolve()
    else:
        config = load_config(args.config) if args.config else load_config()
        workspace = workspace_for(config)
    evaluate_workspace(
        workspace,
        device_name=args.device,
        checkpoint_name=args.checkpoint,
    )


if __name__ == "__main__":
    main()


__all__ = ["evaluate_workspace"]

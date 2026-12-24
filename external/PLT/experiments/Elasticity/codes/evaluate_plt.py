"""Evaluate Elasticity PLT on all 972 points of the final 200 samples."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from experiments.common import config_fingerprint, serializable_config

from .plt_config import (
    CHECKPOINT_MODEL_NAME,
    EXPERIMENT_FAMILY,
    load_config,
    resolve_decoder_radius,
    workspace_for,
)
from .plt_model import (
    build_model,
    count_trainable_parameters,
    experiment_source_fingerprint,
    package_source_fingerprint,
)
from .plt_runtime import (
    build_center_neighborhood, build_decoder_graph, build_graph_batch,
    fixed_indices, model_forward, move_batch,
)
from .center_sampling import build_dataset, source_centers
from .data import ScalarNormalizer, load_processed
from .losses import per_sample_relative_l2
from .runtime import resolve_device, write_json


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
        for key, value in expected.items() if checkpoint.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Checkpoint provenance mismatch: {mismatches}")
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device).eval()
    normalizer = ScalarNormalizer.from_state_dict(checkpoint["output_normalizer"])
    dataset = build_dataset(config, processed, "test")
    loader = DataLoader(
        dataset,
        batch_size=int(config["evaluation"]["field_batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    n_points = int(config["data"]["points_per_field"])
    global_count = int(config["sampling"]["global_source_points_per_field"])
    radius = float(config["model"]["radius"])
    cutoff_power = config["model"]["cutoff_power"]
    errors = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for batch in loader:
        coordinates, targets, weights, neighbors, cached_centers = move_batch(batch, device)
        batch_size = coordinates.shape[0]
        centers = source_centers(config, coordinates, cached_centers)
        global_indices = fixed_indices(
            batch_size, n_points, global_count,
            seed=int(config["experiment"]["seed"]) + 79_019, device=device,
        )
        source = build_graph_batch(
            coordinates, weights, neighbors, centers,
            radius=radius, cutoff_power=cutoff_power,
        )
        cross = build_decoder_graph(
            config, coordinates, weights, neighbors, None, centers, batch=batch,
        )
        prediction = normalizer.decode(
            model_forward(
                model, source, cross,
                source_center_indices=centers,
                global_source_indices=global_indices,
                center_neighborhood=build_center_neighborhood(
                    config, coordinates, weights, neighbors, centers, batch=batch,
                ),
            ).squeeze(-1)
        )
        errors.append(per_sample_relative_l2(prediction, targets).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    per_sample = torch.cat(errors)
    result = {
        "benchmark": "Geo-FNO Elasticity",
        "model": CHECKPOINT_MODEL_NAME,
        "samples": len(dataset),
        "points_per_sample": n_points,
        "parameters_trainable": count_trainable_parameters(model),
        "source_processing": config["model"].get("source_processing", "center"),
        "source_centers_per_field": int(config["sampling"]["source_centers_per_field"]),
        "decoder_source_mode": config["model"].get("decoder_source_mode", "full"),
        "radius": radius,
        "decoder_radius": resolve_decoder_radius(config),
        "relative_l2": {
            "mean": float(per_sample.mean()),
            "std": float(per_sample.std(unbiased=True)),
            "median": float(per_sample.median()),
            "min": float(per_sample.min()),
            "max": float(per_sample.max()),
        },
        "elapsed_seconds": elapsed,
        "seconds_per_sample": elapsed / len(dataset),
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "plt_source": checkpoint["plt_source"],
        "experiment_source": checkpoint["experiment_source"],
        "raw_files": checkpoint["raw_files"],
    }
    write_json(workspace / "evaluation.json", result)
    print(f"Elasticity PLT relative L2: {result['relative_l2']['mean']:.8f}")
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
    evaluate_workspace(workspace, device_name=args.device, checkpoint_name=args.checkpoint)


if __name__ == "__main__":
    main()

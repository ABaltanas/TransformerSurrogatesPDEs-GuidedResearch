"""Train PLT on the Geo-FNO standard Elasticity benchmark."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from pointset_transformer import RandomPointSampler, triton_csr_attention_available
from experiments.common import (
    build_batch_scheduler, config_fingerprint, reconcile_metrics, serializable_config,
)

from .plt_config import (
    CHECKPOINT_MODEL_NAME,
    EXPERIMENT_FAMILY,
    default_config,
    dump_config,
    load_config,
    resolve_config,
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
from .data import ScalarNormalizer, load_processed, prepare_data
from .losses import per_sample_relative_l2
from .runtime import (
    append_json_line,
    atomic_torch_save,
    capture_rng_state,
    environment_metadata,
    resolve_device,
    restore_rng_state,
    seed_everything,
    write_json,
)


def build_optimizer(model: torch.nn.Module, config: dict[str, Any]):
    optimizer = config["training"]["optimizer"]
    cls = torch.optim.AdamW if str(optimizer["name"]).lower() == "adamw" else torch.optim.Adam
    return cls(
        model.parameters(),
        lr=float(optimizer["learning_rate"]),
        weight_decay=float(optimizer.get("weight_decay", 0.0)),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    *,
    steps_per_epoch: int,
):
    return build_batch_scheduler(
        optimizer, config["training"], steps_per_epoch=steps_per_epoch,
    )


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ScalarNormalizer,
    config: dict[str, Any],
    device: torch.device,
) -> float:
    model.eval()
    n_points = int(config["data"]["points_per_field"])
    global_sources = int(config["sampling"]["global_source_points_per_field"])
    radius = float(config["model"]["radius"])
    cutoff_power = config["model"]["cutoff_power"]
    total = 0.0
    samples = 0
    for batch in loader:
        coordinates, targets, weights, neighbors, cached_centers = move_batch(batch, device)
        batch_size = coordinates.shape[0]
        center_indices = source_centers(config, coordinates, cached_centers)
        global_indices = fixed_indices(
            batch_size, n_points, global_sources,
            seed=int(config["experiment"]["seed"]) + 79_019,
            device=device,
        )
        source = build_graph_batch(
            coordinates, weights, neighbors, center_indices,
            radius=radius, cutoff_power=cutoff_power,
        )
        cross = build_decoder_graph(
            config, coordinates, weights, neighbors, None, center_indices, batch=batch,
        )
        normalized_prediction = model_forward(
            model, source, cross,
            source_center_indices=center_indices,
            global_source_indices=global_indices,
            center_neighborhood=build_center_neighborhood(
                config, coordinates, weights, neighbors, center_indices, batch=batch,
            ),
        ).squeeze(-1)
        prediction = normalizer.decode(normalized_prediction)
        errors = per_sample_relative_l2(prediction, targets)
        total += float(errors.sum())
        samples += batch_size
    return total / samples


def checkpoint_payload(
    *,
    epoch: int,
    config: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    query_sampler: RandomPointSampler,
    center_sampler: RandomPointSampler | None,
    global_sampler: RandomPointSampler | None,
    loader_generator: torch.Generator,
    normalizer: ScalarNormalizer,
    processed: dict[str, Any],
    package_source: dict[str, Any],
    experiment_source: dict[str, Any],
    best_error: float,
    best_epoch: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_family": EXPERIMENT_FAMILY,
        "model_name": CHECKPOINT_MODEL_NAME,
        "epoch": int(epoch),
        "resolved_config_sha256": config_fingerprint(config),
        "resolved_config": serializable_config(config),
        "plt_source": package_source,
        "experiment_source": experiment_source,
        "raw_files": processed["raw_files"],
        "preparation": processed["preparation"],
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "query_sampler_state": query_sampler.state_dict(),
        "center_sampler_state": None if center_sampler is None else center_sampler.state_dict(),
        "global_sampler_state": None if global_sampler is None else global_sampler.state_dict(),
        "loader_generator_state": loader_generator.get_state(),
        "output_normalizer": normalizer.state_dict(),
        "best_relative_l2": float(best_error),
        "best_epoch": int(best_epoch),
        "rng_state": capture_rng_state(),
    }


def train(
    config: dict[str, Any],
    *,
    workspace: Path,
    resume: bool,
    overwrite: bool,
) -> dict[str, Any]:
    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be combined")
    if overwrite and workspace.exists():
        shutil.rmtree(workspace)
    last_path = workspace / "checkpoints" / "last.pt"
    if not resume and workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError(f"{workspace} is not empty; pass --resume or --overwrite")

    seed = int(config["experiment"]["seed"])
    device = resolve_device(str(config["training"].get("device", "auto")))
    torch.set_float32_matmul_precision(
        str(config["training"].get("float32_matmul_precision", "high"))
    )
    seed_everything(seed, deterministic=bool(config["experiment"]["deterministic"]))
    processed = load_processed(config)
    train_dataset = build_dataset(config, processed, "train")
    test_dataset = build_dataset(config, processed, "test")
    loader_generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["field_batch_size"]),
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config["evaluation"]["field_batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = build_model(config["model"]).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, steps_per_epoch=len(train_loader))
    normalizer = ScalarNormalizer.from_state_dict(processed["normalizer"])
    n_points = int(config["data"]["points_per_field"])
    query_sampler = RandomPointSampler(
        n_points, int(config["sampling"]["query_points_per_field"]), seed=seed + 1_003
    )
    centers = int(config["sampling"]["source_centers_per_field"])
    center_policy = str(config["sampling"].get("center_policy", "random")).lower()
    center_sampler = (
        None if centers >= n_points or center_policy == "fps"
        else RandomPointSampler(n_points, centers, seed=seed + 2_003)
    )
    global_count = int(config["sampling"]["global_source_points_per_field"])
    global_sampler = (
        None if global_count >= n_points
        else RandomPointSampler(n_points, global_count, seed=seed + 3_003)
    )
    package_source = package_source_fingerprint()
    experiment_source = experiment_source_fingerprint()
    start_epoch = 1
    best_error = float("inf")
    best_epoch = 0
    if resume:
        if not last_path.is_file():
            raise FileNotFoundError(last_path)
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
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
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        query_sampler.load_state_dict(checkpoint["query_sampler_state"])
        if center_sampler is not None:
            center_sampler.load_state_dict(checkpoint["center_sampler_state"])
        if global_sampler is not None:
            global_sampler.load_state_dict(checkpoint["global_sampler_state"])
        loader_generator.set_state(checkpoint["loader_generator_state"])
        restore_rng_state(checkpoint["rng_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_error = float(checkpoint["best_relative_l2"])
        best_epoch = int(checkpoint["best_epoch"])
        reconcile_metrics(workspace / "metrics.jsonl", int(checkpoint["epoch"]))

    workspace.mkdir(parents=True, exist_ok=True)
    dump_config(config, workspace / "config.resolved.yaml")
    write_json(workspace / "environment.json", environment_metadata(device))
    write_json(workspace / "plt_source.json", package_source)
    write_json(workspace / "experiment_source.json", experiment_source)
    write_json(workspace / "data_provenance.json", {
        "raw_files": processed["raw_files"], "preparation": processed["preparation"]
    })
    parameters = count_trainable_parameters(model)
    print(f"Device: {device}")
    print(f"Train/test samples: {len(train_dataset)}/{len(test_dataset)}")
    print(f"Points/query points: {n_points}/{query_sampler.points_per_sample}")
    print(f"Source centers: {centers} ({center_policy})")
    print(f"Decoder source mode: {config['model'].get('decoder_source_mode', 'full')}")
    print(f"Source processing: {config['model'].get('source_processing', 'center')}")
    print(f"Input/center-decoder radius: {config['model']['radius']}/{resolve_decoder_radius(config):.8g}")
    print(f"Parameters: {parameters:,}")
    print(f"Triton CSR available: {triton_csr_attention_available()}")

    radius = float(config["model"]["radius"])
    cutoff_power = config["model"]["cutoff_power"]
    epochs = int(config["training"]["epochs"])
    evaluate_every = int(config["training"]["evaluate_every"])
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        started = time.perf_counter()
        total_error = 0.0
        neighbor_total = 0.0
        samples = 0
        for batch in train_loader:
            coordinates, targets, weights, neighbors, cached_centers = move_batch(batch, device)
            batch_size = coordinates.shape[0]
            query_indices = query_sampler.sample(batch_size).to(device)
            center_indices = source_centers(
                config, coordinates, cached_centers, sampler=center_sampler,
            )
            global_indices = None if global_sampler is None else global_sampler.sample(batch_size).to(device)
            source = build_graph_batch(
                coordinates, weights, neighbors, center_indices,
                radius=radius, cutoff_power=cutoff_power,
            )
            cross = build_decoder_graph(
                config, coordinates, weights, neighbors, query_indices, center_indices, batch=batch,
            )
            prediction_normalized = model_forward(
                model, source, cross,
                source_center_indices=center_indices,
                global_source_indices=global_indices,
                center_neighborhood=build_center_neighborhood(
                    config, coordinates, weights, neighbors, center_indices, batch=batch,
                ),
            ).squeeze(-1)
            prediction = normalizer.decode(prediction_normalized)
            batch_rows = torch.arange(batch_size, device=device)[:, None]
            query_targets = targets[batch_rows, query_indices]
            errors = per_sample_relative_l2(prediction, query_targets)
            loss = errors.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_error += float(errors.detach().sum())
            neighbor_total += float(cross.neighborhood.valid_mask.sum()) / int(
                query_indices.shape[1]
            )
            samples += batch_size
        train_error = total_error / samples
        mean_sampled_neighbors = neighbor_total / samples
        should_evaluate = epoch == 1 or epoch % evaluate_every == 0 or epoch == epochs
        test_error = None
        if should_evaluate:
            test_error = evaluate_loader(model, test_loader, normalizer, config, device)
            if test_error < best_error:
                best_error = test_error
                best_epoch = epoch
                payload = checkpoint_payload(
                    epoch=epoch, config=config, model=model, optimizer=optimizer,
                    scheduler=scheduler, query_sampler=query_sampler,
                    center_sampler=center_sampler, global_sampler=global_sampler,
                    loader_generator=loader_generator, normalizer=normalizer,
                    processed=processed, package_source=package_source,
                    experiment_source=experiment_source, best_error=best_error,
                    best_epoch=best_epoch,
                )
                atomic_torch_save(payload, workspace / "checkpoints" / "best.pt")
        payload = checkpoint_payload(
            epoch=epoch, config=config, model=model, optimizer=optimizer,
            scheduler=scheduler, query_sampler=query_sampler,
            center_sampler=center_sampler, global_sampler=global_sampler,
            loader_generator=loader_generator, normalizer=normalizer,
            processed=processed, package_source=package_source,
            experiment_source=experiment_source, best_error=best_error,
            best_epoch=best_epoch,
        )
        atomic_torch_save(payload, last_path)
        row = {
            "epoch": epoch,
            "seconds": time.perf_counter() - started,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_relative_l2": train_error,
            "mean_sampled_neighbors": mean_sampled_neighbors,
            "test_relative_l2": test_error,
            "best_test_relative_l2": best_error,
            "best_epoch": best_epoch,
        }
        append_json_line(workspace / "metrics.jsonl", row)
        message = f"epoch {epoch:04d}/{epochs}: train={train_error:.6e}"
        if test_error is not None:
            message += f" test={test_error:.6e} best={best_error:.6e}@{best_epoch}"
        message += (
            f" neighbors={row['mean_sampled_neighbors']:.2f}"
            f" lr={row['learning_rate']:.3e} time={row['seconds']:.2f}s"
        )
        print(message, flush=True)

    best_path = workspace / "checkpoints" / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training completed without a best checkpoint")
    shutil.copy2(best_path, workspace / "checkpoints" / "final.pt")
    summary = {
        "model": CHECKPOINT_MODEL_NAME,
        "parameters_trainable": parameters,
        "best_epoch": best_epoch,
        "best_relative_l2": best_error,
        "checkpoint": "checkpoints/final.pt",
    }
    write_json(workspace / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_config()))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    args = parser.parse_args()
    config = resolve_config(load_config(args.config), device=args.device, epochs=args.epochs)
    if args.prepare_data:
        prepare_data(config)
    train(
        config, workspace=workspace_for(config), resume=args.resume, overwrite=args.overwrite
    )


if __name__ == "__main__":
    main()

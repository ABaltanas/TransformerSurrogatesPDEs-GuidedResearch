"""Train direct time-conditioned PLT on the Plasticity benchmark."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from pointset_transformer import RandomPointSampler, triton_csr_attention_available
from experiments.common import config_fingerprint, reconcile_metrics, serializable_config
from experiments.structured_common.metrics import per_sample_relative_l2
from experiments.structured_common.run_artifacts import (
    append_json_line,
    atomic_torch_save,
    capture_rng_state,
    environment_metadata,
    resolve_device,
    restore_rng_state,
    seed_everything,
    write_json,
)

from .plt_config import (
    CHECKPOINT_MODEL_NAME,
    EXPERIMENT_FAMILY,
    default_config,
    dump_config,
    load_config,
    resolve_config,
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
from .data import AffineNormalizer, PlasticityDataset, load_processed, prepare_data


def build_optimizer(model: torch.nn.Module, config: dict[str, Any]):
    settings = config["training"]["optimizer"]
    cls = torch.optim.AdamW if str(settings["name"]).lower() == "adamw" else torch.optim.Adam
    return cls(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings.get("weight_decay", 0.0)),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    *,
    steps_per_epoch: int,
):
    settings = config["training"]["scheduler"]
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(settings["max_learning_rate"]),
        epochs=int(config["training"]["epochs"]),
        steps_per_epoch=steps_per_epoch,
        pct_start=float(settings.get("pct_start", 0.3)),
        anneal_strategy=str(settings.get("anneal_strategy", "cos")),
        div_factor=float(settings.get("div_factor", 25.0)),
        final_div_factor=float(settings.get("final_div_factor", 10_000.0)),
    )


def sample_times(
    batch_size: int,
    n_times: int,
    times_per_field: int,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample distinct output times independently for every input field."""

    scores = torch.rand(batch_size, n_times, generator=generator)
    return scores.argsort(dim=1)[:, :times_per_field]


def expand_time_batch(
    source_values: torch.Tensor,
    targets: torch.Tensor,
    time_coordinates: torch.Tensor,
    time_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten field/time pairs into independent conditioned batch rows."""

    batch_size, sampled_times = time_indices.shape
    n_points = source_values.shape[1]
    source_channels = source_values.shape[2]
    out_channels = targets.shape[-1]
    expanded_source = source_values[:, None].expand(
        -1, sampled_times, -1, -1
    ).reshape(batch_size * sampled_times, n_points, source_channels)
    targets_by_time = targets.permute(0, 2, 1, 3)
    gather = time_indices[:, :, None, None].expand(
        -1, -1, n_points, out_channels
    )
    expanded_targets = targets_by_time.gather(1, gather).reshape(
        batch_size * sampled_times, n_points, out_channels
    )
    query_times = time_coordinates[time_indices].reshape(
        batch_size * sampled_times, 1
    )
    return expanded_source, expanded_targets, query_times


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    output_normalizer: AffineNormalizer,
    processed: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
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
            prediction = output_normalizer.decode(normalized)
            prediction_chunks.append(
                prediction.reshape(batch_size, count, n_points, -1)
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
    per_time = torch.cat(step_errors)
    per_trajectory = torch.cat(full_errors)
    return {
        "mean_time_relative_l2": float(per_time.mean()),
        "full_trajectory_relative_l2": float(per_trajectory.mean()),
    }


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
    time_generator: torch.Generator,
    loader_generator: torch.Generator,
    output_normalizer: AffineNormalizer,
    processed: dict[str, Any],
    package_source: dict[str, Any],
    experiment_source: dict[str, Any],
    best_value: float,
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
        "time_generator_state": time_generator.get_state(),
        "loader_generator_state": loader_generator.get_state(),
        "output_normalizer": output_normalizer.state_dict(),
        "selection_metric": str(config["evaluation"]["selection_metric"]),
        "best_value": float(best_value),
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
    train_dataset = PlasticityDataset(processed["train"])
    test_dataset = PlasticityDataset(processed["test"])
    loader_generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    time_generator = torch.Generator(device="cpu").manual_seed(seed + 503)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["field_batch_size"]),
        shuffle=True,
        generator=loader_generator,
        num_workers=int(config["training"].get("num_workers", 0)),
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
    output_normalizer = AffineNormalizer.from_state_dict(
        processed["output_normalizer"]
    )
    n_points = int(config["data"]["points_per_field"])
    n_times = int(config["data"]["timesteps"])
    times_per_field = int(config["training"]["times_per_field"])
    query_sampler = RandomPointSampler(
        n_points,
        int(config["sampling"]["query_points_per_field"]),
        seed=seed + 1_003,
    )
    center_count = int(config["sampling"]["source_centers_per_field"])
    center_sampler = (
        None if center_count >= n_points
        else RandomPointSampler(n_points, center_count, seed=seed + 2_003)
    )
    global_count = int(config["sampling"]["global_source_points_per_field"])
    global_sampler = (
        None if global_count >= n_points
        else RandomPointSampler(n_points, global_count, seed=seed + 3_003)
    )
    package_source = package_source_fingerprint()
    experiment_source = experiment_source_fingerprint()
    start_epoch = 1
    best_value = float("inf")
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
            for key, value in expected.items()
            if checkpoint.get(key) != value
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
        time_generator.set_state(checkpoint["time_generator_state"])
        loader_generator.set_state(checkpoint["loader_generator_state"])
        restore_rng_state(checkpoint["rng_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_value = float(checkpoint["best_value"])
        best_epoch = int(checkpoint["best_epoch"])
        reconcile_metrics(workspace / "metrics.jsonl", int(checkpoint["epoch"]))

    workspace.mkdir(parents=True, exist_ok=True)
    dump_config(config, workspace / "config.resolved.yaml")
    write_json(workspace / "environment.json", environment_metadata(device))
    write_json(workspace / "plt_source.json", package_source)
    write_json(workspace / "experiment_source.json", experiment_source)
    write_json(
        workspace / "data_provenance.json",
        {
            "raw_files": processed["raw_files"],
            "preparation": processed["preparation"],
            "graph_stats": processed["geometry"]["graph_stats"],
        },
    )
    parameters = count_trainable_parameters(model)
    print(f"Device: {device}")
    print(f"Train/test trajectories: {len(train_dataset)}/{len(test_dataset)}")
    print(f"Material points/query points: {n_points}/{query_sampler.points_per_sample}")
    print(f"Random times per field: {times_per_field}/{n_times}")
    print(f"Source centers/global sources: {center_count}/{global_count}")
    print(f"Source processing: {config['model'].get('source_processing', 'center')}")
    if config["model"].get("source_processing") == "center_compress" and center_count == n_points:
        print("All source points are retained as centers; this run does not reduce the point count.")
    print(f"Parameters: {parameters:,}")
    print(f"Triton CSR available: {triton_csr_attention_available()}")

    geometry = processed["geometry"]
    coordinates = geometry["coordinates"].to(device)
    weights = geometry["weights"].to(device)
    neighbors = geometry["neighbor_indices"].to(device)
    time_coordinates = processed["time_coordinates"].to(device)
    epochs = int(config["training"]["epochs"])
    evaluate_every = int(config["training"]["evaluate_every"])
    selection_metric = str(config["evaluation"]["selection_metric"])
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        started = time.perf_counter()
        total_error = 0.0
        neighbor_total = 0.0
        samples = 0
        for source_values, targets in train_loader:
            source_values = source_values.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            field_batch = source_values.shape[0]
            time_indices_cpu = sample_times(
                field_batch,
                n_times,
                times_per_field,
                generator=time_generator,
            )
            time_indices = time_indices_cpu.to(device)
            expanded_source, expanded_targets, query_times = expand_time_batch(
                source_values, targets, time_coordinates, time_indices
            )
            batch_size = expanded_source.shape[0]
            query_indices = query_sampler.sample(batch_size).to(device)
            center_indices = (
                None if center_sampler is None
                else center_sampler.sample(batch_size).to(device)
            )
            global_indices = (
                None if global_sampler is None
                else global_sampler.sample(batch_size).to(device)
            )
            batch_coordinates, batch_weights, batch_neighbors = expand_geometry(
                coordinates, weights, neighbors, batch_size
            )
            source, cross, center_indices, center_neighborhood = build_processor_graphs(
                config, batch_coordinates, batch_weights, batch_neighbors, query_indices, center_indices,
            )
            normalized = model_forward(
                model,
                expanded_source,
                query_times,
                source,
                cross,
                source_center_indices=center_indices,
                global_source_indices=global_indices,
                center_neighborhood=center_neighborhood,
            )
            prediction = output_normalizer.decode(normalized)
            query_targets = expanded_targets.gather(
                1,
                query_indices[..., None].expand(-1, -1, expanded_targets.shape[-1]),
            )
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
        mean_neighbors = neighbor_total / samples
        should_evaluate = (
            epoch == 1 or epoch % evaluate_every == 0 or epoch == epochs
        )
        evaluation = None
        if should_evaluate:
            evaluation = evaluate_loader(
                model, test_loader, output_normalizer, processed, config, device
            )
            current_value = float(evaluation[selection_metric])
            if current_value < best_value:
                best_value = current_value
                best_epoch = epoch
                payload = checkpoint_payload(
                    epoch=epoch, config=config, model=model, optimizer=optimizer,
                    scheduler=scheduler, query_sampler=query_sampler,
                    center_sampler=center_sampler, global_sampler=global_sampler,
                    time_generator=time_generator,
                    loader_generator=loader_generator,
                    output_normalizer=output_normalizer, processed=processed,
                    package_source=package_source,
                    experiment_source=experiment_source,
                    best_value=best_value, best_epoch=best_epoch,
                )
                atomic_torch_save(payload, workspace / "checkpoints" / "best.pt")
        payload = checkpoint_payload(
            epoch=epoch, config=config, model=model, optimizer=optimizer,
            scheduler=scheduler, query_sampler=query_sampler,
            center_sampler=center_sampler, global_sampler=global_sampler,
            time_generator=time_generator, loader_generator=loader_generator,
            output_normalizer=output_normalizer, processed=processed,
            package_source=package_source, experiment_source=experiment_source,
            best_value=best_value, best_epoch=best_epoch,
        )
        atomic_torch_save(payload, last_path)
        row = {
            "epoch": epoch,
            "seconds": time.perf_counter() - started,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_sampled_time_relative_l2": train_error,
            "mean_sampled_neighbors": mean_neighbors,
            "test_mean_time_relative_l2": (
                None if evaluation is None else evaluation["mean_time_relative_l2"]
            ),
            "test_full_trajectory_relative_l2": (
                None if evaluation is None
                else evaluation["full_trajectory_relative_l2"]
            ),
            "best_selection_value": best_value,
            "best_epoch": best_epoch,
        }
        append_json_line(workspace / "metrics.jsonl", row)
        message = f"epoch {epoch:04d}/{epochs}: train={train_error:.6e}"
        if evaluation is not None:
            message += (
                f" test_step={evaluation['mean_time_relative_l2']:.6e}"
                f" test_full={evaluation['full_trajectory_relative_l2']:.6e}"
                f" best_{selection_metric}={best_value:.6e}@{best_epoch}"
            )
        message += (
            f" neighbors={mean_neighbors:.2f}"
            f" lr={row['learning_rate']:.3e} time={row['seconds']:.2f}s"
        )
        print(message, flush=True)

    best_path = workspace / "checkpoints" / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training completed without a best checkpoint")
    shutil.copy2(best_path, workspace / "checkpoints" / "final.pt")
    summary = {
        "benchmark": str(config["experiment"]["benchmark"]),
        "model": CHECKPOINT_MODEL_NAME,
        "parameters_trainable": parameters,
        "selection_metric": selection_metric,
        "best_epoch": best_epoch,
        "best_value": best_value,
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
    config = resolve_config(
        load_config(args.config), device=args.device, epochs=args.epochs
    )
    if args.prepare_data:
        prepare_data(config)
    train(
        config,
        workspace=workspace_for(config),
        resume=args.resume,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "evaluate_loader", "expand_time_batch", "sample_times", "train",
]

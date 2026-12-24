"""Training, evaluation, and reproducibility for SuperWing PLT."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as torch_multiprocessing
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pointset_transformer import BoxDomain, RandomPointSampler, triton_csr_attention_available
from pointset_transformer.geometry import neighborhood_to_batched_csr
from experiments.common import capped_graph_batch
from experiments.common.schedulers import build_batch_scheduler
from experiments.common.config import config_fingerprint, serializable_config
from experiments.common.reproducibility import reconcile_metrics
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
from .data import (
    SuperWingDataset,
    load_processed,
    prepare_data,
    processed_path,
)
from .loading import SuperWingDataStore, center_decoder_rows


DOMAIN = BoxDomain.unit(3, periodic=False)
AEROTRANSFORMER_METRIC_DEFINITION = (
    "aerotransformer_eq7_per_sample_target_channel_range_v1"
)


def _move_batch(batch, device: torch.device):
    coordinates, targets, conditions, weights, neighbors = batch[:5]
    centers = batch[5] if len(batch) >= 6 else None
    return (
        coordinates.to(device, non_blocking=True),
        targets.to(device, non_blocking=True),
        conditions.to(device, non_blocking=True),
        weights.to(device, non_blocking=True),
        neighbors.to(device, non_blocking=True),
        None if centers is None else centers.to(device, non_blocking=True),
    )


def _build_graph(
    coordinates: torch.Tensor,
    weights: torch.Tensor,
    neighbors: torch.Tensor,
    query_indices: torch.Tensor | None,
    config: dict[str, Any],
    *,
    source_indices: torch.Tensor | None = None,
    radius: float | None = None,
):
    return capped_graph_batch(
        coordinates,
        weights,
        neighbors,
        domain=DOMAIN,
        radius=float(config["model"]["radius"]) if radius is None else radius,
        query_indices=query_indices,
        cutoff_power=config["model"]["cutoff_power"],
        source_indices=source_indices,
    )


def _build_decoder_graph(
    coordinates, weights, neighbors, queries, config, *, centers, decoder_neighbors=None,
):
    """Construct decoder neighborhoods over retained centers."""
    if centers is None:
        raise ValueError("Center-only decoding requires FPS center indices")
    radius = resolve_decoder_radius(config)
    if decoder_neighbors is None:
        # Standalone inference can supply one uncached geometry.
        # Training and dataset evaluation use the per-geometry cache instead.
        decoder_neighbors = torch.stack([
            torch.from_numpy(center_decoder_rows(
                points.detach().cpu().numpy(), row.detach().cpu().numpy(),
                radius, int(config["model"]["max_neighbors"]),
            )) for points, row in zip(coordinates, centers, strict=True)
        ]).to(coordinates.device)
    return _build_graph(
        coordinates, weights, decoder_neighbors, queries, config, source_indices=centers,
        radius=radius,
    )


def _build_center_neighborhood(
    coordinates, weights, neighbors, config, *, centers, decoder_neighbors=None,
):
    """Reuse center query rows of the scaled decoder cache after compression."""
    if centers is None or decoder_neighbors is None:
        raise ValueError("center_compress requires cached FPS centers and decoder neighbors")
    graph = _build_decoder_graph(
        coordinates, weights, neighbors, centers, config,
        centers=centers, decoder_neighbors=decoder_neighbors,
    )
    return neighborhood_to_batched_csr(
        graph.neighborhood, batch_size=coordinates.shape[0], n_sources=centers.shape[1],
        compact=config["model"]["attention_backend"] != "csr_fused",
    )


def _fixed_indices(
    batch_size: int,
    n_points: int,
    count: int,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor | None:
    if count >= n_points:
        return None
    generator = torch.Generator(device="cpu").manual_seed(seed)
    row = torch.randperm(n_points, generator=generator)[:count]
    return row[None].expand(batch_size, -1).to(device)


def _forward(
    model: torch.nn.Module,
    coordinates: torch.Tensor,
    conditions: torch.Tensor,
    source,
    cross,
    *,
    center_indices: torch.Tensor | None,
    global_indices: torch.Tensor | None,
    center_neighborhood=None,
) -> torch.Tensor:
    source_values = (
        None if model.source_channels == 0
        else conditions[:, None, :].expand(-1, coordinates.shape[1], -1)
    )
    return model(
        source_values,
        coordinates,
        cross.query_coordinates,
        source_weights=source.source_weights,
        source_mask=source.source_mask,
        query_mask=cross.query_mask,
        neighborhood=cross.neighborhood,
        source_neighborhood=source.neighborhood,
        source_center_indices=center_indices,
        global_source_indices=global_indices,
        center_neighborhood=center_neighborhood,
        condition=conditions if model.condition_embedding.enabled else None,
    )


def _channel_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AeroTransformer Eq. (7) channel errors and per-channel relative L2."""

    error = prediction - target
    target_ranges = target.amax(dim=1) - target.amin(dim=1)
    normalized_mae = error.abs().mean(dim=1) / target_ranges.clamp_min(
        torch.finfo(target.dtype).tiny
    )
    relative_l2 = torch.sqrt(
        error.square().sum(dim=1)
        / target.square().sum(dim=1).clamp_min(torch.finfo(target.dtype).tiny)
    )
    return normalized_mae, relative_l2


def _optimizer(model: torch.nn.Module, config: dict[str, Any]):
    settings = config["training"]["optimizer"]
    optimizer_type = (
        torch.optim.AdamW
        if str(settings["name"]).lower() == "adamw"
        else torch.optim.Adam
    )
    return optimizer_type(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings.get("weight_decay", 0.0)),
    )


def _scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    *,
    steps_per_epoch: int,
):
    settings = config["training"]["scheduler"]
    if str(settings["name"]).lower() == "warmup_cosine_lr":
        return build_batch_scheduler(optimizer, config["training"], steps_per_epoch=steps_per_epoch)
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(settings["max_learning_rate"]),
        epochs=int(config["training"]["epochs"]),
        steps_per_epoch=steps_per_epoch,
        pct_start=float(settings.get("pct_start", 0.5)),
        anneal_strategy=str(settings.get("anneal_strategy", "cos")),
        div_factor=float(settings.get("div_factor", 25.0)),
        final_div_factor=float(settings.get("final_div_factor", 40.0)),
    )


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    processed: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
    *,
    save_samples: int = 0,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    model.eval()
    n_points = int(config["data"]["points_per_field"])
    center_count = int(config["sampling"]["source_centers_per_field"])
    global_count = int(config["sampling"]["global_source_points_per_field"])
    normalized_mae_rows: list[torch.Tensor] = []
    relative_l2_rows: list[torch.Tensor] = []
    stored: dict[str, list[torch.Tensor]] = {
        "coordinates": [], "targets": [], "predictions": [], "conditions": []
    }
    remaining = int(save_samples)
    for batch in loader:
        coordinates, targets, conditions, weights, neighbors, fps_centers = _move_batch(batch, device)
        batch_size = coordinates.shape[0]
        if config["sampling"].get("center_policy") == "fps":
            if fps_centers is None:
                raise ValueError("FPS centers are missing from the evaluation batch")
            centers = fps_centers
        else:
            centers = _fixed_indices(
                batch_size,
                n_points,
                center_count,
                seed=int(config["experiment"]["seed"]) + 67_003,
                device=device,
            )
        global_indices = _fixed_indices(
            batch_size,
            n_points,
            global_count,
            seed=int(config["experiment"]["seed"]) + 79_019,
            device=device,
        )
        source = _build_graph(coordinates, weights, neighbors, centers, config)
        decoder_rows = batch[6].to(device) if len(batch) > 6 else None
        cross = _build_decoder_graph(
            coordinates, weights, neighbors, None, config, centers=centers,
            decoder_neighbors=decoder_rows,
        )
        center_graph = _build_center_neighborhood(
            coordinates, weights, neighbors, config, centers=centers, decoder_neighbors=decoder_rows,
        )
        prediction = _forward(
            model,
            coordinates,
            conditions,
            source,
            cross,
            center_indices=centers,
            global_indices=global_indices,
            center_neighborhood=center_graph,
        )
        normalized_mae, relative_l2 = _channel_metrics(prediction, targets)
        normalized_mae_rows.append(normalized_mae.cpu())
        relative_l2_rows.append(relative_l2.cpu())
        if remaining:
            count = min(remaining, batch_size)
            for name, value in (
                ("coordinates", coordinates),
                ("targets", targets),
                ("predictions", prediction),
                ("conditions", conditions),
            ):
                stored[name].append(value[:count].cpu())
            remaining -= count
    normalized_mae = torch.cat(normalized_mae_rows)
    relative_l2 = torch.cat(relative_l2_rows)
    names = list(processed["preparation"]["target_names"])
    metrics = {
        "metric_definition": AEROTRANSFORMER_METRIC_DEFINITION,
        "aerotransformer_surface_flow_error": float(normalized_mae.mean()),
        "aerotransformer_surface_flow_error_percent": float(
            100.0 * normalized_mae.mean()
        ),
        "aerotransformer_channel_error_percent": {
            name: float(100.0 * normalized_mae[:, channel].mean())
            for channel, name in enumerate(names)
        },
        "mean_channel_normalized_mae": float(normalized_mae.mean()),
        "mean_channel_normalized_mae_percent": float(100.0 * normalized_mae.mean()),
        "normalized_mae_percent": {
            name: float(100.0 * normalized_mae[:, channel].mean())
            for channel, name in enumerate(names)
        },
        "relative_l2": {
            name: {
                "mean": float(relative_l2[:, channel].mean()),
                "std": float(relative_l2[:, channel].std(unbiased=relative_l2.shape[0] > 1)),
            }
            for channel, name in enumerate(names)
        },
        "per_sample_normalized_mae": normalized_mae,
        "per_sample_relative_l2": relative_l2,
    }
    saved = (
        None
        if not stored["coordinates"]
        else {name: torch.cat(values) for name, values in stored.items()}
    )
    return metrics, saved


def _checkpoint_payload(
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
    processed: dict[str, Any],
    package_source: dict[str, Any],
    experiment_source: dict[str, Any],
    best_metric: float,
    best_epoch: int,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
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
        "selection_metric_definition": AEROTRANSFORMER_METRIC_DEFINITION,
        "best_aerotransformer_surface_flow_error": float(best_metric),
        "best_mean_channel_normalized_mae": float(best_metric),
        "best_epoch": int(best_epoch),
        "rng_state": capture_rng_state(),
    }


def train(
    config: dict[str, Any],
    *,
    workspace: Path,
    resume: bool,
    overwrite: bool,
    data_store: SuperWingDataStore | None = None,
) -> dict[str, Any]:
    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be combined")
    if overwrite and workspace.exists():
        shutil.rmtree(workspace)
    last_path = workspace / "checkpoints" / "last.pt"
    best_path = workspace / "checkpoints" / "best.pt"
    if not resume and workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError(f"{workspace} is not empty; pass --resume or --overwrite")

    seed = int(config["experiment"]["seed"])
    device = resolve_device(str(config["training"].get("device", "auto")))
    torch.set_float32_matmul_precision(
        str(config["training"].get("float32_matmul_precision", "high"))
    )
    seed_everything(seed, deterministic=bool(config["experiment"]["deterministic"]))
    processed = load_processed(config)
    if data_store is None:
        data_store = SuperWingDataStore(config, processed)
    train_dataset = SuperWingDataset(config, processed, "train", store=data_store)
    test_dataset = SuperWingDataset(config, processed, "test", store=data_store)
    loader_generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    train_workers = int(config["training"].get("num_workers", 0))
    prefetch_factor = int(config["training"].get("prefetch_factor", 1))
    sharing_strategy = None
    if train_workers > 0:
        sharing_strategy = str(
            config["training"].get(
                "multiprocessing_sharing_strategy", "file_system"
            )
        )
        available_strategies = torch_multiprocessing.get_all_sharing_strategies()
        if sharing_strategy not in available_strategies:
            raise ValueError(
                "Unsupported multiprocessing sharing strategy "
                f"{sharing_strategy!r}; available={sorted(available_strategies)}"
            )
        torch_multiprocessing.set_sharing_strategy(sharing_strategy)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["field_batch_size"]),
        shuffle=True,
        generator=loader_generator,
        num_workers=train_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=train_workers > 0,
        prefetch_factor=prefetch_factor if train_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config["evaluation"]["field_batch_size"]),
        shuffle=False,
        num_workers=int(config["evaluation"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    model = build_model(config["model"]).to(device)
    optimizer = _optimizer(model, config)
    scheduler = _scheduler(optimizer, config, steps_per_epoch=len(train_loader))
    n_points = int(config["data"]["points_per_field"])
    query_sampler = RandomPointSampler(
        n_points, int(config["sampling"]["query_points_per_field"]), seed=seed + 1_003
    )
    center_count = int(config["sampling"]["source_centers_per_field"])
    center_sampler = (
        None
        if center_count >= n_points or config["sampling"].get("center_policy") == "fps"
        else RandomPointSampler(n_points, center_count, seed=seed + 2_003)
    )
    global_count = int(config["sampling"]["global_source_points_per_field"])
    global_sampler = (
        None
        if global_count >= n_points
        else RandomPointSampler(n_points, global_count, seed=seed + 3_003)
    )
    package_source = package_source_fingerprint()
    experiment_source = experiment_source_fingerprint()
    start_epoch = 1
    best_metric = float("inf")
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
            raise ValueError(f"Checkpoint compatibility mismatch: {mismatches}")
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
        best_metric = float(checkpoint["best_mean_channel_normalized_mae"])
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
            "graph_stats": processed["graph_stats"],
            "center_policy": config["sampling"].get("center_policy"),
            "preload_bytes": data_store.preload_bytes,
        },
    )
    parameters = count_trainable_parameters(model)
    print(f"Device: {device}")
    print(f"Benchmark: {config['experiment']['benchmark']}")
    print(f"Train/test samples: {len(train_dataset)}/{len(test_dataset)}")
    print(f"Surface points/query points: {n_points}/{query_sampler.points_per_sample}")
    print(f"Source centers/global sources: {center_count}/{global_count}")
    print(f"Local radii: fine_source={float(config['model']['radius']):.6g} "
          f"decoder={resolve_decoder_radius(config):.6g} "
          f"(decoder_radius={config['model'].get('decoder_radius')!r})")
    print(f"Source-center policy: {config['sampling'].get('center_policy')}")
    print(f"Center compression after the first source block: retain {center_count} states; "
          f"remaining {int(config['model']['source_layers']) - 1} source blocks use the decoder radius")
    print(
        f"Model: {type(model).__name__}; conditioning={model.conditioning}; "
        f"decoder_chunk_size={getattr(model, 'decoder_chunk_size', None)}"
    )
    print(f"Parameters: {parameters:,}")
    print(f"Triton CSR available: {triton_csr_attention_available()}")
    print(f"Graph statistics: {processed['graph_stats']}")
    print(
        "Training DataLoader: "
        f"workers={train_workers} prefetch_factor="
        f"{prefetch_factor if train_workers > 0 else None} "
        f"sharing_strategy={sharing_strategy}"
    )

    epochs = int(config["training"]["epochs"])
    evaluate_every = int(config["training"]["evaluate_every"])
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        started = time.perf_counter()
        mse_total = 0.0
        normalized_mae_total = 0.0
        neighbor_total = 0.0
        samples = 0
        for batch in train_loader:
            coordinates, targets, conditions, weights, neighbors, fps_centers = _move_batch(batch, device)
            batch_size = coordinates.shape[0]
            query_indices = query_sampler.sample(batch_size).to(device)
            center_indices = (
                None if center_sampler is None else center_sampler.sample(batch_size).to(device)
            )
            if config["sampling"].get("center_policy") == "fps":
                if fps_centers is None:
                    raise ValueError("FPS centers are missing from the training batch")
                center_indices = fps_centers
            global_indices = (
                None if global_sampler is None else global_sampler.sample(batch_size).to(device)
            )
            source = _build_graph(coordinates, weights, neighbors, center_indices, config)
            decoder_rows = batch[6].to(device) if len(batch) > 6 else None
            cross = _build_decoder_graph(
                coordinates, weights, neighbors, query_indices, config, centers=center_indices,
                decoder_neighbors=decoder_rows,
            )
            center_graph = _build_center_neighborhood(
                coordinates, weights, neighbors, config, centers=center_indices, decoder_neighbors=decoder_rows,
            )
            prediction = _forward(
                model,
                coordinates,
                conditions,
                source,
                cross,
                center_indices=center_indices,
                global_indices=global_indices,
                center_neighborhood=center_graph,
            )
            rows = torch.arange(batch_size, device=device)[:, None]
            query_targets = targets[rows, query_indices]
            loss = F.mse_loss(prediction, query_targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip = config["training"].get("gradient_clip_norm")
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            optimizer.step()
            scheduler.step()
            normalized_mae, _ = _channel_metrics(
                prediction.detach(), query_targets
            )
            mse_total += float(loss.detach()) * batch_size
            normalized_mae_total += float(normalized_mae.mean(dim=1).sum())
            neighbor_total += float(cross.neighborhood.valid_mask.sum()) / int(
                query_indices.shape[1]
            )
            samples += batch_size
        train_mse = mse_total / samples
        train_metric = normalized_mae_total / samples
        mean_neighbors = neighbor_total / samples
        should_evaluate = epoch == 1 or epoch % evaluate_every == 0 or epoch == epochs
        evaluation = None
        if should_evaluate:
            evaluation, _ = evaluate_loader(
                model, test_loader, processed, config, device
            )
            selection = float(evaluation["mean_channel_normalized_mae"])
            if selection < best_metric:
                best_metric = selection
                best_epoch = epoch
                atomic_torch_save(
                    _checkpoint_payload(
                        epoch=epoch,
                        config=config,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        query_sampler=query_sampler,
                        center_sampler=center_sampler,
                        global_sampler=global_sampler,
                        loader_generator=loader_generator,
                        processed=processed,
                        package_source=package_source,
                        experiment_source=experiment_source,
                        best_metric=best_metric,
                        best_epoch=best_epoch,
                    ),
                    workspace / "checkpoints" / "best.pt",
                )
        payload = _checkpoint_payload(
            epoch=epoch,
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            query_sampler=query_sampler,
            center_sampler=center_sampler,
            global_sampler=global_sampler,
            loader_generator=loader_generator,
            processed=processed,
            package_source=package_source,
            experiment_source=experiment_source,
            best_metric=best_metric,
            best_epoch=best_epoch,
        )
        atomic_torch_save(payload, last_path)
        row = {
            "epoch": epoch,
            "seconds": time.perf_counter() - started,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_mse": train_mse,
            "train_sampled_surface_flow_error": train_metric,
            "train_mean_channel_normalized_mae": train_metric,
            "mean_sampled_neighbors": mean_neighbors,
            "test": (
                None
                if evaluation is None
                else {
                    key: value
                    for key, value in evaluation.items()
                    if not key.startswith("per_sample_")
                }
            ),
            "best_test_mean_channel_normalized_mae": best_metric,
            "best_test_aerotransformer_surface_flow_error": best_metric,
            "best_epoch": best_epoch,
        }
        append_json_line(workspace / "metrics.jsonl", row)
        message = (
            f"epoch {epoch:04d}/{epochs}: train_mse={train_mse:.6e} "
            f"train_sampled_sfe={100.0 * train_metric:.4f}%"
        )
        if evaluation is not None:
            channel_errors = evaluation["aerotransformer_channel_error_percent"]
            message += (
                " test_sfe="
                f"{evaluation['aerotransformer_surface_flow_error_percent']:.4f}%"
                f" test_delta_cp={channel_errors['Cp']:.4f}%"
                f" test_delta_cf_tau={channel_errors['Cf_tau']:.4f}%"
                f" test_delta_cf_z={channel_errors['Cf_z']:.4f}%"
                f" best_sfe={100.0 * best_metric:.4f}%@{best_epoch}"
            )
        message += (
            f" neighbors={mean_neighbors:.2f}"
            f" lr={row['learning_rate']:.3e} time={row['seconds']:.2f}s"
        )
        print(message, flush=True)

    if not best_path.is_file():
        raise RuntimeError("Training completed without a best checkpoint")
    shutil.copy2(best_path, workspace / "checkpoints" / "final.pt")
    summary = {
        "benchmark": str(config["experiment"]["benchmark"]),
        "model": CHECKPOINT_MODEL_NAME,
        "parameters_trainable": parameters,
        "best_epoch": best_epoch,
        "selection_metric_definition": AEROTRANSFORMER_METRIC_DEFINITION,
        "best_aerotransformer_surface_flow_error_percent": 100.0 * best_metric,
        "best_mean_channel_normalized_mae_percent": 100.0 * best_metric,
        "checkpoint": "checkpoints/final.pt",
    }
    write_json(workspace / "summary.json", summary)
    return summary


@torch.no_grad()
def evaluate_workspace(
    workspace: Path,
    *,
    device_name: str = "auto",
    checkpoint_name: str = "final.pt",
    data_store: SuperWingDataStore | None = None,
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
        raise ValueError(f"Checkpoint compatibility mismatch: {mismatches}")
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device).eval()
    if data_store is None:
        data_store = SuperWingDataStore(config, processed)
    dataset = SuperWingDataset(config, processed, "test", store=data_store)
    loader = DataLoader(
        dataset,
        batch_size=int(config["evaluation"]["field_batch_size"]),
        shuffle=False,
        num_workers=int(config["evaluation"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    metrics, _ = evaluate_loader(
        model,
        loader,
        processed,
        config,
        device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    per_sample_nmae = metrics.pop("per_sample_normalized_mae")
    per_sample_l2 = metrics.pop("per_sample_relative_l2")
    result = {
        "benchmark": str(config["experiment"]["benchmark"]),
        "model": CHECKPOINT_MODEL_NAME,
        "samples": len(dataset),
        "points_per_sample": int(config["data"]["points_per_field"]),
        "parameters_trainable": count_trainable_parameters(model),
        **metrics,
        "elapsed_seconds": elapsed,
        "seconds_per_sample": elapsed / len(dataset),
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "source_identity_checked": False,
    }
    write_json(workspace / "evaluation.json", result)
    torch.save(
        {
            "normalized_mae": per_sample_nmae,
            "relative_l2": per_sample_l2,
        },
        workspace / "per_sample_metrics.pt",
    )
    channels = " ".join(
        f"{name}={value:.4f}%"
        for name, value in result["aerotransformer_channel_error_percent"].items()
    )
    print(
        "SuperWing PLT AeroTransformer surface-flow error: "
        f"{result['aerotransformer_surface_flow_error_percent']:.4f}% "
        f"({channels})"
    )
    return result


def prepare_main(default_config: str | Path | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_config or load_config()["_config_path"]))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_data(load_config(args.config), overwrite=args.overwrite)


def train_main(default_config: str | Path | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_config or load_config()["_config_path"]))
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
        config,
        workspace=workspace_for(config),
        resume=args.resume,
        overwrite=args.overwrite,
    )


def evaluate_main(default_config: str | Path | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace")
    parser.add_argument("--config", default=str(default_config or load_config()["_config_path"]))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default="final.pt")
    args = parser.parse_args()
    workspace = (
        Path(args.workspace).expanduser().resolve()
        if args.workspace
        else workspace_for(load_config(args.config))
    )
    evaluate_workspace(
        workspace,
        device_name=args.device,
        checkpoint_name=args.checkpoint,
    )


def reproduce_main(default_config: str | Path | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_config or load_config()["_config_path"]))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    config = resolve_config(load_config(args.config), device=args.device, epochs=args.epochs)
    if args.prepare_data or not processed_path(config).is_file():
        prepare_data(config)
    workspace = workspace_for(config)
    # One CPU-RAM copy survives through training and the final evaluation.
    data_store = None
    if not args.skip_training:
        if args.resume and args.overwrite:
            raise ValueError("--resume and --overwrite cannot be combined")
        has_checkpoint = (workspace / "checkpoints" / "last.pt").is_file()
        if (
            not args.overwrite and not (args.resume and has_checkpoint)
            and workspace.exists() and any(workspace.iterdir())
        ):
            raise FileExistsError(f"{workspace} is not empty; pass --resume or --overwrite")
        data_store = SuperWingDataStore(config, load_processed(config))
    if not args.skip_training:
        resume = args.resume and (workspace / "checkpoints" / "last.pt").is_file()
        train(
            config,
            workspace=workspace,
            resume=resume,
            overwrite=args.overwrite,
            data_store=data_store,
        )
    if not args.skip_evaluation:
        evaluate_workspace(
            workspace,
            device_name=args.device,
            data_store=data_store,
        )


__all__ = [
    "evaluate_loader", "evaluate_main", "evaluate_workspace", "prepare_main",
    "reproduce_main", "train", "train_main",
]

"""Profile one model/scale/repeat in an isolated process."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import platform
import statistics
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode
from pointset_transformer.csr_attention import count_csr_flops

from .adapters import build_adapter
from .adapters.base import ProfileAdapter, ProfileBatch, trainable_parameters
from .clouds import load_cloud, prepare_cloud, prepare_model_cloud
from .config import load_config, point_count, resolve_model_settings, resolve_path
from .flop_counter import LightweightFlopCounter
from .provenance import source_provenance


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _training_step(
    model: ProfileAdapter,
    batch: ProfileBatch,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    prediction = model(batch)
    if prediction.shape != batch.target.shape:
        raise RuntimeError(
            f"prediction shape {tuple(prediction.shape)} != "
            f"target shape {tuple(batch.target.shape)}"
        )
    loss = model.training_loss(prediction, batch)
    loss.backward()
    if optimizer is not None:
        optimizer.step()
    return float(loss.detach())


def _environment(device: torch.device) -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "device": str(device),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    if device.type == "cuda":
        result.update(
            gpu_name=torch.cuda.get_device_name(device),
            gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory,
        )
    return result


def _result_path(
    config: dict[str, Any], model_name: str, scale: int, repeat: int
) -> Path:
    root = resolve_path(config["profile"]["result_root"])
    return root / model_name / f"scale_{scale:03d}" / f"repeat_{repeat:02d}.json"


def _write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


@contextmanager
def _best_effort(result: dict[str, Any], operation: str):
    """Keep secondary CUDA/cleanup errors from hiding the original failure.

    An illegal access can leave the CUDA context unusable, including for cache
    cleanup or allocator statistics. These diagnostics must not prevent the
    isolated profiling process from saving its result.
    """
    try:
        yield
    except Exception as error:
        result.setdefault("secondary_errors", []).append({
            "operation": operation,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        })
        print(f"{operation} failed: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)


def _measure_flops(
    model: ProfileAdapter, batch: ProfileBatch, *, backend: str = "lightweight",
    details: dict[str, Any] | None = None,
) -> tuple[int | None, int, str | None]:
    """Measure dispatcher-visible training FLOPs plus documented supplements."""

    if backend not in {"lightweight", "pytorch"}:
        raise ValueError("FLOP counter must be lightweight or pytorch")
    details = {} if details is None else details
    details.update(backend=backend, status="running", stage="setup")
    supplemental = 0
    prediction = None
    device = batch.source_coordinates.device
    try:
        supplemental = int(model.supplemental_training_flops(batch))
        model.zero_grad(set_to_none=True)
        counter = (
            LightweightFlopCounter() if backend == "lightweight"
            else FlopCounterMode(display=False)
        )
        with count_csr_flops() as fused, counter:
            details["stage"] = "forward"
            prediction = model(batch)
            if prediction.shape != batch.target.shape:
                raise RuntimeError("prediction and target shapes differ")
            _synchronize(device)
            details["stage"] = "backward"
            model.training_loss(prediction, batch).backward()
            _synchronize(device)
        visible = int(counter.get_total_flops())
        details.update(status="ok", stage="complete", csr_forward_flops=fused.forward,
                       csr_backward_flops=fused.backward)
        if backend == "lightweight":
            details["dispatcher_flops_by_op"] = dict(counter.counts)
        return visible, supplemental + fused.total, None
    except Exception as error:
        details.update(
            status="oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "error",
            error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
        )
        return None, supplemental, details["error"]
    finally:
        prediction = None
        with _best_effort(details, "flop_cleanup.zero_grad"):
            model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with _best_effort(details, "flop_cleanup.empty_cache"):
                torch.cuda.empty_cache()


def _flop_fields(model, batch, *, backend="lightweight") -> dict[str, Any]:
    details: dict[str, Any] = {}
    visible, supplemental, error = _measure_flops(
        model, batch, backend=backend, details=details,
    )
    # Record the FLOP-accounting implementation with each measurement.
    details["accounting_source_sha256"] = {
        name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for name, path in (
            ("profile_one.py", __file__),
            ("flop_counter.py", Path(__file__).with_name("flop_counter.py")),
        )
    }
    return {
        "dispatcher_training_flops": visible,
        "supplemental_training_flops": supplemental,
        "training_flops": None if visible is None else visible + supplemental,
        "flop_count_error": error,
        "flop_count_status": details["status"],
        "flop_scope": "executed forward and backward, including checkpoint recomputation",
        "flop_profiling": details,
    }


def _batch_digest(batch: ProfileBatch) -> str:
    """Hash CPU inputs/graphs before profiling, without large byte copies."""
    digest = hashlib.sha256()
    for name, value in batch.__dict__.items():
        array = value.detach().cpu().contiguous().numpy()
        digest.update(f"{name}:{array.dtype}:{array.shape}".encode())
        if array.size:
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def recount_flops(
    config_path: str | Path, model_name: str, scale: int, repeat: int,
    device_name: str, *, overwrite: bool = False, backend: str = "lightweight",
    validate: bool = False,
    cloud_cache_root: str | Path | None = None,
    rebuild_cloud_cache: bool = False,
) -> dict[str, Any]:
    """Fill FLOP fields in a successful record; never rerun timed training.

    The current YAML only locates results/caches. Architecture and profile come
    from the record. Saved model_settings are already scale-resolved. No
    optimizer is created; the shape-based count uses seeded initial weights.
    """
    locator = load_config(config_path)
    model_name = model_name.lower()
    path = _result_path(locator, model_name, scale, repeat)
    original_bytes = path.read_bytes()  # Fail before any write if missing.
    result = json.loads(original_bytes)
    if (result.get("model"), result.get("scale"), result.get("repeat")) != (
        model_name, scale, repeat,
    ):
        raise ValueError("Result identity does not match the requested run")
    if result.get("status") != "ok":
        raise ValueError("FLOP-only mode requires a successful training profile")
    if validate and backend != "lightweight":
        raise ValueError("Validation requires the lightweight counter")
    if result.get("training_flops") is not None and not overwrite and not validate:
        return result
    config = copy.deepcopy(locator)
    config["profile"] = copy.deepcopy(result["profile_settings"])
    cache_root = cloud_cache_root or locator["profile"]["cloud_cache_root"]
    if rebuild_cloud_cache:
        # The cloud sampler depends on other model settings too (e.g. whether
        # compact centers share UPT's rows). Require the exact original config,
        # not just the selected model, before reconstructing lost caches.
        original_hash = result.get("source_provenance", {}).get("config_sha256")
        current_hash = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
        if not original_hash or original_hash != current_hash:
            raise ValueError(
                "Cache reconstruction requires the original, hash-matching YAML. "
                "Restore that config or supply an existing original cache; "
                "no cache or result was modified."
            )
        if cloud_cache_root is None:
            cache_root = resolve_path(locator["profile"]["cloud_cache_root"]).parent / (
                f"flops_recount_{original_hash[:12]}"
            )
        originals = {
            resolve_path(root).resolve() for root in (
                locator["profile"]["cloud_cache_root"],
                result["profile_settings"]["cloud_cache_root"],
            )
        }
        if resolve_path(cache_root).resolve() in originals:
            raise ValueError("Recovery must use a separate cache directory, not overwrite originals")
        recovery_config = copy.deepcopy(locator)
        recovery_config["profile"]["cloud_cache_root"] = str(cache_root)
        print(f"Preparing isolated recount cache: model={model_name} scale={scale} "
              f"directory={cache_root}", flush=True)
        prepare_cloud(recovery_config, scale)
        if (model_name == "plt_compact_fixed_centers"
            or recovery_config["profile"].get("cloud_format") == "center_compress_v1"):
            prepare_model_cloud(recovery_config, scale, model_name)
    config["profile"]["cloud_cache_root"] = str(cache_root)
    settings = copy.deepcopy(result["model_settings"])
    settings.pop("scale_with_profile", None)  # Do not scale a second time.
    settings["enabled"] = True
    config["models"][model_name] = settings
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    recorded_device = result.get("environment", {}).get("device")
    if recorded_device is not None and torch.device(recorded_device).type != device.type:
        raise ValueError("Use the recorded device type to preserve the attention execution path")
    seed = int(result.get("seed", config["profile"]["seed"] + repeat))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    # Always load read-only. Explicit recovery above only writes a separate cache.
    batch = load_cloud(config, scale, model_name=model_name, prepare=False)
    digest = _batch_digest(batch)
    if result.get("batch_sha256") not in {None, digest}:
        raise ValueError("Cached inputs/graphs differ from the original profile")
    if batch.points != result["points"] or batch.queries != result["queries"]:
        raise ValueError("Cached point/query counts differ from the original profile")
    metadata = result.get("model_metadata", {})
    counts = {
        "source_centers": batch.source_center_indices.numel(),
        "global_source_points": batch.global_source_indices.numel(),
        "neighbors_per_row": batch.source_neighbors.shape[-1],
        "source_graph_edges_per_layer": batch.source_neighbors.numel(),
        "query_graph_edges_per_layer": batch.query_neighbors.numel(),
        "supernodes": batch.upt_center_indices.numel(),
    }
    for key, value in counts.items():
        if key in metadata and metadata[key] != value:
            raise ValueError(f"Cached {key} differs from the original profile")
    model = None
    try:
        batch = batch.to(device)
        model = build_adapter(config, model_name, scale=scale).to(device).train()
        if trainable_parameters(model) != result["parameters"]:
            raise ValueError("Reconstructed model parameter count differs from the record")
        # Do not mix CPU-reference FLOPs with fused-CUDA training measurements.
        if metadata.get("resolved_attention_backends") and (
            "csr_fused" in metadata["resolved_attention_backends"]
        ):
            from pointset_transformer.csr_attention import triton_csr_attention_available
            if device.type != "cuda" or not triton_csr_attention_available():
                raise ValueError("This record requires CUDA/Triton for a comparable recount")
        if validate:
            # The PyTorch reference counter can require more memory.
            # Validate at small scales with identical RNG draws.
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            pytorch = _flop_fields(model, batch, backend="pytorch")
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        fields = _flop_fields(model, batch, backend=backend)
        if rebuild_cloud_cache and fields["training_flops"] is not None:
            reconstructed = model.profile_metadata(batch)
            for key in ("active_source_points", "decoder_source_points_per_chunk",
                        "source_centers", "global_source_points", "neighbors_per_row",
                        "supernodes", "latent_tokens"):
                if key in metadata and reconstructed.get(key) != metadata[key]:
                    raise ValueError(f"Reconstructed {key} differs from the original run; result unchanged")
            if (result.get("training_flops") is not None
                and result["training_flops"] != fields["training_flops"]):
                raise ValueError("Reconstructed FLOPs differ from the original count; result unchanged")
        if validate:
            # The stock CPU counter does not register CPU FlashAttention. Its
            # known omission is audited explicitly; CUDA must match exactly.
            cpu_attention = sum(
                count for op, count in fields["flop_profiling"].get(
                    "dispatcher_flops_by_op", {}
                ).items() if "flash_attention_for_cpu" in op
            )
            if (pytorch["training_flops"] is None or fields["training_flops"] is None
                or pytorch["dispatcher_training_flops"] + cpu_attention
                != fields["dispatcher_training_flops"]
                or pytorch["supplemental_training_flops"] != fields["supplemental_training_flops"]):
                raise RuntimeError(
                    "FLOP validation failed; result unchanged. "
                    f"pytorch={pytorch['training_flops']} lightweight={fields['training_flops']}; "
                    f"pytorch_error={pytorch['flop_count_error']} new_error={fields['flop_count_error']}"
                )
            fields["flop_profiling"]["validation"] = {
                "status": "matched", "pytorch_training_flops": pytorch["training_flops"],
                "pytorch_cpu_attention_omission": cpu_attention,
            }
        details = fields["flop_profiling"]
        details.update(
            mode="flops_only", counted_at=datetime.now(timezone.utc).isoformat(),
            environment=_environment(device), seed=seed, batch_sha256=digest,
            cloud_cache_root=str(resolve_path(cache_root)),
            cloud_cache_reconstructed=rebuild_cloud_cache,
            original_batch_hash_available=result.get("batch_sha256") is not None,
            weights="seeded_initialization; shape-based count; no optimizer steps",
            source_provenance=source_provenance(config_path),
        )
        # A failed retry must not erase a previously successful FLOP count.
        if fields["training_flops"] is None and result.get("training_flops") is not None:
            fields = {"flop_profiling": details}
        # Preserve prior FLOP metadata, including the original counting failure.
        history = list(result.get("flop_count_history", []))
        history.append({key: result[key] for key in fields if key in result})
        result.update(fields, flop_count_history=history)
        if path.read_bytes() != original_bytes:
            raise RuntimeError("Result changed during recount; refusing to overwrite it")
        _write_result(path, result)
        return result
    finally:
        del model, batch
        with _best_effort(result, "recount_cleanup.gc_collect"):
            gc.collect()
        if device.type == "cuda":
            with _best_effort(result, "recount_cleanup.empty_cache"):
                torch.cuda.empty_cache()


def profile(
    config_path: str | Path,
    model_name: str,
    scale: int,
    repeat: int,
    device_name: str,
    *,
    overwrite: bool = False,
    flop_counter: str = "lightweight",
) -> dict[str, Any]:
    config = load_config(config_path)
    scale = int(scale)
    repeat = int(repeat)
    model_name = str(model_name).lower()
    if scale not in [int(value) for value in config["profile"]["scales"]]:
        raise ValueError(f"scale {scale} is not configured")
    if model_name not in config["_enabled_models"]:
        raise ValueError(f"model {model_name!r} is not enabled")
    path = _result_path(config, model_name, scale, repeat)
    if path.is_file() and not overwrite:
        return json.loads(path.read_text(encoding="utf-8"))

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    seed = int(config["profile"]["seed"]) + repeat
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    base: dict[str, Any] = {
        "protocol": config["profile"]["name"],
        "config": str(Path(config_path).resolve()),
        "model": model_name,
        "scale": scale,
        "points": point_count(config, scale),
        "repeat": repeat,
        "seed": seed,
        "status": "running",
        "profile_settings": config["profile"],
        "model_settings": resolve_model_settings(config, model_name, scale),
        "environment": _environment(device),
        "source_provenance": source_provenance(config_path),
    }
    model: ProfileAdapter | None = None
    batch: ProfileBatch | None = None
    optimizer: torch.optim.Optimizer | None = None
    try:
        base["stage"] = "load_cloud"
        batch = load_cloud(config, scale, model_name=model_name)
        base["batch_sha256"] = _batch_digest(batch)
        base["stage"] = "transfer_batch"
        batch = batch.to(device)
        base["stage"] = "build_model"
        model = build_adapter(config, model_name, scale=scale).to(device)
        model.train()
        parameters = trainable_parameters(model)
        target_value = config["profile"].get("target_parameters")
        parameter_metadata: dict[str, Any] = {"parameters": parameters}
        if target_value is not None:
            target = int(target_value)
            relative_difference = abs(parameters - target) / target
            tolerance = float(
                config["profile"]["parameter_tolerance_fraction"]
            )
            if relative_difference > tolerance:
                raise ValueError(
                    f"{model_name} has {parameters:,} parameters; target is "
                    f"{target:,} +/- {100 * tolerance:.1f}%"
                )
            parameter_metadata.update(
                parameter_target=target,
                parameter_difference_fraction=(parameters / target - 1.0),
            )
        base.update(
            **parameter_metadata,
            queries=batch.queries,
            model_metadata=model.profile_metadata(batch),
        )
        base["stage"] = "build_optimizer"
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["profile"]["learning_rate"]),
            weight_decay=float(config["profile"]["weight_decay"]),
        )

        base["stage"] = "warmup"
        for _ in range(int(config["profile"]["warmup_steps"])):
            _training_step(model, batch, optimizer)
        optimizer.zero_grad(set_to_none=True)
        _synchronize(device)

        base["stage"] = "measure_training"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elapsed: list[float] = []
        losses: list[float] = []
        for _ in range(int(config["profile"]["measured_steps"])):
            started = time.perf_counter()
            losses.append(_training_step(model, batch, optimizer))
            _synchronize(device)
            elapsed.append(time.perf_counter() - started)

        peak_allocated = None
        peak_reserved = None
        if device.type == "cuda":
            peak_allocated = int(torch.cuda.max_memory_allocated(device))
            peak_reserved = int(torch.cuda.max_memory_reserved(device))

        base["stage"] = "count_flops"
        flop_fields = _flop_fields(model, batch, backend=flop_counter)
        # Save counting failures before collecting any further CUDA metadata.
        base.update(flop_fields)
        base["stage"] = "collect_metadata"
        base.update(
            status="ok",
            stage="complete",
            model_metadata=model.profile_metadata(batch),
            warmup_steps=int(config["profile"]["warmup_steps"]),
            measured_steps=int(config["profile"]["measured_steps"]),
            step_seconds=elapsed,
            median_step_seconds=statistics.median(elapsed),
            mean_step_seconds=statistics.fmean(elapsed),
            loss=losses,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            **flop_fields,
        )
    except torch.cuda.OutOfMemoryError as error:
        base.update(
            status="oom",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
            peak_allocated_bytes=None,
            peak_reserved_bytes=None,
        )
        if device.type == "cuda":
            with _best_effort(base, "oom_diagnostics.max_memory_allocated"):
                base["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
            with _best_effort(base, "oom_diagnostics.max_memory_reserved"):
                base["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    except Exception as error:
        base.update(
            status="error",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    finally:
        del optimizer, model, batch
        with _best_effort(base, "profile_cleanup.gc_collect"):
            gc.collect()
        if device.type == "cuda":
            with _best_effort(base, "profile_cleanup.empty_cache"):
                torch.cuda.empty_cache()
    _write_result(path, base)
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="experiments/Scaling/configs/irregular.yaml"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--flops-only", action="store_true",
                        help="Update only FLOP fields of an existing successful result")
    parser.add_argument("--flop-counter", choices=("lightweight", "pytorch"),
                        default="lightweight")
    parser.add_argument("--validate-flops", action="store_true",
                        help="In FLOP-only mode, also compare against the pytorch counter (small scales only)")
    parser.add_argument("--cloud-cache-root", help="Existing alternative cache for a FLOP-only recount")
    parser.add_argument("--rebuild-cloud-cache", action="store_true",
                        help="Explicitly reconstruct an isolated cache using the hash-matching original config")
    arguments = parser.parse_args()
    if arguments.validate_flops and not arguments.flops_only:
        parser.error("--validate-flops requires --flops-only")
    if (arguments.cloud_cache_root or arguments.rebuild_cloud_cache) and not arguments.flops_only:
        parser.error("Cache recovery options require --flops-only")
    run = recount_flops if arguments.flops_only else profile
    counter_kwarg = "backend" if arguments.flops_only else "flop_counter"
    result = run(
        arguments.config,
        arguments.model,
        arguments.scale,
        arguments.repeat,
        arguments.device,
        overwrite=arguments.overwrite,
        **{counter_kwarg: arguments.flop_counter},
        **({"validate": arguments.validate_flops,
            "cloud_cache_root": arguments.cloud_cache_root,
            "rebuild_cloud_cache": arguments.rebuild_cloud_cache}
           if arguments.flops_only else {}),
    )
    memory = result.get("peak_allocated_bytes")
    memory_gib = "n/a" if memory is None else f"{memory / 1024**3:.3f} GiB"
    print(
        f"model={result['model']} scale={result['scale']} "
        f"points={result['points']} status={result['status']} "
        f"peak={memory_gib} "
        f"step={result.get('median_step_seconds', 'n/a')} "
        f"flops={result.get('training_flops', 'n/a')} "
        f"flop_status={result.get('flop_profiling', {}).get('status', 'unrecorded')}",
        flush=True,
    )
    if result["status"] == "error":
        print(result.get("traceback", result.get("error", "Profiling failed")),
              file=sys.stderr, flush=True)
        raise SystemExit(1)
    recount_attempted = (
        arguments.overwrite or arguments.validate_flops
        or result.get("training_flops") is None
    )
    if (arguments.flops_only and recount_attempted
        and result.get("flop_profiling", {}).get("status") in {"oom", "error"}):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

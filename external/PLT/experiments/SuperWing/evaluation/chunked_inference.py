"""Compare one-pass and chunked inference from a saved SuperWing checkpoint.

Run from the repository root with ``python -m
experiments.SuperWing.evaluation.chunked_inference --workspace ... --device cuda``.
The coordinator launches separate inference and verification processes and
writes measurements to a new output directory.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Subset

from pointset_transformer import PLT
from pointset_transformer.csr_attention import count_csr_flops
from pointset_transformer.geometry import BatchedRaggedNeighborhood
from pointset_transformer.models._core import LocalQueryAttention, LocalSourceAttention
from experiments.Scaling.codes.flop_counter import LightweightFlopCounter
from experiments.SuperWing.codes.plt_config import (
    CHECKPOINT_MODEL_NAME, EXPERIMENT_FAMILY, load_config,
)
from experiments.SuperWing.codes.plt_model import (
    build_model, count_trainable_parameters, experiment_source_fingerprint,
    package_source_fingerprint,
)
from experiments.SuperWing.codes.plt_runtime import (
    _build_graph, _build_decoder_graph, _build_center_neighborhood,
    _fixed_indices, _forward, _move_batch,
)
from experiments.SuperWing.codes.data import SuperWingDataset, load_processed
from experiments.common.config import config_fingerprint, serializable_config
from experiments.common.reproducibility import source_tree_fingerprint, synchronize
from experiments.structured_common.google_drive import sha256_file
from experiments.structured_common.run_artifacts import (
    atomic_torch_save, environment_metadata, resolve_device, seed_everything, write_json,
)

from .metrics import FIELD_METRICS, field_metrics, prediction_agreement, statistics, summarize


SCHEMA = "superwing_chunked_inference_v1"
INFERENCE_MODES = ("full", "chunked", "layerwise")
AGREEMENT_MODES = ("agreement", "agreement_layerwise")
METRICS_REFERENCE = (
    "https://github.com/NVIDIA/physicsnemo/blob/main/examples/cfd/"
    "external_aerodynamics/aerojepa/src/postprocessing/superwing_metrics.py"
)
FLOPS_REFERENCE = METRICS_REFERENCE.replace("superwing_metrics.py", "superwing_flops.py")


def load_run(workspace, checkpoint_name, device):
    """Validate the saved configuration and data before loading model weights."""
    config = load_config(workspace / "config.resolved.yaml")
    processed = load_processed(config)
    checkpoint_path = workspace / "checkpoints" / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected = {
        "experiment_family": EXPERIMENT_FAMILY, "model_name": CHECKPOINT_MODEL_NAME,
        "resolved_config_sha256": config_fingerprint(config),
        "resolved_config": serializable_config(config),
        "raw_files": processed["raw_files"], "preparation": processed["preparation"],
    }
    mismatches = {key: (checkpoint.get(key), value) for key, value in expected.items()
                  if checkpoint.get(key) != value}
    if mismatches:
        raise ValueError(f"Checkpoint provenance mismatch: {mismatches}")
    seed_everything(int(config["experiment"]["seed"]),
                    deterministic=bool(config["experiment"].get("deterministic", True)))
    torch.set_float32_matmul_precision(config["training"].get("float32_matmul_precision", "highest"))
    model = build_model(config["model"])
    if not isinstance(model, PLT) or model.source_execution != "active_compact":
        raise ValueError("This study requires PLT with active_compact execution")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    provenance = {
        **expected, "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "parameters_trainable": count_trainable_parameters(model),
    }
    # Do not keep optimizer state or a second copy of model weights in RAM.
    del checkpoint
    return model, config, processed, provenance


def prepare_case(batch, config, device):
    coordinates, targets, conditions, weights, neighbors, fps = _move_batch(batch, device)
    n_points = coordinates.shape[1]
    seed = int(config["experiment"]["seed"])
    if config["sampling"].get("center_policy") == "fps":
        if fps is None:
            raise ValueError("Cached FPS centers missing")
        centers = fps
    else:
        centers = _fixed_indices(1, n_points, int(config["sampling"]["source_centers_per_field"]),
                                 seed=seed + 67_003, device=device)
    globals_ = _fixed_indices(1, n_points, int(config["sampling"]["global_source_points_per_field"]),
                              seed=seed + 79_019, device=device)
    source = _build_graph(coordinates, weights, neighbors, centers, config)
    decoder_rows = batch[6].to(device) if len(batch) > 6 else None
    cross = _build_decoder_graph(
        coordinates, weights, neighbors, None, config, centers=centers,
        decoder_neighbors=decoder_rows,
    )
    # Match the training evaluator: after the first aggregation, source blocks
    # use retained-center rows of the scaled decoder cache. Build this once,
    # outside timed/profiled forwards, and reuse it in every inference mode.
    center_graph = _build_center_neighborhood(
        coordinates, weights, neighbors, config, centers=centers, decoder_neighbors=decoder_rows,
    )
    return (coordinates, conditions, source, cross, centers, globals_, center_graph), targets


def forward_case(model, case):
    coordinates, conditions, source, cross, centers, globals_, center_graph = case
    return _forward(model, coordinates, conditions, source, cross,
                    center_indices=centers, global_indices=globals_, center_neighborhood=center_graph)


def identity(dataset, index):
    row = int(dataset.rows[index])
    return {"test_index": index, "sample_id": int(dataset.processed["sample_indices"][row]),
            "geometry_id": int(dataset.processed["geometry_ids"][row])}


def loader_for(dataset, indices, device):
    return DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False,
                      num_workers=0, pin_memory=device.type == "cuda")


def reset_memory(device):
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def memory(device):
    if device.type != "cuda":
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def release_cache(device):
    gc.collect()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def count_forward_flops(model, case, device):
    """Forward only. Also count CSR QK/AV which the profiler cannot see.

    The dispatcher counter supplies a matmul-only cross-check. The profiler
    count uses the released AeroJEPA recipe's with_flops=True convention.
    Counts are logical operations, not padded hardware instructions.
    """
    reference_csr = 0

    def reference_hook(module, args, output):
        nonlocal reference_csr
        if module.resolved_attention_backend == "csr_reference":
            graph = next(arg for arg in args if isinstance(arg, BatchedRaggedNeighborhood))
            # Reference CSR uses multiply/reduce, absent from the matmul registry.
            reference_csr += 2 * graph.source_indices.numel() * (module.qk_channels + module.channels)

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    # Do NOT nest TorchDispatchMode inside torch.profiler: some PyTorch versions
    # record the redispatched operator twice. These are independent forwards.
    with profile(activities=activities, with_flops=True) as prof, count_csr_flops() as prof_fused:
        prediction = forward_case(model, case)
        synchronize(device)
    visible = sum(int(event.flops or 0) for event in prof.key_averages())
    del prediction
    hooks = [module.register_forward_hook(reference_hook) for module in model.modules()
             if isinstance(module, (LocalSourceAttention, LocalQueryAttention))]
    try:
        with LightweightFlopCounter() as counter, count_csr_flops() as fused:
            prediction = forward_case(model, case)
            synchronize(device)
        if fused.backward or prof_fused.backward:
            raise AssertionError("Inference FLOPs must not include backward")
        if fused.forward != prof_fused.forward:
            raise AssertionError("FLOP passes used different fused attention work")
        backends = list(model.resolved_attention_backends)
        matmul = counter.get_total_flops() + fused.forward + reference_csr
        # On a CPU/reference fallback, profiler coverage differs from fused CUDA.
    # Keep CPU/reference counts distinct from fused-CUDA measurements.
        paper_count = visible + fused.forward if all(x == "csr_fused" for x in backends) else None
        result = {
            "profiler_visible_forward_flops": visible,
            "csr_fused_forward_flops": fused.forward,
            "csr_reference_matmul_flops": reference_csr,
            "matmul_equivalent_forward_flops": matmul,
            "matmul_equivalent_tflops": matmul / 1e12,
            "paper_style_forward_flops": paper_count,
            "paper_style_tflops": None if paper_count is None else paper_count / 1e12,
            "dispatcher_flops_by_op": dict(counter.counts),
            "attention_backends": backends,
        }
        del prediction
        return result
    finally:
        for hook in hooks:
            hook.remove()


@torch.no_grad()
def measure_case(model, case, device, *, warmup, repeats):
    # No reference prediction or FLOP-profiler objects live during measurement.
    release_cache(device)
    for _ in range(warmup):
        prediction = forward_case(model, case)
        synchronize(device)
        del prediction
    records = []
    for _ in range(repeats):
        reset_memory(device)
        started = time.perf_counter()
        prediction = forward_case(model, case)
        synchronize(device)
        records.append({"seconds": time.perf_counter() - started, **memory(device)})
        del prediction
    return records


def save_metric_csv(path, ids, metrics, names):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["test_index", "sample_id", "geometry_id", "channel", *metrics])
        writer.writeheader()
        for i, case_id in enumerate(ids):
            for c, name in enumerate(names):
                writer.writerow({**case_id, "channel": name,
                                 **{key: float(value[i, c]) for key, value in metrics.items()}})


@torch.no_grad()
def evaluate_mode(model, dataset, config, device, args, output, indices):
    names = config["data"]["target_names"]
    scales = config["data"]["target_scale_factors"]
    physical_rows, scaled_rows, e2e, ids = [], [], [], []
    iterator = iter(loader_for(dataset, indices, device))
    for number, index in enumerate(indices):
        synchronize(device)
        started = time.perf_counter()
        batch = next(iterator)
        case, target = prepare_case(batch, config, device)
        prediction = forward_case(model, case).cpu()
        target_cpu = target.cpu()
        synchronize(device)
        e2e.append(time.perf_counter() - started)
        ids.append(identity(dataset, index))
        physical_rows.append(field_metrics(prediction, target_cpu, scale_factors=scales))
        scaled_rows.append(field_metrics(prediction, target_cpu))
        del case, target, batch, prediction, target_cpu
        if (number + 1) % 100 == 0 or number + 1 == len(indices):
            print(f"{args.phase}: scored {number + 1}/{len(indices)} fields", flush=True)
    physical = {k: torch.cat([x[k] for x in physical_rows]) for k in physical_rows[0]}
    scaled = {k: torch.cat([x[k] for x in scaled_rows]) for k in scaled_rows[0]}
    save_metric_csv(output / "metrics_physical.csv", ids, physical, names)
    save_metric_csv(output / "metrics_stored_scaled.csv", ids, scaled, names)
    atomic_torch_save({"case_ids": ids, "physical": physical, "stored_scaled": scaled},
                      output / "per_case_metrics.pt")
    result = {
        "samples": len(indices), "points_per_sample": int(config["data"]["points_per_field"]),
        "metric_definition": {
            "name": "aerojepa_released_superwing_six_metrics_v1",
            "ground_truth_max": "max(abs(target)) per sample/channel",
            "epsilon": 1e-12, "reduction_dtype": "float64", "std_ddof": 0,
            "spatial_weighting": "uniform", "case_weighting": "uniform",
            "ratios_are_percentages": False,
            "physical_units": "stored values divided by target_scale_factors",
            "target_scale_factors": scales,
        },
        "metrics_physical": summarize(physical, names),
        "metrics_stored_scaled": summarize(scaled, names),
        "sfe_percent": 100 * physical["mae_over_range"].mean().item(),
        "end_to_end_seconds": {**statistics(e2e), "total": sum(e2e)},
        "end_to_end_scope": "CPU fetch, H2D, graph assembly, source + full decoder, prediction/target D2H. Excludes metrics, disk writes, initial preload/FPS. First call may be cold.",
    }
    write_json(output / "accuracy.json", result)

    # Fresh measurements after releasing all accuracy-pass GPU tensors/caches.
    count = len(indices) if args.profile_cases == 0 else min(args.profile_cases, len(indices))
    selected = [indices[i] for i in np.linspace(0, len(indices) - 1, count, dtype=int)]
    measurements, flops = [], []
    for index, batch in zip(selected, loader_for(dataset, selected, device)):
        case, target = prepare_case(batch, config, device)
        del target  # Target labels are not part of model-forward memory.
        timing = measure_case(model, case, device, warmup=args.warmup, repeats=args.repeats)
        measurements.append({**identity(dataset, index), "repeats": timing})
        del case, batch
    # FLOP collection is separate, AFTER ALL timing/memory measurements.
    for index, batch in zip(selected, loader_for(dataset, selected, device)):
        case, target = prepare_case(batch, config, device)
        del target
        counted = count_forward_flops(model, case, device)
        flops.append({**identity(dataset, index), **counted})
        print(f"{args.phase}: case={index} forward TFLOPs={counted['paper_style_tflops']} "
              f"matmul TFLOPs={counted['matmul_equivalent_tflops']:.6g}", flush=True)
        del case, batch
    records = [row for item in measurements for row in item["repeats"]]
    result["performance"] = {
        "profiled_cases": len(selected), "warmup_per_case": args.warmup,
        "repeats_per_case": args.repeats, "field_batch_size": 1,
        "forward_seconds": statistics([x["seconds"] for x in records]),
        "peak_allocated_bytes": max(x["peak_allocated_bytes"] for x in records) if device.type == "cuda" else None,
        "peak_reserved_bytes": max(x["peak_reserved_bytes"] for x in records) if device.type == "cuda" else None,
        "forward_scope": "One complete source processor plus every query chunk, final concatenation and projection. Inputs and graphs resident. No backward, H2D, metrics or disk I/O.",
        "memory_scope": "Absolute process allocator peak, including model, input/graph storage and output. CUDA context/driver memory is not measured. CPU runs have no GPU-memory result.",
        "measurements": measurements,
    }
    valid = [x["paper_style_tflops"] for x in flops if x["paper_style_tflops"] is not None]
    result["flops"] = {
        "paper_style_tflops": statistics(valid) if len(valid) == len(flops) else None,
        "matmul_equivalent_tflops": statistics([x["matmul_equivalent_tflops"] for x in flops]),
        "per_case": flops, "cases": len(flops),
        "convention": "Forward inference per complete field, TFLOPs=FLOPs/1e12, multiply-add=2. Profiler-supported operators + otherwise invisible fused CSR QK/AV. Also report dispatcher matmul-only + all CSR QK/AV cross-check. Excludes graph search/FPS, indexing, uncounted nonlinearities and reductions, metrics, backward. Not TFLOPs/s.",
        "reference": FLOPS_REFERENCE,
        "caveat": "Profiler coverage is version/backend dependent. Logical counts exclude masked hardware tile work. Geometry-dependent edge counts can vary across cases. Paper-style count requires fused CSR, not the portable CPU fallback.",
    }
    return result


def configure_decoder(model, mode, chunk_size):
    """Apply execution options after validating the checkpoint configuration."""

    if mode not in INFERENCE_MODES:
        raise ValueError(f"Unknown inference mode: {mode}")
    model.decoder_execution = "layer_major" if mode == "layerwise" else "chunk_major"
    model.decoder_chunk_size = None if mode == "full" else chunk_size


@torch.no_grad()
def verify_mode(model, dataset, config, device, args, output, indices):
    rows, ids = [], []
    candidate = "layerwise" if getattr(args, "phase", None) == "agreement_layerwise" else "chunked"
    for number, (index, batch) in enumerate(zip(indices, loader_for(dataset, indices, device))):
        case, target = prepare_case(batch, config, device)
        del target
        configure_decoder(model, "full", args.chunk_size)
        reference = forward_case(model, case).cpu()
        configure_decoder(model, candidate, args.chunk_size)
        actual = forward_case(model, case).cpu()
        rows.append(prediction_agreement(reference, actual, atol=args.atol, rtol=args.rtol))
        ids.append(identity(dataset, index))
        del case, batch, reference, actual
        if (number + 1) % 100 == 0 or number + 1 == len(indices):
            print(f"agreement ({candidate}): checked {number + 1}/{len(indices)} fields", flush=True)
    combined = {k: torch.cat([x[k] for x in rows]) for k in rows[0]}
    save_metric_csv(output / "differences.csv", ids, combined, config["data"]["target_names"])
    failed = int(combined["failed_values"].sum())
    return {"reference_mode": "full", "candidate_mode": candidate,
            "samples": len(indices), "atol": args.atol, "rtol": args.rtol,
            "tolerance_units": "stored scaled channels, same tensors as model output",
            "passed": failed == 0, "failed_values": failed,
            "worst_absolute_difference": combined["max_absolute_difference"].max().item(),
            "by_channel": summarize(combined, config["data"]["target_names"])}


def worker(args):
    workspace, output = Path(args.workspace).resolve(), Path(args.output).resolve()
    manifest = json.loads((output / "manifest.json").read_text())
    repo = Path(__file__).resolve().parents[3]
    if sha256_file(workspace / "checkpoints" / args.checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after comparison submission")
    if sha256_file(workspace / "config.resolved.yaml") != manifest["config_file_sha256"]:
        raise ValueError("Saved configuration changed after comparison submission")
    device = resolve_device(args.device)
    print(f"Starting isolated {args.phase} evaluation on {device}", flush=True)
    model, config, processed, provenance = load_run(
        workspace, args.checkpoint, device
    )
    # Runtime attributes only. All other execution and learned settings are kept.
    configure_decoder(model, "full" if args.phase in AGREEMENT_MODES else args.phase,
                      args.chunk_size)
    dataset = SuperWingDataset(config, processed, "test")
    indices = list(range(len(dataset) if args.max_cases == 0 else min(args.max_cases, len(dataset))))
    if not indices:
        raise ValueError("Empty test split")
    destination = output / args.phase
    destination.mkdir(exist_ok=True)
    result = (verify_mode if args.phase in AGREEMENT_MODES else evaluate_mode)(
        model, dataset, config, device, args, destination, indices
    )
    result.update(schema=SCHEMA, run_id=manifest["run_id"], mode=args.phase, provenance=provenance,
                  environment=environment_metadata(device),
                  decoder_chunk_size=model.decoder_chunk_size,
                  decoder_execution=model.decoder_execution,
                  float32_matmul_precision=torch.get_float32_matmul_precision(),
                  tf32_cuda_matmul=torch.backends.cuda.matmul.allow_tf32,
                  autocast=False, dtype="float32", metrics_reference=METRICS_REFERENCE)
    write_json(destination / "result.json", result)


def make_comparison(output):
    manifest = json.loads((output / "manifest.json").read_text())
    include_layerwise = manifest["arguments"].get("include_layerwise", False)
    modes = INFERENCE_MODES if include_layerwise else INFERENCE_MODES[:2]
    agreements = AGREEMENT_MODES if include_layerwise else AGREEMENT_MODES[:1]
    phases = (*modes, *agreements)
    results = {mode: json.loads((output / mode / "result.json").read_text())
               for mode in phases}
    for key in ("provenance", "samples", "float32_matmul_precision", "dtype",
                "tf32_cuda_matmul", "autocast"):
        if any(results[mode][key] != results["full"][key] for mode in phases):
            raise ValueError(f"Cannot compare different {key}")
    if any(results[mode]["environment"]["accelerator"] != results["full"]["environment"]["accelerator"]
           for mode in phases):
        raise ValueError("Different profiling accelerators")
    if any(result["run_id"] != manifest["run_id"] for result in results.values()):
        raise ValueError("Stale results from another comparison")
    table = []
    for mode in modes:
        result = results[mode]
        flop_stats = result["flops"]["paper_style_tflops"]
        for channel, metrics in result["metrics_physical"].items():
            table.append({"mode": mode, "channel": channel,
                          **{f"{metric}_{stat}": metrics[metric][stat]
                             for metric in FIELD_METRICS for stat in ("mean", "std")},
                          "mean_tflops": None if flop_stats is None else flop_stats["mean"],
                          "std_tflops": None if flop_stats is None else flop_stats["std"],
                          "forward_seconds_median": result["performance"]["forward_seconds"]["median"],
                          "peak_allocated_bytes": result["performance"]["peak_allocated_bytes"]})
    with (output / "table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    passed = all(results[mode]["passed"] for mode in agreements)
    write_json(output / "comparison.json", {
        "schema": SCHEMA, "status": "complete" if passed else "agreement_failed",
        "manifest": manifest, "agreement": results["agreement"],
        **({"agreement_layerwise": results["agreement_layerwise"]} if include_layerwise else {}),
        "modes": {mode: results[mode] for mode in modes},
        "comparison_to_paper": "Same metric formulas and forward-count scope, not a matched training split or training budget. Raw errors have explicit physical and stored-scaled unit variants.",
    })
    for mode in modes:
        r = results[mode]
        print(f"{mode}: SFE={r['sfe_percent']:.6f}% "
              f"forward={r['performance']['forward_seconds']['median']:.6f}s "
              f"peak_bytes={r['performance']['peak_allocated_bytes']} "
              f"TFLOPs={r['flops']['paper_style_tflops']}", flush=True)
    print(f"All prediction comparisons passed: {passed}. Results: {output}", flush=True)
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="experiments/SuperWing/workspaces/plt")
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--output", help="Default: <workspace>/chunked_inference[_layerwise]")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--include-layerwise", action="store_true",
                        help="Also profile source-cached layer-major inference and verify it against full decoding")
    parser.add_argument("--max-cases", type=int, default=0, help="0 scores/verifies the complete test split")
    parser.add_argument("--profile-cases", type=int, default=16, help="Evenly spaced test cases for timing/FLOPs; 0 means all")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--overwrite", action="store_true", help="Only replace this evaluator's marked output directory")
    parser.add_argument("--phase", choices=(*INFERENCE_MODES, *AGREEMENT_MODES), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.phase in ("layerwise", "agreement_layerwise") and not args.include_layerwise:
        parser.error("layerwise phases require --include-layerwise")
    for key in ("chunk_size", "warmup", "repeats"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if min(args.max_cases, args.profile_cases) < 0:
        parser.error("case counts must be non-negative")
    if any(not math.isfinite(x) or x < 0 for x in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and non-negative")
    if Path(args.checkpoint).name != args.checkpoint:
        parser.error("checkpoint must be a filename inside workspace/checkpoints")
    workspace = Path(args.workspace).resolve()
    default_output = "chunked_inference_layerwise" if args.include_layerwise else "chunked_inference"
    output = Path(args.output).resolve() if args.output else workspace / default_output
    args.workspace, args.output = str(workspace), str(output)
    if output == workspace or output in workspace.parents or output == workspace / "checkpoints" or workspace / "checkpoints" in output.parents:
        parser.error("Output must not replace the workspace or checkpoint directory")
    if args.phase:
        worker(args)
        return
    marker = output / "manifest.json"
    if output.exists() and any(output.iterdir()):
        if not args.overwrite or not marker.is_file() or json.loads(marker.read_text()).get("schema") != SCHEMA:
            parser.error("Output exists. Use another directory or --overwrite on an existing comparison")
    output.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[3]
    manifest = {
        "schema": SCHEMA, "run_id": uuid.uuid4().hex, "arguments": vars(args),
        "checkpoint_sha256": sha256_file(workspace / "checkpoints" / args.checkpoint),
        "config_file_sha256": sha256_file(workspace / "config.resolved.yaml"),
        "evaluation_source": source_tree_fingerprint((Path(__file__).parent,), relative_to=repo),
        "flop_counter_sha256": sha256_file(repo / "experiments/Scaling/codes/flop_counter.py"),
        "metrics_reference": METRICS_REFERENCE, "flops_reference": FLOPS_REFERENCE,
    }
    write_json(marker, manifest)
    write_json(output / "comparison.json", {"schema": SCHEMA, "status": "running", "manifest": manifest})
    command = [sys.executable, "-u", "-m", "experiments.SuperWing.evaluation.chunked_inference"]
    for key in ("workspace", "checkpoint", "output", "device", "chunk_size", "max_cases",
                "profile_cases", "warmup", "repeats", "atol", "rtol"):
        command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    if args.include_layerwise:
        command.append("--include-layerwise")
    phases = (*INFERENCE_MODES, *AGREEMENT_MODES) if args.include_layerwise else ("full", "chunked", "agreement")
    for phase in phases:
        try:
            subprocess.run([*command, "--phase", phase], check=True)
        except subprocess.CalledProcessError as error:
            write_json(output / "comparison.json", {
                "schema": SCHEMA, "status": "failed", "phase": phase,
                "manifest": manifest, "error": str(error),
            })
            raise
    if not make_comparison(output):
        raise SystemExit("Prediction agreement failed. Inspect differences.csv before comparing efficiency.")


if __name__ == "__main__":
    main()

"""Score dimensional pressure reconstructed from exported HiLift Cp predictions.

CPU-only, bounded-buffer postprocessing. No model, training, or evaluator imports.
Metric columns follow AeroJEPA Table 1, with formulas and population standard
deviation following its released SuperWing evaluator. This does not reproduce
AeroJEPA's HiLift split or boundary-layer evaluation point set.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


METRICS = ("rel_l2", "rel_l1", "rmse_over_gtmax", "mae_over_gtmax", "rmse", "mae")
PAPER = "https://arxiv.org/html/2605.05586v1#S3.T1"
REFERENCE = (
    "https://github.com/NVIDIA/physicsnemo/blob/"
    "26eaf48a7219ee9cb481ce338676758b41bfa6ce/"
    "examples/cfd/external_aerodynamics/aerojepa/src/postprocessing/superwing_metrics.py"
)


@dataclass
class FieldSums:
    points: int = 0
    error2: float = 0.0
    error1: float = 0.0
    target2: float = 0.0
    target1: float = 0.0
    target_max_abs: float = 0.0

    def update(self, difference, target):
        difference, target = (np.asarray(x, dtype=np.float64) for x in (difference, target))
        if difference.shape != target.shape or target.ndim != 1:
            raise ValueError("Expected aligned one-dimensional fields")
        if not np.isfinite(difference).all() or not np.isfinite(target).all():
            raise ValueError("Non-finite metric inputs")
        self.points += len(target)
        self.error2 += float(np.sum(difference * difference))
        self.error1 += float(np.sum(np.abs(difference)))
        self.target2 += float(np.sum(target * target))
        self.target1 += float(np.sum(np.abs(target)))
        self.target_max_abs = max(self.target_max_abs, float(np.max(np.abs(target), initial=0)))

    def result(self):
        if self.points == 0:
            raise ValueError("Cannot score an empty field")
        eps = 1e-12
        rmse = math.sqrt(self.error2 / self.points)
        mae = self.error1 / self.points
        return {
            "rel_l2": math.sqrt(self.error2) / max(math.sqrt(self.target2), eps),
            "rel_l1": self.error1 / max(self.target1, eps),
            "rmse_over_gtmax": rmse / max(self.target_max_abs, eps),
            "mae_over_gtmax": mae / max(self.target_max_abs, eps),
            "rmse": rmse,
            "mae": mae,
        }


def statistics(cases, field):
    """Equal weight per geometry, not one pooled norm across geometries."""
    return {
        key: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=0)),
              "median": float(np.median(values))}
        for key in METRICS
        for values in [[case[field][key] for case in cases]]
    }


def score_case(directory, record, *, chunk_points=1_048_576, progress=True):
    """Read only Cp truth/prediction, verifying raw-data hashes in the same pass."""
    if chunk_points < 1:
        raise ValueError("chunk_points must be positive")
    directory = Path(directory)
    sample = record["full_field_sample"]
    native = sample["native_metadata"]
    case_id = record["case_id"]
    if sample["target"] != "Cp" or native["case_id"] != case_id:
        raise ValueError(f"Wrong target/case metadata for {case_id}")
    if not sample["native_row_order_preserved"]:
        raise ValueError("Expected native-row-aligned exported arrays")
    n = sample["native_points"]
    if n <= 0 or n != record["native_points"] or n != record["query_points"]:
        raise ValueError("Export must contain all native query points")
    p_ref, q_ref = float(sample["reference_pressure"]), float(native["q_ref"])
    if not math.isfinite(p_ref) or not math.isfinite(q_ref) or q_ref <= 0:
        raise ValueError("Invalid reference pressure or q_ref")
    if native["contract"]["reference_pressure"] != p_ref:
        raise ValueError("Pressure reference differs from the native-data contract")
    arrays, hashes = {}, {}
    cp_sums, p_sums = FieldSums(), FieldSums()
    try:
        for name in ("cp_true", "cp_pred"):
            metadata = sample["files"][name]
            filename = directory / metadata["file"]
            if filename.resolve().parent != directory.resolve():
                raise ValueError("Export paths must stay inside their case directory")
            if filename.stat().st_size != metadata["file_bytes"]:
                raise ValueError(f"Incomplete export: {filename}")
            array = np.load(filename, mmap_mode="r", allow_pickle=False)
            arrays[name] = array
            if (array.shape != (n,) or list(array.shape) != metadata["shape"]
                    or array.dtype.str != metadata["dtype"] or array.dtype.str != "<f4"):
                raise ValueError(f"Export shape/dtype mismatch: {filename}")
            hashes[name] = hashlib.sha256()
        next_progress = 25
        for start in range(0, n, chunk_points):
            stop = min(start + chunk_points, n)
            values = {}
            for name, array in arrays.items():
                raw = np.ascontiguousarray(array[start:stop])
                hashes[name].update(memoryview(raw).cast("B"))
                values[name] = raw.astype(np.float64)
            truth = values["cp_true"]
            difference = values["cp_pred"] - truth
            cp_sums.update(difference, truth)
            # Subtract Cp before adding the common offset to avoid cancellation.
            p_sums.update(q_ref * difference, p_ref + q_ref * truth)
            if progress and 100 * stop / n >= next_progress:
                print(f"  {case_id}: {stop:,}/{n:,} points", flush=True)
                next_progress += 25
        for name, digest in hashes.items():
            if digest.hexdigest() != sample["files"][name]["data_sha256"]:
                raise ValueError(f"SHA-256 mismatch: {directory / sample['files'][name]['file']}")
    finally:
        for array in arrays.values():
            array._mmap.close()
    return {
        "case_id": case_id, "points": n, "reference_pressure": p_ref, "q_ref": q_ref,
        "p": p_sums.result(), "Cp_pointwise": cp_sums.result(),
        "p_target_max_abs": p_sums.target_max_abs,
        "verified_data_sha256": {key: value.hexdigest() for key, value in hashes.items()},
    }


def score_workspace(workspace, *, chunk_points=1_048_576, progress=True):
    workspace = Path(workspace).resolve()
    root = workspace / "full_field"
    evaluation_bytes = (root / "evaluation.json").read_bytes()
    evaluation = json.loads(evaluation_bytes)
    if evaluation["target"] != "Cp" or evaluation["scope"] != "full_native_surface":
        raise ValueError("Expected an existing full-native-surface Cp evaluation")
    records = evaluation["cases"]
    ids = [record["case_id"] for record in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicated evaluation cases")
    exported = [record for record in records if record.get("full_field_sample") is not None]
    if not exported:
        raise ValueError(f"No complete prediction exports in {root}")
    cases = []
    for record in exported:
        case_id = record["case_id"]
        if Path(case_id).name != case_id or case_id.startswith("."):
            raise ValueError("Invalid committed case directory")
        directory = root / "cases" / case_id
        if json.loads((directory / "result.json").read_bytes()) != record:
            raise ValueError(f"Per-case result differs from evaluation.json: {case_id}")
        if record["run_identity"] != evaluation["run_identity"]:
            raise ValueError(f"Mismatched evaluation run: {case_id}")
        if progress:
            print(f"Scoring {evaluation['split']} / {case_id}", flush=True)
        cases.append(score_case(directory, record, chunk_points=chunk_points, progress=progress))
    evaluated_ids = {case["case_id"] for case in cases}
    return {
        "workspace": str(workspace), "split": evaluation["split"],
        "checkpoint": evaluation["checkpoint"], "checkpoint_epoch": evaluation["checkpoint_epoch"],
        "run_identity": evaluation["run_identity"],
        "evaluation_json_sha256": hashlib.sha256(evaluation_bytes).hexdigest(),
        "test_case_count": len(records), "evaluated_case_count": len(cases),
        "is_complete_test_set": len(cases) == len(records),
        "scope": "all_native_points_of_exported_cases",
        "selection": "Existing saved exports, not selected using pressure errors",
        "unavailable_prediction_cases": [case for case in ids if case not in evaluated_ids],
        "summary_p": statistics(cases, "p"),
        "summary_Cp_pointwise": statistics(cases, "Cp_pointwise"), "cases": cases,
    }


def make_report(workspaces, *, chunk_points=1_048_576, progress=True):
    return {
        "created_at": datetime.now(timezone.utc).isoformat(), "target": "p",
        "pressure_units": "slug/(in*s^2)", "pressure_reconstruction": "p = p_ref + q_ref * Cp",
        "error_reconstruction": "p_pred - p_true = q_ref * (Cp_pred - Cp_true)",
        "precision": "float64 reconstruction/accumulation from saved float32 Cp, not native P arrays",
        "weighting": "uniform_per_native_point_including_zero_area_points",
        "aggregation": "mean/median/population_std (ddof=0) of per-case metrics",
        "ratio_units": "fractions, not percentages", "denominator_floor": 1e-12,
        "metric_definitions": {
            "rel_l2": "sqrt(sum(error^2)) / sqrt(sum(p_true^2))",
            "rel_l1": "sum(abs(error)) / sum(abs(p_true))",
            "rmse_over_gtmax": "sqrt(mean(error^2)) / max(abs(p_true))",
            "mae_over_gtmax": "mean(abs(error)) / max(abs(p_true))",
            "rmse": "sqrt(mean(error^2))", "mae": "mean(abs(error))",
        },
        "references": {"table_columns": PAPER, "metric_formula_implementation": REFERENCE},
        "caveats": [
            "Only exported cases have recoverable pointwise prediction errors. The 36-case area-weighted Cp summaries cannot determine these six pointwise pressure metrics.",
            "Matching metric formulas does not make the native-surface/single-AoA experiments directly comparable to AeroJEPA's different HiLift split and boundary-layer representation.",
            "Absolute RMSE/MAE require matching physical units for comparisons. AeroJEPA's HiLift pressure preprocessing has not been reproduced here.",
            "The reference pressure offset reduces relative pressure errors without improving the underlying Cp predictions.",
        ],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runs": [score_workspace(path, chunk_points=chunk_points, progress=progress) for path in workspaces],
    }


def write_report(report, filename):
    """Never overwrite existing reports or the original evaluation files."""
    filename = Path(filename)
    if filename.suffix != ".json":
        raise ValueError("Output must have a .json extension")
    csv_name = filename.with_suffix(".csv")
    if filename.exists() or csv_name.exists():
        raise FileExistsError("Output already exists; select a new report filename")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["split", "checkpoint_epoch", "evaluated_cases", "test_cases", "row_type", "case_id", *METRICS])
    for run in report["runs"]:
        prefix = [run["split"], run["checkpoint_epoch"], run["evaluated_case_count"], run["test_case_count"]]
        for case in run["cases"]:
            writer.writerow([*prefix, "case", case["case_id"], *[case["p"][key] for key in METRICS]])
        for stat in ("mean", "std", "median"):
            writer.writerow([*prefix, stat, "", *[run["summary_p"][key][stat] for key in METRICS]])
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("x", encoding="utf-8") as stream:
        stream.write(text)
    with csv_name.open("x", encoding="utf-8", newline="") as stream:
        stream.write(buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON path; also writes a CSV")
    parser.add_argument("--chunk-points", type=int, default=1_048_576)
    args = parser.parse_args()
    if args.chunk_points < 1:
        parser.error("--chunk-points must be positive")
    if args.output.suffix != ".json":
        parser.error("--output must end in .json")
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        parser.error("Output exists; choose a new path")
    report = make_report(args.workspace, chunk_points=args.chunk_points)
    write_report(report, args.output)
    for run in report["runs"]:
        print(f"{run['split']}: {run['evaluated_case_count']}/{run['test_case_count']} cases")
        for key in METRICS:
            value = run["summary_p"][key]
            print(f"  {key}: {value['mean']:.8g} +/- {value['std']:.8g}")
    print(f"Saved {args.output} and {args.output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()

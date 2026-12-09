# Evaluation Architecture: `EvaluationEngine`

[`EvaluationEngine`](../../../src/evaluation/engine.py) runs the same post-training benchmark for **SMART**, **uPDEt-KNN**, and any future surrogate, so their results are directly comparable. It measures accuracy in physical units (mm), checks physical feasibility of the predictions, profiles hardware cost and speedup over Abaqus FEM, and summarizes training convergence, delegating each part to one of **7 pluggable strategies**.

---

## Navigation

| Resource | Purpose |
| :--- | :--- |
| [UMLdiagrams/class_diagram.md](./UMLdiagrams/class_diagram.md) | UML Class Diagram |
| [components.md](./components.md) | Auto-synced catalog of all injectable classes (`src/evaluation/`) & wiring snippet |
| [error_metrics.md](./error_metrics.md) | Exact formulations for per-channel & joint 4-channel relative $L_2$ metrics |
| [`scripts/README.md`](../../../scripts/README.md) | Full CLI scripts index (including [`evaluate_model.py`](../../../scripts/evaluate_model.py)) |

---

## The 7 Pipeline Strategies

After loading the trained checkpoint and checking that the `BatchLoader` and model contracts match (the same batch contract described in [TrainingEngine › Contracts](../training_engine/architecture.md#contracts)), `EvaluationEngine` always runs the same sequence: inference on the held-out test split, conversion back to physical units, error metrics, feasibility checks, hardware profiling, training-history analysis, and report export. Each step is delegated to one of the 7 strategies below. Go through them in order and check in [components.md](./components.md) whether the existing implementations fit your dataset and benchmarking needs.

### 1. `InferenceRunner` (`runner`) — Model + Test `DataLoader` $\rightarrow$ Predictions `Dict[str, np.ndarray]`
Runs the trained model over the full test split in inference mode and gathers every batch output into complete arrays.
- **Responsibilities:**
  - Move the model to the target device, switch it to `eval()` mode, and run the forward pass on every test batch under `torch.no_grad()`.
  - Call the `BatchLoader`'s `reconstruct_predictions` so model-native outputs come back in the dataset's canonical field shape.
  - Move the outputs to CPU and concatenate them along the sample axis into one NumPy array per predicted field.

### 2. `Denormalizer` (`denormalizer`) — Normalized Fields $\rightarrow$ Physical Units
The model works in normalized space; this step maps predictions and targets back to physical units so every metric downstream has a real-world meaning.
- **Responsibilities:**
  - Invert the normalization of the predicted fields using the training statistics stored in `statistical_data.json`.
  - Bring the ground-truth targets into the same physical units, detecting whether they are already raw so they are never rescaled twice.
  - Derive dependent physical fields, such as the deformed coordinates obtained by adding the displacements to the reference mesh.

### 3. `PhysicalMetricsCalculator` (`metrics_calc`) — Predictions vs. Ground Truth $\rightarrow$ Accuracy Metrics
Quantifies how close the surrogate is to the reference simulation, entirely in physical units.
- **Responsibilities:**
  - Compare physical predictions and ground-truth fields sample by sample across the whole test split.
  - Compute a set of complementary error metrics: global relative error, maximum pointwise error, region-specific errors, and gradient-based errors that capture how well the shape of the deformation is reproduced.
  - Exclude samples whose ground-truth norm is close to zero, since relative errors on almost-undeformed states would be dominated by numerical noise.

### 4. `FeasibilityValidator` (`validator`) — Predicted Geometry $\rightarrow$ Feasibility Metrics
A model can achieve low average error and still predict something physically impossible. This step checks the predictions against hard physical constraints.
- **Responsibilities:**
  - Compare the predicted geometry against the boundary or obstacle constraints of each test sample.
  - Quantify the violations: maximum depth, mean depth over violating nodes, and the percentage of boundary nodes that break the constraint.
  - Produce a pass/fail flag based on an engineering tolerance.

### 5. `BenchmarkProfiler` (`profiler`) — Model + Sample Batch $\rightarrow$ Hardware Metrics
Measures the computational cost of the surrogate and how it compares with running the numerical solver.
- **Responsibilities:**
  - Run several untimed warm-up passes so GPU kernels and caches are initialized before measuring.
  - Time repeated forward passes and record per-sample latency, peak GPU memory, and total/trainable parameter counts.
  - Divide a reference FEM runtime per sample by the surrogate latency to obtain the speedup factor.

### 6. `TrainingHistoryAnalyzer` (`training_analyzer`, optional) — `training_metrics.jsonl` $\rightarrow$ KPIs, Table & Plots
Reviews how training converged by reading the telemetry log written during training. It runs automatically whenever that log is found.
- **Responsibilities:**
  - Parse the per-epoch log and compute convergence KPIs such as best epoch, best validation loss, and total loss reduction.
  - Export the epoch history as a CSV table and keep a copy of the raw log alongside the evaluation results.
  - Plot the training curves so convergence can be inspected next to the final test metrics.

### 7. `ReportExporter` (`exporter`) — Evaluation Summary $\rightarrow$ Report Files
Takes the aggregated accuracy, feasibility, hardware, and training results and writes them to disk in human-readable and machine-readable form.
- **Responsibilities:**
  - Format the evaluation summary into readable report tables and into a structured record that scripts can load.
  - Write these files to the output directory, so results can be read directly or aggregated across runs.
  - Combine several output formats when needed and return the paths of every file it created.

---

## Worked Example: Benchmarking `uPDEt-KNN` on 2D Forging

**What we start with:** The `best_model.pt` checkpoint and the `training_metrics.jsonl` log produced by `TrainingEngine`; the held-out `test.npz` split with `1,600` samples (`80` simulations × `20` timesteps) on `101 × 31` meshes, served through `DieDatasetSurfVolBatchLoader`; and the `statistical_data.json` file produced by `DatasetEngine`.

**What we want at the end:** A results folder `results/TrainingAnalysis/demo/` containing `evaluation_summary.md`, `evaluation_metrics.json`, `training_history.csv`, `training_curves.png`, and a copy of `training_metrics.jsonl`. Together they tell us how accurate the model is in millimeters, whether the predicted workpiece penetrates the rigid die, how much faster the surrogate is than Abaqus (`120 s` per simulation), and how cleanly training converged.

Here is what each responsibility does in this specific run:

### 1. `InferenceRunner` (`BatchedInferenceRunner`)
- Moves `UPDEtModelWrapper` to CUDA, switches it to `eval()` mode, and runs inference over all `1,600` test samples under `torch.no_grad()`.
- For every batch, calls `reconstruct_predictions` to stitch `surf_pred` `(B, 101, 2)` and `vol_pred` `(B, 3030, 2)` back into the full `(B, 101, 31, 2)` grid.
- Concatenates all batches into a single normalized `displacements` array of shape `(1600, 101, 31, 2)`.

### 2. `Denormalizer` (`StatisticalDenormalizer`)
- Applies $u_{phys} = u_{norm} \cdot \sigma + \mu$ to the predicted displacements, using the per-channel ($u_x$, $u_y$) mean and std from `statistical_data.json`, to get millimeters.
- Checks whether the ground-truth displacements are normalized (mean ≈ 0, std ≈ 1) or already raw, and only rescales them in the first case.
- Computes the deformed coordinates `coords = coords_initial + displacements` `(1600, 101, 31, 2)` for both predictions and ground truth.

### 3. `PhysicalMetricsCalculator` (`PlasticityMetricsCalculator`)
- Compares the predicted and true millimeter displacement fields, and also the joint 4-channel field `[X, Y, u_x, u_y]` used as the standard metric in the literature (Geo-FNO, Transolver, PLT).
- Computes `rel_l2_overall`, `joint_4channel_rel_l2`, `l_inf_max_mm`, `surface_rel_l2` (top contact row), `volume_rel_l2` (interior nodes), and `sobolev_h1_semi_norm` (error on finite-difference displacement gradients).
- Skips the $t = 0$ frames, whose displacement norm is below `0.1 mm`, so relative errors are averaged only over states where the workpiece is actually deforming.

### 4. `FeasibilityValidator` (`DiePenetrationValidator`, `tolerance_mm=0.05`)
- At each of the `101` top-surface nodes, compares the predicted workpiece height $y$ with the rigid die contour `die_boundary` `(1600, 101, 2)`, computing the penetration as $\max(0,\, y_{surf} - y_{die})$.
- Reports `max_die_penetration_mm`, `mean_die_penetration_mm` (over violating nodes only), and `penetration_violation_rate_pct`.
- Sets `contact_feasibility_pass` to `1.0` (PASS) if the maximum penetration stays within `0.05 mm`, and to `0.0` (FAIL) otherwise.

### 5. `BenchmarkProfiler` (`HardwareProfiler`, `warmup_runs=5`, `timing_runs=20`)
- Runs `5` untimed forward passes on one test batch to warm up the GPU.
- Times `20` passes with CUDA events and records `inference_latency_ms_per_sample`, `peak_vram_mb`, and the total and trainable parameter counts.
- Divides the `120 s` Abaqus runtime by the per-sample latency to obtain `surrogate_speedup_vs_fem`.

### 6. `TrainingHistoryAnalyzer` (`TrainingTelemetryAnalyzer`)
- Locates `training_metrics.jsonl` next to the checkpoint and computes the best epoch, best validation loss, and overall loss reduction.
- Writes `training_history.csv` and copies `training_metrics.jsonl` into `results/TrainingAnalysis/demo/`.
- Renders the multi-panel convergence dashboard as `training_curves.png`.

### 7. `ReportExporter` (`CompositeReportExporter` = `MarkdownReportExporter` + `JsonReportExporter`)
- Formats the physical accuracy, die feasibility, hardware performance, and training KPIs into Markdown tables (with reference thresholds and an assessment per metric) and into a JSON record.
- Writes `evaluation_summary.md` and `evaluation_metrics.json` to `results/TrainingAnalysis/demo/`.
- Runs both exporters in sequence and returns all artifact paths, which are added to the final evaluation summary.

---

## Core Design Decisions

1. **Symmetric Batch Contract Validation:** Just like `TrainingEngine`, `EvaluationEngine.evaluate(...)` receives the `BatchLoader` directly, verifies `issubclass(batch_loader.BATCH_TYPE, model.EXPECTED_BATCH_TYPE)`, and delegates output field reconstruction to `batch_loader.reconstruct_predictions(...)`.
2. **Physical Units & Literature Alignment:** `StatisticalDenormalizer` restores predictions to millimeters before `PlasticityMetricsCalculator` computes displacement Rel-$L_2$, MAE, RMSE, Max Error, and the **joint 4-channel Rel-$L_2$** metric on deformed meshes (aligned with Geo-FNO / Transolver++ / PLT benchmarks).
3. **Physical Feasibility & Hardware Profiling:** `DiePenetrationValidator` checks non-penetration along the contact boundary; `HardwareProfiler` measures latency, throughput, VRAM, and speedup vs. reference FEM runtime; `CompositeReportExporter` persists `evaluation_metrics.json`, `evaluation_summary.md`, and contour/trajectory figures.

---

## Quick Instantiation

> **Runnable Script:** See [`scripts/evaluate_model.py`](../../../scripts/evaluate_model.py) (full catalog in [`scripts/README.md`](../../../scripts/README.md)).

```python
from src.evaluation import (
    EvaluationEngine, denormalizer, exporters, metrics, profiler, runner, training_history, validators
)

eval_engine = EvaluationEngine(
    runner=runner.BatchedInferenceRunner(),
    denormalizer=denormalizer.StatisticalDenormalizer(),
    metrics_calc=metrics.PlasticityMetricsCalculator(),
    validator=validators.DiePenetrationValidator(tolerance_mm=0.05),
    profiler=profiler.HardwareProfiler(warmup_runs=5, timing_runs=20),
    exporter=exporters.CompositeReportExporter(),
    training_analyzer=training_history.TrainingTelemetryAnalyzer(),
)
```

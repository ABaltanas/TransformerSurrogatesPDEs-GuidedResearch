# `EvaluationEngine` — Injectable Components Catalog

Quick reference for every strategy accepted by [`EvaluationEngine.__init__`](../../../src/evaluation/engine.py).  
For evaluation methodology and physical metric definitions, see [architecture.md](./architecture.md) and [error_metrics.md](./error_metrics.md).

```python
from src.evaluation import (
    EvaluationEngine,
    runner,
    denormalizer,
    metrics,
    validators,
    profiler,
    exporters,
    training_history,
)
```

---

## Available Implementations (Synced from `src/evaluation/`)

<!-- BEGIN AUTO-GENERATED COMPONENT CATALOG -->
<!-- Auto-generated from `src/` via `python scripts/generate_component_docs.py --write`. Do not edit manually. -->

| Role / Interface | Implementation | Submodule | Signature | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `InferenceRunner` | [`BatchedInferenceRunner`](../../../src/evaluation/runner.py) | `src.evaluation.runner` | `()` | Executes deterministic batch inference across an unobserved test partition. |
| `Denormalizer` | [`StatisticalDenormalizer`](../../../src/evaluation/denormalizer.py) | `src.evaluation.denormalizer` | `()` | Restores physical engineering units (millimeters) using training scaling moments. |
| `PhysicalMetricsCalculator` | [`PlasticityMetricsCalculator`](../../../src/evaluation/metrics.py) | `src.evaluation.metrics` | `(eps=1e-08, smart_eps=1e-05)` | Calculates quantitative scientific error metrics on physical displacement fields. |
| `FeasibilityValidator` | [`DiePenetrationValidator`](../../../src/evaluation/validators.py) | `src.evaluation.validators` | `(tolerance_mm=0.05)` | Verifies that predicted workpiece deformation does not penetrate the rigid upper die. |
| `BenchmarkProfiler` | [`HardwareProfiler`](../../../src/evaluation/profiler.py) | `src.evaluation.profiler` | `(warmup_runs=5, timing_runs=20, trajectory_steps=20)` | Profiles inference latency, GPU memory footprint, and numerical acceleration. |
| `ReportExporter` | [`CompositeReportExporter`](../../../src/evaluation/exporters.py) | `src.evaluation.exporters` | `()` | Combines Markdown and JSON exporters. |
| `ReportExporter` | [`JsonReportExporter`](../../../src/evaluation/exporters.py) | `src.evaluation.exporters` | `()` | Serializes evaluation results into machine-readable JSON for cross-study aggregation. |
| `ReportExporter` | [`MarkdownReportExporter`](../../../src/evaluation/exporters.py) | `src.evaluation.exporters` | `()` | Serializes evaluation results into a publication-ready Markdown report table. |
| `TrainingHistoryAnalyzer` | [`TrainingTelemetryAnalyzer`](../../../src/evaluation/training_history.py) | `src.evaluation.training_history` | `()` | Parses training telemetry, computes solid mechanics convergence KPIs, and exports artifacts. |

<!-- END AUTO-GENERATED COMPONENT CATALOG -->

---

## Copy-Paste Wiring Example

```python
from pathlib import Path
import torch
from src.evaluation import (
    EvaluationEngine,
    denormalizer,
    exporters,
    metrics,
    profiler,
    runner,
    training_history,
    validators,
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

report = eval_engine.evaluate(
    model=model_wrapper,
    checkpoint_path=Path("models/demo/best_model.pt"),
    batch_loader=batch_loader,
    stats_path=Path("data/processed/ds_plasticity_temporal/statistical_data.json"),
    output_dir=Path("results/TrainingAnalysis/demo"),
    device=torch.device("cuda"),
)
```

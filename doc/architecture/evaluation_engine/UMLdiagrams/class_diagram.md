# `EvaluationEngine` — UML Class Diagram

Back to [architecture.md](../architecture.md) | See [components.md](../components.md) for auto-synced signatures.

```mermaid
classDiagram
    direction TB

    EvaluationEngine *-- InferenceRunner
    EvaluationEngine *-- Denormalizer
    EvaluationEngine *-- PhysicalMetricsCalculator
    EvaluationEngine *-- FeasibilityValidator
    EvaluationEngine *-- BenchmarkProfiler
    EvaluationEngine *-- ReportExporter
    EvaluationEngine *-- "0..1" TrainingHistoryAnalyzer : "defaults to TrainingTelemetryAnalyzer"

    %% Reused from src.training (passed to evaluate(), not owned)
    EvaluationEngine ..> BatchLoader : "uses (test loader, reconstruction)"
    EvaluationEngine ..> ModelWrapper : "uses (contract check, checkpoint load)"
    EvaluationEngine ..> SurfVolBatch : "reads metadata / targets"
    InferenceRunner ..> BatchLoader : "reconstruct_predictions"
    InferenceRunner ..> ModelWrapper : "forward"
    BenchmarkProfiler ..> ModelWrapper : "forward"
    BatchLoader ..> SurfVolBatch : "produces"
    ModelWrapper ..> SurfVolBatch : "consumes"

    %% Strategy implementations
    InferenceRunner <|-- BatchedInferenceRunner
    Denormalizer <|-- StatisticalDenormalizer
    PhysicalMetricsCalculator <|-- PlasticityMetricsCalculator
    FeasibilityValidator <|-- DiePenetrationValidator
    BenchmarkProfiler <|-- HardwareProfiler
    ReportExporter <|-- MarkdownReportExporter
    ReportExporter <|-- JsonReportExporter
    ReportExporter <|-- CompositeReportExporter
    CompositeReportExporter *-- MarkdownReportExporter : "md_exporter (hard-wired)"
    CompositeReportExporter *-- JsonReportExporter : "json_exporter (hard-wired)"
    TrainingHistoryAnalyzer <|-- TrainingTelemetryAnalyzer
    TrainingTelemetryAnalyzer ..> JsonMetricsLogger : "reads training_metrics.jsonl"

    class EvaluationEngine {
        +InferenceRunner runner
        +Denormalizer denormalizer
        +PhysicalMetricsCalculator metrics_calc
        +FeasibilityValidator validator
        +BenchmarkProfiler profiler
        +ReportExporter exporter
        +TrainingHistoryAnalyzer training_analyzer
        +evaluate(model, checkpoint_path, batch_loader, stats_path, output_dir, device, test_npz_path, fem_reference_time_s, training_metrics_path) Dict~str, Any~
        -_extract_ground_truth(test_loader, test_npz_path) Tuple~Dict, ndarray, ndarray~
    }

    class InferenceRunner {
        <<Interface>>
        +predict(model, dataloader, device, batch_loader) Dict~str, ndarray~
    }

    class Denormalizer {
        <<Interface>>
        +denormalize(pred_norm, target_norm, stats) Tuple~Dict, Dict~
    }

    class PhysicalMetricsCalculator {
        <<Interface>>
        +compute_metrics(pred_phys, target_phys, initial_mesh) Dict~str, float~
    }

    class FeasibilityValidator {
        <<Interface>>
        +check_constraints(pred_coords, boundary_constraints) Dict~str, float~
    }

    class BenchmarkProfiler {
        <<Interface>>
        +profile_inference(model, sample_batch, device, fem_reference_time_s) Dict~str, float~
    }

    class ReportExporter {
        <<Interface>>
        +export(summary, output_dir) Dict~str, Path~
    }

    class TrainingHistoryAnalyzer {
        <<Interface>>
        +analyze_and_export(metrics_file, output_dir) Dict~str, Any~
    }

    class BatchLoader {
        <<abstract>>
        +type BATCH_TYPE$
        +get_test_loader() DataLoader
        +reconstruct_predictions(predictions, batch) Dict~str, Tensor~
    }

    class ModelWrapper {
        <<Interface>>
        +type EXPECTED_BATCH_TYPE$
        +forward(batch: Any)* Dict~str, Tensor~
        +get_torch_module()* Module
    }

    class SurfVolBatch {
        <<dataclass>>
        +Dict~str, Tensor~ targets
        +Dict~str, Tensor~ metadata
        +to(device: torch.device) SurfVolBatch
    }

    class JsonMetricsLogger {
        <<TelemetryLogger>>
        +Path log_file
    }
```

> [!NOTE]
> `BatchLoader`, `ModelWrapper`, `SurfVolBatch` and `JsonMetricsLogger` live in `src.training` and are not owned by `EvaluationEngine`: `BatchLoader` and `ModelWrapper` are passed to `evaluate(...)`, which runs the same `issubclass(BATCH_TYPE, EXPECTED_BATCH_TYPE)` check as `TrainingEngine`. Only the members used by evaluation are shown; see the [TrainingEngine class diagram](../../training_engine/UMLdiagrams/class_diagram.md) for the full definitions.

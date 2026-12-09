# `TrainingEngine` — UML Class Diagram

Back to [architecture.md](../architecture.md) | See [components.md](../components.md) for auto-synced signatures.

```mermaid
classDiagram
    direction TB

    TrainingEngine *-- BatchLoader
    TrainingEngine *-- ModelWrapper
    TrainingEngine *-- LossEngine
    TrainingEngine *-- Optimizer
    TrainingEngine *-- CheckpointHandler
    TrainingEngine *-- TelemetryLogger

    %% Factory + Bridge + Strategy (Optimizer subsystem)
    OptimizerFactory ..> OptimizerController : "Assembles"
    OptimizerFactory ..> AdamW : "Instantiates"
    OptimizerFactory ..> Lion : "Instantiates"
    Optimizer <|-- OptimizerController : Refined Abstraction
    Optimizer o-- TorchOptimizer : "Bridge (_optimizer)"
    TorchOptimizer <|-- AdamW
    TorchOptimizer <|-- Lion
    OptimizerController o-- LRScheduler : "Strategy"
    OptimizerController o-- KillSwitch : "Strategy"
    KillSwitch <|-- NaNOrDivergenceKillSwitch
    KillSwitch <|-- EarlyStoppingKillSwitch
    KillSwitch <|-- ConvergenceRateKillSwitch
    KillSwitch <|-- CompositeKillSwitch

    %% ModelWrapper & BatchLoader (SurfVolBatch contract)
    ModelWrapper <|-- SMARTModelWrapper
    ModelWrapper <|-- UPDEtModelWrapper
    BatchLoader <|-- SurfVolBatchLoader
    SurfVolBatchLoader <|-- DieDatasetSurfVolBatchLoader
    BatchLoader <|-- StandardBatchLoader
    SurfVolBatchLoader ..> SurfVolBatch : "produces"
    SMARTModelWrapper ..> SurfVolBatch : "consumes"
    UPDEtModelWrapper ..> SurfVolBatch : "consumes"

    %% LossEngine
    LossEngine <|-- RelativeL2LossEngine
    LossEngine <|-- MSELossEngine
    LossEngine <|-- CompositePhysicsLossEngine

    %% Checkpointing & Telemetry
    CheckpointHandler <|-- TorchCheckpointHandler
    TelemetryLogger <|-- CompositeTelemetryLogger
    TelemetryLogger <|-- CliProgressMonitor
    TelemetryLogger <|-- JsonMetricsLogger
    CompositeTelemetryLogger o-- "1..*" TelemetryLogger

    class TrainingEngine {
        +BatchLoader batch_loader
        +ModelWrapper model_wrapper
        +LossEngine loss_engine
        +Optimizer optimizer
        +CheckpointHandler checkpointer
        +TelemetryLogger logger
        +train(epochs: int, device: torch.device) Dict~str, Any~
    }

    class SurfVolBatch {
        <<dataclass>>
        +Tensor geo
        +Tensor surf_query_pos
        +Tensor vol_query_pos
        +Optional~Tensor~ params
        +Dict~str, Tensor~ targets
        +Dict~str, Tensor~ metadata
        +to(device: torch.device) SurfVolBatch
    }

    class ModelWrapper {
        <<Interface>>
        +type EXPECTED_BATCH_TYPE$
        +forward(batch: Any)* Dict~str, Tensor~
        +get_torch_module()* Module
    }

    class BatchLoader {
        <<abstract>>
        +type BATCH_TYPE$
        +get_train_loader() DataLoader
        +get_val_loader() DataLoader
        +get_test_loader() DataLoader
        +reconstruct_predictions(predictions, batch) Dict~str, Tensor~
    }

    class LossEngine {
        <<Interface>>
        +compute(predictions, targets, batch) Tuple~Tensor, Dict~
    }

    class Optimizer {
        <<Abstraction>>
        #TorchOptimizer _optimizer
        +zero_grad() void
        +step(loss, max_grad_norm)* float
        +epoch_step(metric)* float
        +get_learning_rate() float
    }

    class CheckpointHandler {
        <<Interface>>
        +save(epoch, model, metrics, is_best) Path
        +load_best(model) Dict~str, Any~
    }

    class TelemetryLogger {
        <<Interface>>
        +start_epoch(epoch, total_epochs, total_batches) void
        +update_batch(batch_idx, loss_val, lr) void
        +end_epoch(epoch, total_epochs, train_metrics, val_metrics, lr) void
        +close() void
    }
```

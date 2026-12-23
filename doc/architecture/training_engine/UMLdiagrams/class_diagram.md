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
    TrainingEngine o-- "0..1" RollbackWeightSafeguard : "Optional Opt-In DI"

    %% Factory + Bridge + Strategy (Optimizer subsystem)
    OptimizerFactory ..> OptimizerController : "Assembles"
    OptimizerFactory ..> AdamW : "Instantiates"
    OptimizerFactory ..> Lion : "Instantiates"
    OptimizerFactory ..> DynamicLRScheduler : "Instantiates"
    Optimizer <|-- OptimizerController : Refined Abstraction
    Optimizer o-- TorchOptimizer : "Bridge (_optimizer)"
    TorchOptimizer <|-- AdamW
    TorchOptimizer <|-- Lion
    OptimizerController o-- LRScheduler : "Strategy"
    LRScheduler <|-- LinearLR
    LRScheduler <|-- CosineAnnealingLR
    LRScheduler <|-- ReduceLROnPlateau
    LRScheduler <|-- SequentialLR
    OptimizerController o-- DynamicLRScheduler : "Strategy"
    OptimizerController o-- KillSwitch : "Strategy"
    DynamicLRScheduler *-- LRReductionTrigger : "Strategy"
    DynamicLRScheduler o-- "0..1" LinearLR : "Optional Warmup"
    DynamicLRScheduler --> TorchOptimizer : "Updates LR"
    LRReductionTrigger <|-- PowerLawGainTrigger
    LRReductionTrigger <|-- PlateauMetricTrigger
    LRReductionTrigger <|-- OLSConvergenceTrigger
    LRReductionTrigger <|-- CompositeLRReductionTrigger
    CompositeLRReductionTrigger o-- "1..*" LRReductionTrigger : "AND / OR"
    KillSwitch <|-- NaNOrDivergenceKillSwitch
    KillSwitch <|-- EarlyStoppingKillSwitch
    KillSwitch <|-- ConvergenceRateKillSwitch
    KillSwitch <|-- MinLRKillSwitch
    KillSwitch <|-- CompositeKillSwitch

    %% Anti-Explosion Rollback Safeguard (Opt-In Strategy + Composite)
    RollbackWeightSafeguard *-- SafeguardPolicy : "Strategy"
    RollbackWeightSafeguard ..> CheckpointHandler : "Restores best/latest"
    RollbackWeightSafeguard ..> OptimizerController : "Restores momentum + halves LR"
    SafeguardPolicy <|-- NumericalDivergencePolicy
    SafeguardPolicy <|-- ValSpikeSafeguardPolicy
    SafeguardPolicy <|-- TrainSpikeSafeguardPolicy
    SafeguardPolicy <|-- CompositeSafeguardPolicy
    CompositeSafeguardPolicy o-- "1..*" SafeguardPolicy : "AND / OR"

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
        +Optional~RollbackWeightSafeguard~ safeguard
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

    class LRReductionTrigger {
        <<Strategy Interface>>
        +evaluate(val_loss, train_loss)* bool
        +reset_shelf()* void
        +state_dict() Dict~str, Any~
        +load_state_dict(state) void
    }

    class SafeguardPolicy {
        <<Strategy Interface>>
        +check_step(loss_val, grad_norm) Optional~str~
        +check_epoch(val_loss, train_loss, best_val_loss, epoch)* Optional~str~
        +reset_after_rollback()* void
        +state_dict() Dict~str, Any~
        +load_state_dict(state) void
    }

    class DynamicLRScheduler {
        +TorchOptimizer optimizer
        +LRReductionTrigger trigger
        +Optional~LinearLR~ warmup_scheduler
        +int warmup_epochs
        +float start_factor
        +float factor
        +float min_lr
        +int cooldown
        +step(val_loss, train_loss) bool
        +force_reduce_lr(factor, reason) float
        +reset_shelf() void
        +state_dict() Dict~str, Any~
        +load_state_dict(state_dict) void
    }

    class RollbackWeightSafeguard {
        +SafeguardPolicy policy
        +float lr_decay_factor
        +float min_lr
        +int max_rollbacks
        +str restore_source
        +bool restore_optimizer_state
        +int rollback_count
        +check_step(loss_val, grad_norm) Optional~str~
        +check_epoch(val_loss, train_loss, best_val_loss, epoch) Optional~str~
        +execute_rollback(model, optimizer_controller, checkpointer, device, epoch, reason) Dict~str, Any~
        +state_dict() Dict~str, Any~
        +load_state_dict(state) void
    }
```

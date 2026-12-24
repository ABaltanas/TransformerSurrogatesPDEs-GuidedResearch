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

    %% Factory + Bridge + Orthogonal Strategy (Optimizer subsystem)
    OptimizerFactory ..> OptimizerController : "Assembles"
    OptimizerFactory ..> AdamW : "Instantiates"
    OptimizerFactory ..> Lion : "Instantiates"
    OptimizerFactory ..> SequentialLRScheduler : "Chains Stages"
    OptimizerFactory ..> LRSchedulerStage : "Instantiates"
    OptimizerFactory ..> Budget : "Creates or Scales"
    OptimizerFactory ..> LRPolicy : "Creates"
    Optimizer <|-- OptimizerController : Refined Abstraction
    Optimizer o-- TorchOptimizer : "Bridge (_optimizer)"
    TorchOptimizer <|-- AdamW
    TorchOptimizer <|-- Lion
    OptimizerController o-- "0..1" SequentialLRScheduler : "Unified Schedule"
    SequentialLRScheduler o-- "1..*" LRSchedulerStage : "Ordered Stages"
    LRSchedulerStage *-- "1" LRPolicy : "Curve / Rule"
    LRSchedulerStage *-- "1" Budget : "Stage Duration"
    LRSchedulerStage --> TorchOptimizer : "Updates LR"
    LRPolicy <|-- StaticLRPolicy
    LRPolicy <|-- DynamicLRPolicy
    StaticLRPolicy <|-- LinearLRPolicy
    StaticLRPolicy <|-- CosineAnnealingPolicy
    StaticLRPolicy <|-- ConstantLRPolicy
    DynamicLRPolicy *-- "1" LRReductionTrigger : "Strategy"
    LRReductionTrigger <|-- PowerLawGainTrigger
    LRReductionTrigger <|-- PlateauMetricTrigger
    LRReductionTrigger <|-- OLSConvergenceTrigger
    LRReductionTrigger <|-- CompositeLRReductionTrigger
    CompositeLRReductionTrigger o-- "1..*" LRReductionTrigger : "AND / OR"
    Budget <|-- EpochBudget
    Budget <|-- StepBudget
    Budget <|-- WallClockBudget
    Budget <|-- FLOPsBudget
    Budget <|-- IndefiniteBudget
    OptimizerController o-- "0..1" KillSwitch : "Strategy"
    KillSwitch <|-- NaNOrDivergenceKillSwitch
    KillSwitch <|-- EarlyStoppingKillSwitch
    KillSwitch <|-- ConvergenceRateKillSwitch
    KillSwitch <|-- MinLRKillSwitch
    KillSwitch <|-- WallClockKillSwitch
    KillSwitch <|-- FLOPsKillSwitch
    KillSwitch <|-- CompositeKillSwitch
    CompositeKillSwitch o-- "1..*" KillSwitch : "Aggregates"
    WallClockKillSwitch *-- "1" WallClockBudget : "Internal Tracker"
    FLOPsKillSwitch *-- "1" FLOPsBudget : "Internal Tracker"

    %% Anti-Explosion Rollback Safeguard (Opt-In Strategy + Composite)
    RollbackWeightSafeguard *-- SafeguardPolicy : "Strategy"
    RollbackWeightSafeguard ..> CheckpointHandler : "Restores best/latest"
    RollbackWeightSafeguard ..> OptimizerController : "Restores momentum + halves LR"
    SafeguardPolicy <|-- NumericalDivergencePolicy
    SafeguardPolicy <|-- ValSpikeSafeguardPolicy
    SafeguardPolicy <|-- TrainSpikeSafeguardPolicy
    SafeguardPolicy <|-- CompositeSafeguardPolicy
    CompositeSafeguardPolicy o-- "1..*" SafeguardPolicy : "AND / OR"

    %% ModelWrapper & BatchLoader (SurfVolBatch & PointSetBatch contracts)
    ModelWrapper <|-- SMARTModelWrapper
    ModelWrapper <|-- UPDEtModelWrapper
    ModelWrapper <|-- PLTModelWrapper
    BatchLoader <|-- SurfVolBatchLoader
    SurfVolBatchLoader <|-- DieDatasetSurfVolBatchLoader
    BatchLoader <|-- DieDatasetPointSetBatchLoader
    BatchLoader <|-- StandardBatchLoader
    SurfVolBatchLoader ..> SurfVolBatch : "produces"
    SMARTModelWrapper ..> SurfVolBatch : "consumes"
    UPDEtModelWrapper ..> SurfVolBatch : "consumes"
    DieDatasetPointSetBatchLoader ..> PointSetBatch : "produces"
    PLTModelWrapper ..> PointSetBatch : "consumes"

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
        +bool sync_cuda_timing
        +float flops_per_step
        +float elapsed_train_seconds
        +float cumulative_flops
        +train(epochs: int, device: torch.device) Dict~str, Any~
        +get_compute_telemetry() Dict~str, float~
        +load_compute_telemetry(checkpoint: Dict~str, Any~) void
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

    class PointSetBatch {
        <<dataclass>>
        +Tensor source_coords
        +Tensor query_coords
        +Optional~Tensor~ source_values
        +Optional~Tensor~ source_weights
        +Optional~Tensor~ condition
        +Optional~Tensor~ source_neighbor_indices
        +Optional~Tensor~ query_indices
        +Dict~str, Tensor~ targets
        +Dict~str, Tensor~ metadata
        +to(device: torch.device) PointSetBatch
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
        +end_epoch(epoch, total_epochs, train_metrics, val_metrics, lr, elapsed_train_seconds=0.0, cumulative_flops=0.0) void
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

    class SequentialLRScheduler {
        +List~LRSchedulerStage~ stages
        +int active_stage_idx
        +record_step(train_seconds, flops) void
        +step_batch() void
        +step_epoch(val_loss, train_loss) void
        +on_lr_override(old_lr, new_lr, reset_shelf) void
        +is_finished() bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state_dict) void
    }

    class LRSchedulerStage {
        +TorchOptimizer optimizer
        +LRPolicy policy
        +Budget budget
        +List~float~ base_lrs
        +bool started
        +record_step(train_seconds, flops) void
        +step_batch() void
        +step_epoch(val_loss, train_loss) void
        +on_lr_override(old_lr, new_lr, reset_shelf) void
        +is_finished() bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state_dict) void
    }

    class LRPolicy {
        <<Strategy Interface>>
        +requires_finite_budget()* bool
        +on_activate(base_lrs, progress) Optional~List~float~~
        +on_step(base_lrs, current_lrs, progress) Optional~List~float~~
        +on_epoch(base_lrs, current_lrs, progress, val_loss, train_loss) Optional~List~float~~
        +on_lr_override(old_lr, new_lr, base_lrs, reset_shelf) List~float~
        +state_dict() Dict~str, Any~
        +load_state_dict(state) void
    }

    class Budget {
        <<Strategy Interface>>
        +is_finite()* bool
        +is_step_granular()* bool
        +progress()* float
        +is_exhausted()* bool
        +record_step(train_seconds, flops) void
        +record_epoch() void
        +scaled(ratio)* Budget
        +state_dict() Dict~str, Any~
        +load_state_dict(state) void
    }

    class DynamicLRPolicy {
        +LRReductionTrigger trigger
        +float factor
        +float min_lr
        +int cooldown
        +int num_reductions
        +int cooldown_remaining
        +on_epoch(base_lrs, current_lrs, progress, val_loss, train_loss) Optional~List~float~~
        +force_reduce_lr(current_lrs, factor, reason) List~float~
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

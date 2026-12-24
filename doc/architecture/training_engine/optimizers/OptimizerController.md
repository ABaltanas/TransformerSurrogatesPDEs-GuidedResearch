# Optimization Subsystem: `OptimizerController`, `OptimizerFactory`, Staged Schedulers & `KillSwitch`

Back to [architecture.md](../architecture.md) | See [components.md](../components.md) for auto-synced signatures.

Implementation: [`src/training/optimizers.py`](../../../../src/training/optimizers.py), [`src/training/schedulers.py`](../../../../src/training/schedulers.py), [`src/training/budgets.py`](../../../../src/training/budgets.py), and [`src/training/safeguards.py`](../../../../src/training/safeguards.py).

---

## 1. Architecture: Factory + Bridge + Orthogonal Strategy (`LRPolicy` × `Budget`)

The optimization subsystem separates high-level training orchestration from tensor update math (**Bridge**), decouples scheduling into two orthogonal axes (**`LRPolicy`** = *what curve/rule*, **`Budget`** = *how long*), plugs in stopping policies (**`KillSwitch`**), and centralizes instantiation (**Factory**):

```mermaid
classDiagram
    direction TB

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

    OptimizerController o-- "0..1" KillSwitch : "Stopping Strategy"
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

    RollbackWeightSafeguard *-- SafeguardPolicy : "Strategy"
    RollbackWeightSafeguard ..> OptimizerController : "restore_optimizer_only + apply_lr_override"
    SafeguardPolicy <|-- NumericalDivergencePolicy
    SafeguardPolicy <|-- ValSpikeSafeguardPolicy
    SafeguardPolicy <|-- TrainSpikeSafeguardPolicy
    SafeguardPolicy <|-- CompositeSafeguardPolicy
    CompositeSafeguardPolicy o-- "1..*" SafeguardPolicy : "AND / OR"

    class Optimizer {
        <<Abstraction>>
        #TorchOptimizer _optimizer
        +zero_grad() void
        +get_learning_rate() float
        +step(loss, max_grad_norm)* float
        +epoch_step(metric)* float
    }

    class OptimizerController {
        <<Refined Abstraction>>
        +Optional~SequentialLRScheduler~ scheduler
        +Optional~KillSwitch~ kill_switch
        +Optional~GradScaler~ scaler
        +step(loss, max_grad_norm) float
        +record_step_budget(train_seconds, flops) void
        +epoch_step(metric, train_metric) float
        +restore_optimizer_only(checkpoint, device) void
        +apply_lr_override(new_lr, reset_scheduler_shelf) float
        +get_state_dict() Dict~str, Any~
        +load_state(checkpoint, device, step_scheduler_to_epoch) void
    }

    class OptimizerFactory {
        <<Factory>>
        +create_adamw(...) OptimizerController$
        +create_lion(...) OptimizerController$
        +create(optimizer_type, ...) OptimizerController$
    }

    class KillSwitch {
        <<Strategy Interface>>
        +check_step(loss_val, grad_norm) bool
        +check_epoch(metric_val) bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state) void
    }
```

---

## 2. Configuration Matrix

| Feature | Option | Activated Class | Behavior |
| :--- | :--- | :--- | :--- |
| **Optimizer** | `"adamw"` | `torch.optim.AdamW` | Decoupled weight-decay Adam baseline. |
| | `"lion"` | `Lion` | EvoLved Sign Momentum (Chen et al., 2023); lower memory footprint, strong convergence on PDE transformers. |
| **Scheduler** (`SequentialLRScheduler`) | `None` / `"none"` | `None` | Constant learning rate without scheduler stage. |
| | `"constant"` | `ConstantLRPolicy` + `total_budget` or `IndefiniteBudget` | Keeps learning rate constant across the stage. |
| | `"cosine"` | `CosineAnnealingPolicy` + `EpochBudget` / `WallClockBudget` / `FLOPsBudget` | Smooth cosine decay toward `min_lr`, decoupled from `torch.optim.lr_scheduler`. |
| | `"warmup_cosine"` | `LinearLRPolicy(0.1, 1.0)` + `CosineAnnealingPolicy(min_lr)` | Linear warmup followed by cosine decay over epochs, wall-clock time, or FLOPs. |
| | `"plateau"` | `DynamicLRPolicy(PlateauMetricTrigger)` + `IndefiniteBudget` | Halves LR when validation loss stalls (replaces PyTorch `ReduceLROnPlateau`). |
| | `"warmup_dynamic"` / `"dynamic"` | Optional `LinearLRPolicy(0.1, 1.0)` + `DynamicLRPolicy` + `IndefiniteBudget` | Optional linear warmup (any finite `Budget`) followed by composable `LRReductionTrigger` evaluation (`PowerLawGainTrigger`, `PlateauMetricTrigger`, `OLSConvergenceTrigger`, or nested `CompositeLRReductionTrigger` with eager `AND`/`OR`). |
| **Budget** | `EpochBudget` | Epoch-granular | Tracks discrete `elapsed_epochs / max_epochs`. |
| | `StepBudget` | Step-granular | Tracks discrete `elapsed_steps / max_steps`. |
| | `WallClockBudget` | Step-granular | Tracks pure accumulated training seconds. |
| | `FLOPsBudget` | Step-granular | Tracks cumulative FLOPs using measured step FLOPs or fallback `flops_per_step`. |
| | `IndefiniteBudget` | Null Object | Unbounded terminal stage paired with `DynamicLRPolicy` or `ConstantLRPolicy`. |
| **KillSwitch** | `NaNOrDivergenceKillSwitch` | Step guard | Raises `RuntimeError` immediately on NaN/Inf or loss $> \text{max\_loss}$. |
| | `EarlyStoppingKillSwitch` | Epoch guard | Raises `StopIteration` when validation loss fails to improve by `min_delta` for `patience` epochs (after `min_epochs`). |
| | `ConvergenceRateKillSwitch` | Epoch guard | Fits OLS slope to $\ln(\text{val\_loss})$ over rolling window `W`; raises `StopIteration` when fractional decay stays below `min_rate` for `patience` epochs. |
| | `MinLRKillSwitch` | Epoch guard | Raises `StopIteration` once active LR drops strictly below `min_lr`; when paired with `DynamicLRPolicy` via `OptimizerFactory`, disables the scheduler floor clamp automatically. |
| | `WallClockKillSwitch` | Epoch guard (reuses `WallClockBudget`) | Accumulates pure training seconds via `record_step(...)` and raises `StopIteration` at the next epoch boundary once `max_train_seconds` is reached. |
| | `FLOPsKillSwitch` | Epoch guard (reuses `FLOPsBudget`) | Accumulates FLOPs via `record_step(...)` and raises `StopIteration` at the next epoch boundary once `max_flops` is reached. |
| | `CompositeKillSwitch` | Combinator | Runs multiple guards sequentially and forwards `bind_lr_getter()`, `record_step()`, `state_dict()`, and `load_state_dict()`. |
| **Safeguard (Opt-In)** | `RollbackWeightSafeguard` | Recovery coordinator | Optional DI component on `TrainingEngine(..., safeguard=...)`. Evaluates composable `SafeguardPolicy` mid-epoch and pre-scheduler; restores `best_model.pt`/`latest.pt` weights + optimizer momentum, overrides LR via `scheduler.on_lr_override(...)`, and resets the active shelf. |

> **Mutual Exclusivity:** At CLI and sweep entry points (`scripts/training/runners/cli_helpers.py`), `EarlyStoppingKillSwitch` and `ConvergenceRateKillSwitch` are mutually exclusive, and `--wall-clock-hours` (`WallClockKillSwitch`) and `--max-flops` (`FLOPsKillSwitch`, requiring `--flops-per-step > 0`) are mutually exclusive. Both budget guards compose freely with `--stop-below-min-lr` and epoch-based early stopping, while `--flops-per-step` can also accompany `--wall-clock-hours` so `TrainingEngine` records both `elapsed_train_seconds` and `cumulative_flops` in parallel in `training_metrics.jsonl` and checkpoints (restored on `--resume`). Companion CLI/YAML flags `--warmup-budget-ratio` (mutually exclusive with `--warmup-epochs`) and `--sync-cuda-timing` configure scaled budget warmups and synchronized CUDA step timing without altering existing epoch-based defaults.

### Policy × Budget Compatibility Matrix

`LRSchedulerStage.__init__` validates policy/budget compatibility fail-fast:

| `LRPolicy` | Finite `Budget` (`Epoch`, `Step`, `WallClock`, `FLOPs`) | `IndefiniteBudget` |
| :--- | :---: | :---: |
| `LinearLRPolicy` | Valid | `ValueError` |
| `CosineAnnealingPolicy` | Valid | `ValueError` |
| `ConstantLRPolicy` | Valid | Valid |
| `DynamicLRPolicy` | Valid | Valid |

### Stage Handoff & Rollback Semantics

- **Lazy `base_lrs` capture:** Each `LRSchedulerStage` records `base_lrs` from `optimizer.param_groups` on first activation rather than construction. If a rollback safeguard lowers the peak LR during warmup (via `apply_lr_override`), the subsequent stage inherits the reduced ceiling automatically.
- **Independent scaled budgets:** Calling `budget.scaled(ratio)` (used by `OptimizerFactory` when `warmup_budget_ratio` is supplied) returns a fresh zero-elapsed instance, preventing shared mutable state between warmup stages and `WallClockKillSwitch` / `FLOPsKillSwitch`.
- **Epoch-boundary stopping:** `WallClockKillSwitch` and `FLOPsKillSwitch` accumulate pure compute telemetry per step via `record_step(...)` and check exhaustion in `check_epoch(...)`, ensuring final validation and atomic checkpointing complete cleanly.

---

## 3. Usage Examples

### Factory Shortcut (`OptimizerFactory.create_lion`)

```python
from src.training import optimizers, schedulers

# 10-hour global wall-clock budget with automatic 10% (1-hour) linear warmup
kill_switch = optimizers.CompositeKillSwitch([
    optimizers.NaNOrDivergenceKillSwitch(max_loss=1e6, max_grad_norm=1e6),
    optimizers.WallClockKillSwitch(max_train_seconds=10 * 3600.0),
    optimizers.MinLRKillSwitch(min_lr=1e-6),
])

controller = optimizers.OptimizerFactory.create_lion(
    model_parameters=model.parameters(),
    lr=1e-4,
    weight_decay=1e-4,
    min_lr=1e-6,
    scheduler_type="warmup_dynamic",
    warmup_budget_ratio=0.10,
    dynamic_trigger=schedulers.PowerLawGainTrigger(),
    lr_decay_factor=0.5,
    kill_switch=kill_switch,
)
```

### Explicit Orthogonal Composition (`SequentialLRScheduler`)

```python
from src.training import budgets, optimizers, schedulers

params = list(model.parameters())
torch_opt = optimizers.Lion(params, lr=1e-4, weight_decay=1e-4)

scheduler = schedulers.SequentialLRScheduler(
    stages=[
        schedulers.LRSchedulerStage(
            optimizer=torch_opt,
            policy=schedulers.LinearLRPolicy(start_factor=0.1, end_factor=1.0),
            budget=budgets.WallClockBudget(max_train_seconds=3600.0),
        ),
        schedulers.LRSchedulerStage(
            optimizer=torch_opt,
            policy=schedulers.DynamicLRPolicy(
                trigger=schedulers.PowerLawGainTrigger(),
                factor=0.5,
                min_lr=0.0,  # Unclamped so MinLRKillSwitch triggers stop
            ),
            budget=budgets.IndefiniteBudget(),
        ),
    ]
)

controller = optimizers.OptimizerController(
    optimizer=torch_opt,
    scheduler=scheduler,
    kill_switch=kill_switch,
    parameters=params,
)
```

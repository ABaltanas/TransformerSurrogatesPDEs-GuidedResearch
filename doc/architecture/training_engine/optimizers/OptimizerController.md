# Optimization Subsystem: `OptimizerController`, `OptimizerFactory` & `KillSwitch`

Back to [architecture.md](../architecture.md) | See [components.md](../components.md) for auto-synced signatures.

Implementation: [`src/training/optimizers.py`](../../../../src/training/optimizers.py).

---

## 1. Architecture: Factory + Bridge + Strategy

The optimization subsystem separates high-level training orchestration from tensor update math (**Bridge**), plugs in scheduling and stopping policies (**Strategy**), and centralizes instantiation (**Factory**):

```mermaid
classDiagram
    direction TB

    OptimizerFactory ..> OptimizerController : "Assembles"
    OptimizerFactory ..> AdamW : "Instantiates"
    OptimizerFactory ..> Lion : "Instantiates"

    Optimizer <|-- OptimizerController : Refined Abstraction
    Optimizer o-- TorchOptimizer : "Bridge (_optimizer)"
    TorchOptimizer <|-- AdamW
    TorchOptimizer <|-- Lion

    OptimizerController o-- LRScheduler : "Strategy (LR Schedule)"
    OptimizerController o-- KillSwitch : "Strategy (Health & Safety)"

    LRScheduler <|-- SequentialLR
    KillSwitch <|-- NaNOrDivergenceKillSwitch
    KillSwitch <|-- EarlyStoppingKillSwitch
    KillSwitch <|-- ConvergenceRateKillSwitch
    KillSwitch <|-- CompositeKillSwitch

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
        -Optional~LRScheduler~ scheduler
        -Optional~KillSwitch~ kill_switch
        -Optional~GradScaler~ scaler
        +step(loss, max_grad_norm) float
        +epoch_step(metric) float
        +get_state_dict() Dict~str, Any~
        +load_state(checkpoint, device) void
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
| **Scheduler** | `None` / `"none"` | `None` | Constant learning rate. |
| | `"cosine"` | `CosineAnnealingLR` | Smooth cosine decay toward `min_lr`. |
| | `"warmup_cosine"` | `SequentialLR` | 10% linear warmup followed by 90% cosine annealing. |
| | `"plateau"` | `ReduceLROnPlateau` | Halves LR when validation loss stalls. |
| **KillSwitch** | `NaNOrDivergenceKillSwitch` | Step guard | Raises `RuntimeError` immediately on NaN/Inf or loss $> \text{max\_loss}$. |
| | `EarlyStoppingKillSwitch` | Epoch guard | Raises `StopIteration` when validation loss fails to improve by `min_delta` for `patience` epochs (after `min_epochs`). |
| | `ConvergenceRateKillSwitch` | Epoch guard | Fits OLS slope to $\ln(\text{val\_loss})$ over rolling window `W`; raises `StopIteration` when fractional decay stays below `min_rate` for `patience` epochs. Persists rolling window in checkpoints (`--resume`). |
| | `CompositeKillSwitch` | Combinator | Runs multiple guards sequentially (e.g. NaN check + convergence stopping) and delegates `state_dict()` / `load_state_dict()`. |

> **Mutual Exclusivity:** At CLI and sweep entry points, `EarlyStoppingKillSwitch` and `ConvergenceRateKillSwitch` are mutually exclusive so stopping semantics remain unambiguous.

---

## 3. Usage Example

```python
from src.training import optimizers

kill_switch = optimizers.CompositeKillSwitch([
    optimizers.NaNOrDivergenceKillSwitch(max_loss=1e6, max_grad_norm=1e6),
    optimizers.ConvergenceRateKillSwitch(
        window_size=12, min_rate=0.002, patience=3, min_epochs=35
    ),
])

controller = optimizers.OptimizerFactory.create(
    optimizer_type="lion",
    model_parameters=model.parameters(),
    lr=1e-4,
    min_lr=1e-6,
    weight_decay=1e-4,
    scheduler_type="warmup_cosine",
    epochs=300,
    kill_switch=kill_switch,
)
```

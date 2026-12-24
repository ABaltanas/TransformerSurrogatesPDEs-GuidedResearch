# System Architecture & Component Catalogs

The codebase is structured into three decoupled, strategy-driven orchestrators built around **Dependency Injection (DI)** and **Dependency Inversion (DIP)** (see the [End-to-End Framework Overview Diagram](./overview_diagram.md) for how the three pipelines connect):

| Subsystem | Orchestrator | Architecture Spec | Injectable Components Catalog |
| :--- | :--- | :--- | :--- |
| **Data Preprocessing** | [`DatasetEngine`](../../src/data/engine.py) | [data_engine/architecture.md](./data_engine/architecture.md) | [data_engine/components.md](./data_engine/components.md) |
| **Surrogate Training** | [`TrainingEngine`](../../src/training/engine.py) | [training_engine/architecture.md](./training_engine/architecture.md) | [training_engine/components.md](./training_engine/components.md) |
| **Physical Evaluation** | [`EvaluationEngine`](../../src/evaluation/engine.py) | [evaluation_engine/architecture.md](./evaluation_engine/architecture.md) | [evaluation_engine/components.md](./evaluation_engine/components.md) |

---

## Discovering Injectable Components in Your IDE

Each subsystem exposes **role-grouped submodules** alongside flat exports so your IDE autocomplete acts as a live catalog of concrete implementations for every constructor argument:

```python
# Data preprocessing components by role
from src.data import DatasetEngine, importers, setups, modelers, splitter, normalizer, exporters

# Training components by role
from src.training import (
    TrainingEngine,
    wrappers,       # SMARTModelWrapper, UPDEtModelWrapper
    batch_loaders,  # DieDatasetSurfVolBatchLoader, StandardBatchLoader
    losses,         # RelativeL2LossEngine, MSELossEngine, CompositePhysicsLossEngine
    optimizers,     # OptimizerFactory, OptimizerController, Lion, *KillSwitch
    budgets,        # EpochBudget, StepBudget, WallClockBudget, FLOPsBudget, IndefiniteBudget
    schedulers,     # SequentialLRScheduler, LRSchedulerStage, *LRPolicy, *Trigger
    safeguards,     # RollbackWeightSafeguard, *SafeguardPolicy
    checkpoints,    # TorchCheckpointHandler
    loggers,        # CliProgressMonitor, JsonMetricsLogger, CompositeTelemetryLogger
)

# Evaluation components by role
from src.evaluation import (
    EvaluationEngine,
    runner, denormalizer, metrics, validators, profiler, exporters, training_history,
)
```

Hovering over any engine constructor (`DatasetEngine(...)`, `TrainingEngine(...)`, `EvaluationEngine(...)`) also lists its built-in concrete implementations directly in the docstring.

For runnable CLI entry points, YAML sweep runners, and minimal walkthroughs, see [`scripts/README.md`](../../scripts/README.md).

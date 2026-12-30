# `TrainingEngine` — Injectable Components Catalog

Quick reference for every strategy accepted by [`TrainingEngine.__init__`](../../../src/training/engine.py).  
For architectural overview and UML diagrams, see [architecture.md](./architecture.md).  
For subsystem deep-dives, see [model_wrappers/](./model_wrappers/SMARTModelWrapper.md) ([UPDEtModelWrapper.md](./model_wrappers/UPDEtModelWrapper.md), [PLTModelWrapper.md](./model_wrappers/PLTModelWrapper.md)), [SurfVolBatchLoader.md](./batch_loaders/SurfVolBatchLoader.md), and [OptimizerController.md](./optimizers/OptimizerController.md).

```python
from src.training import (
    TrainingEngine,
    wrappers,
    batch_loaders,
    losses,
    optimizers,
    budgets,
    schedulers,
    safeguards,
    checkpoints,
    loggers,
)
```

---

## Available Implementations (Synced from `src/training/`)

<!-- BEGIN AUTO-GENERATED COMPONENT CATALOG -->
<!-- Auto-generated from `src/` via `python scripts/generate_component_docs.py --write`. Do not edit manually. -->

| Role / Interface | Implementation | Submodule | Signature | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `ModelWrapper` | [`PLTModelWrapper`](../../../src/training/wrappers/plt_wrapper.py) | `src.training.wrappers` | `(config=None, model_cls=None)` | Dataset-agnostic wrapper encapsulating the Point-Set Local Transformer (PLT). |
| `ModelWrapper` | [`SMARTModelWrapper`](../../../src/training/wrappers/smart_wrapper.py) | `src.training.wrappers` | `(config=None)` | Dataset-agnostic wrapper encapsulating the SMART surrogate architecture. |
| `ModelWrapper` | [`UPDEtModelWrapper`](../../../src/training/wrappers/updet_wrapper.py) | `src.training.wrappers` | `(config=None, model_cls=None)` | Dataset-agnostic wrapper encapsulating uPDEt-KNN (PointCloudModel). |
| `BatchLoader` | [`DieDatasetPointSetBatchLoader`](../../../src/training/batch_loaders.py) | `src.training.batch_loaders` | `(train_samples=None, val_samples=None, test_samples=None, batch_size=32, stats=None, coord_normalization='unit_grid', min_pos=None, max_pos=None, radius=0.075, max_neighbors=48, train_query_points=None, query_seed=0, num_workers=0, pin_memory=False, drop_last=False)` | Concrete ``BatchLoader`` producing ``PointSetBatch`` contracts for 2D forging. |
| `BatchLoader` | [`DieDatasetSurfVolBatchLoader`](../../../src/training/batch_loaders.py) | `src.training.batch_loaders` | `(train_samples=None, val_samples=None, test_samples=None, batch_size=32, stats=None, min_pos=None, max_pos=None, surface_channels=2, surface_y_index=0, num_workers=0, pin_memory=False, drop_last=False)` | Concrete ``SurfVolBatchLoader`` for the 2D elastoplastic die-forging dataset. |
| `BatchLoader` | [`StandardBatchLoader`](../../../src/training/batch_loaders.py) | `src.training.batch_loaders` | `(train_samples=None, val_samples=None, test_samples=None, batch_size=32, stats=None, num_workers=0, pin_memory=False, drop_last=False)` | BatchLoader for grid-based neural operators (e.g., FNO, UNet). |
| `LossEngine` | [`CompositePhysicsLossEngine`](../../../src/training/losses.py) | `src.training.losses` | `(lambda_contact=0.1, eps=1e-07)` | Combines relative L2 empirical loss with physical boundary contact penalties. |
| `LossEngine` | [`MSELossEngine`](../../../src/training/losses.py) | `src.training.losses` | `()` | Calculates standard Mean Squared Error (MSE) loss across target fields. |
| `LossEngine` | [`PLTPerSampleRelL2LossEngine`](../../../src/training/losses.py) | `src.training.losses` | `(eps=1e-08)` | Computes PLT's native per-sample relative Frobenius L2 loss. |
| `LossEngine` | [`RelativeL2LossEngine`](../../../src/training/losses.py) | `src.training.losses` | `(eps=1e-07)` | Calculates relative Frobenius L2 loss across predicted physical fields. |
| `LossEngine` | [`SMARTCombinedRelL2LossEngine`](../../../src/training/losses.py) | `src.training.losses` | `(eps=1e-05)` | Computes SMART's native channel-wise combined relative L2 loss. |
| `LossEngine` | [`UPDEtChannelRelL2LossEngine`](../../../src/training/losses.py) | `src.training.losses` | `(eps=1e-08)` | Computes uPDEt's native channel-averaged relative L2 loss. |
| `Optimizer` | [`LRSchedulerStage`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(optimizer, policy, budget)` | Single scheduling phase pairing one ``LRPolicy`` with one ``Budget``. |
| `Optimizer` | [`Lion`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(params, lr=0.0001, betas=(0.9, 0.99), weight_decay=0.0)` | Lion Optimizer (EvoLved Sign Momentum). |
| `Optimizer` | [`OptimizerController`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(optimizer, scheduler=None, kill_switch=None, parameters=None, use_amp=False, scaler=None)` | Bridge Abstraction managing parameter updates, schedules, and health strategies. |
| `Optimizer` | [`OptimizerFactory`](../../../src/training/optimizers.py) | `src.training.optimizers` | `.create(optimizer_type, model_parameters, lr=0.0001, weight_decay=0.0001, scheduler_type='cosine', epochs=100, min_lr=1e-06, use_amp=False, kill_switch=None, warmup_ratio=0.1, warmup_epochs=None, dynamic_trigger=None, lr_decay_factor=0.5, dynamic_cooldown=0, total_budget=None, warmup_budget=None, warmup_budget_ratio=None, **kwargs)` | Creational factory responsible for instantiating concrete PyTorch optimizers, configuring learning rate schedule strategies, and assembli... |
| `Optimizer` | [`SequentialLRScheduler`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(stages)` | Composite scheduler executing an ordered sequence of ``LRSchedulerStage``s. |
| `LRPolicy` | [`ConstantLRPolicy`](../../../src/training/schedulers.py) | `src.training.schedulers` | `()` | Identity policy maintaining constant learning rates (``scale = 1.0``). |
| `LRPolicy` | [`CosineAnnealingPolicy`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(min_lr=0.0)` | Unit-agnostic cosine annealing decay toward an absolute floor ``min_lr``. |
| `LRPolicy` | [`DynamicLRPolicy`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(trigger, factor=0.5, min_lr=0.0, cooldown=0)` | Adaptive LR policy driven by a composable ``LRReductionTrigger``. |
| `LRPolicy` | [`LinearLRPolicy`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(start_factor=0.1, end_factor=1.0)` | Linear multiplicative LR ramp from ``start_factor`` to ``end_factor``. |
| `Budget` | [`EpochBudget`](../../../src/training/budgets.py) | `src.training.budgets` | `(max_epochs)` | Discrete epoch-granular compute budget. |
| `Budget` | [`FLOPsBudget`](../../../src/training/budgets.py) | `src.training.budgets` | `(max_flops, flops_per_step=0.0)` | Cumulative FLOPs compute budget. |
| `Budget` | [`IndefiniteBudget`](../../../src/training/budgets.py) | `src.training.budgets` | `()` | Null-object budget representing an unbounded terminal scheduling stage. |
| `Budget` | [`StepBudget`](../../../src/training/budgets.py) | `src.training.budgets` | `(max_steps)` | Discrete optimizer-step-granular compute budget. |
| `Budget` | [`WallClockBudget`](../../../src/training/budgets.py) | `src.training.budgets` | `(max_train_seconds)` | Pure training wall-clock time budget. |
| `LRReductionTrigger` | [`CompositeLRReductionTrigger`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(triggers, mode='or')` | Boolean composer combining multiple ``LRReductionTrigger`` instances via OR/AND. |
| `LRReductionTrigger` | [`OLSConvergenceTrigger`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(window_size=15, min_t_stat=1.8, min_decay_rate=None, consecutive=3, post_drop_skip=2, eps=1e-12)` | Rolling-window log-loss OLS slope / t-statistic trigger strategy. |
| `LRReductionTrigger` | [`PlateauMetricTrigger`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(patience=15, threshold=0.005, threshold_mode='rel', post_drop_skip=0)` | Classic point-wise best-metric plateau trigger usable inside composers. |
| `LRReductionTrigger` | [`PowerLawGainTrigger`](../../../src/training/schedulers.py) | `src.training.schedulers` | `(horizon=20, min_gain_pct=5.0, consecutive=3, min_shelf_epochs=15, post_drop_skip=2, max_window=45, exp_tau=None, f_scale=0.05, eps=1e-12)` | Trigger LR reduction when projected power-law loss gain falls below threshold. |
| `KillSwitch` | [`CompositeKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(kill_switches)` | Composite safety strategy evaluating multiple KillSwitch strategies sequentially. |
| `KillSwitch` | [`ConvergenceRateKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(window_size=12, min_rate=0.002, patience=3, min_epochs=0, eps=1e-12)` | Stopping strategy monitoring log-loss fractional decay rate over a rolling window. |
| `KillSwitch` | [`EarlyStoppingKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(patience=10, min_delta=0.0001, mode='min', min_epochs=0)` | Health & safety strategy monitoring validation metric improvement across a patience window. |
| `KillSwitch` | [`FLOPsKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(max_flops, flops_per_step=0.0)` | Stopping strategy halting training at epoch end after a FLOPs budget. |
| `KillSwitch` | [`MinLRKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(min_lr=1e-06, lr_getter=None)` | Stopping strategy halting training when the active LR drops below ``min_lr``. |
| `KillSwitch` | [`NaNOrDivergenceKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(max_loss=1000000.0, max_grad_norm=1000000.0)` | Health & safety strategy detecting NaN/Inf values and loss or gradient explosions. |
| `KillSwitch` | [`StepKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(max_steps)` | Stopping strategy halting training at epoch end after an optimizer-step budget. |
| `KillSwitch` | [`WallClockKillSwitch`](../../../src/training/optimizers.py) | `src.training.optimizers` | `(max_train_seconds)` | Stopping strategy halting training at epoch end after a time budget. |
| `RollbackWeightSafeguard` | [`RollbackWeightSafeguard`](../../../src/training/safeguards.py) | `src.training.safeguards` | `(policy, lr_decay_factor=0.5, min_lr=1e-06, max_rollbacks=5, restore_source='best', restore_optimizer_state=True, stop_on_min_lr=True, min_train_seconds=0.0, min_steps=0)` | Automatic anti-explosion recovery manager coordinating checkpoint rollback. |
| `SafeguardPolicy` | [`CompositeSafeguardPolicy`](../../../src/training/safeguards.py) | `src.training.safeguards` | `(policies, mode='or')` | Boolean composer combining multiple ``SafeguardPolicy`` instances via OR/AND. |
| `SafeguardPolicy` | [`NumericalDivergencePolicy`](../../../src/training/safeguards.py) | `src.training.safeguards` | `(max_loss=1000000.0, max_grad_norm=None)` | Detect NaN, Inf, or runaway loss/gradient magnitudes per step or per epoch. |
| `SafeguardPolicy` | [`TrainSpikeSafeguardPolicy`](../../../src/training/safeguards.py) | `src.training.safeguards` | `(median_window=5, median_factor=1.5, min_epochs=0)` | Detect abnormal training loss jumps relative to recent healthy median. |
| `SafeguardPolicy` | [`ValSpikeSafeguardPolicy`](../../../src/training/safeguards.py) | `src.training.safeguards` | `(median_window=5, median_factor=2.0, best_factor=2.5, min_epochs=0)` | Detect abnormal validation loss jumps relative to recent median or best loss. |
| `CheckpointHandler` | [`TorchCheckpointHandler`](../../../src/training/checkpoints.py) | `src.training.checkpoints` | `(checkpoint_dir, keep_last_n=3)` | Manages atomic checkpoint saving, best model tracking, and checkpoint pruning. |
| `TelemetryLogger` | [`CliProgressMonitor`](../../../src/training/loggers.py) | `src.training.loggers` | `(batch_size=1, bar_length=25)` | Real-time terminal monitor providing percentage progress, throughput, and dual ETA. |
| `TelemetryLogger` | [`CompositeTelemetryLogger`](../../../src/training/loggers.py) | `src.training.loggers` | `(loggers)` | Composite observer broadcasting telemetry events to multiple child loggers. |
| `TelemetryLogger` | [`JsonMetricsLogger`](../../../src/training/loggers.py) | `src.training.loggers` | `(log_file)` | Persists metrics as JSON Lines (JSONL) records to a file for persistent logging. |

<!-- END AUTO-GENERATED COMPONENT CATALOG -->

---

## Batch Contract Compatibility

`TrainingEngine` validates `issubclass(batch_loader.BATCH_TYPE, model_wrapper.EXPECTED_BATCH_TYPE)` at construction time and fails fast with a `TypeError` on mismatch:

| `BatchLoader` | Produces (`BATCH_TYPE`) | Compatible `ModelWrapper`s |
| :--- | :--- | :--- |
| `DieDatasetSurfVolBatchLoader` | [`SurfVolBatch`](../../../src/training/contracts.py) | `SMARTModelWrapper`, `UPDEtModelWrapper` |
| `DieDatasetPointSetBatchLoader` | [`PointSetBatch`](../../../src/training/contracts.py) | `PLTModelWrapper` |
| `StandardBatchLoader` | `dict` | Custom dict-based wrappers |

---

## Copy-Paste Wiring Example

```python
from pathlib import Path
import torch
from src.training import (
    TrainingEngine,
    batch_loaders,
    checkpoints,
    loggers,
    losses,
    optimizers,
    wrappers,
)

loader = batch_loaders.DieDatasetSurfVolBatchLoader(
    train_samples=train_samples,
    val_samples=val_samples,
    batch_size=16,
    stats=stats,
)
model = wrappers.UPDEtModelWrapper(
    config={"dim": [256], "num_layers": [4], "num_heads": [8], "ball_size": [128], "strides": []}
)
kill_switch = optimizers.CompositeKillSwitch([
    optimizers.NaNOrDivergenceKillSwitch(),
    optimizers.ConvergenceRateKillSwitch(window_size=12, min_rate=0.002, patience=3, min_epochs=35),
])
opt = optimizers.OptimizerFactory.create(
    optimizer_type="lion",
    model_parameters=model.parameters(),
    lr=1e-4,
    min_lr=1e-6,
    scheduler_type="warmup_cosine",
    epochs=300,
    kill_switch=kill_switch,
)

engine = TrainingEngine(
    model_wrapper=model,
    batch_loader=loader,
    loss_engine=losses.RelativeL2LossEngine(),
    optimizer=opt,
    checkpointer=checkpoints.TorchCheckpointHandler(checkpoint_dir=Path("models/demo")),
    logger=loggers.CompositeTelemetryLogger([
        loggers.CliProgressMonitor(batch_size=16),
        loggers.JsonMetricsLogger(log_file=Path("models/demo/training_metrics.jsonl")),
    ]),
)
summary = engine.train(epochs=300, device=torch.device("cuda"))
```

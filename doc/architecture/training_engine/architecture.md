# Training Architecture: `TrainingEngine`

[`TrainingEngine`](../../../src/training/engine.py) is the orchestrator that runs the training and validation loop for any surrogate model. It knows nothing about the specific model or dataset: it simply coordinates **6 pluggable strategies**, each owning one part of the loop (data collation, forward pass, loss, optimization, checkpointing, and telemetry).

---

## Navigation

| Resource | Purpose |
| :--- | :--- |
| [components.md](./components.md) | Auto-synced catalog of all injectable classes (`src/training/`) & wiring snippet |
| [UMLdiagrams/class_diagram.md](./UMLdiagrams/class_diagram.md) | Full UML Class Diagram |
| [UMLdiagrams/state_diagram.md](./UMLdiagrams/state_diagram.md) | Training Lifecycle State Machine |
| [UMLdiagrams/sequence_diagram.md](./UMLdiagrams/sequence_diagram.md) | Chronological End-to-End Execution Sequence Diagram |

### Deep-Dive Subsystem Docs

| Subsystem | Documentation | Key Pattern |
| :--- | :--- | :--- |
| **Model Wrappers** | [SMARTModelWrapper.md](./model_wrappers/SMARTModelWrapper.md) · [UPDEtModelWrapper.md](./model_wrappers/UPDEtModelWrapper.md) · [PLTModelWrapper.md](./model_wrappers/PLTModelWrapper.md) | Adapter (`EXPECTED_BATCH_TYPE = SurfVolBatch` / `PointSetBatch`) |
| **Batch Loaders** | [SurfVolBatchLoader.md](./batch_loaders/SurfVolBatchLoader.md) | Bidirectional Template Method (`_extract_surf_vol` $\leftrightarrow$ `_reconstruct_surf_vol`) |
| **Optimization & Safety** | [OptimizerController.md](./optimizers/OptimizerController.md) | Factory + Bridge (`AdamW` / `Lion`) + Orthogonal Strategy (`SequentialLRScheduler` / `LRSchedulerStage` with `LRPolicy` × `Budget`, `KillSwitch` incl. `WallClockKillSwitch` / `FLOPsKillSwitch`, opt-in `RollbackWeightSafeguard`) |

---

## The 6 Pipeline Strategies

Every epoch follows the same cycle: the engine pulls a batch, runs the forward pass, computes the loss, backpropagates and updates the weights; once all batches are done, it evaluates on the validation split, steps the learning rate schedule, saves a checkpoint, and logs the results. Each of these steps is delegated to one of the 6 strategies below. When you plug in a new dataset or architecture, go through them in order and check in [components.md](./components.md) whether an existing implementation already fits or whether you need to write your own.

### 1. `BatchLoader` (`batch_loader`) — Dataset Splits $\rightarrow$ Typed Batches
Sits between the dataset and the model and translates in both directions: it turns raw samples into the batch format the model expects, and afterwards turns the model's raw output back into the dataset's original field layout.
- **Responsibilities:**
  - Own the train, validation, and test splits and build a PyTorch `DataLoader` for each one, shuffling only the training split.
  - Collate raw samples into the typed batch contract declared in `BATCH_TYPE` (see [Contracts](#contracts)), applying any on-the-fly normalization or spatial partitioning the model needs.
  - Rebuild the model's native output into the canonical field shape of the dataset (`reconstruct_predictions`), keeping the autograd graph intact so the loss can still backpropagate through it.

### 2. `ModelWrapper` (`model_wrapper`) — Typed Batch $\rightarrow$ Predictions
Wraps the neural network behind a common interface, so the engine can train any architecture without knowing its forward signature or internal layers.
- **Responsibilities:**
  - Declare the batch contract it accepts in `EXPECTED_BATCH_TYPE` (see [Contracts](#contracts)); the engine checks it against `BATCH_TYPE` at construction time and refuses to start on a mismatch.
  - Unpack the batch, call the underlying network's forward pass, and return the predictions as a dictionary of tensors.
  - Expose the underlying `nn.Module` so the engine can move it to the target device, register its parameters with the optimizer, and serialize its weights.

### 3. `LossEngine` (`loss_engine`) — `(predictions, targets, batch)` $\rightarrow$ `(loss, breakdown)`
Defines what "wrong" means for the task: it turns the gap between prediction and ground truth into the scalar objective that gets minimized.
- **Responsibilities:**
  - Compare the reconstructed predictions with the ground-truth targets and return a differentiable scalar loss tensor for backpropagation.
  - Return each loss term separately as a plain `float`, so every component can be averaged per epoch and tracked in the logs.
  - Optionally add physics-based penalty terms, using the geometry or boundary information carried in the batch.

### 4. `Optimizer` (`optimizer`) — `loss` $\rightarrow$ Updated Weights
Controls how the weights are updated after each batch, how the learning rate evolves over the epochs, and when a run should be stopped.
- **Responsibilities:**
  - On every batch, zero the gradients, backpropagate the loss, clip the gradient norm, and apply the weight update.
  - Time pure training steps (excluding data loading, validation, and checkpoint I/O) and forward `(train_seconds, flops)` to `record_step_budget(...)` so both step-granular scheduler stages (`WallClockBudget`, `FLOPsBudget`) and budget kill switches (`WallClockKillSwitch`, `FLOPsKillSwitch`) consume the same telemetry.
  - At the end of every epoch, advance the unified `SequentialLRScheduler` (composing orthogonal `LRPolicy` × `Budget` stages, including `DynamicLRPolicy` with `LRReductionTrigger` strategies such as `PowerLawGainTrigger`) and report the current learning rate.
  - Run the optional `KillSwitch` health checks (per batch and per epoch, including `MinLRKillSwitch`, `WallClockKillSwitch`, and `FLOPsKillSwitch`), raise `StopIteration` to end training cleanly when they fire, and expose the optimizer, scheduler, and kill-switch states so they can be checkpointed.
  - Optionally cooperate with an injected `RollbackWeightSafeguard` (pure opt-in DI via `TrainingEngine(..., safeguard=...)`) to purge corrupted optimizer momentum buffers, restore `best_model.pt`/`latest.pt`, lower the learning rate, and reset the scheduler shelf on mid-epoch or epoch-level explosions.

### 5. `CheckpointHandler` (`checkpointer`) — Model & States $\rightarrow$ `.pt` Files
Persists training progress to disk so long runs can be resumed after an interruption and the best-performing model is always kept.
- **Responsibilities:**
  - Write the model weights, validation metrics, and optimizer/scheduler states atomically (temporary file first, then rename), so a crash mid-write never leaves a corrupted checkpoint.
  - Keep track of both the latest checkpoint and the one with the lowest validation loss.
  - Prune older intermediate checkpoints to save disk space, and load saved weights back in when resuming or evaluating.

### 6. `TelemetryLogger` (`logger`) — Batch & Epoch Events $\rightarrow$ Console & Log Files
Observes the training loop without affecting it: it reports progress live and keeps a persistent record of every epoch.
- **Responsibilities:**
  - React to batch-level events by showing live progress, throughput, loss, and learning rate.
  - React to epoch-level events by recording the averaged train and validation metrics, learning rate, and parallel pure-training compute telemetry (`elapsed_train_seconds` and `cumulative_flops`), either on the console or in `training_metrics.jsonl`.
  - Broadcast every event to several loggers at once when combined (with signature-safe forwarding for custom loggers), and release any open resources when training ends.

---

## Worked Example: Training `uPDEt-KNN` on 2D Forging

**What we start with:** The forging dataset already processed by `DatasetEngine`: `18,000` training samples (`900` simulations × `20` timesteps) and `140` validation samples (`7` simulations × `20` timesteps). Each sample contains the undeformed mesh `coords_initial` `(101, 31, 2)`, the die profile `die_boundary` `(101, 2)`, the target displacement field `displacements` `(101, 31, 2)`, and the normalized time `time_params` `(1,)`. We also have `statistical_data.json` with the per-channel training statistics.

**What we want at the end:** A trained `uPDEt-KNN` model that, given a die profile, an initial mesh, and a time $t^* \in [0, 1]$, predicts the full `(101, 31, 2)` displacement field at that instant. The run should leave `best_model.pt` and `latest.pt` under `models/demo/`, plus a `training_metrics.jsonl` log with one record per epoch, ready to be consumed by `EvaluationEngine`.

Here is what each responsibility does in this specific run:

### 1. `BatchLoader` (`DieDatasetSurfVolBatchLoader`, `batch_size=16`)
- Builds a shuffled training `DataLoader` with `1,125` batches of `16` samples, and a non-shuffled validation `DataLoader` over the `140` validation samples.
- Scales coordinates into the `[0, 1]` bounding box, standardizes displacements with the per-channel mean and std from `statistical_data.json`, and splits each `101 × 31` mesh into the `101` top-surface nodes (the die contact) and the `3,030` interior nodes. All of this is packed into a `SurfVolBatch`.
- Stitches the model outputs `surf_pred` `(B, 101, 2)` and `vol_pred` `(B, 3030, 2)` back into the full `(B, 101, 31, 2)` displacement grid, without breaking the gradient flow.

### 2. `ModelWrapper` (`UPDEtModelWrapper`)
- Declares `EXPECTED_BATCH_TYPE = SurfVolBatch`. Since `DieDatasetSurfVolBatchLoader` produces exactly that, the engine accepts the pairing before anything is allocated on the GPU.
- Reads `geo`, `surf_query_pos`, `vol_query_pos`, and `params` (the time) from the batch, runs the `PointCloudModel` forward pass, and returns `{"surf_pred", "vol_pred"}`.
- Exposes the underlying `PointCloudModel`, which the engine moves to CUDA and whose parameters are handed to the optimizer.

### 3. `LossEngine` (`RelativeL2LossEngine`)
- Computes the relative $L_2$ error separately on the surface and interior predictions and sums both into a single differentiable `total_loss`.
- Returns `loss_surf`, `loss_vol`, and `loss_total` as floats, which the engine averages over the epoch and passes to the logger.
- Can be swapped for `CompositePhysicsLossEngine`, with no changes anywhere else, if we also want to penalize die penetration during training.

### 4. `Optimizer` (`OptimizerController`, built with `OptimizerFactory.create("lion", ...)`)
- On every batch, backpropagates the loss, clips the gradient norm at `max_grad_norm=1.0`, and applies a `Lion` update.
- At the end of every epoch, steps the `warmup_cosine` schedule: a linear warmup over the first `30` epochs (10% of `300`) up to `1e-4`, followed by cosine decay toward `1e-6`.
- Runs a `CompositeKillSwitch` that combines `NaNOrDivergenceKillSwitch` (checked per batch for NaN/Inf or exploding loss and gradients) and `ConvergenceRateKillSwitch` (checked per epoch for a stalled decay of the validation loss), and exposes all its states for checkpointing.

### 5. `CheckpointHandler` (`TorchCheckpointHandler`)
- Writes each checkpoint to a temporary `.pt.tmp` file and renames it atomically, so an interruption never leaves a corrupted file.
- Saves `checkpoint_epoch_XXXX.pt` and refreshes `latest.pt` every epoch, and overwrites `best_model.pt` whenever the validation `loss_total` reaches a new minimum.
- Keeps only the last `3` epoch checkpoints (`keep_last_n=3`), never deleting `best_model.pt`.

### 6. `TelemetryLogger` (`CompositeTelemetryLogger` = `CliProgressMonitor` + `JsonMetricsLogger`)
- `CliProgressMonitor` redraws a progress bar after every batch with the completion percentage, samples per second, raw and smoothed loss, learning rate, peak VRAM, and the remaining time for the epoch and the whole run.
- `JsonMetricsLogger` appends one JSON line per epoch with the train metrics, validation metrics, and learning rate to `models/demo/training_metrics.jsonl`.
- `CompositeTelemetryLogger` forwards every event to both, and prints a final summary with the total training time when the run ends.

---

## Contracts

A contract is the agreed shape of the data that travels between two strategies. In `TrainingEngine`, the key one is the **batch contract**: the object the `BatchLoader` produces and the `ModelWrapper` consumes. Because both sides only depend on this contract, any `BatchLoader` can be paired with any `ModelWrapper` that speaks the same contract, and neither needs to know how the other works inside.

The pairing is checked when the engine is built: the `BatchLoader` announces what it produces in `BATCH_TYPE`, the `ModelWrapper` announces what it accepts in `EXPECTED_BATCH_TYPE`, and if `issubclass(BATCH_TYPE, EXPECTED_BATCH_TYPE)` fails the engine raises a `TypeError` straight away, instead of crashing later inside the forward pass with an obscure shape or key error. `EvaluationEngine` runs exactly the same check.

### `SurfVolBatch` — `BatchLoader` $\rightarrow$ `ModelWrapper` (and `LossEngine`)
Defined in [`contracts.py`](../../../src/training/contracts.py), it is the current contract for Surface/Volume neural operators (`SMARTModelWrapper` and `UPDEtModelWrapper` both expect it). It is a typed dataclass that separates the domain into the boundary geometry, the points on the contact surface, and the points inside the volume, so these architectures can treat each region differently.
- **What it defines:**
  - **Model inputs:** `geo` `(B, N_geo, D)` with the normalized boundary geometry, `surf_query_pos` `(B, N_surf, D)` and `vol_query_pos` `(B, N_vol, D)` with the normalized positions where the model must predict, and an optional `params` `(B, cond_dim)` with global conditioning values such as time.
  - **Targets:** a `targets` dictionary with the ground-truth fields the `LossEngine` compares against (e.g., `surf_data`, `vol_data`, `displacements`).
  - **Metadata:** a `metadata` dictionary with auxiliary tensors that the network never sees but later steps need, such as the raw reference mesh used to rebuild the full field or to evaluate physics constraints.
  - **Utilities:** `batch_size` to read `B`, and `to(device)` to move every tensor in the batch to the GPU in one call.

> [!NOTE]
> `StandardBatchLoader` uses a plain `dict` as its contract (`BATCH_TYPE = dict`), meant for grid-based models such as FNO or UNet that work directly on the dataset layout. It is not compatible with the Surface/Volume or Point-Set wrappers.

### `PointSetBatch` — `DieDatasetPointSetBatchLoader` $\rightarrow$ `PLTModelWrapper`
Defined in [`contracts.py`](../../../src/training/contracts.py), it is the typed Source-to-Query contract for point-set local operators (`PLTModelWrapper`). It carries normalized `source_coords`, `query_coords`, optional nodal `source_values` (e.g., standardized die height $S_d(x)$ broadcast over the $101 \times 31$ billet grid), quadrature `source_weights`, global `condition`, optional cached `source_neighbor_indices` / `query_indices`, `targets`, and `metadata`. `DieDatasetPointSetBatchLoader.reconstruct_predictions(...)` restores the same canonical `(B, 101, 31, 2)` displacement tensor for unified `EvaluationEngine` benchmarking across SMART, uPDEt, and PLT.

**In the 2D forging example**, `DieDatasetSurfVolBatchLoader` fills the contract as follows:

| Field | Content | Shape |
| :--- | :--- | :--- |
| `geo` | Die profile scaled to `[0, 1]` | `(B, 101, 2)` |
| `surf_query_pos` | Top-surface nodes of the initial mesh, scaled to `[0, 1]` | `(B, 101, 2)` |
| `vol_query_pos` | Interior nodes of the initial mesh, flattened and scaled to `[0, 1]` | `(B, 3030, 2)` |
| `params` | Normalized time $t^*$ | `(B, 1)` |
| `targets["surf_data"]` / `targets["vol_data"]` | Standardized displacements on surface / interior nodes | `(B, 101, 2)` / `(B, 3030, 2)` |
| `targets["displacements"]` | Raw displacement field on the full mesh | `(B, 101, 31, 2)` |
| `metadata["coords_initial"]` / `metadata["die_boundary_raw"]` | Unscaled initial mesh / die profile in mm | `(B, 101, 31, 2)` / `(B, 101, 2)` |

---

## Core Design Decisions

1. **Fail-Fast Typed Contracts:** `TrainingEngine.__init__` validates `issubclass(batch_loader.BATCH_TYPE, model_wrapper.EXPECTED_BATCH_TYPE)` at startup, preventing silent shape/key mismatches between datasets and neural operators.
2. **Dataset-Agnostic Model Wrappers:** `SMARTModelWrapper` and `UPDEtModelWrapper` consume `SurfVolBatch` and return native `{"surf_pred", "vol_pred"}` tensors; inverse mesh reconstruction (`(B, 101, 31, 2)`) is owned by `BatchLoader.reconstruct_predictions(...)`.
3. **Atomic Checkpointing & Resumability:** `TorchCheckpointHandler` persists weights, optimizer/scheduler states, `KillSwitch` state, and pure-training compute counters (`elapsed_train_seconds`, `cumulative_flops`) atomically (`.pt.tmp` $\rightarrow$ rename) so long cluster runs survive preemption cleanly.

---

## Quick Instantiation

> **Runnable Scripts:** See the minimal walkthroughs ([`scripts/training/examples/`](../../../scripts/training/examples/README.md)) or full CLI & YAML sweep runners ([`scripts/README.md`](../../../scripts/README.md)).

```python
from src.training import (
    TrainingEngine, batch_loaders, checkpoints, loggers, losses, optimizers, wrappers
)

engine = TrainingEngine(
    model_wrapper=wrappers.UPDEtModelWrapper(config=model_cfg),
    batch_loader=batch_loaders.DieDatasetSurfVolBatchLoader(train_samples=train, val_samples=val, batch_size=16, stats=stats),
    loss_engine=losses.RelativeL2LossEngine(),
    optimizer=optimizers.OptimizerFactory.create("lion", model.parameters(), lr=1e-4, scheduler_type="warmup_cosine", epochs=300),
    checkpointer=checkpoints.TorchCheckpointHandler(checkpoint_dir=models_dir),
    logger=loggers.CliProgressMonitor(batch_size=16),
)
```

# Training Architecture: `TrainingEngine`

This document details the architectural design, component responsibilities, and technical specifications of the surrogate model training subsystem, centered around the **`TrainingEngine`** orchestrator.

---

## 1. High-Level Executive Summary: The 9-Stage Framework

To maintain modularity and scientific rigor across all milestones (SMART, uPDEt, and operator baselines), the codebase is organized into nine distinct stages:

1. **`DatasetEngine`:** Preprocesses raw simulation files (e.g., ABAQUS `.mat`) and saves clean, partitioned NumPy archives to disk (`train.npz`, `val.npz`, `test.npz`, `statistical_data.json`).
2. **`BatchLoader` (`SurfVolBatchLoader` / `DieDatasetSurfVolBatchLoader`):** Owns PyTorch `DataLoader` splits (`train`/`val`/`test`), runs dataset-specific collation via the Template Method pattern (`_collate_batch` $\rightarrow$ `_extract_surf_vol`), and produces strongly typed batch contracts (`SurfVolBatch`).
3. **`ModelWrapper`:** Houses and instantiates the deep learning model (e.g., SMART, uPDEt), declares `EXPECTED_BATCH_TYPE`, executes the forward pass on the typed batch contract, and standardizes output tensor shapes.
4. **`LossEngine`:** Measures surrogate prediction errors against ground-truth simulation physics (e.g., Relative $L_2$, Mean Squared Error, boundary penalties).
5. **`OptimizerController`:** Bridges the high-level optimization lifecycle abstraction to concrete PyTorch optimizers (`AdamW`, `Lion`), orchestrating learning rate schedules (e.g. 10% warmup + 90% cosine decay via `SequentialLR`) and pluggable health & safety strategies (`KillSwitch`).
6. **`CheckpointHandler`:** Persists model weights, optimizer states, and epoch metadata to disk whenever validation metrics achieve a new best.
7. **`TelemetryLogger` (`CliProgressMonitor`):** Renders real-time terminal progress bars, percentage completion, hardware utilization, and estimated time of arrival (ETA).
8. **`TrainingEngine`:** The central orchestrator that coordinates the outer epoch loop and inner batch loops, connecting all training components seamlessly.
9. **`EvaluationEngine`:** Post-training validator that evaluates checkpoints on unobserved test data in real physical units (millimeters), verifies solid mechanics contact adherence, measures inference speed, and exports publication artifacts.

---

## 2. Core Architectural Philosophy: Decoupled Orchestration

Rather than relying on model-specific, monolithic training scripts (which duplicate training loops, optimizer settings, and logging logic), the system adopts **Composition over Inheritance** through the Strategy and Wrapper patterns.

```mermaid
flowchart TD
    DISK["Processed Disk Files<br>(train.npz, val.npz)"]
    --> |"1. BatchLoader owns DataLoaders<br>(_collate_batch -> _extract_surf_vol)"| BL["DieDatasetSurfVolBatchLoader<br>(Produces typed SurfVolBatch)"]
    --> |"2. SurfVolBatch.to(device)"| MW["ModelWrapper.forward(batch)<br>★ HOUSES MODEL & EXECUTES FORWARD PASS ★"]
    --> |"3. predictions dictionary"| LE["LossEngine.compute(predictions, targets, batch)<br>(Evaluates objective function)"]
    --> |"4. scalar loss"| OPT["Optimizer.step(loss)<br>(Gradients, clipping, weight updates)"]
    --> |"5. validation metric"| CKPT["CheckpointHandler.save()<br>(Atomic write of best_model.pt)"]
    --> |"6. batch & epoch metrics"| TEL["TelemetryLogger / CliProgressMonitor<br>(Terminal progress bar, ETA, WandB)"]
```

### The Physical Reality vs. Model-Specific Demands
Understanding why we separate `BatchLoader` and `ModelWrapper` requires looking at the physical problem:
* **Our Physical Simulation (2D Elastoplastic Forging):**
  - **Tool:** A rigid upper die / punch with a curved profile (`die_boundary`, **$101$ points**). In each simulation, the die shape is different.
  - **Workpiece:** A deformable rectangular metal block discretized into a mesh of $101 \times 31 =$ **$3131$ nodes**.
  - **Goal:** Predict the final deformation coordinates $(X, Y)$ and displacement vectors $(u_x, u_y)$ of all $3131$ metal nodes when struck by the die.
* **The Model Mismatch:**
  - Standard operator models (such as Fourier Neural Operators or UNets) expect regular 2D grid tensors of shape $(B, 101, 31, C)$.
  - Conversely, transformer models like **SMART** were originally designed for 3D vehicle aerodynamics, where inputs are hard-coded into:
    1. A geometry point cloud (`geo`) representing an obstacle.
    2. Surface query points (`surf_query_pos`) evaluating surface fields (pressure).
    3. Volume query points (`vol_query_pos`) evaluating flow fields (air velocity).
* **The Solution:**
  - We do **not** rewrite our clean dataset files to fit SMART, nor do we alter SMART's source code.
  - Instead, **`BatchLoader`** formats the inputs specifically for the target model, and **`ModelWrapper`** translates the model's outputs back into standard physical tensors. `TrainingEngine` remains completely clean and model-agnostic.

---

## 3. UML Class Diagram

```mermaid
classDiagram
    direction TB

    %% Composition: TrainingEngine coordinates modular pipeline components
    TrainingEngine *-- BatchLoader
    TrainingEngine *-- ModelWrapper
    TrainingEngine *-- LossEngine
    TrainingEngine *-- Optimizer
    TrainingEngine *-- CheckpointHandler
    TrainingEngine *-- TelemetryLogger

    %% ==========================================
    %% PATRÓN CREACIONAL: Factory
    %% ==========================================
    OptimizerFactory ..> OptimizerController : "Assembles"
    OptimizerFactory ..> AdamW : "Instantiates"
    OptimizerFactory ..> Lion : "Instantiates"

    %% ==========================================
    %% PATRÓN BRIDGE: Abstracción <--> Implementor
    %% ==========================================
    Optimizer <|-- OptimizerController : Refined Abstraction
    Optimizer o-- TorchOptimizer : "Bridge (_optimizer)"
    TorchOptimizer <|-- AdamW
    TorchOptimizer <|-- Lion

    %% ==========================================
    %% PATRÓN STRATEGY: En el Dominio de Aplicación
    %% ==========================================
    OptimizerController o-- LRScheduler : "Strategy (LR Schedule)"
    OptimizerController o-- KillSwitch : "Strategy (Health & Safety)"

    LRScheduler <|-- SequentialLR
    SequentialLR o-- "1..*" LRScheduler : "10% Warmup + 90% Cosine"
    KillSwitch <|-- NaNOrDivergenceKillSwitch
    KillSwitch <|-- EarlyStoppingKillSwitch
    KillSwitch <|-- ConvergenceRateKillSwitch
    KillSwitch <|-- CompositeKillSwitch

    %% ModelWrapper Implementations
    ModelWrapper <|-- SMARTModelWrapper
    ModelWrapper <|-- UPDEtModelWrapper
    ModelWrapper <|-- BaselineFNOWrapper

    %% BatchLoader Implementations (Template Method Hierarchy)
    BatchLoader <|-- SurfVolBatchLoader
    SurfVolBatchLoader <|-- DieDatasetSurfVolBatchLoader
    BatchLoader <|-- StandardBatchLoader
    SurfVolBatchLoader ..> SurfVolBatch : "produces"
    SMARTModelWrapper ..> SurfVolBatch : "consumes"
    UPDEtModelWrapper ..> SurfVolBatch : "consumes"

    %% LossEngine Implementations
    LossEngine <|-- RelativeL2LossEngine
    LossEngine <|-- MSELossEngine
    LossEngine <|-- CompositePhysicsLossEngine

    %% Telemetry Implementations
    TelemetryLogger <|-- CompositeTelemetryLogger
    TelemetryLogger <|-- CliProgressMonitor
    TelemetryLogger <|-- WandbLogger
    CompositeTelemetryLogger o-- "1..*" TelemetryLogger

    class TrainingEngine {
        +BatchLoader batch_loader
        +ModelWrapper model_wrapper
        +LossEngine loss_engine
        +Optimizer optimizer
        +CheckpointHandler checkpointer
        +TelemetryLogger logger
        +train(epochs: int, device: torch.device) Dict~str, Any~
        -_train_epoch(epoch: int, total_epochs: int, device: torch.device) Dict~str, float~
        -_validate_epoch(device: torch.device) Dict~str, float~
    }

    class Optimizer {
        <<Abstraction>>
        #TorchOptimizer _optimizer
        +zero_grad() void
        +get_learning_rate() float
        +step(loss: Tensor, max_grad_norm: Optional~float~)* float
        +epoch_step(metric: Optional~float~)* float
    }

    class OptimizerController {
        <<Refined Abstraction>>
        -Optional~LRScheduler~ scheduler
        -Optional~KillSwitch~ kill_switch
        -Optional~GradScaler~ scaler
        +step(loss: Tensor, max_grad_norm: Optional~float~) float
        +epoch_step(metric: Optional~float~) float
        +get_state_dict() Dict~str, Any~
        +load_state(checkpoint: Dict~str, Any~) void
    }

    class OptimizerFactory {
        <<Factory>>
        +create_adamw(...) OptimizerController$
        +create_lion(...) OptimizerController$
        +create(optimizer_type: str, ...) OptimizerController$
    }

    class TorchOptimizer {
        <<Implementor (PyTorch)>>
        +step() void
        +zero_grad() void
    }

    class Lion {
        +step() void
    }

    class KillSwitch {
        <<Strategy Interface>>
        +check_step(loss_val: float, grad_norm: float) bool
        +check_epoch(metric_val: Optional~float~) bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state: Dict~str, Any~) void
    }

    class NaNOrDivergenceKillSwitch {
        -float max_loss
        -Optional~float~ max_grad_norm
        +check_step(loss_val: float, grad_norm: float) bool
        +check_epoch(metric_val: Optional~float~) bool
    }

    class EarlyStoppingKillSwitch {
        -int patience
        -float min_delta
        -str mode
        -int min_epochs
        +check_step(loss_val: float, grad_norm: float) bool
        +check_epoch(metric_val: Optional~float~) bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state: Dict~str, Any~) void
    }

    class ConvergenceRateKillSwitch {
        -int window_size
        -float min_rate
        -int patience
        -int min_epochs
        -float eps
        +check_step(loss_val: float, grad_norm: float) bool
        +check_epoch(metric_val: Optional~float~) bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state: Dict~str, Any~) void
    }

    class CompositeKillSwitch {
        -List~KillSwitch~ kill_switches
        +check_step(loss_val: float, grad_norm: float) bool
        +check_epoch(metric_val: Optional~float~) bool
        +state_dict() Dict~str, Any~
        +load_state_dict(state: Dict~str, Any~) void
    }

    class SurfVolBatch {
        <<dataclass>>
        +Tensor geo
        +Tensor surf_query_pos
        +Tensor vol_query_pos
        +Optional~Tensor~ params
        +Dict~str, Tensor~ targets
        +Dict~str, Tensor~ metadata
        +int batch_size
        +to(device: torch.device) SurfVolBatch
    }

    class ModelWrapper {
        <<Interface>>
        +type EXPECTED_BATCH_TYPE$
        +forward(batch: Any)* Dict~str, Tensor~
        +get_torch_module()* Module
    }

    class SMARTModelWrapper {
        +type EXPECTED_BATCH_TYPE$ = SurfVolBatch
        -SMART _model
        +forward(batch: SurfVolBatch) Dict~str, Tensor~
        +get_torch_module() Module
    }

    class UPDEtModelWrapper {
        +type EXPECTED_BATCH_TYPE$ = SurfVolBatch
        -PointCloudModel _model
        +forward(batch: SurfVolBatch) Dict~str, Tensor~
        +get_torch_module() Module
    }

    class BatchLoader {
        <<abstract>>
        +type BATCH_TYPE$
        +get_train_loader() DataLoader
        +get_val_loader() DataLoader
        +get_test_loader() DataLoader
        +reconstruct_predictions(predictions: Dict~str, Tensor~, batch: Optional~Any~) Dict~str, Tensor~
        #_build_loader(samples, shuffle) DataLoader
        #_collate_batch(samples)* Any
    }

    class SurfVolBatchLoader {
        <<abstract>>
        +type BATCH_TYPE$ = SurfVolBatch
        +reconstruct_predictions(predictions: Dict~str, Tensor~, batch: Optional~SurfVolBatch~) Dict~str, Tensor~
        #_collate_batch(samples) SurfVolBatch
        #_extract_surf_vol(samples)* Dict~str, ndarray~
        #_reconstruct_surf_vol(surf_pred: Tensor, vol_pred: Tensor, batch: Optional~SurfVolBatch~)* Dict~str, Tensor~
    }

    class DieDatasetSurfVolBatchLoader {
        #_extract_surf_vol(samples) Dict~str, ndarray~
        #_reconstruct_surf_vol(surf_pred: Tensor, vol_pred: Tensor, batch: Optional~SurfVolBatch~) Dict~str, Tensor~
    }

    class LossEngine {
        <<Interface>>
        +compute(predictions: Dict~str, Tensor~, targets: Dict~str, Tensor~, batch: Dict~str, Tensor~) Tuple~Tensor, Dict~str, float~~
    }

    class RelativeL2LossEngine {
        +compute(predictions: Dict~str, Tensor~, targets: Dict~str, Tensor~, batch: Dict~str, Tensor~) Tuple~Tensor, Dict~str, float~~
    }

    class CheckpointHandler {
        +save(epoch: int, model: Module, metrics: Dict~str, float~, is_best: bool) Path
        +load_best(model: Module) Dict~str, Any~
        +get_best_checkpoint_path() Path
    }

    class TelemetryLogger {
        <<Interface>>
        +start_epoch(epoch: int, total_epochs: int, total_batches: int) void
        +update_batch(batch_idx: int, loss_val: float, lr: float) void
        +end_epoch(epoch: int, total_epochs: int, train_metrics: Dict~str, float~, val_metrics: Dict~str, float~, lr: float) void
        +close() void
    }

    class CliProgressMonitor {
        -float job_start_time
        -float epoch_start_time
        +start_epoch(epoch: int, total_epochs: int, total_batches: int) void
        +update_batch(batch_idx: int, loss_val: float, lr: float) void
        +end_epoch(epoch: int, total_epochs: int, train_metrics: Dict~str, float~, val_metrics: Dict~str, float~, lr: float) void
    }
```

---

## 4. In-Depth Component Specifications & Responsibilities

### 4.1 `BatchLoader` & `SurfVolBatch` (Data Boundary & Contract Strategy)
* **Contract (`SurfVolBatch`):** Strongly typed `@dataclass` in `src/training/contracts.py` carrying `geo`, `surf_query_pos`, `vol_query_pos`, optional `params`, `targets`, and `metadata`, plus `.to(device)` and `.batch_size`.
* **Base Class (`BatchLoader`):** Declares `BATCH_TYPE: type`, owns `_train_loader`, `_val_loader`, and `_test_loader` via `_build_loader(...)` with `collate_fn=self._collate_batch`, exposes `get_train_loader()`, `get_val_loader()`, and `get_test_loader()`, and provides a default identity pass-through `reconstruct_predictions(predictions, batch=None)`.
* **Bidirectional Template Method Hierarchy:**
  - **`SurfVolBatchLoader` (ABC):** Sets `BATCH_TYPE = SurfVolBatch`, implements `_collate_batch(samples) -> SurfVolBatch` (delegating to `_extract_surf_vol(samples)*`) and `reconstruct_predictions(predictions, batch=None)` (delegating to `_reconstruct_surf_vol(surf_pred, vol_pred, batch=None)*`).
  - **`DieDatasetSurfVolBatchLoader`:** Isolates both 2D elastoplastic forging partitioning (`_extract_surf_vol`) and differentiable inverse mesh stitching (`_reconstruct_surf_vol`, dynamically inferring `(nx, ny)` without hardcoded grid sizes):
    1. **`geo` ($101$ points):** The rigid die contour (`die_boundary`), normalized from physical millimeter coordinates ($[-50.0, 1.0] \times [0.0, 27.0]$) into $[0, 1]^2$.
    2. **`surf_query_pos` ($101$ points):** The top surface row of the undeformed metal workpiece ($y \approx 15.0$ mm), sliced after full-array normalization.
    3. **`vol_query_pos` ($3030$ points):** The interior $101 \times 30$ continuum nodes, sliced and flattened after full-array normalization.
    4. **`targets` & `metadata`:** Standardized `surf_data` and `vol_data`, raw `displacements` in `targets`, and raw `coords_initial` / `die_boundary_raw` in `metadata`.
  - **`StandardBatchLoader`:** Sets `BATCH_TYPE = dict` and packs the full workpiece directly as a grid tensor `(B, 101, 31, 2)` for architectures like FNO or uPDEt without partitioning nodes.

### 4.2 `ModelWrapper` (Model Boundary & Forward Execution)
* **Contract:**
  - `EXPECTED_BATCH_TYPE: type` (validated against `batch_loader.BATCH_TYPE` inside `TrainingEngine.__init__` and `EvaluationEngine.evaluate`)
  - `forward(batch: Any) -> Dict[str, torch.Tensor]` (`SurfVolBatch` for `SMARTModelWrapper` and `UPDEtModelWrapper`)
  - `get_torch_module() -> torch.nn.Module`
* **Purpose:** **Houses, initializes, and owns the deep learning model instance.** It isolates model-specific forward signatures while remaining completely dataset-agnostic (canonical output mesh reconstruction is owned by `BatchLoader.reconstruct_predictions`).
* **Responsibilities:**
  1. **Instantiation:** In `__init__`, instantiates the underlying neural network (`SMART` or uPDEt `PointCloudModel`) using provided architecture hyperparameters.
  2. **Parameter Exposure:** Exposes `get_torch_module()` so that PyTorch optimizers can register trainable parameters and checkpointers can serialize state dicts.
  3. **Forward Translation:** Unpacks `batch` fields, adapts model-specific tensor shapes (e.g., 3D vs. 2D `params`, optional 2D-to-3D coordinate padding), executes the forward pass, and returns native prediction tensors (`{"surf_pred", "vol_pred"}`).
* **Concrete Implementations:**
  - **[`SMARTModelWrapper`](./model_wrappers/SMARTModelWrapper.md):** Encapsulates `SMART`, unsqueezes 2D `params` to `(B, 1, cond_dim)`, and returns `{"surf_pred", "vol_pred"}`.
  - **[`UPDEtModelWrapper`](./model_wrappers/UPDEtModelWrapper.md):** Encapsulates uPDEt-KNN `PointCloudModel` in query mode, validates RoPE/hierarchy parameters, keeps `params` 2D `(B, cond_dim)`, optionally pads 2D coordinates to 3D (`pad_2d_to_3d`), discards support-point outputs, and returns `{"surf_pred", "vol_pred"}`.


### 4.3 `LossEngine` (Objective Formulation)
* **Contract:** `compute(predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]`
* **Purpose:** Computes the scalar loss for backpropagation alongside individual component losses for telemetry tracking.
* **Implementations:**
  - **`RelativeL2LossEngine`:** Computes the relative Frobenius norm on normalized displacements:
    $$\mathcal{L}_{\text{RelL2}}(\hat{\mathbf{u}}, \mathbf{u}) = \frac{\|\hat{\mathbf{u}} - \mathbf{u}\|_2}{\|\mathbf{u}\|_2 + \epsilon}$$
  - **`CompositePhysicsLossEngine`:** Adds soft mechanics constraints (e.g., penalizing workpiece penetration through the die contour):
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RelL2}} + \lambda_{\text{contact}} \mathcal{L}_{\text{penetration}}$$

### 4.4 `OptimizerController` (Bridge & Strategy Pattern Subsystem)
* **Contract:**
  - `zero_grad() -> None`
  - `step(loss: torch.Tensor, max_grad_norm: Optional[float] = None) -> float`
  - `epoch_step(metric: Optional[float] = None) -> float`
  - `get_learning_rate() -> float`
  - `get_state_dict() -> Dict[str, Any]`
  - `load_state(checkpoint: Dict[str, Any], device: Optional[torch.device] = None, step_scheduler_to_epoch: Optional[int] = None) -> None`

#### Subsystem Architecture: Decoupling via Bridge, Strategy, and Factory
The optimization subsystem separates high-level parameter update orchestration from concrete tensor update algorithms (**Bridge Pattern**), while delegating learning rate adjustments and convergence safeguards to pluggable policies (**Strategy Pattern**), and delegating instantiation and wiring to a dedicated creational manager (**Factory Pattern**).

```mermaid
classDiagram
direction TB
%% ==========================================
%% PATRÓN CREACIONAL: Factory
%% ==========================================
OptimizerFactory ..> OptimizerController : "Assembles"
OptimizerFactory ..> AdamW : "Instantiates"
OptimizerFactory ..> Lion : "Instantiates"

%% ==========================================
%% PATRÓN BRIDGE: Abstracción <--> Implementor
%% ==========================================
Optimizer <|-- OptimizerController : Refined Abstraction
Optimizer o-- TorchOptimizer : "Bridge (_optimizer)"
TorchOptimizer <|-- AdamW
TorchOptimizer <|-- Lion

%% ==========================================
%% PATRÓN STRATEGY: En el Dominio de Aplicación
%% ==========================================
OptimizerController o-- LRScheduler : "Strategy (LR Schedule)"
OptimizerController o-- KillSwitch : "Strategy (Health & Safety)"

LRScheduler <|-- SequentialLR
SequentialLR o-- "1..*" LRScheduler : "10% Warmup + 90% Cosine"
KillSwitch <|-- NaNOrDivergenceKillSwitch
KillSwitch <|-- EarlyStoppingKillSwitch
KillSwitch <|-- ConvergenceRateKillSwitch
KillSwitch <|-- CompositeKillSwitch

class Optimizer {
    <<Abstraction>>
    #TorchOptimizer _optimizer
    +zero_grad() void
    +get_learning_rate() float
    +step(loss: Tensor, max_grad_norm: Optional~float~)* float
    +epoch_step(metric: Optional~float~)* float
}

class OptimizerController {
    <<Refined Abstraction>>
    -Optional~LRScheduler~ scheduler
    -Optional~KillSwitch~ kill_switch
    -Optional~GradScaler~ scaler
    +step(loss: Tensor, max_grad_norm: Optional~float~) float
    +epoch_step(metric: Optional~float~) float
    +get_state_dict() Dict~str, Any~
    +load_state(checkpoint: Dict~str, Any~) void
}

class OptimizerFactory {
    <<Factory>>
    +create_adamw(...) OptimizerController$
    +create_lion(...) OptimizerController$
    +create(optimizer_type: str, ...) OptimizerController$
}

class TorchOptimizer {
    <<Implementor (PyTorch)>>
    +step() void
    +zero_grad() void
}

class KillSwitch {
    <<Strategy Interface>>
    +check_step(loss_val: float, grad_norm: float) bool
    +check_epoch(metric_val: Optional~float~) bool
    +state_dict() Dict~str, Any~
    +load_state_dict(state: Dict~str, Any~) void
}
```

#### Core Components & Pattern Responsibilities:
1. **Bridge Pattern (`Optimizer` Abstraction $\leftrightarrow$ `TorchOptimizer` Implementor):**
   - **Dominio de Aplicabilidad (`Optimizer` & `OptimizerController`):** Maintains the high-level contract used by `TrainingEngine` (`step()`, `epoch_step()`, `zero_grad()`, `get_learning_rate()`, AMP scaling). Operates strictly on the abstract `TorchOptimizer` interface without any dependency on concrete optimizers.
   - **Dominio de la Solución (`TorchOptimizer` Implementor):** The native PyTorch tensor mathematical engine (`AdamW` or pure dependency-free `Lion`). Computes mathematical parameter updates (`step()`) without any knowledge of training epochs, checkpoints, or mechanics metrics.
   - **`Lion` (EvoLved Sign Momentum):** Discovered by Google Brain (Chen et al., 2023). Employs signed momentum vectors ($\text{sign}(\beta_1 m + (1-\beta_1) g)$) and decoupled weight decay, achieving reduced memory footprint (tracking only first-order momentum) and faster convergence across transformers.

2. **Creational Factory Pattern (`OptimizerFactory`):**
   - Bridges the gap between the application domain and the solution domain.
   - Assembles concrete optimizers (`AdamW`, `Lion`), instantiates configured schedulers (`SequentialLR`, `CosineAnnealingLR`), wires kill switch guards, and constructs the ready-to-use `OptimizerController`.
   - Offers both strongly-typed explicit methods (`create_adamw`, `create_lion`) and dynamic string-based instantiation (`create(optimizer_type="adamw" | "lion")`).

3. **Strategy Pattern for Learning Rate Scheduling (`LRScheduler`):**
   - Configurable strategies: `"cosine"` (`CosineAnnealingLR`), `"plateau"` (`ReduceLROnPlateau`), `"warmup_cosine"` (`SequentialLR` chaining `LinearLR` for 10% warmup and `CosineAnnealingLR` for 90% decay), or `None`.
   - **Optionality Guarantee:** If `scheduler=None`, learning rate remains strictly constant across all epochs.

4. **Strategy Pattern for Health & Safety (`KillSwitch`):**
   - **`NaNOrDivergenceKillSwitch`:** Step guard inspecting batch loss and gradient norms. Detects `NaN`, `Inf`, or numerical explosion exceeding `max_loss` (default $10^6$) and raises `RuntimeError` to abort training immediately before model weights corrupt.
   - **`EarlyStoppingKillSwitch`:** Epoch guard monitoring validation metric improvements across a `patience` window (default 10 epochs with configurable `min_delta=1e-4` and `min_epochs=0` warmup protection). When validation plateaus, it raises `StopIteration`, allowing `TrainingEngine` to cleanly terminate the epoch loop, save the final state (preserving `best_model.pt` if the final epoch improved), and export summary telemetry.
   - **`ConvergenceRateKillSwitch`:** Scale-invariant epoch guard fitting an OLS line to $\ln(\text{val\_loss})$ over a rolling window of `window_size` epochs (default `W=12`). Triggers `StopIteration` when the fractional decay rate per epoch remains below `min_rate` (default `0.002` = `0.2%/epoch`) for `patience` consecutive epochs after `min_epochs`. Persists its rolling window inside checkpoints (`--resume`) via `state_dict()` / `load_state_dict()`. Mutually exclusive with `EarlyStoppingKillSwitch` at CLI and parametric-study entry points.
   - **`CompositeKillSwitch`:** Aggregates multiple guards (e.g. divergence check + early stopping) executed sequentially, delegating `state_dict()` / `load_state_dict()`.
   - **Optionality Guarantee:** If `kill_switch=None`, health checks are skipped and multi-epoch execution proceeds uninhibited.

#### Component Optionality Matrix

| Feature | Argument Value | Strategy Class Activated | Behavior & Effect |
| :--- | :--- | :--- | :--- |
| **Scheduler** | `None` / `"none"` | `None` | Constant learning rate; scheduler step is a no-op. |
| | `"cosine"` | `CosineAnnealingLR` | Smooth cosine decay towards `min_lr` across total epochs. |
| | `"plateau"` | `ReduceLROnPlateau` | Multiplies LR by 0.5 when validation error plateaus for 10 epochs. |
| | `"warmup_cosine"` | `SequentialLR` | 10% linear warmup from $0.1 \times \text{lr}$ to $\text{lr}$, followed by 90% cosine annealing. |
| **KillSwitch** | `None` | `None` | Uninhibited training; no health checks performed. |
| | `NaNOrDivergenceKillSwitch` | `NaNOrDivergenceKillSwitch` | Raises `RuntimeError` immediately if loss is NaN/Inf or $> 10^6$. |
| | `EarlyStoppingKillSwitch` | `EarlyStoppingKillSwitch` | Raises `StopIteration` after patience exhausted (supports `min_delta`, `min_epochs`, checkpoint resume). |
| | `ConvergenceRateKillSwitch` | `ConvergenceRateKillSwitch` | Raises `StopIteration` when rolling log-loss decay rate stays below `min_rate` for `patience` epochs (supports `min_epochs`, checkpoint resume). |
| | `CompositeKillSwitch` | `CompositeKillSwitch` | Combines NaN/divergence protection with an epoch-level stopping guard. |

#### Usage Examples

**1. Bare Minimum (Constant LR, Uninhibited Training via Factory):**
```python
optimizer = OptimizerFactory.create_adamw(
    model_parameters=model.parameters(),
    lr=1e-4,
    scheduler_type=None,
    kill_switch=None,
)
```

**2. Production Setup (Warmup + Cosine Annealing with Mixed Precision):**
```python
optimizer = OptimizerFactory.create_adamw(
    model_parameters=model.parameters(),
    lr=1e-4,
    scheduler_type="warmup_cosine",
    epochs=100,
    min_lr=1e-6,
    use_amp=True,
)
```

**3. Full Safety & Lion Optimization:**
```python
kill_switch = CompositeKillSwitch([
    NaNOrDivergenceKillSwitch(max_loss=1e4, max_grad_norm=5.0),
    EarlyStoppingKillSwitch(patience=15, min_delta=1e-4, mode="min"),
])

optimizer = OptimizerFactory.create_lion(
    model_parameters=model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.99),
    weight_decay=1e-4,
    scheduler_type="warmup_cosine",
    epochs=100,
    kill_switch=kill_switch,
)
```

**4. Dynamic String Instantiation (CLI / Config Files):**
```python
optimizer = OptimizerFactory.create(
    optimizer_type=args.optimizer,  # "adamw" or "lion"
    model_parameters=model.parameters(),
    lr=args.lr,
    scheduler_type=args.scheduler,
    epochs=args.epochs,
)
```
    scheduler_type="warmup_cosine",
    epochs=100,
    kill_switch=kill_switch,
)
```

### 4.5 `CheckpointHandler` (Atomic Persistence)
* **Contract:**
  - `save(epoch: int, model: nn.Module, metrics: Dict[str, float], is_best: bool) -> Path`
  - `load_best(model: nn.Module) -> Dict[str, Any]`
  - `get_best_checkpoint_path() -> Path`
* **Purpose:** Saves model weights, optimizer states, and epoch counters to disk. Implements atomic writes (writing to `.pt.tmp` before renaming) to eliminate corrupt files caused by sudden job termination or cluster timeouts.

### 4.6 `TelemetryLogger` & `CliProgressMonitor` (Live Interactive Terminal)
* **Contract:**
  - `start_epoch(epoch: int, total_epochs: int, total_batches: int) -> None`
  - `update_batch(batch_idx: int, loss_val: float, lr: float) -> None`
  - `end_epoch(epoch: int, total_epochs: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float], lr: float) -> None`
  - `close() -> None`
* **Purpose:** Provides interactive feedback during training. Calculates dynamic progress percentages, processing speeds (`samples/s`), active CUDA VRAM allocation, and dual ETA estimations (remaining epoch time and remaining total run time).

---

## 5. Interactive CLI Monitoring & Terminal Display

The **`CliProgressMonitor`** formats terminal output cleanly, providing complete visibility over training execution:

```text
========================================================================================================
[TrainingEngine] Active Run: SMART-Plasticity (Total Epochs: 100, Batch Size: 16)
Hardware: NVIDIA A100-SXM4-80GB | CUDA VRAM Initial: 1.84 GB
========================================================================================================
Epoch [14/100] ── 45% [=====================>...........................] 25/56 Batches
  • Elapsed: 00:01:12 | Epoch ETA: 00:01:28 | Total Job ETA: 02:44:10
  • Throughput: 5.56 batches/s (88.9 samples/s) | GPU VRAM: 3.45 GB / 80.00 GB
  • Batch Loss: 0.0412 (Smoothed: 0.0435) | Learning Rate: 1.00e-04
────────────────────────────────────────────────────────────────────────────────────────────────────────
✔ Epoch [14/100] Complete (02:39s) ── Train RelL2: 0.0421 | Val RelL2: 0.0458 | LR: 9.85e-05
  ★ New Record Validation Metric! Checkpoint saved: results/checkpoints/best_model.pt
========================================================================================================
```

---

## 6. Complete Orchestration Workflow & State Machine

Rather than bundling data collation, forward inference, loss calculation, optimization, and logging into a rigid monolithic script, the system functions as a **finite state machine** coordinated by [`TrainingEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/engine.py). 

Think of `TrainingEngine` as an orchestra conductor: it does not perform physical simulations or compute tensor arithmetic itself. Instead, it guides the training pipeline through well-defined lifecycle states, signaling specialized strategies ([`BatchLoader`](file:///home/arturobaltanas/University/Guided%20Research/src/training/batch_loaders.py), [`ModelWrapper`](file:///home/arturobaltanas/University/Guided%20Research/src/training/wrappers/smart_wrapper.py), [`LossEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/losses.py), [`Optimizer`](file:///home/arturobaltanas/University/Guided%20Research/src/training/optimizers.py), [`CheckpointHandler`](file:///home/arturobaltanas/University/Guided%20Research/src/training/checkpoints.py), and [`TelemetryLogger`](file:///home/arturobaltanas/University/Guided%20Research/src/training/loggers.py)) at the exact right moment and passing clear data contracts between them.

### 6.1 State Transition Diagram

The state diagram below illustrates the complete lifecycle of a training run, showing the flow of control and information across classes as well as the specific functions activated at each transition:

```mermaid
stateDiagram-v2
    [*] --> Uninitialized

    state "1. Initialization & Device Placement" as Initialization {
        [*] --> StrategyWiring
        StrategyWiring --> HardwareBinding: model_wrapper.get_torch_module().to(device)
        HardwareBinding --> [*]
    }

    Uninitialized --> Initialization: TrainingEngine.__init__
    Initialization --> EpochLoop: TrainingEngine.train

    state "2. Epoch Lifecycle Loop" as EpochLoop {
        [*] --> EpochPreparation
        EpochPreparation --> BatchIteration: logger.start_epoch & model.train

        state "3. Batch Training Pipeline (Inner Loop)" as BatchIteration {
            [*] --> IngestionCollation
            IngestionCollation --> ForwardExecution: DataLoader triggers batch_loader.loadDataset
            ForwardExecution --> LossEvaluation: optimizer.zero_grad & model_wrapper.forward
            LossEvaluation --> GradientOptimization: loss_engine.compute
            GradientOptimization --> LiveTelemetry: optimizer.step and logger.update_batch
            LiveTelemetry --> IngestionCollation: Next batch
            LiveTelemetry --> [*]: Batches complete
        }

        BatchIteration --> ValidationState: TrainingEngine._validate_epoch

        state "4. Scientific Validation (Eval Mode)" as ValidationState {
            [*] --> DeactivateGradients
            DeactivateGradients --> InferencePass: model.eval & torch.no_grad
            InferencePass --> MetricAggregation: model_wrapper.forward -> loss_engine.compute
            MetricAggregation --> [*]
        }

        ValidationState --> LearningRateScheduling: optimizer.epoch_step
        LearningRateScheduling --> EpochTelemetryReporting: logger.end_epoch
        EpochTelemetryReporting --> CheckpointEvaluation: checkpointer.save
        CheckpointEvaluation --> EpochPreparation: Next epoch (epoch < total_epochs)
        CheckpointEvaluation --> [*]: Final epoch (epoch == total_epochs)
    }

    EpochLoop --> PipelineCompletion: All epochs finished
    PipelineCompletion --> [*]: logger.close and return execution summary
```

---

### 6.2 End-to-End Execution Sequence Diagram

While the state diagram models lifecycle modes and conditions, the **sequence diagram** below reveals the precise chronological timeline of message exchanges and function calls between all components across the outer epoch loop, the inner training batch cycle, scientific validation, and atomic checkpointing:

```mermaid
sequenceDiagram
    autonumber
    actor Runner as CLI Runner / Script
    participant Engine as TrainingEngine
    participant DataLoader as PyTorch DataLoader
    participant BatchLoader as BatchLoader
    participant ModelWrapper as ModelWrapper
    participant LossEngine as LossEngine
    participant Optimizer as OptimizerController (Bridge)
    participant Checkpointer as CheckpointHandler
    participant Logger as TelemetryLogger

    Runner->>Engine: train(train_loader, val_loader, epochs, device)
    Engine->>ModelWrapper: get_torch_module()
    ModelWrapper-->>Engine: model (torch.nn.Module)
    Note over Engine,ModelWrapper: Transfer model weights to accelerator via model.to(device)

    loop Epoch Loop (epoch = 1 .. total_epochs)
        Engine->>Logger: start_epoch(epoch, total_epochs, total_batches)
        Note over Engine: model.train() (enable dropout & training dynamics)

        loop Inner Batch Loop (for each batch in train_loader)
            Engine->>DataLoader: iterate next batch
            DataLoader->>BatchLoader: loadDataset(raw_samples) [collate_fn]
            Note over BatchLoader: Scale [0, 1]^2, partition boundary (geo) & queries
            BatchLoader-->>DataLoader: batch_dict (torch.Tensor)
            DataLoader-->>Engine: batch_dict
            Note over Engine: Transfer batch tensors to device via batch.to(device)

            Engine->>Optimizer: zero_grad()
            Engine->>ModelWrapper: forward(batch)
            Note over ModelWrapper: Unpack keys, forward pass, stitch (B, 101, 31, 2)
            ModelWrapper-->>Engine: predictions dict (displacements)

            Engine->>LossEngine: compute(predictions, targets, batch)
            Note over LossEngine: Relative L2 norm + contact penetration penalties
            LossEngine-->>Engine: (scalar_loss, loss_components)

            Engine->>Optimizer: step(scalar_loss, max_grad_norm)
            Note over Optimizer: loss.backward(), clip_grad_norm_, TorchOptimizer.step(), KillSwitch.check_step()
            Optimizer-->>Engine: gradient_norm

            Engine->>Optimizer: get_learning_rate()
            Optimizer-->>Engine: current_lr

            Engine->>Logger: update_batch(batch_idx, loss_val, current_lr)
            Note over Logger: Live terminal bar, ETA, throughput (samples/s), VRAM
        end

        Note over Engine: Execute _validate_epoch(val_loader, device)
        Note over Engine: model.eval(), torch.no_grad() [freeze layers & gradients]

        loop Validation Loop (for each val_batch in val_loader)
            Engine->>DataLoader: iterate next val_batch
            DataLoader->>BatchLoader: loadDataset(raw_samples)
            BatchLoader-->>DataLoader: val_batch_dict
            DataLoader-->>Engine: val_batch_dict
            Engine->>ModelWrapper: forward(val_batch)
            ModelWrapper-->>Engine: val_predictions
            Engine->>LossEngine: compute(val_predictions, val_targets, val_batch)
            LossEngine-->>Engine: (_, val_loss_components)
        end

        Engine->>Optimizer: epoch_step(val_loss_total)
        Note over Optimizer: Update scheduler (e.g. Warmup+Cosine) & KillSwitch.check_epoch()
        Optimizer-->>Engine: updated_lr

        alt Early Stopping Triggered (StopIteration raised by KillSwitch)
            Note over Engine: Catch StopIteration, log early stop notice, save latest.pt and break loop
        else Normal Epoch Continuation
            Engine->>Logger: end_epoch(epoch, total_epochs, train_metrics, val_metrics, updated_lr)
            Note over Logger: Print formatted summary banner, sync remote dashboards (WandB)

            alt val_loss < best_val_loss (Record Validation Metric)
                Engine->>Checkpointer: save(epoch, model, val_metrics, is_best=True)
                Note over Checkpointer: Atomic write (.pt.tmp -> best_model.pt)
                Checkpointer-->>Engine: best_model.pt path
            else Regular Epoch (val_loss >= best_val_loss)
                Engine->>Checkpointer: save(epoch, model, val_metrics, is_best=False)
                Checkpointer-->>Engine: checkpoint_epoch_N.pt path
            end
        end
    end

    Engine->>Logger: close()
    Note over Logger: Flush streams, print total wall-clock duration
    Engine->>Checkpointer: get_best_checkpoint_path()
    Checkpointer-->>Engine: best_checkpoint_path
    Engine-->>Runner: execution_summary {"best_val_loss", "best_checkpoint"}
```

---

### 6.3 Step-by-Step State Flow & Activated Functions

#### State 1: Pipeline Initialization & Accelerator Placement
* **Context & Role:** The training system is assembled via dependency injection. `TrainingEngine` does not hard-code any model or loss assumptions; it accepts the decoupled components as interfaces.
* **Participating Classes:** [`TrainingEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/engine.py), [`ModelWrapper`](file:///home/arturobaltanas/University/Guided%20Research/src/training/wrappers/smart_wrapper.py).
* **Activated Functions:**
  1. `TrainingEngine.__init__(model_wrapper, batch_loader, loss_engine, optimizer, checkpointer, logger)`: Stores references to all pipeline strategies.
  2. `model_wrapper.get_torch_module()`: Queries the underlying PyTorch `nn.Module` from the wrapper.
  3. `.to(device)`: Transfers network parameters and computational buffers to the target hardware device (e.g., `cuda:0` or `cpu`).
* **Information Flow:** High-level hyperparameter configurations $\to$ strategy instances $\to$ GPU memory allocation.

#### State 2: Epoch Initiation & Mode Configuration (Outer Loop)
* **Context & Role:** Prepares the system for a new traversal through the training data, synchronizing timers and configuring stochastic network layers.
* **Participating Classes:** [`TrainingEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/engine.py), [`TelemetryLogger`](file:///home/arturobaltanas/University/Guided%20Research/src/training/loggers.py) (`CliProgressMonitor`), PyTorch `nn.Module`.
* **Activated Functions:**
  1. `TrainingEngine.train(train_loader, val_loader, epochs, device, max_grad_norm)`: Main entry point triggering the full multi-epoch loop.
  2. `logger.start_epoch(epoch, total_epochs, total_batches)`: Resets epoch clocks, resets throughput trackers, and primes terminal progress bars.
  3. `model.train()`: Switches internal neural layers (such as Dropout or Normalization layers) into active training mode.

#### State 3: The Inner Batch Training Cycle (Information Transformation)
For every mini-batch inside the training dataset, the system cycles through five sequential steps:

1. **Data Ingestion & Domain Collation:**
   - *Participating Classes:* PyTorch `DataLoader`, [`BatchLoader`](file:///home/arturobaltanas/University/Guided%20Research/src/training/batch_loaders.py) (`SMARTBatchLoader` or `StandardBatchLoader`).
   - *Activated Function:* `batch_loader.loadDataset(samples)` (invoked by `DataLoader` via `collate_fn`).
   - *Information Flow:* Reads raw NumPy simulation dictionaries from disk (`train.npz`). Normalizes physical millimeter coordinates into the unit box $[0, 1]^2$, partitions boundary geometries (`geo`) and query positions (`surf_query_pos`, `vol_query_pos`), packages them into PyTorch tensors with batch dimensions, and moves them to device memory via `.to(device)`.

2. **Gradient Clearing & Forward Inference:**
   - *Participating Classes:* [`Optimizer`](file:///home/arturobaltanas/University/Guided%20Research/src/training/optimizers.py), [`ModelWrapper`](file:///home/arturobaltanas/University/Guided%20Research/src/training/wrappers/smart_wrapper.py) (`SMARTModelWrapper`).
   - *Activated Functions:*
     - `optimizer.zero_grad()`: Flushes old parameter gradients in PyTorch's autograd graph.
     - `model_wrapper.forward(batch)`: Unpacks model-specific tensor keys, feeds them to the deep learning model, and stitches partitioned outputs back into a unified physical tensor `(B, 101, 31, 2)`.
   - *Information Flow:* Batch dictionary $\to$ model cross-attention passes $\to$ reconstructed `predictions` dictionary containing full displacement fields.

3. **Objective Formulation & Error Quantification:**
   - *Participating Classes:* [`LossEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/losses.py) (`RelativeL2LossEngine` / `CompositePhysicsLossEngine`).
   - *Activated Function:* `loss_engine.compute(predictions, targets, batch)`.
   - *Information Flow:* Compares predicted displacement fields against ground-truth ABAQUS targets. Calculates the relative Frobenius norm along with optional physical penalties (e.g. punch penetration). Outputs a differentiable scalar `loss` for backpropagation and a dictionary of human-readable metric floats.

4. **Backward Propagation, Gradient Clipping & Optimization:**
   - *Participating Classes:* [`OptimizerController`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/optimizers.py) (`Optimizer` Bridge), PyTorch Autograd, [`KillSwitch`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/interfaces.py).
   - *Activated Function:* `optimizer.step(loss, max_grad_norm)`.
   - *Information Flow:* Triggers `loss.backward()` to populate parameter gradients, applies `torch.nn.utils.clip_grad_norm_` to safeguard against exploding gradients in transformer attention layers, executes step health check via `kill_switch.check_step()`, and calls the underlying `TorchOptimizer.step()` (`AdamW` or `Lion`) to update model weights.

5. **Intra-Batch Telemetry & Live Feedback:**
   - *Participating Classes:* [`OptimizerController`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/optimizers.py), [`TelemetryLogger`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/loggers.py) (`CliProgressMonitor`).
   - *Activated Functions:*
     - `optimizer.get_learning_rate()`: Queries current optimizer learning rate.
     - `logger.update_batch(batch_idx, loss.item(), lr)`: Gathers current batch loss, queries CUDA VRAM via `torch.cuda.max_memory_allocated()`, computes dynamic sample throughput (`samples/s`), and renders the live interactive terminal progress line.

#### State 4: Scientific Validation (Generalization Assessment)
* **Context & Role:** Verifies whether the surrogate generalizes to holdout simulations without updating network weights or maintaining costly autograd graphs.
* **Participating Classes:* [`TrainingEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/engine.py), [`ModelWrapper`](file:///home/arturobaltanas/University/Guided%20Research/src/training/wrappers/smart_wrapper.py), [`LossEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/losses.py), PyTorch `nn.Module`.
* **Activated Functions:**
  1. `TrainingEngine._validate_epoch(val_loader, device)`: Coordinates the validation traversal.
  2. `model.eval()`: Freezes dropout and normalization statistics.
  3. `torch.no_grad()`: Disables gradient tracking to halve memory usage and accelerate execution.
  4. `batch_loader.loadDataset()` & `model_wrapper.forward(batch)`: Runs deterministic forward inference on validation samples.
  5. `loss_engine.compute(predictions, targets, batch)`: Evaluates error on unobserved samples and accumulates validation metrics.

#### State 5: Adaptive Learning Rate Scheduling & Safety Evaluation
* **Context & Role:** Adjusts the optimizer step size based on validation performance to ensure smooth convergence, while validating epoch-level health and early stopping criteria.
* **Participating Classes:** [`OptimizerController`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/optimizers.py), [`KillSwitch`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/interfaces.py).
* **Activated Function:** `optimizer.epoch_step(val_metrics["loss_total"])`.
* **Information Flow:** Hands the validation metric to learning rate schedulers (e.g. `SequentialLR` warmup+cosine, `ReduceLROnPlateau`, or `CosineAnnealingLR`) and triggers `kill_switch.check_epoch()`. If patience is exceeded, raises `StopIteration` for graceful termination.

#### State 6: Epoch Telemetry & Benchmark Logging
* **Context & Role:** Aggregates epoch-wide metrics, provides immediate feedback in the console, and syncs data to experiment dashboards.
* **Participating Classes:** [`TelemetryLogger`](file:///home/arturobaltanas/University/Guided%20Research/src/training/loggers.py) (`CliProgressMonitor`, `WandbLogger`, `CompositeTelemetryLogger`).
* **Activated Function:** `logger.end_epoch(epoch, total_epochs, train_metrics, val_metrics, current_lr)`.
* **Information Flow:** Formats total epoch duration, training vs. validation Relative $L_2$ error, and projected job finish ETA into a clean terminal report line, simultaneously transmitting metrics to remote tracking platforms.

#### State 7: Atomic Checkpoint Persistence
* **Context & Role:** Protects trained weights against unexpected hardware or cluster interruptions by safely persisting model states whenever validation metrics achieve a new record.
* **Participating Classes:** [`CheckpointHandler`](file:///home/arturobaltanas/University/Guided%20Research/src/training/checkpoints.py) (`TorchCheckpointHandler`).
* **Activated Functions:**
  1. `checkpointer.save(epoch, model, metrics, is_best)`: Checks if current validation error improves upon `best_val_loss`.
  2. Atomic write operation: Serializes model weights, optimizer state, and epoch counters into a temporary file (`.pt.tmp`) before renaming it to `best_model.pt`, preventing partial or corrupted checkpoint files.

#### State 8: Teardown & Post-Training Handoff
* **Context & Role:** Flushes system resources and delivers the best trained checkpoint to the scientific evaluation pipeline.
* **Participating Classes:** [`TrainingEngine`](file:///home/arturobaltanas/University/Guided%20Research/src/training/engine.py), [`TelemetryLogger`](file:///home/arturobaltanas/University/Guided%20Research/src/training/loggers.py), [`CheckpointHandler`](file:///home/arturobaltanas/University/Guided%20Research/src/training/checkpoints.py).
* **Activated Functions:**
  1. `logger.close()`: Concludes logging, shuts down monitoring threads, and outputs final wall-clock duration.
  2. `checkpointer.get_best_checkpoint_path()`: Retrieves the path to the best saved model.
* **Information Flow:** Returns execution summary dictionary `{"best_val_loss": ..., "best_checkpoint": ...}`, handing off the trained model directly to [`EvaluationEngine`](file:///home/arturobaltanas/University/Guided%20Research/doc/arquitecture/evaluation_architecture.md).

---

## 7. Source Code Organization

The classes and strategies specified in this architecture are organized in the codebase as follows:

| Component Role | Class / Interface | Target File Location |
| :--- | :--- | :--- |
| **Interfaces** | `BatchLoader`, `ModelWrapper`, `LossEngine`, `Optimizer`, `KillSwitch`, `CheckpointHandler`, `TelemetryLogger` | [`src/training/interfaces.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/interfaces.py) |
| **Batch Preparation** | `SMARTBatchLoader`, `StandardBatchLoader` | [`src/training/batch_loaders.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/batch_loaders.py) |
| **Model Wrappers** | [`SMARTModelWrapper`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/doc/arquitecture/model_wrappers/smart_model_wrapper.md), `UPDEtModelWrapper`, `BaselineFNOWrapper` | [`src/training/wrappers/smart_wrapper.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/wrappers/smart_wrapper.py) |
| **Loss Formulations** | `RelativeL2LossEngine`, `MSELossEngine`, `CompositePhysicsLossEngine` | [`src/training/losses.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/losses.py) |
| **Optimization & Safety** | `OptimizerController`, `OptimizerFactory`, `StandardOptimizer`, `Lion`, `NaNOrDivergenceKillSwitch`, `EarlyStoppingKillSwitch`, `ConvergenceRateKillSwitch`, `CompositeKillSwitch` | [`src/training/optimizers.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/optimizers.py) |
| **Persistence** | `TorchCheckpointHandler` | [`src/training/checkpoints.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/checkpoints.py) |
| **Telemetry & CLI** | `CliProgressMonitor`, `CompositeTelemetryLogger`, `WandbLogger` | [`src/training/loggers.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/loggers.py) |
| **Orchestration** | `TrainingEngine` | [`src/training/engine.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/src/training/engine.py) |
| **CLI Runner** | End-to-end training entry points | [`scripts/training/smart/train_smart_final_step.py`](file:///home/arturobaltanas/University/GuidedResearch/scripts/training/smart/train_smart_final_step.py) |
| **Test Suite** | Unit tests for training pipeline and strategies | [`tests/test_training_engine.py`](file:///home/arturo/GuidedResearch/TransformerSurrogatesPDEs-GuidedResearch/tests/test_training_engine.py) |

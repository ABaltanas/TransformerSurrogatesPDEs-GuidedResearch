![DL4PDE Banner](https://ghrb.waren.build/render/banner?header=%E2%88%87%28DL4PDE%29&subheader=Modular+Deep+Learning+Research+Framework+for+PDE+Surrogates&bg=0F172A-1E3A5F&color=FFFFFF&headerfont=Barlow&subheaderfont=Inter&support=false)

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="doc/architecture/README.md"><img src="https://img.shields.io/badge/Design-Dependency%20Injection%20%2B%20Strategy-0F766E" alt="Architecture" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Docs-UML%20Diagrams-6366F1" alt="UML Diagrams" /></a>
  <a href="https://ge.in.tum.de/"><img src="https://img.shields.io/badge/TUM-Guided%20Research-3070B3" alt="TUM" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT" /></a>
</p>

This framework aims to bring the entire workflow of developing and researching Deep Learning models — so far mostly **transformer-based PDE surrogates** — under one roof: **data preprocessing, training, and evaluation**. Everything is designed to be fully modular using a **Dependency Injection** philosophy, making the codebase genuinely plug-and-play, scalable, and easy to customize for your own datasets, architectures, or experiments.

---

## Motivation

This project started as a personal initiative during my **Guided Research** at the **Chair of Physics-based Simulation** at the **Technical University of Munich (TUM)**.

A big part of my work involved testing and comparing surrogate models across different combinations of datasets, optimizers, deep learning architectures, stopping criteria, and evaluation metrics. Writing a separate script for every single combination quickly becomes a recipe for chaos — so I decided to build a modular framework that unifies all of these stages cleanly in one place.

Because this framework grew organically out of my actual day-to-day research needs, the level of polish and granularity of each engine naturally reflects how heavily I have used it so far — with the **Training Engine** being the most mature and battle-tested part of the codebase.

<p align="center">
  <img src="doc/figures/plasticity_mesh_sequence.png" alt="Spatiotemporal elastoplastic billet deformation sequence under rigid punch-die indentation" width="100%" />
  <br />
  <em>The main benchmark behind this project: predicting the full 2D elastoplastic displacement field u(x, y, t) as a rigid curved die indents a deformable billet across 20 time increments.</em>
</p>

---

## Features

### Training Engine

- **Custom batching:**  
  Decide how your data is packed, normalized, and reconstructed for any architecture (e.g., surface/volume batches or standard grids) without ever touching the training loop.
- **Swappable models:**  
  Switch between different surrogate architectures like SMART or uPDEt-KNN — or plug in your own — in a single line.
- **Flexible optimization:**  
  Freely combine optimizers (such as `AdamW` or `Lion`) with orthogonal staged learning rate scheduling (`SequentialLRScheduler` pairing `LRPolicy` × `Budget` across epochs, steps, pure wall-clock time, or FLOPs), composable/budget-aware `KillSwitch` guards, and opt-in rollback safeguards.
- **Automated & hands-off runs:**  
  Keep long runs safe and effortless with automatic checkpointing, smart early-stopping guards, and YAML-driven parameter sweeps.
- **Live & persistent telemetry:**  
  Track progress right in your terminal with a live progress bar, save clean metric logs to disk, or do both at once.

### Data Engine

- **Flexible data loading:**  
  Bring in raw simulation files from whatever format your solver exports (such as MATLAB `.mat` files) without coupling I/O to the rest of the pipeline.
- **Physics separated from ML formulation:**  
  Clean up your simulation data once, then reshape it however your experiment needs — like unrolling full time trajectories or keeping only the final state.
- **Leak-free splits & statistics:**  
  Split data cleanly at the simulation level and compute normalization statistics strictly on the training set so validation and test stay completely untouched.
- **Ready-to-train exports:**  
  Automatically sanity-check your splits for corrupted values and save them to disk alongside their scaling stats.

### Evaluation Engine

- **One benchmark for every model:**  
  Evaluate any trained checkpoint through the exact same pipeline, so comparing architectures is always apples-to-apples.
- **Back to real physical units:**  
  Automatically invert normalization so every error and plot is reported in meaningful engineering units rather than scaled tensors.
- **Accuracy & physical sanity checks:**  
  Go beyond standard error metrics (like relative $L_2$) by checking whether predictions actually respect physical constraints, such as non-penetration at a contact boundary.
- **Hardware & speedup profiling:**  
  Measure inference time, GPU memory usage, and how much faster your surrogate runs compared to a traditional FEM solver.
- **Automatic reports & visuals:**  
  Generate readable summaries, training curves, and comparison plots straight from your checkpoints and logs.

<p align="center">
  <img src="doc/figures/updet_evaluation_contours.png" alt="uPDEt-KNN surrogate verification against ABAQUS ground truth on deformed elastoplastic mesh" width="100%" />
  <br />
  <em>Example output produced automatically by <code>EvaluationEngine</code>: ABAQUS ground truth, surrogate prediction, and spatial error map on the deformed billet.</em>
</p>

<p align="center">
  <img src="doc/figures/training_telemetry.png" alt="Automatic 4-panel training telemetry and optimization KPI dashboard" width="90%" />
  <br />
  <em>Automatic 4-panel training KPI dashboard generated from <code>training_metrics.jsonl</code>.</em>
</p>

---

## Parametric Sweep Showcase

To illustrate how a full multi-run study is configured declaratively in this framework, the example below sets up a **3-model parametric sweep (`SMART`) on DrivAerML 3D** — varying **2 architectural parameters** (`latent_dim`, `num_blocks`) at matched ~15M capacity while keeping **25 shared parameters** fixed under an **18 h `warmup_cosine` `WallClockBudget` scheduler**, automatic `WallClockKillSwitch`, and `RollbackWeightSafeguard`:

<p align="center">
  <img src="doc/figures/drivaer_sweep_example.png" alt="Example parametric sweep configuration for 3 SMART models on DrivAerML 3D with an 18h warmup-cosine wall-clock scheduler and KillSwitch" width="100%" />
  <br />
  <em>Declarative YAML sweep workflow: shared 18 h <code>WallClockBudget</code> LR profile with <code>WallClockKillSwitch</code> (left) mapped directly to a single reproducible <code>sweep_config.yaml</code> (right).</em>
</p>

> [!NOTE]
> This sweep configuration is launched via the YAML runner script (which wires components internally through factories), but training runs can also be instantiated directly in Python via constructors using **Dependency Injection** — see [Programmatic Instantiation (Python API)](#programmatic-instantiation-python-api) below.

---

## Installation

### Prerequisites

- **Python 3.10+** and **PyTorch 2.0+**
- A CUDA-capable GPU is recommended for training, though CPU execution and PyTorch SDPA fallback work out of the box.

### 1. Clone the repository (including submodules)

The `SMART` reference implementation is included as a Git submodule under `external/smart`, so clone with `--recurse-submodules`:

```bash
git clone --recurse-submodules https://github.com/ABaltanas/TransformerSurrogatesPDEs-GuidedResearch.git
cd TransformerSurrogatesPDEs-GuidedResearch
```

If you already cloned the repository without submodules, pull them in with:

```bash
git submodule update --init --recursive
```

### 2. Set up a virtual environment & install dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Architecture-specific dependencies:**
> - **`SMART`:** Works directly with `requirements.txt` and the initialized `external/smart` submodule. It does **not** require `balltree`, `torch_cluster`, or `flash-attn`.
> - **`PLT` (`Point-Set Local Transformer`):** Works directly with `requirements.txt` and the vendored `external/PLT/src` package. It does **not** require `balltree`, `torch_cluster`, or `flash-attn` (and optionally accelerates fused CSR attention via Triton when available on CUDA).
> - **`uPDEt-KNN`:** `PointCloudModel.prepare_tree` requires the compiled **`balltree`** native C++/CUDA extension (`build_balltree_with_rotations`, installed for your local PyTorch/CUDA build). `torch_cluster` is optional (accelerates k-NN unpooling; a pure-PyTorch fallback is built in), and FlashAttention (`flash-attn`) is optional (`UPDEtModelWrapper` defaults to `--attention_backend auto` and cleanly falls back to PyTorch's native SDPA whenever FlashAttention or an Ampere+ GPU is not available).

### 3. Verify the setup

```bash
pytest -q
```

---

## Quickstart & Ready-to-Run Scripts

### CLI Entry Points

If you prefer running things straight from the CLI or want minimal end-to-end examples before wiring your own scripts, everything is ready under `scripts/`:

```bash
# 1. Preprocess raw MATLAB plasticity data into temporal splits
python scripts/preprocess_dataset.py \
    --raw_path data/raw/plasticity-V1/plasticity/plas_N987_T20.mat \
    --output_dir data/processed/ds_plasticity_temporal \
    --temporal

# 2. Run a minimal (~130-line) didactic training walkthrough
python scripts/training/examples/train_smart_temporal_minimal.py

# 3. Preview a YAML-configured parametric sweep without allocating GPU memory
python scripts/training/runners/updet/run_parametric_study_temporal.py \
    --config scripts/training/runners/updet/config/sweep_config.yaml --dry_run

# 4. Evaluate a trained checkpoint and generate reports & contour figures
python scripts/evaluate_model.py \
    --model_name SMART \
    --model_dir models/<experiment> \
    --data_dir data/processed/ds_plasticity_temporal
```

For the complete list of runners, YAML sweep templates, dataset analysis utilities, and minimal examples, check [`scripts/README.md`](scripts/README.md), [`scripts/training/examples/README.md`](scripts/training/examples/README.md), and the detailed reference in [`doc/scripts.md`](doc/scripts.md).

### Programmatic Instantiation (Python API)

Every engine is assembled via **Dependency Injection** — pick your strategies and inject them directly into the engine constructor (see [Architecture](#architecture) below for the full strategy breakdown and UML diagrams).

#### How to instantiate `DatasetEngine`

This example builds a full preprocessing pipeline for the raw Geo-FNO plasticity MATLAB dataset (`plas_N987_T20.mat`): importing with `MatlabImporter`, cleaning coordinates and unpacking physical fields via `PlasticitySetup`, unrolling all 20 timesteps including $t_0$ (`TemporalTrajectoryModeler`), splitting at the simulation level into 900/7/80 train/val/test trajectories (`DatasetSplitter`), computing train-only normalization statistics (`DatasetNormalizer`), and exporting verified `.npz` splits plus `statistical_data.json` (`NpzExporter`).

```python
from pathlib import Path

from src.data import (
    DatasetEngine,
    exporters,
    importers,
    modelers,
    normalizer,
    setups,
    splitter,
)

engine = DatasetEngine(
    importer=importers.MatlabImporter(),
    cleaner=setups.PlasticitySetup(),
    modeler=modelers.TemporalTrajectoryModeler(include_initial_step=True),
    splitter=splitter.DatasetSplitter(),
    normalizer=normalizer.DatasetNormalizer(),
    exporter=exporters.NpzExporter(),
)

artifacts = engine.process(
    raw_path=Path("data/raw/plasticity-V1/plasticity/plas_N987_T20.mat"),
    output_dir=Path("data/processed/ds_plasticity_temporal"),
    split_ratios=(18000, 140, 1600),  # 900 / 7 / 80 simulations x 20 timesteps
)
```

#### How to instantiate `TrainingEngine`

This example trains a `SMARTModelWrapper` surrogate (`latent_dim=128`, 5 blocks — swappable in one line for `UPDEtModelWrapper`) on the die-indentation surface/volume dataset (`DieDatasetSurfVolBatchLoader`, `batch_size=16`) for 200 epochs with `RelativeL2LossEngine`, the `Lion` optimizer (`lr=1e-4` → `min_lr=1e-6`) using a `warmup_cosine` LR schedule, a `CompositeKillSwitch` (NaN/divergence + convergence-rate early stopping), atomic checkpointing (`TorchCheckpointHandler`), and combined terminal + JSONL logging (`CompositeTelemetryLogger`).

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

# Swap between SMART and uPDEt-KNN in a single line:
model = wrappers.SMARTModelWrapper(
    config={"latent_dim": 128, "num_blocks": 5, "parameter_channels": 1}
)
# model = wrappers.UPDEtModelWrapper(
#     config={"dim": [256], "num_layers": [4], "num_heads": [8], "ball_size": [128], "strides": []}
# )

kill_switch = optimizers.CompositeKillSwitch([
    optimizers.NaNOrDivergenceKillSwitch(),
    optimizers.ConvergenceRateKillSwitch(window_size=12, min_rate=0.002, patience=3, min_epochs=35),
])

opt = optimizers.OptimizerFactory.create(
    optimizer_type="lion",  # or "adamw"
    model_parameters=model.parameters(),
    lr=1e-4,
    min_lr=1e-6,
    scheduler_type="warmup_cosine",
    epochs=200,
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

summary = engine.train(epochs=200, device=torch.device("cuda"))
```

#### How to instantiate `EvaluationEngine`

This example benchmarks a saved checkpoint (`best_model.pt`) on the held-out temporal test split: running batched inference (`BatchedInferenceRunner`), inverting normalization back to physical millimeters (`StatisticalDenormalizer`), computing field and Sobolev metrics (`PlasticityMetricsCalculator`), checking rigid-die non-penetration within a `0.05 mm` tolerance (`DiePenetrationValidator`), profiling inference latency and GPU memory (`HardwareProfiler` with 5 warmup / 20 timed runs), analyzing `training_metrics.jsonl` (`TrainingTelemetryAnalyzer`), and exporting both JSON and Markdown reports (`CompositeReportExporter`).

```python
from pathlib import Path
import torch

from src.evaluation import (
    EvaluationEngine,
    denormalizer,
    exporters,
    metrics,
    profiler,
    runner,
    training_history,
    validators,
)

eval_engine = EvaluationEngine(
    runner=runner.BatchedInferenceRunner(),
    denormalizer=denormalizer.StatisticalDenormalizer(),
    metrics_calc=metrics.PlasticityMetricsCalculator(),
    validator=validators.DiePenetrationValidator(tolerance_mm=0.05),
    profiler=profiler.HardwareProfiler(warmup_runs=5, timing_runs=20),
    exporter=exporters.CompositeReportExporter(),
    training_analyzer=training_history.TrainingTelemetryAnalyzer(),
)

report = eval_engine.evaluate(
    model=model_wrapper,
    checkpoint_path=Path("models/demo/best_model.pt"),
    batch_loader=batch_loader,
    stats_path=Path("data/processed/ds_plasticity_temporal/statistical_data.json"),
    output_dir=Path("results/TrainingAnalysis/demo"),
    device=torch.device("cuda"),
)
```

---

## Architecture

The guiding philosophy of this framework is to stay as **modular** as possible. To achieve that, every subsystem follows an **Orchestrator–Strategy pattern** built on **Dependency Injection**: an engine orchestrator defines the high-level lifecycle, while all domain-specific work is delegated to interchangeable strategies injected through its constructor.

> [!TIP]
> **Complete Interactive Diagrams (UML & End-to-End):** Every engine is documented with full **Mermaid UML diagrams** (rendered natively on GitHub), plus a full [**End-to-End Framework Overview Diagram**](doc/architecture/overview_diagram.md) showing how all three pipelines connect on disk.

| Engine | UML Diagrams (Click to View) | Architecture Spec & Component Catalog |
| :--- | :--- | :--- |
| **Training Engine** | [**Class Diagram**](doc/architecture/training_engine/UMLdiagrams/class_diagram.md) · [**State Diagram**](doc/architecture/training_engine/UMLdiagrams/state_diagram.md) · [**Sequence Diagram**](doc/architecture/training_engine/UMLdiagrams/sequence_diagram.md) | [Architecture](doc/architecture/training_engine/architecture.md) · [Components](doc/architecture/training_engine/components.md) |
| **Data Engine** | [**Pipeline & Class Diagram**](doc/architecture/data_engine/UMLdiagrams/class_diagram.md) | [Architecture](doc/architecture/data_engine/architecture.md) · [Components](doc/architecture/data_engine/components.md) |
| **Evaluation Engine** | [**Class Diagram**](doc/architecture/evaluation_engine/UMLdiagrams/class_diagram.md) | [Architecture](doc/architecture/evaluation_engine/architecture.md) · [Components](doc/architecture/evaluation_engine/components.md) |

---

### Training Engine

```mermaid
flowchart LR
    DATA[("train / val.npz")] --> BATCH["BatchLoader"]
    BATCH --> MODEL["ModelWrapper<br>(SMART | uPDEt)"]
    MODEL --> LOSS["LossEngine"]
    LOSS --> OPT["Optimizer &<br>KillSwitch"]
    OPT -->|"Next epoch"| BATCH
    OPT -.-> OUT[("best_model.pt<br>+ metrics.jsonl")]
```

`TrainingEngine` orchestrates the full training and validation lifecycle through **6 top-level strategies**, where each strategy may use its own sub-patterns internally (such as **Adapter** for `ModelWrapper`, **Template Method** for `SurfVolBatchLoader`, **Factory + Bridge + Strategy** for `Optimizer`, and **Composite** for `KillSwitch` and `TelemetryLogger`):

1. **`BatchLoader`** (`DieDatasetSurfVolBatchLoader`, `StandardBatchLoader`, etc.)  
   Builds train/val/test `DataLoader`s, collates samples into a typed batch contract (`SurfVolBatch` or `dict`), and reconstructs model outputs back into the dataset's canonical field layout.
2. **`ModelWrapper`** (`SMARTModelWrapper`, `UPDEtModelWrapper`, etc.)  
   Wraps each neural architecture behind a common interface and declares `EXPECTED_BATCH_TYPE`, validated fail-fast against the `BatchLoader` at startup.
3. **`LossEngine`** (`RelativeL2LossEngine`, `MSELossEngine`, `CompositePhysicsLossEngine`, etc.)  
   Computes the differentiable objective for backpropagation along with per-component metric breakdowns.
4. **`Optimizer`** (`OptimizerController`, `OptimizerFactory`, `Lion`, `KillSwitch` guards, etc.)  
   Handles gradient clipping, parameter updates, learning rate schedules, and automated health/stopping checks.
5. **`CheckpointHandler`** (`TorchCheckpointHandler`)  
   Saves and loads checkpoints atomically, tracks the best validation model, and prunes old snapshots.
6. **`TelemetryLogger`** (`CliProgressMonitor`, `JsonMetricsLogger`, `CompositeTelemetryLogger`)  
   Observes batch and epoch events to display live progress and persist metrics.

> [!NOTE]
> **UML Diagrams for `TrainingEngine`:**  
> [**View UML Class Diagram**](doc/architecture/training_engine/UMLdiagrams/class_diagram.md) · [**View UML State Diagram**](doc/architecture/training_engine/UMLdiagrams/state_diagram.md) · [**View UML Sequence Diagram**](doc/architecture/training_engine/UMLdiagrams/sequence_diagram.md)

- **Exhaustive architecture & code walkthrough:**  
  [`doc/architecture/training_engine/architecture.md`](doc/architecture/training_engine/architecture.md) (deep dives: [SMARTModelWrapper](doc/architecture/training_engine/model_wrappers/SMARTModelWrapper.md) · [UPDEtModelWrapper](doc/architecture/training_engine/model_wrappers/UPDEtModelWrapper.md) · [SurfVolBatchLoader](doc/architecture/training_engine/batch_loaders/SurfVolBatchLoader.md) · [OptimizerController](doc/architecture/training_engine/optimizers/OptimizerController.md))
- **Catalog of all injectable components per strategy:**  
  [`doc/architecture/training_engine/components.md`](doc/architecture/training_engine/components.md) *(auto-synced from `src/`)*

---

### Data Engine

```mermaid
flowchart LR
    RAW[("Raw .mat")] --> IMP["Import &<br>Clean"]
    IMP --> MOD["Model &<br>Split"]
    MOD --> NORM["Normalize<br>(train-only)"]
    NORM --> EXP[("train / val / test.npz<br>+ stats.json")]
```

`DatasetEngine` runs a clean, zero-leakage preprocessing pipeline built around **6 top-level strategies** (including **Composite** chaining for task modelers):

1. **`FormatImporter`** (`MatlabImporter`, etc.)  
   Opens raw simulation files from disk and loads their arrays into a raw NumPy dictionary.
2. **`PhysicalSetup`** (`PlasticitySetup`, etc.)  
   Cleans solver inconsistencies (such as flipped coordinate axes) and unpacks arrays into clearly named physical fields.
3. **`DatasetModeler`** (`TemporalTrajectoryModeler`, `ConsiderOnlyFinalStepModeler`, `CompositeModeler`, optional)  
   Reshapes or slices the clean physical simulation into the specific ML task formulation you want to train on.
4. **`DatasetSplitter`** (`DatasetSplitter`)  
   Slices the modeled dataset into `train`, `val`, and `test` partitions without leaking trajectories across splits.
5. **`DatasetNormalizer`** (`DatasetNormalizer`)  
   Computes global and per-channel scaling statistics (`mean`, `std`, `min`, `max`) strictly on `splits["train"]`.
6. **`FormatExporter`** (`NpzExporter`, etc.)  
   Validates all arrays for `NaN`/`Inf` values and writes `train.npz`, `val.npz`, `test.npz`, and `statistical_data.json` to disk.

> [!NOTE]
> **UML Diagram for `DatasetEngine`:**  
> [**View UML Pipeline & Class Diagram**](doc/architecture/data_engine/UMLdiagrams/class_diagram.md)

- **Exhaustive architecture & worked walkthrough:**  
  [`doc/architecture/data_engine/architecture.md`](doc/architecture/data_engine/architecture.md)
- **Catalog of all injectable components per strategy:**  
  [`doc/architecture/data_engine/components.md`](doc/architecture/data_engine/components.md) *(auto-synced from `src/`)*

---

### Evaluation Engine

```mermaid
flowchart LR
    IN[("best_model.pt<br>+ test.npz")] --> INF["Inference &<br>Denormalize (mm)"]
    INF --> MET["Metrics &<br>Contact Check"]
    INF --> PROF["Profiler &<br>KPI Curves"]
    MET --> OUT[("Reports &<br>Plots")]
    PROF --> OUT
```

`EvaluationEngine` benchmarks any trained surrogate on held-out test data using **7 top-level strategies** (sharing the same `BatchLoader` contract validation as `TrainingEngine`, plus **Composite** report export):

1. **`InferenceRunner`** (`BatchedInferenceRunner`, etc.)  
   Runs `eval()` inference under `torch.no_grad()` over the test split and uses `BatchLoader.reconstruct_predictions(...)` to recover full fields.
2. **`Denormalizer`** (`StatisticalDenormalizer`, etc.)  
   Transforms normalized predictions and targets back to real physical units (millimeters) using `statistical_data.json`.
3. **`PhysicalMetricsCalculator`** (`PlasticityMetricsCalculator`, etc.)  
   Computes physical accuracy metrics (global Rel-$L_2$, joint 4-channel Rel-$L_2$, max pointwise error, surface/volume breakdown, and Sobolev $H^1$ semi-norm).
4. **`FeasibilityValidator`** (`DiePenetrationValidator`, etc.)  
   Verifies hard physical constraints (such as rigid-die non-penetration tolerance) and reports violation statistics.
5. **`BenchmarkProfiler`** (`HardwareProfiler`, etc.)  
   Performs warm-up passes and measures inference latency, peak GPU memory, parameter counts, and speedup vs. reference FEM.
6. **`TrainingHistoryAnalyzer`** (`TrainingTelemetryAnalyzer`, optional)  
   Parses `training_metrics.jsonl` to compute convergence KPIs, export `training_history.csv`, and plot training curves.
7. **`ReportExporter`** (`CompositeReportExporter`, `MarkdownReportExporter`, `JsonReportExporter`)  
   Writes structured JSON and human-readable Markdown benchmark summaries to disk.

> [!NOTE]
> **UML Diagram for `EvaluationEngine`:**  
> [**View UML Class Diagram**](doc/architecture/evaluation_engine/UMLdiagrams/class_diagram.md)

- **Exhaustive architecture & worked walkthrough:**  
  [`doc/architecture/evaluation_engine/architecture.md`](doc/architecture/evaluation_engine/architecture.md) (and exact error metric definitions in [`doc/architecture/evaluation_engine/error_metrics.md`](doc/architecture/evaluation_engine/error_metrics.md))
- **Catalog of all injectable components per strategy:**  
  [`doc/architecture/evaluation_engine/components.md`](doc/architecture/evaluation_engine/components.md) *(auto-synced from `src/`)*

---

## Repository Structure

```text
├── src/
│   ├── data/                       # DatasetEngine & pluggable preprocessing strategies
│   ├── training/                   # TrainingEngine, SurfVolBatch, wrappers, losses, optimizers, loggers
│   └── evaluation/                 # EvaluationEngine, physical metrics, contact validator, profiler
├── scripts/
│   ├── preprocess_dataset.py       # DatasetEngine CLI
│   ├── evaluate_model.py           # Unified SMART / uPDEt evaluator CLI
│   ├── generate_component_docs.py  # AST-based SSOT generator/checker for components.md
│   ├── training/
│   │   ├── examples/               # Minimal didactic SMART & uPDEt walkthroughs
│   │   └── runners/                # Production CLI trainers & YAML sweep orchestrators
│   ├── dataset_analysis/           # Continuum mechanics diagnostics & sample visualizers
│   └── plotting/                   # Literature benchmark plotting utilities
├── doc/
│   ├── architecture/
│   │   ├── README.md               # System-wide DI overview & namespace import guide
│   │   ├── overview_diagram.md     # End-to-end 3-engine workflow diagram
│   │   ├── data_engine/            # architecture.md, components.md, UMLdiagrams/ (class)
│   │   ├── training_engine/        # architecture.md, components.md, UMLdiagrams/ (class, state, sequence)
│   │   │   ├── batch_loaders/      # SurfVolBatchLoader deep dive
│   │   │   ├── model_wrappers/     # SMARTModelWrapper & UPDEtModelWrapper deep dives
│   │   │   └── optimizers/         # OptimizerController, Factory & KillSwitch deep dive
│   │   └── evaluation_engine/      # architecture.md, components.md, error_metrics.md, UMLdiagrams/ (class)
│   ├── figures/                    # Curated visual showcase figures
│   └── scripts.md                  # Detailed per-script internal reference
├── external/
│   ├── smart/                      # SMART official implementation (Git submodule)
│   └── updet/                      # uPDEt-KNN PointCloudModel & SDPA fallback modules
├── tests/                          # Unit, contract, SDPA parity, sweep, and doc-sync tests
└── data/ · models/ · results/      # Gitignored local workspaces
```

---

## References & Acknowledgments

- **SMART:**  
  J. Hagnberger & M. Niepert, *SMART: Scalable Mesh-free Aerodynamic Simulations from Raw Geometries using a Transformer-based Surrogate Model* ([arXiv:2601.18707](https://arxiv.org/abs/2601.18707) · [GitHub](https://github.com/jhagnberger/smart))
- **uPDEt:**  
  *Universal PDE Transformer* (`PointCloudModel` with k-NN unpooling and hierarchical ball-tree attention)
- **Geo-FNO Plasticity Benchmark:**  
  Z. Li et al., *Fourier Neural Operator with Learned Deformations for PDEs on General Geometries* ([GitHub](https://github.com/neuraloperator/Geo-FNO))
- **Lion Optimizer:**  
  X. Chen et al., *Symbolic Discovery of Optimization Algorithms* ([arXiv:2302.06675](https://arxiv.org/abs/2302.06675))

Developed as part of a Guided Research project at the **Technical University of Munich (TUM)** — *Chair of Physics-based Simulation*.

---

## License

The original framework code, scripts, tests, and documentation in this repository (`src/`, `scripts/`, `tests/`, `doc/`) are released under the [MIT License](LICENSE).

Third-party implementations under `external/` remain governed by their respective upstream licenses:
- **`external/smart`** (Git submodule): [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
- **`external/updet`**: Reference implementation subject to its respective upstream terms.

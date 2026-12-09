# Data Architecture: `DatasetEngine`

[`DatasetEngine`](../../../src/data/engine.py) orchestrates raw-simulation ingestion, physical structuring, task formulation, zero-leakage splitting, normalization, and disk export through **6 pluggable strategies** (**Composition over Inheritance**, Strategy + Composite patterns).

---

## Navigation

| Resource | Purpose |
| :--- | :--- |
| [UMLdiagrams/class_diagram.md](./UMLdiagrams/class_diagram.md) | End-to-end pipeline flowchart & UML Class Diagram |
| [components.md](./components.md) | Auto-synced catalog of all concrete strategies (`src/data/`) & copy-paste snippet |
| [`scripts/preprocess_dataset.py`](../../../scripts/preprocess_dataset.py) | CLI entry point |

---

## The 6 Pipeline Strategies

`DatasetEngine` runs a fixed 6-step pipeline. Each step has one clear job, so when you bring a new dataset you can check—step by step—whether an existing strategy in [components.md](./components.md) already works for you or if you need to write a new one.

### 1. `FormatImporter` (`importer`) — `Path` $\rightarrow$ Raw `Dict[str, np.ndarray]`
Only reads a file format from disk into memory. It does not rename, reshape, or touch the physics.
- **Responsibilities:**
  - Find and open the raw file or folder on disk.
  - Load the raw arrays into a Python dictionary just as they are stored in the file.
  - Drop internal file-format metadata and check that the expected raw keys exist.

### 2. `PhysicalSetup` (`cleaner`) — Raw `Dict` $\rightarrow$ Physical `Dict[str, np.ndarray]`
Answers **"what actually happened in the simulation?"** You write this once per dataset, regardless of what ML model you plan to train later.
- **Responsibilities:**
  - Fix inconsistencies from the simulation software so the geometry and coordinates make physical sense.
  - Unpack raw arrays into clearly named physical fields while keeping all simulation information intact.
  - Build any shared physical grids needed to describe the simulation, such as a normalized time axis.

### 3. `DatasetModeler` (`modeler`, optional) — Physical `Dict` $\rightarrow$ Task-Modeled `Dict[str, np.ndarray]`
Answers **"how do I turn that clean simulation into my ML problem?"** You swap this between experiments on the same dataset without touching `PhysicalSetup`, or leave it as `None` to use the physical data as-is.
- **Responsibilities:**
  - Reshape or slice the clean physical data to define what a single training example looks like.
  - Repeat static inputs and attach any extra conditioning inputs or tracking IDs required by the task.
  - Chain multiple task transformations in order when a single step is not enough.

### 4. `DatasetSplitter` (`splitter`) — Modeled `Dict` $\rightarrow$ `{"train", "val", "test"}`
Splits the dataset into `train`, `val`, and `test` partitions along the sample axis.
- **Responsibilities:**
  - Check that the requested split sizes are valid and fit inside the total number of samples.
  - Slice every per-sample array along axis `0` into separate `train`, `val`, and `test` groups.
  - Copy global arrays that are shared across the whole dataset into all three splits unchanged.

### 5. `DatasetNormalizer` (`normalizer`) — `splits["train"]` $\rightarrow$ `statistical_data`
Measures scaling statistics from the training data only, without modifying the arrays themselves.
- **Responsibilities:**
  - Read only `splits["train"]` so no information leaks from validation or test data.
  - Compute global and per-channel summary numbers for every numeric array so models and denormalizers can scale consistently later.

### 6. `FormatExporter` (`exporter`) — `(splits, statistical_data)` $\rightarrow$ Disk Files
Checks the final data for corruption and saves everything to disk in the format your training loader expects.
- **Responsibilities:**
  - Check every numeric array in every split for invalid values before writing anything.
  - Save the `train`, `val`, and `test` splits together with the scaling statistics to disk.
  - Confirm that every output file was created and is not empty.

---

## Worked Example: 2D Forging Simulations

**What we start with:** We have a MATLAB file (`plas_N987_T20.mat`) containing `987` metal-forging simulations exported from Abaqus. Inside, `'input'` has shape `(987, 101)` (the shape of the top die pressing down) and `'output'` has shape `(987, 101, 31, 20, 4)`—meaning `987` simulations, a `101 × 31` mesh of points, `20` timesteps, and `4` values per point `[X, Y, u_x, u_y]`. On top of that, Abaqus saved the horizontal $x$-axis backwards, running from `+0.35` down to `-49.65`.

**What we want at the end:** Clean `train.npz`, `val.npz`, and `test.npz` files plus a `statistical_data.json` file computed only on `train`. Instead of feeding whole 20-step movies `(987, 101, 31, 20, C)`, we want each individual timestep to be its own training example—turning `987` simulations into `19,740` 4D examples `(19740, 101, 31, C)` so a model can predict deformation at any time $t^* \in [0, 1]$. Those examples are then split by whole simulation into `18,000` train (`900 × 20`), `140` val (`7 × 20`), and `1,600` test (`80 × 20`) samples so all 20 frames of any simulation stay in the same split with zero leakage.

Here is how each responsibility plays out for this exact dataset:

### 1. `FormatImporter` (`MatlabImporter`)
- Finds and opens `plas_N987_T20.mat` from the given file path or folder.
- Loads its variables straight into memory as a raw dictionary: `'input'` `(987, 101)` and `'output'` `(987, 101, 31, 20, 4)`.
- Drops MATLAB's internal `__header__`, `__version__`, and `__globals__` entries and checks that `'input'` and `'output'` are present.

### 2. `PhysicalSetup` (`PlasticitySetup`)
- Detects that the $x$-axis runs backwards (`+0.35` down to `-49.65`) and flips axis `1` of `'output'` so the mesh goes cleanly left-to-right.
- Unpacks `'output'` into named physical tensors: deformed `coords` `(987, 101, 31, 20, 2)`, `displacements` `(987, 101, 31, 20, 2)`, full `target_all` `(987, 101, 31, 20, 4)`, undeformed `coords_initial` at $t = 0$ `(987, 101, 31, 2)`, and pairs the top-edge $x$ coordinates with `'input'` to build `die_boundary` `(987, 101, 2)`.
- Builds the shared 1D `time_steps` vector of `20` evenly spaced values from `0.0` to `1.0`.

### 3. `DatasetModeler` (`TemporalTrajectoryModeler`)
- Unrolls the `20` timesteps of every simulation along axis `0`, turning `987` 5D trajectories `(987, 101, 31, 20, C)` into `19,740` 4D examples `(19740, 101, 31, C)` (if we instead wanted static final-state prediction, we would swap in `ConsiderOnlyFinalStepModeler` to keep only $t = -1$ and stay at `987` examples).
- Repeats `coords_initial` and `die_boundary` `20` times per simulation, and attaches `time_params` `(19740, 1)` with $t^* \in [0, 1]$, `simulation_idx` `(19740, 1)`, and `time_step_idx` `(19740, 1)`.
- Only one modeler is needed here, so no chaining is required.

### 4. `DatasetSplitter` (`DatasetSplitter`)
- Checks that the requested split counts (`18000`, `140`, `1600` — i.e., `900`, `7`, and `80` simulations × `20` timesteps) are positive and fit within `19,740`.
- Slices every `(19740, ...)` array sequentially along axis `0` into `train` (`0:18000`), `val` (`18000:18140`), and `test` (`18140:19740`), keeping all 20 frames of each simulation inside the same split.
- Copies the 1D `time_steps` vector unchanged into `train`, `val`, and `test`.

### 5. `DatasetNormalizer` (`DatasetNormalizer`)
- Reads only `splits["train"]` (the first `900` simulations) and never touches `val` or `test`.
- Computes global `mean`, `std`, `min`, and `max` for every numeric array, plus per-channel stats along the last axis—giving separate numbers for $u_x$ and $u_y$ in `displacements`, and for $X, Y, u_x, u_y$ in `target_all`.

### 6. `FormatExporter` (`NpzExporter`)
- Scans every numeric array in `train`, `val`, and `test` and stops with an error if any `NaN` or `Inf` value is found.
- Saves compressed `train.npz`, `val.npz`, and `test.npz` files along with `statistical_data.json` into the output folder.
- Checks that all four files exist on disk and are non-empty before returning their paths.

---

## Core Design Decisions

1. **Physical Reality vs. Task Formulation:** `PhysicalSetup` (`PlasticitySetup`) extracts the faithful 5D continuum trajectory `(N_sims, 101, 31, 20, 2)` and fixes non-monotonic horizontal coordinates. Problem-specific transformations (unrolling 20 steps into 4D time-conditioned samples via `TemporalTrajectoryModeler`, or slicing only $t=-1$ via `ConsiderOnlyFinalStepModeler`) live in `DatasetModeler` and can be chained via `CompositeModeler`.
2. **Zero Data Leakage:** `DatasetSplitter` partitions strictly at the **simulation level** (900 Train / 7 Val / 80 Test) so no trajectory shares timesteps across splits. `DatasetNormalizer` computes scaling statistics (`mean`, `std`, `min`, `max`) exclusively on `splits["train"]`.
3. **Output Artifacts:** `NpzExporter` writes `train.npz`, `val.npz`, `test.npz`, and `statistical_data.json` containing initial mesh coordinates, die boundary contours, displacement targets, and (for temporal datasets) normalized `time_params` $t^* \in [0, 1]$ and `simulation_idx`.

---

## Quick Instantiation

> **Runnable Script:** See [`scripts/preprocess_dataset.py`](../../../scripts/preprocess_dataset.py) (full catalog in [`scripts/README.md`](../../../scripts/README.md)).

```python
from src.data import DatasetEngine, exporters, importers, modelers, normalizer, setups, splitter

engine = DatasetEngine(
    importer=importers.MatlabImporter(),
    cleaner=setups.PlasticitySetup(),
    modeler=modelers.TemporalTrajectoryModeler(include_initial_step=True),
    splitter=splitter.DatasetSplitter(),
    normalizer=normalizer.DatasetNormalizer(),
    exporter=exporters.NpzExporter(),
)
```

# Repository Scripts Reference (`scripts/`)

This document catalogs every executable CLI script and configuration template under [`scripts/`](../scripts/) and details what each file contains internally: the orchestrators and strategies it wires from [`src/`](../src/), its helper classes/functions, key CLI parameters, and output artifacts.

For architectural specifications of the underlying engines, see [`doc/architecture/README.md`](./architecture/README.md).

---

## Directory Layout & Workflow Map

```text
scripts/
├── preprocess_dataset.py                       # 1. Raw .mat -> DatasetEngine -> .npz splits + statistical_data.json
├── evaluate_model.py                           # 3. Checkpoint -> EvaluationEngine -> reports, metrics & rollout plots
├── generate_component_docs.py                  # AST doc-sync tool for doc/architecture/*/components.md
├── dataset_analysis/                           # Physical & statistical diagnostics on processed .npz splits
│   ├── plot_random_samples.py
│   ├── generate_analysis_temporal.py
│   └── generate_analysis_onlyFinalStep.py
├── training/
│   ├── examples/                               # Minimal (~130-line) didactic TrainingEngine walkthroughs
│   │   ├── README.md
│   │   ├── train_smart_temporal_minimal.py
│   │   └── train_updet_temporal_minimal.py
│   └── runners/                                # 2. Production CLI trainers & YAML sequential sweep runners
│       ├── smart/
│       │   ├── train_smart_final_step.py
│       │   ├── train_smart_temporal.py
│       │   ├── run_parametric_study_temporal.py
│       │   └── config/sweep_config.yaml
│       └── updet/
│           ├── train_updet_final_step.py
│           ├── train_updet_temporal.py
│           ├── run_parametric_study_temporal.py
│           └── config/sweep_config.yaml
└── plotting/
    └── plot_figure3_benchmark_with_smart.py    # Literature comparison bar chart (PLT Fig. 3 replication)
```

---

## Quick Index

| Category | File | Engine / Core Target | Summary |
| :--- | :--- | :--- | :--- |
| **Preprocessing** | [`preprocess_dataset.py`](../scripts/preprocess_dataset.py) | `DatasetEngine` | Converts raw MATLAB `.mat` plasticity simulations into `.npz` splits and `statistical_data.json`. |
| **Evaluation** | [`evaluate_model.py`](../scripts/evaluate_model.py) | `EvaluationEngine` | Unified post-training benchmark CLI for `SMART` and `uPDEt-KNN` plus contour/trajectory plots. |
| **Doc Tooling** | [`generate_component_docs.py`](../scripts/generate_component_docs.py) | Python `ast` | Auto-generates (`--write`) and verifies (`--check`) DI component catalogs from `src/`. |
| **Minimal Examples** | [`train_smart_temporal_minimal.py`](../scripts/training/examples/train_smart_temporal_minimal.py) | `TrainingEngine` | ~125-line boilerplate-free `SMART` temporal training walkthrough. |
| **Minimal Examples** | [`train_updet_temporal_minimal.py`](../scripts/training/examples/train_updet_temporal_minimal.py) | `TrainingEngine` | ~130-line boilerplate-free `uPDEt-KNN` temporal training walkthrough. |
| **SMART Runners** | [`train_smart_final_step.py`](../scripts/training/runners/smart/train_smart_final_step.py) | `TrainingEngine` | Production CLI trainer for `SMARTModelWrapper` on static final-step (`t = -1`) data. |
| **SMART Runners** | [`train_smart_temporal.py`](../scripts/training/runners/smart/train_smart_temporal.py) | `TrainingEngine` | Production CLI trainer for time-conditioned `SMARTModelWrapper` trajectories ($t^* \in [0, 1]$). |
| **SMART Runners** | [`smart/run_parametric_study_temporal.py`](../scripts/training/runners/smart/run_parametric_study_temporal.py) | Subprocess Sweep | Sequential YAML/JSON hyperparameter sweep runner for temporal `SMART` with auto-resume & leaderboard. |
| **uPDEt Runners** | [`train_updet_final_step.py`](../scripts/training/runners/updet/train_updet_final_step.py) | `TrainingEngine` | Production CLI trainer for `UPDEtModelWrapper` on static final-step (`t = -1`) data. |
| **uPDEt Runners** | [`train_updet_temporal.py`](../scripts/training/runners/updet/train_updet_temporal.py) | `TrainingEngine` | Production CLI trainer for time-conditioned `UPDEtModelWrapper` with FlashAttention/SDPA checks. |
| **uPDEt Runners** | [`updet/run_parametric_study_temporal.py`](../scripts/training/runners/updet/run_parametric_study_temporal.py) | Subprocess Sweep | Sequential YAML/JSON sweep runner for `uPDEt-KNN` supporting nested hierarchical list sweeps. |
| **Dataset Analysis** | [`plot_random_samples.py`](../scripts/dataset_analysis/plot_random_samples.py) | NumPy / Matplotlib | Unopinionated random-sample visualizer with auto-detected 4D/5D formulation telemetry banners. |
| **Dataset Analysis** | [`generate_analysis_temporal.py`](../scripts/dataset_analysis/generate_analysis_temporal.py) | NumPy / Plotly | Full continuum-mechanics audit, 300-DPI figures, interactive HTML explorer, and study report for temporal splits. |
| **Dataset Analysis** | [`generate_analysis_onlyFinalStep.py`](../scripts/dataset_analysis/generate_analysis_onlyFinalStep.py) | NumPy / Matplotlib | Kinematic consistency checks and field visualizations for static final-step splits. |
| **Paper Plotting** | [`plot_figure3_benchmark_with_smart.py`](../scripts/plotting/plot_figure3_benchmark_with_smart.py) | Matplotlib | Replicates Figure 3 (Right) of the PLT paper comparing joint 4-channel Rel-$L_2$ against literature baselines. |

---

## 1. Core Pipeline Entry Points

### `scripts/preprocess_dataset.py`
Entry point for [`DatasetEngine`](./architecture/data_engine/architecture.md) that transforms raw Geo-FNO plasticity MATLAB data (`plas_N987_T20.mat`) into ready-to-train partitions.

- **What it contains:**
  - `parse_arguments()`: CLI flags `--raw_path`, `--output_dir`, `--train_count` (default `900`), `--val_count` (`7`), `--test_count` (`80`), and mutually exclusive formulation flags `--final_step_only` vs. `--temporal`.
  - `main()`: Instantiates and wires the 6 data strategies (`MatlabImporter`, `PlasticitySetup`, `DatasetSplitter`, `DatasetNormalizer`, `NpzExporter`, and the chosen `DatasetModeler`):
    - `--final_step_only` selects `ConsiderOnlyFinalStepModeler()` (`900 / 7 / 80` static samples).
    - `--temporal` selects `TemporalTrajectoryModeler(include_initial_step=True)` and multiplies split counts by $N_t = 20$ (`18,000 / 140 / 1,600` time-conditioned samples) so no simulation trajectory leaks across splits.
    - Omitting both leaves the native 5D tensor structure (`NoChangeModeler` default).
- **Outputs:** `train.npz`, `val.npz`, `test.npz`, and `statistical_data.json` under `--output_dir`.

---

### `scripts/evaluate_model.py`
Unified post-training benchmark CLI around [`EvaluationEngine`](./architecture/evaluation_engine/architecture.md) supporting both `SMART` and `uPDEt-KNN` (`--model_name {SMART, uPDEt}`).

- **What it contains:**
  - `PlasticityPartitionDataset`: `torch.utils.data.Dataset` loading `die_boundary`, `coords_initial`, `coords`, `displacements`, and optional `time_params`, `simulation_idx`, `time_step_idx` from `test.npz`.
  - `infer_training_params(...)`: Reconstructs the standardized run descriptor (`epochs_<E>_batch_<B>_lr_<LR>`) automatically from `parametros.txt` or `training_metrics.jsonl` when `--training_params` is omitted.
  - `build_model_wrapper(...)`: Instantiates either `SMARTModelWrapper` or `UPDEtModelWrapper` matching the checkpoint's architecture hyperparameters and auto-detected `parameter_channels` / `cond_dim`.
  - `plot_displacement_contours(...)` & `plot_temporal_trajectory_grid(...)`: High-resolution Matplotlib visualizers comparing ground-truth FEM vs. surrogate deformed meshes, displacement components, pointwise error maps, and multi-step temporal rollouts (`t*` progression across steps `0, 5, 10, 15, 19`).
  - `main()`: Wires `EvaluationEngine` with `BatchedInferenceRunner`, `StatisticalDenormalizer`, `PlasticityMetricsCalculator`, `DiePenetrationValidator`, `HardwareProfiler`, and `CompositeReportExporter` (plus `TrainingTelemetryAnalyzer`), executes evaluation in physical units (mm), renders contour/rollout PNGs unless `--no_plots` is set, and prints terminal KPI tables.
- **Outputs:** Written to `results/TrainingAnalysis/<dataset>/<ModelName>/<training_params>/<experiment>/`:
  - `evaluation_summary.md` & `evaluation_metrics.json`
  - `training_curves.png`, `training_history.csv`, & copied `training_metrics.jsonl`
  - `evaluation_contours*.png` & `evaluation_trajectory_*.png` (for temporal datasets)

---

### `scripts/generate_component_docs.py`
Zero-runtime-dependency documentation synchronization tool keeping `src/` as the Single Source of Truth for all [`components.md`](./architecture/README.md) catalogs.

- **What it contains:**
  - `ComponentSpec` & `EngineDocTarget` dataclasses mapping `src/data`, `src/training`, and `src/evaluation` to their respective `doc/architecture/*/components.md` files and role orderings.
  - Pure `ast` inspection helpers (`_first_docstring_sentence`, `_extract_signature`, `_collect_components`) that parse class inheritance, constructor/factory signatures, and docstrings without importing `torch`.
  - Markdown block replacer operating strictly between `<!-- BEGIN AUTO-GENERATED COMPONENT CATALOG -->` and `<!-- END AUTO-GENERATED COMPONENT CATALOG -->`.
- **Modes:**
  - `--write`: Regenerates the component tables in all three `components.md` files.
  - `--check`: Verifies tables match `src/` (exits non-zero on drift; used in tests/CI).

---

## 2. Training Scripts (`scripts/training/`)

### 2.1 Minimal Didactic Walkthroughs (`scripts/training/examples/`)

Self-contained scripts (~130 lines each) with zero CLI parsing or audit boilerplate, showing how PyTorch primitives connect to [`TrainingEngine`](./architecture/training_engine/architecture.md) and typed `SurfVolBatch` contracts. Companion notes in [`scripts/training/examples/README.md`](../scripts/training/examples/README.md) illustrate the exact per-sample dictionary layout.

- **[`train_smart_temporal_minimal.py`](../scripts/training/examples/train_smart_temporal_minimal.py):**
  - `load_sample_list(npz_path)`: Converts `train.npz` / `val.npz` directly into a Python `List[Dict[str, np.ndarray]]` (no custom `Dataset` subclass needed).
  - `main()`: Loads `statistical_data.json`, builds `DieDatasetSurfVolBatchLoader`, `SMARTModelWrapper(config={"parameter_channels": 1})`, `RelativeL2LossEngine`, `OptimizerFactory.create("adamw", ...)`, `TorchCheckpointHandler`, and `CliProgressMonitor`, and trains for 30 epochs.
- **[`train_updet_temporal_minimal.py`](../scripts/training/examples/train_updet_temporal_minimal.py):**
  - Identical data and engine setup, swapping only the model wrapper for `UPDEtModelWrapper` (configured as a 2-stage point-cloud hierarchy `dim=[64, 128]`, `strides=[4]`, `cond_dim=1`, `precision="fp32"`) with `use_amp=False` on `TrainingEngine`.

---

### 2.2 Production Model Trainers (`scripts/training/runners/{smart,updet}/`)

Full-featured CLI trainers used for standalone runs, cluster jobs, and subprocess calls from the parametric sweep runners. All four share a consistent structure:
1. **`PlasticityPartitionDataset`:** In-memory `.npz` reader loading `die_boundary`, `coords_initial`, `displacements` (and `time_params` in temporal runners) once at startup to avoid repeated zip decompression per batch.
2. **`parse_args()`:** Complete CLI interface covering paths (`--data_dir`, `--models_dir`, `--results_dir`), optimization (`--optimizer {adamw, lion}`, `--lr`, `--min_lr`, `--weight_decay`, `--scheduler {cosine, plateau, warmup_cosine, warmup_dynamic, dynamic, none}`, `--max_grad_norm`), mutually exclusive stopping strategies (`--early-stopping-patience` for `EarlyStoppingKillSwitch` vs. `--convergence-window` for `ConvergenceRateKillSwitch`), compute-budget scheduling/stopping and parallel telemetry flags shared via [`scripts/training/runners/cli_helpers.py`](../scripts/training/runners/cli_helpers.py) (`--wall-clock-hours`, `--max-flops`, `--warmup-budget-ratio`, `--sync-cuda-timing`, `--flops-per-step`), checkpoint resumption/fine-tuning (restoring `elapsed_train_seconds` and `cumulative_flops` on `--resume`), architecture hyperparameters, and `--seed`. All five budget keys (`wall_clock_hours`, `max_flops`, `warmup_budget_ratio`, `sync_cuda_timing`, `flops_per_step`) are also accepted as optional YAML/JSON parameters in the parametric study runners without altering existing epoch-based defaults.
3. **`write_parametros_txt(...)`:** Persists a human- and machine-readable `parametros.txt` audit record in `--models_dir` capturing exact hyperparameters, dataset paths, device info, parameter counts, and final convergence KPIs (consumed later by `evaluate_model.py` and sweep leaderboards).
4. **`main()`:** Wires `DieDatasetSurfVolBatchLoader`, the corresponding `ModelWrapper`, `RelativeL2LossEngine`, `OptimizerFactory` + `CompositeKillSwitch` (`NaNOrDivergenceKillSwitch` + optional stopping switch), `TorchCheckpointHandler`, and `CompositeTelemetryLogger` (`CliProgressMonitor` + `JsonMetricsLogger`), runs `TrainingEngine.train(...)`, and automatically triggers `TrainingTelemetryAnalyzer` to export `training_curves.png` and `training_history.csv`.

| Script | Target Dataset | Wrapper & Specific Capabilities |
| :--- | :--- | :--- |
| [`smart/train_smart_final_step.py`](../scripts/training/runners/smart/train_smart_final_step.py) | `ds_plasticity_onlyFinalStep` (static 4D) | `SMARTModelWrapper` (`parameter_channels=0`), optional `--use_amp`. |
| [`smart/train_smart_temporal.py`](../scripts/training/runners/smart/train_smart_temporal.py) | `ds_plasticity_temporal` (unrolled $t^*$) | `SMARTModelWrapper` (`parameter_channels=1`), supports `--resume` / checkpoint warm-starts, AMP toggle, and post-run `TrainingAnalysis` export. |
| [`updet/train_updet_final_step.py`](../scripts/training/runners/updet/train_updet_final_step.py) | `ds_plasticity_onlyFinalStep` (static 4D) | `UPDEtModelWrapper` (`cond_dim=0`), multi-level list args (`--dim`, `--num_layers`, `--num_heads`, `--ball_size`, `--strides`), `--precision {fp32, bf16, fp16}`, `--attention_backend {auto, flash, sdpa}`. |
| [`updet/train_updet_temporal.py`](../scripts/training/runners/updet/train_updet_temporal.py) | `ds_plasticity_temporal` (unrolled $t^*$) | `UPDEtModelWrapper` (`cond_dim=1`), adds `_validate_runtime_requirements(...)` (verifying `torch_cluster` KNN availability, GPU capability for `bf16` / FlashAttention vs. SDPA fallback, and hierarchy stride compatibility), `--pad_2d_to_3d`, and `--use_checkpointing`. |

---

### 2.3 Sequential Parametric Sweep Orchestrators & YAML Configs

Both sweep orchestrators execute grid or explicit-combination studies **strictly sequentially in isolated Python subprocesses** so CUDA memory is completely freed between runs.

#### [`scripts/training/runners/smart/run_parametric_study_temporal.py`](../scripts/training/runners/smart/run_parametric_study_temporal.py)
- **What it contains:**
  - `load_sweep_config(config_path)`: Validates `.yaml` / `.yml` / `.json` sweep files against `VALID_PARAMETER_KEYS` (`experiment_name`, `custom_combinations`, `static_parameters`).
  - Combinatorial resolver & slug builder: Computes Cartesian products for any parameter given as a list, or merges `custom_combinations` overrides on top of `static_parameters`, generating deterministic folder slugs (`models/<experiment_name>/<param1>_<val1>_.../`).
  - Auto-resume detection: Inspects existing `training_metrics.jsonl` / checkpoints to skip already completed combinations when restarting an interrupted study.
  - Subprocess launcher & leaderboard exporter: Invokes `train_smart_temporal.py` per run, writes `parametros.txt`, and compiles cross-run rankings into `parametric_study_summary.md` and `parametric_study_summary.csv`.
  - Supports `--dry_run` to preview all resolved combinations and commands without allocating GPU resources.
- **Template:** [`smart/config/sweep_config.yaml`](../scripts/training/runners/smart/config/sweep_config.yaml) — defines `smart_capacity_sweep` across `latent_dim` $\in \{128, 256\}$ and `num_blocks` $\in \{3, 5, 7, 8, 9\}$.

#### [`scripts/training/runners/updet/run_parametric_study_temporal.py`](../scripts/training/runners/updet/run_parametric_study_temporal.py)
- **What it contains:**
  - All capabilities of the SMART sweep runner (`load_sweep_config`, `--dry_run`, `is_run_already_completed` auto-resume, `write_parametros_txt`, isolated subprocess calls to `train_updet_temporal.py`, and `generate_study_summary` Markdown/CSV leaderboards).
  - **Hierarchy-aware sweep disambiguation** (`_is_nested_sequence`, `identify_swept_parameters`, `resolve_study_combinations`): Because `uPDEt-KNN` architecture parameters (`dim`, `num_layers`, `num_heads`, `ball_size`, `strides`) are themselves lists (one entry per hierarchy stage), a flat list like `dim: [64, 128]` is treated as a *single fixed 2-stage architecture*, whereas a nested list `dim: [[64, 128], [128, 256]]` triggers a sweep across candidate hierarchies.
  - `validate_updet_run_config(run_config)`: Pre-validates stage lengths (`len(strides) == len(dim) - 1`), head divisibility, attention backend constraints, and mutually exclusive stopping settings before any run starts.
- **Template:** [`updet/config/sweep_config.yaml`](../scripts/training/runners/updet/config/sweep_config.yaml) — defines `uPDEt_BatchSize_Exp` (1-stage global attention `dim: [256]`, `Lion` + `warmup_cosine`, `ConvergenceRateKillSwitch` with `window=12`) sweeping `batch_size` $\in \{32, 16, 8, 1\}$.

> [!TIP]
> Custom `*.yaml` / `*.yml` files placed in `scripts/training/runners/*/config/` (other than `sweep_config.yaml`) are gitignored for local or cluster experiments.

---

## 3. Dataset Analysis & Diagnostics (`scripts/dataset_analysis/`)

### `scripts/dataset_analysis/plot_random_samples.py`
General-purpose visual inspector for any processed `.npz` split (`train`, `val`, or `test`).

- **What it contains:**
  - `categorize_dataset_keys(...)` & formulation auto-detector: Inspects tensor ranks and metadata keys to distinguish between **Native 5D** (`coords.ndim == 5`), **Unrolled Temporal 4D** (`coords.ndim == 4` with `simulation_idx` and `time_step_idx`, reconstructing 5D trajectories in memory), and **Static 4D** (`onlyFinalStep`).
  - Telemetry banner renderer: Embeds dataset name, split, sample count, detected formulation (`TEMPORAL` vs. `STATIC`), and exact input/output tensor shapes directly at the top of every generated PNG.
  - Per-sample and multi-sample overview figure generators for both temporal trajectories and static snapshots.
- **Outputs:** Diagnostic PNGs in `results/DatasetAnalysis/<dataset_name>/`.

---

### `scripts/dataset_analysis/generate_analysis_temporal.py`
Comprehensive continuum-mechanics validation and reporting suite for `ds_plasticity_temporal`.

- **What it contains:**
  - `load_temporal_dataset(...)`: Loads `train.npz`, `val.npz`, `test.npz`, and `statistical_data.json` while timing I/O latency.
  - `run_consistency_checks(...)`: Audits zero initial displacement at $t_0$, kinematic identity $\mathbf{x}(t) = \mathbf{X}_0 + \mathbf{u}(t)$, bottom platen clamping ($u_y = 0$), `target_all` channel alignment, monotonic time progression, and simulation-level split disjointness (zero data leakage).
  - Seven 300-DPI Matplotlib diagnostic plotters:
    1. `plot_die_profiles_variation` — parameterized spline die geometries.
    2. `plot_spatiotemporal_mesh_sequence` — Lagrangian mesh deformation across time steps.
    3. `plot_displacement_field_contours` — $|\mathbf{u}|$, $u_x$, $u_y$ spatial fields.
    4. `plot_spatiotemporal_evolution_trajectories` — population stroke & displacement quantiles over $t^*$.
    5. `plot_field_distributions_and_correlations` — histograms and $(u_x, u_y)$ joint distributions.
    6. `plot_split_comparative_distributions` — train/val/test distribution shift check.
    7. `plot_continuum_mechanics_diagnostics` — Jacobian determinant $\det(\mathbf{F})$ / area preservation & boundary errors.
  - `generate_interactive_html_explorer(...)`: Builds a standalone interactive Plotly HTML explorer across simulations and time steps.
  - `generate_markdown_report(...)`: Compiles `DATASET_STUDY_REPORT.md` and `analysis_summary.json`.
- **Outputs:** Saved to `results/DatasetAnalysis/ds_plasticity_temporal/`.

---

### `scripts/dataset_analysis/generate_analysis_onlyFinalStep.py`
Lightweight static counterpart to `generate_analysis_temporal.py` for `ds_plasticity_onlyFinalStep`.

- **What it contains:**
  - `parse_args()` (`--data_dir`, `--output_dir`, `--sample_idx`) and `main()`.
  - Runs static kinematic consistency checks (`coords == coords_initial + displacements`, bottom edge clamping $u_y = 0$, and 4-channel `target_all` consistency).
  - Generates 300-DPI static diagnostic plots (`die_profiles.png`, displacement magnitude/$u_x$/$u_y$ contour panels, deformed vs. reference mesh comparison, and channel distribution histograms) and exports `analysis_summary.json`.
- **Outputs:** Saved to `results/DatasetAnalysis/ds_plasticity_onlyFinalStep/`.

---

## 4. Publication & Benchmark Plotting (`scripts/plotting/`)

### `scripts/plotting/plot_figure3_benchmark_with_smart.py`
Replicates **Figure 3 (Right)** from the Physics-informed Latent Transformer (PLT) paper on the Geo-FNO elastoplasticity benchmark, positioning our trained `SMART` surrogate against published baselines (`U-FNO`, `U-NO`, `LNO*`, `LSM`, `OFormer`, `Transolver`, `Transolver++`, `PLT`) under the literature-standard **full-trajectory 4-channel joint relative $L_2$ error** ($\times 10^{-3}$).

- **What it contains:**
  - `render_benchmark_chart(...)`: Publication-styled Matplotlib bar chart renderer (Computer Modern / LaTeX serif typography, 300 DPI, PNG + vector PDF export, optional rotated numerical bar annotations).
  - `generate_for_run(...)`: Renders three chart variants per checkpoint (`SMART (ours)` vs. `PLT`, annotated values variant, and original `PLT (ours)` + `SMART` legend variant) and mirrors them to target result directories.
  - `main()`: Generates the benchmark figures for the 150-epoch Lion baseline ($0.624 \times 10^{-3}$) and the 200-epoch FP32 fine-tuned run ($0.566 \times 10^{-3}$) under `results/TrainingAnalysis/ds_plasticity_temporal/SMART/LION/`.

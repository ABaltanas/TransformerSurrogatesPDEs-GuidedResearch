# Repository Scripts Documentation

This document indexes the executable CLI utilities in `scripts/` covering dataset preprocessing, surrogate training, YAML-driven parametric sweeps, model evaluation, minimal examples, and physical dataset diagnostics.

---

## Scripts Index

### Core Pipeline & Evaluation
| Script | Purpose |
| :--- | :--- |
| [`scripts/preprocess_dataset.py`](./preprocess_dataset.py) | Run `DatasetEngine` to build normalized `.npz` splits (`train`, `val`, `test`) and `statistical_data.json`. |
| [`scripts/evaluate_model.py`](./evaluate_model.py) | Unified model evaluation CLI (`SMART` / `uPDEt` / `PLT`) computing physical metrics, joint 4-channel Rel-L2, and trajectory rollouts. |

### Training & Parametric Sweeps
| Script / Config | Purpose |
| :--- | :--- |
| [`scripts/training/runners/smart/train_smart_final_step.py`](./training/runners/smart/train_smart_final_step.py) | Train `SMARTModelWrapper` on static final-step elastoplastic snapshots. |
| [`scripts/training/runners/smart/train_smart_temporal.py`](./training/runners/smart/train_smart_temporal.py) | Train continuous time-conditioned `SMARTModelWrapper` trajectories. |
| [`scripts/training/runners/smart/run_parametric_study_temporal.py`](./training/runners/smart/run_parametric_study_temporal.py) | Sequential SMART sweep orchestrator with auto-resume, `parametros.txt` audit logs, and leaderboard export. |
| [`scripts/training/runners/smart/config/sweep_config.yaml`](./training/runners/smart/config/sweep_config.yaml) | Standard YAML sweep template for SMART (`--config`). |
| [`scripts/training/runners/updet/train_updet_final_step.py`](./training/runners/updet/train_updet_final_step.py) | Train `UPDEtModelWrapper` on static final-step snapshots. |
| [`scripts/training/runners/updet/train_updet_temporal.py`](./training/runners/updet/train_updet_temporal.py) | Train continuous time-conditioned `UPDEtModelWrapper` with FlashAttention or SDPA fallback. |
| [`scripts/training/runners/updet/run_parametric_study_temporal.py`](./training/runners/updet/run_parametric_study_temporal.py) | Sequential uPDEt-KNN sweep orchestrator supporting hierarchical list sweeps and convergence-rate stopping. |
| [`scripts/training/runners/updet/config/sweep_config.yaml`](./training/runners/updet/config/sweep_config.yaml) | Standard YAML sweep template for uPDEt-KNN (`--config`). |
| [`scripts/training/runners/plt/train_plt_final_step.py`](./training/runners/plt/train_plt_final_step.py) | Train `PLTModelWrapper` on static final-step snapshots using `DieDatasetPointSetBatchLoader`. |
| [`scripts/training/runners/plt/train_plt_temporal.py`](./training/runners/plt/train_plt_temporal.py) | Train continuous time-conditioned `PLTModelWrapper` trajectories with optional `train_query_points` subsampling and SM $\ge 7.0$ Triton gating. |
| [`scripts/training/runners/plt/run_parametric_study_temporal.py`](./training/runners/plt/run_parametric_study_temporal.py) | Sequential PLT sweep orchestrator with auto-resume, `parametros.txt` audit logs, and leaderboard export. |
| [`scripts/training/runners/plt/config/sweep_config.yaml`](./training/runners/plt/config/sweep_config.yaml) | Standard YAML sweep template for PLT (`--config`). |

**Running a YAML-configured sweep:**
```bash
# Dry-run validation of planned combinations:
python scripts/training/runners/updet/run_parametric_study_temporal.py \
    --config scripts/training/runners/updet/config/sweep_config.yaml --dry_run

# Execute sequential sweep (any custom *.yaml in scripts/training/runners/*/config/ is gitignored):
python scripts/training/runners/smart/run_parametric_study_temporal.py \
    --config scripts/training/runners/smart/config/sweep_config.yaml
```

### Minimal Examples & Benchmark Plotting
| Script | Purpose |
| :--- | :--- |
| [`scripts/training/examples/train_smart_temporal_minimal.py`](./training/examples/train_smart_temporal_minimal.py) | Minimal end-to-end SMART training walkthrough (see [notes](./training/examples/README.md)). |
| [`scripts/training/examples/train_updet_temporal_minimal.py`](./training/examples/train_updet_temporal_minimal.py) | Minimal end-to-end uPDEt-KNN training walkthrough. |
| [`scripts/training/examples/train_plt_temporal_minimal.py`](./training/examples/train_plt_temporal_minimal.py) | Minimal end-to-end PLT training walkthrough with `PointSetBatch`. |
| [`scripts/plotting/plot_figure3_benchmark_with_smart.py`](./plotting/plot_figure3_benchmark_with_smart.py) | Generate plasticity benchmark comparison bar chart (joint 4-channel Rel-L2 vs. literature). |
| [`scripts/generate_component_docs.py`](./generate_component_docs.py) | Auto-generate (`--write`) and verify (`--check`) DI component tables in `doc/architecture/*/components.md` from `src/` AST. |

---

## Dataset Analysis & Visualization Utilities

| Script | Purpose | Supported Formulations | Default Output Directory |
| :--- | :--- | :--- | :--- |
| [`plot_random_samples.py`](./dataset_analysis/plot_random_samples.py) | Quick visual diagnostics & telemetry verification for random samples. | Native 5D, Unrolled 4D Temporal, Static 4D | `results/DatasetAnalysis/<dataset_name>/` |
| [`generate_analysis_temporal.py`](./dataset_analysis/generate_analysis_temporal.py) | Comprehensive continuum mechanics validation, KPI trajectories, and interactive HTML. | Unrolled 4D Temporal (`ds_plasticity_temporal`) | `results/DatasetAnalysis/ds_plasticity_temporal/` |
| [`generate_analysis_onlyFinalStep.py`](./dataset_analysis/generate_analysis_onlyFinalStep.py) | Verification & visualization suite for static final-step elastoplastic datasets. | Static 4D (`ds_plasticity_onlyFinalStep`) | `results/DatasetAnalysis/ds_plasticity_onlyFinalStep/` |

---

## Dimension & Formulation Detection Logic

When inspecting `.npz` dataset split files (`train.npz`, `val.npz`, `test.npz`), the plotting and analysis tools automatically inspect tensor ranks and dictionary metadata to determine whether the problem is static or dynamic.

### How the Three Cases are Distinguished:

1. **Native 5D (`ds_plasticity_nochange`):**
    - `coords.ndim == 5` → Detected immediately as temporal.
    - Tensor shape is `(N_sims, Nx, Ny, Nt, C)` where time is the 4th explicit axis.
2. **Unrolled Temporal 4D (`ds_plasticity_temporal`):**
    - `coords.ndim == 4`, BUT the file contains `"simulation_idx"` and `"time_step_idx"` (and `"time_params"`).
    - The script sees these tracking keys, calculates $N_\text{sims} = 987$ and $N_t = 20$, and reconstructs the 5D trajectory in memory so it can plot the time progression.
3. **Truly Static 4D (`ds_plasticity_onlyFinalStep`):**
    - `coords.ndim == 4`, and there is no `simulation_idx` or `time_step_idx`.
    - The script recognizes it as purely static and draws the single-snapshot row `[Die | Mesh | uy | ux]`.

---

## Detailed Script Descriptions

### 1. `plot_random_samples.py`
Designed to be an unopinionated diagnostic tool. Every generated PNG includes an embedded diagnostic telemetry banner displaying:
- Dataset name and split partition (`train`, `val`, `test`).
- Number of samples in the split.
- Formulation mode (`TEMPORAL (5D)` vs `STATIC (4D)`).
- Input and output tensor shapes.

**Usage Examples:**
```bash
# Plot 3 random temporal simulations across all 20 time increments:
python scripts/dataset_analysis/plot_random_samples.py data/processed/ds_plasticity_temporal --num_samples 3 --seed 42

# Plot 3 random samples from static final step dataset:
python scripts/dataset_analysis/plot_random_samples.py data/processed/ds_plasticity_onlyFinalStep --num_samples 3 --seed 42
```

### 2. `generate_analysis_temporal.py`
Generates publication-quality physical continuum diagnostics (300 DPI) and an interactive Plotly dashboard for the continuous unrolled dataset:
- Verifies base platen clamping: $u_y(x, y_\text{bottom}, t) \equiv 0$.
- Checks relative continuum kinematic precision: $|(\mathbf{x}(t) - \mathbf{X}_0) - (\mathbf{u}(t) - \mathbf{u}_0)| < 10^{-4}$ mm.
- Computes population-wide stroke penetration and displacement evolution trajectories.
- Exports structured report: `DATASET_STUDY_REPORT.md` and `analysis_summary.json`.

**Usage Example:**
```bash
python scripts/dataset_analysis/generate_analysis_temporal.py \
    --data_dir data/processed/ds_plasticity_temporal \
    --output_dir results/DatasetAnalysis/ds_plasticity_temporal
```

# Point-Set Local Transformer

Run all commands from this directory.

1. [Install dependencies](docs/installation.md).
2. [Download and prepare data](docs/datasets.md).
3. [Train or evaluate](docs/reproduce_paper.md).

## Repository structure

- `src/pointset_transformer/` — PLT model and attention code.
- `experiments/{Elasticity,Plasticity,SuperWing,HiLiftAeroML}/` — benchmark workflows.
- `experiments/Scaling/` — computational scaling runs.
- `experiments/common/` and `experiments/structured_common/` — shared utilities.
- `third_party/` — baseline dependencies and their [licenses](THIRD_PARTY.md).
- `docs/` — setup and execution instructions.

Benchmark folders contain `configs/`, `codes/`, and `workspaces/`.
Saved workspaces include `config.resolved.yaml` and selected checkpoints.

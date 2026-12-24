# Installation

Use Python 3.11 or newer and a PyTorch installation compatible with your CUDA
environment. Run from the repository root.

```bash
python -m pip install -e .
python -m pip install -r experiments/Elasticity/requirements.txt \
  -r experiments/Plasticity/requirements.txt \
  -r experiments/SuperWing/requirements.txt \
  -r experiments/HiLiftAeroML/requirements.txt
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Set these environment variables in each shell before running experiments.

## Scaling dependencies

```bash
python -m pip install -r experiments/Scaling/requirements.txt
```

UPT additionally requires PyG and a `torch-scatter` build matching PyTorch/CUDA.
Follow the [PyG installation instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).
Fused attention requires CUDA and Triton.

Next, [prepare data](datasets.md) and [run training or evaluation](reproduce_paper.md).

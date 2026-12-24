# Download and prepare data

Run from the repository root after [installation](installation.md).

## Elasticity and Plasticity

Download the datasets from the
[Geo-FNO collection](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8)
and place the files as follows.

```text
experiments/Elasticity/data/elasticity/Meshes/
    Random_UnitCell_XY_10.npy
    Random_UnitCell_sigma_10.npy
    Random_UnitCell_rr_10.npy
experiments/Plasticity/data/plasticity/
    plas_N987_T20.mat
```

```bash
E=experiments/Elasticity/workspaces/plt
P=experiments/Plasticity/workspaces/plt
python -m experiments.Elasticity.codes.prepare_data --config "$E/config.resolved.yaml"
python -m experiments.Plasticity.codes.prepare_data --config "$P/config.resolved.yaml"
```

Repeat preparation with the selected configuration for Elasticity ablations.

## SuperWing

Download these files from [SuperWing](https://huggingface.co/datasets/yunplus/SuperWing)
and prepare the cache.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="yunplus/SuperWing", repo_type="dataset",
    revision="63a1b94f387fa7f9ff863c8824d75eb458d0a1f9",
    local_dir="experiments/SuperWing/SuperWing",
    allow_patterns=["geom0.npy", "origingeom.npy", "data.npy", "index.npy",
                    "training_samples_index.txt"],
)
PY
S=experiments/SuperWing/workspaces/plt
python -m experiments.SuperWing.codes.prepare_data --config "$S/config.resolved.yaml"
```

## HiLiftAeroML

The downloader uses [HiLiftAeroML](https://huggingface.co/datasets/nvidia/HiLiftAeroML)
and the dataset revision specified in the configuration. For evaluation only,
download and prepare the test partition.

```bash
C=experiments/HiLiftAeroML/workspaces/single_aoa_4/config.resolved.yaml
python -m experiments.HiLiftAeroML.codes.download_data --config "$C" --partition test
python -m experiments.HiLiftAeroML.codes.prepare_data --config "$C" --partition test
```

For training, set `C` to your copied configuration and prepare all partitions
and the training cache.

```bash
python -m experiments.HiLiftAeroML.codes.download_data --config "$C"
python -m experiments.HiLiftAeroML.codes.prepare_data --config "$C"
python -m experiments.HiLiftAeroML.codes.training_cache --config "$C"
```

If authentication is needed, set `HF_TOKEN` in the environment, not in files.

## Scaling

No dataset download is needed. Synthetic-data preparation commands are in
[the running guide](reproduce_paper.md#scaling).

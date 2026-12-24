# HiLiftAeroML evaluation

[Download and prepare](../../../docs/datasets.md#hiliftaeroml) the test data,
then run from the repository root.

```bash
C=experiments/HiLiftAeroML/workspaces/single_aoa_4/config.resolved.yaml
python -m experiments.HiLiftAeroML.evaluation.full_field --config "$C" --check-only
python -m experiments.HiLiftAeroML.evaluation.full_field --config "$C" \
  --device cuda --output reproduced/hilift_aoa4 --save-samples 0
```

Use `--resume` with the same settings to continue an interrupted run.
To export selected samples, replace `--save-samples 0` with
`--sample-case geo_LHC006_AoA_4 --sample-case geo_LHC009_AoA_4 --sample-case geo_LHC010_AoA_4`.
Exports require additional disk space.

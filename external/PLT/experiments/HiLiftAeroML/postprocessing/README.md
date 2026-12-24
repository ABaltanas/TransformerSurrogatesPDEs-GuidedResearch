# Pressure-metric postprocessing

Requires completed full-field evaluation and exported prediction arrays.
Run from the repository root.

```bash
python -m experiments.HiLiftAeroML.postprocessing.pressure_metrics \
  --workspace experiments/HiLiftAeroML/workspaces/single_aoa_4 \
    experiments/HiLiftAeroML/workspaces/single_aoa_12 \
    experiments/HiLiftAeroML/workspaces/single_aoa_22 \
  --output reproduced/pressure_from_cp.json
```

Only cases with exported arrays are processed. Use a new output filename.
See [full-field evaluation](../evaluation/README.md) for sample export options.

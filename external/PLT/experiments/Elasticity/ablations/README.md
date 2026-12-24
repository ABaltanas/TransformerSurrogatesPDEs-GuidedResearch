# Elasticity ablations

Saved runs are under `experiments/Elasticity/workspaces/`.
Run from the repository root after [data preparation](../../../docs/datasets.md).

For `global_only_*` and `no_weights_bias` workspaces,

```bash
A=experiments/Elasticity/workspaces/no_weights_bias
python -m experiments.Elasticity.ablations.run --config "$A/config.resolved.yaml" \
  --device cuda --skip-training
```

For training, copy the saved configuration, set `experiment.workspace_root`
to an unused directory, and run the same command with the copied configuration
and without `--skip-training`.

Other variants use the standard Elasticity entry points in
[training and testing](../../../docs/reproduce_paper.md).

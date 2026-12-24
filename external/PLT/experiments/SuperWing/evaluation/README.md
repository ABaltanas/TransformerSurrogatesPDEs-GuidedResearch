# SuperWing evaluation

Prepare data using [the data guide](../../../docs/datasets.md), then run
from the repository root.

```bash
S=experiments/SuperWing/workspaces/plt
python -m experiments.SuperWing.evaluation.chunked_inference \
  --workspace "$S" --checkpoint final.pt --device cuda \
  --chunk-size 8192 --include-layerwise --output reproduced/superwing_inference
```

Use a new output directory for each run. Add `--max-cases 2` for a quick check.

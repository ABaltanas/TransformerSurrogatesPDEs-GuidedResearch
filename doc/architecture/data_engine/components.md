# `DatasetEngine` — Injectable Components Catalog

Quick reference for every strategy accepted by [`DatasetEngine.__init__`](../../../src/data/engine.py).  
For design rationale and data-flow diagrams, see [architecture.md](./architecture.md).

```python
from src.data import DatasetEngine, importers, setups, modelers, splitter, normalizer, exporters
```

---

## Available Implementations (Synced from `src/data/`)

<!-- BEGIN AUTO-GENERATED COMPONENT CATALOG -->
<!-- Auto-generated from `src/` via `python scripts/generate_component_docs.py --write`. Do not edit manually. -->

| Role / Interface | Implementation | Submodule | Signature | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `FormatImporter` | [`MatlabImporter`](../../../src/data/importers.py) | `src.data.importers` | `()` | Format importer specialized for MATLAB .mat simulation files. |
| `PhysicalSetup` | [`PlasticitySetup`](../../../src/data/setups.py) | `src.data.setups` | `()` | Physical setup strategy for the 2D elastoplastic forging benchmark. |
| `DatasetModeler` | [`CompositeModeler`](../../../src/data/modelers.py) | `src.data.modelers` | `(modelers)` | Chains multiple DatasetModeler modifications in sequence (Composite Pattern). |
| `DatasetModeler` | [`ConsiderOnlyFinalStepModeler`](../../../src/data/modelers.py) | `src.data.modelers` | `()` | Retains only the final time step of simulation trajectories. |
| `DatasetModeler` | [`TemporalTrajectoryModeler`](../../../src/data/modelers.py) | `src.data.modelers` | `(include_initial_step=True)` | Unrolls temporal simulation trajectories into parameter-conditioned static instances. |
| `DatasetSplitter` | [`DatasetSplitter`](../../../src/data/splitter.py) | `src.data.splitter` | `()` | Partitions simulation arrays into train, validation, and test subsets. |
| `DatasetNormalizer` | [`DatasetNormalizer`](../../../src/data/normalizer.py) | `src.data.normalizer` | `()` | Computes statistical scaling parameters strictly on training partitions. |
| `FormatExporter` | [`NpzExporter`](../../../src/data/exporters.py) | `src.data.exporters` | `()` | Exports partitioned datasets to compressed NumPy .npz files and JSON statistics. |

<!-- END AUTO-GENERATED COMPONENT CATALOG -->

---

## Copy-Paste Wiring Example

```python
from pathlib import Path
from src.data import DatasetEngine, exporters, importers, modelers, normalizer, setups, splitter

engine = DatasetEngine(
    importer=importers.MatlabImporter(),
    cleaner=setups.PlasticitySetup(),
    modeler=modelers.TemporalTrajectoryModeler(include_initial_step=True),
    splitter=splitter.DatasetSplitter(),
    normalizer=normalizer.DatasetNormalizer(),
    exporter=exporters.NpzExporter(),
)

artifacts = engine.process(
    raw_path=Path("data/raw/plas_N987_T20.mat"),
    output_dir=Path("data/processed/ds_plasticity_temporal"),
    split_ratios=(900, 7, 80),
)
```

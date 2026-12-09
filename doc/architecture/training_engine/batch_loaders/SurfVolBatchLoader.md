# Batch Loader: `SurfVolBatchLoader` & `SurfVolBatch`

Back to [architecture.md](../architecture.md) | See [components.md](../components.md) for constructor signatures.

Implementation: [`src/training/contracts.py`](../../../../src/training/contracts.py) and [`src/training/batch_loaders.py`](../../../../src/training/batch_loaders.py).

---

## 1. Typed Contract: `SurfVolBatch`

`SurfVolBatch` decouples dataset topology from model wrappers. Neither `BatchLoader` nor `ModelWrapper` imports the other — both depend solely on `SurfVolBatch`:

| Field | Shape | Description |
| :--- | :--- | :--- |
| `geo` | `(B, N_geo, spatial_dim)` | Geometry representation (normalized die boundary coordinates in $[0, 1]^2$) |
| `surf_query_pos` | `(B, N_surf, spatial_dim)` | Normalized surface/contact query coordinates |
| `vol_query_pos` | `(B, N_vol, spatial_dim)` | Normalized interior volume query coordinates |
| `params` | `Optional[(B, cond_dim)]` | Optional global conditioning parameters (e.g. normalized time $t^* \in [0, 1]$) |
| `targets` | `Dict[str, Tensor]` | Ground-truth normalized fields (e.g. `{"displacements": (B, Nx, Ny, 2)}`) |
| `metadata` | `Dict[str, Any]` | Dataset-specific mesh shape metadata needed for inverse field reconstruction |

Both [`TrainingEngine`](../../../../src/training/engine.py) and [`EvaluationEngine`](../../../../src/evaluation/engine.py) enforce `issubclass(batch_loader.BATCH_TYPE, model_wrapper.EXPECTED_BATCH_TYPE)` at startup, failing fast with a `TypeError` if an incompatible loader and wrapper are paired.

---

## 2. Bidirectional Template Method Pattern

`SurfVolBatchLoader` owns **both** directions of dataset topology translation so `SMARTModelWrapper` and `UPDEtModelWrapper` remain 100% dataset-agnostic:

```mermaid
flowchart LR
    RAW["Raw Samples<br>(101 × 31 mesh)"]
    --> |"_collate_batch() -> _extract_surf_vol()"| BATCH["SurfVolBatch<br>(geo, surf_pos, vol_pos, params)"]
    --> |"ModelWrapper.forward(batch)"| PREDS["Raw Model Output<br>{surf_pred, vol_pred}"]
    --> |"reconstruct_predictions() -> _reconstruct_surf_vol()"| MESH["Reconstructed Field<br>{displacements: (B, 101, 31, 2)}"]
```

- **Forward (Collation):** `DieDatasetSurfVolBatchLoader._extract_surf_vol(samples)` splits the 2D forging billet mesh along the top contact surface ($y = -1$, 101 nodes) vs. interior volume ($y < -1$, $101 \times 30 = 3{,}030$ nodes) and scales spatial coordinates to $[0, 1]^2$ using training-set bounds.
- **Inverse (Reconstruction):** `DieDatasetSurfVolBatchLoader._reconstruct_surf_vol(surf_pred, vol_pred, batch)` reshapes and stitches `vol_pred` and `surf_pred` back into `(B, Nx, Ny, 2)` while preserving PyTorch autograd gradients for `LossEngine`.

---

## 3. Adding a New Dataset

To train `SMARTModelWrapper` or `UPDEtModelWrapper` on a new PDE geometry without modifying any model code:
1. Subclass `SurfVolBatchLoader` in `src/training/batch_loaders.py`.
2. Implement `_extract_surf_vol(samples)` (returning normalized `geo`, `surf_query_pos`, `vol_query_pos`, `params`, `targets`, `metadata`).
3. Implement `_reconstruct_surf_vol(surf_pred, vol_pred, batch)` to restore your dataset's physical output tensor layout.

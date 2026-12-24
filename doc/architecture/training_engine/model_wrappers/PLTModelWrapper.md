# Model Wrapper: `PLTModelWrapper`

This document provides technical documentation for [`PLTModelWrapper`](../../../../src/training/wrappers/plt_wrapper.py), the dataset-agnostic `ModelWrapper` encapsulating **PLT** (*Point-Set Local Transformer*, [`external/PLT/src/pointset_transformer/`](../../../../external/PLT/src/pointset_transformer/)) within the surrogate training and evaluation framework.

---

## 1. High-Level Overview & Architectural Role

In the training and evaluation subsystems documented in [`training_architecture.md`](../architecture.md), `PLTModelWrapper` implements the `ModelWrapper` interface with `EXPECTED_BATCH_TYPE = PointSetBatch`, matching PLT's native Source-to-Query point-cloud formulation:

- **Input Contract (`PointSetBatch`):** Supplied by `DieDatasetPointSetBatchLoader` (or any custom `BatchLoader` producing `PointSetBatch`), carrying normalized `source_coords`, `query_coords`, optional nodal `source_values`, quadrature `source_weights`, global `condition`, and optional precomputed `source_neighbor_indices`.
- **Execution Mode:** Instantiates `PLT` in `center_compress` / `centers` mode with local radius-ball CSR attention, quadrature-weighted global token mixing, and optional zero-initialized AdaLN (`zero_adanorm`) conditioning via an internal sinusoidal Fourier + SiLU MLP encoder (`_FourierConditionEncoder`) when `cond_dim > 0`.
- **Native Output Contract:** Returns `{"field_pred": (B, N_qry, out_channels)}`. Canonical mesh reconstruction (`displacements: (B, nx, ny, 2)`) is owned exclusively by `BatchLoader.reconstruct_predictions`.

```mermaid
flowchart TD
    subgraph Inputs["PointSetBatch (from DieDatasetPointSetBatchLoader)"]
        SRC_X["source_coords: (B, 3131, 2)"]
        SRC_V["source_values: (B, 3131, 1) [std S_d(x)]"]
        QRY_X["query_coords: (B, N_qry, 2)"]
        WGT["source_weights: (B, 3131) [quadrature]"]
        NBR["source_neighbor_indices: (1, 3131, K) [cached]"]
        COND["condition: (B, cond_dim) or None"]
    end

    subgraph Wrapper["PLTModelWrapper.forward()"]
        GRAPH["_build_graphs(): O(1) GPU CSR fast path<br>or dynamic build_neighborhood() fallback"]
        CORE["external/PLT::PLT<br>(Local CSR Attn + QuadratureGlobalMixer + Zero-AdaNorm)"]
    end

    subgraph Downstream["DieDatasetPointSetBatchLoader.reconstruct_predictions()"]
        OUT_NATIVE["field_pred: (B, N_qry, 2)"]
        OUT_DISP["displacements: (B, 101, 31, 2) or (B, N_qry, 2)"]
    end

    SRC_X --> GRAPH
    WGT --> GRAPH
    NBR --> GRAPH
    QRY_X --> GRAPH
    GRAPH --> CORE
    SRC_V --> CORE
    COND --> CORE
    CORE --> OUT_NATIVE
    OUT_NATIVE --> OUT_DISP
```

---

## 2. Constructor: `__init__(config, model_cls)`

```python
def __init__(
    self,
    config: Optional[Dict[str, Any]] = None,
    model_cls: Optional[Type[nn.Module]] = None,
) -> None:
```

### Configuration Parameters

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| **`spatial_dim`** | `int` | `2` | Spatial coordinate dimensionality (`1`, `2`, or `3`). |
| **`source_channels`** | `int` | `1` | Nodal input field channels at source points (`1` for die load $S_d(x)$ in Plasticity; `0` for geometry-only point clouds). |
| **`out_channels`** | `int` | `2` | Output channels predicted per query point (`2` for $(u_x, u_y)$ displacements). |
| **`cond_dim`** *(or `parameter_channels`)* | `int` | `0` | Global conditioning dimension (`0` steady-state with `conditioning="none"`, `1` temporal with `conditioning="zero_adanorm"`). |
| **`hidden_channels`** | `int` | `128` | Hidden feature dimension across source and decoder blocks. |
| **`source_layers`** | `int` | `4` | Number of source encoder blocks (`>= 1`). |
| **`layers`** | `int` | `4` | Number of query decoder cross-attention blocks (`>= 1`). |
| **`heads`** | `int` | `8` | Attention head count (must divide `hidden_channels` and `qk_channels`). |
| **`qk_channels`** | `int` | `64` | Total Q/K projection width across all heads. |
| **`radius`** | `float` | `0.075` | Physical neighborhood search radius in normalized `[0, 1]^D` coordinates. |
| **`decoder_radius`** | `float \| None` | `None` | Optional separate radius for center/decoder blocks (defaults to `radius`). |
| **`max_neighbors`** | `int \| None` | `48` | Neighbor cap per query node. |
| **`global_tokens`** | `int` | `16` | Number of pooled global tokens in `QuadratureGlobalMixer`. |
| **`global_every`** | `int` | `1` | Frequency of global mixer blocks (`1` = every block). |
| **`global_weighting`** | `str` | `"quadrature"` | Global pooling weighting (`"quadrature"` or `"uniform"`). |
| **`mlp_ratio`** | `float` | `1.0` | Feed-forward hidden dimension multiplier. |
| **`relative_hidden_channels`** | `int` | `32` | Hidden width of relative-position bias MLP. |
| **`dropout`** | `float` | `0.0` | Dropout probability in `[0, 1)`. |
| **`attention_normalization`** | `str` | `"softmax"` | Local attention normalization (`"softmax"` or `"integral"`). |
| **`attention_backend`** | `str` | `"auto"` | CSR attention backend (`"auto"`, `"csr_fused"`, `"csr"`). `"auto"` selects Triton `"csr_fused"` on CUDA SM $\ge 7.0$ with `dropout == 0.0` and `"softmax"`, else exact PyTorch `"csr"`. |
| **`source_execution`** | `str` | `"full"` | PLT execution mode (`"full"` or `"active_compact"`). |
| **`position_encoding`** | `str` | `"sine_cosine"` | Continuous coordinate positional embedding (`"sine_cosine"` or `"none"`). |
| **`position_encoding_scale`** | `float` | `200.0` | Coordinate multiplier for sinusoidal embeddings. |
| **`position_encoding_max_wavelength`** | `float` | `10000.0` | Maximum sinusoidal wavelength. |
| **`condition_embedding_dim`** | `int` | `192` | Embedding width for `_FourierConditionEncoder` when `cond_dim > 0`. |
| **`condition_fourier_frequencies`** | `int` | `32` | Number of log-spaced Fourier frequencies per conditioning channel. |
| **`condition_max_frequency`** | `float` | `32.0` | Upper Fourier frequency bound. |
| **`device`** | `str \| torch.device \| None` | `None` | Optional target execution device hint for backend resolution. |

---

## 3. Runtime, Hardware Compatibility & Precision Notes

- **Zero modification to `external/PLT/`:** `PLTModelWrapper` imports solely from `external/PLT/src/pointset_transformer` without modifying third-party code.
- **Pascal SM 6.1 (GTX 1080 Ti) & CPU safety:** Triton's GPU compiler requires Compute Capability **SM $\ge 7.0$** (Volta/Turing/Ampere+). `_resolve_attention_backend()` explicitly checks `major >= 7`, routing `"auto"` (and downgrading explicit `"csr_fused"` with a `UserWarning`) to `"csr"` on Pascal SM 6.1 and CPU.
- **100% Checkpoint Portability:** `"csr"` and `"csr_fused"` share identical `nn.Module` hierarchies and `state_dict` keys (`strict=True` across all hardware).
- **AMP policy:** Keep `TrainingEngine(..., use_amp=False)` (`float32`), as PLT's Triton CSR kernels execute in `float32`.
- **Fast CSR graph materialization:** When paired with `DieDatasetPointSetBatchLoader`, `source_neighbor_indices` are cached once via `cKDTree` and materialized into `BatchedRaggedNeighborhood` on GPU in $O(1)$ without per-batch neighbor searches. When `query_coords` matches `source_coords`, a single CSR graph is reused across source encoding, center processing, and query decoding.

---

## 4. Usage Example

```python
from src.training import (
    DieDatasetPointSetBatchLoader,
    PLTModelWrapper,
    RelativeL2LossEngine,
    TrainingEngine,
)

batch_loader = DieDatasetPointSetBatchLoader(
    train_samples=train_dataset,
    val_samples=val_dataset,
    test_samples=test_dataset,
    batch_size=16,
    stats=stats,
    radius=0.075,
    max_neighbors=48,
    train_query_points=512,  # optional; None trains on all 3,131 nodes
)

model_wrapper = PLTModelWrapper(
    config={
        "cond_dim": 1,
        "hidden_channels": 128,
        "source_layers": 4,
        "layers": 4,
        "heads": 8,
        "qk_channels": 64,
        "radius": 0.075,
        "max_neighbors": 48,
        "global_tokens": 16,
        "attention_backend": "auto",
    }
)
```

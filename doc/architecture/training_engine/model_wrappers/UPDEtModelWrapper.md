# Model Wrapper: `UPDEtModelWrapper`

This document provides technical documentation for [`UPDEtModelWrapper`](../../../../src/training/wrappers/updet_wrapper.py), the dataset-agnostic `ModelWrapper` encapsulating **uPDEt-KNN** (*Universal PDE Transformer with k-NN Unpooling*, [`external/updet/updet.py`](../../../../external/updet/updet.py)) within the surrogate training and evaluation framework.

---

## 1. High-Level Overview & Architectural Role

In the training and evaluation subsystems documented in [`training_architecture.md`](../architecture.md), `UPDEtModelWrapper` implements the `ModelWrapper` interface with `EXPECTED_BATCH_TYPE = SurfVolBatch`—matching [`SMARTModelWrapper`](./SMARTModelWrapper.md) identically.

- **Input Contract (`SurfVolBatch`):** Supplied by `DieDatasetSurfVolBatchLoader` (or any `SurfVolBatchLoader` subclass), carrying `[0, 1]`-normalized `geo`, `surf_query_pos`, `vol_query_pos`, and optional `params`.
- **Execution Mode:** Instantiates `PointCloudModel` in **query mode** (`surface_channels + volume_channels > 0`, `in_channels = 0`, `values = None`), where the die boundary `batch.geo` serves as the support point cloud and workpiece nodes serve as surface and volume query coordinates.
- **Native Output Contract:** Returns `{"surf_pred": y_hat_surf, "vol_pred": y_hat_vol}` and discards support-point outputs (`_support_out`). Canonical mesh reconstruction (`displacements (B, nx, ny, 2)`) is owned exclusively by `BatchLoader.reconstruct_predictions`.

```mermaid
flowchart TD
    subgraph Inputs["SurfVolBatch (from DieDatasetSurfVolBatchLoader)"]
        GEO["batch.geo: (B, N_geo, 2)"]
        SURF_Q["batch.surf_query_pos: (B, N_surf, 2)"]
        VOL_Q["batch.vol_query_pos: (B, N_vol, 2)"]
        PARAMS["batch.params: (B, cond_dim) or None"]
    end

    subgraph Wrapper["UPDEtModelWrapper.forward()"]
        PREP["_prepare_coords (optional 2D->3D pad) & _prepare_params (2D)"]
        CORE["PointCloudModel (Ball-Tree U-Net + FlashAttn bf16 + k-NN Unpool + Query Cross-Attn)"]
        FILTER["Discard support_out; return native query outputs"]
    end

    subgraph Downstream["BatchLoader.reconstruct_predictions()"]
        OUT_NATIVE["surf_pred & vol_pred"]
        OUT_DISP["displacements: (B, nx, ny, 2)"]
    end

    GEO --> PREP
    SURF_Q --> PREP
    VOL_Q --> PREP
    PARAMS --> PREP
    PREP --> CORE
    CORE --> FILTER
    FILTER --> OUT_NATIVE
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
| **`spatial_dim`** | `int` | `2` | Input coordinate dimensionality (`2` for 2D forging). |
| **`pad_2d_to_3d`** | `bool` | `False` | If `True` (requires `spatial_dim=2`), appends a zero $z$-channel inside `forward()` and sets `PointCloudModel.spatial_dim=3` for 3D-only `balltree` builds. |
| **`in_channels`** | `int` | `0` | Extra support-point feature channels (`0` uses `pos` directly). |
| **`out_channels`** | `int` | `2` | Support-point output head channels (ignored in query mode). |
| **`surface_channels`** | `int` | `2` | Predicted channels at `surf_query_pos`. |
| **`volume_channels`** | `int` | `2` | Predicted channels at `vol_query_pos`. |
| **`cond_dim`** *(or `parameter_channels`)* | `int` | `0` | Global conditioning dimension (`0` steady-state, `1` temporal). |
| **`dim`** | `int \| List[int]` | `[64, 128]` | Hidden feature dimension per U-Net hierarchy level. |
| **`num_layers`** | `int \| List[int]` | `[2, 2]` | Transformer blocks per hierarchy level. |
| **`num_heads`** | `int \| List[int]` | `[4, 8]` | Attention heads per hierarchy level (`head_dim` must be even and $\ge 2 \cdot D$). |
| **`ball_size`** | `int \| List[int]` | `[32, 32]` | Local ball size per level (tuned for `N_geo = 101` padded to `128`). |
| **`strides`** | `List[int] \| None` | `[4]` | Down-pooling strides between consecutive levels (`len == num_levels - 1`). |
| **`unpool_knn_k`** | `int` | `4` | Coarse neighbors $k$ for k-NN cross-attention unpooling. |
| **`rotate`** | `bool` | `True` | Enable alternating rotated ball-tree partitions on odd layers. |
| **`dropout`** | `float` | `0.0` | Dropout probability across attention and MLP layers. |
| **`activation`** | `str` | `"gelu"` | Activation name (`gelu`, `relu`, `silu`, `leaky_relu`). |
| **`mlp_ratio`** | `float` | `2.0` | Feed-forward hidden dimension multiplier. |
| **`query_percentage`** | `float \| List[float]` | `1.0` | Fraction of support points attended to by query blocks. |
| **`precision`** | `str` | `"fp32"` | Internal `PointCloudModel` autocast precision (`fp32`, `bf16`, `fp16`). Automatically downgraded from `bf16` to `fp32` with a warning on pre-Ampere GPUs (SM < 8.0) or CPU. |
| **`attention_backend`** | `str` | `"auto"` | Attention execution mode (`auto`, `flash`, `sdpa`). `auto` keeps untouched FlashAttention on Ampere+ (SM ≥ 8.0 with `flash_attn`) and injects SDPA subclasses from `external/updet/updet_sdpa.py` on pre-Ampere GPUs (e.g., GTX 1080 Ti SM 6.1) or CPU. |
| **`device`** | `str \| torch.device \| None` | `None` | Optional target execution device hint for `_UPDEtModelBuilder` hardware capability resolution. |
| **`use_checkpointing`** | `bool` | `False` | Enable PyTorch gradient checkpointing in transformer blocks. |

---

## 3. Runtime, Hardware Adaptation & Precision Notes

- **Factory / Builder + Module Surgery (`_UPDEtModelBuilder` + `external/updet/updet_sdpa.py`):**
  - `external/updet/updet.py` remains **100% unmodified**.
  - Inside `UPDEtModelWrapper.__init__`, `_UPDEtModelBuilder` inspects the host environment (CUDA availability, Compute Capability SM ≥ 8.0, native `bf16`, and `flash_attn`):
    - **Ampere+ GPUs (SM ≥ 8.0 with `flash_attn`):** Returns `PointCloudModel` completely untouched (`BallFlashAttention` + `PointCloudCrossAttention` with `bf16` FlashAttention).
    - **Pre-Ampere GPUs (e.g., 4× GTX 1080 Ti Pascal SM 6.1) and CPU:** Applies post-construction Module Surgery on `PointCloudModel`'s public block lists (`encoder_blocks`, `decoder_blocks`, `query_encoder_blocks`, `query_decoder_blocks`), replacing `BallFlashAttention` with `BallSDPAAttention` and `PointCloudCrossAttention` with `PointCloudCrossSDPAAttention` (defined in [`external/updet/updet_sdpa.py`](../../../../external/updet/updet_sdpa.py)) via `load_state_dict()`.
  - **100% Checkpoint Portability:** Because child layer attribute names are preserved identically, checkpoints trained on pre-Ampere GPUs (`sdpa` / `fp32`) load with `strict=True` on Ampere+ workstations (`flash` / `bf16`) and vice-versa.
- **`balltree` requirement:** Compiled `balltree` remains required for `prepare_tree` on all machines so spatial ball partitions stay identical across environments.
- **Pascal GP102 (`sm_61`) `fp16` policy:** Consumer Pascal GPUs (e.g., GTX 1080 Ti) lack Tensor Cores and execute `fp16` at 1/64th of `fp32` throughput. Consequently, requesting `precision="bf16"` on pre-Ampere hardware downgrades automatically to **`fp32`** (never `fp16`), and requesting `fp16` on SM 6.1 emits a warning.
- **`TrainingEngine` AMP setting:** Keep `TrainingEngine(..., use_amp=False)` and configure precision strictly through `UPDEtModelWrapper(config={"precision": "fp32" | "bf16"})` so PyTorch `fp16` `GradScaler` does not conflict with `PointCloudModel`'s internal `bf16` FlashAttention autocast.
- **`params` dimensionality:** `PointCloudModel`'s `Modulator.forward()` unsqueezes `params` internally; `UPDEtModelWrapper` keeps `params` 2D `(B, cond_dim)` (and squeezes `(B, 1, cond_dim)` if supplied).

---

## 4. Usage Example

```python
from src.training import (
    DieDatasetSurfVolBatchLoader,
    RelativeL2LossEngine,
    TrainingEngine,
    UPDEtModelWrapper,
)

model_wrapper = UPDEtModelWrapper(
    config={
        "cond_dim": 1,
        "dim": [64, 128],
        "num_layers": [2, 2],
        "num_heads": [4, 8],
        "ball_size": [32, 32],
        "strides": [4],
        "precision": "fp32",
    }
)
```

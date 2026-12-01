"""Unit and integration tests for UPDEtModelWrapper and SurfVolBatch reuse."""

import importlib.util
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

from einops import rearrange
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.evaluation.denormalizer import StatisticalDenormalizer
from src.evaluation.engine import EvaluationEngine
from src.evaluation.exporters import CompositeReportExporter
from src.evaluation.metrics import PlasticityMetricsCalculator
from src.evaluation.profiler import HardwareProfiler
from src.evaluation.runner import BatchedInferenceRunner
from src.evaluation.validators import DiePenetrationValidator
from src.training.batch_loaders import (
    DieDatasetSurfVolBatchLoader,
    StandardBatchLoader,
)
from src.training.checkpoints import TorchCheckpointHandler
from src.training.contracts import SurfVolBatch
from src.training.engine import TrainingEngine
from src.training.loggers import CliProgressMonitor
from src.training.losses import (
    CompositePhysicsLossEngine,
    RelativeL2LossEngine,
)
from src.training.optimizers import OptimizerFactory
from src.training.wrappers import updet_wrapper as updet_wrapper_module
from src.training.wrappers.updet_wrapper import UPDEtModelWrapper, _UPDEtModelBuilder


class DummyPlasticityDataset(Dataset):
    """Generates synthetic 2D elastoplastic forging samples for testing."""

    def __init__(self, num_samples: int = 4, include_time: bool = False) -> None:
        self.num_samples = num_samples
        self.include_time = include_time

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        die_x = np.linspace(-49.65, 0.35, 101, dtype=np.float32)
        die_y = 20.0 + 5.0 * np.sin(die_x / 10.0).astype(np.float32)
        die = np.stack([die_x, die_y], axis=-1)

        x_grid = np.linspace(-49.65, 0.35, 101, dtype=np.float32)
        y_grid = np.linspace(0.0, 14.9, 31, dtype=np.float32)
        xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
        coords_initial = np.stack([xx, yy], axis=-1)

        ux = 0.5 * np.sin(xx).astype(np.float32)
        uy = -1.0 * np.cos(yy).astype(np.float32)
        displacements = np.stack([ux, uy], axis=-1)

        sample: Dict[str, np.ndarray] = {
            "die_boundary": die,
            "coords_initial": coords_initial,
            "displacements": displacements,
        }
        if self.include_time:
            sample["time_params"] = np.array(
                [(idx + 1) / max(1, self.num_samples)],
                dtype=np.float32,
            )
        return sample


class StubPointCloudModel(nn.Module):
    """CPU-executable stub matching PointCloudModel's constructor and forward API."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: Union[int, List[int]],
        cond_dim: int = 0,
        num_layers: Union[int, List[int]] = 2,
        num_heads: Union[int, List[int]] = 4,
        spatial_dim: int = 3,
        dropout: float = 0.0,
        activation: str = "gelu",
        mlp_ratio: float = 2.0,
        ball_size: Union[int, List[int]] = 32,
        strides: Optional[List[int]] = None,
        rotate: bool = True,
        use_checkpointing: bool = False,
        precision: str = "fp32",
        surface_channels: int = 0,
        volume_channels: int = 0,
        query_percentage: Union[float, List[float]] = 1.0,
        unpool_knn_k: int = 4,
    ) -> None:
        super().__init__()
        self.init_kwargs: Dict[str, Any] = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "dim": dim,
            "cond_dim": cond_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "spatial_dim": spatial_dim,
            "dropout": dropout,
            "activation": activation,
            "mlp_ratio": mlp_ratio,
            "ball_size": ball_size,
            "strides": strides,
            "rotate": rotate,
            "use_checkpointing": use_checkpointing,
            "precision": precision,
            "surface_channels": surface_channels,
            "volume_channels": volume_channels,
            "query_percentage": query_percentage,
            "unpool_knn_k": unpool_knn_k,
        }
        self.spatial_dim = spatial_dim
        self.cond_dim = cond_dim
        self.surface_channels = surface_channels
        self.volume_channels = volume_channels

        hidden = 16
        self.support_head = nn.Linear(spatial_dim, out_channels)
        self.geo_encoder = nn.Linear(spatial_dim, hidden)
        self.query_encoder = nn.Linear(spatial_dim, hidden)
        self.param_proj = nn.Linear(cond_dim, hidden) if cond_dim > 0 else None
        self.surf_head = nn.Linear(hidden, surface_channels)
        self.vol_head = nn.Linear(hidden, volume_channels)
        self.last_call: Dict[str, Any] = {}

    def forward(
        self,
        pos: torch.Tensor,
        values: Optional[torch.Tensor] = None,
        params: Optional[torch.Tensor] = None,
        surf_query_pos: Optional[torch.Tensor] = None,
        vol_query_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert surf_query_pos is not None and vol_query_pos is not None
        self.last_call = {
            "pos": pos.detach().clone(),
            "values": values,
            "params": params.detach().clone() if params is not None else None,
            "surf_query_pos": surf_query_pos.detach().clone(),
            "vol_query_pos": vol_query_pos.detach().clone(),
        }

        support_out = self.support_head(pos)
        geo_ctx = self.geo_encoder(pos).mean(dim=1, keepdim=True)
        if self.param_proj is not None:
            assert params is not None and params.ndim == 2
            geo_ctx = geo_ctx + self.param_proj(params).unsqueeze(1)

        surf_feat = torch.tanh(self.query_encoder(surf_query_pos) + geo_ctx)
        vol_feat = torch.tanh(self.query_encoder(vol_query_pos) + geo_ctx)

        pred_surf = self.surf_head(surf_feat)
        pred_vol = self.vol_head(vol_feat)
        return support_out, pred_surf, pred_vol


def _real_updet_cuda_available() -> bool:
    """Return True when CUDA and balltree are present (works on Pascal and Ampere+)."""
    if not torch.cuda.is_available():
        return False
    return importlib.util.find_spec("balltree") is not None


def _deterministic_prepare_tree(
    pos: torch.Tensor,
    batch_idx: torch.Tensor,
    strides: List[int],
    ball_sizes: List[int],
    rotate: bool,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor]:
    """Deterministic power-of-two tree partition stand-in for CPU unit tests."""
    device = pos.device
    num_batches = int(batch_idx.max().item()) + 1
    points_per_batch = pos.shape[0] // num_batches

    total_stride = 1
    for stride in strides:
        total_stride *= int(stride)
    required_multiple = max(int(ball_sizes[0]), total_stride * int(ball_sizes[-1]))
    padded_n = 1
    while padded_n < max(points_per_batch, required_multiple):
        padded_n *= 2

    tree_idx_parts: List[torch.Tensor] = []
    tree_mask_parts: List[torch.Tensor] = []
    for b in range(num_batches):
        base = b * points_per_batch
        valid_idx = torch.arange(base, base + points_per_batch, device=device)
        pad_count = padded_n - points_per_batch
        pad_idx = torch.full((pad_count,), base, dtype=torch.long, device=device)
        tree_idx_parts.append(torch.cat([valid_idx, pad_idx], dim=0))
        tree_mask_parts.append(
            torch.cat(
                [
                    torch.ones(points_per_batch, dtype=torch.bool, device=device),
                    torch.zeros(pad_count, dtype=torch.bool, device=device),
                ],
                dim=0,
            )
        )

    tree_idx = torch.cat(tree_idx_parts, dim=0)
    tree_mask = torch.cat(tree_mask_parts, dim=0)
    tree_bwd_idx = torch.argsort(tree_idx[tree_mask])

    tree_idx_rot: List[torch.Tensor] = []
    if rotate:
        curr_n = padded_n
        for level_idx in range(len(ball_sizes)):
            rot_parts = []
            for b in range(num_batches):
                base = b * curr_n
                perm = torch.roll(
                    torch.arange(base, base + curr_n, device=device),
                    shifts=1,
                )
                rot_parts.append(perm)
            tree_idx_rot.append(torch.cat(rot_parts, dim=0))
            if level_idx < len(strides):
                curr_n //= int(strides[level_idx])

    return tree_idx, tree_mask, tree_idx_rot, tree_bwd_idx


def test_updet_wrapper_contract_and_native_forward() -> None:
    """Verify SurfVolBatch contract tag and dataset-agnostic native forward outputs."""
    dataset = DummyPlasticityDataset(num_samples=2)
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    batch = next(iter(loader.get_test_loader()))

    wrapper = UPDEtModelWrapper(model_cls=StubPointCloudModel)
    assert wrapper.EXPECTED_BATCH_TYPE is SurfVolBatch
    assert isinstance(wrapper.get_torch_module(), nn.Module)

    preds = wrapper.forward(batch)
    assert set(preds.keys()) == {"surf_pred", "vol_pred"}
    assert preds["surf_pred"].shape == (2, 101, 2)
    assert preds["vol_pred"].shape == (2, 3030, 2)

    stub = wrapper.get_torch_module()
    assert isinstance(stub, StubPointCloudModel)
    assert stub.last_call["values"] is None
    assert stub.last_call["params"] is None
    assert stub.last_call["pos"].shape == (2, 101, 2)


def test_updet_wrapper_config_aliases_and_validation() -> None:
    """Verify SMART-compatible parameter_channels alias and upfront config checks."""
    wrapper = UPDEtModelWrapper(
        config={"parameter_channels": 3},
        model_cls=StubPointCloudModel,
    )
    assert wrapper.cond_dim == 3

    # Zero query channels must fail
    with pytest.raises(ValueError, match="query mode"):
        UPDEtModelWrapper(
            config={"surface_channels": 0, "volume_channels": 0},
            model_cls=StubPointCloudModel,
        )

    # dim not divisible by num_heads
    with pytest.raises(ValueError, match="divisible"):
        UPDEtModelWrapper(
            config={"dim": [64, 128], "num_heads": [6, 8]},
            model_cls=StubPointCloudModel,
        )

    # Odd head_dim breaks RoPE
    with pytest.raises(ValueError, match="must be even"):
        UPDEtModelWrapper(
            config={"dim": [20], "num_heads": [4], "strides": None},
            model_cls=StubPointCloudModel,
        )

    # head_dim < 2 * spatial_dim
    with pytest.raises(ValueError, match="must be >="):
        UPDEtModelWrapper(
            config={"dim": [4], "num_heads": [2], "strides": None},
            model_cls=StubPointCloudModel,
        )

    # Mismatched strides length
    with pytest.raises(ValueError, match="strides"):
        UPDEtModelWrapper(
            config={"dim": [64, 128], "strides": [4, 4]},
            model_cls=StubPointCloudModel,
        )

    # pad_2d_to_3d requires spatial_dim == 2
    with pytest.raises(ValueError, match="pad_2d_to_3d"):
        UPDEtModelWrapper(
            config={"spatial_dim": 3, "pad_2d_to_3d": True},
            model_cls=StubPointCloudModel,
        )

    # Invalid precision
    with pytest.raises(ValueError, match="Unsupported precision"):
        UPDEtModelWrapper(
            config={"precision": "int8"},
            model_cls=StubPointCloudModel,
        )

    # Invalid unpool_knn_k
    with pytest.raises(ValueError, match="unpool_knn_k"):
        UPDEtModelWrapper(
            config={"unpool_knn_k": 0},
            model_cls=StubPointCloudModel,
        )


def test_updet_wrapper_pad_2d_to_3d() -> None:
    """Verify optional 2D-to-3D zero-padding inside UPDEtModelWrapper."""
    dataset = DummyPlasticityDataset(num_samples=2)
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    batch = next(iter(loader.get_test_loader()))

    wrapper = UPDEtModelWrapper(
        config={"spatial_dim": 2, "pad_2d_to_3d": True},
        model_cls=StubPointCloudModel,
    )
    assert wrapper.effective_spatial_dim == 3

    stub = wrapper.get_torch_module()
    assert isinstance(stub, StubPointCloudModel)
    assert stub.init_kwargs["spatial_dim"] == 3

    _ = wrapper.forward(batch)
    for key in ("pos", "surf_query_pos", "vol_query_pos"):
        padded = stub.last_call[key]
        assert padded.shape[-1] == 3
        assert torch.all(padded[..., 2] == 0.0)


def test_updet_wrapper_params_normalization() -> None:
    """Verify 2D params pass-through, 3D squeezing, and error checks."""
    batch_base = SurfVolBatch(
        geo=torch.rand(2, 101, 2),
        surf_query_pos=torch.rand(2, 101, 2),
        vol_query_pos=torch.rand(2, 3030, 2),
        params=torch.rand(2, 1),
    )

    # cond_dim == 0 ignores batch.params
    wrapper_uncond = UPDEtModelWrapper(
        config={"cond_dim": 0},
        model_cls=StubPointCloudModel,
    )
    _ = wrapper_uncond.forward(batch_base)
    stub_uncond = wrapper_uncond.get_torch_module()
    assert isinstance(stub_uncond, StubPointCloudModel)
    assert stub_uncond.last_call["params"] is None

    # cond_dim == 1 keeps 2D (B, 1) and squeezes 3D (B, 1, 1) -> (B, 1)
    wrapper_cond = UPDEtModelWrapper(
        config={"cond_dim": 1},
        model_cls=StubPointCloudModel,
    )
    stub_cond = wrapper_cond.get_torch_module()
    assert isinstance(stub_cond, StubPointCloudModel)

    _ = wrapper_cond.forward(batch_base)
    assert stub_cond.last_call["params"].shape == (2, 1)

    batch_3d = SurfVolBatch(
        geo=batch_base.geo,
        surf_query_pos=batch_base.surf_query_pos,
        vol_query_pos=batch_base.vol_query_pos,
        params=torch.rand(2, 1, 1),
    )
    _ = wrapper_cond.forward(batch_3d)
    assert stub_cond.last_call["params"].shape == (2, 1)

    # Missing params when cond_dim > 0 raises ValueError
    batch_missing = SurfVolBatch(
        geo=batch_base.geo,
        surf_query_pos=batch_base.surf_query_pos,
        vol_query_pos=batch_base.vol_query_pos,
        params=None,
    )
    with pytest.raises(ValueError, match="batch.params must be provided"):
        wrapper_cond.forward(batch_missing)


@pytest.mark.parametrize("surface_channels", [1, 2])
def test_updet_wrapper_with_bidirectional_batch_loader_reconstruction(
    surface_channels: int,
) -> None:
    """Verify BatchLoader.reconstruct_predictions stitches uPDEt outputs with autograd."""
    dataset = DummyPlasticityDataset(num_samples=2, include_time=True)
    loader = DieDatasetSurfVolBatchLoader(
        test_samples=dataset,
        batch_size=2,
        surface_channels=surface_channels,
    )
    batch = next(iter(loader.get_test_loader()))

    wrapper = UPDEtModelWrapper(
        config={"cond_dim": 1, "surface_channels": surface_channels},
        model_cls=StubPointCloudModel,
    )
    native_preds = wrapper.forward(batch)
    assert set(native_preds.keys()) == {"surf_pred", "vol_pred"}

    reconstructed = loader.reconstruct_predictions(native_preds, batch)
    assert "displacements" in reconstructed
    assert reconstructed["displacements"].shape == (2, 101, 31, 2)

    # Confirm autograd flows back into the encapsulated model parameters
    loss = reconstructed["displacements"].pow(2).mean()
    loss.backward()
    grads = [
        p.grad
        for p in wrapper.get_torch_module().parameters()
        if p.grad is not None
    ]
    assert len(grads) > 0


def test_updet_wrapper_contract_mismatch_fails_fast() -> None:
    """Verify TrainingEngine and EvaluationEngine reject StandardBatchLoader + uPDEt."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_updet_contract_mismatch_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=2)
        incompatible_loader = StandardBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            test_samples=dataset,
            batch_size=2,
        )
        wrapper = UPDEtModelWrapper(model_cls=StubPointCloudModel)
        optimizer = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=1,
        )

        with pytest.raises(TypeError, match="Incompatible batch contract"):
            TrainingEngine(
                model_wrapper=wrapper,
                batch_loader=incompatible_loader,
                loss_engine=RelativeL2LossEngine(),
                optimizer=optimizer,
                checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
                logger=CliProgressMonitor(batch_size=2),
            )

        eval_engine = EvaluationEngine(
            runner=BatchedInferenceRunner(),
            denormalizer=StatisticalDenormalizer(),
            metrics_calc=PlasticityMetricsCalculator(),
            validator=DiePenetrationValidator(),
            profiler=HardwareProfiler(warmup_runs=1, timing_runs=1),
            exporter=CompositeReportExporter(),
        )
        with pytest.raises(TypeError, match="Incompatible batch contract"):
            eval_engine.evaluate(
                model=wrapper,
                checkpoint_path=None,
                batch_loader=incompatible_loader,
                stats_path=temp_dir / "unused_stats.json",
                output_dir=temp_dir / "eval_out",
                device=torch.device("cpu"),
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_updet_wrapper_training_engine_and_inference_end_to_end() -> None:
    """Verify full 2-epoch TrainingEngine and BatchedInferenceRunner flow on CPU."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_updet_e2e_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=4, include_time=True)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            test_samples=dataset,
            batch_size=2,
        )
        wrapper = UPDEtModelWrapper(
            config={"cond_dim": 1},
            model_cls=StubPointCloudModel,
        )
        loss_engine = CompositePhysicsLossEngine(lambda_contact=0.1)
        optimizer = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=2,
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=2)
        logger = CliProgressMonitor(batch_size=2)

        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=loss_engine,
            optimizer=optimizer,
            checkpointer=checkpointer,
            logger=logger,
            use_amp=False,
        )
        summary = engine.train(epochs=2, device=torch.device("cpu"))
        assert "best_val_loss" in summary
        assert summary["best_checkpoint"] is not None
        assert summary["best_checkpoint"].exists()

        runner = BatchedInferenceRunner()
        preds = runner.predict(
            model=wrapper,
            dataloader=loader.get_test_loader(),
            device=torch.device("cpu"),
            batch_loader=loader,
        )
        assert "surf_pred" in preds
        assert "vol_pred" in preds
        assert preds["displacements"].shape == (4, 101, 31, 2)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_updet_builder_backend_and_precision_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _UPDEtModelBuilder hardware detection, validation, and precision policy."""
    with pytest.raises(ValueError, match="Unsupported attention_backend"):
        _UPDEtModelBuilder.resolve_backend("invalid_backend")

    with pytest.raises(ValueError, match="Unsupported attention_backend"):
        UPDEtModelWrapper(
            config={"attention_backend": "invalid_backend"},
            model_cls=StubPointCloudModel,
        )

    # Pre-Ampere / missing flash_attn -> auto selects sdpa
    monkeypatch.setattr(
        updet_wrapper_module, "_cuda_ampere_bf16_available", lambda device=None: False
    )
    monkeypatch.setattr(updet_wrapper_module, "_flash_attn_available", lambda: False)
    assert _UPDEtModelBuilder.resolve_backend("auto") == "sdpa"
    assert _UPDEtModelBuilder.resolve_backend("flash") == "flash"
    assert _UPDEtModelBuilder.resolve_backend("sdpa") == "sdpa"

    # bf16 automatically downgrades to fp32 with UserWarning when Ampere bf16 unavailable
    with pytest.warns(UserWarning, match="Downgrading precision to 'fp32'"):
        resolved_prec = _UPDEtModelBuilder.resolve_precision("bf16", "sdpa")
    assert resolved_prec == "fp32"

    # fp16 emits GP102 throughput warning on Pascal SM 6.1
    monkeypatch.setattr(
        updet_wrapper_module, "_is_pascal_gp102", lambda device=None: True
    )
    with pytest.warns(UserWarning, match="1/64th of FP32 throughput"):
        assert _UPDEtModelBuilder.resolve_precision("fp16", "sdpa") == "fp16"

    # Ampere+ with flash_attn -> auto selects flash for CUDA, but sdpa for explicit CPU
    monkeypatch.setattr(
        updet_wrapper_module, "_cuda_ampere_bf16_available", lambda device=None: True
    )
    monkeypatch.setattr(updet_wrapper_module, "_flash_attn_available", lambda: True)
    assert _UPDEtModelBuilder.resolve_backend("auto", device=torch.device("cuda")) == "flash"
    assert _UPDEtModelBuilder.resolve_backend("auto", device=torch.device("cpu")) == "sdpa"
    assert _UPDEtModelBuilder.resolve_precision("bf16", "flash") == "bf16"


def test_updet_module_surgery_and_state_dict_portability() -> None:
    """Verify SDPA Module Surgery preserves exact state_dict keys and untouched flash path."""
    from updet import BallFlashAttention, PointCloudCrossAttention, PointCloudModel
    from updet_sdpa import BallSDPAAttention, PointCloudCrossSDPAAttention

    base_cfg: Dict[str, Any] = {
        "spatial_dim": 2,
        "in_channels": 0,
        "out_channels": 2,
        "surface_channels": 2,
        "volume_channels": 2,
        "cond_dim": 1,
        "dim": [32, 64],
        "num_layers": [2, 1],
        "num_heads": [4, 4],
        "ball_size": [32, 32],
        "strides": [4],
        "precision": "fp32",
    }

    raw_model = PointCloudModel(**base_cfg)
    sdpa_wrapper = UPDEtModelWrapper(config={**base_cfg, "attention_backend": "sdpa"})
    flash_wrapper = UPDEtModelWrapper(config={**base_cfg, "attention_backend": "flash"})

    sdpa_model = sdpa_wrapper.get_torch_module()
    flash_model = flash_wrapper.get_torch_module()

    assert sdpa_wrapper.resolved_attention_backend == "sdpa"
    assert flash_wrapper.resolved_attention_backend == "flash"

    # All attention blocks on SDPA model must be replaced with SDPA subclasses
    for level_blocks in (*sdpa_model.encoder_blocks, *sdpa_model.decoder_blocks):
        for block in level_blocks:
            assert isinstance(block.attention, BallSDPAAttention)
    for level_blocks in (
        *sdpa_model.query_encoder_blocks,
        *sdpa_model.query_decoder_blocks,
    ):
        for block in level_blocks:
            assert isinstance(block.attention, PointCloudCrossSDPAAttention)

    # Flash backend must leave PointCloudModel completely untouched
    for level_blocks in (*flash_model.encoder_blocks, *flash_model.decoder_blocks):
        for block in level_blocks:
            assert type(block.attention) is BallFlashAttention
    for level_blocks in (
        *flash_model.query_encoder_blocks,
        *flash_model.query_decoder_blocks,
    ):
        for block in level_blocks:
            assert type(block.attention) is PointCloudCrossAttention

    # Bidirectional strict state_dict compatibility across raw, flash, and sdpa models
    assert set(sdpa_model.state_dict().keys()) == set(raw_model.state_dict().keys())
    assert set(flash_model.state_dict().keys()) == set(raw_model.state_dict().keys())
    raw_model.load_state_dict(sdpa_model.state_dict(), strict=True)
    sdpa_model.load_state_dict(raw_model.state_dict(), strict=True)

    # Strict flash mode on CPU preserves original ImportError or ValueError
    x_dummy = torch.randn(2, 32, 32)
    pos_dummy = torch.randn(2, 32, 2)
    with pytest.raises((ImportError, ValueError)):
        flash_model.encoder_blocks[0][0].attention(x_dummy, pos_dummy, ball_size=32)


def test_updet_sdpa_attention_numerical_parity() -> None:
    """Verify BallSDPAAttention and PointCloudCrossSDPAAttention match naive attention."""
    from updet_sdpa import BallSDPAAttention, PointCloudCrossSDPAAttention

    torch.manual_seed(0)

    # 1. Local ball self-attention parity
    ball_attn = BallSDPAAttention(
        dim=32, num_heads=4, ball_size=16, spatial_dim=2, dropout=0.0
    ).eval()
    x = torch.randn(2, 32, 32, requires_grad=True)
    pos = torch.randn(2, 32, 2)
    out_sdpa = ball_attn(x, pos)

    # Explicit reference calculation
    x_ref = x.detach().clone().requires_grad_(True)
    qkv = rearrange(
        ball_attn.qkv(ball_attn.norm(x_ref)),
        "b (n s) (three h d) -> (b n) s three h d",
        s=16,
        three=3,
        h=4,
        d=8,
    )
    qkv = ball_attn._apply_rope(qkv, pos, 16)
    q = rearrange(qkv[:, :, 0], "g s h d -> g h s d")
    k = rearrange(qkv[:, :, 1], "g s h d -> g h s d")
    v = rearrange(qkv[:, :, 2], "g s h d -> g h s d")
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(8)
    ref_attn = torch.matmul(F.softmax(scores, dim=-1), v)
    ref_attn = rearrange(ref_attn, "(b n) h s d -> b (n s) (h d)", b=2)
    out_ref = ball_attn.proj(ref_attn)

    assert torch.allclose(out_sdpa, out_ref, atol=1e-5, rtol=1e-5)
    out_sdpa.sum().backward()
    out_ref.sum().backward()
    assert x.grad is not None and x_ref.grad is not None
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Point-cloud cross-attention parity
    cross_attn = PointCloudCrossSDPAAttention(
        dim_q=32, dim_kv=64, out_dim=32, num_heads=4, spatial_dim=2, dropout=0.0
    ).eval()
    qx = torch.randn(2, 24, 32, requires_grad=True)
    sx = torch.randn(2, 16, 64, requires_grad=True)
    qpos = torch.randn(2, 24, 2)
    spos = torch.randn(2, 16, 2)
    out_cross_sdpa = cross_attn(qx, sx, qpos, spos)

    qx_ref = qx.detach().clone().requires_grad_(True)
    sx_ref = sx.detach().clone().requires_grad_(True)
    q_c, k_c, v_c = cross_attn._prepare_qkv(qx_ref, sx_ref, qpos, spos)
    scores_c = torch.matmul(q_c, k_c.transpose(-2, -1)) / math.sqrt(8)
    ref_c = torch.matmul(F.softmax(scores_c, dim=-1), v_c)
    out_cross_ref = cross_attn.out_proj(rearrange(ref_c, "b h n d -> b n (h d)"))

    assert torch.allclose(out_cross_sdpa, out_cross_ref, atol=1e-5, rtol=1e-5)
    out_cross_sdpa.sum().backward()
    out_cross_ref.sum().backward()
    assert qx.grad is not None and qx_ref.grad is not None
    assert sx.grad is not None and sx_ref.grad is not None
    assert torch.allclose(qx.grad, qx_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sx.grad, sx_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cond_dim", [0, 1])
def test_updet_real_point_cloud_model_cpu_sdpa_forward_backward(
    monkeypatch: pytest.MonkeyPatch,
    cond_dim: int,
) -> None:
    """Execute real PointCloudModel + SDPA Module Surgery end-to-end on CPU."""
    import updet as updet_module

    monkeypatch.setattr(updet_module, "prepare_tree", _deterministic_prepare_tree)

    dataset = DummyPlasticityDataset(num_samples=2, include_time=(cond_dim > 0))
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    batch = next(iter(loader.get_test_loader()))

    with pytest.warns(UserWarning, match="Downgrading precision to 'fp32'"):
        wrapper = UPDEtModelWrapper(
            config={
                "cond_dim": cond_dim,
                "dim": [16, 32],
                "num_layers": [2, 1],
                "num_heads": [2, 4],
                "ball_size": [32, 32],
                "strides": [4],
                "precision": "bf16",
                "attention_backend": "auto",
                "device": "cpu",
            }
        )

    assert wrapper.resolved_attention_backend == "sdpa"
    assert wrapper.precision == "fp32"

    native_preds = wrapper.forward(batch)
    reconstructed = loader.reconstruct_predictions(native_preds, batch)
    assert reconstructed["displacements"].shape == (2, 101, 31, 2)

    loss_engine = RelativeL2LossEngine()
    loss, _ = loss_engine.compute(reconstructed, batch.targets, batch)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [
        p.grad
        for p in wrapper.get_torch_module().parameters()
        if p.grad is not None
    ]
    assert len(grads) > 0


@pytest.mark.skipif(
    not _real_updet_cuda_available(),
    reason="Requires CUDA and balltree installed.",
)
@pytest.mark.parametrize("cond_dim", [0, 1])
def test_updet_real_point_cloud_model_cuda_forward_backward(cond_dim: int) -> None:
    """Execute real PointCloudModel forward, reconstruction, and backward on CUDA."""
    device = torch.device("cuda")
    dataset = DummyPlasticityDataset(num_samples=2, include_time=(cond_dim > 0))
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    batch = next(iter(loader.get_test_loader())).to(device)

    wrapper = UPDEtModelWrapper(
        config={
            "cond_dim": cond_dim,
            "dim": [32, 64],
            "num_layers": [1, 1],
            "num_heads": [4, 4],
            "ball_size": [32, 32],
            "strides": [4],
            "precision": "fp32",
        }
    )
    wrapper.get_torch_module().to(device)

    native_preds = wrapper.forward(batch)
    reconstructed = loader.reconstruct_predictions(native_preds, batch)
    assert reconstructed["displacements"].shape == (2, 101, 31, 2)

    loss_engine = RelativeL2LossEngine()
    loss, _ = loss_engine.compute(reconstructed, batch.targets, batch)
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.skipif(
    not _real_updet_cuda_available(),
    reason="Requires CUDA and balltree installed.",
)
def test_updet_real_training_engine_cuda_smoke() -> None:
    """Run a 1-epoch TrainingEngine smoke test with real PointCloudModel on CUDA."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_updet_cuda_smoke_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )
        wrapper = UPDEtModelWrapper(
            config={
                "cond_dim": 0,
                "dim": [32, 64],
                "num_layers": [1, 1],
                "num_heads": [4, 4],
                "ball_size": [32, 32],
                "strides": [4],
                "precision": "fp32",
            }
        )
        optimizer = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-4,
            epochs=1,
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=RelativeL2LossEngine(),
            optimizer=optimizer,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
            logger=CliProgressMonitor(batch_size=2),
            use_amp=False,
        )
        summary = engine.train(epochs=1, device=torch.device("cuda"))
        assert summary["best_checkpoint"] is not None
        assert summary["best_checkpoint"].exists()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

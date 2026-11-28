"""Unit and integration tests for UPDEtModelWrapper and SurfVolBatch reuse."""

import importlib.util
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pytest
import torch
import torch.nn as nn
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
from src.training.wrappers.updet_wrapper import UPDEtModelWrapper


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
    """Return True only when CUDA, bf16, balltree, and flash_attn are all present."""
    if not torch.cuda.is_available():
        return False
    if not torch.cuda.is_bf16_supported():
        return False
    return (
        importlib.util.find_spec("balltree") is not None
        and importlib.util.find_spec("flash_attn") is not None
    )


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


@pytest.mark.skipif(
    not _real_updet_cuda_available(),
    reason="Requires CUDA with bf16, balltree, and flash_attn installed.",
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
    reason="Requires CUDA with bf16, balltree, and flash_attn installed.",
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

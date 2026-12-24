"""Unit and integration tests for PLTModelWrapper, PointSetBatch, and loader."""

import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Optional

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
    DieDatasetPointSetBatchLoader,
    DieDatasetSurfVolBatchLoader,
    StandardBatchLoader,
)
from src.training.checkpoints import TorchCheckpointHandler
from src.training.contracts import PointSetBatch
from src.training.engine import TrainingEngine
from src.training.loggers import CliProgressMonitor
from src.training.losses import (
    CompositePhysicsLossEngine,
    RelativeL2LossEngine,
)
from src.training.optimizers import OptimizerFactory
from src.training.wrappers import plt_wrapper as plt_wrapper_module
from src.training.wrappers.plt_wrapper import (
    PLTModelWrapper,
    _FourierConditionEncoder,
    _resolve_attention_backend,
)


class DummyPlasticityDataset(Dataset):
    """Generates synthetic 2D elastoplastic forging samples for PLT tests."""

    def __init__(
        self,
        num_samples: int = 4,
        include_time: bool = False,
        nx: int = 101,
        ny: int = 31,
    ) -> None:
        self.num_samples = num_samples
        self.include_time = include_time
        self.nx = nx
        self.ny = ny

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        die_x = np.linspace(-49.65, 0.35, self.nx, dtype=np.float32)
        die_y = 20.0 + 5.0 * np.sin(die_x / 10.0 + 0.1 * idx).astype(np.float32)
        die = np.stack([die_x, die_y], axis=-1)

        x_grid = np.linspace(-49.65, 0.35, self.nx, dtype=np.float32)
        y_grid = np.linspace(0.0, 14.9, self.ny, dtype=np.float32)
        xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
        coords_initial = np.stack([xx, yy], axis=-1)

        ux = 0.5 * np.sin(xx / 10.0).astype(np.float32)
        uy = -1.0 * np.cos(yy / 5.0).astype(np.float32)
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


class StubPLTModel(nn.Module):
    """CPU-executable stub matching external/PLT's PLT constructor and forward API."""

    def __init__(
        self,
        *,
        source_channels: int,
        out_channels: int,
        spatial_dim: int,
        hidden_channels: int = 32,
        condition_encoder: Optional[nn.Module] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.init_kwargs: Dict[str, Any] = {
            "source_channels": source_channels,
            "out_channels": out_channels,
            "spatial_dim": spatial_dim,
            "hidden_channels": hidden_channels,
            **kwargs,
        }
        self.source_channels = source_channels
        self.out_channels = out_channels
        self.spatial_dim = spatial_dim
        self.condition_encoder = condition_encoder

        self.src_proj = nn.Linear(spatial_dim + source_channels, hidden_channels)
        self.qry_proj = nn.Linear(spatial_dim, hidden_channels)
        self.out_head = nn.Linear(hidden_channels, out_channels)
        self.last_call: Dict[str, Any] = {}

    def forward(
        self,
        source_values: Optional[torch.Tensor],
        source_coordinates: torch.Tensor,
        query_coordinates: torch.Tensor,
        *,
        source_weights: Optional[torch.Tensor] = None,
        source_mask: Optional[torch.Tensor] = None,
        query_mask: Optional[torch.Tensor] = None,
        neighborhood: Any = None,
        source_neighborhood: Any = None,
        center_neighborhood: Any = None,
        source_center_indices: Optional[torch.Tensor] = None,
        global_source_indices: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_call = {
            "source_values": source_values,
            "source_coordinates": source_coordinates,
            "query_coordinates": query_coordinates,
            "source_weights": source_weights,
            "source_mask": source_mask,
            "query_mask": query_mask,
            "neighborhood": neighborhood,
            "source_neighborhood": source_neighborhood,
            "center_neighborhood": center_neighborhood,
            "source_center_indices": source_center_indices,
            "global_source_indices": global_source_indices,
            "condition": condition,
        }
        src_in = (
            source_coordinates
            if source_values is None
            else torch.cat([source_coordinates, source_values], dim=-1)
        )
        src_ctx = self.src_proj(src_in).mean(dim=1, keepdim=True)
        qry_feat = torch.tanh(self.qry_proj(query_coordinates) + src_ctx)
        if condition is not None and self.condition_encoder is not None:
            cond_emb = self.condition_encoder(condition)
            qry_feat = qry_feat + cond_emb[:, None, : qry_feat.shape[-1]]
        return self.out_head(qry_feat)


def _dummy_stats() -> Dict[str, Any]:
    """Return synthetic statistical_data.json moments matching DatasetNormalizer."""
    return {
        "die_boundary": {
            "per_channel": {
                "mean": [-24.65, 20.0],
                "std": [14.5, 3.5],
            }
        },
        "displacements": {
            "per_channel": {
                "mean": [0.0, -0.5],
                "std": [0.4, 0.8],
            }
        },
    }


def test_point_set_batch_contract_and_device_transfer() -> None:
    """Verify PointSetBatch batch_size, shared query aliasing, and .to(device)."""
    src = torch.rand(2, 16, 2)
    batch = PointSetBatch(
        source_coords=src,
        query_coords=src,
        source_values=torch.rand(2, 16, 1),
        source_weights=torch.full((2, 16), 1.0 / 16.0),
        condition=torch.rand(2, 1),
        targets={"displacements": torch.rand(2, 4, 4, 2)},
        metadata={"coords_initial": torch.rand(2, 4, 4, 2)},
    )
    assert batch.batch_size == 2

    moved = batch.to(torch.device("cpu"))
    assert moved.batch_size == 2
    assert moved.query_coords is moved.source_coords
    assert moved.source_values is not None
    assert moved.condition is not None
    assert "displacements" in moved.targets
    assert "coords_initial" in moved.metadata


def test_die_dataset_point_set_loader_full_and_subsampled_queries() -> None:
    """Verify full-mesh collation, geometry caching, and train-only query subsampling."""
    dataset = DummyPlasticityDataset(num_samples=4, include_time=True, nx=11, ny=5)
    stats = _dummy_stats()
    loader = DieDatasetPointSetBatchLoader(
        train_samples=dataset,
        val_samples=dataset,
        test_samples=dataset,
        batch_size=2,
        stats=stats,
        radius=0.25,
        max_neighbors=16,
        train_query_points=12,
        query_seed=7,
    )
    assert loader.BATCH_TYPE is PointSetBatch

    train_batch = next(iter(loader.get_train_loader()))
    assert isinstance(train_batch, PointSetBatch)
    assert train_batch.source_coords.shape == (2, 55, 2)
    assert train_batch.query_coords.shape == (2, 12, 2)
    assert train_batch.source_values is not None
    assert train_batch.source_values.shape == (2, 55, 1)
    assert train_batch.source_weights is not None
    assert torch.allclose(
        train_batch.source_weights.sum(dim=-1),
        torch.ones(2),
        atol=1e-5,
    )
    assert train_batch.source_neighbor_indices is not None
    assert train_batch.source_neighbor_indices.shape == (1, 55, 16)
    assert train_batch.query_indices is not None
    assert train_batch.query_indices.shape == (2, 12)
    assert train_batch.condition is not None
    assert train_batch.condition.shape == (2, 1)
    assert train_batch.targets["displacements"].shape == (2, 12, 2)
    assert train_batch.targets["raw_displacements"].shape == (2, 11, 5, 2)

    # Validation and test splits must always evaluate the full 11x5 = 55 mesh
    val_batch = next(iter(loader.get_val_loader()))
    assert val_batch.query_indices is None
    assert val_batch.query_coords is val_batch.source_coords
    assert val_batch.query_coords.shape == (2, 55, 2)
    assert val_batch.targets["displacements"].shape == (2, 11, 5, 2)

    # Reconstruction maps flat outputs back into (B, nx, ny, 2) on full mesh
    reconstructed_val = loader.reconstruct_predictions(
        {"field_pred": torch.randn(2, 55, 2)},
        val_batch,
    )
    assert reconstructed_val["displacements"].shape == (2, 11, 5, 2)

    # Reconstruction keeps subsampled (B, 12, 2) layout during subsampled training
    reconstructed_train = loader.reconstruct_predictions(
        {"field_pred": torch.randn(2, 12, 2)},
        train_batch,
    )
    assert reconstructed_train["displacements"].shape == (2, 12, 2)


def test_plt_wrapper_config_aliases_and_validation() -> None:
    """Verify SMART-compatible parameter_channels alias and upfront config checks."""
    wrapper = PLTModelWrapper(
        config={"parameter_channels": 2, "hidden_channels": 32, "heads": 4, "qk_channels": 16},
        model_cls=StubPLTModel,
    )
    assert wrapper.EXPECTED_BATCH_TYPE is PointSetBatch
    assert wrapper.cond_dim == 2
    assert wrapper.conditioning == "zero_adanorm"

    # Invalid spatial_dim
    with pytest.raises(ValueError, match="spatial_dim"):
        PLTModelWrapper(config={"spatial_dim": 4}, model_cls=StubPLTModel)

    # hidden_channels not divisible by heads
    with pytest.raises(ValueError, match="divisible"):
        PLTModelWrapper(
            config={"hidden_channels": 30, "heads": 4},
            model_cls=StubPLTModel,
        )

    # qk_channels not divisible by heads
    with pytest.raises(ValueError, match="qk_channels"):
        PLTModelWrapper(
            config={"hidden_channels": 32, "heads": 4, "qk_channels": 10},
            model_cls=StubPLTModel,
        )

    # Invalid radius
    with pytest.raises(ValueError, match="radius"):
        PLTModelWrapper(config={"radius": 0.0}, model_cls=StubPLTModel)

    # Invalid attention_backend
    with pytest.raises(ValueError, match="Unsupported attention_backend"):
        PLTModelWrapper(
            config={"attention_backend": "flash"},
            model_cls=StubPLTModel,
        )

    # Invalid source_execution
    with pytest.raises(ValueError, match="Unsupported source_execution"):
        PLTModelWrapper(
            config={"source_execution": "invalid"},
            model_cls=StubPLTModel,
        )


def test_plt_backend_resolution_pascal_ampere_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Triton SM >= 7.0 gating prevents JIT crashes on Pascal SM 6.1 and CPU."""
    with pytest.raises(ValueError, match="Unsupported attention_backend"):
        _resolve_attention_backend("invalid")

    # Pre-Volta / Pascal SM 6.1 or CPU -> auto resolves to 'csr'
    monkeypatch.setattr(
        plt_wrapper_module,
        "_cuda_triton_sm70_available",
        lambda device=None: False,
    )
    assert _resolve_attention_backend("auto") == "csr"
    assert _resolve_attention_backend("csr") == "csr"
    with pytest.warns(UserWarning, match="Downgrading attention_backend to 'csr'"):
        assert _resolve_attention_backend("csr_fused") == "csr"

    # Volta/Turing/Ampere+ (SM >= 7.0 + Triton) -> auto selects 'csr_fused' when dropout=0
    monkeypatch.setattr(
        plt_wrapper_module,
        "_cuda_triton_sm70_available",
        lambda device=None: True,
    )
    assert _resolve_attention_backend("auto", dropout=0.0) == "csr_fused"
    assert _resolve_attention_backend("auto", dropout=0.1) == "csr"
    assert _resolve_attention_backend("auto", attention_normalization="integral") == "csr"
    assert _resolve_attention_backend("csr") == "csr"
    assert _resolve_attention_backend("csr_fused") == "csr_fused"


def test_fourier_condition_encoder_shapes() -> None:
    """Verify _FourierConditionEncoder handles scalar and multi-dim conditions."""
    enc_1d = _FourierConditionEncoder(cond_dim=1, embedding_dim=32, frequencies=8)
    out_1d = enc_1d(torch.rand(4, 1))
    assert out_1d.shape == (4, 32)
    assert enc_1d(torch.rand(4)).shape == (4, 32)

    enc_3d = _FourierConditionEncoder(cond_dim=3, embedding_dim=48, frequencies=8)
    assert enc_3d(torch.rand(4, 3)).shape == (4, 48)

    with pytest.raises(ValueError, match="Expected condition"):
        enc_3d(torch.rand(4, 2))


def test_plt_wrapper_condition_and_source_validation() -> None:
    """Verify condition/source_values error handling inside PLTModelWrapper.forward."""
    batch = PointSetBatch(
        source_coords=torch.rand(2, 16, 2),
        query_coords=torch.rand(2, 16, 2),
        source_values=torch.rand(2, 16, 1),
        source_weights=torch.full((2, 16), 1.0 / 16.0),
        condition=None,
    )

    wrapper_cond = PLTModelWrapper(
        config={
            "cond_dim": 1,
            "hidden_channels": 16,
            "heads": 2,
            "qk_channels": 8,
            "condition_embedding_dim": 16,
        },
        model_cls=StubPLTModel,
    )
    with pytest.raises(ValueError, match="batch.condition must be provided"):
        wrapper_cond.forward(batch)

    # 3D condition (B, 1, 1) is squeezed cleanly to (B, 1)
    batch_with_3d_cond = PointSetBatch(
        source_coords=batch.source_coords,
        query_coords=batch.query_coords,
        source_values=batch.source_values,
        source_weights=batch.source_weights,
        condition=torch.rand(2, 1, 1),
    )
    preds = wrapper_cond.forward(batch_with_3d_cond)
    assert preds["field_pred"].shape == (2, 16, 2)

    # Missing source_values when source_channels > 0 raises ValueError
    batch_no_vals = PointSetBatch(
        source_coords=batch.source_coords,
        query_coords=batch.query_coords,
        source_values=None,
    )
    wrapper_uncond = PLTModelWrapper(
        config={"cond_dim": 0, "hidden_channels": 16, "heads": 2, "qk_channels": 8},
        model_cls=StubPLTModel,
    )
    with pytest.raises(ValueError, match="batch.source_values must be provided"):
        wrapper_uncond.forward(batch_no_vals)


@pytest.mark.parametrize("cond_dim", [0, 1])
@pytest.mark.parametrize("train_query_points", [None, 24])
def test_plt_real_model_cpu_forward_backward(
    cond_dim: int,
    train_query_points: Optional[int],
) -> None:
    """Execute real external/PLT PLT model forward, reconstruction, and backward on CPU."""
    dataset = DummyPlasticityDataset(
        num_samples=2,
        include_time=(cond_dim > 0),
        nx=11,
        ny=5,
    )
    loader = DieDatasetPointSetBatchLoader(
        train_samples=dataset,
        val_samples=dataset,
        batch_size=2,
        stats=_dummy_stats(),
        radius=0.25,
        max_neighbors=16,
        train_query_points=train_query_points,
    )
    batch = next(iter(loader.get_train_loader()))

    wrapper = PLTModelWrapper(
        config={
            "spatial_dim": 2,
            "source_channels": 1,
            "out_channels": 2,
            "cond_dim": cond_dim,
            "hidden_channels": 16,
            "source_layers": 2,
            "layers": 2,
            "heads": 2,
            "qk_channels": 8,
            "radius": 0.25,
            "max_neighbors": 16,
            "global_tokens": 4,
            "global_every": 1,
            "condition_embedding_dim": 16,
            "condition_fourier_frequencies": 4,
            "attention_backend": "auto",
            "device": "cpu",
        }
    )
    assert wrapper.resolved_attention_backend == "csr"

    native_preds = wrapper.forward(batch)
    expected_n_qry = 55 if train_query_points is None else train_query_points
    assert set(native_preds.keys()) == {"field_pred"}
    assert native_preds["field_pred"].shape == (2, expected_n_qry, 2)

    reconstructed = loader.reconstruct_predictions(native_preds, batch)
    if train_query_points is None:
        assert reconstructed["displacements"].shape == (2, 11, 5, 2)
    else:
        assert reconstructed["displacements"].shape == (2, train_query_points, 2)

    loss_engine = RelativeL2LossEngine()
    loss, components = loss_engine.compute(reconstructed, batch.targets, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert "loss_rel_l2" in components
    grads = [
        p.grad
        for p in wrapper.get_torch_module().parameters()
        if p.grad is not None
    ]
    assert len(grads) > 0


def test_plt_real_model_generic_point_cloud_fallback_without_neighbor_cache() -> None:
    """Verify PLTModelWrapper works on arbitrary uncached point clouds (source_channels=0)."""
    torch.manual_seed(0)
    src_coords = torch.rand(2, 20, 2)
    qry_coords = torch.rand(2, 12, 2)
    batch = PointSetBatch(
        source_coords=src_coords,
        query_coords=qry_coords,
        source_values=None,
        source_weights=torch.full((2, 20), 1.0 / 20.0),
        source_neighbor_indices=None,
    )
    wrapper = PLTModelWrapper(
        config={
            "spatial_dim": 2,
            "source_channels": 0,
            "out_channels": 1,
            "cond_dim": 0,
            "hidden_channels": 16,
            "source_layers": 2,
            "layers": 1,
            "heads": 2,
            "qk_channels": 8,
            "radius": 0.4,
            "max_neighbors": 8,
            "global_tokens": 4,
            "attention_backend": "csr",
        }
    )
    preds = wrapper.forward(batch)
    assert preds["field_pred"].shape == (2, 12, 1)
    assert torch.isfinite(preds["field_pred"]).all()


def test_plt_wrapper_contract_mismatch_fails_fast() -> None:
    """Verify TrainingEngine and EvaluationEngine reject SurfVol/Standard loaders + PLT."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_plt_contract_mismatch_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=2, nx=11, ny=5)
        surf_vol_loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            test_samples=dataset,
            batch_size=2,
        )
        std_loader = StandardBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            test_samples=dataset,
            batch_size=2,
        )
        wrapper = PLTModelWrapper(
            config={"hidden_channels": 16, "heads": 2, "qk_channels": 8},
            model_cls=StubPLTModel,
        )
        optimizer = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=1,
        )

        for bad_loader in (surf_vol_loader, std_loader):
            with pytest.raises(TypeError, match="Incompatible batch contract"):
                TrainingEngine(
                    model_wrapper=wrapper,
                    batch_loader=bad_loader,
                    loss_engine=RelativeL2LossEngine(),
                    optimizer=optimizer,
                    checkpointer=TorchCheckpointHandler(
                        checkpoint_dir=temp_dir,
                        keep_last_n=1,
                    ),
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
                    batch_loader=bad_loader,
                    stats_path=temp_dir / "unused_stats.json",
                    output_dir=temp_dir / "eval_out",
                    device=torch.device("cpu"),
                )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_plt_training_engine_and_evaluation_engine_end_to_end() -> None:
    """Verify full 2-epoch TrainingEngine + CompositePhysicsLoss + EvaluationEngine flow."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_plt_e2e_"))
    try:
        stats = _dummy_stats()
        stats_path = temp_dir / "statistical_data.json"
        stats_path.write_text(json.dumps(stats), encoding="utf-8")

        dataset = DummyPlasticityDataset(
            num_samples=4,
            include_time=True,
            nx=11,
            ny=5,
        )
        loader = DieDatasetPointSetBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            test_samples=dataset,
            batch_size=2,
            stats=stats,
            radius=0.25,
            max_neighbors=16,
        )
        wrapper = PLTModelWrapper(
            config={
                "spatial_dim": 2,
                "source_channels": 1,
                "out_channels": 2,
                "cond_dim": 1,
                "hidden_channels": 16,
                "source_layers": 2,
                "layers": 1,
                "heads": 2,
                "qk_channels": 8,
                "radius": 0.25,
                "max_neighbors": 16,
                "global_tokens": 4,
                "condition_embedding_dim": 16,
                "condition_fourier_frequencies": 4,
                "attention_backend": "csr",
            }
        )
        loss_engine = CompositePhysicsLossEngine(lambda_contact=0.1)
        optimizer = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=2,
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=temp_dir / "ckpts", keep_last_n=2)
        logger = CliProgressMonitor(batch_size=2)

        train_engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=loss_engine,
            optimizer=optimizer,
            checkpointer=checkpointer,
            logger=logger,
            use_amp=False,
        )
        train_summary = train_engine.train(epochs=2, device=torch.device("cpu"))
        assert "best_val_loss" in train_summary
        assert train_summary["best_checkpoint"] is not None
        assert train_summary["best_checkpoint"].exists()

        # Run full EvaluationEngine pipeline (using loader fallback without test_npz_path)
        eval_engine = EvaluationEngine(
            runner=BatchedInferenceRunner(),
            denormalizer=StatisticalDenormalizer(),
            metrics_calc=PlasticityMetricsCalculator(),
            validator=DiePenetrationValidator(),
            profiler=HardwareProfiler(warmup_runs=1, timing_runs=2),
            exporter=CompositeReportExporter(),
        )
        eval_summary = eval_engine.evaluate(
            model=wrapper,
            checkpoint_path=train_summary["best_checkpoint"],
            batch_loader=loader,
            stats_path=stats_path,
            output_dir=temp_dir / "eval_out",
            device=torch.device("cpu"),
        )
        assert "rel_l2_overall" in eval_summary["physical_metrics"]
        assert "joint_4channel_rel_l2" in eval_summary["physical_metrics"]
        assert "max_die_penetration_mm" in eval_summary["feasibility_metrics"]
        assert eval_summary["computational_metrics"]["total_parameters"] > 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires CUDA GPU.",
)
@pytest.mark.parametrize("cond_dim", [0, 1])
def test_plt_real_model_cuda_forward_backward(cond_dim: int) -> None:
    """Execute real PLT forward, reconstruction, and backward on CUDA."""
    device = torch.device("cuda")
    dataset = DummyPlasticityDataset(
        num_samples=2,
        include_time=(cond_dim > 0),
        nx=21,
        ny=9,
    )
    loader = DieDatasetPointSetBatchLoader(
        test_samples=dataset,
        batch_size=2,
        stats=_dummy_stats(),
        radius=0.2,
        max_neighbors=24,
    )
    batch = next(iter(loader.get_test_loader())).to(device)

    wrapper = PLTModelWrapper(
        config={
            "spatial_dim": 2,
            "source_channels": 1,
            "out_channels": 2,
            "cond_dim": cond_dim,
            "hidden_channels": 32,
            "source_layers": 2,
            "layers": 2,
            "heads": 4,
            "qk_channels": 16,
            "radius": 0.2,
            "max_neighbors": 24,
            "global_tokens": 4,
            "condition_embedding_dim": 32,
            "condition_fourier_frequencies": 8,
            "attention_backend": "auto",
            "device": device,
        }
    )
    wrapper.get_torch_module().to(device)

    preds = wrapper.forward(batch)
    reconstructed = loader.reconstruct_predictions(preds, batch)
    assert reconstructed["displacements"].shape == (2, 21, 9, 2)

    loss_engine = RelativeL2LossEngine()
    loss, _ = loss_engine.compute(reconstructed, batch.targets, batch)
    loss.backward()
    assert torch.isfinite(loss)

"""Unit and integration tests for the TrainingEngine subsystem."""

import shutil
import tempfile
from pathlib import Path
from typing import Dict
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.training.batch_loaders import (
    DieDatasetSurfVolBatchLoader,
    StandardBatchLoader,
    SurfVolBatchLoader,
)
from src.training.checkpoints import TorchCheckpointHandler
from src.training.contracts import SurfVolBatch
from src.training.engine import TrainingEngine
from src.training.loggers import CliProgressMonitor, JsonMetricsLogger
from src.training.losses import (
    CompositePhysicsLossEngine,
    MSELossEngine,
    PLTPerSampleRelL2LossEngine,
    RelativeL2LossEngine,
    SMARTCombinedRelL2LossEngine,
    UPDEtChannelRelL2LossEngine,
)
from src.training.optimizers import (
    CompositeKillSwitch,
    ConvergenceRateKillSwitch,
    EarlyStoppingKillSwitch,
    Lion,
    NaNOrDivergenceKillSwitch,
    OptimizerController,
    OptimizerFactory,
    StandardOptimizer,
)
from src.training.wrappers.smart_wrapper import SMARTModelWrapper


class DummyPlasticityDataset(Dataset):
    """Generates synthetic 2D plasticity simulation samples for unit testing."""

    def __init__(self, num_samples: int = 4) -> None:
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        # Die contour: (101, 2)
        die_x = np.linspace(-49.65, 0.35, 101, dtype=np.float32)
        die_y = 20.0 + 5.0 * np.sin(die_x / 10.0).astype(np.float32)
        die = np.stack([die_x, die_y], axis=-1)

        # Initial coords: (101, 31, 2)
        x_grid = np.linspace(-49.65, 0.35, 101, dtype=np.float32)
        y_grid = np.linspace(0.0, 14.9, 31, dtype=np.float32)
        xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
        coords_initial = np.stack([xx, yy], axis=-1)

        # Displacements: (101, 31, 2)
        ux = 0.5 * np.sin(xx).astype(np.float32)
        uy = -1.0 * np.cos(yy).astype(np.float32)
        displacements = np.stack([ux, uy], axis=-1)

        return {
            "die_boundary": die,
            "coords_initial": coords_initial,
            "displacements": displacements,
        }


def test_die_dataset_surf_vol_batch_loader() -> None:
    """Test DieDatasetSurfVolBatchLoader collating and normalizing into SurfVolBatch."""
    dataset = DummyPlasticityDataset(num_samples=2)
    loader = DieDatasetSurfVolBatchLoader(train_samples=dataset, batch_size=2)
    assert issubclass(type(loader), SurfVolBatchLoader)
    assert loader.BATCH_TYPE is SurfVolBatch

    batch = next(iter(loader.get_train_loader()))
    assert isinstance(batch, SurfVolBatch)
    assert batch.batch_size == 2

    # Check tensor shapes
    assert batch.geo.shape == (2, 101, 2)
    assert batch.surf_query_pos.shape == (2, 101, 2)
    assert batch.vol_query_pos.shape == (2, 3030, 2)
    assert batch.params is None
    assert batch.targets["surf_data"].shape == (2, 101, 2)
    assert batch.targets["vol_data"].shape == (2, 3030, 2)
    assert batch.targets["displacements"].shape == (2, 101, 31, 2)
    assert batch.metadata["coords_initial"].shape == (2, 101, 31, 2)
    assert batch.metadata["die_boundary_raw"].shape == (2, 101, 2)

    # Check normalization to [0, 1] range
    assert batch.geo.min() >= -0.1
    assert batch.geo.max() <= 1.1


def test_die_dataset_batch_loader_with_time_params() -> None:
    """Test DieDatasetSurfVolBatchLoader correctly extracts and tensors time_params."""
    dataset = DummyPlasticityDataset(num_samples=2)
    sample_0 = dict(dataset[0])
    sample_0["time_params"] = np.array([0.5], dtype=np.float32)
    sample_1 = dict(dataset[1])
    sample_1["time_params"] = np.array([1.0], dtype=np.float32)

    loader = DieDatasetSurfVolBatchLoader(
        test_samples=[sample_0, sample_1],
        batch_size=2,
    )
    batch = next(iter(loader.get_test_loader()))

    assert isinstance(batch, SurfVolBatch)
    assert batch.params is not None
    assert batch.params.shape == (2, 1)
    assert batch.params[0, 0].item() == pytest.approx(0.5)
    assert batch.params[1, 0].item() == pytest.approx(1.0)


def test_surf_vol_batch_to_device() -> None:
    """Test SurfVolBatch.to(device) transfers all tensor fields cleanly."""
    device = torch.device("cpu")
    batch_with_params = SurfVolBatch(
        geo=torch.randn(3, 101, 2),
        surf_query_pos=torch.randn(3, 101, 2),
        vol_query_pos=torch.randn(3, 3030, 2),
        params=torch.randn(3, 1),
        targets={"surf_data": torch.randn(3, 101, 2), "vol_data": torch.randn(3, 3030, 2)},
        metadata={"coords_initial": torch.randn(3, 101, 31, 2)},
    )
    moved = batch_with_params.to(device)
    assert isinstance(moved, SurfVolBatch)
    assert moved.batch_size == 3
    assert moved.geo.device == device
    assert moved.surf_query_pos.device == device
    assert moved.vol_query_pos.device == device
    assert moved.params is not None and moved.params.device == device
    assert moved.targets["surf_data"].device == device
    assert moved.metadata["coords_initial"].device == device

    batch_no_params = SurfVolBatch(
        geo=torch.randn(2, 101, 2),
        surf_query_pos=torch.randn(2, 101, 2),
        vol_query_pos=torch.randn(2, 3030, 2),
    )
    moved_no_params = batch_no_params.to(device)
    assert moved_no_params.params is None
    assert moved_no_params.batch_size == 2


def test_batch_loader_missing_splits_raise_value_error() -> None:
    """Test BatchLoader getters raise ValueError when a split was not supplied."""
    dataset = DummyPlasticityDataset(num_samples=2)
    train_only = DieDatasetSurfVolBatchLoader(train_samples=dataset, batch_size=2)
    assert train_only.get_train_loader() is not None
    with pytest.raises(ValueError, match="Validation split was not provided"):
        train_only.get_val_loader()
    with pytest.raises(ValueError, match="Test split was not provided"):
        train_only.get_test_loader()

    test_only = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    assert test_only.get_test_loader() is not None
    with pytest.raises(ValueError, match="Training split was not provided"):
        test_only.get_train_loader()


def test_die_dataset_loader_numerical_equivalence() -> None:
    """Verify normalize-first-then-slice matches legacy slice-first-then-normalize math."""
    dataset = DummyPlasticityDataset(num_samples=2)
    samples = [dataset[0], dataset[1]]
    min_pos = np.array([-50.0, 0.0], dtype=np.float32)
    max_pos = np.array([1.0, 27.0], dtype=np.float32)
    pos_span = max_pos - min_pos
    stats = {
        "displacements": {
            "per_channel": {
                "mean": [-0.091467, -0.607186],
                "std": [1.920111, 0.988352],
            }
        }
    }

    for use_stats in (None, stats):
        for surface_channels in (1, 2):
            for surface_y_index in (0, -1):
                loader = DieDatasetSurfVolBatchLoader(
                    test_samples=samples,
                    batch_size=2,
                    stats=use_stats,
                    surface_channels=surface_channels,
                    surface_y_index=surface_y_index,
                )
                batch = next(iter(loader.get_test_loader()))

                stacked_die = np.stack([s["die_boundary"] for s in samples], axis=0).astype(np.float32)
                stacked_x0 = np.stack([s["coords_initial"] for s in samples], axis=0).astype(np.float32)
                stacked_u = np.stack([s["displacements"] for s in samples], axis=0).astype(np.float32)

                vol_slice = slice(1, None) if surface_y_index == 0 else slice(None, -1)
                ref_geo = (stacked_die - min_pos) / pos_span
                ref_surf_pos = (stacked_x0[:, :, surface_y_index, :] - min_pos) / pos_span
                ref_vol_pos = (stacked_x0[:, :, vol_slice, :].reshape(2, -1, 2) - min_pos) / pos_span

                raw_surf_u = (
                    stacked_u[:, :, surface_y_index, 1:2]
                    if surface_channels == 1
                    else stacked_u[:, :, surface_y_index, :]
                )
                raw_vol_u = stacked_u[:, :, vol_slice, :].reshape(2, -1, 2)

                if use_stats is not None:
                    mean = np.array(use_stats["displacements"]["per_channel"]["mean"], dtype=np.float32)
                    std = np.array(use_stats["displacements"]["per_channel"]["std"], dtype=np.float32)
                    if surface_channels == 1:
                        ref_surf_u = (raw_surf_u - mean[1]) / (std[1] + 1e-8)
                    else:
                        ref_surf_u = (raw_surf_u - mean) / (std + 1e-8)
                    ref_vol_u = (raw_vol_u - mean) / (std + 1e-8)
                else:
                    ref_surf_u = raw_surf_u
                    ref_vol_u = raw_vol_u

                assert np.allclose(batch.geo.numpy(), ref_geo, atol=1e-6)
                assert np.allclose(batch.surf_query_pos.numpy(), ref_surf_pos, atol=1e-6)
                assert np.allclose(batch.vol_query_pos.numpy(), ref_vol_pos, atol=1e-6)
                assert np.allclose(batch.targets["surf_data"].numpy(), ref_surf_u, atol=1e-6)
                assert np.allclose(batch.targets["vol_data"].numpy(), ref_vol_u, atol=1e-6)
                assert np.allclose(batch.targets["displacements"].numpy(), stacked_u, atol=1e-6)


def test_standard_batch_loader() -> None:
    """Test StandardBatchLoader preserves full grid structure."""
    dataset = DummyPlasticityDataset(num_samples=2)
    loader = StandardBatchLoader(test_samples=dataset, batch_size=2)
    assert loader.BATCH_TYPE is dict
    batch = next(iter(loader.get_test_loader()))

    assert batch["coords_initial"].shape == (2, 101, 31, 2)
    assert batch["die_boundary"].shape == (2, 101, 2)
    assert batch["targets"]["displacements"].shape == (2, 101, 31, 2)


def test_relative_l2_loss_engine() -> None:
    """Test RelativeL2LossEngine computes correct relative errors."""
    engine = RelativeL2LossEngine()
    pred_u = torch.ones((2, 101, 31, 2), dtype=torch.float32) * 2.0
    true_u = torch.ones((2, 101, 31, 2), dtype=torch.float32)

    predictions = {"displacements": pred_u}
    targets = {"displacements": true_u}
    batch = {}

    loss, components = engine.compute(predictions, targets, batch)
    assert loss.item() == pytest.approx(1.0, rel=1e-3)
    assert "loss_total" in components


def test_smart_combined_rel_l2_loss_engine() -> None:
    """Test SMARTCombinedRelL2LossEngine matches native SMART RelL2Loss + CombinedLoss."""
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="eps must be > 0.0"):
        SMARTCombinedRelL2LossEngine(eps=0.0)
    with pytest.raises(ValueError, match="eps must be > 0.0"):
        SMARTCombinedRelL2LossEngine(eps=-1e-5)

    engine = SMARTCombinedRelL2LossEngine(eps=1e-5)

    def _ref_smart_rel_l2(y_hat: torch.Tensor, y: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        y_norm = torch.sum(y ** 2, dim=-2)
        y_norm = y_norm.clone()
        y_norm[y_norm < eps] = eps
        diff = torch.sum((y_hat - y) ** 2, dim=-2)
        return (diff / y_norm).sqrt().mean()

    surf_pred = torch.randn(3, 101, 2, requires_grad=True)
    surf_true = torch.randn(3, 101, 2)
    vol_pred = torch.randn(3, 3030, 2, requires_grad=True)
    vol_true = torch.randn(3, 3030, 2)

    loss, components = engine.compute(
        {"surf_pred": surf_pred, "vol_pred": vol_pred},
        {"surf_data": surf_true, "vol_data": vol_true},
        {},
    )
    ref_surf = _ref_smart_rel_l2(surf_pred, surf_true)
    ref_vol = _ref_smart_rel_l2(vol_pred, vol_true)
    ref_total = ref_surf + ref_vol

    assert loss.item() == pytest.approx(ref_total.item(), rel=1e-6, abs=1e-6)
    assert components["loss_surf"] == pytest.approx(ref_surf.item(), rel=1e-6, abs=1e-6)
    assert components["loss_vol"] == pytest.approx(ref_vol.item(), rel=1e-6, abs=1e-6)
    assert components["loss_total"] == pytest.approx(ref_total.item(), rel=1e-6, abs=1e-6)

    loss.backward()
    assert surf_pred.grad is not None and torch.isfinite(surf_pred.grad).all()
    assert vol_pred.grad is not None and torch.isfinite(vol_pred.grad).all()

    # Verify eps clamping when a channel squared norm is below eps (1e-5)
    near_zero_true = torch.zeros(2, 10, 2)
    near_zero_pred = torch.full((2, 10, 2), 1e-3)
    clamped_loss, clamped_components = engine.compute(
        {"displacements": near_zero_pred},
        {"displacements": near_zero_true},
        {},
    )
    expected_clamped = _ref_smart_rel_l2(near_zero_pred, near_zero_true)
    assert torch.isfinite(clamped_loss)
    assert clamped_loss.item() == pytest.approx(expected_clamped.item(), rel=1e-6)
    assert "loss_rel_l2" in clamped_components

    # Verify 4D unified fallback reshaping
    pred_4d = torch.randn(2, 11, 5, 2)
    true_4d = torch.randn(2, 11, 5, 2)
    loss_4d, _ = engine.compute(
        {"displacements": pred_4d},
        {"displacements": true_4d},
        {},
    )
    ref_4d = _ref_smart_rel_l2(pred_4d.reshape(2, 55, 2), true_4d.reshape(2, 55, 2))
    assert loss_4d.item() == pytest.approx(ref_4d.item(), rel=1e-6, abs=1e-6)


def test_updet_channel_rel_l2_loss_engine() -> None:
    """Test UPDEtChannelRelL2LossEngine matches uPDEt paper Appendix B Eq. (6)."""
    torch.manual_seed(1)
    with pytest.raises(ValueError, match="eps must be > 0.0"):
        UPDEtChannelRelL2LossEngine(eps=0.0)
    with pytest.raises(ValueError, match="eps must be > 0.0"):
        UPDEtChannelRelL2LossEngine(eps=-1e-8)

    eps = 1e-8
    engine = UPDEtChannelRelL2LossEngine(eps=eps)

    def _ref_eq6(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        p = pred.reshape(pred.shape[0], -1, pred.shape[-1])
        t = true.reshape(true.shape[0], -1, true.shape[-1])
        num = torch.linalg.vector_norm(p - t, ord=2, dim=-2)
        den = torch.linalg.vector_norm(t, ord=2, dim=-2) + eps
        return num / den

    # Symmetric channels: C_s=2, C_v=2
    surf_pred = torch.randn(3, 101, 2, requires_grad=True)
    surf_true = torch.randn(3, 101, 2)
    vol_pred = torch.randn(3, 3030, 2, requires_grad=True)
    vol_true = torch.randn(3, 3030, 2)

    loss_sym, comp_sym = engine.compute(
        {"surf_pred": surf_pred, "vol_pred": vol_pred},
        {"surf_data": surf_true, "vol_data": vol_true},
        {},
    )
    ref_s = _ref_eq6(surf_pred, surf_true)
    ref_v = _ref_eq6(vol_pred, vol_true)
    ref_sym_total = torch.cat([ref_s, ref_v], dim=-1).mean()
    assert loss_sym.item() == pytest.approx(ref_sym_total.item(), rel=1e-6, abs=1e-6)
    assert comp_sym["loss_surf"] == pytest.approx(ref_s.mean().item(), rel=1e-6)
    assert comp_sym["loss_vol"] == pytest.approx(ref_v.mean().item(), rel=1e-6)

    loss_sym.backward()
    assert surf_pred.grad is not None and torch.isfinite(surf_pred.grad).all()
    assert vol_pred.grad is not None and torch.isfinite(vol_pred.grad).all()

    # Asymmetric channels: C_s=1, C_v=2 -> equal 1/3 weight per channel
    surf_pred_asym = torch.randn(2, 101, 1)
    surf_true_asym = torch.randn(2, 101, 1)
    vol_pred_asym = torch.randn(2, 500, 2)
    vol_true_asym = torch.randn(2, 500, 2)

    loss_asym, comp_asym = engine.compute(
        {"surf_pred": surf_pred_asym, "vol_pred": vol_pred_asym},
        {"surf_data": surf_true_asym, "vol_data": vol_true_asym},
        {},
    )
    ref_s_asym = _ref_eq6(surf_pred_asym, surf_true_asym)
    ref_v_asym = _ref_eq6(vol_pred_asym, vol_true_asym)
    expected_asym = (ref_s_asym.sum(dim=-1) + ref_v_asym.sum(dim=-1)).mean() / 3.0
    assert loss_asym.item() == pytest.approx(expected_asym.item(), rel=1e-6, abs=1e-6)
    assert comp_asym["loss_total"] == pytest.approx(expected_asym.item(), rel=1e-6)

    # Unified 4D fallback
    pred_4d = torch.randn(2, 11, 5, 2)
    true_4d = torch.randn(2, 11, 5, 2)
    loss_4d, comp_4d = engine.compute(
        {"displacements": pred_4d},
        {"displacements": true_4d},
        {},
    )
    ref_4d = _ref_eq6(pred_4d, true_4d).mean()
    assert loss_4d.item() == pytest.approx(ref_4d.item(), rel=1e-6, abs=1e-6)
    assert "loss_rel_l2" in comp_4d


def test_plt_per_sample_rel_l2_loss_engine() -> None:
    """Test PLTPerSampleRelL2LossEngine matches PLT per_sample_relative_l2."""
    torch.manual_seed(2)
    with pytest.raises(ValueError, match="eps must be > 0.0"):
        PLTPerSampleRelL2LossEngine(eps=0.0)
    with pytest.raises(ValueError, match="eps must be > 0.0"):
        PLTPerSampleRelL2LossEngine(eps=-1e-8)

    eps = 1e-8
    engine = PLTPerSampleRelL2LossEngine(eps=eps)

    def _ref_plt(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        b = pred.shape[0]
        num = torch.linalg.vector_norm((pred - true).reshape(b, -1), dim=1)
        den = torch.linalg.vector_norm(true.reshape(b, -1), dim=1) + eps
        return (num / den).mean()

    # Full-mesh 4D (B, 101, 31, 2)
    pred_4d = torch.randn(4, 101, 31, 2, requires_grad=True)
    true_4d = torch.randn(4, 101, 31, 2)
    loss_4d, comp_4d = engine.compute(
        {"displacements": pred_4d},
        {"displacements": true_4d},
        {},
    )
    ref_4d = _ref_plt(pred_4d, true_4d)
    assert loss_4d.item() == pytest.approx(ref_4d.item(), rel=1e-6, abs=1e-6)
    assert comp_4d["loss_rel_l2"] == pytest.approx(ref_4d.item(), rel=1e-6)
    loss_4d.backward()
    assert pred_4d.grad is not None and torch.isfinite(pred_4d.grad).all()

    # Subsampled-query 3D (B, 512, 2) using native 'field_pred' fallback
    pred_3d = torch.randn(4, 512, 2, requires_grad=True)
    true_3d = torch.randn(4, 512, 2)
    loss_3d, comp_3d = engine.compute(
        {"field_pred": pred_3d},
        {"displacements": true_3d},
        {},
    )
    ref_3d = _ref_plt(pred_3d, true_3d)
    assert loss_3d.item() == pytest.approx(ref_3d.item(), rel=1e-6, abs=1e-6)
    assert comp_3d["loss_total"] == pytest.approx(ref_3d.item(), rel=1e-6)
    loss_3d.backward()
    assert pred_3d.grad is not None and torch.isfinite(pred_3d.grad).all()

    # Stability when a single standardized node is near zero (no 1000x gradient spike)
    true_spike = torch.ones(2, 512, 2)
    true_spike[:, 0, :] = 1e-4
    pred_spike = true_spike.clone()
    pred_spike[:, 0, :] = 0.0
    pred_spike.requires_grad_(True)
    spike_loss, _ = engine.compute(
        {"displacements": pred_spike},
        {"displacements": true_spike},
        {},
    )
    spike_loss.backward()
    assert torch.isfinite(spike_loss)
    assert spike_loss.item() < 1e-3
    assert pred_spike.grad is not None
    assert torch.isfinite(pred_spike.grad).all()
    assert pred_spike.grad.abs().max().item() < 0.1


def test_composite_physics_loss_engine() -> None:
    """Test CompositePhysicsLossEngine penalizes penetration violations."""
    engine = CompositePhysicsLossEngine(lambda_contact=1.0)
    b, nx, ny = 2, 101, 31

    coords_x0 = torch.zeros((b, nx, ny, 2), dtype=torch.float32)
    coords_x0[:, :, -1, 1] = 15.0  # Initial surface height 15 mm

    # Deformed displacement pushing surface to y = 25 mm
    pred_u = torch.zeros((b, nx, ny, 2), dtype=torch.float32)
    pred_u[:, :, -1, 1] = 10.0     # 15 + 10 = 25 mm

    true_u = torch.zeros((b, nx, ny, 2), dtype=torch.float32)

    # Die is at y = 20 mm -> penetration of 5 mm
    die_raw = torch.zeros((b, nx, 2), dtype=torch.float32)
    die_raw[:, :, 1] = 20.0

    # 1. Verify with typed SurfVolBatch metadata
    surf_vol_batch = SurfVolBatch(
        geo=torch.zeros((b, nx, 2), dtype=torch.float32),
        surf_query_pos=torch.zeros((b, nx, 2), dtype=torch.float32),
        vol_query_pos=torch.zeros((b, nx * (ny - 1), 2), dtype=torch.float32),
        targets={"displacements": true_u},
        metadata={
            "coords_initial": coords_x0,
            "die_boundary_raw": die_raw,
        },
    )
    loss_sv, components_sv = engine.compute(
        {"displacements": pred_u},
        {"displacements": true_u},
        surf_vol_batch,
    )
    assert components_sv["loss_contact"] > 0.0
    assert loss_sv.item() > 0.0

    # 2. Verify dict fallback compatibility
    dict_batch = {
        "coords_initial": coords_x0,
        "die_boundary_raw": die_raw,
    }
    loss_dict, components_dict = engine.compute(
        {"displacements": pred_u},
        {"displacements": true_u},
        dict_batch,
    )
    assert components_dict["loss_contact"] == pytest.approx(components_sv["loss_contact"])
    assert loss_dict.item() == pytest.approx(loss_sv.item())

    # 3. Verify auto-detection on descending-y orientation (y_idx=0 top, y_idx=-1 bottom)
    coords_desc = torch.zeros((b, nx, ny, 2), dtype=torch.float32)
    coords_desc[:, :, 0, 1] = 15.0
    coords_desc[:, :, -1, 1] = -0.1
    pred_u_desc = torch.zeros((b, nx, ny, 2), dtype=torch.float32)
    pred_u_desc[:, :, 0, 1] = 10.0  # 15 + 10 = 25 mm > die (20 mm) -> penetration 5 mm
    loss_desc, comp_desc = engine.compute(
        {"displacements": pred_u_desc},
        {"displacements": true_u},
        {"coords_initial": coords_desc, "die_boundary_raw": die_raw},
    )
    assert comp_desc["loss_contact"] == pytest.approx(25.0)
    assert loss_desc.item() == pytest.approx(
        comp_desc["loss_rel_l2"] + comp_desc["loss_contact"]
    )


def test_optimizer_and_checkpoint_handler() -> None:
    """Test StandardOptimizer and TorchCheckpointHandler state management."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        model = nn.Linear(10, 2)
        optimizer = StandardOptimizer.create_adamw(model.parameters(), lr=1e-3, epochs=5)
        checkpointer = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=2)

        assert optimizer.get_learning_rate() == pytest.approx(1e-3)

        # Test optimizer step
        x = torch.randn(4, 10)
        out = model(x)
        loss = out.sum()
        grad_norm = optimizer.step(loss)
        assert grad_norm >= 0.0

        # Test save checkpoint
        ckpt_path = checkpointer.save(epoch=1, model=model, metrics={"loss_total": 0.5}, is_best=True)
        assert ckpt_path.exists()
        assert (temp_dir / "best_model.pt").exists()
        assert (temp_dir / "latest.pt").exists()

        # Test load best
        new_model = nn.Linear(10, 2)
        checkpointer.load_best(new_model)
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.allclose(p1, p2)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_smart_model_wrapper() -> None:
    """Test SMARTModelWrapper forward pass returns native partitioned outputs."""
    dataset = DummyPlasticityDataset(num_samples=2)
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    batch = next(iter(loader.get_test_loader()))

    # Lightweight test config
    config = {
        "spatial_dim": 2,
        "surface_channels": 2,
        "volume_channels": 2,
        "latent_dim": 32,
        "latent_geometry_points": 16,
        "subsampled_geometry_points": 32,
        "num_encoder_decoder_blocks": 1,
        "num_heads": 2,
    }

    wrapper = SMARTModelWrapper(config=config)
    assert wrapper.EXPECTED_BATCH_TYPE is SurfVolBatch
    assert isinstance(wrapper.get_torch_module(), nn.Module)

    predictions = wrapper.forward(batch)
    assert set(predictions.keys()) == {"surf_pred", "vol_pred"}
    assert predictions["surf_pred"].shape == (2, 101, 2)
    assert predictions["vol_pred"].shape == (2, 3030, 2)

    # Reconstruct full mesh via BatchLoader
    reconstructed = loader.reconstruct_predictions(predictions, batch)
    assert "surf_pred" in reconstructed
    assert "vol_pred" in reconstructed
    assert reconstructed["displacements"].shape == (2, 101, 31, 2)


def test_reconstruct_predictions_dynamic_shapes_and_channels() -> None:
    """Test DieDatasetSurfVolBatchLoader._reconstruct_surf_vol across grid sizes and channels."""
    # 1. Non-standard 21x11 mesh with surface_channels=2 (both with batch and batch=None)
    b, nx, ny = 3, 21, 11
    loader_2ch = DieDatasetSurfVolBatchLoader(surface_channels=2)
    surf_pred = torch.ones((b, nx, 2), dtype=torch.float32) * 5.0
    vol_pred = torch.ones((b, nx * (ny - 1), 2), dtype=torch.float32) * 2.0
    mock_batch = SurfVolBatch(
        geo=torch.zeros((b, nx, 2)),
        surf_query_pos=torch.zeros((b, nx, 2)),
        vol_query_pos=torch.zeros((b, nx * (ny - 1), 2)),
        metadata={"coords_initial": torch.zeros((b, nx, ny, 2))},
    )

    out_with_batch = loader_2ch.reconstruct_predictions(
        {"surf_pred": surf_pred, "vol_pred": vol_pred},
        batch=mock_batch,
    )
    out_no_batch = loader_2ch.reconstruct_predictions(
        {"surf_pred": surf_pred, "vol_pred": vol_pred},
        batch=None,
    )
    assert out_with_batch["displacements"].shape == (b, nx, ny, 2)
    assert torch.allclose(out_with_batch["displacements"], out_no_batch["displacements"])
    assert torch.allclose(out_with_batch["displacements"][:, :, 0, :], surf_pred)
    assert torch.allclose(
        out_with_batch["displacements"][:, :, 1:, :],
        vol_pred.reshape(b, nx, ny - 1, 2),
    )

    # 2. surface_channels=1 zero-fills u_x along the top surface (y_idx=0)
    loader_1ch = DieDatasetSurfVolBatchLoader(surface_channels=1)
    surf_pred_1ch = torch.ones((b, nx, 1), dtype=torch.float32) * -3.0
    out_1ch = loader_1ch.reconstruct_predictions(
        {"surf_pred": surf_pred_1ch, "vol_pred": vol_pred},
        batch=mock_batch,
    )
    assert out_1ch["displacements"].shape == (b, nx, ny, 2)
    assert torch.all(out_1ch["displacements"][:, :, 0, 0] == 0.0)
    assert torch.all(out_1ch["displacements"][:, :, 0, 1] == -3.0)

    # 3. Legacy surface_y_index=-1 preserves bottom-concatenated layout
    loader_legacy = DieDatasetSurfVolBatchLoader(surface_channels=2, surface_y_index=-1)
    out_legacy = loader_legacy.reconstruct_predictions(
        {"surf_pred": surf_pred, "vol_pred": vol_pred},
        batch=mock_batch,
    )
    assert torch.allclose(out_legacy["displacements"][:, :, -1, :], surf_pred)
    assert torch.allclose(
        out_legacy["displacements"][:, :, :-1, :],
        vol_pred.reshape(b, nx, ny - 1, 2),
    )

    # 4. Invalid surface_y_index raises ValueError
    with pytest.raises(ValueError, match="surface_y_index must be 0 or -1"):
        DieDatasetSurfVolBatchLoader(surface_y_index=1)
    with pytest.raises(ValueError, match="surface_y_index must be 0 or -1"):
        DieDatasetSurfVolBatchLoader(surface_y_index=True)  # type: ignore[arg-type]

    # 5. Non-divisible volume length without metadata raises ValueError
    bad_vol = torch.zeros((b, nx * (ny - 1) + 1, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="not divisible"):
        loader_2ch.reconstruct_predictions(
            {"surf_pred": surf_pred, "vol_pred": bad_vol},
            batch=None,
        )


def test_reconstruct_predictions_preserves_autograd() -> None:
    """Verify gradients backpropagate through reconstructed displacements to surf/vol."""
    loader = DieDatasetSurfVolBatchLoader(surface_channels=2)
    surf_pred = torch.randn((2, 11, 2), requires_grad=True)
    vol_pred = torch.randn((2, 11 * 5, 2), requires_grad=True)

    reconstructed = loader.reconstruct_predictions(
        {"surf_pred": surf_pred, "vol_pred": vol_pred},
        batch=None,
    )
    loss = reconstructed["displacements"].pow(2).sum()
    loss.backward()

    assert surf_pred.grad is not None and surf_pred.grad.abs().sum().item() > 0.0
    assert vol_pred.grad is not None and vol_pred.grad.abs().sum().item() > 0.0


def test_standard_batch_loader_reconstruct_passthrough() -> None:
    """Verify StandardBatchLoader inherits identity pass-through reconstruct_predictions."""
    loader = StandardBatchLoader()
    preds = {"displacements": torch.randn((2, 101, 31, 2))}
    out = loader.reconstruct_predictions(preds)
    assert out is preds


def test_training_engine_with_composite_physics_loss() -> None:
    """Verify TrainingEngine reconstructs displacements for CompositePhysicsLossEngine."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_physics_loss_engine_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )
        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 16,
            "latent_geometry_points": 8,
            "subsampled_geometry_points": 16,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }
        wrapper = SMARTModelWrapper(config=config)
        loss_engine = CompositePhysicsLossEngine(lambda_contact=0.5)
        optimizer = StandardOptimizer.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=1,
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1)
        logger = CliProgressMonitor(batch_size=2)

        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=loss_engine,
            optimizer=optimizer,
            checkpointer=checkpointer,
            logger=logger,
        )
        results = engine.train(epochs=1, device=torch.device("cpu"))
        assert "best_val_loss" in results
        assert np.isfinite(results["best_val_loss"])
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_training_engine_contract_mismatch_fails_fast() -> None:
    """Test TrainingEngine raises TypeError immediately on incompatible batch contract."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_contract_mismatch_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=2)
        incompatible_loader = StandardBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )
        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 16,
            "latent_geometry_points": 8,
            "subsampled_geometry_points": 16,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }
        wrapper = SMARTModelWrapper(config=config)
        loss_engine = RelativeL2LossEngine()
        optimizer = StandardOptimizer.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=1,
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1)
        logger = CliProgressMonitor(batch_size=2)

        with pytest.raises(TypeError, match="Incompatible batch contract"):
            TrainingEngine(
                model_wrapper=wrapper,
                batch_loader=incompatible_loader,
                loss_engine=loss_engine,
                optimizer=optimizer,
                checkpointer=checkpointer,
                logger=logger,
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_training_engine_end_to_end() -> None:
    """Test full TrainingEngine execution over multiple epochs."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )

        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 32,
            "latent_geometry_points": 16,
            "subsampled_geometry_points": 32,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }

        wrapper = SMARTModelWrapper(config=config)
        loss_engine = RelativeL2LossEngine()
        optimizer = StandardOptimizer.create_adamw(wrapper.get_torch_module().parameters(), lr=1e-3, epochs=2)
        checkpointer = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=2)
        logger = CliProgressMonitor(batch_size=2)

        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=loss_engine,
            optimizer=optimizer,
            checkpointer=checkpointer,
            logger=logger,
        )

        results = engine.train(
            epochs=2,
            device=torch.device("cpu"),
        )

        assert "best_val_loss" in results
        assert results["best_checkpoint"] is not None
        assert results["best_checkpoint"].exists()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_training_engine_amp_integration() -> None:
    """Test TrainingEngine with automatic mixed precision enabled."""
    temp_dir = Path(tempfile.mkdtemp())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )

        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 32,
            "latent_geometry_points": 16,
            "subsampled_geometry_points": 32,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }

        wrapper = SMARTModelWrapper(config=config)
        loss_engine = RelativeL2LossEngine()
        optimizer = StandardOptimizer.create_adamw(
            wrapper.get_torch_module().parameters(), lr=1e-3, epochs=2, use_amp=True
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
            use_amp=True,
        )

        results = engine.train(
            epochs=2,
            device=device,
        )

        assert "best_val_loss" in results
        assert results["best_checkpoint"] is not None
        assert results["best_checkpoint"].exists()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_training_engine_resume() -> None:
    """Test resuming TrainingEngine from a saved checkpoint."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_training_resume_"))
    device = torch.device("cpu")
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )

        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 32,
            "latent_geometry_points": 16,
            "subsampled_geometry_points": 32,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }

        # 1. Initial run: epochs 1-2
        wrapper = SMARTModelWrapper(config=config)
        loss_engine = RelativeL2LossEngine()
        optimizer = StandardOptimizer.create_adamw(
            wrapper.get_torch_module().parameters(), lr=1e-3, epochs=4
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
        )

        results_phase1 = engine.train(
            epochs=2,
            device=device,
        )

        latest_path = checkpointer.get_latest_checkpoint_path()
        assert latest_path is not None
        assert latest_path.exists()
        assert checkpointer.get_best_val_loss() == pytest.approx(results_phase1["best_val_loss"])

        # 2. Resume run: epochs 3-4
        wrapper_resumed = SMARTModelWrapper(config=config)
        loaded_payload = checkpointer.load_checkpoint(latest_path, wrapper_resumed.get_torch_module())
        assert loaded_payload["epoch"] == 2

        optimizer_resumed = StandardOptimizer.create_adamw(
            wrapper_resumed.get_torch_module().parameters(), lr=1e-3, epochs=4
        )
        optimizer_resumed.load_state(loaded_payload, step_scheduler_to_epoch=2)
        # Verify learning rate was stepped to epoch 2
        assert optimizer_resumed.get_learning_rate() < 1e-3

        checkpointer_resumed = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=2)
        engine_resumed = TrainingEngine(
            model_wrapper=wrapper_resumed,
            batch_loader=loader,
            loss_engine=loss_engine,
            optimizer=optimizer_resumed,
            checkpointer=checkpointer_resumed,
            logger=logger,
        )

        results_phase2 = engine_resumed.train(
            epochs=4,
            device=device,
            start_epoch=loaded_payload["epoch"] + 1,
            best_val_loss=checkpointer_resumed.get_best_val_loss(),
        )

        final_latest = checkpointer_resumed.get_latest_checkpoint_path()
        assert final_latest is not None
        ckpt_final = torch.load(final_latest, map_location="cpu", weights_only=False)
        assert ckpt_final["epoch"] == 4
        assert "optimizer_state_dict" in ckpt_final
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_optimizer_controller_bridge_and_adamw() -> None:
    """Test OptimizerController Bridge abstraction wrapping AdamW."""
    model = nn.Linear(5, 2)
    controller = OptimizerController.create_adamw(
        model_parameters=model.parameters(),
        lr=1e-3,
        scheduler_type="cosine",
        epochs=10,
    )
    assert isinstance(controller, OptimizerController)
    assert controller.get_learning_rate() == pytest.approx(1e-3)

    x = torch.randn(2, 5)
    controller.zero_grad()
    loss = model(x).sum()
    grad_norm = controller.step(loss, max_grad_norm=1.0)
    assert grad_norm >= 0.0

    # Step learning rate
    new_lr = controller.epoch_step(0.5)
    assert new_lr < 1e-3


def test_optimizer_controller_lion() -> None:
    """Test pure Lion optimizer reducing loss on a toy linear regression problem."""
    torch.manual_seed(42)
    X = torch.randn(100, 5)
    true_w = torch.tensor([[1.5], [-2.0], [0.5], [1.0], [-0.5]])
    y = X @ true_w

    model = nn.Linear(5, 1, bias=False)
    controller = OptimizerController.create_lion(
        model_parameters=model.parameters(),
        lr=0.01,
        weight_decay=1e-4,
        scheduler_type=None,
    )
    assert isinstance(controller.optimizer, Lion)

    initial_loss = torch.mean((model(X) - y) ** 2).item()
    for _ in range(150):
        controller.zero_grad()
        loss = torch.mean((model(X) - y) ** 2)
        controller.step(loss)

    final_loss = torch.mean((model(X) - y) ** 2).item()
    assert final_loss < initial_loss * 0.2


def test_sequential_lr_warmup_cosine() -> None:
    """Test SequentialLR warmup-cosine chaining 10% linear warmup and 90% cosine decay."""
    model = nn.Linear(4, 2)
    controller = OptimizerController.create_adamw(
        model_parameters=model.parameters(),
        lr=1e-3,
        scheduler_type="warmup_cosine",
        epochs=100,
        min_lr=1e-6,
        warmup_ratio=0.1,
    )
    # At initialization (before step), start factor is 0.1 -> lr is 1e-4
    initial_lr = controller.get_learning_rate()
    assert initial_lr == pytest.approx(1e-4)

    # Step through warmup (10 epochs)
    for _ in range(10):
        controller.epoch_step()

    peak_lr = controller.get_learning_rate()
    assert peak_lr == pytest.approx(1e-3, rel=1e-2)

    # Step past warmup into cosine decay
    for _ in range(20):
        controller.epoch_step()

    decayed_lr = controller.get_learning_rate()
    assert decayed_lr < peak_lr


def test_nan_kill_switch_step_abortion() -> None:
    """Test NaNOrDivergenceKillSwitch aborting training upon NaN loss or divergence."""
    model = nn.Linear(2, 2)
    kill_switch = NaNOrDivergenceKillSwitch(max_loss=100.0, max_grad_norm=10.0)
    controller = OptimizerController.create_adamw(
        model_parameters=model.parameters(),
        lr=1e-3,
        kill_switch=kill_switch,
    )

    # Normal step: no failure
    controller.zero_grad()
    loss = model(torch.randn(2, 2)).sum()
    controller.step(loss)

    # Exploded loss: exceeds max_loss
    controller.zero_grad()
    big_loss = model(torch.randn(2, 2)).sum() + 500.0
    with pytest.raises(RuntimeError, match="Training aborted by KillSwitch"):
        controller.step(big_loss)

    # NaN loss
    controller.zero_grad()
    nan_loss = torch.tensor(float("nan"), requires_grad=True)
    with pytest.raises(RuntimeError, match="Training aborted by KillSwitch"):
        controller.step(nan_loss)


def test_early_stopping_kill_switch_epoch() -> None:
    """Test EarlyStoppingKillSwitch raising StopIteration after patience runs out."""
    model = nn.Linear(2, 2)
    kill_switch = EarlyStoppingKillSwitch(patience=3, min_delta=1e-3, mode="min")
    controller = OptimizerController.create_adamw(
        model_parameters=model.parameters(),
        lr=1e-3,
        kill_switch=kill_switch,
    )

    # Epoch 1: initial best = 1.0
    controller.epoch_step(1.0)
    # Epoch 2: plateau 1 (no improvement)
    controller.epoch_step(1.0)
    # Epoch 3: plateau 2
    controller.epoch_step(1.0)
    # Epoch 4: plateau 3 -> patience exceeded, raises StopIteration
    with pytest.raises(StopIteration, match="Early stopping triggered by KillSwitch"):
        controller.epoch_step(1.0)


def test_training_engine_early_stopping_integration() -> None:
    """Test TrainingEngine gracefully stopping early and preserving final state."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_early_stopping_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )

        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 32,
            "latent_geometry_points": 16,
            "subsampled_geometry_points": 32,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }

        wrapper = SMARTModelWrapper(config=config)
        loss_engine = RelativeL2LossEngine()
        kill_switch = EarlyStoppingKillSwitch(patience=2, min_delta=10.0, mode="min")
        optimizer = OptimizerController.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=10,
            kill_switch=kill_switch,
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
        )

        results = engine.train(
            epochs=10,
            device=torch.device("cpu"),
        )

        # Early stopping must have triggered before epoch 10
        assert results.get("early_stopped") is True
        assert results["best_checkpoint"].exists()
        assert (temp_dir / "latest.pt").exists()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_standard_optimizer_backward_compatibility() -> None:
    """Test StandardOptimizer alias works seamlessly as a drop-in replacement."""
    model = nn.Linear(3, 2)
    opt = StandardOptimizer.create_adamw(model.parameters(), lr=1e-3, epochs=5)
    assert isinstance(opt, OptimizerController)
    assert opt.get_learning_rate() == pytest.approx(1e-3)

    x = torch.randn(2, 3)
    loss = model(x).sum()
    opt.zero_grad()
    norm = opt.step(loss)
    assert norm >= 0.0

    state = opt.get_state_dict()
    assert "optimizer_state_dict" in state


def test_optimizer_factory_typed_constructors() -> None:
    """Test OptimizerFactory explicit create_adamw and create_lion methods."""
    model = nn.Linear(4, 2)

    # Test AdamW creation via factory
    adamw_ctrl = OptimizerFactory.create_adamw(
        model_parameters=model.parameters(),
        lr=1e-3,
        scheduler_type="warmup_cosine",
        epochs=50,
    )
    assert isinstance(adamw_ctrl, OptimizerController)
    assert isinstance(adamw_ctrl.optimizer, torch.optim.AdamW)
    assert adamw_ctrl.get_learning_rate() == pytest.approx(1e-4)  # 0.1 start_factor

    # Test Lion creation via factory
    lion_ctrl = OptimizerFactory.create_lion(
        model_parameters=model.parameters(),
        lr=5e-5,
        betas=(0.95, 0.98),
        scheduler_type="cosine",
        epochs=30,
    )
    assert isinstance(lion_ctrl, OptimizerController)
    assert isinstance(lion_ctrl.optimizer, Lion)
    assert lion_ctrl.get_learning_rate() == pytest.approx(5e-5)


def test_optimizer_factory_dynamic_create() -> None:
    """Test OptimizerFactory.create with string identifiers and error handling."""
    model = nn.Linear(3, 1)

    opt_adamw = OptimizerFactory.create(
        optimizer_type="adamw",
        model_parameters=model.parameters(),
        lr=2e-4,
    )
    assert isinstance(opt_adamw.optimizer, torch.optim.AdamW)

    opt_lion = OptimizerFactory.create(
        optimizer_type="lion",
        model_parameters=model.parameters(),
        lr=1e-4,
    )
    assert isinstance(opt_lion.optimizer, Lion)

    with pytest.raises(ValueError, match="Unsupported optimizer_type"):
        OptimizerFactory.create(
            optimizer_type="unknown_opt",
            model_parameters=model.parameters(),
        )


def test_write_parametros_txt_audit_file() -> None:
    """Test write_parametros_txt generation in temporal training script."""
    import argparse
    from scripts.training.runners.smart.train_smart_temporal import write_parametros_txt

    temp_dir = Path(tempfile.mkdtemp(prefix="test_parametros_"))
    try:
        fpath = temp_dir / "parametros.txt"
        args = argparse.Namespace(
            data_dir=Path("data/processed/ds_plasticity_temporal"),
            models_dir=temp_dir,
            results_dir=Path("results/TrainingAnalysis"),
            epochs=50,
            batch_size=1,
            optimizer="lion",
            lr=1e-4,
            weight_decay=1e-4,
            scheduler="warmup_cosine",
            early_stopping_patience=None,
            max_grad_norm=1.0,
            use_amp=False,
            device="cpu",
            seed=42,
            parameter_channels=1,
            latent_dim=256,
            latent_geo_points=101,
            subsampled_points=101,
            num_blocks=8,
            num_heads=8,
            pos_scale_factor=1000.0,
            dropout=0.0,
        )
        summary = {"best_val_loss": 0.0421, "best_checkpoint": temp_dir / "best_model.pt"}
        kpis = {"best_epoch": 45, "val_loss_reduction_pct": 85.2}
        write_parametros_txt(fpath, args, summary=summary, kpis=kpis, duration_s=120.5)

        assert fpath.exists()
        text = fpath.read_text(encoding="utf-8")
        assert "SMART SURROGATE MODEL - TRAINING CONFIGURATION AUDIT" in text
        assert "optimizer:                    lion" in text
        assert "scheduler:                    warmup_cosine" in text
        assert "latent_dim:                   256" in text
        assert "latent_geo_points:            101" in text
        assert "num_blocks:                   8" in text
        assert "Best Validation Loss:         4.210000e-02" in text
        assert "Total Val Loss Reduction:     85.2%" in text
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_fine_tuning_scheduler_and_audit():
    """Verify that fine-tuning with min_lr and pretrained_weights is accurately recorded in audit."""
    from scripts.training.runners.smart.train_smart_temporal import write_parametros_txt
    import argparse

    temp_dir = Path(tempfile.mkdtemp(prefix="test_finetune_"))
    try:
        fpath = temp_dir / "parametros.txt"
        args = argparse.Namespace(
            data_dir=Path("data/processed/ds_plasticity_temporal"),
            models_dir=temp_dir,
            results_dir=Path("results/TrainingAnalysis"),
            epochs=200,
            batch_size=16,
            optimizer="lion",
            lr=1e-5,
            min_lr=1e-7,
            weight_decay=1e-4,
            scheduler="cosine",
            early_stopping_patience=None,
            max_grad_norm=1.0,
            use_amp=False,
            device="cpu",
            seed=42,
            parameter_channels=1,
            latent_dim=256,
            latent_geo_points=101,
            subsampled_points=101,
            num_blocks=8,
            num_heads=8,
            pos_scale_factor=1000.0,
            dropout=0.0,
            pretrained_weights=Path("models/LION/batch_size_16_fp32_swap_test/best_model.pt"),
            start_epoch=151,
        )
        write_parametros_txt(fpath, args)
        assert fpath.exists()
        text = fpath.read_text(encoding="utf-8")
        assert "min_lr:                       1e-07" in text
        assert "pretrained_weights:" in text
        assert "start_epoch:                  151" in text

        # Verify OptimizerFactory creates scheduler with 50 epochs and min_lr 1e-7
        dummy_param = [torch.nn.Parameter(torch.zeros(2, 2))]
        opt = OptimizerFactory.create(
            optimizer_type="lion",
            model_parameters=dummy_param,
            lr=1e-5,
            scheduler_type="cosine",
            epochs=50,
            min_lr=1e-7,
        )
        assert abs(opt.get_learning_rate() - 1e-5) < 1e-8
        for _ in range(50):
            opt.epoch_step()
        assert abs(opt.get_learning_rate() - 1e-7) < 1e-8
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_convergence_rate_kill_switch_log_slope_trigger() -> None:
    """Verify ConvergenceRateKillSwitch ignores steep decay and triggers on plateau."""
    # Steep exponential decay (~5%/epoch) must never trigger for min_rate=0.005
    ks_decay = ConvergenceRateKillSwitch(window_size=6, min_rate=0.005, patience=3)
    for ep in range(1, 25):
        val = 1.0 * (0.95 ** ep)
        ks_decay.check_epoch(val)
    assert ks_decay.last_decay_rate is not None
    assert ks_decay.last_decay_rate == pytest.approx(-np.log(0.95), rel=1e-5)
    assert ks_decay.below_threshold_count == 0

    # Flat curve must trigger exactly on epoch window_size + patience - 1
    ks_flat = ConvergenceRateKillSwitch(window_size=5, min_rate=0.002, patience=3)
    for _ in range(6):  # epochs 1..6 (hits 1 & 2 on epochs 5 & 6)
        ks_flat.check_epoch(0.05)
    assert ks_flat.below_threshold_count == 2
    with pytest.raises(StopIteration, match="Convergence rate stopping triggered by KillSwitch"):
        ks_flat.check_epoch(0.05)


def test_convergence_rate_kill_switch_min_epochs_warmup_guard() -> None:
    """Verify min_epochs protects warmup while still recording rolling history."""
    ks = ConvergenceRateKillSwitch(window_size=4, min_rate=0.01, patience=2, min_epochs=7)
    # Flat during epochs 1..6: history fills, but warmup suppresses triggering
    for _ in range(6):
        ks.check_epoch(0.10)
    assert len(ks.history) == 4
    assert ks.below_threshold_count == 0

    # Epoch 7 (epochs_seen == min_epochs): first stall count
    ks.check_epoch(0.10)
    assert ks.below_threshold_count == 1

    # Epoch 8: patience=2 reached -> triggers
    with pytest.raises(StopIteration, match="Convergence rate stopping triggered"):
        ks.check_epoch(0.10)


def test_convergence_rate_kill_switch_validation_and_edge_cases() -> None:
    """Verify constructor validation, None/NaN/Inf resilience, and near-zero clamping."""
    with pytest.raises(ValueError, match="window_size"):
        ConvergenceRateKillSwitch(window_size=1)
    with pytest.raises(ValueError, match="min_rate"):
        ConvergenceRateKillSwitch(min_rate=-0.01)
    with pytest.raises(ValueError, match="patience"):
        ConvergenceRateKillSwitch(patience=0)
    with pytest.raises(ValueError, match="min_epochs"):
        ConvergenceRateKillSwitch(min_epochs=-1)
    with pytest.raises(ValueError, match="eps"):
        ConvergenceRateKillSwitch(eps=0.0)

    ks = ConvergenceRateKillSwitch(window_size=4, min_rate=0.002, patience=1)
    assert ks.check_step(1.0, 0.5) is False
    assert ks.check_epoch(None) is False
    assert ks.check_epoch(float("nan")) is False
    assert ks.check_epoch(float("inf")) is False
    assert ks.epochs_seen == 0

    # Zero losses clamp cleanly via eps without math domain error
    for _ in range(3):
        ks.check_epoch(0.0)
    with pytest.raises(StopIteration):
        ks.check_epoch(0.0)


def test_convergence_rate_kill_switch_state_dict_resume() -> None:
    """Verify KillSwitch rolling window persists through OptimizerController checkpoints."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_ks_resume_"))
    try:
        model = nn.Linear(2, 2)
        ks1 = ConvergenceRateKillSwitch(window_size=5, min_rate=0.002, patience=3)
        opt1 = OptimizerFactory.create_adamw(
            model_parameters=model.parameters(),
            lr=1e-3,
            kill_switch=ks1,
        )
        ckpt_handler = TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=2)

        # Feed 6 flat epochs (epochs 5 & 6 increment below_threshold_count to 2)
        for ep in range(1, 7):
            opt1.epoch_step(0.05)
        ckpt_path = ckpt_handler.save(
            epoch=6,
            model=model,
            metrics={"loss_total": 0.05},
            is_best=True,
            **opt1.get_state_dict(),
        )

        # Resume into fresh controller + ConvergenceRateKillSwitch
        model2 = nn.Linear(2, 2)
        ks2 = ConvergenceRateKillSwitch(window_size=5, min_rate=0.002, patience=3)
        opt2 = OptimizerFactory.create_adamw(
            model_parameters=model2.parameters(),
            lr=1e-3,
            kill_switch=ks2,
        )
        payload = ckpt_handler.load_checkpoint(ckpt_path, model2)
        opt2.load_state(payload)

        assert ks2.history == ks1.history
        assert ks2.epochs_seen == 6
        assert ks2.below_threshold_count == 2

        # Next flat epoch (epoch 7) must immediately hit patience=3 and raise StopIteration
        with pytest.raises(StopIteration, match="Convergence rate stopping triggered"):
            opt2.epoch_step(0.05)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_early_stopping_min_epochs_and_state_dict_resume() -> None:
    """Verify EarlyStoppingKillSwitch min_epochs warmup protection and state persistence."""
    ks = EarlyStoppingKillSwitch(patience=2, min_delta=1e-3, min_epochs=4)
    # Epoch 1..4: best_metric=0.5, no improvement on 2..4, suppressed by min_epochs=4
    ks.check_epoch(0.5)
    ks.check_epoch(0.5)
    ks.check_epoch(0.5)
    ks.check_epoch(0.5)
    assert ks.wait_count == 0
    assert ks.epochs_seen == 4

    # Epoch 5: first wait count; persist and restore into fresh switch
    ks.check_epoch(0.5)
    assert ks.wait_count == 1
    saved = ks.state_dict()

    ks_restored = EarlyStoppingKillSwitch(patience=2, min_delta=1e-3, min_epochs=4)
    ks_restored.load_state_dict(saved)
    assert ks_restored.wait_count == 1
    assert ks_restored.best_metric == pytest.approx(0.5)
    assert ks_restored.epochs_seen == 5

    # Epoch 6: patience=2 exceeded -> StopIteration
    with pytest.raises(StopIteration, match="Early stopping triggered"):
        ks_restored.check_epoch(0.5)


def test_training_engine_convergence_rate_integration() -> None:
    """Test TrainingEngine stopping cleanly with injected ConvergenceRateKillSwitch."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_conv_rate_engine_"))
    try:
        dataset = DummyPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(
            train_samples=dataset,
            val_samples=dataset,
            batch_size=2,
        )
        config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "latent_dim": 32,
            "latent_geometry_points": 16,
            "subsampled_geometry_points": 32,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 2,
        }
        wrapper = SMARTModelWrapper(config=config)
        loss_engine = RelativeL2LossEngine()
        # High min_rate ensures guaranteed trigger within a few epochs
        kill_switch = ConvergenceRateKillSwitch(
            window_size=3,
            min_rate=10.0,
            patience=2,
            min_epochs=0,
        )
        optimizer = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            epochs=10,
            kill_switch=kill_switch,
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
        )
        results = engine.train(epochs=10, device=torch.device("cpu"))

        assert results.get("early_stopped") is True
        assert results.get("stopped_epoch") == 4
        assert "Convergence rate stopping triggered" in str(results.get("stop_reason", ""))
        assert results["best_checkpoint"].exists()
        latest_payload = torch.load(temp_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert latest_payload.get("early_stopped") is True
        assert "kill_switch_state_dict" in latest_payload
        assert latest_payload["kill_switch_state_dict"]["epochs_seen"] == 4
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class _LinearDictModelWrapper:
    """Minimal dict-based linear ModelWrapper for deterministic accumulation tests."""

    EXPECTED_BATCH_TYPE = dict

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        self._module = nn.Linear(in_features, out_features)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Project input tensor to displacement predictions."""
        return {"displacements": self._module(batch["inputs"])}

    def get_torch_module(self) -> nn.Module:
        """Return underlying linear module."""
        return self._module


class _DeterministicDictBatchLoader:
    """Deterministic non-shuffling dict BatchLoader with configurable drop_last."""

    BATCH_TYPE = dict

    def __init__(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        batch_size: int,
        drop_last: bool = False,
    ) -> None:
        from torch.utils.data import DataLoader, TensorDataset

        self._drop_last: bool = bool(drop_last)
        dataset = TensorDataset(inputs, targets)

        def _collate(rows: list) -> Dict[str, object]:
            xs = torch.stack([r[0] for r in rows], dim=0)
            ys = torch.stack([r[1] for r in rows], dim=0)
            return {"inputs": xs, "targets": {"displacements": ys}}

        self._train_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=self._drop_last,
            collate_fn=_collate,
        )
        self._val_loader = DataLoader(
            dataset,
            batch_size=len(inputs),
            shuffle=False,
            drop_last=False,
            collate_fn=_collate,
        )

    def get_train_loader(self):
        """Return deterministic training loader."""
        return self._train_loader

    def get_val_loader(self):
        """Return full-batch validation loader."""
        return self._val_loader

    def reconstruct_predictions(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        """Pass-through reconstruction."""
        del batch
        return predictions


@pytest.mark.parametrize("optimizer_type", ["adamw", "lion"])
def test_gradient_accumulation_exact_equivalence(optimizer_type: str) -> None:
    """Verify BS=2, K=4 matches BS=8, K=1 identically across AdamW and Lion."""
    from src.training.budgets import StepBudget
    from src.training.schedulers import CosineAnnealingPolicy, LRSchedulerStage, SequentialLRScheduler

    torch.manual_seed(123)
    inputs = torch.randn(8, 4)
    targets = torch.randn(8, 2)
    initial_state = _LinearDictModelWrapper().get_torch_module().state_dict()
    flops_per_step = 100.0

    def _run(batch_size: int, accum_steps: int) -> tuple:
        temp_dir = Path(tempfile.mkdtemp(prefix="test_grad_accum_eq_"))
        try:
            wrapper = _LinearDictModelWrapper()
            wrapper.get_torch_module().load_state_dict(
                {k: v.clone() for k, v in initial_state.items()}
            )
            loader = _DeterministicDictBatchLoader(
                inputs=inputs,
                targets=targets,
                batch_size=batch_size,
                drop_last=True,
            )
            ctrl = OptimizerFactory.create(
                optimizer_type=optimizer_type,
                model_parameters=wrapper.get_torch_module().parameters(),
                lr=1e-2,
                weight_decay=1e-3,
                scheduler_type=None,
                epochs=3,
            )
            ctrl.scheduler = SequentialLRScheduler(
                stages=[
                    LRSchedulerStage(
                        optimizer=ctrl._optimizer,
                        policy=CosineAnnealingPolicy(min_lr=1e-4),
                        budget=StepBudget(max_steps=3),
                    )
                ]
            )
            engine = TrainingEngine(
                model_wrapper=wrapper,
                batch_loader=loader,
                loss_engine=MSELossEngine(),
                optimizer=ctrl,
                checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
                logger=CliProgressMonitor(batch_size=batch_size),
                flops_per_step=flops_per_step,
                gradient_accumulation_steps=accum_steps,
            )
            summary = engine.train(
                epochs=3,
                device=torch.device("cpu"),
                max_grad_norm=1.0,
            )
            step_budget = ctrl.scheduler.stages[0].budget
            assert isinstance(step_budget, StepBudget)
            params = {
                k: v.detach().clone()
                for k, v in wrapper.get_torch_module().state_dict().items()
            }
            return params, summary, step_budget.elapsed_steps
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    params_ref, summary_ref, steps_ref = _run(batch_size=8, accum_steps=1)
    params_acc, summary_acc, steps_acc = _run(batch_size=2, accum_steps=4)

    assert steps_acc == steps_ref == 3
    assert summary_acc["cumulative_flops"] == pytest.approx(summary_ref["cumulative_flops"])
    assert summary_acc["cumulative_flops"] == pytest.approx(3.0 * flops_per_step)
    assert summary_acc["best_val_loss"] == pytest.approx(
        summary_ref["best_val_loss"],
        rel=1e-5,
        abs=1e-6,
    )
    for name in params_ref:
        assert torch.allclose(params_acc[name], params_ref[name], atol=1e-6, rtol=1e-5)


def test_gradient_accumulation_drop_last_and_partial_window() -> None:
    """Verify accumulation-window drop_last trimming and partial-window rescaling."""
    torch.manual_seed(7)
    inputs_10 = torch.randn(10, 4)
    targets_10 = torch.randn(10, 2)
    base_state = _LinearDictModelWrapper().get_torch_module().state_dict()

    # 1. drop_last=True with 10 samples, BS=2, K=4 -> 5 micro-batches -> 1 step (4 batches)
    temp_dir = Path(tempfile.mkdtemp(prefix="test_grad_accum_drop_"))
    try:
        wrapper = _LinearDictModelWrapper()
        loader = _DeterministicDictBatchLoader(
            inputs=inputs_10,
            targets=targets_10,
            batch_size=2,
            drop_last=True,
        )
        ctrl = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-2,
            scheduler_type=None,
            epochs=1,
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=MSELossEngine(),
            optimizer=ctrl,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
            logger=CliProgressMonitor(batch_size=2),
            flops_per_step=50.0,
            gradient_accumulation_steps=4,
        )
        summary = engine.train(epochs=1, device=torch.device("cpu"))
        assert summary["cumulative_flops"] == pytest.approx(50.0)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # 2. drop_last=True with fewer micro-batches than K raises ValueError
    temp_dir = Path(tempfile.mkdtemp(prefix="test_grad_accum_err_"))
    try:
        wrapper = _LinearDictModelWrapper()
        loader = _DeterministicDictBatchLoader(
            inputs=inputs_10[:4],
            targets=targets_10[:4],
            batch_size=2,
            drop_last=True,
        )
        ctrl = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-2,
            scheduler_type=None,
            epochs=1,
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=MSELossEngine(),
            optimizer=ctrl,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
            logger=CliProgressMonitor(batch_size=2),
            gradient_accumulation_steps=4,
        )
        with pytest.raises(ValueError, match="fewer than gradient_accumulation_steps"):
            engine.train(epochs=1, device=torch.device("cpu"))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # 3. drop_last=False with 6 samples, BS=2, K=4 -> partial window scaled by 1/3
    inputs_6 = inputs_10[:6]
    targets_6 = targets_10[:6]

    def _run_partial(batch_size: int, accum_steps: int) -> Dict[str, torch.Tensor]:
        run_dir = Path(tempfile.mkdtemp(prefix="test_grad_accum_partial_"))
        try:
            wrap = _LinearDictModelWrapper()
            wrap.get_torch_module().load_state_dict(
                {k: v.clone() for k, v in base_state.items()}
            )
            ldr = _DeterministicDictBatchLoader(
                inputs=inputs_6,
                targets=targets_6,
                batch_size=batch_size,
                drop_last=False,
            )
            opt = OptimizerFactory.create_adamw(
                wrap.get_torch_module().parameters(),
                lr=1e-2,
                scheduler_type=None,
                epochs=2,
            )
            eng = TrainingEngine(
                model_wrapper=wrap,
                batch_loader=ldr,
                loss_engine=MSELossEngine(),
                optimizer=opt,
                checkpointer=TorchCheckpointHandler(checkpoint_dir=run_dir, keep_last_n=1),
                logger=CliProgressMonitor(batch_size=batch_size),
                gradient_accumulation_steps=accum_steps,
            )
            eng.train(epochs=2, device=torch.device("cpu"), max_grad_norm=1.0)
            return {
                k: v.detach().clone()
                for k, v in wrap.get_torch_module().state_dict().items()
            }
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

    params_full = _run_partial(batch_size=6, accum_steps=1)
    params_part = _run_partial(batch_size=2, accum_steps=4)
    for name in params_full:
        assert torch.allclose(params_part[name], params_full[name], atol=1e-6, rtol=1e-5)


def test_gradient_accumulation_validation_and_cli_helpers() -> None:
    """Verify validation guards and cli_helpers integration for accumulation flags."""
    import argparse

    from scripts.training.runners.cli_helpers import (
        add_dynamic_scheduler_and_safeguard_args,
        append_dynamic_and_safeguard_cli_args,
        build_engine_accumulation_kwargs,
        format_dynamic_and_safeguard_audit_lines,
        validate_accumulation_config,
    )
    from src.training.interfaces import Optimizer as BaseOptimizer

    temp_dir = Path(tempfile.mkdtemp(prefix="test_grad_accum_val_"))
    try:
        wrapper = _LinearDictModelWrapper()
        loader = _DeterministicDictBatchLoader(
            inputs=torch.randn(4, 4),
            targets=torch.randn(4, 2),
            batch_size=2,
        )
        ctrl = OptimizerFactory.create_adamw(
            wrapper.get_torch_module().parameters(),
            lr=1e-3,
            scheduler_type=None,
            epochs=1,
        )

        for bad_k in (0, -2, True):
            with pytest.raises(ValueError, match="gradient_accumulation_steps"):
                TrainingEngine(
                    model_wrapper=wrapper,
                    batch_loader=loader,
                    loss_engine=MSELossEngine(),
                    optimizer=ctrl,
                    checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
                    logger=CliProgressMonitor(batch_size=2),
                    gradient_accumulation_steps=bad_k,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="gradient_accumulation_steps"):
                validate_accumulation_config({"gradient_accumulation_steps": bad_k})

        with pytest.raises(ValueError, match="drop_last"):
            validate_accumulation_config({"drop_last": "yes"})

        class _BareOptimizer(BaseOptimizer):
            def step(self, loss: torch.Tensor, max_grad_norm=None) -> float:
                del loss, max_grad_norm
                return 0.0

            def epoch_step(self, metric=None) -> float:
                del metric
                return 1e-3

        with pytest.raises(TypeError, match="backward\\(\\)"):
            TrainingEngine(
                model_wrapper=wrapper,
                batch_loader=loader,
                loss_engine=MSELossEngine(),
                optimizer=_BareOptimizer(ctrl._optimizer),
                checkpointer=TorchCheckpointHandler(checkpoint_dir=temp_dir, keep_last_n=1),
                logger=CliProgressMonitor(batch_size=2),
                gradient_accumulation_steps=2,
            )

        parser = argparse.ArgumentParser()
        parser.add_argument("--batch_size", type=int, default=8)
        parser.add_argument("--epochs", type=int, default=10)
        add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=True)

        args_default = parser.parse_args([])
        assert build_engine_accumulation_kwargs(args_default) == {
            "gradient_accumulation_steps": 1
        }
        assert args_default.drop_last is False
        default_audit = "\n".join(format_dynamic_and_safeguard_audit_lines(args_default))
        assert "gradient_accumulation_steps" not in default_audit
        assert "drop_last" not in default_audit

        cmd_default: list[str] = []
        append_dynamic_and_safeguard_cli_args(cmd_default, {})
        assert cmd_default == []

        args_active = parser.parse_args(["--gradient-accumulation-steps", "4", "--drop-last"])
        assert build_engine_accumulation_kwargs(args_active) == {
            "gradient_accumulation_steps": 4
        }
        assert args_active.drop_last is True
        active_audit = "\n".join(format_dynamic_and_safeguard_audit_lines(args_active))
        assert "gradient_accumulation_steps:  4" in active_audit
        assert "effective_batch_size:         32" in active_audit
        assert "drop_last:                    True" in active_audit

        cmd_active: list[str] = []
        append_dynamic_and_safeguard_cli_args(
            cmd_active,
            {"gradient_accumulation_steps": 4, "drop_last": True},
        )
        assert cmd_active == ["--gradient-accumulation-steps", "4", "--drop-last"]
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)







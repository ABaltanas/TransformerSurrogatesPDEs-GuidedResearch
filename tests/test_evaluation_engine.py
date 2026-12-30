"""Unit and integration tests for the EvaluationEngine subsystem."""

import json
from pathlib import Path
import shutil
import tempfile
from typing import Dict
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
from src.training.contracts import SurfVolBatch
from src.training.wrappers.smart_wrapper import SMARTModelWrapper


class MockEvalPlasticityDataset(Dataset):
    """Generates synthetic test partition data for evaluation testing."""

    def __init__(self, num_samples: int = 4) -> None:
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        # Die contour: (101, 2)
        die_x = np.linspace(-49.65, 0.35, 101, dtype=np.float32)
        die_y = 20.0 + 2.0 * np.sin(die_x / 5.0).astype(np.float32)
        die = np.stack([die_x, die_y], axis=-1)

        # Initial coordinates: (101, 31, 2)
        x_grid = np.linspace(-49.65, 0.35, 101, dtype=np.float32)
        y_grid = np.linspace(0.0, 14.9, 31, dtype=np.float32)
        xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
        coords_initial = np.stack([xx, yy], axis=-1)

        # Displacements in mm: (101, 31, 2)
        ux = 0.2 * np.sin(xx).astype(np.float32)
        uy = -0.5 * np.cos(yy).astype(np.float32)
        displacements = np.stack([ux, uy], axis=-1)

        return {
            "die_boundary": die,
            "coords_initial": coords_initial,
            "coords": coords_initial + displacements,
            "displacements": displacements,
        }


def test_batched_inference_runner() -> None:
    """Test BatchedInferenceRunner on mock dataset with ModelWrapper and SurfVolBatch."""
    dataset = MockEvalPlasticityDataset(num_samples=4)
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)
    dataloader = loader.get_test_loader()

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

    runner = BatchedInferenceRunner()
    preds = runner.predict(
        wrapper,
        dataloader,
        device=torch.device("cpu"),
        batch_loader=loader,
    )

    assert "displacements" in preds
    assert preds["displacements"].shape == (4, 101, 31, 2)
    assert "surf_pred" in preds
    assert preds["surf_pred"].shape == (4, 101, 2)
    assert "vol_pred" in preds
    assert preds["vol_pred"].shape == (4, 3030, 2)


def test_statistical_denormalizer() -> None:
    """Test exact mathematical inverse scaling to physical millimeters."""
    denormalizer = StatisticalDenormalizer()

    stats = {
        "displacements": {
            "per_channel": {
                "mean": [0.5, -2.0],
                "std": [1.5, 3.0],
            }
        }
    }

    # Normalized input: zeros should become mean, ones should become mean + std
    pred_norm = {"displacements": np.zeros((2, 10, 10, 2), dtype=np.float32)}
    target_norm = {
        "displacements": np.ones((2, 10, 10, 2), dtype=np.float32),
        "coords_initial": np.zeros((2, 10, 10, 2), dtype=np.float32),
    }

    phys_preds, phys_targets = denormalizer.denormalize(pred_norm, target_norm, stats)

    # Check that zeros scaled to mean
    assert np.allclose(phys_preds["displacements"][:, :, :, 0], 0.5)
    assert np.allclose(phys_preds["displacements"][:, :, :, 1], -2.0)

    # Check coords = x0 + u
    assert np.allclose(phys_preds["coords"], phys_preds["displacements"])


def test_plasticity_metrics_calculator() -> None:
    """Test Relative L2, L_infinity, surface vs volume, and Sobolev H1 semi-norm."""
    calc = PlasticityMetricsCalculator()
    shape = (2, 101, 31, 2)

    # Identical predictions -> 0 error
    true_u = np.ones(shape, dtype=np.float64)
    pred_u = np.ones(shape, dtype=np.float64)

    metrics = calc.compute_metrics(
        pred_phys={"displacements": pred_u},
        target_phys={"displacements": true_u},
        initial_mesh=np.zeros(shape, dtype=np.float64),
    )

    assert metrics["rel_l2_overall"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["joint_4channel_rel_l2"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["l_inf_max_mm"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["surface_rel_l2"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["volume_rel_l2"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["sobolev_h1_semi_norm"] == pytest.approx(0.0, abs=1e-6)

    # Shifted prediction
    pred_u_shifted = true_u + 0.1
    metrics_shifted = calc.compute_metrics(
        pred_phys={"displacements": pred_u_shifted},
        target_phys={"displacements": true_u},
        initial_mesh=np.zeros(shape, dtype=np.float64),
    )
    assert metrics_shifted["l_inf_max_mm"] == pytest.approx(0.1, abs=1e-6)
    assert metrics_shifted["rel_l2_overall"] > 0.0
    assert metrics_shifted["joint_4channel_rel_l2"] > 0.0

    # With realistic large mesh coordinates, Joint 4-Channel error is significantly lower than Pure Displacement
    mesh_large = np.ones(shape, dtype=np.float64) * 20.0
    metrics_large_mesh = calc.compute_metrics(
        pred_phys={"displacements": pred_u_shifted},
        target_phys={"displacements": true_u},
        initial_mesh=mesh_large,
    )
    assert metrics_large_mesh["joint_4channel_rel_l2"] < metrics_shifted["rel_l2_overall"]


def test_die_penetration_validator() -> None:
    """Test DiePenetrationValidator detects contact violations."""
    validator = DiePenetrationValidator(tolerance_mm=0.05)
    n, nx, ny = 2, 101, 31

    coords = np.zeros((n, nx, ny, 2), dtype=np.float64)
    die = np.zeros((n, nx, 2), dtype=np.float64)

    # Scenario 1: Workpiece top surface at y = 15.0, Die at y = 20.0 -> No penetration
    coords[:, :, -1, 1] = 15.0
    die[:, :, 1] = 20.0
    res_pass = validator.check_constraints(coords, die)
    assert res_pass["max_die_penetration_mm"] == 0.0
    assert res_pass["contact_feasibility_pass"] == 1.0
    assert res_pass["penetration_violation_rate_pct"] == 0.0

    # Scenario 2: Workpiece surface at y = 22.0, Die at y = 20.0 -> 2.0mm penetration
    coords[:, :, -1, 1] = 22.0
    res_fail = validator.check_constraints(coords, die)
    assert res_fail["max_die_penetration_mm"] == pytest.approx(2.0, abs=1e-5)
    assert res_fail["contact_feasibility_pass"] == 0.0
    assert res_fail["penetration_violation_rate_pct"] == 100.0


def test_hardware_profiler() -> None:
    """Test HardwareProfiler measuring latency, parameter counts, and speedup."""
    profiler = HardwareProfiler(warmup_runs=2, timing_runs=3)

    model = nn.Linear(10, 5)
    sample_batch = {"inputs": torch.randn(2, 10)}

    res = profiler.profile_inference(
        model=model,
        sample_batch=sample_batch,
        device=torch.device("cpu"),
        fem_reference_time_s=120.0,
    )

    assert res["inference_latency_ms_per_sample"] > 0.0
    assert res["total_parameters"] == (10 * 5 + 5)
    assert res["surrogate_speedup_vs_fem"] > 100.0


def test_hardware_profiler_with_surf_vol_batch() -> None:
    """Test HardwareProfiler handles SurfVolBatch device transfer and batch_size."""
    profiler = HardwareProfiler(warmup_runs=1, timing_runs=2)
    dataset = MockEvalPlasticityDataset(num_samples=4)
    loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=4)
    sample_batch = next(iter(loader.get_test_loader()))
    assert isinstance(sample_batch, SurfVolBatch)
    assert sample_batch.batch_size == 4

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

    res = profiler.profile_inference(
        model=wrapper,
        sample_batch=sample_batch,
        device=torch.device("cpu"),
        fem_reference_time_s=120.0,
    )
    assert res["inference_latency_ms_per_sample"] > 0.0
    assert res["total_parameters"] > 0
    assert res["surrogate_speedup_vs_fem"] > 0.0


def test_evaluation_engine_end_to_end() -> None:
    """Test full EvaluationEngine lifecycle and report artifact export."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        dataset = MockEvalPlasticityDataset(num_samples=4)
        loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)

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

        # Mock stats file
        stats_file = temp_dir / "statistical_data.json"
        stats_data = {
            "displacements": {
                "per_channel": {
                    "mean": [0.0, 0.0],
                    "std": [1.0, 1.0],
                }
            }
        }
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats_data, f)

        # Initialize engine
        engine = EvaluationEngine(
            runner=BatchedInferenceRunner(),
            denormalizer=StatisticalDenormalizer(),
            metrics_calc=PlasticityMetricsCalculator(),
            validator=DiePenetrationValidator(),
            profiler=HardwareProfiler(warmup_runs=1, timing_runs=2),
            exporter=CompositeReportExporter(),
        )

        results = engine.evaluate(
            model=wrapper,
            checkpoint_path=None,
            batch_loader=loader,
            stats_path=stats_file,
            output_dir=temp_dir / "report",
            device=torch.device("cpu"),
            fem_reference_time_s=120.0,
        )

        assert "physical_metrics" in results
        assert "joint_4channel_rel_l2" in results["physical_metrics"]
        assert "feasibility_metrics" in results
        assert "computational_metrics" in results
        assert "exported_artifacts" in results

        # Verify exported artifacts
        assert (temp_dir / "report" / "evaluation_summary.md").exists()
        assert (temp_dir / "report" / "evaluation_metrics.json").exists()

        md_content = (temp_dir / "report" / "evaluation_summary.md").read_text(encoding="utf-8")
        assert "Pure Displacement Relative L2 Error" in md_content
        assert "Joint 4-Channel Relative L2 Error (Literature)" in md_content
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_training_telemetry_analyzer() -> None:
    """Test TrainingTelemetryAnalyzer parsing, KPI calculation, CSV export, and plot generation."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        from src.evaluation.training_history import TrainingTelemetryAnalyzer

        metrics_file = temp_dir / "training_metrics.jsonl"
        records = [
            {
                "epoch": 1,
                "total_epochs": 3,
                "timestamp": 100.0,
                "train": {"loss_surf": 0.5, "loss_vol": 0.5, "loss_total": 1.0},
                "val": {"loss_surf": 0.4, "loss_vol": 0.4, "loss_total": 0.8},
                "lr": 1e-4,
            },
            {
                "epoch": 2,
                "total_epochs": 3,
                "timestamp": 110.0,
                "train": {"loss_surf": 0.2, "loss_vol": 0.3, "loss_total": 0.5},
                "val": {"loss_surf": 0.15, "loss_vol": 0.2, "loss_total": 0.35},
                "lr": 5e-5,
            },
            {
                "epoch": 3,
                "total_epochs": 3,
                "timestamp": 120.0,
                "train": {"loss_surf": 0.1, "loss_vol": 0.2, "loss_total": 0.3},
                "val": {"loss_surf": 0.1, "loss_vol": 0.15, "loss_total": 0.25},
                "lr": 1e-5,
            },
        ]
        with open(metrics_file, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        analyzer = TrainingTelemetryAnalyzer()
        res = analyzer.analyze_and_export(metrics_file=metrics_file, output_dir=temp_dir / "out")

        kpis = res["training_kpis"]
        assert kpis["total_epochs"] == 3
        assert kpis["best_epoch"] == 3
        assert kpis["best_val_loss"] == pytest.approx(0.25, abs=1e-5)
        assert kpis["initial_val_loss"] == pytest.approx(0.8, abs=1e-5)
        assert kpis["val_loss_reduction_pct"] == pytest.approx((1.0 - 0.25 / 0.8) * 100.0, abs=1e-3)
        assert kpis["best_val_loss_surf"] == pytest.approx(0.1, abs=1e-5)
        assert kpis["best_val_loss_vol"] == pytest.approx(0.15, abs=1e-5)

        # Artifacts verification
        artifacts = res["artifacts"]
        assert (temp_dir / "out" / "training_history.csv").exists()
        assert (temp_dir / "out" / "training_metrics.jsonl").exists()
        assert (temp_dir / "out" / "training_curves.png").exists()
        assert (temp_dir / "out" / "training_curves.png").stat().st_size > 1000

        # Check CSV content
        with open(artifacts["training_history_csv"], "r", encoding="utf-8") as f:
            lines = f.readlines()
            assert len(lines) == 4  # header + 3 rows
            assert "train_loss_total" in lines[0]
            assert "val_loss_surf" in lines[0]
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_evaluation_engine_with_training_telemetry() -> None:
    """Test full EvaluationEngine end-to-end integration with training telemetry."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        dataset = MockEvalPlasticityDataset(num_samples=2)
        loader = DieDatasetSurfVolBatchLoader(test_samples=dataset, batch_size=2)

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

        stats_file = temp_dir / "statistical_data.json"
        stats_data = {
            "displacements": {
                "per_channel": {
                    "mean": [0.0, 0.0],
                    "std": [1.0, 1.0],
                }
            }
        }
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats_data, f)

        # Create training metrics
        metrics_file = temp_dir / "training_metrics.jsonl"
        with open(metrics_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": 1, "total_epochs": 1, "train": {"loss_total": 0.5, "loss_surf": 0.2, "loss_vol": 0.3}, "val": {"loss_total": 0.4, "loss_surf": 0.15, "loss_vol": 0.25}, "lr": 1e-4}) + "\n")

        engine = EvaluationEngine(
            runner=BatchedInferenceRunner(),
            denormalizer=StatisticalDenormalizer(),
            metrics_calc=PlasticityMetricsCalculator(),
            validator=DiePenetrationValidator(),
            profiler=HardwareProfiler(warmup_runs=1, timing_runs=1),
            exporter=CompositeReportExporter(),
        )

        output_dir = temp_dir / "eval_out"
        summary = engine.evaluate(
            model=wrapper,
            checkpoint_path=None,
            batch_loader=loader,
            stats_path=stats_file,
            output_dir=output_dir,
            device=torch.device("cpu"),
            training_metrics_path=metrics_file,
        )

        assert "training_kpis" in summary
        assert summary["training_kpis"]["total_epochs"] == 1
        assert "training_curves_plot" in summary["exported_artifacts"]
        assert "training_history_csv" in summary["exported_artifacts"]

        # Check markdown report includes Section 4
        md_path = output_dir / "evaluation_summary.md"
        assert md_path.exists()
        md_text = md_path.read_text(encoding="utf-8")
        assert "### 4. Training Convergence & Optimization KPIs" in md_text
        assert "training_curves.png" in md_text
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_evaluation_engine_contract_mismatch_fails_fast() -> None:
    """Verify EvaluationEngine.evaluate raises TypeError on incompatible BatchLoader."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_eval_contract_mismatch_"))
    try:
        dataset = MockEvalPlasticityDataset(num_samples=2)
        incompatible_loader = StandardBatchLoader(test_samples=dataset, batch_size=2)
        wrapper = SMARTModelWrapper(
            config={
                "spatial_dim": 2,
                "surface_channels": 2,
                "volume_channels": 2,
                "latent_dim": 16,
                "latent_geometry_points": 8,
                "subsampled_geometry_points": 16,
                "num_encoder_decoder_blocks": 1,
                "num_heads": 2,
            }
        )
        stats_file = temp_dir / "statistical_data.json"
        stats_file.write_text(
            json.dumps({"displacements": {"per_channel": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}}}),
            encoding="utf-8",
        )
        engine = EvaluationEngine(
            runner=BatchedInferenceRunner(),
            denormalizer=StatisticalDenormalizer(),
            metrics_calc=PlasticityMetricsCalculator(),
            validator=DiePenetrationValidator(),
            profiler=HardwareProfiler(warmup_runs=1, timing_runs=1),
            exporter=CompositeReportExporter(),
        )
        with pytest.raises(TypeError, match="Incompatible batch contract"):
            engine.evaluate(
                model=wrapper,
                checkpoint_path=None,
                batch_loader=incompatible_loader,
                stats_path=stats_file,
                output_dir=temp_dir / "out",
                device=torch.device("cpu"),
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_paper_native_metrics_parity_with_loss_engines() -> None:
    """Verify PLT, uPDEt, and SMART physical test metrics match their Torch loss engines."""
    from src.training.losses import (
        PLTPerSampleRelL2LossEngine,
        SMARTCombinedRelL2LossEngine,
        UPDEtChannelRelL2LossEngine,
    )

    rng = np.random.default_rng(7)
    n, nx, ny = 3, 15, 6
    x_grid = np.linspace(-50.0, 0.0, nx, dtype=np.float64)
    y_grid = np.linspace(14.9, -0.1, ny, dtype=np.float64)  # Descending y -> top_idx=0
    xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
    mesh = np.broadcast_to(np.stack([xx, yy], axis=-1)[None], (n, nx, ny, 2)).copy()

    true_u = rng.normal(loc=1.5, scale=0.4, size=(n, nx, ny, 2))
    pred_u = true_u + rng.normal(loc=0.0, scale=0.1, size=(n, nx, ny, 2))

    calc = PlasticityMetricsCalculator(eps=1e-8, smart_eps=1e-5)
    metrics = calc.compute_metrics(
        pred_phys={"displacements": pred_u},
        target_phys={"displacements": true_u},
        initial_mesh=mesh,
    )

    # Compare directly against Torch LossEngines on identical physical tensors (top_idx=0)
    pred_t = torch.from_numpy(pred_u)
    true_t = torch.from_numpy(true_u)
    surf_pred_t = pred_t[:, :, 0, :]
    surf_true_t = true_t[:, :, 0, :]
    vol_pred_t = pred_t[:, :, 1:, :].reshape(n, -1, 2)
    vol_true_t = true_t[:, :, 1:, :].reshape(n, -1, 2)

    plt_loss, _ = PLTPerSampleRelL2LossEngine(eps=1e-8).compute(
        {"displacements": pred_t},
        {"displacements": true_t},
        None,
    )
    updet_loss, _ = UPDEtChannelRelL2LossEngine(eps=1e-8).compute(
        {"surf_pred": surf_pred_t, "vol_pred": vol_pred_t},
        {"surf_data": surf_true_t, "vol_data": vol_true_t},
        None,
    )
    smart_loss, _ = SMARTCombinedRelL2LossEngine(eps=1e-5).compute(
        {"surf_pred": surf_pred_t, "vol_pred": vol_pred_t},
        {"surf_data": surf_true_t, "vol_data": vol_true_t},
        None,
    )

    assert metrics["plt_per_sample_rel_l2"] == pytest.approx(float(plt_loss.item()), rel=1e-6)
    assert metrics["updet_channel_rel_l2"] == pytest.approx(float(updet_loss.item()), rel=1e-6)
    assert metrics["smart_combined_rel_l2"] == pytest.approx(float(smart_loss.item()), rel=1e-6)


def test_training_telemetry_compute_curves_nan_and_rollback_audit() -> None:
    """Verify NaN-safe KPIs, post-hoc FLOPs reconstruction, compute plot, and rollback audit."""
    from src.evaluation.training_history import TrainingTelemetryAnalyzer

    temp_dir = Path(tempfile.mkdtemp(prefix="test_telemetry_compute_"))
    try:
        ckpt_dir = temp_dir / "model_run"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = ckpt_dir / "training_metrics.jsonl"

        records = [
            {
                "epoch": 1,
                "total_epochs": 4,
                "timestamp": 100.0,
                "train": {"loss_total": 0.60},
                "val": {"loss_total": 0.50},
                "lr": 5e-5,
                "elapsed_train_seconds": 900.0,
                "cumulative_flops": 0.0,
            },
            {
                "epoch": 2,
                "total_epochs": 4,
                "timestamp": 200.0,
                "train": {"loss_total": 0.30},
                "val": {"loss_total": 0.25},
                "lr": 1e-4,
                "elapsed_train_seconds": 1800.0,
                "cumulative_flops": 0.0,
            },
            {
                "epoch": 3,
                "total_epochs": 4,
                "timestamp": 300.0,
                "train": {"loss_total": float("nan")},
                "val": {"loss_total": float("nan")},
                "lr": 5e-5,
                "elapsed_train_seconds": 2700.0,
                "cumulative_flops": 0.0,
            },
            {
                "epoch": 4,
                "total_epochs": 4,
                "timestamp": 400.0,
                "train": {"loss_total": 0.20},
                "val": {"loss_total": 0.18},
                "lr": 2.5e-5,
                "elapsed_train_seconds": 3600.0,
                "cumulative_flops": 0.0,
            },
        ]
        with open(metrics_file, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        # Save latest.pt carrying safeguard rollback history
        latest_payload = {
            "epoch": 4,
            "model_state_dict": {},
            "early_stopped": False,
            "stop_reason": None,
            "safeguard_state_dict": {
                "rollback_count": 1,
                "rollback_history": [
                    {
                        "rollback_index": 1,
                        "epoch": 3,
                        "restored_epoch": 2,
                        "restore_source": "best",
                        "old_lr": 1e-4,
                        "new_lr": 5e-5,
                        "reason": "Mid-epoch numerical divergence: batch loss is nan.",
                    }
                ],
            },
        }
        torch.save(latest_payload, ckpt_dir / "latest.pt")

        analyzer = TrainingTelemetryAnalyzer()
        out_dir = temp_dir / "analysis_out"
        result = analyzer.analyze_and_export(
            metrics_file=metrics_file,
            output_dir=out_dir,
            checkpoint_dir=ckpt_dir,
            flops_per_step=1.0e12,
            steps_per_epoch=562,
        )

        kpis = result["training_kpis"]
        assert kpis["best_epoch"] == 4
        assert kpis["best_val_loss"] == pytest.approx(0.18, abs=1e-6)
        assert kpis["nan_epoch_count"] == 1
        assert kpis["total_train_hours"] == pytest.approx(1.0, abs=1e-6)
        assert kpis["flops_reconstructed"] is True
        assert kpis["total_cumulative_flops"] == pytest.approx(4 * 562 * 1.0e12, rel=1e-6)
        assert kpis["rollback_count"] == 1
        assert len(kpis["rollback_history"]) == 1

        artifacts = result["artifacts"]
        assert (out_dir / "training_compute_curves.png").exists()
        assert (out_dir / "rollback_audit.json").exists()
        assert "training_compute_curves_plot" in artifacts

        csv_header = (out_dir / "training_history.csv").read_text(encoding="utf-8").splitlines()[0]
        assert "elapsed_train_seconds" in csv_header
        assert "elapsed_train_hours" in csv_header
        assert "cumulative_flops" in csv_header
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_hardware_profiler_trajectory_speedup_and_reserved_vram() -> None:
    """Verify HardwareProfiler computes single-instant and full-trajectory speedups."""
    profiler = HardwareProfiler(warmup_runs=1, timing_runs=2, trajectory_steps=20)
    model = nn.Linear(8, 4)
    res = profiler.profile_inference(
        model=model,
        sample_batch={"inputs": torch.randn(2, 8)},
        device=torch.device("cpu"),
        fem_reference_time_s=120.0,
    )

    assert res["trajectory_steps"] == 20.0
    assert res["peak_vram_reserved_mb"] == 0.0
    assert res["inference_latency_ms_per_trajectory"] == pytest.approx(
        res["inference_latency_ms_per_sample"] * 20.0,
        rel=1e-6,
    )
    assert res["surrogate_speedup_vs_fem_trajectory"] == pytest.approx(
        res["surrogate_speedup_vs_fem"] / 20.0,
        rel=1e-5,
    )


def test_evaluation_engine_loads_checkpoint_with_non_tensor_metadata() -> None:
    """Verify EvaluationEngine loads checkpoints storing Path/safeguard metadata cleanly."""

    class DummyGridSurrogate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.zeros(1))

        def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            target = batch["targets"]["displacements"]
            return {"displacements": torch.zeros_like(target) + self.scale}

    temp_dir = Path(tempfile.mkdtemp(prefix="test_eval_ckpt_load_"))
    try:
        model = DummyGridSurrogate()
        ckpt_path = temp_dir / "best_model.pt"
        torch.save(
            {
                "epoch": 5,
                "model_state_dict": model.state_dict(),
                "stop_reason": "WallClockKillSwitch exhausted",
                "checkpoint_dir": temp_dir,
                "safeguard_state_dict": {"rollback_count": 0, "rollback_history": []},
            },
            ckpt_path,
        )

        stats_file = temp_dir / "statistical_data.json"
        stats_file.write_text(
            json.dumps({"displacements": {"per_channel": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}}}),
            encoding="utf-8",
        )

        dataset = MockEvalPlasticityDataset(num_samples=2)
        loader = StandardBatchLoader(test_samples=dataset, batch_size=2)
        engine = EvaluationEngine(
            runner=BatchedInferenceRunner(),
            denormalizer=StatisticalDenormalizer(),
            metrics_calc=PlasticityMetricsCalculator(),
            validator=DiePenetrationValidator(),
            profiler=HardwareProfiler(warmup_runs=1, timing_runs=1, trajectory_steps=20),
            exporter=CompositeReportExporter(),
        )

        summary = engine.evaluate(
            model=model,
            checkpoint_path=ckpt_path,
            batch_loader=loader,
            stats_path=stats_file,
            output_dir=temp_dir / "out",
            device=torch.device("cpu"),
            eval_cost_metric="updet",
        )

        assert summary["eval_cost_metric"] == "updet"
        assert "updet_channel_rel_l2" in summary["physical_metrics"]
        assert "smart_combined_rel_l2" in summary["physical_metrics"]
        assert "plt_per_sample_rel_l2" in summary["physical_metrics"]
        assert engine.last_evaluation_arrays is not None

        md_text = (temp_dir / "out" / "evaluation_summary.md").read_text(encoding="utf-8")
        assert "Cross-Paper Test Cost Function Breakdown" in md_text
        assert "uPDEt Native Channel-Avg Rel-L2" in md_text
        assert "Full 20-Step Trajectory vs. FEM" in md_text
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_profile_flops_parametros_parser() -> None:
    """Verify scripts/profile_flops.py parses PLT/uPDEt/SMART parametros.txt fields."""
    from scripts.profile_flops import parse_parametros_txt

    temp_dir = Path(tempfile.mkdtemp(prefix="test_param_parser_"))
    try:
        param_file = temp_dir / "parametros.txt"
        param_file.write_text(
            "\n".join(
                [
                    "================================================================================",
                    "UPDET-KNN SURROGATE MODEL - TEMPORAL TRAINING CONFIGURATION AUDIT",
                    "  batch_size:                   16",
                    "  gradient_accumulation_steps:  2",
                    "  dim:                          [192, 384]",
                    "  strides:                      [4]",
                    "  attention_backend:            auto (resolved: sdpa)",
                    "  train_query_points:           None",
                    "  rotate:                       True",
                    "  dropout:                      0.0",
                ]
            ),
            encoding="utf-8",
        )
        parsed = parse_parametros_txt(param_file)
        assert parsed["batch_size"] == 16
        assert parsed["gradient_accumulation_steps"] == 2
        assert parsed["dim"] == [192, 384]
        assert parsed["strides"] == [4]
        assert parsed["attention_backend"] == "sdpa"
        assert parsed["train_query_points"] is None
        assert parsed["rotate"] is True
        assert parsed["dropout"] == 0.0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_plt_trajectory_4channel_rel_l2_matches_official_plt_metric() -> None:
    """Verify compute_plt_trajectory_4channel_relative_l2 matches PLT Figure 3 exactly."""
    import importlib.util

    plt_metrics_path = (
        Path(__file__).resolve().parents[1]
        / "external"
        / "PLT"
        / "experiments"
        / "structured_common"
        / "metrics.py"
    )
    spec = importlib.util.spec_from_file_location("plt_official_metrics", plt_metrics_path)
    assert spec is not None and spec.loader is not None
    plt_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plt_mod)
    per_sample_relative_l2 = plt_mod.per_sample_relative_l2

    rng = np.random.default_rng(12345)
    n_traj, n_steps, nx, ny = 4, 5, 11, 7
    total_samples = n_traj * n_steps

    coords_init = rng.uniform(-50.0, 15.0, size=(n_traj, 1, nx, ny, 2))
    coords_init = np.broadcast_to(coords_init, (n_traj, n_steps, nx, ny, 2)).copy()
    true_u = rng.normal(0.0, 2.5, size=(n_traj, n_steps, nx, ny, 2))
    # Force t=0 frames to exact zero displacement (must still be included in trajectory norm)
    true_u[:, 0, :, :, :] = 0.0
    pred_u = true_u + rng.normal(0.0, 0.05, size=true_u.shape)

    y_true_4ch = np.concatenate([coords_init + true_u, true_u], axis=-1)
    y_pred_4ch = np.concatenate([coords_init + pred_u, pred_u], axis=-1)

    # Reference official PLT computation over (N_traj, nx*ny, T, 4)
    y_true_ref = torch.from_numpy(
        y_true_4ch.reshape(n_traj, n_steps, nx * ny, 4).transpose(0, 2, 1, 3)
    )
    y_pred_ref = torch.from_numpy(
        y_pred_4ch.reshape(n_traj, n_steps, nx * ny, 4).transpose(0, 2, 1, 3)
    )
    expected = float(per_sample_relative_l2(y_pred_ref, y_true_ref).mean().item())

    # Interleave trajectories to ensure grouping by simulation_idx is order-independent
    sim_ids = np.repeat(np.arange(907, 907 + n_traj), n_steps)
    perm = rng.permutation(total_samples)
    calc = PlasticityMetricsCalculator(eps=1e-8)
    actual = calc.compute_plt_trajectory_4channel_relative_l2(
        pred_u=pred_u.reshape(total_samples, nx, ny, 2)[perm],
        true_u=true_u.reshape(total_samples, nx, ny, 2)[perm],
        initial_mesh=coords_init.reshape(total_samples, nx, ny, 2)[perm],
        simulation_idx=sim_ids[perm],
    )
    assert actual == pytest.approx(expected, rel=1e-7, abs=1e-12)



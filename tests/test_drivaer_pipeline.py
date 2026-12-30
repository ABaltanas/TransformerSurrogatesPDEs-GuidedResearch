"""Unit and integration tests for the 3D DrivAerML Track-2 benchmark pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.drivaer import (
    DRIVAER_CONST_REF_AREA,
    DRIVAER_Q_KIN,
    build_plt_hybrid_support_and_cache,
    compute_isotropic_box_params,
    integrate_aerodynamic_coefficients,
    normalize_coords_isotropic,
    plt_graph_cache_key,
    save_json,
    stratified_cd_split,
)
from src.training import (
    DrivAerPointSetBatchLoader,
    DrivAerPoolDataset,
    DrivAerSurfVolBatchLoader,
    OptimizerFactory,
    PLTModelWrapper,
    PLTPerSampleRelL2LossEngine,
    SMARTCombinedRelL2LossEngine,
    SMARTModelWrapper,
    TorchCheckpointHandler,
    TrainingEngine,
    UPDEtChannelRelL2LossEngine,
    UPDEtModelWrapper,
)
from src.training.loggers import JsonMetricsLogger


def _make_synthetic_drivaer_dir(tmp_path: Path, n_cars: int = 6) -> Path:
    """Create a tiny synthetic preprocessed DrivAerML directory on disk."""
    data_dir = tmp_path / "ds_drivaer_synth"
    pools_dir = data_dir / "pools"
    cache_dir = data_dir / "plt_cache"
    pools_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    origin = np.array([-2.1, -1.6, -0.4], dtype=np.float32)
    scale = 10.5

    splits = {
        "train": [1, 2, 3, 4],
        "val": [5],
        "test": [6],
    }
    forces = {
        str(rid): {"cd": 0.22 + 0.02 * rid, "cl": -0.05 + 0.01 * rid}
        for rid in range(1, n_cars + 1)
    }
    save_json(
        data_dir / "split_manifest.json",
        {"dataset": "synth", "raw_dir": str(tmp_path), "splits": splits, "forces": forces},
    )
    save_json(
        data_dir / "statistical_data.json",
        {
            "dataset": "synth",
            "raw_dir": str(tmp_path),
            "coord_origin": origin.tolist(),
            "coord_scale": scale,
            "surface_mean": [0.0, 0.0, 0.0, 0.0],
            "surface_std": [1.0, 1.0, 1.0, 1.0],
            "volume_mean": [0.0, 0.0, 0.0, 0.0],
            "volume_std": [1.0, 1.0, 1.0, 1.0],
            "param_mean": [0.0] * 16,
            "param_std": [1.0] * 16,
        },
    )

    for rid in range(1, n_cars + 1):
        s_coords = rng.uniform([-0.9, -1.0, -0.3], [3.6, 1.0, 1.0], size=(256, 3)).astype(np.float32)
        s_fields = rng.normal(0.0, 1.0, size=(256, 4)).astype(np.float32)
        s_areas = rng.uniform(1e-5, 1e-4, size=(256,)).astype(np.float32)
        s_normals = rng.normal(0.0, 1.0, size=(256, 3)).astype(np.float32)
        v_coords = rng.uniform([-2.0, -1.5, -0.3], [8.0, 1.5, 2.0], size=(256, 3)).astype(np.float32)
        v_fields = rng.normal(0.0, 1.0, size=(256, 4)).astype(np.float32)
        params = rng.normal(0.0, 1.0, size=(16,)).astype(np.float32)

        np.savez(
            pools_dir / f"run_{rid}.npz",
            run_id=np.int32(rid),
            surf_coords=s_coords,
            surf_fields=s_fields,
            surf_areas=s_areas,
            surf_normals=s_normals,
            vol_coords=v_coords,
            vol_fields=v_fields,
            params=params,
        )

        s_norm = normalize_coords_isotropic(s_coords, origin, scale)
        v_norm = normalize_coords_isotropic(v_coords, origin, scale)
        plt_payload = build_plt_hybrid_support_and_cache(
            surf_coords_norm=s_norm,
            surf_areas=s_areas,
            vol_coords_norm=v_norm,
            n_surf_support=128,
            n_vol_support=128,
            n_surf_centers=32,
            n_vol_centers=32,
            graph_specs=((0.25, 8),),
            seed=42 + rid,
        )
        np.savez(cache_dir / f"run_{rid}.npz", **plt_payload)

    return data_dir


def test_stratified_cd_split_exact_disjoint_counts() -> None:
    """Stratified split produces exact disjoint counts across all 484 runs."""
    run_ids = list(range(1, 485))
    force_map = {rid: {"cd": 0.20 + 0.15 * (rid / 484.0)} for rid in run_ids}
    splits = stratified_cd_split(
        run_ids=run_ids,
        force_map=force_map,
        n_train=384,
        n_val=40,
        n_test=60,
        n_bins=10,
        seed=42,
    )
    assert len(splits["train"]) == 384
    assert len(splits["val"]) == 40
    assert len(splits["test"]) == 60
    assert len(set(splits["train"]) | set(splits["val"]) | set(splits["test"])) == 484


def test_isotropic_normalization_and_force_integration() -> None:
    """Verify aspect-ratio-preserving [0,1]^3 scaling and exact Cd/Cl sign convention."""
    origin, scale = compute_isotropic_box_params(
        np.array([-2.0, -1.5, -0.3]), np.array([8.0, 1.5, 2.0]), margin_ratio=0.01
    )
    pts = np.array([[-2.0, -1.5, -0.3], [8.0, 1.5, 2.0]], dtype=np.float32)
    normed = normalize_coords_isotropic(pts, origin, scale)
    assert normed.min() >= 0.0 and normed.max() <= 1.0
    # Isotropic scaling preserves delta_x / delta_y == 10.0 / 3.0
    dx, dy = normed[1, 0] - normed[0, 0], normed[1, 1] - normed[0, 1]
    assert np.isclose(dx / dy, 10.0 / 3.0, rtol=1e-5)

    # Constant pressure p = 100 along +x normal and tau_x = -20 -> fx = (100 - (-20)) * A
    surf_fields = np.array([[100.0, -20.0, 0.0, -5.0]], dtype=np.float32)
    areas = np.array([2.0], dtype=np.float32)
    normals = np.array([[1.0, 0.0, 0.5]], dtype=np.float32)
    cd, cl = integrate_aerodynamic_coefficients(surf_fields, areas, normals)
    expected_cd = ((100.0 * 1.0 - (-20.0)) * 2.0) / (DRIVAER_Q_KIN * DRIVAER_CONST_REF_AREA)
    expected_cl = ((100.0 * 0.5 - (-5.0)) * 2.0) / (DRIVAER_Q_KIN * DRIVAER_CONST_REF_AREA)
    assert np.isclose(cd, expected_cd, rtol=1e-6)
    assert np.isclose(cl, expected_cl, rtol=1e-6)


def test_deterministic_validation_subsampling(tmp_path: Path) -> None:
    """Validation batches are bit-identical across epochs for both loaders."""
    data_dir = _make_synthetic_drivaer_dir(tmp_path)
    with open(data_dir / "statistical_data.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    # SurfVol deterministic val check
    val_ds = DrivAerPoolDataset(data_dir, "val", load_plt_cache=False)
    sv_loader = DrivAerSurfVolBatchLoader(
        stats=stats,
        val_samples=val_ds,
        batch_size=1,
        geo_points_per_field=128,
        val_surf_query_points=32,
        val_vol_query_points=32,
        cond_dim=16,
        val_sampling_seed=42,
    )
    b1 = next(iter(sv_loader.get_val_loader()))
    b2 = next(iter(sv_loader.get_val_loader()))
    assert torch.equal(b1.geo, b2.geo)
    assert torch.equal(b1.surf_query_pos, b2.surf_query_pos)
    assert torch.equal(b1.vol_query_pos, b2.vol_query_pos)

    # PointSet deterministic val check
    val_plt_ds = DrivAerPoolDataset(
        data_dir, "val", load_plt_cache=True, plt_radius=0.25, plt_max_neighbors=8
    )
    plt_loader = DrivAerPointSetBatchLoader(
        stats=stats,
        val_samples=val_plt_ds,
        batch_size=1,
        val_surf_query_points=32,
        val_vol_query_points=32,
        cond_dim=16,
        val_sampling_seed=42,
    )
    p1 = next(iter(plt_loader.get_val_loader()))
    p2 = next(iter(plt_loader.get_val_loader()))
    assert torch.equal(p1.query_coords, p2.query_coords)
    assert torch.equal(p1.targets["displacements"], p2.targets["displacements"])


def test_training_engine_cpu_smoke_all_three_families(tmp_path: Path) -> None:
    """Run 1-epoch CPU TrainingEngine with grad_accum=2 and native losses for PLT, uPDEt, SMART."""
    data_dir = _make_synthetic_drivaer_dir(tmp_path)
    with open(data_dir / "statistical_data.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    device = torch.device("cpu")

    # 1. PLT
    plt_train_ds = DrivAerPoolDataset(
        data_dir, "train", load_plt_cache=True, plt_radius=0.25, plt_max_neighbors=8
    )
    plt_val_ds = DrivAerPoolDataset(
        data_dir, "val", load_plt_cache=True, plt_radius=0.25, plt_max_neighbors=8
    )
    plt_loader = DrivAerPointSetBatchLoader(
        stats=stats,
        train_samples=plt_train_ds,
        val_samples=plt_val_ds,
        batch_size=1,
        train_surf_query_points=32,
        train_vol_query_points=32,
        val_surf_query_points=32,
        val_vol_query_points=32,
        cond_dim=16,
        drop_last=True,
    )
    plt_w = PLTModelWrapper(
        {
            "spatial_dim": 3,
            "source_channels": 1,
            "out_channels": 8,
            "cond_dim": 16,
            "hidden_channels": 32,
            "source_layers": 1,
            "layers": 1,
            "heads": 4,
            "qk_channels": 16,
            "radius": 0.25,
            "decoder_radius": 0.35,
            "max_neighbors": 8,
            "global_tokens": 4,
            "global_every": 1,
            "mlp_ratio": 2.0,
            "attention_backend": "csr",
            "source_execution": "active_compact",
            "checkpoint_source_blocks": True,
            "checkpoint_decoder": True,
            "condition_embedding_dim": 32,
            "condition_fourier_frequencies": 8,
            "condition_max_frequency": 16.0,
            "device": "cpu",
        }
    )
    plt_opt = OptimizerFactory.create(
        "lion",
        plt_w.get_torch_module().parameters(),
        lr=1e-4,
        scheduler_type="warmup_cosine",
        epochs=2,
    )
    plt_engine = TrainingEngine(
        model_wrapper=plt_w,
        batch_loader=plt_loader,
        loss_engine=PLTPerSampleRelL2LossEngine(),
        optimizer=plt_opt,
        checkpointer=TorchCheckpointHandler(tmp_path / "ckpt_plt"),
        logger=JsonMetricsLogger(tmp_path / "ckpt_plt" / "metrics.jsonl"),
        gradient_accumulation_steps=2,
    )
    plt_res = plt_engine.train(epochs=1, device=device)
    assert np.isfinite(plt_res["best_val_loss"])

    # 2. uPDEt-KNN & 3. SMART sharing SurfVol loader
    sv_train_ds = DrivAerPoolDataset(data_dir, "train", load_plt_cache=False)
    sv_val_ds = DrivAerPoolDataset(data_dir, "val", load_plt_cache=False)
    sv_loader = DrivAerSurfVolBatchLoader(
        stats=stats,
        train_samples=sv_train_ds,
        val_samples=sv_val_ds,
        batch_size=1,
        geo_points_per_field=128,
        train_surf_query_points=32,
        train_vol_query_points=32,
        val_surf_query_points=32,
        val_vol_query_points=32,
        cond_dim=16,
        drop_last=True,
    )

    updet_w = UPDEtModelWrapper(
        {
            "spatial_dim": 3,
            "in_channels": 0,
            "out_channels": 4,
            "surface_channels": 4,
            "volume_channels": 4,
            "cond_dim": 16,
            "dim": [24, 24],
            "num_layers": [1, 1],
            "num_heads": [4, 4],
            "ball_size": [16, 32],
            "strides": [4],
            "query_percentage": [0.5, 1.0],
            "unpool_knn_k": 4,
            "rotate": True,
            "precision": "fp32",
            "attention_backend": "sdpa",
            "use_checkpointing": True,
            "device": "cpu",
        }
    )
    updet_opt = OptimizerFactory.create(
        "lion",
        updet_w.get_torch_module().parameters(),
        lr=1e-4,
        scheduler_type="warmup_cosine",
        epochs=2,
    )
    updet_engine = TrainingEngine(
        model_wrapper=updet_w,
        batch_loader=sv_loader,
        loss_engine=UPDEtChannelRelL2LossEngine(),
        optimizer=updet_opt,
        checkpointer=TorchCheckpointHandler(tmp_path / "ckpt_updet"),
        logger=JsonMetricsLogger(tmp_path / "ckpt_updet" / "metrics.jsonl"),
        gradient_accumulation_steps=2,
    )
    updet_res = updet_engine.train(epochs=1, device=device)
    assert np.isfinite(updet_res["best_val_loss"])

    smart_w = SMARTModelWrapper(
        {
            "spatial_dim": 3,
            "surface_channels": 4,
            "volume_channels": 4,
            "parameter_channels": 16,
            "latent_dim": 32,
            "latent_geometry_points": 16,
            "subsampled_geometry_points": 64,
            "num_encoder_decoder_blocks": 1,
            "num_heads": 4,
            "pos_scale_factor": 1000.0,
            "dropout": 0.0,
        }
    )
    smart_opt = OptimizerFactory.create(
        "lion",
        smart_w.get_torch_module().parameters(),
        lr=1e-4,
        scheduler_type="warmup_cosine",
        epochs=2,
    )
    smart_engine = TrainingEngine(
        model_wrapper=smart_w,
        batch_loader=sv_loader,
        loss_engine=SMARTCombinedRelL2LossEngine(),
        optimizer=smart_opt,
        checkpointer=TorchCheckpointHandler(tmp_path / "ckpt_smart"),
        logger=JsonMetricsLogger(tmp_path / "ckpt_smart" / "metrics.jsonl"),
        gradient_accumulation_steps=2,
    )
    smart_res = smart_engine.train(epochs=1, device=device)
    assert np.isfinite(smart_res["best_val_loss"])


@pytest.mark.parametrize(
    ("runner", "config"),
    [
        (
            "scripts/training/runners/plt/run_parametric_study_drivaer.py",
            "scripts/training/runners/plt/config/sweep_drivaer_15M.yaml",
        ),
        (
            "scripts/training/runners/updet/run_parametric_study_drivaer.py",
            "scripts/training/runners/updet/config/sweep_drivaer_15M.yaml",
        ),
        (
            "scripts/training/runners/smart/run_parametric_study_drivaer.py",
            "scripts/training/runners/smart/config/sweep_drivaer_15M.yaml",
        ),
    ],
)
def test_parametric_runners_dry_run(runner: str, config: str) -> None:
    """All three 15M DrivAerML Track-2 YAML configs validate cleanly via --dry_run."""
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / runner), "--config", str(PROJECT_ROOT / config), "--dry_run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "[DRY RUN]" in proc.stdout

    # Also verify that the generated train_*_drivaer.py CLI flags parse cleanly
    import importlib.util

    runner_path = PROJECT_ROOT / runner
    spec = importlib.util.spec_from_file_location("drivaer_runner_mod", runner_path)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)

    _exp, combos, static_params = runner_mod.load_sweep_config(PROJECT_ROOT / config)
    train_script = runner_path.parent / (
        "train_" + runner_path.parent.name + "_drivaer.py"
    )
    t_spec = importlib.util.spec_from_file_location("drivaer_train_mod", train_script)
    assert t_spec is not None and t_spec.loader is not None
    train_mod = importlib.util.module_from_spec(t_spec)
    t_spec.loader.exec_module(train_mod)

    for idx, combo in enumerate(combos):
        run_cfg = {**static_params, **combo}
        cmd = runner_mod.build_train_cmd(
            run_cfg,
            Path("data/processed/ds_drivaer_aero"),
            Path(f"models/test_{idx}"),
            Path("results/test"),
            "cpu",
        )
        old_argv = sys.argv
        try:
            sys.argv = [str(train_script), *cmd[2:]]
            parsed = train_mod.parse_args()
            assert parsed.batch_size == 1
            assert parsed.gradient_accumulation_steps == 4
            assert parsed.drop_last is True
        finally:
            sys.argv = old_argv

"""Unit tests for the sequential parametric study runner."""

import csv
import json
from pathlib import Path
import tempfile
import pytest

from scripts.training.runners.smart.run_parametric_study_temporal import (
    format_value_for_slug,
    generate_run_slug,
    generate_study_summary,
    identify_swept_parameters,
    write_parametros_txt,
)


def test_format_value_for_slug() -> None:
    """Test formatting numbers and values into filesystem-safe slugs."""
    assert format_value_for_slug(128) == "128"
    assert format_value_for_slug(0.0) == "0.0"
    assert format_value_for_slug(1e-4) == "1e-4"
    assert format_value_for_slug(1.5e-4) == "1.5e-4"
    assert format_value_for_slug(True) == "True"
    assert format_value_for_slug("cosine") == "cosine"


def test_identify_swept_parameters() -> None:
    """Test separating swept parameters from fixed ones."""
    config = {
        "epochs": 30,
        "latent_dim": [128, 256],
        "num_blocks": (4, 6, 8),
        "lr": [1e-4],  # Single-element list should be treated as fixed
        "dropout": 0.0,
    }
    swept_keys, swept_params, fixed_params = identify_swept_parameters(config)

    assert swept_keys == ["latent_dim", "num_blocks"]
    assert swept_params == {
        "latent_dim": [128, 256],
        "num_blocks": [4, 6, 8],
    }
    assert fixed_params == {
        "epochs": 30,
        "lr": 1e-4,
        "dropout": 0.0,
    }


def test_generate_run_slug() -> None:
    """Test generating dynamic folder slugs based exclusively on swept parameters."""
    swept_keys = ["latent_dim", "num_blocks"]
    run_config = {
        "latent_dim": 256,
        "num_blocks": 6,
        "epochs": 30,
        "lr": 1e-4,
    }
    slug = generate_run_slug(swept_keys, run_config)
    assert slug == "latent_dim_256_num_blocks_6"

    # Single run fallback when no parameters are swept
    assert generate_run_slug([], run_config) == "single_run"


def test_write_parametros_txt() -> None:
    """Test generation of parametros.txt audit file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "models" / "experiment1" / "latent_dim_128" / "parametros.txt"
        run_config = {
            "spatial_dim": 2,
            "surface_channels": 2,
            "volume_channels": 2,
            "parameter_channels": 1,
            "latent_dim": 128,
            "latent_geo_points": 64,
            "subsampled_points": 101,
            "num_blocks": 6,
            "num_heads": 8,
            "pos_scale_factor": 1000.0,
            "dropout": 0.0,
            "epochs": 30,
            "batch_size": 64,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "scheduler": "cosine",
            "max_grad_norm": 1.0,
            "use_amp": True,
            "device": "cpu",
            "seed": 42,
            "data_dir": "data/processed/ds_plasticity_temporal",
            "models_dir": str(tmp_path.parent),
            "results_dir": "results/TrainingAnalysis",
        }
        swept_keys = ["latent_dim"]

        write_parametros_txt(
            file_path=tmp_path,
            run_config=run_config,
            swept_keys=swept_keys,
            experiment_name="experiment1",
            run_slug="latent_dim_128",
            run_index=1,
            total_runs=2,
            results_summary={
                "status": "SUCCESS",
                "best_val_loss": 0.0598,
                "best_epoch": 28,
                "final_train_loss": 0.0543,
                "duration_seconds": 120.5,
            },
        )

        assert tmp_path.exists()
        content = tmp_path.read_text(encoding="utf-8")
        assert "Experiment Group:      experiment1" in content
        assert "Run Identifier:        latent_dim_128 (Run 1 of 2)" in content
        assert "* latent_dim: 128" in content
        assert "latent_dim:                   128" in content
        assert "Best Validation Loss:         5.980000e-02" in content
        assert "Best Checkpoint Epoch:        28 / 30" in content


def test_generate_study_summary() -> None:
    """Test multi-run leaderboard generation (Markdown and CSV)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir = Path(tmpdir) / "models" / "experiment1"
        exp_dir.mkdir(parents=True)

        results = [
            {
                "run_slug": "latent_dim_128_num_blocks_4",
                "status": "SUCCESS",
                "latent_dim": 128,
                "num_blocks": 4,
                "best_val_loss": 0.0725,
                "best_epoch": 25,
                "final_train_loss": 0.0680,
                "duration_seconds": 95.0,
            },
            {
                "run_slug": "latent_dim_256_num_blocks_6",
                "status": "SUCCESS",
                "latent_dim": 256,
                "num_blocks": 6,
                "best_val_loss": 0.0489,
                "best_epoch": 29,
                "final_train_loss": 0.0410,
                "duration_seconds": 150.0,
            },
        ]
        swept_keys = ["latent_dim", "num_blocks"]

        generate_study_summary(
            experiment_dir=exp_dir,
            experiment_name="experiment1",
            all_results=results,
            swept_keys=swept_keys,
        )

        md_path = exp_dir / "parametric_study_summary.md"
        csv_path = exp_dir / "parametric_study_summary.csv"
        assert md_path.exists()
        assert csv_path.exists()

        md_text = md_path.read_text(encoding="utf-8")
        assert "Parametric Study Leaderboard: `experiment1`" in md_text
        # Best model (latent_dim=256) should be ranked 1
        lines = [line for line in md_text.splitlines() if line.startswith("| 1 |")]
        assert len(lines) == 1
        assert "latent_dim_256_num_blocks_6" in lines[0]

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            assert len(reader) == 2
            assert reader[0]["rank"] == "1"
            assert reader[0]["run_identifier"] == "latent_dim_256_num_blocks_6"
            assert float(reader[0]["best_val_loss"]) == pytest.approx(0.0489)


# ==============================================================================
# UPDET-KNN PARAMETRIC STUDY RUNNER TESTS
# ==============================================================================


def test_updet_format_value_and_slug() -> None:
    """Test slug formatting for both scalars and uPDEt hierarchy lists."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        format_value_for_slug as updet_format,
        generate_run_slug as updet_slug,
    )

    assert updet_format([64, 128]) == "64-128"
    assert updet_format([2, 2, 2]) == "2-2-2"
    assert updet_format(1e-4) == "1e-4"
    assert updet_format(True) == "True"

    slug = updet_slug(
        ["dim", "num_layers", "lr"],
        {"dim": [64, 128], "num_layers": [2, 2], "lr": 1e-4},
    )
    assert slug == "dim_64-128_num_layers_2-2_lr_1e-4"
    assert updet_slug([], {"dim": [64, 128]}) == "single_run"


def test_updet_identify_swept_parameters_with_hierarchy_lists() -> None:
    """Flat hierarchy lists stay fixed; nested lists and scalar lists trigger sweeps."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        identify_swept_parameters as updet_identify,
    )

    config = {
        "dim": [[64, 128], [128, 256]],   # Nested list -> swept
        "num_layers": [2, 2],             # Flat list -> fixed hierarchy
        "num_heads": [[4, 8]],            # Single-candidate nested list -> fixed
        "strides": [4],                   # Flat list -> fixed
        "lr": [1e-4, 5e-5],               # Scalar list -> swept
        "epochs": 50,                     # Scalar -> fixed
    }
    swept_keys, swept_params, fixed_params = updet_identify(config)

    assert swept_keys == ["dim", "lr"]
    assert swept_params == {
        "dim": [[64, 128], [128, 256]],
        "lr": [1e-4, 5e-5],
    }
    assert fixed_params == {
        "num_layers": [2, 2],
        "num_heads": [4, 8],
        "strides": [4],
        "epochs": 50,
    }


def test_updet_validate_run_config() -> None:
    """Validate hierarchy alignment, head divisibility, and stride length checks."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        validate_updet_run_config,
    )

    valid_2lvl = {
        "dim": [64, 128],
        "num_layers": [2, 2],
        "num_heads": [4, 8],
        "ball_size": [32, 32],
        "strides": [4],
        "unpool_knn_k": 4,
    }
    validate_updet_run_config(valid_2lvl)

    valid_1lvl = {
        "dim": [64],
        "num_layers": [2],
        "num_heads": [4],
        "ball_size": [32],
        "strides": None,
        "unpool_knn_k": 4,
    }
    validate_updet_run_config(valid_1lvl)

    # Mismatched num_layers length
    with pytest.raises(ValueError, match="hierarchy length mismatch"):
        validate_updet_run_config({**valid_2lvl, "num_layers": [2, 2, 2]})

    # Non-divisible dim / num_heads
    with pytest.raises(ValueError, match="divisible"):
        validate_updet_run_config({**valid_2lvl, "num_heads": [3, 8]})

    # Wrong strides length for 2-level hierarchy
    with pytest.raises(ValueError, match="requires len\\(strides\\)=1"):
        validate_updet_run_config({**valid_2lvl, "strides": [4, 4]})


def test_updet_build_train_command() -> None:
    """Verify multi-value hierarchy CLI flags, boolean flags, and auto-resume."""
    from scripts.training.runners.updet.run_parametric_study_temporal import build_train_command

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "models" / "uPDEt" / "exp1" / "dim_64-128"
        models_dir.mkdir(parents=True)
        (models_dir / "latest.pt").write_bytes(b"ckpt")

        cfg = {
            "data_dir": Path("data/processed/ds_plasticity_temporal"),
            "models_dir": models_dir,
            "results_dir": Path("results/TrainingAnalysis"),
            "epochs": 40,
            "batch_size": 32,
            "optimizer": "lion",
            "lr": 1e-4,
            "min_lr": 1e-6,
            "weight_decay": 1e-4,
            "scheduler": "warmup_cosine",
            "early_stopping_patience": 10,
            "max_grad_norm": 1.0,
            "cond_dim": 1,
            "dim": [64, 128],
            "num_layers": [2, 3],
            "num_heads": [4, 8],
            "ball_size": [32, 32],
            "strides": [4],
            "unpool_knn_k": 4,
            "rotate": False,
            "dropout": 0.05,
            "mlp_ratio": 2.0,
            "activation": "gelu",
            "precision": "bf16",
            "pad_2d_to_3d": True,
            "use_checkpointing": True,
            "device": "cuda",
            "seed": 42,
        }

        cmd = build_train_command(cfg, python_executable="python")
        assert cmd[1].endswith("scripts/training/runners/updet/train_updet_temporal.py")
        dim_idx = cmd.index("--dim")
        assert cmd[dim_idx + 1 : dim_idx + 3] == ["64", "128"]
        strides_idx = cmd.index("--strides")
        assert cmd[strides_idx + 1] == "4"
        assert "--no_rotate" in cmd
        assert "--pad_2d_to_3d" in cmd
        assert "--use_checkpointing" in cmd
        assert "--early-stopping-patience" in cmd
        assert "--resume" in cmd


def test_updet_generate_study_summary_with_list_params() -> None:
    """Verify CSV and Markdown leaderboards handle list-valued swept parameters cleanly."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        generate_study_summary as updet_summary,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        exp_dir = Path(tmpdir) / "models" / "uPDEt" / "updet_exp1"
        results = [
            {
                "run_slug": "dim_64-128_num_layers_2-2",
                "status": "SUCCESS",
                "dim": [64, 128],
                "num_layers": [2, 2],
                "best_val_loss": 0.0612,
                "best_epoch": 30,
                "final_train_loss": 0.0550,
                "duration_seconds": 180.0,
            },
            {
                "run_slug": "dim_128-256_num_layers_3-3",
                "status": "SUCCESS",
                "dim": [128, 256],
                "num_layers": [3, 3],
                "best_val_loss": 0.0421,
                "best_epoch": 29,
                "final_train_loss": 0.0390,
                "duration_seconds": 310.5,
            },
        ]
        updet_summary(
            experiment_dir=exp_dir,
            experiment_name="updet_exp1",
            all_results=results,
            swept_keys=["dim", "num_layers"],
        )

        csv_path = exp_dir / "parametric_study_summary.csv"
        md_path = exp_dir / "parametric_study_summary.md"
        assert csv_path.exists() and md_path.exists()

        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]["rank"] == "1"
        assert rows[0]["dim"] == "128-256"
        assert rows[0]["num_layers"] == "3-3"
        assert float(rows[0]["best_val_loss"]) == pytest.approx(0.0421)


def test_stopping_criteria_mutual_exclusion_validation() -> None:
    """Verify both uPDEt and SMART parametric runners reject simultaneous stopping switches."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        validate_updet_run_config,
    )
    from scripts.training.runners.smart.run_parametric_study_temporal import (
        validate_smart_run_config,
    )

    valid_updet = {
        "dim": [64, 128],
        "num_layers": [2, 2],
        "num_heads": [4, 8],
        "ball_size": [32, 32],
        "strides": [4],
        "unpool_knn_k": 4,
        "early_stopping_patience": None,
        "convergence_window": 12,
        "convergence_min_rate": 0.002,
        "convergence_patience": 3,
        "stopping_min_epochs": 10,
    }
    validate_updet_run_config(valid_updet)
    validate_smart_run_config(
        {
            "early_stopping_patience": None,
            "convergence_window": 12,
            "convergence_min_rate": 0.002,
            "convergence_patience": 3,
            "stopping_min_epochs": 10,
        }
    )

    # Setting both triggers mutual exclusion ValueError
    with pytest.raises(ValueError, match="Mutually exclusive stopping criteria"):
        validate_updet_run_config({**valid_updet, "early_stopping_patience": 10})
    with pytest.raises(ValueError, match="Mutually exclusive stopping criteria"):
        validate_smart_run_config(
            {"early_stopping_patience": 10, "convergence_window": 12}
        )

    # Invalid convergence_window < 2 fails fast
    with pytest.raises(ValueError, match="convergence_window must be >= 2"):
        validate_updet_run_config({**valid_updet, "convergence_window": 1})
    with pytest.raises(ValueError, match="convergence_window must be >= 2"):
        validate_smart_run_config({"convergence_window": 1})


def test_parametric_build_train_command_convergence_rate_flags() -> None:
    """Verify convergence-rate and min-delta CLI flags are forwarded cleanly."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        build_train_command as build_updet_cmd,
    )
    from scripts.training.runners.smart.run_parametric_study_temporal import (
        build_train_command as build_smart_cmd,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "run_conv"
        models_dir.mkdir(parents=True)

        updet_cfg = {
            "data_dir": Path("data/processed/ds_plasticity_temporal"),
            "models_dir": models_dir,
            "results_dir": Path("results/TrainingAnalysis"),
            "epochs": 200,
            "batch_size": 16,
            "optimizer": "lion",
            "lr": 7e-5,
            "min_lr": 1e-6,
            "weight_decay": 1e-4,
            "scheduler": "warmup_cosine",
            "early_stopping_patience": None,
            "convergence_window": 12,
            "convergence_min_rate": 0.0025,
            "convergence_patience": 4,
            "stopping_min_epochs": 20,
            "max_grad_norm": 1.0,
            "cond_dim": 1,
            "dim": [64, 128],
            "num_layers": [2, 2],
            "num_heads": [4, 8],
            "ball_size": [32, 32],
            "strides": [4],
            "device": "cpu",
            "seed": 42,
        }
        cmd_u = build_updet_cmd(updet_cfg, python_executable="python")
        assert "--early-stopping-patience" not in cmd_u
        assert cmd_u[cmd_u.index("--convergence-window") + 1] == "12"
        assert cmd_u[cmd_u.index("--convergence-min-rate") + 1] == "0.0025"
        assert cmd_u[cmd_u.index("--convergence-patience") + 1] == "4"
        assert cmd_u[cmd_u.index("--stopping-min-epochs") + 1] == "20"

        smart_cfg = {
            "data_dir": Path("data/processed/ds_plasticity_temporal"),
            "models_dir": models_dir,
            "results_dir": Path("results/TrainingAnalysis"),
            "epochs": 100,
            "batch_size": 16,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "scheduler": "cosine",
            "early_stopping_patience": 10,
            "early_stopping_min_delta": 5e-4,
            "convergence_window": None,
            "stopping_min_epochs": 15,
            "max_grad_norm": 1.0,
            "parameter_channels": 1,
            "latent_dim": 128,
            "latent_geo_points": 64,
            "subsampled_points": 101,
            "num_blocks": 3,
            "num_heads": 8,
            "pos_scale_factor": 1000.0,
            "dropout": 0.0,
            "use_amp": False,
            "device": "cpu",
            "seed": 42,
        }
        cmd_s = build_smart_cmd(smart_cfg, python_executable="python")
        assert "--convergence-window" not in cmd_s
        assert cmd_s[cmd_s.index("--early-stopping-patience") + 1] == "10"
        assert cmd_s[cmd_s.index("--early-stopping-min-delta") + 1] == "0.0005"
        assert cmd_s[cmd_s.index("--stopping-min-epochs") + 1] == "15"


def test_is_run_already_completed_respects_early_stopping() -> None:
    """Verify early-stopped runs below target_epochs are detected as already completed."""
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        is_run_already_completed as updet_completed,
    )
    from scripts.training.runners.smart.run_parametric_study_temporal import (
        is_run_already_completed as smart_completed,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "run_es"
        models_dir.mkdir(parents=True)
        (models_dir / "best_model.pt").write_bytes(b"weights")
        (models_dir / "training_metrics.jsonl").write_text(
            '{"epoch": 38, "val": {"loss_total": 0.041}}\n',
            encoding="utf-8",
        )

        # Without early_stopped marker, epoch 38 < 50 is incomplete
        assert updet_completed(models_dir, target_epochs=50) is False
        assert smart_completed(models_dir, target_epochs=50) is False

        # With early_stopped: True in parametros.txt, run is completed
        (models_dir / "parametros.txt").write_text(
            "TRAINING OUTCOME & TELEMETRY:\n  early_stopped:                True\n",
            encoding="utf-8",
        )
        assert updet_completed(models_dir, target_epochs=50) is True
        assert smart_completed(models_dir, target_epochs=50) is True


def test_load_sweep_config_yaml_and_validation() -> None:
    """Verify both SMART and uPDEt runners load tracked sweep_config.yaml and reject invalid keys."""
    from scripts.training.runners.smart.run_parametric_study_temporal import (
        load_sweep_config as load_smart_sweep_config,
    )
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        load_sweep_config as load_updet_sweep_config,
    )

    repo_root = Path(__file__).resolve().parents[1]
    smart_yaml = (
        repo_root / "scripts" / "training" / "runners" / "smart" / "config" / "sweep_config.yaml"
    )
    updet_yaml = (
        repo_root / "scripts" / "training" / "runners" / "updet" / "config" / "sweep_config.yaml"
    )

    s_name, s_combos, s_params = load_smart_sweep_config(smart_yaml)
    assert s_name == "smart_capacity_sweep"
    assert isinstance(s_combos, list) and len(s_combos) > 0
    assert s_params["epochs"] == 250

    u_name, u_combos, u_params = load_updet_sweep_config(updet_yaml)
    assert u_name == "uPDEt_BatchSize_Exp"
    assert u_combos == [
        {"batch_size": 32},
        {"batch_size": 16},
        {"batch_size": 8},
        {"batch_size": 1},
    ]
    assert u_params["optimizer"] == "lion"

    with tempfile.TemporaryDirectory() as tmpdir:
        # Missing required hyperparameters must raise ValueError (no hidden defaults)
        incomplete_path = Path(tmpdir) / "incomplete_sweep.json"
        incomplete_path.write_text(
            json.dumps(
                {
                    "experiment_name": "incomplete_test",
                    "custom_combinations": [{"batch_size": 4}],
                    "static_parameters": {"epochs": 10},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Missing required hyperparameters"):
            load_updet_sweep_config(incomplete_path)

        # Complete JSON config loads cleanly
        full_static = dict(u_params)
        full_static["epochs"] = 10
        json_path = Path(tmpdir) / "custom_sweep.json"
        json_path.write_text(
            json.dumps(
                {
                    "experiment_name": "json_test",
                    "custom_combinations": [{"batch_size": 4}, {"batch_size": 8}],
                    "static_parameters": full_static,
                }
            ),
            encoding="utf-8",
        )
        j_name, j_combos, j_params = load_updet_sweep_config(json_path)
        assert j_name == "json_test"
        assert j_combos == [{"batch_size": 4}, {"batch_size": 8}]
        assert j_params["epochs"] == 10

        bad_path = Path(tmpdir) / "bad_sweep.json"
        bad_path.write_text(
            json.dumps({"static_parameters": {"nonexistent_param": 123}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unknown hyperparameter keys"):
            load_updet_sweep_config(bad_path)


def test_parametric_dynamic_scheduler_and_safeguard_cli_forwarding() -> None:
    """Verify dynamic scheduler and safeguard sweep keys validate and forward to CLI."""
    from scripts.training.runners.smart.run_parametric_study_temporal import (
        build_train_command as build_smart_cmd,
        validate_smart_run_config,
    )
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        build_train_command as build_updet_cmd,
        validate_updet_run_config,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "run_dyn"
        models_dir.mkdir(parents=True)

        updet_cfg = {
            "data_dir": Path("data/processed/ds_plasticity_temporal"),
            "models_dir": models_dir,
            "results_dir": Path("results/TrainingAnalysis"),
            "epochs": 300,
            "batch_size": 16,
            "optimizer": "lion",
            "lr": 1e-4,
            "min_lr": 1e-6,
            "weight_decay": 1e-4,
            "scheduler": "warmup_dynamic",
            "warmup_epochs": 30,
            "powerlaw_horizon": 20,
            "powerlaw_min_gain": 5.0,
            "powerlaw_consecutive": 3,
            "powerlaw_min_shelf": 15,
            "powerlaw_max_window": 45,
            "powerlaw_skip": 2,
            "lr_decay_factor": 0.5,
            "stop_below_min_lr": True,
            "safeguard_mode": "val_and_train",
            "safeguard_val_median_factor": 2.0,
            "safeguard_val_best_factor": 2.5,
            "safeguard_train_median_factor": 1.5,
            "safeguard_max_rollbacks": 5,
            "safeguard_restore_source": "best",
            "early_stopping_patience": None,
            "convergence_window": None,
            "max_grad_norm": 1.0,
            "cond_dim": 1,
            "dim": [64, 128],
            "num_layers": [2, 2],
            "num_heads": [4, 8],
            "ball_size": [32, 32],
            "strides": [4],
            "device": "cpu",
            "seed": 42,
        }
        cmd_u = build_updet_cmd(updet_cfg, python_executable="python")
        assert cmd_u[cmd_u.index("--scheduler") + 1] == "warmup_dynamic"
        assert cmd_u[cmd_u.index("--warmup-epochs") + 1] == "30"
        assert cmd_u[cmd_u.index("--powerlaw-max-window") + 1] == "45"
        assert "--stop-below-min-lr" in cmd_u
        assert cmd_u[cmd_u.index("--safeguard-mode") + 1] == "val_and_train"
        assert cmd_u[cmd_u.index("--safeguard-restore-source") + 1] == "best"

        smart_cfg = {
            "data_dir": Path("data/processed/ds_plasticity_temporal"),
            "models_dir": models_dir,
            "results_dir": Path("results/TrainingAnalysis"),
            "epochs": 200,
            "batch_size": 16,
            "optimizer": "lion",
            "lr": 1e-4,
            "min_lr": 1e-6,
            "weight_decay": 1e-4,
            "scheduler": "warmup_dynamic",
            "warmup_epochs": 20,
            "stop_below_min_lr": True,
            "safeguard_mode": "none",
            "early_stopping_patience": None,
            "convergence_window": None,
            "max_grad_norm": 1.0,
            "parameter_channels": 1,
            "latent_dim": 128,
            "latent_geo_points": 64,
            "subsampled_points": 101,
            "num_blocks": 3,
            "num_heads": 8,
            "pos_scale_factor": 1000.0,
            "dropout": 0.0,
            "use_amp": False,
            "device": "cpu",
            "seed": 42,
        }
        cmd_s = build_smart_cmd(smart_cfg, python_executable="python")
        assert cmd_s[cmd_s.index("--scheduler") + 1] == "warmup_dynamic"
        assert cmd_s[cmd_s.index("--warmup-epochs") + 1] == "20"
        assert "--stop-below-min-lr" in cmd_s
        assert "--safeguard-mode" not in cmd_s

        # Invalid dynamic/safeguard bounds must fail fast
        with pytest.raises(ValueError, match="Unsupported safeguard_mode"):
            validate_updet_run_config({**updet_cfg, "safeguard_mode": "invalid"})
        with pytest.raises(ValueError, match="powerlaw_max_window"):
            validate_smart_run_config(
                {"powerlaw_min_shelf": 15, "powerlaw_max_window": 10}
            )
        with pytest.raises(ValueError, match="lr_decay_factor"):
            validate_smart_run_config({"lr_decay_factor": 1.5})


def test_parametric_budget_config_validation_and_cli_forwarding() -> None:
    """Verify SMART, uPDEt, and PLT sweeps accept, validate, and forward all 5 budget keys."""
    from scripts.training.runners.plt.run_parametric_study_temporal import (
        build_train_command as build_plt_cmd,
        load_sweep_config as load_plt_sweep_config,
        validate_plt_run_config,
    )
    from scripts.training.runners.smart.run_parametric_study_temporal import (
        build_train_command as build_smart_cmd,
        load_sweep_config as load_smart_sweep_config,
        validate_smart_run_config,
    )
    from scripts.training.runners.updet.run_parametric_study_temporal import (
        build_train_command as build_updet_cmd,
        load_sweep_config as load_updet_sweep_config,
        validate_updet_run_config,
    )

    repo_root = Path(__file__).resolve().parents[1]
    smart_yaml = (
        repo_root / "scripts" / "training" / "runners" / "smart" / "config" / "sweep_config.yaml"
    )
    updet_yaml = (
        repo_root / "scripts" / "training" / "runners" / "updet" / "config" / "sweep_config.yaml"
    )
    plt_yaml = (
        repo_root / "scripts" / "training" / "runners" / "plt" / "config" / "sweep_config.yaml"
    )

    _, _, smart_static = load_smart_sweep_config(smart_yaml)
    _, _, updet_static = load_updet_sweep_config(updet_yaml)
    _, _, plt_static = load_plt_sweep_config(plt_yaml)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        models_dir = tmp / "run_budget"
        models_dir.mkdir(parents=True)

        # 1. All 3 sweep loaders accept the 5 optional budget keys in JSON/YAML
        for name, base_static, loader_fn in (
            ("smart", {**smart_static, "latent_dim": 128, "num_blocks": 3}, load_smart_sweep_config),
            ("updet", {**updet_static, "batch_size": 16}, load_updet_sweep_config),
            ("plt", {**plt_static, "train_query_points": None}, load_plt_sweep_config),
        ):
            cfg_path = tmp / f"{name}_budget.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "experiment_name": f"{name}_budget_exp",
                        "custom_combinations": [
                            {"wall_clock_hours": 2.0, "flops_per_step": 1.2e11},
                            {"max_flops": 5.0e14, "flops_per_step": 1.2e11},
                        ],
                        "static_parameters": {
                            **base_static,
                            "warmup_budget_ratio": 0.1,
                            "sync_cuda_timing": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            exp_name, combos, static_out = loader_fn(cfg_path)
            assert exp_name == f"{name}_budget_exp"
            assert combos is not None and len(combos) == 2
            assert static_out["warmup_budget_ratio"] == pytest.approx(0.1)
            assert static_out["sync_cuda_timing"] is True

        # 2. Subprocess CLI forwarding across SMART, uPDEt, and PLT
        common_paths = {
            "data_dir": Path("data/processed/ds_plasticity_temporal"),
            "models_dir": models_dir,
            "results_dir": Path("results/TrainingAnalysis"),
            "device": "cpu",
        }
        smart_run = {
            **smart_static,
            **common_paths,
            "latent_dim": 128,
            "num_blocks": 3,
            "wall_clock_hours": 4.0,
            "warmup_budget_ratio": 0.1,
            "sync_cuda_timing": True,
            "flops_per_step": 2.5e11,
        }
        cmd_s = build_smart_cmd(smart_run, python_executable="python")
        assert cmd_s[cmd_s.index("--wall-clock-hours") + 1] == "4.0"
        assert cmd_s[cmd_s.index("--warmup-budget-ratio") + 1] == "0.1"
        assert cmd_s[cmd_s.index("--flops-per-step") + 1] == str(2.5e11)
        assert "--sync-cuda-timing" in cmd_s
        assert "--max-flops" not in cmd_s

        updet_run = {
            **updet_static,
            **common_paths,
            "batch_size": 16,
            "max_flops": 1.0e15,
            "warmup_budget_ratio": 0.15,
            "flops_per_step": 5.0e11,
        }
        cmd_u = build_updet_cmd(updet_run, python_executable="python")
        assert cmd_u[cmd_u.index("--max-flops") + 1] == str(1.0e15)
        assert cmd_u[cmd_u.index("--warmup-budget-ratio") + 1] == "0.15"
        assert cmd_u[cmd_u.index("--flops-per-step") + 1] == str(5.0e11)
        assert "--wall-clock-hours" not in cmd_u
        assert "--sync-cuda-timing" not in cmd_u

        plt_run = {
            **plt_static,
            **common_paths,
            "train_query_points": 512,
            "wall_clock_hours": 6.0,
            "warmup_budget_ratio": 0.1,
            "sync_cuda_timing": True,
            "flops_per_step": 3.0e11,
        }
        cmd_p = build_plt_cmd(plt_run, python_executable="python")
        assert cmd_p[cmd_p.index("--wall-clock-hours") + 1] == "6.0"
        assert cmd_p[cmd_p.index("--warmup-budget-ratio") + 1] == "0.1"
        assert cmd_p[cmd_p.index("--flops-per-step") + 1] == str(3.0e11)
        assert "--sync-cuda-timing" in cmd_p
        assert "--max-steps" not in cmd_p

        # 2b. Step-budget forwarding across SMART, uPDEt, and PLT
        smart_steps_run = {
            **smart_static,
            **common_paths,
            "latent_dim": 128,
            "num_blocks": 3,
            "max_steps": 28100,
            "warmup_budget_ratio": 0.05,
            "drop_last": True,
        }
        cmd_s_steps = build_smart_cmd(smart_steps_run, python_executable="python")
        assert cmd_s_steps[cmd_s_steps.index("--max-steps") + 1] == "28100"
        assert cmd_s_steps[cmd_s_steps.index("--warmup-budget-ratio") + 1] == "0.05"
        assert "--drop-last" in cmd_s_steps
        assert "--wall-clock-hours" not in cmd_s_steps
        assert "--max-flops" not in cmd_s_steps

        updet_steps_run = {
            **updet_static,
            **common_paths,
            "batch_size": 16,
            "max_steps": 28100,
            "warmup_budget_ratio": 0.05,
        }
        cmd_u_steps = build_updet_cmd(updet_steps_run, python_executable="python")
        assert cmd_u_steps[cmd_u_steps.index("--max-steps") + 1] == "28100"

        plt_steps_run = {
            **plt_static,
            **common_paths,
            "train_query_points": 512,
            "max_steps": 28100,
            "warmup_budget_ratio": 0.05,
        }
        cmd_p_steps = build_plt_cmd(plt_steps_run, python_executable="python")
        assert cmd_p_steps[cmd_p_steps.index("--max-steps") + 1] == "28100"

        # 3. Legacy configs without budget keys emit zero budget flags
        legacy_plt_cmd = build_plt_cmd(
            {**plt_static, **common_paths, "train_query_points": None},
            python_executable="python",
        )
        for flag in (
            "--wall-clock-hours",
            "--max-flops",
            "--max-steps",
            "--warmup-budget-ratio",
            "--sync-cuda-timing",
            "--flops-per-step",
        ):
            assert flag not in legacy_plt_cmd

        # 4. Invalid budget combinations fail fast in validate_*_run_config
        with pytest.raises(ValueError, match="Mutually exclusive compute stopping budgets"):
            validate_smart_run_config(
                {**smart_run, "max_flops": 1e14}
            )
        with pytest.raises(ValueError, match="Mutually exclusive compute stopping budgets"):
            validate_smart_run_config(
                {**smart_run, "max_steps": 28100}
            )
        with pytest.raises(ValueError, match="Mutually exclusive compute stopping budgets"):
            validate_updet_run_config(
                {**updet_run, "max_steps": 28100}
            )
        with pytest.raises(ValueError, match="max_steps"):
            validate_plt_run_config(
                {**plt_steps_run, "max_steps": 0}
            )
        with pytest.raises(ValueError, match="max_flops requires flops_per_step > 0.0"):
            validate_updet_run_config(
                {**updet_run, "flops_per_step": 0.0}
            )
        with pytest.raises(ValueError, match="Mutually exclusive warmup settings"):
            validate_plt_run_config(
                {**plt_run, "warmup_epochs": 10}
            )




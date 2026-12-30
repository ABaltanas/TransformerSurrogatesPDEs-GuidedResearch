"""Unit and integration tests for DynamicLRScheduler, triggers, and RollbackWeightSafeguard."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.training.runners.cli_helpers import (
    OPTIONAL_BUDGET_KEYS,
    add_dynamic_scheduler_and_safeguard_args,
    append_dynamic_and_safeguard_cli_args,
    apply_float32_matmul_precision,
    build_dynamic_trigger_from_args,
    build_engine_budget_kwargs,
    build_kill_switch_from_args,
    build_optimizer_budget_kwargs,
    build_safeguard_from_args,
    format_dynamic_and_safeguard_audit_lines,
    restore_compute_telemetry,
    validate_budget_config,
    validate_precision_config,
)
from src.training.budgets import FLOPsBudget, StepBudget, WallClockBudget
from src.training.checkpoints import TorchCheckpointHandler
from src.training.engine import TrainingEngine
from src.training.interfaces import (
    BatchLoader,
    LRReductionTrigger,
    LossEngine,
    ModelWrapper,
    SafeguardPolicy,
    TelemetryLogger,
)
from src.training.optimizers import (
    CompositeKillSwitch,
    EarlyStoppingKillSwitch,
    FLOPsKillSwitch,
    Lion,
    MinLRKillSwitch,
    OptimizerController,
    OptimizerFactory,
    StepKillSwitch,
    WallClockKillSwitch,
)
from src.training.safeguards import (
    CompositeSafeguardPolicy,
    NumericalDivergencePolicy,
    RollbackWeightSafeguard,
    TrainSpikeSafeguardPolicy,
    ValSpikeSafeguardPolicy,
)
from src.training.schedulers import (
    CompositeLRReductionTrigger,
    DynamicLRPolicy,
    DynamicLRScheduler,
    OLSConvergenceTrigger,
    PlateauMetricTrigger,
    PowerLawGainTrigger,
    SequentialLRScheduler,
)


# ==============================================================================
# HELPER TEST DOUBLES
# ==============================================================================


class _RecordingTrigger(LRReductionTrigger):
    """Minimal stateful trigger recording every observed value and returning fixed verdict."""

    def __init__(self, verdict: bool) -> None:
        self.verdict = verdict
        self.calls: List[Tuple[Optional[float], Optional[float]]] = []
        self.resets: int = 0

    def evaluate(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float] = None,
    ) -> bool:
        self.calls.append((val_loss, train_loss))
        return self.verdict

    def reset_shelf(self) -> None:
        self.resets += 1

    def state_dict(self) -> Dict[str, Any]:
        return {"resets": self.resets, "num_calls": len(self.calls)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.resets = int(state.get("resets", 0))


class _RecordingSafeguardPolicy(SafeguardPolicy):
    """Minimal policy recording every check_step / check_epoch invocation."""

    def __init__(self, reason: Optional[str]) -> None:
        self.reason = reason
        self.step_calls: int = 0
        self.epoch_calls: int = 0
        self.resets: int = 0

    def check_step(self, loss_val: float, grad_norm: float) -> Optional[str]:
        del loss_val, grad_norm
        self.step_calls += 1
        return self.reason

    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
    ) -> Optional[str]:
        del val_loss, train_loss, best_val_loss, epoch
        self.epoch_calls += 1
        return self.reason

    def reset_after_rollback(self) -> None:
        self.resets += 1


class _NoOpLogger(TelemetryLogger):
    """Silent telemetry logger capturing ended-epoch records for assertions."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []

    def start_epoch(self, epoch: int, total_epochs: int, total_batches: int) -> None:
        del epoch, total_epochs, total_batches

    def update_batch(self, batch_idx: int, loss: float, lr: float) -> None:
        del batch_idx, loss, lr

    def end_epoch(
        self,
        epoch: int,
        total_epochs: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
    ) -> None:
        del total_epochs
        self.records.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics.get("loss_total"),
                "val_loss": val_metrics.get("loss_total"),
                "lr": lr,
            }
        )

    def close(self) -> None:
        pass


class _TinyLinearWrapper(ModelWrapper):
    """Minimal ModelWrapper operating on dict batches from _TinyDictBatchLoader."""

    EXPECTED_BATCH_TYPE = dict

    def __init__(self) -> None:
        self.module = nn.Linear(4, 2)
        with torch.no_grad():
            self.module.weight.fill_(0.5)
            self.module.bias.zero_()

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {"y": self.module(batch["x"])}

    def get_torch_module(self) -> nn.Module:
        return self.module


class _TinyDictBatchLoader(BatchLoader):
    """Minimal BatchLoader collating dict samples with 'x' and 'targets'."""

    BATCH_TYPE = dict

    def _collate_batch(self, samples: Any) -> Dict[str, Any]:
        return {
            "x": torch.stack([s["x"] for s in samples], dim=0),
            "targets": {
                "y": torch.stack([s["targets"]["y"] for s in samples], dim=0)
            },
        }


class _ScriptedExplosionLossEngine(LossEngine):
    """Loss engine that injects a controlled loss spike or NaN on scripted train calls."""

    def __init__(
        self,
        explode_on_train_calls: Optional[Dict[int, float]] = None,
        explode_on_val_calls: Optional[Dict[int, float]] = None,
        decay_factor: float = 0.92,
    ) -> None:
        self.explode_on_train_calls = explode_on_train_calls or {}
        self.explode_on_val_calls = explode_on_val_calls or {}
        self.decay_factor = decay_factor
        self.train_calls = 0
        self.val_calls = 0

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        del batch
        pred = predictions["y"]
        base_mse = torch.mean((pred - targets["y"]) ** 2)
        if torch.is_grad_enabled():
            self.train_calls += 1
            call_idx = self.train_calls
            if call_idx in self.explode_on_train_calls:
                mult = self.explode_on_train_calls[call_idx]
                if math.isnan(mult):
                    loss = base_mse * float("nan")
                else:
                    loss = base_mse + mult
            else:
                target_scale = self.decay_factor ** min(call_idx, 20)
                loss = 0.01 * base_mse + 0.5 * target_scale
        else:
            self.val_calls += 1
            call_idx = self.val_calls
            if call_idx in self.explode_on_val_calls:
                loss = base_mse + self.explode_on_val_calls[call_idx]
            else:
                target_scale = self.decay_factor ** min(call_idx, 20)
                loss = 0.01 * base_mse + 0.5 * target_scale
        val = float(loss.detach().item())
        return loss, {"loss_total": val}


# ==============================================================================
# 1. POWER-LAW TRIGGER & COMPOSABLE LR TRIGGERS
# ==============================================================================


def test_powerlaw_trigger_synthetic_curve_and_outlier_robustness() -> None:
    """PowerLawGainTrigger stays silent during steep decay, resists outliers, and fires on plateau."""
    trigger = PowerLawGainTrigger(
        horizon=20,
        min_gain_pct=5.0,
        consecutive=3,
        min_shelf_epochs=15,
        post_drop_skip=2,
        max_window=45,
    )

    # Steeply decaying synthetic power law: y(t) = -0.35 * log(t + 5)
    for t in range(1, 30):
        val = math.exp(-0.35 * math.log(t + 5.0))
        # Inject an isolated 3x outlier at t=20; soft_l1 must not trigger prematurely
        if t == 20:
            val *= 3.0
        assert trigger.evaluate(val) is False

    # Now feed a continuous flat plateau at the terminal value: projected gain collapses -> triggers
    terminal_val = math.exp(-0.35 * math.log(34.0))
    triggered_at: Optional[int] = None
    for idx in range(1, 50):
        if trigger.evaluate(terminal_val):
            triggered_at = idx
            break
    assert triggered_at is not None
    assert trigger.last_projected_gain_pct is not None
    assert trigger.last_projected_gain_pct < 5.0


def test_powerlaw_trigger_post_drop_skip_s1_vs_s2_and_window_cap() -> None:
    """post_drop_skip is skipped on Shelf 1 (post-warmup) and enforced on Shelf >= 2."""
    trigger = PowerLawGainTrigger(
        min_shelf_epochs=5,
        post_drop_skip=2,
        max_window=10,
        consecutive=1,
    )
    # Shelf 1: immediately collects every epoch
    for _ in range(4):
        trigger.evaluate(1.0)
    assert len(trigger.shelf_history) == 4
    assert trigger.skipped_epochs == 0

    # Reset shelf -> now Shelf 2: skips first 2 epochs before collecting
    trigger.reset_shelf()
    assert trigger.is_first_shelf is False
    assert trigger.evaluate(0.5) is False
    assert trigger.evaluate(0.4) is False
    assert len(trigger.shelf_history) == 0
    assert trigger.skipped_epochs == 2

    # Next 15 values: shelf_history must stay capped at max_window=10
    for i in range(15):
        trigger.evaluate(0.4 * (0.99**i))
    assert len(trigger.shelf_history) == 10


def test_powerlaw_trigger_exp_tau_and_state_roundtrip() -> None:
    """PowerLawGainTrigger supports exp_tau weighting and bit-identical checkpoint round-trip."""
    t1 = PowerLawGainTrigger(
        horizon=15,
        min_gain_pct=5.0,
        consecutive=2,
        min_shelf_epochs=10,
        max_window=30,
        exp_tau=12.0,
    )
    vals = [math.exp(-0.25 * math.log(i + 4.0)) for i in range(1, 20)] + [0.18] * 10

    for v in vals[:15]:
        t1.evaluate(v)

    t2 = PowerLawGainTrigger(
        horizon=15,
        min_gain_pct=5.0,
        consecutive=2,
        min_shelf_epochs=10,
        max_window=30,
        exp_tau=12.0,
    )
    t2.load_state_dict(t1.state_dict())

    for v in vals[15:]:
        assert t1.evaluate(v) == t2.evaluate(v)
        assert t1.last_projected_gain_pct == pytest.approx(t2.last_projected_gain_pct)


def test_plateau_and_ols_triggers_and_composite_boolean_logic() -> None:
    """Test PlateauMetricTrigger, OLSConvergenceTrigger, and nested eager CompositeLRReductionTrigger."""
    plateau = PlateauMetricTrigger(patience=2, threshold=0.05, threshold_mode="rel")
    assert plateau.evaluate(1.0) is False
    assert plateau.evaluate(0.98) is False  # bad_epochs=1
    assert plateau.evaluate(0.97) is False  # bad_epochs=2
    assert plateau.evaluate(0.97) is True  # bad_epochs=3 > patience=2
    plateau.reset_shelf()
    assert plateau.best_metric is None and plateau.bad_epochs == 0

    ols = OLSConvergenceTrigger(window_size=6, min_decay_rate=0.01, consecutive=2)
    for v in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
        assert ols.evaluate(v) is False
    triggered = False
    for _ in range(8):
        if ols.evaluate(0.5):
            triggered = True
            break
    assert triggered is True

    # Eager evaluation check on OR and AND with nested (A AND B) OR C
    a_true = _RecordingTrigger(True)
    b_false = _RecordingTrigger(False)
    c_true = _RecordingTrigger(True)
    comp = CompositeLRReductionTrigger(
        [
            CompositeLRReductionTrigger([a_true, b_false], mode="and"),
            c_true,
        ],
        mode="or",
    )
    assert comp.evaluate(0.25, 0.20) is True
    # Every child must have been evaluated eagerly (no short-circuiting)
    assert len(a_true.calls) == 1
    assert len(b_false.calls) == 1
    assert len(c_true.calls) == 1

    # Verify AND returns False when one child is False, and reset_shelf propagates
    and_only = CompositeLRReductionTrigger([a_true, b_false], mode="and")
    assert and_only.evaluate(0.20) is False
    assert len(b_false.calls) == 2
    comp.reset_shelf()
    assert a_true.resets == 1 and b_false.resets == 1 and c_true.resets == 1

    # State dict round-trip
    saved = comp.state_dict()
    assert saved["mode"] == "or"
    comp.load_state_dict(saved)


# ==============================================================================
# 2. DYNAMIC LR SCHEDULER + MIN-LR KILL SWITCH + OPTIMIZER FACTORY
# ==============================================================================


def test_dynamic_lr_scheduler_warmup_cooldown_and_resume_equivalence() -> None:
    """DynamicLRScheduler runs linear warmup, honors cooldown, and resumes bit-identically."""
    p1 = nn.Parameter(torch.ones(2, 2))
    p2 = nn.Parameter(torch.ones(2, 2))
    opt1 = torch.optim.AdamW([p1], lr=1e-4)
    opt2 = torch.optim.AdamW([p2], lr=1e-4)

    sched1 = DynamicLRScheduler(
        optimizer=opt1,
        trigger=PlateauMetricTrigger(patience=2, threshold=1e-3),
        warmup_epochs=4,
        start_factor=0.1,
        factor=0.5,
        min_lr=1e-6,
        cooldown=1,
    )
    sched2 = DynamicLRScheduler(
        optimizer=opt2,
        trigger=PlateauMetricTrigger(patience=2, threshold=1e-3),
        warmup_epochs=4,
        start_factor=0.1,
        factor=0.5,
        min_lr=1e-6,
        cooldown=1,
    )

    ctrl1 = OptimizerController(optimizer=opt1, scheduler=sched1)
    ctrl2 = OptimizerController(optimizer=opt2, scheduler=sched2)

    # Warmup starts at 0.1 * lr = 1e-5
    assert ctrl1.get_learning_rate() == pytest.approx(1e-5)

    val_sequence = [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    for ep_idx, val in enumerate(val_sequence[:6], start=1):
        lr = ctrl1.epoch_step(val)
        if ep_idx == 4:
            assert lr == pytest.approx(1e-4)

    # Save checkpoint mid-shelf at epoch 6 and resume into ctrl2
    state = ctrl1.get_state_dict()
    ctrl2.load_state(state)

    for val in val_sequence[6:]:
        lr1 = ctrl1.epoch_step(val)
        lr2 = ctrl2.epoch_step(val)
        assert lr1 == pytest.approx(lr2)

    assert isinstance(sched1, SequentialLRScheduler)
    policy1 = sched1.stages[-1].policy
    assert isinstance(policy1, DynamicLRPolicy)
    assert policy1.num_reductions >= 1
    assert ctrl1.get_learning_rate() <= 5e-5 + 1e-12


def test_optimizer_factory_warmup_dynamic_with_min_lr_kill_switch() -> None:
    """OptimizerFactory disables scheduler clamp when MinLRKillSwitch is attached and stops cleanly."""
    params = [nn.Parameter(torch.randn(3, 3))]
    trigger = PlateauMetricTrigger(patience=0, threshold=0.0)
    ks = CompositeKillSwitch(
        [
            EarlyStoppingKillSwitch(patience=100),
            MinLRKillSwitch(min_lr=2.5e-5),
        ]
    )

    ctrl = OptimizerFactory.create(
        optimizer_type="lion",
        model_parameters=params,
        lr=1e-4,
        scheduler_type="warmup_dynamic",
        epochs=50,
        min_lr=2.5e-5,
        kill_switch=ks,
        warmup_epochs=2,
        dynamic_trigger=trigger,
        lr_decay_factor=0.5,
    )
    assert isinstance(ctrl.scheduler, SequentialLRScheduler)
    dyn_policy = ctrl.scheduler.stages[-1].policy
    assert isinstance(dyn_policy, DynamicLRPolicy)
    assert dyn_policy.min_lr == 0.0  # Unclamped so MinLRKillSwitch sees LR < 2.5e-5

    # Warmup (2 epochs) -> LR reaches 1e-4
    ctrl.epoch_step(1.0)
    assert ctrl.epoch_step(1.0) == pytest.approx(1e-4)

    # Shelf 1: 1st epoch sets best=0.5, 2nd triggers drop 1e-4 -> 5e-5
    ctrl.epoch_step(0.5)
    assert ctrl.epoch_step(0.5) == pytest.approx(5e-5)

    # Shelf 2: 5e-5 -> 2.5e-5 (still >= min_lr, continues)
    ctrl.epoch_step(0.4)
    assert ctrl.epoch_step(0.4) == pytest.approx(2.5e-5)

    # Shelf 3: 2.5e-5 -> 1.25e-5 (< 2.5e-5) -> MinLRKillSwitch raises StopIteration
    ctrl.epoch_step(0.3)
    with pytest.raises(StopIteration, match="MinLR stopping"):
        ctrl.epoch_step(0.3)


# ==============================================================================
# 3. SAFEGUARD POLICIES & COMPOSITE SAFEGUARD
# ==============================================================================


def test_safeguard_policies_and_non_poisoning_median() -> None:
    """Verify NumericalDivergence, ValSpike, TrainSpike, non-poisoning buffers, and Composite AND/OR."""
    div = NumericalDivergencePolicy(max_loss=1e4, max_grad_norm=1e3)
    assert div.check_step(0.5, 1.0) is None
    assert div.check_step(float("nan"), 1.0) is not None
    assert div.check_step(float("inf"), 1.0) is not None
    assert div.check_step(2e4, 1.0) is not None
    assert div.check_step(0.5, 2e3) is not None
    assert div.check_epoch(float("nan"), 0.5, 0.4, epoch=5) is not None

    val_pol = ValSpikeSafeguardPolicy(
        median_window=5, median_factor=2.0, best_factor=2.5, min_epochs=2
    )
    train_pol = TrainSpikeSafeguardPolicy(
        median_window=5, median_factor=1.5, min_epochs=2
    )
    composite = CompositeSafeguardPolicy(
        [
            div,
            CompositeSafeguardPolicy([val_pol, train_pol], mode="and"),
        ],
        mode="or",
    )

    # Warmup epochs 1-2: no spike rollback even if loss jumps
    assert composite.check_epoch(1.0, 1.0, 1.0, epoch=1) is None
    assert composite.check_epoch(5.0, 5.0, 1.0, epoch=2) is None

    # Record healthy baseline epochs 3-7 around 0.10
    for ep in range(3, 8):
        assert composite.check_epoch(0.10, 0.10, 0.10, epoch=ep) is None

    # Isolated val glitch (train stays 0.10): AND clause must NOT fire
    assert composite.check_epoch(0.35, 0.10, 0.10, epoch=8) is None
    # Non-poisoning check: spiked 0.35 must NOT have been appended to val_pol buffer
    assert max(val_pol.history) == pytest.approx(0.10)

    # Simultaneous val + train explosion: AND clause fires
    reason = composite.check_epoch(0.35, 0.25, 0.10, epoch=9)
    assert reason is not None
    assert "ValSpike" in reason and "TrainSpike" in reason

    # Eager evaluation check on CompositeSafeguardPolicy
    r1 = _RecordingSafeguardPolicy("boom")
    r2 = _RecordingSafeguardPolicy(None)
    comp_or = CompositeSafeguardPolicy([r1, r2], mode="or")
    assert comp_or.check_epoch(1.0, 1.0, 1.0, epoch=1) is not None
    assert r1.epoch_calls == 1 and r2.epoch_calls == 1
    comp_or.reset_after_rollback()
    assert r1.resets == 1 and r2.resets == 1


# ==============================================================================
# 4. END-TO-END ROLLBACK SAFEGUARD + TRAINING ENGINE INTEGRATION
# ==============================================================================


def _make_tiny_samples(n: int = 4) -> List[Dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    return [
        {
            "x": torch.randn(4),
            "targets": {"y": torch.randn(2)},
        }
        for _ in range(n)
    ]


def test_training_engine_rollback_restores_weights_lion_momentum_and_halves_lr() -> None:
    """Synthetic explosion triggers rollback: restores best_model.pt + Lion exp_avg, halves LR, resets shelf."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "ckpts"
        samples = _make_tiny_samples(4)
        batch_loader = _TinyDictBatchLoader(
            train_samples=samples,
            val_samples=samples,
            batch_size=4,
        )
        wrapper = _TinyLinearWrapper()
        model = wrapper.get_torch_module()

        # Explode on epoch 7 (both train batch 7 and val batch 7)
        loss_engine = _ScriptedExplosionLossEngine(
            explode_on_train_calls={7: 50.0},
            explode_on_val_calls={7: 50.0},
        )
        trigger = PowerLawGainTrigger(min_shelf_epochs=15)
        ctrl = OptimizerFactory.create_lion(
            model_parameters=model.parameters(),
            lr=1e-4,
            scheduler_type="dynamic",
            epochs=10,
            min_lr=1e-6,
            dynamic_trigger=trigger,
            lr_decay_factor=0.5,
        )
        policy = CompositeSafeguardPolicy(
            [
                NumericalDivergencePolicy(),
                CompositeSafeguardPolicy(
                    [
                        ValSpikeSafeguardPolicy(median_window=3, median_factor=2.0, best_factor=2.5),
                        TrainSpikeSafeguardPolicy(median_window=3, median_factor=1.5),
                    ],
                    mode="and",
                ),
            ],
            mode="or",
        )
        safeguard = RollbackWeightSafeguard(
            policy=policy,
            lr_decay_factor=0.5,
            max_rollbacks=3,
            min_lr=1e-6,
            restore_source="best",
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=ckpt_dir, keep_last_n=3)
        logger = _NoOpLogger()

        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=batch_loader,
            loss_engine=loss_engine,
            optimizer=ctrl,
            checkpointer=checkpointer,
            logger=logger,
            safeguard=safeguard,
        )

        summary = engine.train(epochs=10, device=torch.device("cpu"))

        assert summary["rollback_count"] == 1
        assert len(summary["rollback_history"]) == 1
        event = summary["rollback_history"][0]
        assert event["epoch"] == 7
        assert event["restored_epoch"] == 6
        assert event["old_lr"] == pytest.approx(1e-4)
        assert event["new_lr"] == pytest.approx(5e-5)

        # Active LR after recovery must stay at 5e-5
        assert ctrl.get_learning_rate() == pytest.approx(5e-5)
        # Epochs 8, 9, 10 logged after rollback with halved LR and healthy val loss
        assert logger.records[-1]["lr"] == pytest.approx(5e-5)
        assert logger.records[-1]["val_loss"] < 1.0
        # Best checkpoint was never overwritten by the 50.0 explosion
        assert summary["best_val_loss"] < 1.0

        # Verify Lion optimizer momentum state exists and is finite after rollback
        lion_opt = ctrl._optimizer
        assert isinstance(lion_opt, Lion)
        for p in model.parameters():
            assert torch.isfinite(lion_opt.state[p]["exp_avg"]).all()

        # Verify latest.pt carries safeguard_state_dict for seamless --resume
        latest_ckpt = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert latest_ckpt["safeguard_state_dict"]["rollback_count"] == 1


def test_training_engine_mid_epoch_nan_recovery_and_min_lr_stop() -> None:
    """Mid-epoch NaN triggers clean rollback; dropping below min_lr stops via StopIteration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "ckpts"
        samples = _make_tiny_samples(4)
        batch_loader = _TinyDictBatchLoader(
            train_samples=samples,
            val_samples=samples,
            batch_size=4,
        )
        wrapper = _TinyLinearWrapper()
        model = wrapper.get_torch_module()

        # Epoch 1-3 healthy; Epoch 4 injects NaN mid-epoch -> rollback halves LR 2e-6 -> 1e-6;
        # Epoch 6 injects NaN again -> rollback halves LR 1e-6 -> 5e-7 < min_lr=1e-6 -> clean stop
        loss_engine = _ScriptedExplosionLossEngine(
            explode_on_train_calls={4: float("nan"), 6: float("nan")},
        )
        ctrl = OptimizerFactory.create_adamw(
            model_parameters=model.parameters(),
            lr=2e-6,
            scheduler_type=None,
            epochs=10,
            min_lr=1e-6,
        )
        safeguard = RollbackWeightSafeguard(
            policy=NumericalDivergencePolicy(),
            lr_decay_factor=0.5,
            max_rollbacks=5,
            min_lr=1e-6,
            restore_source="best",
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=ckpt_dir, keep_last_n=3)
        logger = _NoOpLogger()

        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=batch_loader,
            loss_engine=loss_engine,
            optimizer=ctrl,
            checkpointer=checkpointer,
            logger=logger,
            safeguard=safeguard,
        )

        summary = engine.train(epochs=10, device=torch.device("cpu"))
        assert summary["rollback_count"] == 2
        assert summary["early_stopped"] is True
        assert summary["stopped_epoch"] == 6
        assert "dropped below min_lr" in summary["stop_reason"]


def test_training_engine_max_rollbacks_exhausted_raises_runtime_error() -> None:
    """Exceeding max_rollbacks aborts training with RuntimeError."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "ckpts"
        samples = _make_tiny_samples(4)
        batch_loader = _TinyDictBatchLoader(
            train_samples=samples,
            val_samples=samples,
            batch_size=4,
        )
        wrapper = _TinyLinearWrapper()
        loss_engine = _ScriptedExplosionLossEngine(
            explode_on_train_calls={3: float("nan"), 4: float("nan")},
        )
        ctrl = OptimizerFactory.create_adamw(
            model_parameters=wrapper.get_torch_module().parameters(),
            lr=1e-4,
            scheduler_type=None,
            epochs=6,
        )
        safeguard = RollbackWeightSafeguard(
            policy=NumericalDivergencePolicy(),
            lr_decay_factor=0.5,
            max_rollbacks=1,
            min_lr=1e-7,
            restore_source="best",
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=batch_loader,
            loss_engine=loss_engine,
            optimizer=ctrl,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=ckpt_dir),
            logger=_NoOpLogger(),
            safeguard=safeguard,
        )

        with pytest.raises(RuntimeError, match="exhausted max_rollbacks=1"):
            engine.train(epochs=6, device=torch.device("cpu"))


def test_training_engine_opt_in_default_no_safeguard() -> None:
    """Without injected safeguard, TrainingEngine runs identically with no rollback keys."""
    with tempfile.TemporaryDirectory() as tmpdir:
        samples = _make_tiny_samples(4)
        batch_loader = _TinyDictBatchLoader(
            train_samples=samples,
            val_samples=samples,
            batch_size=4,
        )
        wrapper = _TinyLinearWrapper()
        ctrl = OptimizerFactory.create_adamw(
            model_parameters=wrapper.get_torch_module().parameters(),
            lr=1e-4,
            scheduler_type="cosine",
            epochs=3,
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=batch_loader,
            loss_engine=_ScriptedExplosionLossEngine(),
            optimizer=ctrl,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=Path(tmpdir) / "ckpts"),
            logger=_NoOpLogger(),
        )
        assert engine.safeguard is None
        summary = engine.train(epochs=3, device=torch.device("cpu"))
        assert "rollback_count" not in summary


# ==============================================================================
# 5. CLI BUILDER HELPERS (OPT-IN DEFAULT & PRESETS)
# ==============================================================================


def test_cli_helpers_opt_in_safeguard_and_dynamic_builders() -> None:
    """CLI helpers default to safeguard=None and build expected presets when opted in."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--scheduler", type=str, default="warmup_dynamic")
    parser.add_argument("--early-stopping-patience", type=int, default=None, dest="early_stopping_patience")
    parser.add_argument("--convergence-window", type=int, default=None, dest="convergence_window")
    add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=True)

    # Default: safeguard disabled (None)
    args_default = parser.parse_args([])
    assert build_safeguard_from_args(args_default) is None
    trigger = build_dynamic_trigger_from_args(args_default)
    assert isinstance(trigger, PowerLawGainTrigger)
    assert trigger.max_window == 45
    assert build_kill_switch_from_args(args_default) is None

    # Opt-in val_and_train + stop_below_min_lr
    args_optin = parser.parse_args(
        [
            "--warmup-epochs",
            "30",
            "--powerlaw-max-window",
            "0",
            "--stop-below-min-lr",
            "--safeguard-mode",
            "val_and_train",
        ]
    )
    trigger_uncapped = build_dynamic_trigger_from_args(args_optin)
    assert isinstance(trigger_uncapped, PowerLawGainTrigger)
    assert trigger_uncapped.max_window is None

    ks = build_kill_switch_from_args(args_optin)
    assert isinstance(ks, MinLRKillSwitch)

    sg = build_safeguard_from_args(args_optin)
    assert isinstance(sg, RollbackWeightSafeguard)
    assert isinstance(sg.policy, CompositeSafeguardPolicy)
    assert sg.policy.mode == "or"


def test_cli_helpers_budget_defaults_validation_and_builders() -> None:
    """Verify budget CLI flags, fail-fast validation, builders, audit lines, and resume helper."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--scheduler", type=str, default="warmup_dynamic")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        dest="early_stopping_patience",
    )
    parser.add_argument(
        "--convergence-window",
        type=int,
        default=None,
        dest="convergence_window",
    )
    parser.add_argument(
        "--stopping-min-epochs",
        type=int,
        default=0,
        dest="stopping_min_epochs",
    )
    add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=True)

    assert OPTIONAL_BUDGET_KEYS == frozenset(
        {
            "wall_clock_hours",
            "max_flops",
            "max_steps",
            "warmup_budget_ratio",
            "sync_cuda_timing",
            "flops_per_step",
        }
    )

    # 1. Defaults preserve epoch-based behavior and emit no extra budget audit lines
    args_default = parser.parse_args([])
    validate_budget_config(args_default)
    assert args_default.wall_clock_hours is None
    assert args_default.max_flops is None
    assert args_default.max_steps is None
    assert args_default.warmup_budget_ratio is None
    assert args_default.sync_cuda_timing is False
    assert args_default.flops_per_step == 0.0
    assert build_kill_switch_from_args(args_default) is None
    assert build_optimizer_budget_kwargs(args_default) == {"warmup_budget_ratio": None}
    assert build_engine_budget_kwargs(args_default) == {
        "sync_cuda_timing": False,
        "flops_per_step": 0.0,
    }
    default_audit = "\n".join(format_dynamic_and_safeguard_audit_lines(args_default))
    assert "wall_clock_hours" not in default_audit
    assert "max_flops" not in default_audit
    assert "max_steps" not in default_audit
    assert "warmup_budget_ratio" not in default_audit
    assert "sync_cuda_timing" not in default_audit
    assert "flops_per_step" not in default_audit

    # 2. Wall-clock + parallel flops-per-step + warmup-budget-ratio + MinLR + safeguard
    args_wc = parser.parse_args(
        [
            "--wall-clock-hours",
            "2.5",
            "--flops-per-step",
            "1.5e11",
            "--warmup-budget-ratio",
            "0.1",
            "--sync-cuda-timing",
            "--stop-below-min-lr",
            "--safeguard-mode",
            "val_only",
        ]
    )
    ks_wc = build_kill_switch_from_args(args_wc)
    assert isinstance(ks_wc, CompositeKillSwitch)
    assert len(ks_wc.kill_switches) == 2
    assert isinstance(ks_wc.kill_switches[0], MinLRKillSwitch)
    assert isinstance(ks_wc.kill_switches[1], WallClockKillSwitch)
    assert ks_wc.kill_switches[1].max_train_seconds == pytest.approx(9000.0)

    opt_kwargs_wc = build_optimizer_budget_kwargs(args_wc)
    eng_kwargs_wc = build_engine_budget_kwargs(args_wc)
    assert opt_kwargs_wc == {"warmup_budget_ratio": 0.1}
    assert eng_kwargs_wc == {"sync_cuda_timing": True, "flops_per_step": 1.5e11}

    model = nn.Linear(2, 2)
    ctrl_wc = OptimizerFactory.create(
        optimizer_type="lion",
        model_parameters=model.parameters(),
        lr=1e-4,
        scheduler_type="warmup_dynamic",
        epochs=args_wc.epochs,
        kill_switch=ks_wc,
        **opt_kwargs_wc,
    )
    assert ctrl_wc.scheduler is not None
    assert isinstance(ctrl_wc.scheduler.stages[0].budget, WallClockBudget)
    assert ctrl_wc.scheduler.stages[0].budget.max_train_seconds == pytest.approx(900.0)

    # Safeguard warmup protection must not derive 1000 epochs from sentinel epochs=10000
    sg_wc = build_safeguard_from_args(args_wc, total_epochs=10000)
    assert sg_wc is not None
    assert isinstance(sg_wc.policy, CompositeSafeguardPolicy)
    val_pol = sg_wc.policy.policies[1]
    assert isinstance(val_pol, ValSpikeSafeguardPolicy)
    assert val_pol.min_epochs == 0

    wc_audit = "\n".join(format_dynamic_and_safeguard_audit_lines(args_wc))
    assert "wall_clock_hours:" in wc_audit
    assert "warmup_budget_ratio:" in wc_audit
    assert "sync_cuda_timing:" in wc_audit
    assert "flops_per_step:" in wc_audit

    # 3. FLOPs budget + warmup-budget-ratio -> FLOPsKillSwitch & FLOPsBudget warmup/cosine
    args_flops = parser.parse_args(
        [
            "--scheduler",
            "warmup_cosine",
            "--max-flops",
            "1e14",
            "--flops-per-step",
            "1e11",
            "--warmup-budget-ratio",
            "0.2",
        ]
    )
    ks_flops = build_kill_switch_from_args(args_flops)
    assert isinstance(ks_flops, FLOPsKillSwitch)
    assert ks_flops.max_flops == pytest.approx(1e14)
    assert ks_flops.flops_per_step == pytest.approx(1e11)

    ctrl_flops = OptimizerFactory.create(
        optimizer_type="adamw",
        model_parameters=model.parameters(),
        lr=1e-4,
        scheduler_type="warmup_cosine",
        epochs=args_flops.epochs,
        kill_switch=ks_flops,
        **build_optimizer_budget_kwargs(args_flops),
    )
    assert ctrl_flops.scheduler is not None
    assert isinstance(ctrl_flops.scheduler.stages[0].budget, FLOPsBudget)
    assert isinstance(ctrl_flops.scheduler.stages[1].budget, FLOPsBudget)
    assert ctrl_flops.scheduler.stages[0].budget.max_flops == pytest.approx(2e13)
    assert ctrl_flops.scheduler.stages[1].budget.max_flops == pytest.approx(8e13)

    # 3b. Step budget + warmup-budget-ratio -> StepKillSwitch & StepBudget warmup/cosine
    args_steps = parser.parse_args(
        [
            "--scheduler",
            "warmup_cosine",
            "--max-steps",
            "28100",
            "--warmup-budget-ratio",
            "0.05",
            "--safeguard-mode",
            "val_and_train",
        ]
    )
    ks_steps = build_kill_switch_from_args(args_steps)
    assert isinstance(ks_steps, StepKillSwitch)
    assert ks_steps.max_steps == 28100

    ctrl_steps = OptimizerFactory.create(
        optimizer_type="lion",
        model_parameters=model.parameters(),
        lr=1e-4,
        min_lr=1e-6,
        scheduler_type="warmup_cosine",
        epochs=args_steps.epochs,
        kill_switch=ks_steps,
        **build_optimizer_budget_kwargs(args_steps),
    )
    assert ctrl_steps.scheduler is not None
    assert isinstance(ctrl_steps.scheduler.stages[0].budget, StepBudget)
    assert isinstance(ctrl_steps.scheduler.stages[1].budget, StepBudget)
    assert ctrl_steps.scheduler.stages[0].budget.max_steps == 1405
    assert ctrl_steps.scheduler.stages[1].budget.max_steps == 26695

    sg_steps = build_safeguard_from_args(args_steps, total_epochs=10000)
    assert sg_steps is not None
    assert sg_steps.min_steps == 1405
    assert sg_steps.min_train_seconds == 0.0
    assert sg_steps.stop_on_min_lr is False

    steps_audit = "\n".join(format_dynamic_and_safeguard_audit_lines(args_steps))
    assert "max_steps:                    28100" in steps_audit
    assert "warmup_budget_ratio:          0.05" in steps_audit

    # 4. Mutually exclusive CLI group rejects combining budget flags
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--wall-clock-hours", "1.0", "--max-flops", "1e12", "--flops-per-step", "1e9"]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(["--wall-clock-hours", "1.0", "--max-steps", "1000"])
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--max-flops", "1e12", "--flops-per-step", "1e9", "--max-steps", "1000"]
        )

    # 5. Exhaustive validation error matrix
    with pytest.raises(ValueError, match="Mutually exclusive compute stopping budgets"):
        validate_budget_config(
            {"wall_clock_hours": 1.0, "max_flops": 1e12, "flops_per_step": 1e9}
        )
    with pytest.raises(ValueError, match="Mutually exclusive compute stopping budgets"):
        validate_budget_config({"wall_clock_hours": 1.0, "max_steps": 1000})
    with pytest.raises(ValueError, match="Mutually exclusive compute stopping budgets"):
        validate_budget_config(
            {"max_flops": 1e12, "flops_per_step": 1e9, "max_steps": 1000}
        )
    with pytest.raises(ValueError, match="max_steps"):
        validate_budget_config({"max_steps": 0})
    with pytest.raises(ValueError, match="max_steps"):
        validate_budget_config({"max_steps": -100})
    with pytest.raises(ValueError, match="max_steps"):
        validate_budget_config({"max_steps": True})
    with pytest.raises(ValueError, match="max_steps"):
        validate_budget_config({"max_steps": 100.5})
    with pytest.raises(ValueError, match="wall_clock_hours"):
        validate_budget_config({"wall_clock_hours": 0.0})
    with pytest.raises(ValueError, match="wall_clock_hours"):
        validate_budget_config({"wall_clock_hours": float("nan")})
    with pytest.raises(ValueError, match="max_flops"):
        validate_budget_config({"max_flops": -10.0, "flops_per_step": 1.0})
    with pytest.raises(ValueError, match="max_flops requires flops_per_step > 0.0"):
        validate_budget_config({"max_flops": 1e12, "flops_per_step": 0.0})
    with pytest.raises(ValueError, match="warmup_budget_ratio"):
        validate_budget_config({"warmup_budget_ratio": 1.0})
    with pytest.raises(ValueError, match="warmup_budget_ratio"):
        validate_budget_config({"warmup_budget_ratio": 0.0})
    with pytest.raises(ValueError, match="Mutually exclusive warmup settings"):
        validate_budget_config({"warmup_epochs": 10, "warmup_budget_ratio": 0.1})
    with pytest.raises(ValueError, match="flops_per_step"):
        validate_budget_config({"flops_per_step": -1.0})
    with pytest.raises(ValueError, match="sync_cuda_timing"):
        validate_budget_config({"sync_cuda_timing": "yes"})

    # 6. restore_compute_telemetry helper delegates cleanly and ignores None
    class _DummyEngine:
        def __init__(self) -> None:
            self.restored: Optional[Dict[str, Any]] = None

        def load_compute_telemetry(self, payload: Dict[str, Any]) -> None:
            self.restored = payload

    dummy_engine = _DummyEngine()
    restore_compute_telemetry(dummy_engine, None)
    assert dummy_engine.restored is None
    restore_compute_telemetry(
        dummy_engine, {"elapsed_train_seconds": 12.5, "cumulative_flops": 3e9}
    )
    assert dummy_engine.restored == {
        "elapsed_train_seconds": 12.5,
        "cumulative_flops": 3e9,
    }


# ==============================================================================
# 6. CONDITIONAL EMPIRICAL REPLAY ON BS=16 AND BS=8 TELEMETRY (IF PRESENT)
# ==============================================================================


def test_empirical_replay_bs16_powerlaw_and_bs8_safeguard() -> None:
    """Replay PowerLawGainTrigger on BS=16 shelves and val_and_train safeguard on BS=16 & BS=8."""
    repo_root = Path(__file__).resolve().parents[1]
    base_dir = (
        repo_root
        / "results"
        / "TrainingAnalysis"
        / "ds_plasticity_temporal"
        / "uPDEt"
        / "uPDEt_BatchSize_Exp_WarmupPlateau"
    )
    bs16_csv = base_dir / "epochs_300_batch_16_lr_1e-4" / "batch_size_16" / "training_history.csv"
    bs8_csv = base_dir / "epochs_300_batch_8_lr_1e-4" / "batch_size_8" / "training_history.csv"
    if not bs16_csv.exists() or not bs8_csv.exists():
        pytest.skip("Empirical WarmupPlateau benchmark CSVs not present locally.")

    def _load_csv(path: Path) -> List[Dict[str, float]]:
        with open(path, "r", encoding="utf-8") as f:
            return [
                {
                    "epoch": int(row["epoch"]),
                    "train": float(row["train_loss_total"]),
                    "val": float(row["val_loss_total"]),
                    "lr": float(row["lr"]),
                }
                for row in csv.DictReader(f)
            ]

    # 1. Replay PowerLawGainTrigger independently per historical shelf on BS=16
    bs16_rows = _load_csv(bs16_csv)
    shelves = [(31, 140), (141, 186), (187, 232), (233, 279)]
    ideal_drops = [125, 165, 210, 258]
    trigger = PowerLawGainTrigger(
        horizon=20,
        min_gain_pct=5.0,
        consecutive=3,
        min_shelf_epochs=15,
        post_drop_skip=2,
        max_window=45,
    )
    detected_drops: List[int] = []
    for shelf_idx, (ep_start, ep_end) in enumerate(shelves):
        if shelf_idx > 0:
            trigger.reset_shelf()
        fired_ep: Optional[int] = None
        for row in bs16_rows:
            ep = int(row["epoch"])
            if ep_start <= ep <= ep_end:
                if trigger.evaluate(row["val"], row["train"]):
                    fired_ep = ep
                    break
        assert fired_ep is not None
        detected_drops.append(fired_ep)

    for det, ideal in zip(detected_drops, ideal_drops):
        assert abs(det - ideal) <= 6

    # 2. Replay val_and_train safeguard: 0 false positives on BS=16, catches BS=8 ep. 78
    def _make_policy() -> CompositeSafeguardPolicy:
        return CompositeSafeguardPolicy(
            [
                NumericalDivergencePolicy(),
                CompositeSafeguardPolicy(
                    [
                        ValSpikeSafeguardPolicy(
                            median_window=5, median_factor=2.0, best_factor=2.5, min_epochs=30
                        ),
                        TrainSpikeSafeguardPolicy(
                            median_window=5, median_factor=1.5, min_epochs=30
                        ),
                    ],
                    mode="and",
                ),
            ],
            mode="or",
        )

    pol_bs16 = _make_policy()
    best_val = float("inf")
    for row in bs16_rows:
        reason = pol_bs16.check_epoch(row["val"], row["train"], best_val, int(row["epoch"]))
        assert reason is None, f"Unexpected false positive on BS=16 ep {row['epoch']}: {reason}"
        best_val = min(best_val, row["val"])

    bs8_rows = _load_csv(bs8_csv)
    pol_bs8 = _make_policy()
    best_val = float("inf")
    first_trigger_ep: Optional[int] = None
    for row in bs8_rows:
        reason = pol_bs8.check_epoch(row["val"], row["train"], best_val, int(row["epoch"]))
        if reason is not None:
            first_trigger_ep = int(row["epoch"])
            break
        best_val = min(best_val, row["val"])
    assert first_trigger_ep == 78


def test_safeguard_wallclock_warmup_and_clamp_on_min_lr() -> None:
    """Verify time-based spike warmup suppression and stop_on_min_lr=False clamping."""
    policy = CompositeSafeguardPolicy(
        [
            NumericalDivergencePolicy(),
            CompositeSafeguardPolicy(
                [
                    ValSpikeSafeguardPolicy(
                        median_window=5,
                        median_factor=2.0,
                        best_factor=2.5,
                        min_epochs=0,
                    ),
                    TrainSpikeSafeguardPolicy(
                        median_window=5,
                        median_factor=1.5,
                        min_epochs=0,
                    ),
                ],
                mode="and",
            ),
        ],
        mode="or",
    )

    with pytest.raises(ValueError, match="min_train_seconds"):
        RollbackWeightSafeguard(policy=policy, min_train_seconds=-1.0)
    with pytest.raises(ValueError, match="min_train_seconds"):
        RollbackWeightSafeguard(policy=policy, min_train_seconds=float("nan"))
    with pytest.raises(ValueError, match="min_steps"):
        RollbackWeightSafeguard(policy=policy, min_steps=-1)
    with pytest.raises(ValueError, match="min_steps"):
        RollbackWeightSafeguard(policy=policy, min_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stop_on_min_lr"):
        RollbackWeightSafeguard(
            policy=policy,
            stop_on_min_lr="no",  # type: ignore[arg-type]
        )

    # Step-based spike warmup suppression mirrors time-based suppression
    sg_step_warmup = RollbackWeightSafeguard(
        policy=CompositeSafeguardPolicy(
            [
                NumericalDivergencePolicy(),
                CompositeSafeguardPolicy(
                    [
                        ValSpikeSafeguardPolicy(
                            median_window=5,
                            median_factor=2.0,
                            best_factor=2.5,
                            min_epochs=0,
                        ),
                        TrainSpikeSafeguardPolicy(
                            median_window=5,
                            median_factor=1.5,
                            min_epochs=0,
                        ),
                    ],
                    mode="and",
                ),
            ],
            mode="or",
        ),
        min_steps=500,
    )
    for ep in range(1, 5):
        assert (
            sg_step_warmup.check_epoch(
                val_loss=1.0,
                train_loss=1.0,
                best_val_loss=1.0,
                epoch=ep,
                elapsed_steps=100 * ep,
            )
            is None
        )
    # Spike suppressed while elapsed_steps < min_steps
    assert (
        sg_step_warmup.check_epoch(
            val_loss=5.0,
            train_loss=5.0,
            best_val_loss=1.0,
            epoch=5,
            elapsed_steps=450,
        )
        is None
    )
    # NaN still triggers during step warmup
    nan_step_reason = sg_step_warmup.check_epoch(
        val_loss=float("nan"),
        train_loss=1.0,
        best_val_loss=1.0,
        epoch=6,
        elapsed_steps=480,
    )
    assert nan_step_reason is not None and "numerical divergence" in nan_step_reason
    # Once elapsed_steps >= min_steps, spike triggers immediately
    spike_step_reason = sg_step_warmup.check_epoch(
        val_loss=5.0,
        train_loss=5.0,
        best_val_loss=1.0,
        epoch=7,
        elapsed_steps=500,
    )
    assert (
        spike_step_reason is not None
        and "ValSpike" in spike_step_reason
        and "TrainSpike" in spike_step_reason
    )

    sg = RollbackWeightSafeguard(
        policy=policy,
        lr_decay_factor=0.5,
        min_lr=1e-6,
        max_rollbacks=5,
        stop_on_min_lr=False,
        min_train_seconds=900.0,
    )

    # Seed healthy rolling history during time warmup (elapsed < 900s)
    for ep in range(1, 5):
        assert (
            sg.check_epoch(
                val_loss=1.0,
                train_loss=1.0,
                best_val_loss=1.0,
                epoch=ep,
                elapsed_train_seconds=100.0 * ep,
            )
            is None
        )

    # Huge simultaneous val+train spike is suppressed during time warmup
    assert (
        sg.check_epoch(
            val_loss=5.0,
            train_loss=5.0,
            best_val_loss=1.0,
            epoch=5,
            elapsed_train_seconds=500.0,
        )
        is None
    )

    # Numerical divergence (NaN) MUST still trigger during time warmup
    nan_reason = sg.check_epoch(
        val_loss=float("nan"),
        train_loss=1.0,
        best_val_loss=1.0,
        epoch=6,
        elapsed_train_seconds=600.0,
    )
    assert nan_reason is not None and "numerical divergence" in nan_reason

    # Once elapsed_train_seconds >= min_train_seconds, spike triggers immediately
    spike_reason = sg.check_epoch(
        val_loss=5.0,
        train_loss=5.0,
        best_val_loss=1.0,
        epoch=7,
        elapsed_train_seconds=900.0,
    )
    assert spike_reason is not None and "ValSpike" in spike_reason and "TrainSpike" in spike_reason

    # Rollback with stop_on_min_lr=False clamps LR at min_lr instead of raising StopIteration
    with tempfile.TemporaryDirectory(prefix="test_sg_clamp_") as tmp:
        model = nn.Linear(4, 2)
        ctrl = OptimizerFactory.create_adamw(
            model.parameters(),
            lr=1.5e-6,
            scheduler_type=None,
            epochs=5,
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=Path(tmp), keep_last_n=1)
        checkpointer.save(
            epoch=1,
            model=model,
            metrics={"loss_total": 1.0},
            is_best=True,
            **ctrl.get_state_dict(),
        )
        event = sg.execute_rollback(
            model=model,
            optimizer_controller=ctrl,
            checkpointer=checkpointer,
            device=torch.device("cpu"),
            epoch=7,
            reason=spike_reason,
        )
        assert event["old_lr"] == pytest.approx(1.5e-6)
        assert event["new_lr"] == pytest.approx(1e-6)
        assert ctrl.get_learning_rate() == pytest.approx(1e-6)


def test_cli_helpers_precision_and_wallclock_safeguard_wiring() -> None:
    """Verify float32_matmul_precision CLI/audit/validation and safeguard wiring."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--scheduler", type=str, default="warmup_cosine")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        dest="early_stopping_patience",
    )
    parser.add_argument(
        "--convergence-window",
        type=int,
        default=None,
        dest="convergence_window",
    )
    parser.add_argument(
        "--stopping-min-epochs",
        type=int,
        default=0,
        dest="stopping_min_epochs",
    )
    add_dynamic_scheduler_and_safeguard_args(parser, include_min_lr=True)

    # 1. Default precision is 'high' and wall-clock safeguard disables StopIteration on min_lr
    args = parser.parse_args(
        [
            "--wall-clock-hours",
            "18.0",
            "--warmup-budget-ratio",
            "0.05",
            "--safeguard-mode",
            "val_and_train",
        ]
    )
    assert args.float32_matmul_precision == "high"
    sg = build_safeguard_from_args(args, total_epochs=10000)
    assert sg is not None
    assert sg.stop_on_min_lr is False
    assert sg.min_train_seconds == pytest.approx(18.0 * 3600.0 * 0.05)

    # When --stop-below-min-lr is passed, safeguard enables StopIteration on min_lr
    args_stop = parser.parse_args(
        [
            "--stop-below-min-lr",
            "--safeguard-mode",
            "val_and_train",
            "--float32-matmul-precision",
            "highest",
        ]
    )
    sg_stop = build_safeguard_from_args(args_stop)
    assert sg_stop is not None
    assert sg_stop.stop_on_min_lr is True
    assert sg_stop.min_train_seconds == 0.0

    # Validation & CLI forwarding for precision
    with pytest.raises(ValueError, match="float32_matmul_precision"):
        validate_precision_config({"float32_matmul_precision": "invalid"})

    audit = "\n".join(format_dynamic_and_safeguard_audit_lines(args_stop))
    assert "float32_matmul_precision:     highest" in audit

    cmd: List[str] = []
    append_dynamic_and_safeguard_cli_args(cmd, {"float32_matmul_precision": "highest"})
    assert cmd == ["--float32-matmul-precision", "highest"]

    # apply_float32_matmul_precision applies cleanly and restores original precision
    prev_precision = torch.get_float32_matmul_precision()
    try:
        applied = apply_float32_matmul_precision(args_stop)
        assert applied == "highest"
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(prev_precision)

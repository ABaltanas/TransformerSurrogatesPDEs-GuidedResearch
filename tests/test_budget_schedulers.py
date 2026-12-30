"""Unit and integration tests for orthogonal staged LR scheduling and budgets."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

from src.training.budgets import (
    EpochBudget,
    FLOPsBudget,
    IndefiniteBudget,
    StepBudget,
    WallClockBudget,
)
from src.training.checkpoints import TorchCheckpointHandler
from src.training.engine import TrainingEngine
from src.training.interfaces import (
    BatchLoader,
    LossEngine,
    ModelWrapper,
    SafeguardPolicy,
    TelemetryLogger,
)
from src.training.loggers import CompositeTelemetryLogger, JsonMetricsLogger
from src.training.optimizers import (
    CompositeKillSwitch,
    FLOPsKillSwitch,
    Lion,
    MinLRKillSwitch,
    NaNOrDivergenceKillSwitch,
    OptimizerController,
    OptimizerFactory,
    StepKillSwitch,
    WallClockKillSwitch,
)
from src.training.safeguards import RollbackWeightSafeguard
from src.training.schedulers import (
    ConstantLRPolicy,
    CosineAnnealingPolicy,
    DynamicLRPolicy,
    DynamicLRScheduler,
    LinearLRPolicy,
    LRSchedulerStage,
    PlateauMetricTrigger,
    PowerLawGainTrigger,
    SequentialLRScheduler,
)


class _DummyWrapper(ModelWrapper):
    EXPECTED_BATCH_TYPE = dict

    def __init__(self) -> None:
        self.module = nn.Linear(4, 2)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {"y": self.module(batch["x"])}

    def get_torch_module(self) -> nn.Module:
        return self.module


class _DummyLoader(BatchLoader):
    BATCH_TYPE = dict

    def _collate_batch(self, samples: Any) -> Dict[str, Any]:
        return {
            "x": torch.stack([s["x"] for s in samples], dim=0),
            "targets": {"y": torch.stack([s["y"] for s in samples], dim=0)},
        }


class _DummyLoss(LossEngine):
    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        del batch
        loss = torch.mean((predictions["y"] - targets["y"]) ** 2)
        return loss, {"loss_total": float(loss.detach().item())}


class _SilentLogger(TelemetryLogger):
    def start_epoch(self, epoch: int, total_epochs: int, total_batches: int) -> None:
        del epoch, total_epochs, total_batches

    def update_batch(self, batch_idx: int, loss_val: float, lr: float) -> None:
        del batch_idx, loss_val, lr

    def end_epoch(
        self,
        epoch: int,
        total_epochs: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
    ) -> None:
        del epoch, total_epochs, train_metrics, val_metrics, lr

    def close(self) -> None:
        pass


def test_budgets_lifecycle_scaling_and_serialization() -> None:
    """Validate all five Budget implementations, scaled independence, and state."""
    with pytest.raises(ValueError):
        EpochBudget(0)
    with pytest.raises(ValueError):
        StepBudget(0)
    with pytest.raises(ValueError):
        WallClockBudget(0.0)
    with pytest.raises(ValueError):
        FLOPsBudget(-1.0)
    with pytest.raises(ValueError):
        FLOPsBudget(10.0, flops_per_step=-1.0)

    # EpochBudget
    eb = EpochBudget(10)
    assert eb.is_finite() and not eb.is_step_granular()
    eb.record_epoch()
    eb.record_epoch()
    assert eb.progress() == pytest.approx(0.2)
    eb_scaled = eb.scaled(0.5)
    assert eb_scaled.max_epochs == 5 and eb_scaled.elapsed_epochs == 0
    with pytest.raises(ValueError):
        eb.scaled(0.0)

    # StepBudget
    sb = StepBudget(4)
    assert sb.is_finite() and sb.is_step_granular()
    sb.record_step()
    sb.record_step()
    assert sb.progress() == pytest.approx(0.5)
    sb_copy = StepBudget(1)
    sb_copy.load_state_dict(sb.state_dict())
    assert sb_copy.max_steps == 4 and sb_copy.elapsed_steps == 2

    # WallClockBudget
    wb = WallClockBudget(10.0)
    wb.record_step(train_seconds=2.5)
    assert not wb.is_exhausted()
    assert wb.progress() == pytest.approx(0.25)
    wb.record_step(train_seconds=7.5)
    assert wb.is_exhausted()
    assert wb.progress() == pytest.approx(1.0)
    wb_scaled = wb.scaled(0.5)
    assert wb_scaled.max_train_seconds == pytest.approx(5.0)
    assert wb_scaled.elapsed_train_seconds == 0.0
    wb_restored = WallClockBudget(1.0)
    wb_restored.load_state_dict(wb.state_dict())
    assert wb_restored.elapsed_train_seconds == pytest.approx(10.0)
    with pytest.raises(ValueError):
        wb.record_step(train_seconds=-0.1)

    # FLOPsBudget fallback vs measured
    fb = FLOPsBudget(max_flops=100.0, flops_per_step=25.0)
    fb.record_step(flops=0.0)  # Uses fallback 25.0
    assert not fb.is_exhausted()
    assert fb.progress() == pytest.approx(0.25)
    fb.record_step(flops=75.0)  # Uses measured 75.0
    assert fb.cumulative_flops == pytest.approx(100.0)
    assert fb.is_exhausted()
    assert fb.progress() == pytest.approx(1.0)
    fb_scaled = fb.scaled(0.1)
    assert fb_scaled.max_flops == pytest.approx(10.0)
    assert fb_scaled.flops_per_step == pytest.approx(25.0)
    assert fb_scaled.cumulative_flops == 0.0
    fb_restored = FLOPsBudget(1.0)
    fb_restored.load_state_dict(fb.state_dict())
    assert fb_restored.cumulative_flops == pytest.approx(100.0)
    with pytest.raises(ValueError):
        fb.record_step(flops=-1.0)

    # IndefiniteBudget
    ib = IndefiniteBudget()
    assert not ib.is_finite() and not ib.is_step_granular()
    assert ib.progress() == 0.0 and not ib.is_exhausted()
    ib_scaled = ib.scaled(0.5)
    assert isinstance(ib_scaled, IndefiniteBudget) and ib_scaled is not ib


def test_lr_policies_and_stage_compatibility_matrix() -> None:
    """Validate policy curves, compatibility matrix enforcement, and lazy base_lrs."""
    opt = Lion([nn.Parameter(torch.ones(1))], lr=1e-4)

    with pytest.raises(ValueError, match="requires a finite Budget"):
        LRSchedulerStage(opt, LinearLRPolicy(0.1, 1.0), IndefiniteBudget())
    with pytest.raises(ValueError, match="requires a finite Budget"):
        LRSchedulerStage(opt, CosineAnnealingPolicy(1e-6), IndefiniteBudget())

    # ConstantLRPolicy and DynamicLRPolicy accept IndefiniteBudget
    stage_const = LRSchedulerStage(opt, ConstantLRPolicy(), IndefiniteBudget())
    assert stage_const.policy.requires_finite_budget() is False
    stage_dyn = LRSchedulerStage(
        opt,
        DynamicLRPolicy(trigger=PlateauMetricTrigger(patience=1)),
        IndefiniteBudget(),
    )
    assert stage_dyn.policy.requires_finite_budget() is False

    # Lazy handoff test: rollback during warmup lowers ceiling seen by Stage 2
    opt2 = Lion([nn.Parameter(torch.ones(1))], lr=1e-4)
    sched = SequentialLRScheduler(
        stages=[
            LRSchedulerStage(opt2, LinearLRPolicy(0.1, 1.0), StepBudget(10)),
            LRSchedulerStage(opt2, CosineAnnealingPolicy(1e-6), StepBudget(10)),
        ]
    )
    ctrl = OptimizerController(optimizer=opt2, scheduler=sched)
    assert ctrl.get_learning_rate() == pytest.approx(1e-5)
    for _ in range(5):
        ctrl.record_step_budget()
    mid_lr = ctrl.get_learning_rate()
    assert mid_lr == pytest.approx(5.5e-5)
    ctrl.apply_lr_override(mid_lr * 0.5, reset_scheduler_shelf=True)
    for _ in range(5):
        ctrl.record_step_budget()
    assert sched.active_stage_idx == 1
    assert sched.stages[1].base_lrs[0] == pytest.approx(5e-5)
    assert ctrl.get_learning_rate() == pytest.approx(5e-5)
    for _ in range(10):
        ctrl.record_step_budget()
    assert ctrl.get_learning_rate() == pytest.approx(1e-6)


def test_budget_kill_switches_and_factory_derivation() -> None:
    """Validate WallClockKillSwitch, FLOPsKillSwitch, Composite delegation, and Example B."""
    model = nn.Linear(2, 2)
    wc_ks = WallClockKillSwitch(max_train_seconds=36000.0)
    comp_ks = CompositeKillSwitch(
        [
            NaNOrDivergenceKillSwitch(max_loss=1e6, max_grad_norm=1e6),
            wc_ks,
            MinLRKillSwitch(min_lr=1e-6),
        ]
    )
    ctrl = OptimizerFactory.create_lion(
        model_parameters=model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
        min_lr=1e-6,
        scheduler_type="warmup_dynamic",
        warmup_budget_ratio=0.10,
        dynamic_trigger=PowerLawGainTrigger(),
        lr_decay_factor=0.5,
        kill_switch=comp_ks,
    )
    assert isinstance(ctrl.scheduler, SequentialLRScheduler)
    warmup_budget = ctrl.scheduler.stages[0].budget
    assert isinstance(warmup_budget, WallClockBudget)
    assert warmup_budget.max_train_seconds == pytest.approx(3600.0)
    # Must be independent instance from KillSwitch internal tracker
    assert warmup_budget is not wc_ks._budget

    ctrl.record_step_budget(train_seconds=18000.0)
    assert wc_ks.elapsed_seconds() == pytest.approx(18000.0)
    ctrl.epoch_step(0.5)
    ctrl.record_step_budget(train_seconds=18000.0)
    with pytest.raises(StopIteration, match="WallClockKillSwitch"):
        ctrl.epoch_step(0.4)

    # FLOPs example B
    flops_ks = FLOPsKillSwitch(max_flops=1e12, flops_per_step=2.5e11)
    ctrl_f = OptimizerFactory.create_adamw(
        model_parameters=model.parameters(),
        lr=1e-4,
        min_lr=1e-6,
        scheduler_type="warmup_cosine",
        warmup_budget_ratio=0.20,
        kill_switch=flops_ks,
    )
    assert isinstance(ctrl_f.scheduler, SequentialLRScheduler)
    assert isinstance(ctrl_f.scheduler.stages[0].budget, FLOPsBudget)
    assert isinstance(ctrl_f.scheduler.stages[1].budget, FLOPsBudget)
    assert ctrl_f.scheduler.stages[0].budget.max_flops == pytest.approx(2e11)
    assert ctrl_f.scheduler.stages[1].budget.max_flops == pytest.approx(8e11)

    for _ in range(4):
        ctrl_f.record_step_budget()
    assert flops_ks.cumulative_flops() == pytest.approx(1e12)
    with pytest.raises(StopIteration, match="FLOPsKillSwitch"):
        ctrl_f.epoch_step(0.3)

    # Ambiguous multiple budget kill switches must raise ValueError
    ambiguous_ks = CompositeKillSwitch(
        [WallClockKillSwitch(10.0), FLOPsKillSwitch(100.0)]
    )
    with pytest.raises(ValueError, match="Multiple budget kill switches"):
        OptimizerFactory.create_adamw(
            model_parameters=model.parameters(),
            scheduler_type="warmup_dynamic",
            warmup_budget_ratio=0.1,
            kill_switch=ambiguous_ks,
        )


def test_training_engine_with_flops_and_wall_clock_kill_switches() -> None:
    """End-to-end TrainingEngine execution exercising pure-step timing and FLOPs stopping."""
    torch.manual_seed(0)
    samples = [{"x": torch.randn(4), "y": torch.randn(2)} for _ in range(4)]

    with tempfile.TemporaryDirectory() as tmpdir:
        wrapper = _DummyWrapper()
        loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)
        flops_ks = FLOPsKillSwitch(max_flops=50.0, flops_per_step=10.0)
        ctrl = OptimizerFactory.create_lion(
            model_parameters=wrapper.get_torch_module().parameters(),
            lr=1e-3,
            scheduler_type="warmup_cosine",
            warmup_budget_ratio=0.20,
            kill_switch=flops_ks,
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=ctrl,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=Path(tmpdir) / "flops"),
            logger=_SilentLogger(),
            flops_per_step=10.0,
        )
        summary = engine.train(epochs=10, device=torch.device("cpu"))
        assert summary.get("early_stopped") is True
        assert "FLOPsKillSwitch" in str(summary.get("stop_reason"))
        assert summary["stopped_epoch"] == 3  # 2 steps/ep -> 60 FLOPs >= 50 FLOPs

    with tempfile.TemporaryDirectory() as tmpdir:
        wrapper = _DummyWrapper()
        loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)
        wc_ks = WallClockKillSwitch(max_train_seconds=1e-9)
        ctrl = OptimizerFactory.create_adamw(
            model_parameters=wrapper.get_torch_module().parameters(),
            lr=1e-3,
            scheduler_type="constant",
            kill_switch=wc_ks,
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=ctrl,
            checkpointer=TorchCheckpointHandler(checkpoint_dir=Path(tmpdir) / "wc"),
            logger=_SilentLogger(),
        )
        summary = engine.train(epochs=5, device=torch.device("cpu"))
        assert summary.get("early_stopped") is True
        assert "WallClockKillSwitch" in str(summary.get("stop_reason"))
        assert summary["stopped_epoch"] == 1
        assert wc_ks.elapsed_seconds() > 0.0


def test_dynamic_lr_scheduler_backward_compat_helper() -> None:
    """Backward-compatible DynamicLRScheduler helper returns SequentialLRScheduler."""
    opt = Lion([nn.Parameter(torch.ones(1))], lr=1e-4)
    sched = DynamicLRScheduler(
        optimizer=opt,
        trigger=PlateauMetricTrigger(patience=1),
        warmup_epochs=3,
    )
    assert isinstance(sched, SequentialLRScheduler)
    assert len(sched.stages) == 2
    assert isinstance(sched.stages[0].policy, LinearLRPolicy)
    assert isinstance(sched.stages[1].policy, DynamicLRPolicy)


def test_full_step_autograd_wall_clock_smoke() -> None:
    """Execute full zero_grad -> step -> record_step_budget -> epoch_step every step."""
    torch.manual_seed(0)
    model = nn.Linear(1, 1)
    x = torch.tensor([[1.0]])
    ks = CompositeKillSwitch(
        [
            NaNOrDivergenceKillSwitch(),
            WallClockKillSwitch(max_train_seconds=10.0),
        ]
    )
    ctrl = OptimizerFactory.create_lion(
        model_parameters=model.parameters(),
        lr=1e-4,
        scheduler_type="warmup_cosine",
        warmup_budget_ratio=0.25,
        kill_switch=ks,
    )
    stopped = False
    for _ in range(10):
        for _ in range(4):
            ctrl.zero_grad()
            loss = (model(x) ** 2).mean()
            ctrl.step(loss)
            ctrl.record_step_budget(train_seconds=0.5)
        try:
            ctrl.epoch_step(0.5)
        except StopIteration:
            stopped = True
            break
    assert stopped is True
    assert math.isclose(ctrl.get_learning_rate(), 1e-6, abs_tol=1e-12)


def test_epoch_warmup_cosine_analytic_parity() -> None:
    """Verify epoch warmup_cosine matches closed-form linear and cosine curves."""
    model = nn.Linear(1, 1)
    lr_max = 1e-4
    min_lr = 1e-6
    warmup_epochs = 10
    total_epochs = 100
    ctrl = OptimizerFactory.create_lion(
        model_parameters=model.parameters(),
        lr=lr_max,
        min_lr=min_lr,
        scheduler_type="warmup_cosine",
        epochs=total_epochs,
        warmup_epochs=warmup_epochs,
    )
    assert isinstance(ctrl.scheduler, SequentialLRScheduler)
    assert ctrl.scheduler.active_stage_idx == 0

    for epoch in range(1, total_epochs + 1):
        actual_lr = ctrl.epoch_step(metric=0.5)
        if epoch < warmup_epochs:
            assert ctrl.scheduler.active_stage_idx == 0
            expected_lr = lr_max * (0.1 + 0.9 * (epoch / float(warmup_epochs)))
        else:
            assert ctrl.scheduler.active_stage_idx == 1
            progress = (epoch - warmup_epochs) / float(total_epochs - warmup_epochs)
            expected_lr = min_lr + (lr_max - min_lr) * (
                0.5 * (1.0 + math.cos(math.pi * progress))
            )
        assert actual_lr == pytest.approx(expected_lr, abs=1e-12)

    assert ctrl.get_learning_rate() == pytest.approx(min_lr, abs=1e-12)


def test_wall_clock_warmup_checkpoint_resume_equivalence() -> None:
    """Verify mid-warmup checkpoint resume reproduces LRs, handoff, and stop epoch."""
    steps_per_epoch = 4
    dt_step = 0.5
    warmup_seconds = 10.0
    total_seconds = 30.0
    checkpoint_step = 10  # Mid-warmup at t = 5.0 s (epoch 3, step 2)

    def _build_controller() -> OptimizerController:
        model = nn.Linear(1, 1)
        params = list(model.parameters())
        opt = Lion(params, lr=1e-4, weight_decay=1e-4)
        scheduler = SequentialLRScheduler(
            stages=[
                LRSchedulerStage(
                    optimizer=opt,
                    policy=LinearLRPolicy(start_factor=0.1, end_factor=1.0),
                    budget=WallClockBudget(max_train_seconds=warmup_seconds),
                ),
                LRSchedulerStage(
                    optimizer=opt,
                    policy=DynamicLRPolicy(
                        trigger=PowerLawGainTrigger(
                            horizon=10,
                            min_gain_pct=5.0,
                            consecutive=2,
                            min_shelf_epochs=4,
                            max_window=10,
                        ),
                        factor=0.5,
                        min_lr=0.0,
                    ),
                    budget=IndefiniteBudget(),
                ),
            ]
        )
        kill_switch = CompositeKillSwitch(
            [
                NaNOrDivergenceKillSwitch(),
                WallClockKillSwitch(max_train_seconds=total_seconds),
            ]
        )
        return OptimizerController(
            optimizer=opt,
            scheduler=scheduler,
            kill_switch=kill_switch,
            parameters=params,
            use_amp=False,
        )

    def _run_until_stop(
        pause_at_step: int | None = None,
    ) -> Tuple[List[float], int | None, int | None, Dict[str, Any] | None]:
        ctrl = _build_controller()
        assert ctrl.scheduler is not None
        epoch_lrs: List[float] = []
        handoff_step: int | None = None
        prev_stage = ctrl.scheduler.active_stage_idx
        global_step = 0
        payload: Dict[str, Any] | None = None
        resumed = False

        for epoch in range(1, 40):
            for _ in range(steps_per_epoch):
                global_step += 1
                ctrl.record_step_budget(train_seconds=dt_step)
                assert ctrl.scheduler is not None
                if ctrl.scheduler.active_stage_idx > prev_stage and handoff_step is None:
                    handoff_step = global_step
                prev_stage = ctrl.scheduler.active_stage_idx

                if pause_at_step is not None and not resumed and global_step == pause_at_step:
                    payload = ctrl.get_state_dict()
                    ctrl = _build_controller()
                    ctrl.load_state(payload)
                    assert ctrl.scheduler is not None
                    prev_stage = ctrl.scheduler.active_stage_idx
                    resumed = True

            try:
                lr = ctrl.epoch_step(metric=0.5)
                epoch_lrs.append(lr)
            except StopIteration:
                epoch_lrs.append(ctrl.get_learning_rate())
                return epoch_lrs, handoff_step, epoch, payload

        return epoch_lrs, handoff_step, None, payload

    cont_lrs, cont_handoff, cont_stop, _ = _run_until_stop()
    res_lrs, res_handoff, res_stop, captured = _run_until_stop(
        pause_at_step=checkpoint_step
    )

    assert captured is not None
    assert cont_handoff == 20
    assert res_handoff == cont_handoff
    assert cont_stop == 15
    assert res_stop == cont_stop
    assert len(res_lrs) == len(cont_lrs)
    for lr_c, lr_r in zip(cont_lrs, res_lrs):
        assert lr_r == pytest.approx(lr_c, abs=1e-12)
    # Confirm DynamicLRPolicy reduced LR during Stage 2
    assert cont_lrs[-1] < 1e-4


def test_step_to_epoch_stage_handoff_no_off_by_one() -> None:
    """Verify StepBudget -> EpochBudget -> StepBudget preserves exact stage durations.

    When a step-granular stage exhausts on the last batch of an epoch, the
    subsequent epoch_step() must not prematurely consume an epoch of the newly
    activated epoch-granular stage. Conversely, when handoff occurs mid-epoch
    and the new stage executes batches in that epoch, epoch_step() must count it.
    """
    # Case A: Stage 0 exhausts on the exact last batch of epoch 2 (8 steps, 4/ep)
    opt = Lion([nn.Parameter(torch.ones(1))], lr=1e-3)
    sched = SequentialLRScheduler(
        stages=[
            LRSchedulerStage(opt, LinearLRPolicy(0.1, 1.0), StepBudget(8)),
            LRSchedulerStage(opt, ConstantLRPolicy(), EpochBudget(3)),
            LRSchedulerStage(opt, CosineAnnealingPolicy(min_lr=1e-5), StepBudget(20)),
        ]
    )
    ctrl = OptimizerController(optimizer=opt, scheduler=sched)

    step_lrs: List[float] = []
    for _epoch in range(1, 11):
        for _batch in range(4):
            ctrl.record_step_budget()
            step_lrs.append(ctrl.get_learning_rate())
        ctrl.epoch_step(0.5)

    # Steps 1..8: linear ramp up to 1e-3
    assert step_lrs[7] == pytest.approx(1e-3)
    # Steps 9..20 (epochs 3, 4, 5 — full 3 epochs): strictly constant at 1e-3
    assert all(lr == pytest.approx(1e-3) for lr in step_lrs[8:20])
    # Steps 21..40 (epochs 6..10 — full 20 steps): cosine decay down to 1e-5
    assert step_lrs[20] < 1e-3
    assert step_lrs[-1] == pytest.approx(1e-5, abs=1e-12)
    assert sched.is_finished()

    # Case B: Stage 0 exhausts mid-epoch (6 steps = ep 2 batch 2 of 4)
    opt_mid = Lion([nn.Parameter(torch.ones(1))], lr=1e-3)
    sched_mid = SequentialLRScheduler(
        stages=[
            LRSchedulerStage(opt_mid, LinearLRPolicy(0.1, 1.0), StepBudget(6)),
            LRSchedulerStage(opt_mid, ConstantLRPolicy(), EpochBudget(2)),
            LRSchedulerStage(opt_mid, CosineAnnealingPolicy(min_lr=1e-5), StepBudget(4)),
        ]
    )
    ctrl_mid = OptimizerController(optimizer=opt_mid, scheduler=sched_mid)
    for _epoch in range(1, 4):
        for _batch in range(4):
            ctrl_mid.record_step_budget()
        ctrl_mid.epoch_step(0.5)
    # Ep 2 had 2 batches in Stage 1 (counts as epoch 1 of 2), ep 3 counts as epoch 2 of 2
    assert sched_mid.active_stage_idx == 2


def test_parallel_compute_telemetry_wall_clock_jsonl_and_checkpoints() -> None:
    """A WallClockKillSwitch run with flops_per_step persists both counters to JSONL and checkpoints."""
    torch.manual_seed(0)
    samples = [{"x": torch.randn(4), "y": torch.randn(2)} for _ in range(4)]

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "wc_parallel"
        metrics_path = run_dir / "training_metrics.jsonl"
        wrapper = _DummyWrapper()
        loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)
        # 2 batches per epoch -> 250.0 FLOPs/epoch; force stop after epoch 1
        wc_ks = WallClockKillSwitch(max_train_seconds=1e-9)
        ctrl = OptimizerFactory.create_adamw(
            model_parameters=wrapper.get_torch_module().parameters(),
            lr=1e-3,
            scheduler_type="constant",
            kill_switch=wc_ks,
        )
        checkpointer = TorchCheckpointHandler(checkpoint_dir=run_dir)
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=ctrl,
            checkpointer=checkpointer,
            logger=JsonMetricsLogger(log_file=metrics_path),
            flops_per_step=125.0,
        )
        summary = engine.train(epochs=5, device=torch.device("cpu"))

        assert summary.get("early_stopped") is True
        assert summary["stopped_epoch"] == 1
        assert summary["elapsed_train_seconds"] > 0.0
        assert summary["cumulative_flops"] == pytest.approx(250.0)
        assert summary["elapsed_train_seconds"] == pytest.approx(wc_ks.elapsed_seconds())

        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(records) == 1
        assert records[0]["elapsed_train_seconds"] == pytest.approx(
            summary["elapsed_train_seconds"]
        )
        assert records[0]["cumulative_flops"] == pytest.approx(250.0)

        for ckpt_name in ("latest.pt", "best_model.pt"):
            ckpt = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
            assert ckpt["elapsed_train_seconds"] == pytest.approx(
                summary["elapsed_train_seconds"]
            )
            assert ckpt["cumulative_flops"] == pytest.approx(250.0)


def test_parallel_compute_telemetry_resume_continuity_and_legacy_fallback() -> None:
    """Resuming restores persisted counters and continues accumulating monotonically."""
    torch.manual_seed(0)
    samples = [{"x": torch.randn(4), "y": torch.randn(2)} for _ in range(4)]

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "resume_run"
        metrics_path = run_dir / "training_metrics.jsonl"
        loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)

        # Phase 1: epochs 1..2 (2 batches/epoch -> 4 steps -> 200.0 FLOPs)
        wrapper_1 = _DummyWrapper()
        ctrl_1 = OptimizerFactory.create_adamw(
            model_parameters=wrapper_1.get_torch_module().parameters(),
            lr=1e-3,
            scheduler_type="cosine",
            epochs=4,
        )
        ckpt_handler_1 = TorchCheckpointHandler(checkpoint_dir=run_dir)
        engine_1 = TrainingEngine(
            model_wrapper=wrapper_1,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=ctrl_1,
            checkpointer=ckpt_handler_1,
            logger=JsonMetricsLogger(log_file=metrics_path),
            flops_per_step=50.0,
        )
        summary_1 = engine_1.train(epochs=2, device=torch.device("cpu"))
        assert summary_1["cumulative_flops"] == pytest.approx(200.0)
        assert summary_1["elapsed_train_seconds"] > 0.0

        # Phase 2: resume epochs 3..4 from latest.pt
        wrapper_2 = _DummyWrapper()
        ckpt_handler_2 = TorchCheckpointHandler(checkpoint_dir=run_dir)
        latest_path = ckpt_handler_2.get_latest_checkpoint_path()
        assert latest_path is not None
        loaded = ckpt_handler_2.load_checkpoint(latest_path, wrapper_2.get_torch_module())
        ctrl_2 = OptimizerFactory.create_adamw(
            model_parameters=wrapper_2.get_torch_module().parameters(),
            lr=1e-3,
            scheduler_type="cosine",
            epochs=4,
        )
        ctrl_2.load_state(loaded, step_scheduler_to_epoch=2)
        engine_2 = TrainingEngine(
            model_wrapper=wrapper_2,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=ctrl_2,
            checkpointer=ckpt_handler_2,
            logger=JsonMetricsLogger(log_file=metrics_path),
            flops_per_step=50.0,
        )
        # Legacy checkpoint without telemetry keys leaves counters at 0.0
        engine_2.load_compute_telemetry({})
        assert engine_2.get_compute_telemetry() == {
            "elapsed_train_seconds": 0.0,
            "cumulative_flops": 0.0,
        }
        # Negative values are rejected
        with pytest.raises(ValueError, match="elapsed_train_seconds"):
            engine_2.load_compute_telemetry({"elapsed_train_seconds": -1.0})
        with pytest.raises(ValueError, match="cumulative_flops"):
            engine_2.load_compute_telemetry({"cumulative_flops": -5.0})

        engine_2.load_compute_telemetry(loaded)
        assert engine_2.elapsed_train_seconds == pytest.approx(
            summary_1["elapsed_train_seconds"]
        )
        assert engine_2.cumulative_flops == pytest.approx(200.0)

        summary_2 = engine_2.train(
            epochs=4,
            device=torch.device("cpu"),
            start_epoch=3,
            best_val_loss=ckpt_handler_2.get_best_val_loss(),
        )
        assert summary_2["elapsed_train_seconds"] > summary_1["elapsed_train_seconds"]
        assert summary_2["cumulative_flops"] == pytest.approx(400.0)

        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["epoch"] for r in records] == [1, 2, 3, 4]
        assert [r["cumulative_flops"] for r in records] == [
            pytest.approx(100.0),
            pytest.approx(200.0),
            pytest.approx(300.0),
            pytest.approx(400.0),
        ]
        times = [r["elapsed_train_seconds"] for r in records]
        assert all(times[i] < times[i + 1] for i in range(len(times) - 1))


def test_telemetry_logger_backward_compatibility_and_composite_forwarding() -> None:
    """Legacy 5-arg loggers work standalone and inside CompositeTelemetryLogger alongside JsonMetricsLogger."""
    torch.manual_seed(0)
    samples = [{"x": torch.randn(4), "y": torch.randn(2)} for _ in range(4)]

    class _LegacyFiveArgLogger(TelemetryLogger):
        def __init__(self) -> None:
            self.epochs: List[int] = []

        def start_epoch(self, epoch: int, total_epochs: int, total_batches: int) -> None:
            del epoch, total_epochs, total_batches

        def update_batch(self, batch_idx: int, loss_val: float, lr: float) -> None:
            del batch_idx, loss_val, lr

        def end_epoch(
            self,
            epoch: int,
            total_epochs: int,
            train_metrics: Dict[str, float],
            val_metrics: Dict[str, float],
            lr: float,
        ) -> None:
            del total_epochs, train_metrics, val_metrics, lr
            self.epochs.append(epoch)

        def close(self) -> None:
            pass

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "compat"
        metrics_path = run_dir / "training_metrics.jsonl"
        loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)

        # Direct legacy logger
        legacy_direct = _LegacyFiveArgLogger()
        wrapper_direct = _DummyWrapper()
        engine_direct = TrainingEngine(
            model_wrapper=wrapper_direct,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=OptimizerFactory.create_adamw(
                wrapper_direct.get_torch_module().parameters(),
                lr=1e-3,
                epochs=2,
            ),
            checkpointer=TorchCheckpointHandler(checkpoint_dir=run_dir / "direct"),
            logger=legacy_direct,
            flops_per_step=10.0,
        )
        engine_direct.train(epochs=2, device=torch.device("cpu"))
        assert legacy_direct.epochs == [1, 2]

        # Composite wrapping both legacy 5-arg logger and JsonMetricsLogger
        legacy_child = _LegacyFiveArgLogger()
        json_child = JsonMetricsLogger(log_file=metrics_path)
        wrapper_comp = _DummyWrapper()
        engine_comp = TrainingEngine(
            model_wrapper=wrapper_comp,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=OptimizerFactory.create_adamw(
                wrapper_comp.get_torch_module().parameters(),
                lr=1e-3,
                epochs=2,
            ),
            checkpointer=TorchCheckpointHandler(checkpoint_dir=run_dir / "comp"),
            logger=CompositeTelemetryLogger([legacy_child, json_child]),
            flops_per_step=25.0,
        )
        engine_comp.train(epochs=2, device=torch.device("cpu"))
        assert legacy_child.epochs == [1, 2]
        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(records) == 2
        assert records[-1]["cumulative_flops"] == pytest.approx(100.0)
        assert records[-1]["elapsed_train_seconds"] > 0.0


def test_compute_telemetry_monotonic_across_safeguard_rollback() -> None:
    """Compute telemetry counters stay monotonically non-decreasing across rollbacks."""
    torch.manual_seed(0)
    samples = [{"x": torch.randn(4), "y": torch.randn(2)} for _ in range(4)]

    class _OnceOnEpoch2Policy(SafeguardPolicy):
        def __init__(self) -> None:
            self.triggered = False

        def check_epoch(
            self,
            val_loss: float | None,
            train_loss: float | None,
            best_val_loss: float,
            epoch: int,
        ) -> str | None:
            del val_loss, train_loss, best_val_loss
            if epoch == 2 and not self.triggered:
                self.triggered = True
                return "Synthetic spike on epoch 2"
            return None

        def reset_after_rollback(self) -> None:
            pass

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "rollback_telemetry"
        metrics_path = run_dir / "training_metrics.jsonl"
        wrapper = _DummyWrapper()
        loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)
        safeguard = RollbackWeightSafeguard(
            policy=_OnceOnEpoch2Policy(),
            lr_decay_factor=0.5,
            max_rollbacks=3,
            min_lr=1e-6,
            restore_source="best",
        )
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=OptimizerFactory.create_adamw(
                wrapper.get_torch_module().parameters(),
                lr=1e-3,
                scheduler_type="constant",
                epochs=3,
            ),
            checkpointer=TorchCheckpointHandler(checkpoint_dir=run_dir),
            logger=JsonMetricsLogger(log_file=metrics_path),
            safeguard=safeguard,
            flops_per_step=30.0,
        )
        summary = engine.train(epochs=3, device=torch.device("cpu"))
        assert summary["rollback_count"] == 1
        assert summary["cumulative_flops"] == pytest.approx(180.0)

        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(records) == 3
        flops_series = [r["cumulative_flops"] for r in records]
        time_series = [r["elapsed_train_seconds"] for r in records]
        assert flops_series == [
            pytest.approx(60.0),
            pytest.approx(120.0),
            pytest.approx(180.0),
        ]
        assert time_series[0] < time_series[1] < time_series[2]


def test_step_kill_switch_scheduler_engine_and_grad_accum() -> None:
    """StepKillSwitch drives step-granular warmup_cosine, stops at budget, and resumes."""
    # 1. Validation rejects booleans, non-integers, and non-positive values
    with pytest.raises(ValueError, match="max_steps"):
        StepKillSwitch(max_steps=0)
    with pytest.raises(ValueError, match="max_steps"):
        StepKillSwitch(max_steps=-5)
    with pytest.raises(ValueError, match="max_steps"):
        StepKillSwitch(max_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_steps"):
        StepKillSwitch(max_steps=10.5)  # type: ignore[arg-type]

    # 2. Exact warmup + cosine budget partitioning and multiple-budget rejection
    model = nn.Linear(4, 2)
    ks_step = StepKillSwitch(max_steps=20)
    ctrl = OptimizerFactory.create(
        optimizer_type="lion",
        model_parameters=model.parameters(),
        lr=1e-4,
        min_lr=1e-6,
        scheduler_type="warmup_cosine",
        epochs=10000,
        kill_switch=ks_step,
        warmup_budget_ratio=0.1,
    )
    assert ctrl.scheduler is not None
    assert len(ctrl.scheduler.stages) == 2
    assert isinstance(ctrl.scheduler.stages[0].budget, StepBudget)
    assert isinstance(ctrl.scheduler.stages[1].budget, StepBudget)
    assert ctrl.scheduler.stages[0].budget.max_steps == 2
    assert ctrl.scheduler.stages[1].budget.max_steps == 18
    assert ctrl.get_learning_rate() == pytest.approx(1e-5)

    # Step through warmup (2 steps) and cosine (18 steps) -> exact min_lr at step 20
    for _ in range(2):
        ctrl.record_step_budget()
    assert ctrl.get_learning_rate() == pytest.approx(1e-4)
    assert ctrl.scheduler.active_stage_idx == 1

    for _ in range(18):
        ctrl.record_step_budget()
    assert ctrl.get_learning_rate() == pytest.approx(1e-6)
    assert ks_step.elapsed_steps() == 20
    with pytest.raises(StopIteration, match="StepKillSwitch triggered"):
        ctrl.epoch_step(0.5)

    # Conflicting budget kill switches in CompositeKillSwitch are rejected
    with pytest.raises(ValueError, match="Multiple budget kill switches"):
        OptimizerFactory.create_adamw(
            model.parameters(),
            lr=1e-4,
            scheduler_type="cosine",
            kill_switch=CompositeKillSwitch(
                [StepKillSwitch(max_steps=10), WallClockKillSwitch(max_train_seconds=60.0)]
            ),
        )

    # 3. End-to-end TrainingEngine with gradient_accumulation_steps=2 (2 effective steps/epoch)
    torch.manual_seed(0)
    samples = [{"x": torch.randn(4), "y": torch.randn(2)} for _ in range(8)]
    loader = _DummyLoader(train_samples=samples, val_samples=samples, batch_size=2)

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "step_budget_accum"
        wrapper = _DummyWrapper()
        ks_accum = StepKillSwitch(max_steps=6)
        ctrl_accum = OptimizerFactory.create_adamw(
            model_parameters=wrapper.get_torch_module().parameters(),
            lr=1e-4,
            min_lr=1e-6,
            scheduler_type="warmup_cosine",
            epochs=100,
            kill_switch=ks_accum,
            warmup_budget_ratio=0.17,  # round(6 * 0.17) = 1 warmup + 5 cosine = 6
        )
        assert ctrl_accum.scheduler is not None
        assert ctrl_accum.scheduler.stages[0].budget.max_steps == 1
        assert ctrl_accum.scheduler.stages[1].budget.max_steps == 5

        checkpointer = TorchCheckpointHandler(checkpoint_dir=run_dir)
        engine = TrainingEngine(
            model_wrapper=wrapper,
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=ctrl_accum,
            checkpointer=checkpointer,
            logger=JsonMetricsLogger(log_file=run_dir / "training_metrics.jsonl"),
            gradient_accumulation_steps=2,
        )
        summary = engine.train(epochs=10, device=torch.device("cpu"))
        assert summary.get("early_stopped") is True
        assert summary["stopped_epoch"] == 3
        assert summary["elapsed_steps"] == 6
        assert ks_accum.elapsed_steps() == 6
        assert ctrl_accum.get_learning_rate() == pytest.approx(1e-6)

        # Checkpoint persists elapsed_steps and kill_switch_state_dict cleanly
        latest_ckpt = torch.load(
            run_dir / "latest.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert latest_ckpt["elapsed_steps"] == 6
        ks_restored = StepKillSwitch(max_steps=1)
        ks_restored.load_state_dict(latest_ckpt["kill_switch_state_dict"])
        assert ks_restored.max_steps == 6
        assert ks_restored.elapsed_steps() == 6

        # load_compute_telemetry validates and restores elapsed_steps
        engine_resume = TrainingEngine(
            model_wrapper=_DummyWrapper(),
            batch_loader=loader,
            loss_engine=_DummyLoss(),
            optimizer=OptimizerFactory.create_adamw(
                _DummyWrapper().get_torch_module().parameters(),
                lr=1e-4,
                scheduler_type="constant",
                epochs=10,
            ),
            checkpointer=TorchCheckpointHandler(checkpoint_dir=run_dir),
            logger=JsonMetricsLogger(log_file=run_dir / "resume_metrics.jsonl"),
        )
        with pytest.raises(ValueError, match="elapsed_steps"):
            engine_resume.load_compute_telemetry({"elapsed_steps": -1})
        with pytest.raises(ValueError, match="elapsed_steps"):
            engine_resume.load_compute_telemetry({"elapsed_steps": True})
        engine_resume.load_compute_telemetry(latest_ckpt)
        assert engine_resume.elapsed_steps == 6



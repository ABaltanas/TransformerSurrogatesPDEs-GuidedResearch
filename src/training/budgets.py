"""Compute-budget strategy implementations for staged LR scheduling and stopping.

Provides orthogonal ``Budget`` implementations that track normalized progress
``[0.0, 1.0]`` across:
- ``EpochBudget``: discrete training epochs.
- ``StepBudget``: discrete optimizer steps.
- ``WallClockBudget``: pure accumulated training seconds (never wall timestamps).
- ``FLOPsBudget``: cumulative floating-point operations.
- ``IndefiniteBudget``: unbounded null-object budget for terminal stages.
"""

from __future__ import annotations

from typing import Any, Dict

from src.training.interfaces import Budget


class EpochBudget(Budget):
    """Discrete epoch-granular compute budget.

    Parameters
    ----------
    max_epochs : int
        Total epoch capacity for the stage (must be >= 1).

    Raises
    ------
    ValueError
        If ``max_epochs < 1``.
    """

    def __init__(self, max_epochs: int) -> None:
        if int(max_epochs) < 1:
            raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
        self.max_epochs: int = int(max_epochs)
        self.elapsed_epochs: int = 0

    def is_finite(self) -> bool:
        """Return True because epoch budgets are bounded."""
        return True

    def is_step_granular(self) -> bool:
        """Return False because progress advances only at epoch boundaries."""
        return False

    def progress(self) -> float:
        """Return elapsed epoch fraction clamped to ``[0.0, 1.0]``."""
        return min(1.0, float(self.elapsed_epochs) / float(self.max_epochs))

    def is_exhausted(self) -> bool:
        """Return True once ``elapsed_epochs >= max_epochs``."""
        return self.elapsed_epochs >= self.max_epochs

    def record_epoch(self) -> None:
        """Increment the completed epoch counter by one."""
        self.elapsed_epochs += 1

    def scaled(self, ratio: float) -> "EpochBudget":
        """Return an independent zero-elapsed ``EpochBudget`` scaled by ``ratio``.

        Parameters
        ----------
        ratio : float
            Positive multiplicative scaling factor (> 0.0).

        Returns
        -------
        EpochBudget
            New budget with ``max_epochs = max(1, int(round(max_epochs * ratio)))``.

        Raises
        ------
        ValueError
            If ``ratio <= 0.0``.
        """
        if ratio <= 0.0:
            raise ValueError(f"ratio must be > 0.0, got {ratio}")
        return EpochBudget(max_epochs=max(1, int(round(self.max_epochs * ratio))))

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable epoch budget state."""
        return {
            "max_epochs": self.max_epochs,
            "elapsed_epochs": self.elapsed_epochs,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore epoch budget counters from a checkpoint payload."""
        if "max_epochs" in state:
            max_epochs = int(state["max_epochs"])
            if max_epochs < 1:
                raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
            self.max_epochs = max_epochs
        if "elapsed_epochs" in state:
            self.elapsed_epochs = int(state["elapsed_epochs"])


class StepBudget(Budget):
    """Discrete optimizer-step-granular compute budget.

    Parameters
    ----------
    max_steps : int
        Total optimizer step capacity (must be >= 1).

    Raises
    ------
    ValueError
        If ``max_steps < 1``.
    """

    def __init__(self, max_steps: int) -> None:
        if int(max_steps) < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.max_steps: int = int(max_steps)
        self.elapsed_steps: int = 0

    def is_finite(self) -> bool:
        """Return True because step budgets are bounded."""
        return True

    def is_step_granular(self) -> bool:
        """Return True because progress advances on every optimizer step."""
        return True

    def progress(self) -> float:
        """Return elapsed step fraction clamped to ``[0.0, 1.0]``."""
        return min(1.0, float(self.elapsed_steps) / float(self.max_steps))

    def is_exhausted(self) -> bool:
        """Return True once ``elapsed_steps >= max_steps``."""
        return self.elapsed_steps >= self.max_steps

    def record_step(self, train_seconds: float = 0.0, flops: float = 0.0) -> None:
        """Increment the completed optimizer step counter by one."""
        del train_seconds, flops
        self.elapsed_steps += 1

    def scaled(self, ratio: float) -> "StepBudget":
        """Return an independent zero-elapsed ``StepBudget`` scaled by ``ratio``.

        Parameters
        ----------
        ratio : float
            Positive multiplicative scaling factor (> 0.0).

        Returns
        -------
        StepBudget
            New budget with ``max_steps = max(1, int(round(max_steps * ratio)))``.

        Raises
        ------
        ValueError
            If ``ratio <= 0.0``.
        """
        if ratio <= 0.0:
            raise ValueError(f"ratio must be > 0.0, got {ratio}")
        return StepBudget(max_steps=max(1, int(round(self.max_steps * ratio))))

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable step budget state."""
        return {
            "max_steps": self.max_steps,
            "elapsed_steps": self.elapsed_steps,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore step budget counters from a checkpoint payload."""
        if "max_steps" in state:
            max_steps = int(state["max_steps"])
            if max_steps < 1:
                raise ValueError(f"max_steps must be >= 1, got {max_steps}")
            self.max_steps = max_steps
        if "elapsed_steps" in state:
            self.elapsed_steps = int(state["elapsed_steps"])


class WallClockBudget(Budget):
    """Pure training wall-clock time budget.

    Accumulates only pure training durations passed to ``record_step`` rather
    than absolute wall timestamps, ensuring accurate pause/resume semantics and
    immunity to validation or checkpoint I/O overhead.

    Parameters
    ----------
    max_train_seconds : float
        Maximum accumulated training seconds (must be > 0.0).

    Raises
    ------
    ValueError
        If ``max_train_seconds <= 0.0``.
    """

    def __init__(self, max_train_seconds: float) -> None:
        if float(max_train_seconds) <= 0.0:
            raise ValueError(
                f"max_train_seconds must be > 0.0, got {max_train_seconds}"
            )
        self.max_train_seconds: float = float(max_train_seconds)
        self.elapsed_train_seconds: float = 0.0

    def is_finite(self) -> bool:
        """Return True because wall-clock budgets are bounded."""
        return True

    def is_step_granular(self) -> bool:
        """Return True because elapsed training time updates per optimizer step."""
        return True

    def progress(self) -> float:
        """Return normalized elapsed training progress clamped to ``[0.0, 1.0]``."""
        return min(1.0, self.elapsed_train_seconds / self.max_train_seconds)

    def is_exhausted(self) -> bool:
        """Return True once accumulated training time reaches capacity."""
        return self.elapsed_train_seconds >= self.max_train_seconds

    def record_step(self, train_seconds: float = 0.0, flops: float = 0.0) -> None:
        """Accumulate pure training time for one completed optimizer step.

        Parameters
        ----------
        train_seconds : float, default=0.0
            Non-negative pure training seconds measured for the step.
        flops : float, default=0.0
            Ignored by wall-clock budgets.

        Raises
        ------
        ValueError
            If ``train_seconds < 0.0``.
        """
        del flops
        if float(train_seconds) < 0.0:
            raise ValueError(f"train_seconds must be >= 0.0, got {train_seconds}")
        self.elapsed_train_seconds += float(train_seconds)

    def scaled(self, ratio: float) -> "WallClockBudget":
        """Return an independent zero-elapsed ``WallClockBudget`` scaled by ``ratio``.

        Parameters
        ----------
        ratio : float
            Positive multiplicative scaling factor (> 0.0).

        Returns
        -------
        WallClockBudget
            New independent budget with scaled ``max_train_seconds``.

        Raises
        ------
        ValueError
            If ``ratio <= 0.0``.
        """
        if ratio <= 0.0:
            raise ValueError(f"ratio must be > 0.0, got {ratio}")
        return WallClockBudget(
            max_train_seconds=self.max_train_seconds * float(ratio),
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable wall-clock budget state."""
        return {
            "max_train_seconds": self.max_train_seconds,
            "elapsed_train_seconds": self.elapsed_train_seconds,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore wall-clock budget counters from a checkpoint payload."""
        if "max_train_seconds" in state:
            max_sec = float(state["max_train_seconds"])
            if max_sec <= 0.0:
                raise ValueError(f"max_train_seconds must be > 0.0, got {max_sec}")
            self.max_train_seconds = max_sec
        if "elapsed_train_seconds" in state:
            self.elapsed_train_seconds = float(state["elapsed_train_seconds"])


class FLOPsBudget(Budget):
    """Cumulative FLOPs compute budget.

    Uses per-step measured ``flops`` passed to ``record_step`` when strictly
    positive; otherwise falls back to the configured ``flops_per_step`` value.

    Parameters
    ----------
    max_flops : float
        Maximum cumulative FLOPs capacity (must be > 0.0).
    flops_per_step : float, default=0.0
        Fallback per-step FLOPs estimate used when ``record_step`` receives
        ``flops <= 0.0`` (must be >= 0.0).

    Raises
    ------
    ValueError
        If ``max_flops <= 0.0`` or ``flops_per_step < 0.0``.
    """

    def __init__(
        self,
        max_flops: float,
        flops_per_step: float = 0.0,
    ) -> None:
        if float(max_flops) <= 0.0:
            raise ValueError(f"max_flops must be > 0.0, got {max_flops}")
        if float(flops_per_step) < 0.0:
            raise ValueError(f"flops_per_step must be >= 0.0, got {flops_per_step}")
        self.max_flops: float = float(max_flops)
        self.flops_per_step: float = float(flops_per_step)
        self.cumulative_flops: float = 0.0

    def is_finite(self) -> bool:
        """Return True because FLOPs budgets are bounded."""
        return True

    def is_step_granular(self) -> bool:
        """Return True because cumulative FLOPs advance on every optimizer step."""
        return True

    def progress(self) -> float:
        """Return normalized cumulative FLOPs progress clamped to ``[0.0, 1.0]``."""
        return min(1.0, self.cumulative_flops / self.max_flops)

    def is_exhausted(self) -> bool:
        """Return True once cumulative FLOPs reach capacity."""
        return self.cumulative_flops >= self.max_flops

    def record_step(self, train_seconds: float = 0.0, flops: float = 0.0) -> None:
        """Accumulate FLOPs for one completed optimizer step.

        Parameters
        ----------
        train_seconds : float, default=0.0
            Ignored by FLOPs budgets.
        flops : float, default=0.0
            Non-negative measured step FLOPs. When 0.0, ``self.flops_per_step``
            is accumulated instead.

        Raises
        ------
        ValueError
            If ``flops < 0.0``.
        """
        del train_seconds
        if float(flops) < 0.0:
            raise ValueError(f"flops must be >= 0.0, got {flops}")
        step_flops = float(flops) if float(flops) > 0.0 else self.flops_per_step
        self.cumulative_flops += step_flops

    def scaled(self, ratio: float) -> "FLOPsBudget":
        """Return an independent zero-elapsed ``FLOPsBudget`` scaled by ``ratio``.

        Parameters
        ----------
        ratio : float
            Positive multiplicative scaling factor (> 0.0).

        Returns
        -------
        FLOPsBudget
            New independent budget preserving ``flops_per_step`` with scaled
            ``max_flops``.

        Raises
        ------
        ValueError
            If ``ratio <= 0.0``.
        """
        if ratio <= 0.0:
            raise ValueError(f"ratio must be > 0.0, got {ratio}")
        return FLOPsBudget(
            max_flops=self.max_flops * float(ratio),
            flops_per_step=self.flops_per_step,
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable FLOPs budget state."""
        return {
            "max_flops": self.max_flops,
            "flops_per_step": self.flops_per_step,
            "cumulative_flops": self.cumulative_flops,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore FLOPs budget counters from a checkpoint payload."""
        if "max_flops" in state:
            max_flops = float(state["max_flops"])
            if max_flops <= 0.0:
                raise ValueError(f"max_flops must be > 0.0, got {max_flops}")
            self.max_flops = max_flops
        if "flops_per_step" in state:
            flops_per_step = float(state["flops_per_step"])
            if flops_per_step < 0.0:
                raise ValueError(
                    f"flops_per_step must be >= 0.0, got {flops_per_step}"
                )
            self.flops_per_step = flops_per_step
        if "cumulative_flops" in state:
            self.cumulative_flops = float(state["cumulative_flops"])


class IndefiniteBudget(Budget):
    """Null-object budget representing an unbounded terminal scheduling stage.

    Typically paired with ``DynamicLRPolicy`` or ``ConstantLRPolicy`` when
    training termination is delegated to external ``KillSwitch`` strategies.
    """

    def is_finite(self) -> bool:
        """Return False because an indefinite budget never terminates."""
        return False

    def is_step_granular(self) -> bool:
        """Return False because an indefinite budget does not track steps."""
        return False

    def progress(self) -> float:
        """Return 0.0 because progress over an unbounded span is undefined."""
        return 0.0

    def is_exhausted(self) -> bool:
        """Return False because an indefinite budget never exhausts."""
        return False

    def scaled(self, ratio: float) -> "IndefiniteBudget":
        """Return a new ``IndefiniteBudget`` instance.

        Parameters
        ----------
        ratio : float
            Positive scaling factor (> 0.0), validated for contract parity.

        Returns
        -------
        IndefiniteBudget
            New unbounded budget instance.

        Raises
        ------
        ValueError
            If ``ratio <= 0.0``.
        """
        if ratio <= 0.0:
            raise ValueError(f"ratio must be > 0.0, got {ratio}")
        return IndefiniteBudget()

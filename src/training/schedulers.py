"""Composable orthogonal LR policies, staged schedulers, and trigger strategies.

Implements the Strategy + Composite pattern for unit-agnostic learning rate
scheduling:
- ``LRReductionTrigger`` implementations evaluate epoch-level loss telemetry within
  the current constant-LR shelf and return ``True`` when the learning rate should
  be reduced (without mutating optimizer state).
- ``CompositeLRReductionTrigger`` composes arbitrary trigger trees using eager
  ``"or"`` and ``"and"`` boolean semantics.
- ``LRPolicy`` implementations define *what* curve or adaptive rule to apply
  (``LinearLRPolicy``, ``CosineAnnealingPolicy``, ``ConstantLRPolicy``,
  ``DynamicLRPolicy``), completely decoupled from ``torch.optim.lr_scheduler``.
- ``LRSchedulerStage`` pairs one ``LRPolicy`` with one ``Budget``, and
  ``SequentialLRScheduler`` chains an ordered sequence of stages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
from scipy import optimize
from torch.optim import Optimizer as TorchOptimizer

from src.training.budgets import EpochBudget, IndefiniteBudget
from src.training.interfaces import Budget, LRPolicy, LRReductionTrigger


class PowerLawGainTrigger(LRReductionTrigger):
    """Trigger LR reduction when projected power-law loss gain falls below threshold.

    Fits a convex, monotonic shifted power law directly to raw ``log(val_loss)``
    within the current constant-LR shelf using robust ``soft_l1`` nonlinear least
    squares with an exact analytic Jacobian:

        ``y(tau) = a - b * log(tau + t0)``,   ``b >= 0``, ``t0 >= 0.5``

    The projected fractional loss reduction over the next ``horizon`` epochs is:

        ``gain_pct = 100 * (1 - ((N - 1 + t0) / (N - 1 + horizon + t0)) ** b)``

    Triggers when ``gain_pct < min_gain_pct`` for ``consecutive`` consecutive epochs
    once at least ``min_shelf_epochs`` usable epochs have been collected in the shelf.

    Parameters
    ----------
    horizon : int, default=20
        Forward projection horizon ``H`` in epochs (must be >= 1).
    min_gain_pct : float, default=5.0
        Minimum projected percentage loss reduction over ``horizon`` epochs required
        to keep the current learning rate (must be >= 0.0).
    consecutive : int, default=3
        Number of consecutive epochs below ``min_gain_pct`` required to trigger (>= 1).
    min_shelf_epochs : int, default=15
        Minimum number of usable epochs in the current shelf (after ``post_drop_skip``)
        before fitting and evaluating projected gain (>= 4).
    post_drop_skip : int, default=2
        Transient epochs skipped immediately after an LR reduction before collecting
        shelf history. Not applied to Shelf 1 (immediately after warmup).
    max_window : Optional[int], default=45
        Maximum rolling length of shelf history used for the fit. ``None`` uses the
        full shelf history; if provided, must be >= ``min_shelf_epochs``.
    exp_tau : Optional[float], default=None
        Optional exponential recency decay constant in epochs applied to residuals.
        ``None`` uses uniform weights inside ``max_window``.
    f_scale : float, default=0.05
        Soft-L1 residual scale in log-loss units (~5% relative error transition).
    eps : float, default=1e-12
        Positive lower clamp applied inside ``math.log(max(val_loss, eps))``.
    """

    def __init__(
        self,
        horizon: int = 20,
        min_gain_pct: float = 5.0,
        consecutive: int = 3,
        min_shelf_epochs: int = 15,
        post_drop_skip: int = 2,
        max_window: Optional[int] = 45,
        exp_tau: Optional[float] = None,
        f_scale: float = 0.05,
        eps: float = 1e-12,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if min_gain_pct < 0.0:
            raise ValueError(f"min_gain_pct must be >= 0.0, got {min_gain_pct}")
        if consecutive < 1:
            raise ValueError(f"consecutive must be >= 1, got {consecutive}")
        if min_shelf_epochs < 4:
            raise ValueError(f"min_shelf_epochs must be >= 4, got {min_shelf_epochs}")
        if post_drop_skip < 0:
            raise ValueError(f"post_drop_skip must be >= 0, got {post_drop_skip}")
        if max_window is not None and max_window < min_shelf_epochs:
            raise ValueError(
                f"max_window ({max_window}) must be >= min_shelf_epochs "
                f"({min_shelf_epochs})"
            )
        if exp_tau is not None and exp_tau <= 0.0:
            raise ValueError(f"exp_tau must be > 0.0 when provided, got {exp_tau}")
        if f_scale <= 0.0:
            raise ValueError(f"f_scale must be > 0.0, got {f_scale}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}")

        self.horizon: int = int(horizon)
        self.min_gain_pct: float = float(min_gain_pct)
        self.consecutive: int = int(consecutive)
        self.min_shelf_epochs: int = int(min_shelf_epochs)
        self.post_drop_skip: int = int(post_drop_skip)
        self.max_window: Optional[int] = (
            int(max_window) if max_window is not None else None
        )
        self.exp_tau: Optional[float] = float(exp_tau) if exp_tau is not None else None
        self.f_scale: float = float(f_scale)
        self.eps: float = float(eps)

        self.is_first_shelf: bool = True
        self.skipped_epochs: int = 0
        self.shelf_history: List[float] = []
        self.below_threshold_count: int = 0
        self.last_projected_gain_pct: Optional[float] = None

    def _fit_projected_gain_pct(self, log_vals: np.ndarray) -> float:
        """Fit soft-L1 power law on ``log_vals`` and return projected gain (%)."""
        n = int(log_vals.shape[0])
        tau = np.arange(n, dtype=np.float64)

        if self.exp_tau is not None:
            weights = np.exp(-((n - 1.0) - tau) / self.exp_tau)
        else:
            weights = np.ones(n, dtype=np.float64)
        sqrt_w = np.sqrt(weights)

        # Weighted linear slope guard: flat or rising trend yields 0% projected gain
        w_sum = float(np.sum(weights))
        t_bar = float(np.sum(weights * tau) / w_sum)
        y_bar = float(np.sum(weights * log_vals) / w_sum)
        sxx = float(np.sum(weights * (tau - t_bar) ** 2))
        slope_w = float(
            np.sum(weights * (tau - t_bar) * (log_vals - y_bar)) / max(sxx, self.eps)
        )
        if slope_w >= 0.0:
            return 0.0

        def _residuals(params: np.ndarray) -> np.ndarray:
            a, b, t0 = params
            return sqrt_w * ((a - b * np.log(tau + t0)) - log_vals)

        def _jacobian(params: np.ndarray) -> np.ndarray:
            _, b, t0 = params
            inv_tt0 = 1.0 / (tau + t0)
            jac = np.empty((n, 3), dtype=np.float64)
            jac[:, 0] = sqrt_w
            jac[:, 1] = -sqrt_w * np.log(tau + t0)
            jac[:, 2] = -sqrt_w * (b * inv_tt0)
            return jac

        p0 = np.array(
            [float(log_vals[0]), max(0.05, -slope_w * 10.0), 10.0],
            dtype=np.float64,
        )
        try:
            res = optimize.least_squares(
                _residuals,
                x0=p0,
                jac=_jacobian,
                bounds=([-20.0, 0.0, 0.5], [20.0, 5.0, 500.0]),
                loss="soft_l1",
                f_scale=self.f_scale,
                ftol=1e-4,
                xtol=1e-4,
                max_nfev=250,
            )
            b, t0 = float(res.x[1]), float(res.x[2])
            ratio = (float(n - 1) + t0) / (float(n - 1 + self.horizon) + t0)
            return float((1.0 - (ratio**b)) * 100.0)
        except (RuntimeError, ValueError):
            return 0.0

    def evaluate(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float] = None,
    ) -> bool:
        """Record ``val_loss`` and return True if projected gain stalled."""
        del train_loss
        if val_loss is None or math.isnan(val_loss) or math.isinf(val_loss):
            return False

        if not self.is_first_shelf and self.skipped_epochs < self.post_drop_skip:
            self.skipped_epochs += 1
            return False

        self.shelf_history.append(float(val_loss))
        if (
            self.max_window is not None
            and len(self.shelf_history) > self.max_window
        ):
            self.shelf_history = self.shelf_history[-self.max_window :]

        if len(self.shelf_history) < self.min_shelf_epochs:
            return False

        log_vals = np.log(
            np.maximum(np.asarray(self.shelf_history, dtype=np.float64), self.eps)
        )
        gain_pct = self._fit_projected_gain_pct(log_vals)
        self.last_projected_gain_pct = gain_pct

        if gain_pct < self.min_gain_pct:
            self.below_threshold_count += 1
            return self.below_threshold_count >= self.consecutive

        self.below_threshold_count = 0
        return False

    def reset_shelf(self) -> None:
        """Clear shelf history and counters immediately after an LR reduction."""
        self.is_first_shelf = False
        self.skipped_epochs = 0
        self.shelf_history.clear()
        self.below_threshold_count = 0
        self.last_projected_gain_pct = None

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {
            "is_first_shelf": self.is_first_shelf,
            "skipped_epochs": self.skipped_epochs,
            "shelf_history": list(self.shelf_history),
            "below_threshold_count": self.below_threshold_count,
            "last_projected_gain_pct": self.last_projected_gain_pct,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "is_first_shelf" in state:
            self.is_first_shelf = bool(state["is_first_shelf"])
        if "skipped_epochs" in state:
            self.skipped_epochs = int(state["skipped_epochs"])
        if "shelf_history" in state and state["shelf_history"] is not None:
            hist = [float(v) for v in state["shelf_history"]]
            if self.max_window is not None:
                hist = hist[-self.max_window :]
            self.shelf_history = hist
        if "below_threshold_count" in state:
            self.below_threshold_count = int(state["below_threshold_count"])
        if "last_projected_gain_pct" in state:
            self.last_projected_gain_pct = state["last_projected_gain_pct"]


class PlateauMetricTrigger(LRReductionTrigger):
    """Classic point-wise best-metric plateau trigger usable inside composers.

    Parameters
    ----------
    patience : int, default=15
        Number of consecutive non-improving epochs tolerated before triggering (>= 0).
        Matches PyTorch ``ReduceLROnPlateau`` semantics (triggers when
        ``bad_epochs > patience``).
    threshold : float, default=5e-3
        Minimum improvement required to establish a new best metric (>= 0.0).
    threshold_mode : Literal["rel", "abs"], default="rel"
        Relative (``val < best * (1 - threshold)``) or absolute
        (``val < best - threshold``) comparison mode.
    post_drop_skip : int, default=0
        Optional transient epochs skipped after an LR reduction (>= 0).
    """

    def __init__(
        self,
        patience: int = 15,
        threshold: float = 5e-3,
        threshold_mode: Literal["rel", "abs"] = "rel",
        post_drop_skip: int = 0,
    ) -> None:
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        if threshold < 0.0:
            raise ValueError(f"threshold must be >= 0.0, got {threshold}")
        if threshold_mode not in ("rel", "abs"):
            raise ValueError(
                f"threshold_mode must be 'rel' or 'abs', got '{threshold_mode}'"
            )
        if post_drop_skip < 0:
            raise ValueError(f"post_drop_skip must be >= 0, got {post_drop_skip}")

        self.patience: int = int(patience)
        self.threshold: float = float(threshold)
        self.threshold_mode: Literal["rel", "abs"] = threshold_mode
        self.post_drop_skip: int = int(post_drop_skip)

        self.is_first_shelf: bool = True
        self.skipped_epochs: int = 0
        self.best_metric: Optional[float] = None
        self.bad_epochs: int = 0

    def _is_better(self, val: float, best: float) -> bool:
        """Return True if ``val`` improves upon ``best`` beyond ``threshold``."""
        if self.threshold_mode == "rel":
            return val < best * (1.0 - self.threshold)
        return val < best - self.threshold

    def evaluate(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float] = None,
    ) -> bool:
        """Record ``val_loss`` and return True once ``bad_epochs > patience``."""
        del train_loss
        if val_loss is None or math.isnan(val_loss) or math.isinf(val_loss):
            return False

        if not self.is_first_shelf and self.skipped_epochs < self.post_drop_skip:
            self.skipped_epochs += 1
            return False

        val = float(val_loss)
        if self.best_metric is None or self._is_better(val, self.best_metric):
            self.best_metric = val
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1
        return self.bad_epochs > self.patience

    def reset_shelf(self) -> None:
        """Reset plateau baseline and bad-epoch counter for the new LR shelf."""
        self.is_first_shelf = False
        self.skipped_epochs = 0
        self.best_metric = None
        self.bad_epochs = 0

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {
            "is_first_shelf": self.is_first_shelf,
            "skipped_epochs": self.skipped_epochs,
            "best_metric": self.best_metric,
            "bad_epochs": self.bad_epochs,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "is_first_shelf" in state:
            self.is_first_shelf = bool(state["is_first_shelf"])
        if "skipped_epochs" in state:
            self.skipped_epochs = int(state["skipped_epochs"])
        if "best_metric" in state:
            self.best_metric = state["best_metric"]
        if "bad_epochs" in state:
            self.bad_epochs = int(state["bad_epochs"])


class OLSConvergenceTrigger(LRReductionTrigger):
    """Rolling-window log-loss OLS slope / t-statistic trigger strategy.

    Parameters
    ----------
    window_size : int, default=15
        Number of recent shelf epochs in the rolling OLS window (must be >= 3).
    min_t_stat : Optional[float], default=1.8
        Minimum downward t-statistic required to consider descent statistically
        significant. Set to ``None`` to disable t-stat gating.
    min_decay_rate : Optional[float], default=None
        Optional minimum fractional log-loss decay rate per epoch (e.g. ``0.002`` =
        ``0.2%/epoch``). At least one of ``min_t_stat`` or ``min_decay_rate`` must
        be provided.
    consecutive : int, default=3
        Consecutive stalled epochs required to trigger (>= 1).
    post_drop_skip : int, default=2
        Transient epochs skipped after an LR reduction (>= 0).
    eps : float, default=1e-12
        Positive lower clamp inside ``math.log(max(val_loss, eps))``.
    """

    def __init__(
        self,
        window_size: int = 15,
        min_t_stat: Optional[float] = 1.8,
        min_decay_rate: Optional[float] = None,
        consecutive: int = 3,
        post_drop_skip: int = 2,
        eps: float = 1e-12,
    ) -> None:
        if window_size < 3:
            raise ValueError(f"window_size must be >= 3, got {window_size}")
        if min_t_stat is None and min_decay_rate is None:
            raise ValueError(
                "At least one of min_t_stat or min_decay_rate must be provided."
            )
        if min_decay_rate is not None and min_decay_rate < 0.0:
            raise ValueError(
                f"min_decay_rate must be >= 0.0, got {min_decay_rate}"
            )
        if consecutive < 1:
            raise ValueError(f"consecutive must be >= 1, got {consecutive}")
        if post_drop_skip < 0:
            raise ValueError(f"post_drop_skip must be >= 0, got {post_drop_skip}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}")

        self.window_size: int = int(window_size)
        self.min_t_stat: Optional[float] = (
            float(min_t_stat) if min_t_stat is not None else None
        )
        self.min_decay_rate: Optional[float] = (
            float(min_decay_rate) if min_decay_rate is not None else None
        )
        self.consecutive: int = int(consecutive)
        self.post_drop_skip: int = int(post_drop_skip)
        self.eps: float = float(eps)

        self._x_centered: np.ndarray = (
            np.arange(self.window_size, dtype=np.float64)
            - (self.window_size - 1) / 2.0
        )
        self._sxx: float = float(np.dot(self._x_centered, self._x_centered))

        self.is_first_shelf: bool = True
        self.skipped_epochs: int = 0
        self.history: List[float] = []
        self.below_threshold_count: int = 0
        self.last_t_stat: Optional[float] = None
        self.last_decay_rate: Optional[float] = None

    def evaluate(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float] = None,
    ) -> bool:
        """Record ``val_loss`` and return True when local OLS descent stalls."""
        del train_loss
        if val_loss is None or math.isnan(val_loss) or math.isinf(val_loss):
            return False

        if not self.is_first_shelf and self.skipped_epochs < self.post_drop_skip:
            self.skipped_epochs += 1
            return False

        self.history.append(float(val_loss))
        if len(self.history) > self.window_size:
            self.history = self.history[-self.window_size :]

        if len(self.history) < self.window_size:
            return False

        y = np.log(np.maximum(np.asarray(self.history, dtype=np.float64), self.eps))
        y_mean = float(y.mean())
        y_centered = y - y_mean
        slope = float(np.dot(self._x_centered, y_centered) / self._sxx)
        residuals = y_centered - slope * self._x_centered
        resid_std = math.sqrt(
            float(np.dot(residuals, residuals)) / max(1, self.window_size - 2)
        )
        se_slope = resid_std / math.sqrt(self._sxx)

        decay_rate = -slope
        if se_slope > self.eps:
            t_stat = -slope / se_slope
        else:
            t_stat = math.copysign(100.0, -slope) if abs(slope) > self.eps else 0.0

        self.last_decay_rate = decay_rate
        self.last_t_stat = t_stat

        stalled = False
        if self.min_t_stat is not None and t_stat < self.min_t_stat:
            stalled = True
        if self.min_decay_rate is not None and decay_rate < self.min_decay_rate:
            stalled = True

        if stalled:
            self.below_threshold_count += 1
            return self.below_threshold_count >= self.consecutive

        self.below_threshold_count = 0
        return False

    def reset_shelf(self) -> None:
        """Clear rolling window and streaks after an LR reduction."""
        self.is_first_shelf = False
        self.skipped_epochs = 0
        self.history.clear()
        self.below_threshold_count = 0
        self.last_t_stat = None
        self.last_decay_rate = None

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {
            "is_first_shelf": self.is_first_shelf,
            "skipped_epochs": self.skipped_epochs,
            "history": list(self.history),
            "below_threshold_count": self.below_threshold_count,
            "last_t_stat": self.last_t_stat,
            "last_decay_rate": self.last_decay_rate,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "is_first_shelf" in state:
            self.is_first_shelf = bool(state["is_first_shelf"])
        if "skipped_epochs" in state:
            self.skipped_epochs = int(state["skipped_epochs"])
        if "history" in state and state["history"] is not None:
            self.history = [float(v) for v in state["history"]][-self.window_size :]
        if "below_threshold_count" in state:
            self.below_threshold_count = int(state["below_threshold_count"])
        if "last_t_stat" in state:
            self.last_t_stat = state["last_t_stat"]
        if "last_decay_rate" in state:
            self.last_decay_rate = state["last_decay_rate"]


class CompositeLRReductionTrigger(LRReductionTrigger):
    """Boolean composer combining multiple ``LRReductionTrigger`` instances via OR/AND.

    All child triggers are evaluated eagerly on every epoch (never short-circuited)
    so every child keeps its internal rolling history and streak counters strictly
    synchronized. Supports arbitrary recursive nesting such as ``(A AND B) OR C``.

    Parameters
    ----------
    triggers : Sequence[LRReductionTrigger]
        Non-empty sequence of child trigger strategies.
    mode : Literal["or", "and"], default="or"
        Boolean reduction operator: ``"or"`` fires if any child fires; ``"and"``
        fires only if every child fires on the same epoch.
    """

    def __init__(
        self,
        triggers: Sequence[LRReductionTrigger],
        mode: Literal["or", "and"] = "or",
    ) -> None:
        trigger_list = list(triggers)
        if not trigger_list:
            raise ValueError("CompositeLRReductionTrigger requires at least one trigger.")
        if mode not in ("or", "and"):
            raise ValueError(f"mode must be 'or' or 'and', got '{mode}'")

        self.triggers: List[LRReductionTrigger] = trigger_list
        self.mode: Literal["or", "and"] = mode

    def evaluate(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float] = None,
    ) -> bool:
        """Eagerly evaluate all child triggers and combine via ``self.mode``."""
        results = [
            child.evaluate(val_loss, train_loss) for child in self.triggers
        ]
        return any(results) if self.mode == "or" else all(results)

    def reset_shelf(self) -> None:
        """Broadcast shelf reset to every child trigger."""
        for child in self.triggers:
            child.reset_shelf()

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable states for all composed child triggers."""
        return {
            "mode": self.mode,
            "triggers": [child.state_dict() for child in self.triggers],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore states for all composed child triggers when arity matches."""
        child_states = state.get("triggers")
        if isinstance(child_states, list) and len(child_states) == len(self.triggers):
            for child, child_state in zip(self.triggers, child_states):
                if isinstance(child_state, dict):
                    child.load_state_dict(child_state)


class StaticLRPolicy(LRPolicy, ABC):
    """Abstract base class for deterministic curves parameterized by progress.

    Subclasses define ``scale(progress)`` over normalized progress
    ``p in [0.0, 1.0]``. Because curves depend only on dimensionless progress,
    the same policy composes cleanly with epoch, step, wall-clock, or FLOPs
    budgets.
    """

    def requires_finite_budget(self) -> bool:
        """Return True because deterministic curves require a bounded budget."""
        return True

    @abstractmethod
    def scale(self, progress: float) -> float:
        """Return multiplicative LR scaling factor for normalized ``progress``.

        Parameters
        ----------
        progress : float
            Normalized stage progress clamped to ``[0.0, 1.0]``.

        Returns
        -------
        float
            Scalar multiplier applied to the stage baseline learning rates.
        """
        pass

    def _compute_lrs(
        self,
        base_lrs: List[float],
        progress: float,
    ) -> List[float]:
        """Compute scaled learning rates for all parameter groups."""
        factor = self.scale(progress)
        return [float(lr) * factor for lr in base_lrs]

    def on_activate(
        self,
        base_lrs: List[float],
        progress: float,
    ) -> Optional[List[float]]:
        """Apply the initial curve value at stage activation."""
        return self._compute_lrs(base_lrs, progress)

    def on_step(
        self,
        base_lrs: List[float],
        current_lrs: List[float],
        progress: float,
    ) -> Optional[List[float]]:
        """Evaluate the curve on step-granular budgets."""
        del current_lrs
        return self._compute_lrs(base_lrs, progress)

    def on_epoch(
        self,
        base_lrs: List[float],
        current_lrs: List[float],
        progress: float,
        val_loss: Optional[float] = None,
        train_loss: Optional[float] = None,
    ) -> Optional[List[float]]:
        """Evaluate the curve at epoch boundaries."""
        del current_lrs, val_loss, train_loss
        return self._compute_lrs(base_lrs, progress)


class LinearLRPolicy(StaticLRPolicy):
    """Linear multiplicative LR ramp from ``start_factor`` to ``end_factor``.

    Covers both linear warmup (e.g., ``start_factor=0.1, end_factor=1.0``) and
    linear decay (e.g., ``start_factor=1.0, end_factor=0.0``) over any finite
    ``Budget``.

    Parameters
    ----------
    start_factor : float, default=0.1
        Multiplicative LR factor at ``progress == 0.0`` (>= 0.0).
    end_factor : float, default=1.0
        Multiplicative LR factor at ``progress == 1.0`` (>= 0.0).

    Raises
    ------
    ValueError
        If ``start_factor < 0.0`` or ``end_factor < 0.0``.
    """

    def __init__(
        self,
        start_factor: float = 0.1,
        end_factor: float = 1.0,
    ) -> None:
        if float(start_factor) < 0.0:
            raise ValueError(f"start_factor must be >= 0.0, got {start_factor}")
        if float(end_factor) < 0.0:
            raise ValueError(f"end_factor must be >= 0.0, got {end_factor}")
        self.start_factor: float = float(start_factor)
        self.end_factor: float = float(end_factor)

    def scale(self, progress: float) -> float:
        """Linearly interpolate between ``start_factor`` and ``end_factor``."""
        p = min(1.0, max(0.0, float(progress)))
        return self.start_factor + (self.end_factor - self.start_factor) * p


class CosineAnnealingPolicy(StaticLRPolicy):
    """Unit-agnostic cosine annealing decay toward an absolute floor ``min_lr``.

    Maps ``progress in [0.0, 1.0]`` smoothly from ``base_lr`` down to
    ``min_lr`` using:

        ``lr(p) = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * p))``

    Parameters
    ----------
    min_lr : float, default=0.0
        Absolute minimum learning rate floor reached at ``progress == 1.0``
        (must be >= 0.0).

    Raises
    ------
    ValueError
        If ``min_lr < 0.0``.
    """

    def __init__(self, min_lr: float = 0.0) -> None:
        if float(min_lr) < 0.0:
            raise ValueError(f"min_lr must be >= 0.0, got {min_lr}")
        self.min_lr: float = float(min_lr)

    def scale(self, progress: float) -> float:
        """Return half-cosine decay factor in ``[0.0, 1.0]``."""
        p = min(1.0, max(0.0, float(progress)))
        return 0.5 * (1.0 + math.cos(math.pi * p))

    def _compute_lrs(
        self,
        base_lrs: List[float],
        progress: float,
    ) -> List[float]:
        """Interpolate each parameter group LR from ``base_lr`` to ``min_lr``."""
        factor = self.scale(progress)
        computed: List[float] = []
        for base_lr in base_lrs:
            base = float(base_lr)
            if base >= self.min_lr:
                computed.append(self.min_lr + (base - self.min_lr) * factor)
            else:
                computed.append(base)
        return computed


class ConstantLRPolicy(StaticLRPolicy):
    """Identity policy maintaining constant learning rates (``scale = 1.0``).

    Compatible with both finite budgets and ``IndefiniteBudget``.
    """

    def requires_finite_budget(self) -> bool:
        """Return False because constant LR works on indefinite stages."""
        return False

    def scale(self, progress: float) -> float:
        """Always return 1.0 regardless of progress."""
        del progress
        return 1.0


class DynamicLRPolicy(LRPolicy):
    """Adaptive LR policy driven by a composable ``LRReductionTrigger``.

    Evaluates completed-epoch metrics through ``self.trigger`` without holding
    any warmup scheduler or direct optimizer reference. Pairs naturally with
    ``IndefiniteBudget`` (or any finite ``Budget``) inside ``LRSchedulerStage``.

    Parameters
    ----------
    trigger : LRReductionTrigger
        Single or composite trigger deciding when to reduce the learning rate.
    factor : float, default=0.5
        Multiplicative LR decay factor applied on each reduction, in ``(0, 1)``.
    min_lr : float, default=0.0
        Lower LR clamp. Set to ``0.0`` when paired with ``MinLRKillSwitch`` so the
        LR can drop strictly below the stopping floor.
    cooldown : int, default=0
        Optional extra epochs after an LR reduction during which trigger
        evaluation is paused (>= 0).
    """

    def __init__(
        self,
        trigger: LRReductionTrigger,
        factor: float = 0.5,
        min_lr: float = 0.0,
        cooldown: int = 0,
    ) -> None:
        if not 0.0 < float(factor) < 1.0:
            raise ValueError(f"factor must be in (0, 1), got {factor}")
        if float(min_lr) < 0.0:
            raise ValueError(f"min_lr must be >= 0.0, got {min_lr}")
        if int(cooldown) < 0:
            raise ValueError(f"cooldown must be >= 0, got {cooldown}")

        self.trigger: LRReductionTrigger = trigger
        self.factor: float = float(factor)
        self.min_lr: float = float(min_lr)
        self.cooldown: int = int(cooldown)

        self.num_reductions: int = 0
        self.cooldown_remaining: int = 0

    def requires_finite_budget(self) -> bool:
        """Return False because dynamic policies support indefinite stages."""
        return False

    def on_epoch(
        self,
        base_lrs: List[float],
        current_lrs: List[float],
        progress: float,
        val_loss: Optional[float] = None,
        train_loss: Optional[float] = None,
    ) -> Optional[List[float]]:
        """Evaluate ``self.trigger`` and reduce learning rates when it fires."""
        del base_lrs, progress
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return None

        if self.trigger.evaluate(val_loss, train_loss):
            return self.force_reduce_lr(
                current_lrs=current_lrs,
                factor=self.factor,
                reason="trigger",
            )
        return None

    def force_reduce_lr(
        self,
        current_lrs: List[float],
        factor: Optional[float] = None,
        reason: str = "external",
    ) -> List[float]:
        """Multiply every learning rate by ``factor``, clamp, and reset shelf.

        Parameters
        ----------
        current_lrs : List[float]
            Currently active learning rates across parameter groups.
        factor : Optional[float], default=None
            Decay multiplier in ``(0, 1)``. Defaults to ``self.factor``.
        reason : str, default="external"
            Human-readable diagnostic source (e.g., ``"trigger"`` or ``"rollback"``).

        Returns
        -------
        List[float]
            Updated learning rates clamped at ``self.min_lr``.
        """
        del reason
        decay = self.factor if factor is None else float(factor)
        if not 0.0 < decay < 1.0:
            raise ValueError(f"factor must be in (0, 1), got {decay}")

        new_lrs = [max(self.min_lr, float(lr) * decay) for lr in current_lrs]
        self.num_reductions += 1
        self.reset_shelf()
        return new_lrs

    def reset_shelf(self) -> None:
        """Reset trigger shelf state and restart post-drop cooldown."""
        self.trigger.reset_shelf()
        self.cooldown_remaining = self.cooldown

    def on_lr_override(
        self,
        old_lr: float,
        new_lr: float,
        base_lrs: List[float],
        reset_shelf: bool = True,
    ) -> List[float]:
        """Optionally reset shelf buffers and rescale stage baseline LRs."""
        if reset_shelf:
            self.reset_shelf()
        return super().on_lr_override(
            old_lr=old_lr,
            new_lr=new_lr,
            base_lrs=base_lrs,
            reset_shelf=reset_shelf,
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable policy and trigger state for checkpoint resume."""
        return {
            "num_reductions": self.num_reductions,
            "cooldown_remaining": self.cooldown_remaining,
            "trigger": self.trigger.state_dict(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore policy and trigger state from a checkpoint dictionary."""
        self.num_reductions = int(state_dict.get("num_reductions", 0))
        self.cooldown_remaining = int(state_dict.get("cooldown_remaining", 0))
        trigger_state = state_dict.get("trigger")
        if isinstance(trigger_state, dict):
            self.trigger.load_state_dict(trigger_state)


class LRSchedulerStage:
    """Single scheduling phase pairing one ``LRPolicy`` with one ``Budget``.

    Captures optimizer ``base_lrs`` lazily upon first activation so handoffs
    between consecutive stages automatically inherit the active learning rate
    (including any reduction caused by rollback safeguards).

    Parameters
    ----------
    optimizer : TorchOptimizer
        PyTorch optimizer whose parameter group learning rates are scheduled.
    policy : LRPolicy
        Learning rate curve or adaptive reduction policy for this stage.
    budget : Budget
        Duration/progress budget controlling when this stage terminates.

    Raises
    ------
    ValueError
        If ``policy.requires_finite_budget()`` is True and ``budget.is_finite()``
        is False.
    """

    def __init__(
        self,
        optimizer: TorchOptimizer,
        policy: LRPolicy,
        budget: Budget,
    ) -> None:
        if policy.requires_finite_budget() and not budget.is_finite():
            raise ValueError(
                f"Policy {type(policy).__name__} requires a finite Budget, "
                f"but received {type(budget).__name__}."
            )
        self.optimizer: TorchOptimizer = optimizer
        self.policy: LRPolicy = policy
        self.budget: Budget = budget
        self.base_lrs: List[float] = []
        self.started: bool = False

    def _current_lrs(self) -> List[float]:
        """Read current learning rates from all optimizer parameter groups."""
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def _apply_lrs(self, new_lrs: List[float]) -> None:
        """Write updated learning rates across optimizer parameter groups."""
        for group, lr in zip(self.optimizer.param_groups, new_lrs):
            group["lr"] = float(lr)

    def activate(self) -> None:
        """Capture baseline learning rates and apply initial policy state once."""
        if self.started:
            return
        self.base_lrs = self._current_lrs()
        self.started = True
        new_lrs = self.policy.on_activate(
            base_lrs=self.base_lrs,
            progress=self.budget.progress(),
        )
        if new_lrs is not None:
            self._apply_lrs(new_lrs)

    def record_step(self, train_seconds: float = 0.0, flops: float = 0.0) -> None:
        """Record pure training telemetry on the stage budget."""
        self.budget.record_step(train_seconds=train_seconds, flops=flops)

    def step_batch(self) -> None:
        """Update learning rates when the stage budget is step-granular."""
        if not self.started:
            self.activate()
        if not self.budget.is_step_granular():
            return
        new_lrs = self.policy.on_step(
            base_lrs=self.base_lrs,
            current_lrs=self._current_lrs(),
            progress=self.budget.progress(),
        )
        if new_lrs is not None:
            self._apply_lrs(new_lrs)

    def step_epoch(
        self,
        val_loss: Optional[float] = None,
        train_loss: Optional[float] = None,
    ) -> None:
        """Advance epoch budget counter and evaluate the stage policy."""
        if not self.started:
            self.activate()
        self.budget.record_epoch()
        new_lrs = self.policy.on_epoch(
            base_lrs=self.base_lrs,
            current_lrs=self._current_lrs(),
            progress=self.budget.progress(),
            val_loss=val_loss,
            train_loss=train_loss,
        )
        if new_lrs is not None:
            self._apply_lrs(new_lrs)

    def on_lr_override(
        self,
        old_lr: float,
        new_lr: float,
        reset_shelf: bool = True,
    ) -> None:
        """Delegate an external LR override (e.g., rollback) to the policy."""
        if not self.started:
            self.activate()
        self.base_lrs = self.policy.on_lr_override(
            old_lr=old_lr,
            new_lr=new_lr,
            base_lrs=self.base_lrs,
            reset_shelf=reset_shelf,
        )

    def is_finished(self) -> bool:
        """Return True once this stage's budget is exhausted."""
        return self.budget.is_exhausted()

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable stage state including policy and budget."""
        return {
            "base_lrs": list(self.base_lrs),
            "started": self.started,
            "policy": self.policy.state_dict(),
            "budget": self.budget.state_dict(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore stage state, policy state, and budget counters."""
        if "base_lrs" in state_dict and state_dict["base_lrs"] is not None:
            self.base_lrs = [float(lr) for lr in state_dict["base_lrs"]]
        if "started" in state_dict:
            self.started = bool(state_dict["started"])
        policy_state = state_dict.get("policy")
        if isinstance(policy_state, dict):
            self.policy.load_state_dict(policy_state)
        budget_state = state_dict.get("budget")
        if isinstance(budget_state, dict):
            self.budget.load_state_dict(budget_state)


class SequentialLRScheduler:
    """Composite scheduler executing an ordered sequence of ``LRSchedulerStage``s.

    Activates ``stages[0]`` upon construction, forwards telemetry/stepping hooks
    to the currently active stage, and transitions automatically to the next
    stage as soon as the active stage budget is exhausted.

    Parameters
    ----------
    stages : Sequence[LRSchedulerStage]
        Non-empty ordered sequence of scheduling stages.

    Raises
    ------
    ValueError
        If ``stages`` is empty.
    """

    def __init__(self, stages: Sequence[LRSchedulerStage]) -> None:
        stage_list = list(stages)
        if not stage_list:
            raise ValueError("SequentialLRScheduler requires at least one stage.")
        self.stages: List[LRSchedulerStage] = stage_list
        self.active_stage_idx: int = 0
        self._skip_next_epoch_step: bool = False
        self.stages[0].activate()
        self._advance_if_finished()

    @property
    def active_stage(self) -> LRSchedulerStage:
        """Return the currently active ``LRSchedulerStage``."""
        return self.stages[self.active_stage_idx]

    def _advance_if_finished(self) -> None:
        """Advance sequentially through any exhausted stages and activate next."""
        while (
            self.stages[self.active_stage_idx].is_finished()
            and self.active_stage_idx + 1 < len(self.stages)
        ):
            self.active_stage_idx += 1
            self.stages[self.active_stage_idx].activate()

    def record_step(self, train_seconds: float = 0.0, flops: float = 0.0) -> None:
        """Record pure training telemetry on the active stage budget."""
        self._skip_next_epoch_step = False
        self.active_stage.record_step(train_seconds=train_seconds, flops=flops)

    def step_batch(self) -> None:
        """Step the active stage if step-granular and handle stage handoffs."""
        prev_idx = self.active_stage_idx
        self.active_stage.step_batch()
        self._advance_if_finished()
        if (
            self.active_stage_idx > prev_idx
            and not self.active_stage.budget.is_step_granular()
        ):
            # Newly entered epoch-granular / indefinite stage has executed zero
            # training steps in the current epoch; defer its first step_epoch()
            # unless subsequent batches run in the same epoch (which clear this).
            self._skip_next_epoch_step = True

    def step_epoch(
        self,
        val_loss: Optional[float] = None,
        train_loss: Optional[float] = None,
    ) -> None:
        """Step the active stage at an epoch boundary and handle stage handoffs."""
        if self._skip_next_epoch_step:
            self._skip_next_epoch_step = False
            return
        self.active_stage.step_epoch(val_loss=val_loss, train_loss=train_loss)
        self._advance_if_finished()

    def on_lr_override(
        self,
        old_lr: float,
        new_lr: float,
        reset_shelf: bool = True,
    ) -> None:
        """Forward an external LR override to the currently active stage."""
        self.active_stage.on_lr_override(
            old_lr=old_lr,
            new_lr=new_lr,
            reset_shelf=reset_shelf,
        )

    def is_finished(self) -> bool:
        """Return True when the final stage budget is exhausted."""
        return (
            self.active_stage_idx == len(self.stages) - 1
            and self.stages[-1].is_finished()
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable composite scheduler state."""
        return {
            "active_stage_idx": self.active_stage_idx,
            "skip_next_epoch_step": self._skip_next_epoch_step,
            "stages": [stage.state_dict() for stage in self.stages],
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore active stage index and per-stage state dictionaries."""
        stage_states = state_dict.get("stages")
        if isinstance(stage_states, list):
            if len(stage_states) != len(self.stages):
                raise ValueError(
                    f"Checkpoint contains {len(stage_states)} stage states, "
                    f"but scheduler has {len(self.stages)} stages."
                )
            for stage, stage_state in zip(self.stages, stage_states):
                if isinstance(stage_state, dict):
                    stage.load_state_dict(stage_state)
        if "active_stage_idx" in state_dict:
            idx = int(state_dict["active_stage_idx"])
            if not 0 <= idx < len(self.stages):
                raise ValueError(
                    f"active_stage_idx {idx} out of range for "
                    f"{len(self.stages)} stages."
                )
            self.active_stage_idx = idx
        self._skip_next_epoch_step = bool(state_dict.get("skip_next_epoch_step", False))


def DynamicLRScheduler(
    optimizer: TorchOptimizer,
    trigger: LRReductionTrigger,
    warmup_epochs: int = 30,
    start_factor: float = 0.1,
    factor: float = 0.5,
    min_lr: float = 0.0,
    cooldown: int = 0,
) -> SequentialLRScheduler:
    """Backward-compatible factory helper returning a ``SequentialLRScheduler``.

    Builds an optional linear warmup stage (when ``warmup_epochs > 0``) followed
    by an indefinite ``DynamicLRPolicy`` stage driven by ``trigger``.

    Parameters
    ----------
    optimizer : TorchOptimizer
        PyTorch optimizer whose parameter groups are scheduled.
    trigger : LRReductionTrigger
        Single or composite trigger deciding when to reduce the learning rate.
    warmup_epochs : int, default=30
        Duration of initial linear warmup in epochs (``0`` disables warmup).
    start_factor : float, default=0.1
        Starting multiplicative LR factor at epoch 0 of warmup, in ``(0, 1]``.
    factor : float, default=0.5
        Multiplicative LR decay factor applied on each reduction, in ``(0, 1)``.
    min_lr : float, default=0.0
        Lower LR clamp. Set to ``0.0`` when paired with ``MinLRKillSwitch``.
    cooldown : int, default=0
        Optional extra epochs after an LR reduction during which trigger
        evaluation is paused (>= 0).

    Returns
    -------
    SequentialLRScheduler
        Configured one- or two-stage sequential scheduler.
    """
    if int(warmup_epochs) < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")
    if not 0.0 < float(start_factor) <= 1.0:
        raise ValueError(f"start_factor must be in (0, 1], got {start_factor}")

    stages: List[LRSchedulerStage] = []
    if int(warmup_epochs) > 0:
        stages.append(
            LRSchedulerStage(
                optimizer=optimizer,
                policy=LinearLRPolicy(start_factor=start_factor, end_factor=1.0),
                budget=EpochBudget(max_epochs=int(warmup_epochs)),
            )
        )
    stages.append(
        LRSchedulerStage(
            optimizer=optimizer,
            policy=DynamicLRPolicy(
                trigger=trigger,
                factor=factor,
                min_lr=min_lr,
                cooldown=cooldown,
            ),
            budget=IndefiniteBudget(),
        )
    )
    return SequentialLRScheduler(stages=stages)

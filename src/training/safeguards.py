"""Composable anti-explosion safeguard policies and checkpoint rollback recovery.

Implements the Strategy + Composite pattern for automatic divergence recovery:
- ``SafeguardPolicy`` strategies inspect batch-level and epoch-level loss telemetry
  and return a diagnostic reason string when training has exploded or spiked.
- ``CompositeSafeguardPolicy`` composes arbitrary policy trees using eager ``"or"``
  and ``"and"`` boolean semantics (e.g., ``NumericalDivergence OR (ValSpike AND
  TrainSpike)``).
- ``RollbackWeightSafeguard`` coordinates checkpoint weight restoration, optimizer
  momentum cleanup, LR decay, scheduler shelf reset, and rollback-cap safety.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Literal, Optional, Sequence

import torch
import torch.nn as nn

from src.training.interfaces import CheckpointHandler, SafeguardPolicy


class NumericalDivergencePolicy(SafeguardPolicy):
    """Detect NaN, Inf, or runaway loss/gradient magnitudes per step or per epoch.

    Parameters
    ----------
    max_loss : float, default=1e6
        Maximum finite loss allowed before flagging divergence (must be > 0.0).
    max_grad_norm : Optional[float], default=None
        Optional upper bound on pre-clipping gradient norm. ``None`` disables
        gradient-norm rollback triggering.
    """

    def __init__(
        self,
        max_loss: float = 1e6,
        max_grad_norm: Optional[float] = None,
    ) -> None:
        if max_loss <= 0.0:
            raise ValueError(f"max_loss must be > 0.0, got {max_loss}")
        if max_grad_norm is not None and max_grad_norm <= 0.0:
            raise ValueError(
                f"max_grad_norm must be > 0.0 when provided, got {max_grad_norm}"
            )

        self.max_loss: float = float(max_loss)
        self.max_grad_norm: Optional[float] = (
            float(max_grad_norm) if max_grad_norm is not None else None
        )

    def check_step(self, loss_val: float, grad_norm: float) -> Optional[str]:
        """Flag NaN/Inf or excessive batch loss/gradient norm mid-epoch."""
        if math.isnan(loss_val) or math.isinf(loss_val):
            return f"Mid-epoch numerical divergence: batch loss is {loss_val}."
        if loss_val > self.max_loss:
            return (
                f"Mid-epoch loss explosion: batch loss {loss_val:.4e} "
                f"> max_loss {self.max_loss:.4e}."
            )
        if math.isnan(grad_norm) or math.isinf(grad_norm):
            return f"Mid-epoch gradient divergence: grad_norm is {grad_norm}."
        if self.max_grad_norm is not None and grad_norm > self.max_grad_norm:
            return (
                f"Mid-epoch gradient explosion: grad_norm {grad_norm:.4e} "
                f"> max_grad_norm {self.max_grad_norm:.4e}."
            )
        return None

    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
    ) -> Optional[str]:
        """Flag NaN/Inf or excessive epoch-level validation or training loss."""
        del best_val_loss
        for name, value in (("val_loss", val_loss), ("train_loss", train_loss)):
            if value is None:
                continue
            if math.isnan(value) or math.isinf(value):
                return f"Epoch {epoch} numerical divergence: {name} is {value}."
            if value > self.max_loss:
                return (
                    f"Epoch {epoch} loss explosion: {name} {value:.4e} "
                    f"> max_loss {self.max_loss:.4e}."
                )
        return None

    def reset_after_rollback(self) -> None:
        """Stateless policy: nothing to reset after rollback."""


class ValSpikeSafeguardPolicy(SafeguardPolicy):
    """Detect abnormal validation loss jumps relative to recent median or best loss.

    Spiked validation losses are never appended to the healthy rolling buffer so a
    single explosion cannot poison the reference median.

    Parameters
    ----------
    median_window : int, default=5
        Number of trailing healthy validation losses used for median reference (>= 2).
    median_factor : Optional[float], default=2.0
        Trigger if ``val_loss > median_factor * median(recent_healthy_vals)``
        (must be > 1.0 when provided).
    best_factor : Optional[float], default=2.5
        Trigger if ``val_loss > best_factor * best_val_loss`` (must be > 1.0 when
        provided). At least one of ``median_factor`` or ``best_factor`` must be set.
    min_epochs : int, default=0
        Warmup protection: epochs ``<= min_epochs`` record healthy history without
        triggering spike rollbacks (>= 0).
    """

    def __init__(
        self,
        median_window: int = 5,
        median_factor: Optional[float] = 2.0,
        best_factor: Optional[float] = 2.5,
        min_epochs: int = 0,
    ) -> None:
        if median_window < 2:
            raise ValueError(f"median_window must be >= 2, got {median_window}")
        if median_factor is None and best_factor is None:
            raise ValueError(
                "At least one of median_factor or best_factor must be provided."
            )
        if median_factor is not None and median_factor <= 1.0:
            raise ValueError(
                f"median_factor must be > 1.0, got {median_factor}"
            )
        if best_factor is not None and best_factor <= 1.0:
            raise ValueError(f"best_factor must be > 1.0, got {best_factor}")
        if min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {min_epochs}")

        self.median_window: int = int(median_window)
        self.median_factor: Optional[float] = (
            float(median_factor) if median_factor is not None else None
        )
        self.best_factor: Optional[float] = (
            float(best_factor) if best_factor is not None else None
        )
        self.min_epochs: int = int(min_epochs)
        self.history: List[float] = []

    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
    ) -> Optional[str]:
        """Evaluate whether ``val_loss`` spiked abnormally above healthy history."""
        del train_loss
        if val_loss is None or math.isnan(val_loss) or math.isinf(val_loss):
            return None

        val = float(val_loss)
        if epoch > self.min_epochs:
            if self.median_factor is not None and len(self.history) >= 2:
                ref_med = float(statistics.median(self.history))
                if ref_med > 0.0 and val > self.median_factor * ref_med:
                    return (
                        f"ValSpike at epoch {epoch}: val_loss {val:.4e} "
                        f"({val / ref_med:.2f}x recent median {ref_med:.4e} "
                        f"> {self.median_factor:.2f}x)."
                    )
            if (
                self.best_factor is not None
                and math.isfinite(best_val_loss)
                and best_val_loss > 0.0
                and val > self.best_factor * best_val_loss
            ):
                return (
                    f"ValSpike at epoch {epoch}: val_loss {val:.4e} "
                    f"({val / best_val_loss:.2f}x best {best_val_loss:.4e} "
                    f"> {self.best_factor:.2f}x)."
                )

        self.history.append(val)
        if len(self.history) > self.median_window:
            self.history = self.history[-self.median_window :]
        return None

    def reset_after_rollback(self) -> None:
        """Clear rolling validation history so post-rollback epochs start clean."""
        self.history.clear()

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {"history": list(self.history)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "history" in state and state["history"] is not None:
            self.history = [float(v) for v in state["history"]][-self.median_window :]


class TrainSpikeSafeguardPolicy(SafeguardPolicy):
    """Detect abnormal training loss jumps relative to recent healthy median.

    Designed for ``AND`` composition with ``ValSpikeSafeguardPolicy`` so isolated
    validation-only noise blips never cause false rollbacks, while genuine
    instabilities that spike both training and validation losses trigger immediately.

    Parameters
    ----------
    median_window : int, default=5
        Number of trailing healthy training losses used for median reference (>= 2).
    median_factor : float, default=1.5
        Trigger if ``train_loss > median_factor * median(recent_healthy_trains)``
        (must be > 1.0).
    min_epochs : int, default=0
        Warmup protection: epochs ``<= min_epochs`` record healthy history without
        triggering spike rollbacks (>= 0).
    """

    def __init__(
        self,
        median_window: int = 5,
        median_factor: float = 1.5,
        min_epochs: int = 0,
    ) -> None:
        if median_window < 2:
            raise ValueError(f"median_window must be >= 2, got {median_window}")
        if median_factor <= 1.0:
            raise ValueError(f"median_factor must be > 1.0, got {median_factor}")
        if min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {min_epochs}")

        self.median_window: int = int(median_window)
        self.median_factor: float = float(median_factor)
        self.min_epochs: int = int(min_epochs)
        self.history: List[float] = []

    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
    ) -> Optional[str]:
        """Evaluate whether ``train_loss`` spiked abnormally above healthy history."""
        del val_loss, best_val_loss
        if train_loss is None or math.isnan(train_loss) or math.isinf(train_loss):
            return None

        tr = float(train_loss)
        if epoch > self.min_epochs and len(self.history) >= 2:
            ref_med = float(statistics.median(self.history))
            if ref_med > 0.0 and tr > self.median_factor * ref_med:
                return (
                    f"TrainSpike at epoch {epoch}: train_loss {tr:.4e} "
                    f"({tr / ref_med:.2f}x recent median {ref_med:.4e} "
                    f"> {self.median_factor:.2f}x)."
                )

        self.history.append(tr)
        if len(self.history) > self.median_window:
            self.history = self.history[-self.median_window :]
        return None

    def reset_after_rollback(self) -> None:
        """Clear rolling training history so post-rollback epochs start clean."""
        self.history.clear()

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {"history": list(self.history)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "history" in state and state["history"] is not None:
            self.history = [float(v) for v in state["history"]][-self.median_window :]


class CompositeSafeguardPolicy(SafeguardPolicy):
    """Boolean composer combining multiple ``SafeguardPolicy`` instances via OR/AND.

    Evaluates all child policies eagerly on every step/epoch so sliding medians
    never desynchronize. Supports arbitrary recursive nesting such as:
    ``NumericalDivergence OR (ValSpike AND TrainSpike)``.

    Parameters
    ----------
    policies : Sequence[SafeguardPolicy]
        Non-empty sequence of child safeguard policies.
    mode : Literal["or", "and"], default="or"
        Boolean reduction operator: ``"or"`` triggers if any child triggers;
        ``"and"`` triggers only if every child triggers.
    """

    def __init__(
        self,
        policies: Sequence[SafeguardPolicy],
        mode: Literal["or", "and"] = "or",
    ) -> None:
        policy_list = list(policies)
        if not policy_list:
            raise ValueError("CompositeSafeguardPolicy requires at least one policy.")
        if mode not in ("or", "and"):
            raise ValueError(f"mode must be 'or' or 'and', got '{mode}'")

        self.policies: List[SafeguardPolicy] = policy_list
        self.mode: Literal["or", "and"] = mode

    def _combine(self, reasons: List[Optional[str]]) -> Optional[str]:
        """Combine child reason strings according to ``self.mode``."""
        active = [r for r in reasons if r is not None]
        if self.mode == "or":
            return " | ".join(active) if active else None
        if len(active) == len(self.policies):
            return " AND ".join(active)
        return None

    def check_step(self, loss_val: float, grad_norm: float) -> Optional[str]:
        """Eagerly evaluate ``check_step`` across all child policies."""
        reasons = [
            child.check_step(loss_val, grad_norm) for child in self.policies
        ]
        return self._combine(reasons)

    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
    ) -> Optional[str]:
        """Eagerly evaluate ``check_epoch`` across all child policies."""
        reasons = [
            child.check_epoch(val_loss, train_loss, best_val_loss, epoch)
            for child in self.policies
        ]
        return self._combine(reasons)

    def reset_after_rollback(self) -> None:
        """Broadcast post-rollback reset to every child policy."""
        for child in self.policies:
            child.reset_after_rollback()

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable states for all composed child policies."""
        return {
            "mode": self.mode,
            "policies": [child.state_dict() for child in self.policies],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore states for all composed child policies when arity matches."""
        child_states = state.get("policies")
        if isinstance(child_states, list) and len(child_states) == len(self.policies):
            for child, child_state in zip(self.policies, child_states):
                if isinstance(child_state, dict):
                    child.load_state_dict(child_state)


def _record_spike_history_only(
    policy: SafeguardPolicy,
    val_loss: Optional[float],
    train_loss: Optional[float],
) -> None:
    """Append healthy finite losses to spike-policy rolling buffers without triggering."""
    if isinstance(policy, ValSpikeSafeguardPolicy):
        if val_loss is not None and not math.isnan(val_loss) and not math.isinf(val_loss):
            policy.history.append(float(val_loss))
            if len(policy.history) > policy.median_window:
                policy.history = policy.history[-policy.median_window :]
    elif isinstance(policy, TrainSpikeSafeguardPolicy):
        if (
            train_loss is not None
            and not math.isnan(train_loss)
            and not math.isinf(train_loss)
        ):
            policy.history.append(float(train_loss))
            if len(policy.history) > policy.median_window:
                policy.history = policy.history[-policy.median_window :]


def _evaluate_policy_tree(
    policy: SafeguardPolicy,
    val_loss: Optional[float],
    train_loss: Optional[float],
    best_val_loss: float,
    epoch: int,
    suppress_spikes: bool = False,
) -> Optional[str]:
    """Evaluate a policy tree, optionally suppressing spike triggers during warmup.

    Numerical divergence policies (e.g., NaN/Inf/explosion) remain active even
    when ``suppress_spikes`` is True, while spike policies keep recording finite
    values into their rolling medians so reference statistics stay warm.
    """
    if not suppress_spikes:
        return policy.check_epoch(val_loss, train_loss, best_val_loss, epoch)
    if isinstance(policy, CompositeSafeguardPolicy):
        reasons = [
            _evaluate_policy_tree(
                child,
                val_loss,
                train_loss,
                best_val_loss,
                epoch,
                suppress_spikes=True,
            )
            for child in policy.policies
        ]
        return policy._combine(reasons)
    if isinstance(policy, (ValSpikeSafeguardPolicy, TrainSpikeSafeguardPolicy)):
        _record_spike_history_only(policy, val_loss, train_loss)
        return None
    return policy.check_epoch(val_loss, train_loss, best_val_loss, epoch)


class RollbackWeightSafeguard:
    """Automatic anti-explosion recovery manager coordinating checkpoint rollback.

    Injected optionally into ``TrainingEngine`` via Dependency Injection. When
    ``self.policy`` detects numerical divergence or an abnormal loss spike,
    ``execute_rollback()`` restores clean model weights (and optionally optimizer
    momentum state) from ``best_model.pt`` or ``latest.pt``, halves the active LR,
    resets the dynamic scheduler shelf, and guarantees termination via ``min_lr``
    and ``max_rollbacks``.

    Parameters
    ----------
    policy : SafeguardPolicy
        Single or composite policy detecting explosions / spikes.
    lr_decay_factor : float, default=0.5
        Multiplicative LR reduction applied immediately after restoring weights,
        in ``(0, 1)``.
    min_lr : float, default=1e-6
        Minimum LR floor. If post-rollback LR falls below ``min_lr``, raises
        ``StopIteration`` to stop training cleanly.
    max_rollbacks : int, default=5
        Hard maximum number of rollbacks permitted per run (>= 1). Exceeding this
        limit raises ``RuntimeError`` to prevent infinite recovery loops.
    restore_source : Literal["best", "latest"], default="best"
        Checkpoint restored on rollback: ``"best"`` reloads ``best_model.pt``;
        ``"latest"`` reloads the previous healthy ``latest.pt``.
    restore_optimizer_state : bool, default=True
        If True, also restores ``optimizer_state_dict`` and ``scaler_state_dict``
        from the checkpoint (wiping corrupted Lion ``exp_avg`` momentum buffers).
    stop_on_min_lr : bool, default=True
        If True, raises ``StopIteration`` when the post-rollback LR falls
        strictly below ``min_lr``. If False, clamps the post-rollback LR at
        ``min_lr`` and continues training (recommended for fixed wall-clock
        budget runs).
    min_train_seconds : float, default=0.0
        Time-based warmup protection in pure training seconds (>= 0.0). While
        ``elapsed_train_seconds < min_train_seconds``, spike policies keep
        recording rolling history without triggering rollbacks; numerical
        divergence policies remain active at all times.
    min_steps : int, default=0
        Step-based warmup protection in effective optimizer steps (>= 0). While
        ``elapsed_steps < min_steps``, spike policies keep recording rolling
        history without triggering rollbacks; numerical divergence policies
        remain active at all times.
    """

    def __init__(
        self,
        policy: SafeguardPolicy,
        lr_decay_factor: float = 0.5,
        min_lr: float = 1e-6,
        max_rollbacks: int = 5,
        restore_source: Literal["best", "latest"] = "best",
        restore_optimizer_state: bool = True,
        stop_on_min_lr: bool = True,
        min_train_seconds: float = 0.0,
        min_steps: int = 0,
    ) -> None:
        if not 0.0 < lr_decay_factor < 1.0:
            raise ValueError(
                f"lr_decay_factor must be in (0, 1), got {lr_decay_factor}"
            )
        if min_lr < 0.0:
            raise ValueError(f"min_lr must be >= 0.0, got {min_lr}")
        if max_rollbacks < 1:
            raise ValueError(f"max_rollbacks must be >= 1, got {max_rollbacks}")
        if restore_source not in ("best", "latest"):
            raise ValueError(
                f"restore_source must be 'best' or 'latest', got '{restore_source}'"
            )
        if not isinstance(stop_on_min_lr, bool):
            raise ValueError(
                f"stop_on_min_lr must be a boolean, got {stop_on_min_lr!r}"
            )
        min_train_sec_val = float(min_train_seconds)
        if not math.isfinite(min_train_sec_val) or min_train_sec_val < 0.0:
            raise ValueError(
                "min_train_seconds must be finite and >= 0.0, "
                f"got {min_train_seconds!r}"
            )
        if isinstance(min_steps, bool) or not isinstance(min_steps, int) or min_steps < 0:
            raise ValueError(
                f"min_steps must be an integer >= 0, got {min_steps!r}"
            )

        self.policy: SafeguardPolicy = policy
        self.lr_decay_factor: float = float(lr_decay_factor)
        self.min_lr: float = float(min_lr)
        self.max_rollbacks: int = int(max_rollbacks)
        self.restore_source: Literal["best", "latest"] = restore_source
        self.restore_optimizer_state: bool = bool(restore_optimizer_state)
        self.stop_on_min_lr: bool = stop_on_min_lr
        self.min_train_seconds: float = min_train_sec_val
        self.min_steps: int = int(min_steps)

        self.rollback_count: int = 0
        self.rollback_history: List[Dict[str, Any]] = []

    def check_step(self, loss_val: float, grad_norm: float) -> Optional[str]:
        """Delegate step-level explosion check to ``self.policy``."""
        return self.policy.check_step(loss_val, grad_norm)

    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
        elapsed_train_seconds: Optional[float] = None,
        elapsed_steps: Optional[int] = None,
    ) -> Optional[str]:
        """Delegate epoch-level check to ``self.policy`` with optional budget warmup.

        Parameters
        ----------
        val_loss : Optional[float]
            Validation loss for the completed epoch.
        train_loss : Optional[float]
            Training loss for the completed epoch.
        best_val_loss : float
            Lowest healthy validation loss recorded prior to this epoch.
        epoch : int
            1-indexed completed epoch index.
        elapsed_train_seconds : Optional[float], default=None
            Accumulated pure training seconds. When provided and strictly less
            than ``self.min_train_seconds``, spike policies are suppressed while
            numerical divergence checks stay active.
        elapsed_steps : Optional[int], default=None
            Accumulated effective optimizer steps. When provided and strictly
            less than ``self.min_steps``, spike policies are suppressed while
            numerical divergence checks stay active.

        Returns
        -------
        Optional[str]
            Diagnostic trigger reason string if rollback is required, else None.
        """
        suppress_time_spikes = (
            elapsed_train_seconds is not None
            and self.min_train_seconds > 0.0
            and float(elapsed_train_seconds) < self.min_train_seconds
        )
        suppress_step_spikes = (
            elapsed_steps is not None
            and self.min_steps > 0
            and int(elapsed_steps) < self.min_steps
        )
        suppress_spikes = suppress_time_spikes or suppress_step_spikes
        return _evaluate_policy_tree(
            self.policy,
            val_loss=val_loss,
            train_loss=train_loss,
            best_val_loss=best_val_loss,
            epoch=epoch,
            suppress_spikes=suppress_spikes,
        )

    def execute_rollback(
        self,
        model: nn.Module,
        optimizer_controller: Any,
        checkpointer: CheckpointHandler,
        device: torch.device,
        epoch: int,
        reason: str,
    ) -> Dict[str, Any]:
        """Restore healthy model + optimizer state, lower LR, and reset shelf.

        Parameters
        ----------
        model : nn.Module
            Active PyTorch model module whose corrupted weights will be replaced.
        optimizer_controller : Any
            Active ``OptimizerController`` managing optimizer and scheduler state.
        checkpointer : CheckpointHandler
            Checkpoint handler providing ``load_best`` / ``load_checkpoint``.
        device : torch.device
            Target hardware device for restored model and optimizer tensors.
        epoch : int
            1-indexed epoch where the explosion occurred.
        reason : str
            Diagnostic reason string reported by ``self.policy``.

        Returns
        -------
        Dict[str, Any]
            Structured rollback event summary containing ``epoch``, ``reason``,
            ``restored_epoch``, ``old_lr``, ``new_lr``, and ``rollback_index``.

        Raises
        ------
        RuntimeError
            If ``max_rollbacks`` is exhausted or no healthy checkpoint exists.
        StopIteration
            If the reduced learning rate falls strictly below ``self.min_lr``.
        """
        if self.rollback_count >= self.max_rollbacks:
            raise RuntimeError(
                f"RollbackWeightSafeguard exhausted max_rollbacks={self.max_rollbacks} "
                f"at epoch {epoch}. Last trigger: {reason}"
            )

        # Capture current active LR BEFORE restoring older optimizer_state_dict so LR
        # strictly decays even when restoring an earlier shelf's best_model.pt.
        old_lr = float(optimizer_controller.get_learning_rate())

        if self.restore_source == "best":
            target_path = checkpointer.get_best_checkpoint_path()
            if target_path is None or not target_path.exists():
                raise RuntimeError(
                    f"RollbackWeightSafeguard cannot restore 'best' checkpoint at "
                    f"epoch {epoch}: no best_model.pt exists yet. Trigger: {reason}"
                )
            checkpoint = checkpointer.load_best(model)
        else:
            target_path = checkpointer.get_latest_checkpoint_path()
            if target_path is None or not target_path.exists():
                raise RuntimeError(
                    f"RollbackWeightSafeguard cannot restore 'latest' checkpoint at "
                    f"epoch {epoch}: no latest.pt exists yet. Trigger: {reason}"
                )
            checkpoint = checkpointer.load_checkpoint(target_path, model)

        model.to(device)

        if self.restore_optimizer_state and hasattr(
            optimizer_controller, "restore_optimizer_only"
        ):
            optimizer_controller.restore_optimizer_only(checkpoint, device=device)

        new_lr = old_lr * self.lr_decay_factor
        if not self.stop_on_min_lr and self.min_lr > 0.0:
            new_lr = max(self.min_lr, new_lr)
        if hasattr(optimizer_controller, "apply_lr_override"):
            optimizer_controller.apply_lr_override(
                new_lr=new_lr,
                reset_scheduler_shelf=True,
            )
        else:
            for group in optimizer_controller._optimizer.param_groups:
                group["lr"] = new_lr

        self.policy.reset_after_rollback()
        self.rollback_count += 1

        event: Dict[str, Any] = {
            "rollback_index": self.rollback_count,
            "epoch": int(epoch),
            "restored_epoch": int(checkpoint.get("epoch", 0)),
            "restore_source": self.restore_source,
            "old_lr": old_lr,
            "new_lr": new_lr,
            "reason": reason,
        }
        self.rollback_history.append(event)

        if (
            self.stop_on_min_lr
            and self.min_lr > 0.0
            and new_lr < self.min_lr * (1.0 - 1e-9)
        ):
            raise StopIteration(
                f"RollbackWeightSafeguard stopping training after rollback #{self.rollback_count} "
                f"at epoch {epoch}: reduced LR {new_lr:.4e} dropped below min_lr "
                f"{self.min_lr:.4e}. Trigger: {reason}"
            )

        return event

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable safeguard state for checkpoint persistence."""
        return {
            "rollback_count": self.rollback_count,
            "rollback_history": list(self.rollback_history),
            "policy": self.policy.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore safeguard counters and child policy state from checkpoint."""
        if "rollback_count" in state:
            self.rollback_count = int(state["rollback_count"])
        if "rollback_history" in state and isinstance(state["rollback_history"], list):
            self.rollback_history = list(state["rollback_history"])
        if "policy" in state and isinstance(state["policy"], dict):
            self.policy.load_state_dict(state["policy"])

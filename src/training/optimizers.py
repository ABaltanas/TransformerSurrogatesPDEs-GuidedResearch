"""Optimization and learning rate schedule managers utilizing Bridge and Strategy patterns."""

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer as TorchOptimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    ReduceLROnPlateau,
    SequentialLR,
)

from src.training.interfaces import KillSwitch, LRReductionTrigger, Optimizer
from src.training.schedulers import DynamicLRScheduler, PowerLawGainTrigger


class Lion(TorchOptimizer):
    """Lion Optimizer (EvoLved Sign Momentum).

    Chen et al. (Google Brain, 2023): 'Symbolic Discovery of Optimization Algorithms'.
    Adheres strictly to the PyTorch Optimizer contract without external dependencies.

    Parameters
    ----------
    params : Iterable[nn.Parameter]
        Iterable of parameters to optimize or dicts defining parameter groups.
    lr : float, default=1e-4
        Learning rate.
    betas : Tuple[float, float], default=(0.9, 0.99)
        Coefficients for computing sign update and running average of gradients.
    weight_decay : float, default=0.0
        Decoupled weight decay coefficient.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[float]:
        """Execute a single optimization step.

        Parameters
        ----------
        closure : Optional[Callable], default=None
            A closure that reevaluates the model and returns the loss.

        Returns
        -------
        Optional[float]
            The evaluated loss if closure was provided.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Lion does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg = state["exp_avg"]

                if weight_decay != 0:
                    p.data.mul_(1.0 - lr * weight_decay)

                # Update = sign(beta1 * exp_avg + (1 - beta1) * grad)
                update = exp_avg.clone().mul_(beta1).add_(grad, alpha=1.0 - beta1).sign_()
                p.add_(update, alpha=-lr)

                # Momentum tracking = beta2 * exp_avg + (1 - beta2) * grad
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)

        return loss


class NaNOrDivergenceKillSwitch(KillSwitch):
    """Health & safety strategy detecting NaN/Inf values and loss or gradient explosions.

    Parameters
    ----------
    max_loss : float, default=1e6
        Upper loss threshold above which training is immediately aborted.
    max_grad_norm : Optional[float], default=1e6
        Upper gradient norm threshold above which training is immediately aborted.
    """

    def __init__(self, max_loss: float = 1e6, max_grad_norm: Optional[float] = 1e6) -> None:
        self.max_loss = max_loss
        self.max_grad_norm = max_grad_norm

    def check_step(self, loss_val: float, grad_norm: float) -> bool:
        """Evaluate step metrics; aborts immediately with RuntimeError if divergence detected.

        Parameters
        ----------
        loss_val : float
            Current batch loss value.
        grad_norm : float
            Computed gradient norm before clipping.

        Returns
        -------
        bool
            Always False if healthy; raises RuntimeError on failure.
        """
        if math.isnan(loss_val) or math.isinf(loss_val):
            raise RuntimeError(f"Training aborted by KillSwitch: Loss is NaN or Inf ({loss_val}).")
        if loss_val > self.max_loss:
            raise RuntimeError(
                f"Training aborted by KillSwitch: Loss {loss_val:.4e} exceeded threshold {self.max_loss:.4e}."
            )
        if self.max_grad_norm is not None:
            if math.isnan(grad_norm) or math.isinf(grad_norm):
                raise RuntimeError(f"Training aborted by KillSwitch: Grad norm is NaN or Inf ({grad_norm}).")
            if grad_norm > self.max_grad_norm:
                raise RuntimeError(
                    f"Training aborted by KillSwitch: Grad norm {grad_norm:.4e} exceeded threshold {self.max_grad_norm:.4e}."
                )
        return False

    def check_epoch(self, metric_val: Optional[float]) -> bool:
        """Evaluate epoch validation metric; aborts with RuntimeError if NaN/Inf/diverged.

        Parameters
        ----------
        metric_val : Optional[float]
            Validation metric for the completed epoch.

        Returns
        -------
        bool
            Always False if healthy; raises RuntimeError on failure.
        """
        if metric_val is not None:
            if math.isnan(metric_val) or math.isinf(metric_val):
                raise RuntimeError(f"Training aborted by KillSwitch: Validation metric is NaN or Inf ({metric_val}).")
            if metric_val > self.max_loss:
                raise RuntimeError(
                    f"Training aborted by KillSwitch: Validation metric {metric_val:.4e} exceeded threshold {self.max_loss:.4e}."
                )
        return False


class EarlyStoppingKillSwitch(KillSwitch):
    """Health & safety strategy monitoring validation metric improvement across a patience window.

    Parameters
    ----------
    patience : int, default=10
        Number of epochs without metric improvement before early stopping triggers.
    min_delta : float, default=1e-4
        Minimum change in metric to qualify as an improvement.
    mode : str, default='min'
        'min' if smaller metric is better (e.g. loss); 'max' if larger metric is better.
    min_epochs : int, default=0
        Minimum number of completed epochs before early stopping is allowed to trigger
        (protects learning-rate warmup phase). Best metric is still tracked during warmup.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
        min_epochs: int = 0,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0.0, got {min_delta}")
        if mode not in ("min", "max"):
            raise ValueError(f"Mode must be 'min' or 'max', got '{mode}'")
        if min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {min_epochs}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.min_epochs = int(min_epochs)
        self.best_metric: Optional[float] = None
        self.wait_count: int = 0
        self.epochs_seen: int = 0

    def check_step(self, loss_val: float, grad_norm: float) -> bool:
        """Step check: early stopping only inspects epoch-level metrics."""
        return False

    def check_epoch(self, metric_val: Optional[float]) -> bool:
        """Evaluate epoch validation metric; raises StopIteration when patience is exceeded.

        Parameters
        ----------
        metric_val : Optional[float]
            Validation metric for the completed epoch.

        Returns
        -------
        bool
            Always False if healthy; raises StopIteration when patience exhausted.
        """
        if metric_val is None:
            return False

        self.epochs_seen += 1

        if self.best_metric is None:
            self.best_metric = metric_val
            self.wait_count = 0
            return False

        if self.mode == "min":
            improved = metric_val < (self.best_metric - self.min_delta)
        else:
            improved = metric_val > (self.best_metric + self.min_delta)

        if improved:
            self.best_metric = metric_val
            self.wait_count = 0
        elif self.epochs_seen <= self.min_epochs:
            self.wait_count = 0
        else:
            self.wait_count += 1
            if self.wait_count >= self.patience:
                raise StopIteration(
                    f"Early stopping triggered by KillSwitch: No improvement for {self.wait_count} epochs."
                )
        return False

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {
            "best_metric": self.best_metric,
            "wait_count": self.wait_count,
            "epochs_seen": self.epochs_seen,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "best_metric" in state:
            self.best_metric = state["best_metric"]
        if "wait_count" in state:
            self.wait_count = int(state["wait_count"])
        if "epochs_seen" in state:
            self.epochs_seen = int(state["epochs_seen"])


class ConvergenceRateKillSwitch(KillSwitch):
    """Stopping strategy monitoring log-loss fractional decay rate over a rolling window.

    Fits an ordinary least-squares (OLS) linear trend to ``log(max(metric_val, eps))``
    across the most recent ``window_size`` epochs. The negated slope approximates the
    scale-invariant fractional decrease per epoch (e.g. ``0.002`` = ``0.2%/epoch``).
    Raises ``StopIteration`` once the decay rate remains below ``min_rate`` for
    ``patience`` consecutive epochs after ``min_epochs`` have completed.

    Parameters
    ----------
    window_size : int, default=12
        Number of recent epochs ``W`` in the rolling regression window (must be >= 2).
    min_rate : float, default=0.002
        Minimum fractional log-loss decrease per epoch required to consider the curve
        still converging (e.g. ``0.002`` = ``0.2%/epoch``). Must be >= 0.0.
    patience : int, default=3
        Number of consecutive epochs with ``decay_rate < min_rate`` before triggering.
    min_epochs : int, default=0
        Minimum number of completed epochs before stopping is allowed to trigger
        (protects learning-rate warmup phase). History is still recorded during warmup.
    eps : float, default=1e-12
        Positive lower bound applied inside ``math.log(max(metric_val, eps))``.
    """

    def __init__(
        self,
        window_size: int = 12,
        min_rate: float = 0.002,
        patience: int = 3,
        min_epochs: int = 0,
        eps: float = 1e-12,
    ) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        if min_rate < 0.0:
            raise ValueError(f"min_rate must be >= 0.0, got {min_rate}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {min_epochs}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}")

        self.window_size = int(window_size)
        self.min_rate = float(min_rate)
        self.patience = int(patience)
        self.min_epochs = int(min_epochs)
        self.eps = float(eps)

        self._x_mean: float = (self.window_size - 1) / 2.0
        self._x_var_sum: float = self.window_size * (self.window_size**2 - 1) / 12.0

        self.history: List[float] = []
        self.epochs_seen: int = 0
        self.below_threshold_count: int = 0
        self.last_decay_rate: Optional[float] = None

    def check_step(self, loss_val: float, grad_norm: float) -> bool:
        """Step check: convergence rate stopping only inspects epoch-level metrics."""
        return False

    def check_epoch(self, metric_val: Optional[float]) -> bool:
        """Evaluate epoch validation metric; raises StopIteration when log-loss decay stalls.

        Parameters
        ----------
        metric_val : Optional[float]
            Validation metric for the completed epoch.

        Returns
        -------
        bool
            Always False if healthy; raises StopIteration once convergence rate stalls.
        """
        if metric_val is None or math.isnan(metric_val) or math.isinf(metric_val):
            return False

        self.epochs_seen += 1
        self.history.append(float(metric_val))
        if len(self.history) > self.window_size:
            self.history = self.history[-self.window_size :]

        if len(self.history) < self.window_size:
            return False

        log_vals = [math.log(max(v, self.eps)) for v in self.history]
        y_mean = sum(log_vals) / self.window_size
        cov_xy = sum(
            (idx - self._x_mean) * (y_val - y_mean)
            for idx, y_val in enumerate(log_vals)
        )
        slope = cov_xy / self._x_var_sum
        decay_rate = -slope
        self.last_decay_rate = decay_rate

        if self.epochs_seen < self.min_epochs:
            self.below_threshold_count = 0
            return False

        if decay_rate < self.min_rate:
            self.below_threshold_count += 1
            if self.below_threshold_count >= self.patience:
                raise StopIteration(
                    f"Convergence rate stopping triggered by KillSwitch: "
                    f"log-loss decay rate {decay_rate * 100:.3f}%/epoch < "
                    f"{self.min_rate * 100:.3f}%/epoch over {self.window_size}-epoch window "
                    f"for {self.below_threshold_count} consecutive epochs."
                )
        else:
            self.below_threshold_count = 0

        return False

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {
            "history": list(self.history),
            "epochs_seen": self.epochs_seen,
            "below_threshold_count": self.below_threshold_count,
            "last_decay_rate": self.last_decay_rate,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        if "history" in state and state["history"] is not None:
            self.history = [float(v) for v in state["history"]][-self.window_size :]
        if "epochs_seen" in state:
            self.epochs_seen = int(state["epochs_seen"])
        if "below_threshold_count" in state:
            self.below_threshold_count = int(state["below_threshold_count"])
        if "last_decay_rate" in state:
            self.last_decay_rate = state["last_decay_rate"]


class MinLRKillSwitch(KillSwitch):
    """Stopping strategy halting training when the active LR drops below ``min_lr``.

    Intended to pair with ``DynamicLRScheduler`` (which disables its internal LR clamp
    when ``MinLRKillSwitch`` is present) so that a reduction strictly below ``min_lr``
    triggers a clean ``StopIteration`` exit after the final shelf finishes.

    Parameters
    ----------
    min_lr : float, default=1e-6
        Minimum learning rate threshold below which training stops (must be >= 0.0).
    lr_getter : Optional[Callable[[], float]], default=None
        Optional zero-argument callable returning the active learning rate.
        Automatically bound by ``OptimizerController.__init__`` if left as ``None``.
    """

    def __init__(
        self,
        min_lr: float = 1e-6,
        lr_getter: Optional[Callable[[], float]] = None,
    ) -> None:
        if min_lr < 0.0:
            raise ValueError(f"min_lr must be >= 0.0, got {min_lr}")
        self.min_lr: float = float(min_lr)
        self._lr_getter: Optional[Callable[[], float]] = lr_getter

    def bind_lr_getter(self, lr_getter: Callable[[], float]) -> None:
        """Bind a callable returning the active learning rate."""
        self._lr_getter = lr_getter

    def check_step(self, loss_val: float, grad_norm: float) -> bool:
        """Step check: minimum learning rate is evaluated at epoch boundaries."""
        del loss_val, grad_norm
        return False

    def check_epoch(self, metric_val: Optional[float]) -> bool:
        """Raise ``StopIteration`` if the active learning rate fell below ``min_lr``."""
        del metric_val
        if self._lr_getter is None:
            return False
        current_lr = float(self._lr_getter())
        if self.min_lr > 0.0 and current_lr < self.min_lr * (1.0 - 1e-9):
            raise StopIteration(
                f"MinLR stopping triggered by KillSwitch: active LR {current_lr:.4e} "
                f"dropped below min_lr {self.min_lr:.4e}."
            )
        return False

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable configuration snapshot for checkpoint persistence."""
        return {"min_lr": self.min_lr}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore configuration snapshot from a checkpoint payload."""
        if "min_lr" in state:
            self.min_lr = float(state["min_lr"])


class CompositeKillSwitch(KillSwitch):
    """Composite safety strategy evaluating multiple KillSwitch strategies sequentially.

    Parameters
    ----------
    kill_switches : Sequence[KillSwitch]
        Sequence of KillSwitch strategy instances to execute.
    """

    def __init__(self, kill_switches: Sequence[KillSwitch]) -> None:
        self.kill_switches = list(kill_switches)

    def bind_lr_getter(self, lr_getter: Callable[[], float]) -> None:
        """Forward LR getter binding to any child kill switch supporting it."""
        for ks in self.kill_switches:
            if hasattr(ks, "bind_lr_getter"):
                ks.bind_lr_getter(lr_getter)

    def check_step(self, loss_val: float, grad_norm: float) -> bool:
        """Evaluate check_step across all registered kill switches."""
        for ks in self.kill_switches:
            ks.check_step(loss_val, grad_norm)
        return False

    def check_epoch(self, metric_val: Optional[float]) -> bool:
        """Evaluate check_epoch across all registered kill switches."""
        for ks in self.kill_switches:
            ks.check_epoch(metric_val)
        return False

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable states for all aggregated kill switches."""
        return {"kill_switches": [ks.state_dict() for ks in self.kill_switches]}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore states for all aggregated kill switches when lengths match."""
        child_states = state.get("kill_switches")
        if isinstance(child_states, list) and len(child_states) == len(self.kill_switches):
            for ks, child_state in zip(self.kill_switches, child_states):
                if isinstance(child_state, dict):
                    ks.load_state_dict(child_state)


def _contains_min_lr_kill_switch(kill_switch: Optional[KillSwitch]) -> bool:
    """Return True if ``kill_switch`` is or composes a ``MinLRKillSwitch``."""
    if kill_switch is None:
        return False
    if isinstance(kill_switch, MinLRKillSwitch):
        return True
    if isinstance(kill_switch, CompositeKillSwitch):
        return any(_contains_min_lr_kill_switch(ks) for ks in kill_switch.kill_switches)
    return False


class OptimizerController(Optimizer):
    """Bridge Abstraction managing parameter updates, schedules, and health strategies.

    Decouples the high-level optimization lifecycle from the underlying PyTorch
    optimizer implementor (e.g. AdamW, Lion), while delegating learning rate schedules
    and health & safety guards to Strategy implementations.

    Parameters
    ----------
    optimizer : TorchOptimizer
        Underlying PyTorch optimizer instance (e.g. AdamW, Lion).
    scheduler : Optional[Any], default=None
        Learning rate scheduler strategy. If None, learning rate remains constant.
    kill_switch : Optional[KillSwitch], default=None
        Health and safety strategy (divergence check, early stopping). If None, training runs uninhibited.
    parameters : Optional[Iterable[nn.Parameter]], default=None
        Model parameters to clip during optimization.
    use_amp : bool, default=False
        Whether automatic mixed precision scaling is active.
    scaler : Optional[torch.amp.GradScaler], default=None
        Custom GradScaler instance if provided.
    """

    def __init__(
        self,
        optimizer: TorchOptimizer,
        scheduler: Optional[Any] = None,
        kill_switch: Optional[KillSwitch] = None,
        parameters: Optional[Iterable[nn.Parameter]] = None,
        use_amp: bool = False,
        scaler: Optional[torch.amp.GradScaler] = None,
    ) -> None:
        super().__init__(optimizer)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.kill_switch = kill_switch
        self.parameters = list(parameters) if parameters is not None else None
        self.use_amp = use_amp
        if scaler is not None:
            self.scaler = scaler
        elif use_amp:
            self.scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        else:
            self.scaler = None

        if self.kill_switch is not None and hasattr(self.kill_switch, "bind_lr_getter"):
            self.kill_switch.bind_lr_getter(self.get_learning_rate)

    # Backward-compatibility convenience delegates forwarded to OptimizerFactory
    @classmethod
    def create_adamw(cls, *args: Any, **kwargs: Any) -> "OptimizerController":
        """Convenience method delegating creation to OptimizerFactory.create_adamw."""
        return OptimizerFactory.create_adamw(*args, **kwargs)

    @classmethod
    def create_lion(cls, *args: Any, **kwargs: Any) -> "OptimizerController":
        """Convenience method delegating creation to OptimizerFactory.create_lion."""
        return OptimizerFactory.create_lion(*args, **kwargs)

    def zero_grad(self) -> None:
        """Reset parameter gradients."""
        self._optimizer.zero_grad()

    def step(self, loss: torch.Tensor, max_grad_norm: Optional[float] = None) -> float:
        """Execute backward pass, gradient clipping, parameter update, and step health check.

        Parameters
        ----------
        loss : torch.Tensor
            Scalar loss tensor to backpropagate.
        max_grad_norm : Optional[float], default=None
            Threshold for gradient norm clipping.

        Returns
        -------
        float
            Gradient norm before clipping (or 0.0 if not computed).
        """
        loss_val = float(loss.item()) if torch.is_tensor(loss) else float(loss)
        grad_norm = 0.0

        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            if max_grad_norm is not None and self.parameters is not None:
                self.scaler.unscale_(self._optimizer)
                norm_tensor = nn.utils.clip_grad_norm_(self.parameters, max_grad_norm)
                grad_norm = float(norm_tensor.item())
            elif self.parameters is not None:
                self.scaler.unscale_(self._optimizer)
                norm_tensor = nn.utils.clip_grad_norm_(self.parameters, float("inf"))
                grad_norm = float(norm_tensor.item())

            if self.kill_switch is not None:
                self.kill_switch.check_step(loss_val=loss_val, grad_norm=grad_norm)

            self.scaler.step(self._optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if max_grad_norm is not None and self.parameters is not None:
                norm_tensor = nn.utils.clip_grad_norm_(self.parameters, max_grad_norm)
                grad_norm = float(norm_tensor.item())
            elif self.parameters is not None:
                norm_tensor = nn.utils.clip_grad_norm_(self.parameters, float("inf"))
                grad_norm = float(norm_tensor.item())

            if self.kill_switch is not None:
                self.kill_switch.check_step(loss_val=loss_val, grad_norm=grad_norm)

            self._optimizer.step()

        return grad_norm

    def epoch_step(
        self,
        metric: Optional[float] = None,
        train_metric: Optional[float] = None,
    ) -> float:
        """Step the learning rate scheduler and evaluate epoch health strategies.

        Parameters
        ----------
        metric : Optional[float], default=None
            Validation metric for adaptive schedulers or epoch health checks.
        train_metric : Optional[float], default=None
            Optional training loss forwarded to ``DynamicLRScheduler``.

        Returns
        -------
        float
            Updated active learning rate.
        """
        if self.scheduler is not None:
            if isinstance(self.scheduler, DynamicLRScheduler):
                self.scheduler.step(val_loss=metric, train_loss=train_metric)
            elif isinstance(self.scheduler, ReduceLROnPlateau):
                if metric is not None:
                    self.scheduler.step(metric)
            else:
                self.scheduler.step()

        if self.kill_switch is not None:
            self.kill_switch.check_epoch(metric)

        return self.get_learning_rate()

    def get_learning_rate(self) -> float:
        """Retrieve the current learning rate from the primary parameter group.

        Returns
        -------
        float
            Learning rate from the first parameter group.
        """
        return float(self._optimizer.param_groups[0]["lr"])

    def get_state_dict(self) -> Dict[str, Any]:
        """Retrieve state dictionaries for persistence.

        Returns
        -------
        Dict[str, Any]
            State dictionary containing optimizer, scheduler, and scaler states.
        """
        states: Dict[str, Any] = {
            "optimizer_state_dict": self._optimizer.state_dict(),
        }
        if self.scheduler is not None:
            states["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.scaler is not None and hasattr(self.scaler, "state_dict"):
            states["scaler_state_dict"] = self.scaler.state_dict()
        if self.kill_switch is not None and hasattr(self.kill_switch, "state_dict"):
            states["kill_switch_state_dict"] = self.kill_switch.state_dict()
        return states

    def load_state(
        self,
        checkpoint: Dict[str, Any],
        device: Optional[torch.device] = None,
        step_scheduler_to_epoch: Optional[int] = None,
    ) -> None:
        """Load optimizer, scaler, and scheduler states from a checkpoint payload.

        Parameters
        ----------
        checkpoint : Dict[str, Any]
            Loaded checkpoint payload.
        device : Optional[torch.device], default=None
            Target device to move optimizer tensor buffers (e.g. CUDA).
        step_scheduler_to_epoch : Optional[int], default=None
            If scheduler_state_dict is missing from checkpoint, fast-forward the scheduler
            by this number of epochs to reach the proper learning rate.
        """
        if "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if device is not None:
                self.to(device)

        if (
            "scaler_state_dict" in checkpoint
            and checkpoint["scaler_state_dict"] is not None
            and self.scaler is not None
        ):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        if (
            "scheduler_state_dict" in checkpoint
            and checkpoint["scheduler_state_dict"] is not None
            and self.scheduler is not None
        ):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        elif step_scheduler_to_epoch is not None and step_scheduler_to_epoch > 0 and self.scheduler is not None:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(step_scheduler_to_epoch):
                    self.scheduler.step()

        if (
            "kill_switch_state_dict" in checkpoint
            and checkpoint["kill_switch_state_dict"] is not None
            and self.kill_switch is not None
            and hasattr(self.kill_switch, "load_state_dict")
        ):
            self.kill_switch.load_state_dict(checkpoint["kill_switch_state_dict"])

    def restore_optimizer_only(
        self,
        checkpoint: Dict[str, Any],
        device: Optional[torch.device] = None,
    ) -> None:
        """Restore optimizer momentum and AMP scaler without overwriting scheduler state.

        Used by ``RollbackWeightSafeguard`` to purge corrupted momentum buffers
        (e.g., Lion ``exp_avg`` or AdamW moments) while allowing the safeguard to
        apply a strictly lower learning rate and reset the scheduler shelf.

        Parameters
        ----------
        checkpoint : Dict[str, Any]
            Loaded checkpoint dictionary containing ``optimizer_state_dict``.
        device : Optional[torch.device], default=None
            Target hardware device for restored optimizer tensor buffers.
        """
        if (
            "optimizer_state_dict" in checkpoint
            and checkpoint["optimizer_state_dict"] is not None
        ):
            self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if device is not None:
                self.to(device)

        if (
            "scaler_state_dict" in checkpoint
            and checkpoint["scaler_state_dict"] is not None
            and self.scaler is not None
        ):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

    def apply_lr_override(
        self,
        new_lr: float,
        reset_scheduler_shelf: bool = True,
    ) -> float:
        """Override active learning rate across all parameter groups and reset shelf.

        Parameters
        ----------
        new_lr : float
            Replacement learning rate (must be >= 0.0).
        reset_scheduler_shelf : bool, default=True
            If True and ``self.scheduler`` supports ``reset_shelf()``, clear the
            current constant-LR shelf state after overriding LR.

        Returns
        -------
        float
            Active learning rate of the primary parameter group after override.
        """
        if new_lr < 0.0:
            raise ValueError(f"new_lr must be >= 0.0, got {new_lr}")

        old_lr = self.get_learning_rate()
        target_lr = float(new_lr)
        for group in self._optimizer.param_groups:
            group["lr"] = target_lr

        if self.scheduler is not None:
            if (
                isinstance(self.scheduler, DynamicLRScheduler)
                and self.scheduler.warmup_scheduler is not None
                and self.scheduler.epochs_completed < self.scheduler.warmup_epochs
                and old_lr > 0.0
            ):
                scale = target_lr / old_lr
                self.scheduler.warmup_scheduler.base_lrs = [
                    float(base_lr) * scale
                    for base_lr in self.scheduler.warmup_scheduler.base_lrs
                ]
            if reset_scheduler_shelf and hasattr(self.scheduler, "reset_shelf"):
                self.scheduler.reset_shelf()

        return self.get_learning_rate()

    def to(self, device: torch.device) -> None:
        """Move optimizer state tensors to the specified hardware device."""
        for state in self._optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)


class OptimizerFactory:
    """Creational factory responsible for instantiating concrete PyTorch optimizers,
    configuring learning rate schedule strategies, and assembling OptimizerController instances.

    Preserves Bridge Pattern decoupling by ensuring that OptimizerController (Application Domain)
    does not depend on concrete PyTorch optimizers (Solution Domain).
    """

    @staticmethod
    def _build_scheduler(
        optimizer: TorchOptimizer,
        scheduler_type: Optional[str],
        epochs: int,
        min_lr: float,
        warmup_ratio: float = 0.1,
        warmup_epochs: Optional[int] = None,
        dynamic_trigger: Optional[LRReductionTrigger] = None,
        lr_decay_factor: float = 0.5,
        dynamic_cooldown: int = 0,
        allow_below_min_lr: bool = False,
    ) -> Optional[Any]:
        """Construct learning rate scheduler strategy.

        Parameters
        ----------
        optimizer : TorchOptimizer
            Configured PyTorch optimizer instance.
        scheduler_type : Optional[str]
            Scheduler type: ``'cosine'``, ``'plateau'``, ``'warmup_cosine'``,
            ``'warmup_dynamic'``, ``'dynamic'``, or ``None``.
        epochs : int
            Total training epochs.
        min_lr : float
            Minimum learning rate floor.
        warmup_ratio : float, default=0.1
            Fraction of total epochs dedicated to linear warmup when
            ``warmup_epochs`` is not explicitly provided.
        warmup_epochs : Optional[int], default=None
            Explicit number of linear warmup epochs. Overrides ``warmup_ratio``
            for ``'warmup_cosine'`` and ``'warmup_dynamic'``.
        dynamic_trigger : Optional[LRReductionTrigger], default=None
            Trigger strategy for ``'warmup_dynamic'`` or ``'dynamic'``. Defaults
            to ``PowerLawGainTrigger()`` when omitted.
        lr_decay_factor : float, default=0.5
            Multiplicative LR reduction factor for ``'plateau'``, ``'dynamic'``,
            and ``'warmup_dynamic'``.
        dynamic_cooldown : int, default=0
            Post-reduction cooldown epochs for ``DynamicLRScheduler``.
        allow_below_min_lr : bool, default=False
            When True, sets ``DynamicLRScheduler(min_lr=0.0)`` so an external
            ``MinLRKillSwitch`` can detect when LR drops below ``min_lr``.

        Returns
        -------
        Optional[Any]
            The configured scheduler instance or None.
        """
        if scheduler_type is None:
            return None
        elif scheduler_type == "cosine":
            return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
        elif scheduler_type == "plateau":
            return ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=lr_decay_factor,
                patience=10,
                min_lr=min_lr,
            )
        elif scheduler_type == "warmup_cosine":
            eff_warmup = (
                int(warmup_epochs)
                if warmup_epochs is not None
                else max(1, int(epochs * warmup_ratio))
            )
            if eff_warmup >= epochs:
                eff_warmup = max(1, epochs - 1)
            eff_warmup = max(1, eff_warmup)
            cosine_epochs = max(1, epochs - eff_warmup)

            warmup_sched = LinearLR(
                optimizer, start_factor=0.1, total_iters=eff_warmup
            )
            cosine_sched = CosineAnnealingLR(
                optimizer, T_max=cosine_epochs, eta_min=min_lr
            )
            return SequentialLR(
                optimizer,
                schedulers=[warmup_sched, cosine_sched],
                milestones=[eff_warmup],
            )
        elif scheduler_type in ("warmup_dynamic", "dynamic"):
            if scheduler_type == "dynamic":
                eff_warmup = 0
            elif warmup_epochs is not None:
                eff_warmup = max(0, int(warmup_epochs))
            else:
                eff_warmup = max(1, int(epochs * warmup_ratio))
            trigger = (
                dynamic_trigger
                if dynamic_trigger is not None
                else PowerLawGainTrigger()
            )
            sched_min_lr = 0.0 if allow_below_min_lr else float(min_lr)
            return DynamicLRScheduler(
                optimizer=optimizer,
                trigger=trigger,
                warmup_epochs=eff_warmup,
                start_factor=0.1,
                factor=lr_decay_factor,
                min_lr=sched_min_lr,
                cooldown=dynamic_cooldown,
            )
        else:
            raise ValueError(
                f"Unsupported scheduler_type '{scheduler_type}'. Expected 'cosine', "
                "'plateau', 'warmup_cosine', 'warmup_dynamic', 'dynamic', or None."
            )

    @classmethod
    def create_adamw(
        cls,
        model_parameters: Iterable[nn.Parameter],
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        scheduler_type: Optional[str] = "cosine",
        epochs: int = 100,
        min_lr: float = 1e-6,
        use_amp: bool = False,
        kill_switch: Optional[KillSwitch] = None,
        warmup_ratio: float = 0.1,
        warmup_epochs: Optional[int] = None,
        dynamic_trigger: Optional[LRReductionTrigger] = None,
        lr_decay_factor: float = 0.5,
        dynamic_cooldown: int = 0,
    ) -> OptimizerController:
        """Construct an OptimizerController managing an AdamW optimizer instance.

        Parameters
        ----------
        model_parameters : Iterable[nn.Parameter]
            Trainable parameters of the neural network module.
        lr : float, default=1e-4
            Initial learning rate.
        weight_decay : float, default=1e-4
            AdamW weight decay coefficient.
        scheduler_type : Optional[str], default='cosine'
            Type of scheduler: 'cosine', 'plateau', 'warmup_cosine',
            'warmup_dynamic', 'dynamic', or None.
        epochs : int, default=100
            Total planned training epochs.
        min_lr : float, default=1e-6
            Minimum learning rate floor.
        use_amp : bool, default=False
            Whether to initialize automatic mixed precision GradScaler.
        kill_switch : Optional[KillSwitch], default=None
            Pluggable safety strategy (NaN divergence, early stopping, min LR).
        warmup_ratio : float, default=0.1
            Warmup epoch ratio for 'warmup_cosine' or 'warmup_dynamic'.
        warmup_epochs : Optional[int], default=None
            Explicit number of warmup epochs overriding ``warmup_ratio``.
        dynamic_trigger : Optional[LRReductionTrigger], default=None
            Trigger strategy for ``DynamicLRScheduler``.
        lr_decay_factor : float, default=0.5
            Multiplicative LR decay factor for dynamic or plateau schedulers.
        dynamic_cooldown : int, default=0
            Post-reduction cooldown epochs for ``DynamicLRScheduler``.

        Returns
        -------
        OptimizerController
            Configured optimizer controller instance.
        """
        params_list = list(model_parameters)
        optimizer = AdamW(params_list, lr=lr, weight_decay=weight_decay)
        scheduler = cls._build_scheduler(
            optimizer=optimizer,
            scheduler_type=scheduler_type,
            epochs=epochs,
            min_lr=min_lr,
            warmup_ratio=warmup_ratio,
            warmup_epochs=warmup_epochs,
            dynamic_trigger=dynamic_trigger,
            lr_decay_factor=lr_decay_factor,
            dynamic_cooldown=dynamic_cooldown,
            allow_below_min_lr=_contains_min_lr_kill_switch(kill_switch),
        )
        return OptimizerController(
            optimizer=optimizer,
            scheduler=scheduler,
            kill_switch=kill_switch,
            parameters=params_list,
            use_amp=use_amp,
        )

    @classmethod
    def create_lion(
        cls,
        model_parameters: Iterable[nn.Parameter],
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        scheduler_type: Optional[str] = "cosine",
        epochs: int = 100,
        min_lr: float = 1e-6,
        use_amp: bool = False,
        kill_switch: Optional[KillSwitch] = None,
        warmup_ratio: float = 0.1,
        warmup_epochs: Optional[int] = None,
        dynamic_trigger: Optional[LRReductionTrigger] = None,
        lr_decay_factor: float = 0.5,
        dynamic_cooldown: int = 0,
    ) -> OptimizerController:
        """Construct an OptimizerController managing a Lion optimizer instance.

        Parameters
        ----------
        model_parameters : Iterable[nn.Parameter]
            Trainable parameters of the neural network module.
        lr : float, default=1e-4
            Initial learning rate.
        weight_decay : float, default=1e-4
            Decoupled weight decay coefficient.
        betas : Tuple[float, float], default=(0.9, 0.99)
            Lion beta parameters.
        scheduler_type : Optional[str], default='cosine'
            Type of scheduler: 'cosine', 'plateau', 'warmup_cosine',
            'warmup_dynamic', 'dynamic', or None.
        epochs : int, default=100
            Total planned training epochs.
        min_lr : float, default=1e-6
            Minimum learning rate floor.
        use_amp : bool, default=False
            Whether to initialize automatic mixed precision GradScaler.
        kill_switch : Optional[KillSwitch], default=None
            Pluggable safety strategy (NaN divergence, early stopping, min LR).
        warmup_ratio : float, default=0.1
            Warmup epoch ratio for 'warmup_cosine' or 'warmup_dynamic'.
        warmup_epochs : Optional[int], default=None
            Explicit number of warmup epochs overriding ``warmup_ratio``.
        dynamic_trigger : Optional[LRReductionTrigger], default=None
            Trigger strategy for ``DynamicLRScheduler``.
        lr_decay_factor : float, default=0.5
            Multiplicative LR decay factor for dynamic or plateau schedulers.
        dynamic_cooldown : int, default=0
            Post-reduction cooldown epochs for ``DynamicLRScheduler``.

        Returns
        -------
        OptimizerController
            Configured optimizer controller instance.
        """
        params_list = list(model_parameters)
        optimizer = Lion(params_list, lr=lr, betas=betas, weight_decay=weight_decay)
        scheduler = cls._build_scheduler(
            optimizer=optimizer,
            scheduler_type=scheduler_type,
            epochs=epochs,
            min_lr=min_lr,
            warmup_ratio=warmup_ratio,
            warmup_epochs=warmup_epochs,
            dynamic_trigger=dynamic_trigger,
            lr_decay_factor=lr_decay_factor,
            dynamic_cooldown=dynamic_cooldown,
            allow_below_min_lr=_contains_min_lr_kill_switch(kill_switch),
        )
        return OptimizerController(
            optimizer=optimizer,
            scheduler=scheduler,
            kill_switch=kill_switch,
            parameters=params_list,
            use_amp=use_amp,
        )

    @classmethod
    def create(
        cls,
        optimizer_type: str,
        model_parameters: Iterable[nn.Parameter],
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        scheduler_type: Optional[str] = "cosine",
        epochs: int = 100,
        min_lr: float = 1e-6,
        use_amp: bool = False,
        kill_switch: Optional[KillSwitch] = None,
        warmup_ratio: float = 0.1,
        warmup_epochs: Optional[int] = None,
        dynamic_trigger: Optional[LRReductionTrigger] = None,
        lr_decay_factor: float = 0.5,
        dynamic_cooldown: int = 0,
        **kwargs: Any,
    ) -> OptimizerController:
        """Construct an OptimizerController dynamically based on an optimizer type identifier.

        Parameters
        ----------
        optimizer_type : str
            Name of optimizer algorithm: 'adamw' or 'lion' (case-insensitive).
        model_parameters : Iterable[nn.Parameter]
            Trainable parameters of the neural network module.
        lr : float, default=1e-4
            Initial learning rate.
        weight_decay : float, default=1e-4
            Weight decay coefficient.
        scheduler_type : Optional[str], default='cosine'
            Type of scheduler: 'cosine', 'plateau', 'warmup_cosine',
            'warmup_dynamic', 'dynamic', or None.
        epochs : int, default=100
            Total planned training epochs.
        min_lr : float, default=1e-6
            Minimum learning rate floor.
        use_amp : bool, default=False
            Whether to initialize automatic mixed precision GradScaler.
        kill_switch : Optional[KillSwitch], default=None
            Pluggable safety strategy.
        warmup_ratio : float, default=0.1
            Warmup epoch ratio for 'warmup_cosine' or 'warmup_dynamic'.
        warmup_epochs : Optional[int], default=None
            Explicit number of warmup epochs overriding ``warmup_ratio``.
        dynamic_trigger : Optional[LRReductionTrigger], default=None
            Trigger strategy for ``DynamicLRScheduler``.
        lr_decay_factor : float, default=0.5
            Multiplicative LR decay factor for dynamic or plateau schedulers.
        dynamic_cooldown : int, default=0
            Post-reduction cooldown epochs for ``DynamicLRScheduler``.
        **kwargs : Any
            Additional algorithm-specific parameters (e.g. betas for Lion).

        Returns
        -------
        OptimizerController
            Configured optimizer controller instance.
        """
        opt_type = optimizer_type.lower().strip()
        if opt_type == "adamw":
            return cls.create_adamw(
                model_parameters=model_parameters,
                lr=lr,
                weight_decay=weight_decay,
                scheduler_type=scheduler_type,
                epochs=epochs,
                min_lr=min_lr,
                use_amp=use_amp,
                kill_switch=kill_switch,
                warmup_ratio=warmup_ratio,
                warmup_epochs=warmup_epochs,
                dynamic_trigger=dynamic_trigger,
                lr_decay_factor=lr_decay_factor,
                dynamic_cooldown=dynamic_cooldown,
            )
        elif opt_type == "lion":
            betas = kwargs.get("betas", (0.9, 0.99))
            return cls.create_lion(
                model_parameters=model_parameters,
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
                scheduler_type=scheduler_type,
                epochs=epochs,
                min_lr=min_lr,
                use_amp=use_amp,
                kill_switch=kill_switch,
                warmup_ratio=warmup_ratio,
                warmup_epochs=warmup_epochs,
                dynamic_trigger=dynamic_trigger,
                lr_decay_factor=lr_decay_factor,
                dynamic_cooldown=dynamic_cooldown,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer_type '{optimizer_type}'. Supported algorithms: 'adamw', 'lion'."
            )


# Drop-in backward compatibility alias
StandardOptimizer = OptimizerController

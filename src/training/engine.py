"""Orchestrator for surrogate model training, validation, and optimization."""

import inspect
import math
import time
from typing import Any, Dict, Optional

import torch

from src.training.interfaces import (
    BatchLoader,
    CheckpointHandler,
    LossEngine,
    ModelWrapper,
    Optimizer,
    TelemetryLogger,
)
from src.training.safeguards import RollbackWeightSafeguard


class _MidEpochRollbackSignal(Exception):
    """Internal control-flow signal raised when mid-epoch divergence triggers rollback."""


class TrainingEngine:
    """Coordinates surrogate model training, validation, optimization, and checkpointing.

    Acts as the central orchestrator coordinating decoupled strategy components:
    - ModelWrapper: Executes the forward pass and declares ``EXPECTED_BATCH_TYPE``.
    - BatchLoader: Owns train/val/test DataLoaders and declares ``BATCH_TYPE``.
    - LossEngine: Computes scalar backpropagation objectives and component breakdowns.
    - Optimizer: Handles gradient clipping, parameter updates, and LR scheduling.
    - CheckpointHandler: Persists atomic checkpoints to disk.
    - TelemetryLogger: Monitors progress and reports metrics to the CLI and dashboards.

    Parameters
    ----------
    model_wrapper : ModelWrapper
        Wrapper housing and executing the neural network architecture.
        Built-in options (``src.training.wrappers``):
        ``SMARTModelWrapper``, ``UPDEtModelWrapper``.
    batch_loader : BatchLoader
        DataModule-style loader owning split DataLoaders and batch collation.
        Built-in options (``src.training.batch_loaders``):
        ``DieDatasetSurfVolBatchLoader``, ``StandardBatchLoader``.
    loss_engine : LossEngine
        Objective calculation strategy.
        Built-in options (``src.training.losses``):
        ``SMARTCombinedRelL2LossEngine``, ``UPDEtChannelRelL2LossEngine``,
        ``PLTPerSampleRelL2LossEngine``, ``RelativeL2LossEngine``,
        ``MSELossEngine``, ``CompositePhysicsLossEngine``.
    optimizer : Optimizer
        Optimizer and learning rate schedule manager.
        Built-in options (``src.training.optimizers``):
        ``OptimizerFactory.create(...)`` (returns ``OptimizerController`` with
        AdamW/Lion, schedulers, and optional ``KillSwitch``), ``StandardOptimizer``.
    checkpointer : CheckpointHandler
        Checkpoint persistence manager.
        Built-in options (``src.training.checkpoints``):
        ``TorchCheckpointHandler``.
    logger : TelemetryLogger
        Telemetry and metrics logging observer.
        Built-in options (``src.training.loggers``):
        ``CliProgressMonitor``, ``JsonMetricsLogger``, ``CompositeTelemetryLogger``.
    use_amp : bool, default=False
        Enable automatic mixed precision (FP16) on CUDA devices.
    safeguard : Optional[RollbackWeightSafeguard], default=None
        Optional opt-in anti-explosion rollback coordinator. When ``None``
        (default), no automatic checkpoint rollback is performed.
    sync_cuda_timing : bool, default=False
        If True and running on CUDA, synchronize the device around each pure
        training step before reading ``time.perf_counter()`` for accurate
        ``WallClockBudget`` / ``WallClockKillSwitch`` measurements.
    flops_per_step : float, default=0.0
        Optional measured or estimated FLOPs per optimizer step forwarded to
        ``optimizer.record_step_budget(...)`` (>= 0.0).
    gradient_accumulation_steps : int, default=1
        Number of micro-batches accumulated per optimizer update (>= 1).
        When ``> 1``, micro-batch losses are scaled by ``1 / window_size``
        before backpropagation, and ``optimizer`` must implement
        ``backward()`` and ``step_accumulated()``.

    Raises
    ------
    TypeError
        If ``batch_loader.BATCH_TYPE`` is not compatible with
        ``model_wrapper.EXPECTED_BATCH_TYPE``, or if
        ``gradient_accumulation_steps > 1`` and ``optimizer`` does not
        implement ``backward()`` and ``step_accumulated()``.
    ValueError
        If ``flops_per_step < 0.0`` or ``gradient_accumulation_steps < 1``.

    See Also
    --------
    doc/architecture/training_engine/components.md : Full catalog of injectable strategies.
    """

    def __init__(
        self,
        model_wrapper: ModelWrapper,
        batch_loader: BatchLoader,
        loss_engine: LossEngine,
        optimizer: Optimizer,
        checkpointer: CheckpointHandler,
        logger: TelemetryLogger,
        use_amp: bool = False,
        safeguard: Optional[RollbackWeightSafeguard] = None,
        sync_cuda_timing: bool = False,
        flops_per_step: float = 0.0,
        gradient_accumulation_steps: int = 1,
    ) -> None:
        if (
            isinstance(gradient_accumulation_steps, bool)
            or not isinstance(gradient_accumulation_steps, int)
            or gradient_accumulation_steps < 1
        ):
            raise ValueError(
                "gradient_accumulation_steps must be an integer >= 1, "
                f"got {gradient_accumulation_steps!r}"
            )
        if gradient_accumulation_steps > 1 and not (
            hasattr(optimizer, "backward")
            and callable(optimizer.backward)
            and hasattr(optimizer, "step_accumulated")
            and callable(optimizer.step_accumulated)
        ):
            raise TypeError(
                "gradient_accumulation_steps > 1 requires an optimizer implementing "
                "'backward()' and 'step_accumulated()' (such as OptimizerController), "
                f"got {type(optimizer).__name__}."
            )
        flops_per_step_val = float(flops_per_step)
        if not math.isfinite(flops_per_step_val) or flops_per_step_val < 0.0:
            raise ValueError(
                f"flops_per_step must be finite and >= 0.0, got {flops_per_step}"
            )
        actual_batch_type = getattr(batch_loader, "BATCH_TYPE", None)
        expected_batch_type = getattr(model_wrapper, "EXPECTED_BATCH_TYPE", None)
        if not isinstance(actual_batch_type, type) or not isinstance(
            expected_batch_type,
            type,
        ):
            raise TypeError(
                f"BatchLoader ({type(batch_loader).__name__}) and ModelWrapper "
                f"({type(model_wrapper).__name__}) must define valid type attributes "
                "'BATCH_TYPE' and 'EXPECTED_BATCH_TYPE'."
            )
        if not issubclass(actual_batch_type, expected_batch_type):
            raise TypeError(
                f"Incompatible batch contract: {type(batch_loader).__name__} produces "
                f"'{actual_batch_type.__name__}', but "
                f"{type(model_wrapper).__name__} expects "
                f"'{expected_batch_type.__name__}'."
            )

        self.model_wrapper = model_wrapper
        self.batch_loader = batch_loader
        self.loss_engine = loss_engine
        self.optimizer = optimizer
        self.checkpointer = checkpointer
        self.logger = logger
        self.use_amp = use_amp
        self.safeguard: Optional[RollbackWeightSafeguard] = safeguard
        self.sync_cuda_timing: bool = bool(sync_cuda_timing)
        self.flops_per_step: float = flops_per_step_val
        self.gradient_accumulation_steps: int = int(gradient_accumulation_steps)
        self.elapsed_train_seconds: float = 0.0
        self.cumulative_flops: float = 0.0
        self.elapsed_steps: int = 0

        epoch_step_params = inspect.signature(optimizer.epoch_step).parameters
        self._optimizer_accepts_train_metric: bool = (
            "train_metric" in epoch_step_params
        )
        end_epoch_params = inspect.signature(logger.end_epoch).parameters
        has_logger_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in end_epoch_params.values()
        )
        self._logger_accepts_compute_telemetry: bool = has_logger_var_kw or (
            "elapsed_train_seconds" in end_epoch_params
            and "cumulative_flops" in end_epoch_params
        )

    def get_compute_telemetry(self) -> Dict[str, float]:
        """Return accumulated pure-training compute telemetry counters.

        Returns
        -------
        Dict[str, float]
            Dictionary containing ``elapsed_train_seconds`` and
            ``cumulative_flops``.
        """
        return {
            "elapsed_train_seconds": float(self.elapsed_train_seconds),
            "cumulative_flops": float(self.cumulative_flops),
        }

    def load_compute_telemetry(self, checkpoint: Dict[str, Any]) -> None:
        """Restore persisted pure-training compute counters from a checkpoint payload.

        Legacy checkpoints lacking these keys are handled gracefully by leaving
        the corresponding counters unchanged.

        Parameters
        ----------
        checkpoint : Dict[str, Any]
            Checkpoint payload dictionary loaded from disk.

        Raises
        ------
        ValueError
            If persisted telemetry values are negative or non-finite.
        """
        if (
            "elapsed_train_seconds" in checkpoint
            and checkpoint["elapsed_train_seconds"] is not None
        ):
            elapsed_val = float(checkpoint["elapsed_train_seconds"])
            if not math.isfinite(elapsed_val) or elapsed_val < 0.0:
                raise ValueError(
                    "elapsed_train_seconds must be finite and >= 0.0, "
                    f"got {checkpoint['elapsed_train_seconds']}"
                )
            self.elapsed_train_seconds = elapsed_val

        if (
            "cumulative_flops" in checkpoint
            and checkpoint["cumulative_flops"] is not None
        ):
            flops_val = float(checkpoint["cumulative_flops"])
            if not math.isfinite(flops_val) or flops_val < 0.0:
                raise ValueError(
                    "cumulative_flops must be finite and >= 0.0, "
                    f"got {checkpoint['cumulative_flops']}"
                )
            self.cumulative_flops = flops_val

        if (
            "elapsed_steps" in checkpoint
            and checkpoint["elapsed_steps"] is not None
        ):
            raw_steps = checkpoint["elapsed_steps"]
            if (
                isinstance(raw_steps, bool)
                or not isinstance(raw_steps, int)
                or raw_steps < 0
            ):
                raise ValueError(
                    "elapsed_steps must be an integer >= 0, "
                    f"got {raw_steps!r}"
                )
            self.elapsed_steps = int(raw_steps)

    def train(
        self,
        epochs: int,
        device: torch.device,
        max_grad_norm: Optional[float] = 1.0,
        start_epoch: int = 1,
        best_val_loss: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute full training and validation schedule using ``self.batch_loader``.

        Parameters
        ----------
        epochs : int
            Total training epochs.
        device : torch.device
            Hardware target device (e.g., ``cuda:0`` or ``cpu``).
        max_grad_norm : Optional[float], default=1.0
            Maximum gradient norm threshold for clipping.
        start_epoch : int, default=1
            Starting epoch index (useful when resuming from a checkpoint).
        best_val_loss : Optional[float], default=None
            Initial best validation loss benchmark. If None, queries checkpointer
            or uses infinity.

        Returns
        -------
        Dict[str, Any]
            Execution summary containing best validation loss and checkpoint paths.

        Raises
        ------
        ValueError
            If ``self.batch_loader`` does not have both train and val splits configured.
        """
        # Fail fast if train or validation loaders are missing before GPU allocation
        train_loader = self.batch_loader.get_train_loader()
        _ = self.batch_loader.get_val_loader()

        if best_val_loss is None:
            if hasattr(self.checkpointer, "get_best_val_loss"):
                best_val_loss = self.checkpointer.get_best_val_loss()
            else:
                best_val_loss = float("inf")

        model = self.model_wrapper.get_torch_module()
        model.to(device)
        if hasattr(self.optimizer, "to"):
            self.optimizer.to(device)

        early_stopped = False
        stopped_epoch: Optional[int] = None
        stop_reason: Optional[str] = None
        effective_batches = self._resolve_effective_train_batches(len(train_loader))
        for epoch in range(start_epoch, epochs + 1):
            self.logger.start_epoch(epoch, epochs, effective_batches)

            # 1-2. Training and validation steps (with optional mid-epoch rollback)
            rollback_reason: Optional[str] = None
            try:
                train_metrics = self._train_epoch(epoch, epochs, device, max_grad_norm)
                val_metrics = self._validate_epoch(device)
            except _MidEpochRollbackSignal as mid_exc:
                self.optimizer.zero_grad()
                train_metrics = {"loss_total": float("nan")}
                val_metrics = {"loss_total": float("nan")}
                rollback_reason = str(mid_exc)

            # 2b. Optional anti-explosion safeguard evaluation BEFORE scheduler & save
            if rollback_reason is None and self.safeguard is not None:
                rollback_reason = self.safeguard.check_epoch(
                    val_loss=val_metrics.get("loss_total", None),
                    train_loss=train_metrics.get("loss_total", None),
                    best_val_loss=best_val_loss,
                    epoch=epoch,
                    elapsed_train_seconds=self.elapsed_train_seconds,
                    elapsed_steps=self.elapsed_steps,
                )

            if rollback_reason is not None and self.safeguard is not None:
                try:
                    event = self.safeguard.execute_rollback(
                        model=model,
                        optimizer_controller=self.optimizer,
                        checkpointer=self.checkpointer,
                        device=device,
                        epoch=epoch,
                        reason=rollback_reason,
                    )
                except StopIteration as stop_exc:
                    current_lr = self.optimizer.get_learning_rate()
                    stop_reason = str(stop_exc)
                    stopped_epoch = epoch
                    self._log_end_epoch(
                        epoch,
                        epochs,
                        train_metrics,
                        val_metrics,
                        current_lr,
                    )
                    save_states = self._collect_save_states()
                    self.checkpointer.save(
                        epoch=epoch,
                        model=model,
                        metrics=val_metrics,
                        is_best=False,
                        early_stopped=True,
                        stop_reason=stop_reason,
                        **save_states,
                    )
                    print(f"\n[RollbackWeightSafeguard] {stop_reason}")
                    early_stopped = True
                    break

                print(
                    f"\n[RollbackWeightSafeguard] Epoch {epoch}: {event['reason']} | "
                    f"Restored '{event['restore_source']}' checkpoint "
                    f"(epoch {event['restored_epoch']}), "
                    f"LR {event['old_lr']:.2e} -> {event['new_lr']:.2e} "
                    f"(rollback {event['rollback_index']}/"
                    f"{self.safeguard.max_rollbacks})."
                )
                self._log_end_epoch(
                    epoch,
                    epochs,
                    train_metrics,
                    val_metrics,
                    float(event["new_lr"]),
                )
                save_states = self._collect_save_states()
                self.checkpointer.save(
                    epoch=epoch,
                    model=model,
                    metrics=val_metrics,
                    is_best=False,
                    **save_states,
                )
                continue

            # 3. Learning rate schedule step & health check
            try:
                if self._optimizer_accepts_train_metric:
                    current_lr = self.optimizer.epoch_step(
                        val_metrics.get("loss_total", None),
                        train_metric=train_metrics.get("loss_total", None),
                    )
                else:
                    current_lr = self.optimizer.epoch_step(
                        val_metrics.get("loss_total", None)
                    )
            except StopIteration as stop_exc:
                current_lr = self.optimizer.get_learning_rate()
                stop_reason = str(stop_exc)
                stopped_epoch = epoch
                self._log_end_epoch(
                    epoch,
                    epochs,
                    train_metrics,
                    val_metrics,
                    current_lr,
                )
                val_loss = val_metrics.get("loss_total", float("inf"))
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                save_states = self._collect_save_states()
                self.checkpointer.save(
                    epoch=epoch,
                    model=model,
                    metrics=val_metrics,
                    is_best=is_best,
                    early_stopped=True,
                    stop_reason=stop_reason,
                    **save_states,
                )
                print(f"\n[KillSwitch] {stop_reason}")
                early_stopped = True
                break

            # 4. Telemetry logging and progress report
            self._log_end_epoch(
                epoch,
                epochs,
                train_metrics,
                val_metrics,
                current_lr,
            )

            # 5. Checkpointing
            val_loss = val_metrics.get("loss_total", float("inf"))
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            save_states = self._collect_save_states()
            self.checkpointer.save(
                epoch=epoch,
                model=model,
                metrics=val_metrics,
                is_best=is_best,
                **save_states,
            )

        self.logger.close()
        summary: Dict[str, Any] = {
            "best_val_loss": best_val_loss,
            "best_checkpoint": self.checkpointer.get_best_checkpoint_path(),
            "elapsed_train_seconds": float(self.elapsed_train_seconds),
            "cumulative_flops": float(self.cumulative_flops),
            "elapsed_steps": int(self.elapsed_steps),
        }
        if self.safeguard is not None:
            summary["rollback_count"] = self.safeguard.rollback_count
            summary["rollback_history"] = list(self.safeguard.rollback_history)
        if early_stopped:
            summary["early_stopped"] = True
            summary["stopped_epoch"] = stopped_epoch
            summary["stop_reason"] = stop_reason
        return summary

    def _log_end_epoch(
        self,
        epoch: int,
        total_epochs: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
    ) -> None:
        """Emit end-of-epoch telemetry, forwarding compute counters when supported."""
        if self._logger_accepts_compute_telemetry:
            self.logger.end_epoch(
                epoch,
                total_epochs,
                train_metrics,
                val_metrics,
                lr,
                elapsed_train_seconds=self.elapsed_train_seconds,
                cumulative_flops=self.cumulative_flops,
            )
        else:
            self.logger.end_epoch(
                epoch,
                total_epochs,
                train_metrics,
                val_metrics,
                lr,
            )

    def _collect_save_states(self) -> Dict[str, Any]:
        """Collect optimizer, compute telemetry, and optional safeguard states."""
        save_states: Dict[str, Any] = {}
        if hasattr(self.optimizer, "get_state_dict"):
            save_states = dict(self.optimizer.get_state_dict())
        save_states["elapsed_train_seconds"] = float(self.elapsed_train_seconds)
        save_states["cumulative_flops"] = float(self.cumulative_flops)
        save_states["elapsed_steps"] = int(self.elapsed_steps)
        if self.safeguard is not None:
            save_states["safeguard_state_dict"] = self.safeguard.state_dict()
        return save_states

    def _resolve_effective_train_batches(self, total_batches: int) -> int:
        """Return usable micro-batch count respecting accumulation-window ``drop_last``.

        Parameters
        ----------
        total_batches : int
            Total number of micro-batches yielded by the training DataLoader.

        Returns
        -------
        int
            Usable micro-batch count processed per epoch.

        Raises
        ------
        ValueError
            If ``drop_last`` is enabled and fewer micro-batches exist than
            ``self.gradient_accumulation_steps``.
        """
        k = self.gradient_accumulation_steps
        if k == 1:
            return total_batches
        drop_last = bool(getattr(self.batch_loader, "_drop_last", False))
        if drop_last:
            usable = (total_batches // k) * k
            if total_batches > 0 and usable == 0:
                raise ValueError(
                    f"Training loader yields only {total_batches} micro-batches, "
                    f"which is fewer than gradient_accumulation_steps={k} with "
                    "drop_last=True."
                )
            return usable
        return total_batches

    def _train_epoch(
        self,
        epoch: int,
        total_epochs: int,
        device: torch.device,
        max_grad_norm: Optional[float],
    ) -> Dict[str, float]:
        """Execute single training epoch across batches from ``batch_loader``."""
        del epoch, total_epochs
        dataloader = self.batch_loader.get_train_loader()
        model = self.model_wrapper.get_torch_module()
        model.train()
        accumulated_losses: Dict[str, float] = {}
        total_batches = len(dataloader)
        amp_enabled = self.use_amp and device.type == "cuda"
        sync_cuda = self.sync_cuda_timing and device.type == "cuda"

        if self.gradient_accumulation_steps == 1:
            for batch_idx, raw_batch in enumerate(dataloader, start=1):
                # Transfer batch contract to target hardware device
                batch = self._transfer_batch_to_device(raw_batch, device)
                targets = (
                    batch.targets if hasattr(batch, "targets") else batch["targets"]
                )
                self.optimizer.zero_grad()

                if sync_cuda:
                    torch.cuda.synchronize(device)
                step_start = time.perf_counter()

                # Forward pass + differentiable reconstruction executed with optional AMP
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    predictions = self.model_wrapper.forward(batch)
                    predictions = self.batch_loader.reconstruct_predictions(
                        predictions,
                        batch,
                    )
                    loss, loss_components = self.loss_engine.compute(
                        predictions,
                        targets,
                        batch,
                    )

                loss_val = float(loss.item()) if torch.is_tensor(loss) else float(loss)
                if self.safeguard is not None:
                    pre_step_reason = self.safeguard.check_step(
                        loss_val=loss_val,
                        grad_norm=0.0,
                    )
                    if pre_step_reason is not None:
                        raise _MidEpochRollbackSignal(pre_step_reason)

                # Backward pass, gradient clipping, and weight update
                grad_norm = self.optimizer.step(loss, max_grad_norm=max_grad_norm)
                if sync_cuda:
                    torch.cuda.synchronize(device)
                train_seconds = time.perf_counter() - step_start

                self.elapsed_train_seconds += float(train_seconds)
                self.cumulative_flops += self.flops_per_step
                self.elapsed_steps += 1

                if hasattr(self.optimizer, "record_step_budget"):
                    self.optimizer.record_step_budget(
                        train_seconds=train_seconds,
                        flops=self.flops_per_step,
                    )

                if self.safeguard is not None:
                    post_step_reason = self.safeguard.check_step(
                        loss_val=loss_val,
                        grad_norm=float(grad_norm),
                    )
                    if post_step_reason is not None:
                        raise _MidEpochRollbackSignal(post_step_reason)

                # Accumulate loss metrics for epoch averaging
                for k, v in loss_components.items():
                    accumulated_losses[k] = accumulated_losses.get(k, 0.0) + v

                current_lr = self.optimizer.get_learning_rate()
                self.logger.update_batch(batch_idx, loss_val, current_lr)

            return {k: v / max(1, total_batches) for k, v in accumulated_losses.items()}

        # Gradient accumulation path (gradient_accumulation_steps > 1)
        accum_steps = self.gradient_accumulation_steps
        effective_total_batches = self._resolve_effective_train_batches(total_batches)
        micro_step = 0
        window_start_idx = 0
        window_loss_sum = 0.0
        window_train_seconds = 0.0
        processed_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, raw_batch in enumerate(dataloader, start=1):
            if batch_idx > effective_total_batches:
                break

            window_size = min(accum_steps, effective_total_batches - window_start_idx)

            # Transfer batch contract to device outside pure GPU step timing
            batch = self._transfer_batch_to_device(raw_batch, device)
            targets = batch.targets if hasattr(batch, "targets") else batch["targets"]

            if sync_cuda:
                torch.cuda.synchronize(device)
            step_start = time.perf_counter()

            # Forward pass + differentiable reconstruction executed with optional AMP
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                predictions = self.model_wrapper.forward(batch)
                predictions = self.batch_loader.reconstruct_predictions(
                    predictions,
                    batch,
                )
                loss, loss_components = self.loss_engine.compute(
                    predictions,
                    targets,
                    batch,
                )

            loss_val = float(loss.item()) if torch.is_tensor(loss) else float(loss)
            if self.safeguard is not None:
                pre_step_reason = self.safeguard.check_step(
                    loss_val=loss_val,
                    grad_norm=0.0,
                )
                if pre_step_reason is not None:
                    raise _MidEpochRollbackSignal(pre_step_reason)

            scaled_loss = loss / float(window_size)
            self.optimizer.backward(scaled_loss)

            micro_step += 1
            processed_batches += 1
            window_loss_sum += loss_val
            is_window_end = micro_step >= window_size
            grad_norm = 0.0
            avg_window_loss = 0.0

            if is_window_end:
                avg_window_loss = window_loss_sum / float(window_size)
                grad_norm = self.optimizer.step_accumulated(
                    loss_val=avg_window_loss,
                    max_grad_norm=max_grad_norm,
                )
                self.optimizer.zero_grad()

            if sync_cuda:
                torch.cuda.synchronize(device)
            window_train_seconds += time.perf_counter() - step_start

            if is_window_end:
                self.elapsed_train_seconds += float(window_train_seconds)
                self.cumulative_flops += self.flops_per_step
                self.elapsed_steps += 1

                if hasattr(self.optimizer, "record_step_budget"):
                    self.optimizer.record_step_budget(
                        train_seconds=window_train_seconds,
                        flops=self.flops_per_step,
                    )

                if self.safeguard is not None:
                    post_step_reason = self.safeguard.check_step(
                        loss_val=avg_window_loss,
                        grad_norm=float(grad_norm),
                    )
                    if post_step_reason is not None:
                        raise _MidEpochRollbackSignal(post_step_reason)

                micro_step = 0
                window_start_idx = batch_idx
                window_loss_sum = 0.0
                window_train_seconds = 0.0

            for k, v in loss_components.items():
                accumulated_losses[k] = accumulated_losses.get(k, 0.0) + v

            current_lr = self.optimizer.get_learning_rate()
            self.logger.update_batch(batch_idx, loss_val, current_lr)

        return {k: v / max(1, processed_batches) for k, v in accumulated_losses.items()}

    def _validate_epoch(
        self,
        device: torch.device,
    ) -> Dict[str, float]:
        """Execute validation epoch with gradients disabled."""
        dataloader = self.batch_loader.get_val_loader()
        model = self.model_wrapper.get_torch_module()
        model.eval()
        accumulated_losses: Dict[str, float] = {}
        total_batches = len(dataloader)
        amp_enabled = self.use_amp and device.type == "cuda"

        with torch.no_grad():
            for raw_batch in dataloader:
                batch = self._transfer_batch_to_device(raw_batch, device)
                targets = (
                    batch.targets if hasattr(batch, "targets") else batch["targets"]
                )
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    predictions = self.model_wrapper.forward(batch)
                    predictions = self.batch_loader.reconstruct_predictions(
                        predictions,
                        batch,
                    )
                    _, loss_components = self.loss_engine.compute(
                        predictions,
                        targets,
                        batch,
                    )

                for k, v in loss_components.items():
                    accumulated_losses[k] = accumulated_losses.get(k, 0.0) + v

        return {k: v / max(1, total_batches) for k, v in accumulated_losses.items()}

    def _transfer_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        """Transfer typed batch contracts or nested tensor containers to device."""
        if hasattr(batch, "to") and callable(batch.to):
            return batch.to(device)
        if isinstance(batch, dict):
            return {
                k: self._transfer_batch_to_device(v, device)
                for k, v in batch.items()
            }
        if isinstance(batch, list):
            return [self._transfer_batch_to_device(v, device) for v in batch]
        return batch

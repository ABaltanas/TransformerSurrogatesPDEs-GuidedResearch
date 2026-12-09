"""Orchestrator for surrogate model training, validation, and optimization."""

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
        ``RelativeL2LossEngine``, ``MSELossEngine``, ``CompositePhysicsLossEngine``.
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

    Raises
    ------
    TypeError
        If ``batch_loader.BATCH_TYPE`` is not compatible with
        ``model_wrapper.EXPECTED_BATCH_TYPE``.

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
    ) -> None:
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
        for epoch in range(start_epoch, epochs + 1):
            self.logger.start_epoch(epoch, epochs, len(train_loader))

            # 1. Training step across all batches in train_loader
            train_metrics = self._train_epoch(epoch, epochs, device, max_grad_norm)

            # 2. Validation step across all batches in val_loader
            val_metrics = self._validate_epoch(device)

            # 3. Learning rate schedule step & health check
            try:
                current_lr = self.optimizer.epoch_step(
                    val_metrics.get("loss_total", None)
                )
            except StopIteration as stop_exc:
                current_lr = self.optimizer.get_learning_rate()
                stop_reason = str(stop_exc)
                stopped_epoch = epoch
                self.logger.end_epoch(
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

                save_states: Dict[str, Any] = {}
                if hasattr(self.optimizer, "get_state_dict"):
                    save_states = self.optimizer.get_state_dict()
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
            self.logger.end_epoch(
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

            save_states = {}
            if hasattr(self.optimizer, "get_state_dict"):
                save_states = self.optimizer.get_state_dict()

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
        }
        if early_stopped:
            summary["early_stopped"] = True
            summary["stopped_epoch"] = stopped_epoch
            summary["stop_reason"] = stop_reason
        return summary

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

        for batch_idx, raw_batch in enumerate(dataloader, start=1):
            # Transfer batch contract to target hardware device
            batch = self._transfer_batch_to_device(raw_batch, device)
            targets = batch.targets if hasattr(batch, "targets") else batch["targets"]
            self.optimizer.zero_grad()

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

            # Backward pass, gradient clipping, and weight update
            self.optimizer.step(loss, max_grad_norm=max_grad_norm)

            # Accumulate loss metrics for epoch averaging
            for k, v in loss_components.items():
                accumulated_losses[k] = accumulated_losses.get(k, 0.0) + v

            current_lr = self.optimizer.get_learning_rate()
            self.logger.update_batch(batch_idx, loss.item(), current_lr)

        return {k: v / max(1, total_batches) for k, v in accumulated_losses.items()}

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

"""Interfaces and abstract base classes for the surrogate model training subsystem.

This module defines the architectural contracts for batch loading, model wrapping,
loss calculation, optimization, checkpoint persistence, and telemetry logging.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SampleCollection = Union[Dataset[Any], Sequence[Dict[str, Any]]]


class BatchLoader(ABC):
    """Abstract DataModule-style owner of DataLoader splits and batch collation.

    Subclasses declare the produced batch contract via ``BATCH_TYPE`` and
    implement ``_collate_batch`` to convert raw sample dictionaries into the
    target batch representation.

    Parameters
    ----------
    train_samples : Optional[SampleCollection], default=None
        Training split as a sequence of sample dicts or PyTorch Dataset.
    val_samples : Optional[SampleCollection], default=None
        Validation split as a sequence of sample dicts or PyTorch Dataset.
    test_samples : Optional[SampleCollection], default=None
        Test split as a sequence of sample dicts or PyTorch Dataset.
    batch_size : int, default=32
        Number of samples per mini-batch.
    num_workers : int, default=0
        Number of worker subprocesses used by PyTorch DataLoader.
    pin_memory : bool, default=False
        If True, DataLoader copies CPU tensors into page-locked memory.
    drop_last : bool, default=False
        If True, drop the last incomplete batch for the training loader.
    """

    BATCH_TYPE: ClassVar[type] = object

    def __init__(
        self,
        train_samples: Optional[SampleCollection] = None,
        val_samples: Optional[SampleCollection] = None,
        test_samples: Optional[SampleCollection] = None,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> None:
        self._batch_size: int = int(batch_size)
        self._num_workers: int = int(num_workers)
        self._pin_memory: bool = bool(pin_memory)
        self._drop_last: bool = bool(drop_last)

        self._train_loader: Optional[DataLoader[Any]] = (
            self._build_loader(
                train_samples,
                shuffle=True,
                drop_last=self._drop_last,
            )
            if train_samples is not None
            else None
        )
        self._val_loader: Optional[DataLoader[Any]] = (
            self._build_loader(val_samples, shuffle=False, drop_last=False)
            if val_samples is not None
            else None
        )
        self._test_loader: Optional[DataLoader[Any]] = (
            self._build_loader(test_samples, shuffle=False, drop_last=False)
            if test_samples is not None
            else None
        )

    def get_train_loader(self) -> DataLoader[Any]:
        """Return the configured PyTorch DataLoader for the training split.

        Returns
        -------
        DataLoader[Any]
            Shuffled DataLoader bound to ``self._collate_batch``.

        Raises
        ------
        ValueError
            If ``train_samples`` was not provided at initialization.
        """
        if self._train_loader is None:
            raise ValueError(
                "Training split was not provided to BatchLoader "
                "(train_samples is None)."
            )
        return self._train_loader

    def get_val_loader(self) -> DataLoader[Any]:
        """Return the configured PyTorch DataLoader for the validation split.

        Returns
        -------
        DataLoader[Any]
            Deterministic DataLoader bound to ``self._collate_batch``.

        Raises
        ------
        ValueError
            If ``val_samples`` was not provided at initialization.
        """
        if self._val_loader is None:
            raise ValueError(
                "Validation split was not provided to BatchLoader "
                "(val_samples is None)."
            )
        return self._val_loader

    def get_test_loader(self) -> DataLoader[Any]:
        """Return the configured PyTorch DataLoader for the test split.

        Returns
        -------
        DataLoader[Any]
            Deterministic DataLoader bound to ``self._collate_batch``.

        Raises
        ------
        ValueError
            If ``test_samples`` was not provided at initialization.
        """
        if self._test_loader is None:
            raise ValueError(
                "Test split was not provided to BatchLoader "
                "(test_samples is None)."
            )
        return self._test_loader

    def reconstruct_predictions(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Optional[Any] = None,
    ) -> Dict[str, torch.Tensor]:
        """Reconstruct model-native outputs into canonical dataset field tensors.

        Default identity pass-through for loaders whose models operate directly
        on the canonical dataset layout (e.g., grid-based models using
        ``StandardBatchLoader``). Subclasses that partition spatial domains
        during collation override this method to invert the partition while
        preserving PyTorch autograd graphs.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Raw prediction tensors produced by ``ModelWrapper.forward``.
        batch : Optional[Any], default=None
            Corresponding input batch contract providing shape or metadata context.

        Returns
        -------
        Dict[str, torch.Tensor]
            Prediction dictionary augmented with canonical reconstructed fields.
        """
        return predictions

    def _build_loader(
        self,
        samples: SampleCollection,
        shuffle: bool,
        drop_last: bool = False,
    ) -> DataLoader[Any]:
        """Construct a PyTorch DataLoader wired to ``self._collate_batch``.

        Parameters
        ----------
        samples : SampleCollection
            Sequence of sample dicts or PyTorch Dataset.
        shuffle : bool
            Whether to shuffle sample indices each epoch.
        drop_last : bool, default=False
            Whether to drop the trailing incomplete batch.

        Returns
        -------
        DataLoader[Any]
            Configured PyTorch DataLoader instance.
        """
        return DataLoader(
            samples,  # type: ignore[arg-type]
            batch_size=self._batch_size,
            shuffle=shuffle,
            collate_fn=self._collate_batch,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            drop_last=drop_last,
        )

    @abstractmethod
    def _collate_batch(self, samples: Sequence[Dict[str, Any]]) -> Any:
        """Collate a sequence of raw sample dictionaries into a batch contract.

        Parameters
        ----------
        samples : Sequence[Dict[str, Any]]
            List of sample dictionaries drawn by the PyTorch DataLoader.

        Returns
        -------
        Any
            Collated batch conforming to ``self.BATCH_TYPE``.
        """
        pass


class ModelWrapper(ABC):
    """Abstract interface wrapping neural operator architectures.

    Houses and manages the neural network instance, declares the expected batch
    contract via ``EXPECTED_BATCH_TYPE``, isolates model-specific forward
    signatures, and standardizes output tensor representations.
    """

    EXPECTED_BATCH_TYPE: ClassVar[type] = object

    @abstractmethod
    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        """Execute the forward pass of the underlying neural network.

        Parameters
        ----------
        batch : Any
            Batched input contract conforming to ``EXPECTED_BATCH_TYPE``.

        Returns
        -------
        Dict[str, torch.Tensor]
            Standardized predictions dictionary containing predicted fields
            (e.g., ``displacements``).
        """
        pass

    @abstractmethod
    def get_torch_module(self) -> nn.Module:
        """Return the underlying PyTorch nn.Module for optimizer parameter registration.

        Returns
        -------
        nn.Module
            The encapsulated PyTorch neural network module.
        """
        pass


class LossEngine(ABC):
    """Abstract interface for calculating training and validation objectives."""

    @abstractmethod
    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the scalar backpropagation loss and individual component breakdowns.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Predicted tensors produced by a ModelWrapper.
        targets : Dict[str, torch.Tensor]
            Ground-truth target tensors from the batch.
        batch : Any
            The full input batch contract or dictionary (providing boundary
            conditions or geometry metadata if needed).

        Returns
        -------
        Tuple[torch.Tensor, Dict[str, float]]
            - Backpropagatable scalar loss tensor.
            - Dictionary of individual loss components formatted as scalar floats
              for logging.
        """
        pass


class KillSwitch(ABC):
    """Strategy interface for training health, divergence detection, and early stopping."""

    @abstractmethod
    def check_step(self, loss_val: float, grad_norm: float) -> bool:
        """Evaluate step metrics; return True if training must be aborted immediately.

        Parameters
        ----------
        loss_val : float
            Current batch loss value.
        grad_norm : float
            Gradient norm before clipping.

        Returns
        -------
        bool
            True if training must be aborted immediately; otherwise False.
        """
        pass

    @abstractmethod
    def check_epoch(self, metric_val: Optional[float]) -> bool:
        """Evaluate epoch validation metric; return True if early stopping is triggered.

        Parameters
        ----------
        metric_val : Optional[float]
            Validation metric for the completed epoch.

        Returns
        -------
        bool
            True if early stopping is triggered; otherwise False.
        """
        pass

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        del state


class LRReductionTrigger(ABC):
    """Strategy interface deciding when a dynamic LR scheduler should reduce LR.

    Concrete triggers evaluate epoch-level loss telemetry within the current
    constant-LR shelf and return ``True`` when the learning rate should be
    reduced. Triggers can be freely composed with ``AND`` / ``OR`` semantics via
    ``CompositeLRReductionTrigger``.
    """

    @abstractmethod
    def evaluate(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float] = None,
    ) -> bool:
        """Record completed-epoch losses and return True if LR should be reduced.

        Parameters
        ----------
        val_loss : Optional[float]
            Validation loss for the completed epoch.
        train_loss : Optional[float], default=None
            Optional training loss for the completed epoch.

        Returns
        -------
        bool
            True if this trigger recommends reducing the learning rate now.
        """
        pass

    @abstractmethod
    def reset_shelf(self) -> None:
        """Reset per-shelf buffers and streaks after a learning rate reduction."""
        pass

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        del state


class SafeguardPolicy(ABC):
    """Strategy interface detecting explosions or loss spikes for rollback recovery.

    Concrete policies inspect batch-level and/or epoch-level loss telemetry and
    return a human-readable trigger reason string when a rollback should occur
    (or ``None`` when training is healthy). Policies can be composed with
    ``AND`` / ``OR`` semantics via ``CompositeSafeguardPolicy``.
    """

    def check_step(self, loss_val: float, grad_norm: float) -> Optional[str]:
        """Evaluate step telemetry; return a trigger reason string or None.

        Parameters
        ----------
        loss_val : float
            Current mini-batch loss scalar.
        grad_norm : float
            Gradient norm before clipping.

        Returns
        -------
        Optional[str]
            Diagnostic trigger reason if mid-epoch rollback is required, else None.
        """
        del loss_val, grad_norm
        return None

    @abstractmethod
    def check_epoch(
        self,
        val_loss: Optional[float],
        train_loss: Optional[float],
        best_val_loss: float,
        epoch: int,
    ) -> Optional[str]:
        """Evaluate epoch telemetry; return a trigger reason string or None.

        Parameters
        ----------
        val_loss : Optional[float]
            Validation loss for the completed epoch.
        train_loss : Optional[float]
            Training loss for the completed epoch.
        best_val_loss : float
            Lowest healthy validation loss recorded prior to this epoch.
        epoch : int
            1-indexed completed epoch number.

        Returns
        -------
        Optional[str]
            Diagnostic trigger reason if end-of-epoch rollback is required, else None.
        """
        pass

    @abstractmethod
    def reset_after_rollback(self) -> None:
        """Reset transient spike buffers immediately after executing a rollback."""
        pass

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable internal state for checkpoint persistence."""
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore internal state from a checkpoint payload."""
        del state


class Optimizer(ABC):
    """Abstract interface (Bridge Abstraction) managing parameter updates and schedules."""

    def __init__(self, optimizer: Any) -> None:
        """Initialize the optimizer abstraction with the concrete PyTorch optimizer implementor.

        Parameters
        ----------
        optimizer : Any
            The underlying PyTorch-compatible optimizer implementor (e.g. AdamW, Lion).
        """
        self._optimizer = optimizer

    def zero_grad(self) -> None:
        """Reset parameter gradients before the backward pass."""
        self._optimizer.zero_grad()

    def get_learning_rate(self) -> float:
        """Retrieve current active learning rate from the primary parameter group.

        Returns
        -------
        float
            Active learning rate from the primary optimizer parameter group.
        """
        return float(self._optimizer.param_groups[0]["lr"])

    @abstractmethod
    def step(self, loss: torch.Tensor, max_grad_norm: Optional[float] = None) -> float:
        """Execute backward pass, gradient clipping, and parameter weight update.

        Parameters
        ----------
        loss : torch.Tensor
            Scalar loss tensor to backpropagate.
        max_grad_norm : Optional[float], default=None
            Maximum gradient norm threshold for clipping. If None, no clipping is applied.

        Returns
        -------
        float
            The computed gradient norm before clipping.
        """
        pass

    @abstractmethod
    def epoch_step(self, metric: Optional[float] = None) -> float:
        """Update learning rate schedules after epoch completion.

        Parameters
        ----------
        metric : Optional[float], default=None
            Validation metric for schedulers requiring feedback (e.g., ReduceLROnPlateau).

        Returns
        -------
        float
            The updated active learning rate.
        """
        pass


class CheckpointHandler(ABC):
    """Abstract interface managing atomic checkpoint persistence and state recovery."""

    @abstractmethod
    def save(
        self,
        epoch: int,
        model: nn.Module,
        metrics: Dict[str, float],
        is_best: bool,
        **extra_states: Any,
    ) -> Path:
        """Save a model checkpoint atomically to disk.

        Parameters
        ----------
        epoch : int
            Current training epoch index.
        model : nn.Module
            Neural network module containing weights to persist.
        metrics : Dict[str, float]
            Validation and training metrics evaluated at this epoch.
        is_best : bool
            Flag indicating whether this checkpoint achieved the best validation performance.
        **extra_states : Any
            Additional states to persist (e.g. optimizer_state_dict, scheduler_state_dict).

        Returns
        -------
        Path
            Absolute path to the persisted checkpoint file.
        """
        pass

    @abstractmethod
    def load_best(self, model: nn.Module) -> Dict[str, Any]:
        """Load the best recorded checkpoint weights into the given model.

        Parameters
        ----------
        model : nn.Module
            Target neural network module to populate with saved weights.

        Returns
        -------
        Dict[str, Any]
            Checkpoint metadata dictionary (epoch, metrics, optimizer state).
        """
        pass

    @abstractmethod
    def load_checkpoint(self, checkpoint_path: Path, model: nn.Module) -> Dict[str, Any]:
        """Load checkpoint weights from a specific path into the given model.

        Parameters
        ----------
        checkpoint_path : Path
            Path to the checkpoint file to load.
        model : nn.Module
            Target neural network module to populate with saved weights.

        Returns
        -------
        Dict[str, Any]
            Checkpoint metadata dictionary.
        """
        pass

    @abstractmethod
    def get_best_checkpoint_path(self) -> Optional[Path]:
        """Return the path to the best recorded checkpoint file.

        Returns
        -------
        Optional[Path]
            Path to the best checkpoint file, or None if no checkpoint has been saved.
        """
        pass

    @abstractmethod
    def get_latest_checkpoint_path(self) -> Optional[Path]:
        """Return the path to the latest recorded checkpoint file.

        Returns
        -------
        Optional[Path]
            Path to the latest checkpoint file, or None if no checkpoint has been saved.
        """
        pass


class TelemetryLogger(ABC):
    """Abstract interface for training telemetry observers and CLI monitors."""

    @abstractmethod
    def start_epoch(self, epoch: int, total_epochs: int, total_batches: int) -> None:
        """Notify logger that a new training epoch has started.

        Parameters
        ----------
        epoch : int
            Current epoch index (1-indexed).
        total_epochs : int
            Total planned epochs.
        total_batches : int
            Number of batches in the training loader.
        """
        pass

    @abstractmethod
    def update_batch(self, batch_idx: int, loss_val: float, lr: float) -> None:
        """Notify logger that an optimization step has finished for a batch.

        Parameters
        ----------
        batch_idx : int
            Current batch index within the epoch (1-indexed).
        loss_val : float
            Current batch scalar loss value.
        lr : float
            Current active learning rate.
        """
        pass

    @abstractmethod
    def end_epoch(
        self,
        epoch: int,
        total_epochs: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
    ) -> None:
        """Notify logger that an epoch and validation evaluation have completed.

        Parameters
        ----------
        epoch : int
            Completed epoch index.
        total_epochs : int
            Total planned epochs.
        train_metrics : Dict[str, float]
            Averaged metrics across training batches.
        val_metrics : Dict[str, float]
            Metrics evaluated on the validation partition.
        lr : float
            Active learning rate at the end of the epoch.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Clean up logging handlers, close open files, and finalize remote runs."""
        pass

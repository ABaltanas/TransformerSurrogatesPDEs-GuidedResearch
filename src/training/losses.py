"""Loss engines for surrogate model training and physical constraint enforcement."""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.training.interfaces import LossEngine


class RelativeL2LossEngine(LossEngine):
    """Calculates relative Frobenius L2 loss across predicted physical fields.

    Parameters
    ----------
    eps : float, default=1e-7
        Epsilon constant for numerical stability in division.
    """

    def __init__(self, eps: float = 1e-7) -> None:
        self.eps = eps

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute relative L2 loss for predictions against targets.

        Supports partitioned outputs (surface and volume) as well as full displacement
        tensors.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions ('surf_pred', 'vol_pred', 'displacements').
        targets : Dict[str, torch.Tensor]
            Dictionary containing ground-truth targets ('surf_data', 'vol_data', 'displacements').
        batch : Any
            Complete input batch contract or dictionary.

        Returns
        -------
        Tuple[torch.Tensor, Dict[str, float]]
            Backpropagatable total loss and breakdown dictionary.
        """
        loss_components: Dict[str, float] = {}

        # 1. Partitioned evaluation if model produced surf and vol predictions
        if "surf_pred" in predictions and "surf_data" in targets and "vol_pred" in predictions and "vol_data" in targets:
            surf_pred = predictions["surf_pred"]
            surf_true = targets["surf_data"]
            vol_pred = predictions["vol_pred"]
            vol_true = targets["vol_data"]

            # Surface relative L2
            surf_diff = torch.norm(surf_pred - surf_true, p=2, dim=-1)
            surf_norm = torch.norm(surf_true, p=2, dim=-1) + self.eps
            loss_surf = torch.mean(surf_diff / surf_norm)

            # Volume relative L2
            vol_diff = torch.norm(vol_pred - vol_true, p=2, dim=-1)
            vol_norm = torch.norm(vol_true, p=2, dim=-1) + self.eps
            loss_vol = torch.mean(vol_diff / vol_norm)

            total_loss = loss_surf + loss_vol
            loss_components["loss_surf"] = float(loss_surf.item())
            loss_components["loss_vol"] = float(loss_vol.item())
            loss_components["loss_total"] = float(total_loss.item())
            return total_loss, loss_components

        # 2. Unified displacement field evaluation
        pred_u = predictions["displacements"]
        true_u = targets["displacements"]

        diff = torch.norm(pred_u - true_u, p=2, dim=-1)
        norm = torch.norm(true_u, p=2, dim=-1) + self.eps
        total_loss = torch.mean(diff / norm)

        loss_components["loss_rel_l2"] = float(total_loss.item())
        loss_components["loss_total"] = float(total_loss.item())
        return total_loss, loss_components


class MSELossEngine(LossEngine):
    """Calculates standard Mean Squared Error (MSE) loss across target fields."""

    def __init__(self) -> None:
        self.criterion = nn.MSELoss()

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute mean squared error loss."""
        pred_u = predictions["displacements"]
        true_u = targets["displacements"]

        total_loss = self.criterion(pred_u, true_u)
        return total_loss, {
            "loss_mse": float(total_loss.item()),
            "loss_total": float(total_loss.item()),
        }


class CompositePhysicsLossEngine(LossEngine):
    """Combines relative L2 empirical loss with physical boundary contact penalties.

    Penalizes non-penetration constraint violations where the predicted workpiece
    surface coordinates exceed the rigid die boundary:
    Δ = max(0, y_workpiece - y_die)

    Parameters
    ----------
    lambda_contact : float, default=0.1
        Weight multiplier for the contact non-penetration penalty term.
    eps : float, default=1e-7
        Numerical stability constant for division in relative L2 norm.
    """

    def __init__(self, lambda_contact: float = 0.1, eps: float = 1e-7) -> None:
        self.base_engine = RelativeL2LossEngine(eps=eps)
        self.lambda_contact = lambda_contact

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined empirical and physical penalty loss."""
        base_loss, components = self.base_engine.compute(predictions, targets, batch)

        coords_x0: Optional[torch.Tensor] = None
        die_raw: Optional[torch.Tensor] = None

        if hasattr(batch, "metadata") and isinstance(batch.metadata, dict):
            coords_x0 = batch.metadata.get("coords_initial")
            die_raw = batch.metadata.get("die_boundary_raw")
        elif isinstance(batch, dict):
            coords_x0 = batch.get("coords_initial")
            die_raw = batch.get("die_boundary_raw")

        # Check if full 4D mesh coordinates and die contour are present for penetration
        if (
            coords_x0 is not None
            and die_raw is not None
            and "displacements" in predictions
            and predictions["displacements"].ndim == 4
        ):
            pred_u = predictions["displacements"]  # (B, 101, 31, 2)

            # Auto-detect top contacting surface index (0 for descending-y datasets)
            top_idx = (
                0
                if coords_x0.shape[2] > 1
                and float(coords_x0[:, :, 0, 1].mean().item())
                > float(coords_x0[:, :, -1, 1].mean().item())
                else -1
            )
            surf_x0 = coords_x0[:, :, top_idx, :]  # (B, 101, 2)
            surf_u = pred_u[:, :, top_idx, :]  # (B, 101, 2)
            surf_y_pred = surf_x0[:, :, 1] + surf_u[:, :, 1]
            die_y = die_raw[:, :, 1]

            # Penalize penetration: y_pred > die_y
            penetration = torch.relu(surf_y_pred - die_y)
            contact_loss = torch.mean(penetration ** 2)

            total_loss = base_loss + self.lambda_contact * contact_loss
            components["loss_contact"] = float(contact_loss.item())
            components["loss_total"] = float(total_loss.item())
            return total_loss, components

        return base_loss, components


class SMARTCombinedRelL2LossEngine(LossEngine):
    """Computes SMART's native channel-wise combined relative L2 loss.

    Follows ``RelL2Loss(dim=-2, eps=1e-5, reduction='sum')`` and
    ``CombinedLoss`` from ``external/smart/smart/loss/losses.py``:
    reduces squared errors and ground-truth norms over spatial nodes
    (``dim=-2``), clamps denominator squared norms below ``eps`` to ``eps``,
    averages the square-root ratios across batch and channels, and sums the
    independent surface and volume losses.

    Parameters
    ----------
    eps : float, default=1e-5
        Minimum squared-norm floor applied before division to prevent
        numerical blow-up on near-zero channels (must be > 0.0).

    Raises
    ------
    ValueError
        If ``eps <= 0.0``.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}.")
        self.eps: float = float(eps)

    def _compute_partition_loss(
        self,
        pred: torch.Tensor,
        true: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SMART channel-wise relative L2 loss over spatial nodes.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted field tensor of shape ``(B, N, C)`` or ``(B, ..., C)``.
        true : torch.Tensor
            Ground-truth field tensor matching ``pred.shape``.

        Returns
        -------
        torch.Tensor
            Scalar loss averaged over batch and channels.

        Raises
        ------
        ValueError
            If ``pred.shape != true.shape`` or ``pred.ndim < 2``.
        """
        if pred.shape != true.shape:
            raise ValueError(
                f"Shape mismatch: pred has shape {tuple(pred.shape)}, "
                f"true has shape {tuple(true.shape)}."
            )
        if pred.ndim < 2:
            raise ValueError(
                f"Expected tensors with at least 2 dimensions, got {pred.ndim}."
            )
        if pred.ndim > 3:
            batch_size = int(pred.shape[0])
            channels = int(pred.shape[-1])
            pred = pred.reshape(batch_size, -1, channels)
            true = true.reshape(batch_size, -1, channels)

        y_norm_sq = torch.sum(true.pow(2), dim=-2)
        y_norm_sq = torch.where(
            y_norm_sq < self.eps,
            torch.full_like(y_norm_sq, self.eps),
            y_norm_sq,
        )
        diff_sq = torch.sum((pred - true).pow(2), dim=-2)
        return torch.sqrt(diff_sq / y_norm_sq).mean()

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute SMART's combined surface-plus-volume relative L2 objective.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Dictionary containing ``'surf_pred'`` and ``'vol_pred'``, or
            unified ``'displacements'``.
        targets : Dict[str, torch.Tensor]
            Dictionary containing ``'surf_data'`` and ``'vol_data'``, or
            unified ``'displacements'``.
        batch : Any
            Complete input batch contract or dictionary (unused).

        Returns
        -------
        Tuple[torch.Tensor, Dict[str, float]]
            Scalar backpropagation loss and breakdown dictionary.
        """
        del batch
        if (
            "surf_pred" in predictions
            and "surf_data" in targets
            and "vol_pred" in predictions
            and "vol_data" in targets
        ):
            loss_surf = self._compute_partition_loss(
                predictions["surf_pred"],
                targets["surf_data"],
            )
            loss_vol = self._compute_partition_loss(
                predictions["vol_pred"],
                targets["vol_data"],
            )
            total_loss = loss_surf + loss_vol
            return total_loss, {
                "loss_surf": float(loss_surf.item()),
                "loss_vol": float(loss_vol.item()),
                "loss_total": float(total_loss.item()),
            }

        total_loss = self._compute_partition_loss(
            predictions["displacements"],
            targets["displacements"],
        )
        return total_loss, {
            "loss_rel_l2": float(total_loss.item()),
            "loss_total": float(total_loss.item()),
        }


class UPDEtChannelRelL2LossEngine(LossEngine):
    """Computes uPDEt's native channel-averaged relative L2 loss.

    Implements Equation (6) from ``doc/papers/uPDET.pdf`` (Appendix B, p. 17):
    ``L_rel(y, y_hat) = (1/C) * sum_c ||y_{:,c} - y_hat_{:,c}||_2 / (||y_{:,c}||_2 + eps)``,
    where the Euclidean norm is taken over spatial nodes (``dim=-2``). When
    surface and volume partitions are present, all surface and volume channels
    receive equal ``1 / (C_s + C_v)`` weighting.

    Parameters
    ----------
    eps : float, default=1e-8
        Additive numerical stability constant for denominator norms
        (must be > 0.0).

    Raises
    ------
    ValueError
        If ``eps <= 0.0``.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}.")
        self.eps: float = float(eps)

    def _compute_channel_rel_l2(
        self,
        pred: torch.Tensor,
        true: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-sample, per-channel relative L2 norms over spatial nodes.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted field tensor of shape ``(B, N, C)`` or ``(B, ..., C)``.
        true : torch.Tensor
            Ground-truth field tensor matching ``pred.shape``.

        Returns
        -------
        torch.Tensor
            Relative L2 error tensor of shape ``(B, C)``.

        Raises
        ------
        ValueError
            If ``pred.shape != true.shape`` or ``pred.ndim < 2``.
        """
        if pred.shape != true.shape:
            raise ValueError(
                f"Shape mismatch: pred has shape {tuple(pred.shape)}, "
                f"true has shape {tuple(true.shape)}."
            )
        if pred.ndim < 2:
            raise ValueError(
                f"Expected tensors with at least 2 dimensions, got {pred.ndim}."
            )
        if pred.ndim > 3:
            batch_size = int(pred.shape[0])
            channels = int(pred.shape[-1])
            pred = pred.reshape(batch_size, -1, channels)
            true = true.reshape(batch_size, -1, channels)

        diff_norm = torch.linalg.vector_norm(pred - true, ord=2, dim=-2)
        true_norm = torch.linalg.vector_norm(true, ord=2, dim=-2) + self.eps
        return diff_norm / true_norm

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute uPDEt's channel-averaged relative L2 objective.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Dictionary containing ``'surf_pred'`` and ``'vol_pred'``, or
            unified ``'displacements'``.
        targets : Dict[str, torch.Tensor]
            Dictionary containing ``'surf_data'`` and ``'vol_data'``, or
            unified ``'displacements'``.
        batch : Any
            Complete input batch contract or dictionary (unused).

        Returns
        -------
        Tuple[torch.Tensor, Dict[str, float]]
            Scalar backpropagation loss and breakdown dictionary.
        """
        del batch
        if (
            "surf_pred" in predictions
            and "surf_data" in targets
            and "vol_pred" in predictions
            and "vol_data" in targets
        ):
            surf_rel = self._compute_channel_rel_l2(
                predictions["surf_pred"],
                targets["surf_data"],
            )
            vol_rel = self._compute_channel_rel_l2(
                predictions["vol_pred"],
                targets["vol_data"],
            )
            loss_surf = surf_rel.mean()
            loss_vol = vol_rel.mean()
            total_loss = torch.cat([surf_rel, vol_rel], dim=-1).mean()
            return total_loss, {
                "loss_surf": float(loss_surf.item()),
                "loss_vol": float(loss_vol.item()),
                "loss_total": float(total_loss.item()),
            }

        rel = self._compute_channel_rel_l2(
            predictions["displacements"],
            targets["displacements"],
        )
        total_loss = rel.mean()
        return total_loss, {
            "loss_rel_l2": float(total_loss.item()),
            "loss_total": float(total_loss.item()),
        }


class PLTPerSampleRelL2LossEngine(LossEngine):
    """Computes PLT's native per-sample relative Frobenius L2 loss.

    Implements ``per_sample_relative_l2`` from
    ``external/PLT/experiments/structured_common/metrics.py``, flattening all
    spatial nodes and field channels per sample and averaging across the batch
    so gradient magnitudes are batch-size invariant and exact under gradient
    accumulation.

    Parameters
    ----------
    eps : float, default=1e-8
        Additive numerical stability constant for per-sample denominator norms
        (must be > 0.0).

    Raises
    ------
    ValueError
        If ``eps <= 0.0``.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}.")
        self.eps: float = float(eps)

    def compute(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        batch: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute batch-mean per-sample relative Frobenius L2 loss.

        Parameters
        ----------
        predictions : Dict[str, torch.Tensor]
            Dictionary containing ``'displacements'`` or native
            ``'field_pred'`` tensor of shape ``(B, ...)``.
        targets : Dict[str, torch.Tensor]
            Dictionary containing ``'displacements'`` tensor matching
            prediction shape.
        batch : Any
            Complete input batch contract or dictionary (unused).

        Returns
        -------
        Tuple[torch.Tensor, Dict[str, float]]
            Scalar backpropagation loss and breakdown dictionary.

        Raises
        ------
        ValueError
            If prediction and target shapes do not match.
        """
        del batch
        pred_u = (
            predictions["displacements"]
            if "displacements" in predictions
            else predictions["field_pred"]
        )
        true_u = targets["displacements"]
        if pred_u.shape != true_u.shape:
            raise ValueError(
                f"Shape mismatch: pred has shape {tuple(pred_u.shape)}, "
                f"true has shape {tuple(true_u.shape)}."
            )

        batch_size = int(pred_u.shape[0])
        numerator = torch.linalg.vector_norm(
            (pred_u - true_u).reshape(batch_size, -1),
            ord=2,
            dim=1,
        )
        denominator = (
            torch.linalg.vector_norm(
                true_u.reshape(batch_size, -1),
                ord=2,
                dim=1,
            )
            + self.eps
        )
        total_loss = torch.mean(numerator / denominator)
        return total_loss, {
            "loss_rel_l2": float(total_loss.item()),
            "loss_total": float(total_loss.item()),
        }

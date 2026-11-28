"""ModelWrapper implementation for the uPDEt-KNN surrogate architecture."""

from pathlib import Path
import sys
from typing import Any, ClassVar, Dict, List, Optional, Type, Union

import torch
import torch.nn as nn

# Ensure external/updet directory is discoverable on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_UPDET_DIR = _PROJECT_ROOT / "external" / "updet"
if _UPDET_DIR.exists() and str(_UPDET_DIR) not in sys.path:
    sys.path.insert(0, str(_UPDET_DIR))

try:
    from updet import PointCloudModel
except ImportError:
    PointCloudModel = None  # Fallback if external/updet is unavailable

from src.training.contracts import SurfVolBatch
from src.training.interfaces import ModelWrapper


def _normalize_level_param(
    value: Union[int, float, List[Any]],
    name: str,
    num_levels: int,
) -> List[Any]:
    """Expand a scalar or sequence hyperparameter across all hierarchy levels.

    Parameters
    ----------
    value : Union[int, float, List[Any]]
        Scalar value to broadcast or per-level list.
    name : str
        Configuration key name used in validation error messages.
    num_levels : int
        Number of hierarchy levels in the U-Net architecture.

    Returns
    -------
    List[Any]
        List of length ``num_levels``.

    Raises
    ------
    ValueError
        If ``value`` is empty or has a length incompatible with ``num_levels``.
    """
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise ValueError(f"Config '{name}' must not be empty.")
        values = list(value)
    else:
        values = [value]

    if len(values) == 1 and num_levels > 1:
        values = values * num_levels
    if len(values) != num_levels:
        raise ValueError(
            f"Config '{name}' must have 1 entry or {num_levels} entries, "
            f"got {len(values)}."
        )
    return values


class UPDEtModelWrapper(ModelWrapper):
    """Dataset-agnostic wrapper encapsulating uPDEt-KNN (PointCloudModel).

    Consumes typed ``SurfVolBatch`` contracts, unpacks boundary geometry and
    surface/volume query coordinates into ``PointCloudModel`` in query mode,
    and returns native partitioned surface and volume prediction tensors.
    Canonical physical field reconstruction is owned by the paired
    ``BatchLoader``.

    Parameters
    ----------
    config : Optional[Dict[str, Any]], default=None
        Hyperparameter configuration dictionary for ``PointCloudModel``.
        Defaults target the 2D elastoplastic forging benchmark
        (``spatial_dim=2``, ``dim=[64, 128]``, ``num_layers=[2, 2]``,
        ``num_heads=[4, 8]``, ``ball_size=[32, 32]``, ``strides=[4]``).
    model_cls : Optional[Type[nn.Module]], default=None
        Optional model class override for dependency injection in CPU unit
        tests. Defaults to ``PointCloudModel`` imported from
        ``external/updet/updet.py``.

    Raises
    ------
    ImportError
        If ``PointCloudModel`` cannot be imported and ``model_cls`` is None.
    ValueError
        If the configuration violates query-mode, RoPE divisibility, stride,
        coordinate-padding, or precision constraints.
    """

    EXPECTED_BATCH_TYPE: ClassVar[type] = SurfVolBatch

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        model_cls: Optional[Type[nn.Module]] = None,
    ) -> None:
        resolved_cls = model_cls if model_cls is not None else PointCloudModel
        if resolved_cls is None:
            raise ImportError(
                "Failed to import PointCloudModel from external/updet/updet.py. "
                "Ensure external/updet/updet.py is present and its dependencies "
                "are installed."
            )

        cfg = config or {}

        self.spatial_dim: int = int(cfg.get("spatial_dim", 2))
        self.pad_2d_to_3d: bool = bool(cfg.get("pad_2d_to_3d", False))
        if self.pad_2d_to_3d and self.spatial_dim != 2:
            raise ValueError(
                f"pad_2d_to_3d=True requires spatial_dim=2, got {self.spatial_dim}."
            )
        self.effective_spatial_dim: int = (
            3 if self.pad_2d_to_3d else self.spatial_dim
        )

        self.in_channels: int = int(cfg.get("in_channels", 0))
        self.out_channels: int = int(cfg.get("out_channels", 2))
        self.surface_channels: int = int(cfg.get("surface_channels", 2))
        self.volume_channels: int = int(cfg.get("volume_channels", 2))
        if (self.surface_channels + self.volume_channels) <= 0:
            raise ValueError(
                "UPDEtModelWrapper requires query mode: "
                "surface_channels + volume_channels must be > 0."
            )

        # Support both native 'cond_dim' and SMART-compatible 'parameter_channels'
        if "cond_dim" in cfg:
            self.cond_dim: int = int(cfg["cond_dim"])
        else:
            self.cond_dim = int(cfg.get("parameter_channels", 0))
        if self.cond_dim < 0:
            raise ValueError(f"cond_dim must be non-negative, got {self.cond_dim}.")

        raw_dim = cfg.get("dim", [64, 128])
        if isinstance(raw_dim, (list, tuple)):
            if len(raw_dim) == 0:
                raise ValueError("Config 'dim' must contain at least one level.")
            self.dim: Union[int, List[int]] = [int(d) for d in raw_dim]
            dim_levels: List[int] = list(self.dim)
        else:
            self.dim = int(raw_dim)
            dim_levels = [self.dim]
        num_levels = len(dim_levels)

        raw_layers = cfg.get("num_layers", [2] * num_levels)
        self.num_layers: Union[int, List[int]] = (
            [int(v) for v in raw_layers]
            if isinstance(raw_layers, (list, tuple))
            else int(raw_layers)
        )

        default_heads: List[int] = [4, 8] if num_levels == 2 else [4] * num_levels
        raw_heads = cfg.get("num_heads", default_heads)
        self.num_heads: Union[int, List[int]] = (
            [int(v) for v in raw_heads]
            if isinstance(raw_heads, (list, tuple))
            else int(raw_heads)
        )

        raw_ball_size = cfg.get("ball_size", [32] * num_levels)
        self.ball_size: Union[int, List[int]] = (
            [int(v) for v in raw_ball_size]
            if isinstance(raw_ball_size, (list, tuple))
            else int(raw_ball_size)
        )

        num_transitions = max(0, num_levels - 1)
        default_strides: Optional[List[int]] = (
            [4] * num_transitions if num_transitions > 0 else None
        )
        raw_strides = cfg.get("strides", default_strides)
        if raw_strides is None:
            self.strides: Optional[List[int]] = None
        elif isinstance(raw_strides, (list, tuple)):
            self.strides = [int(v) for v in raw_strides]
        else:
            self.strides = [int(raw_strides)] * num_transitions

        # Validate per-level hierarchy & RoPE divisibility constraints
        head_levels = _normalize_level_param(self.num_heads, "num_heads", num_levels)
        _normalize_level_param(self.num_layers, "num_layers", num_levels)
        _normalize_level_param(self.ball_size, "ball_size", num_levels)

        for level_idx, (dim_l, heads_l) in enumerate(zip(dim_levels, head_levels)):
            if heads_l <= 0:
                raise ValueError(
                    f"Level {level_idx}: num_heads must be > 0, got {heads_l}."
                )
            if dim_l % heads_l != 0:
                raise ValueError(
                    f"Level {level_idx}: dim ({dim_l}) must be divisible by "
                    f"num_heads ({heads_l})."
                )
            head_dim = dim_l // heads_l
            if head_dim % 2 != 0:
                raise ValueError(
                    f"Level {level_idx}: head_dim ({head_dim}) must be even "
                    "for RotaryPositionalEmbedding."
                )
            if head_dim < 2 * self.effective_spatial_dim:
                raise ValueError(
                    f"Level {level_idx}: head_dim ({head_dim}) must be >= "
                    f"{2 * self.effective_spatial_dim} for spatial_dim="
                    f"{self.effective_spatial_dim}."
                )

        if self.strides is not None:
            if num_transitions == 0 and len(self.strides) > 0:
                raise ValueError(
                    "Config 'strides' must be empty or None when num_levels == 1."
                )
            if num_transitions > 0 and len(self.strides) == 1 and num_transitions > 1:
                self.strides = self.strides * num_transitions
            if len(self.strides) != num_transitions:
                raise ValueError(
                    f"Config 'strides' must have {num_transitions} entries "
                    f"for {num_levels} levels, got {len(self.strides)}."
                )

        self.dropout: float = float(cfg.get("dropout", 0.0))
        self.activation: str = str(cfg.get("activation", "gelu"))
        self.mlp_ratio: float = float(cfg.get("mlp_ratio", 2.0))
        self.rotate: bool = bool(cfg.get("rotate", True))
        self.use_checkpointing: bool = bool(cfg.get("use_checkpointing", False))
        self.precision: str = str(cfg.get("precision", "fp32"))
        if self.precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError(
                f"Unsupported precision '{self.precision}'. "
                "Expected one of {'fp32', 'bf16', 'fp16'}."
            )

        raw_query_pct = cfg.get("query_percentage", 1.0)
        if isinstance(raw_query_pct, (list, tuple)):
            self.query_percentage: Union[float, List[float]] = [
                float(v) for v in raw_query_pct
            ]
        else:
            self.query_percentage = float(raw_query_pct)
        _normalize_level_param(self.query_percentage, "query_percentage", num_levels)

        self.unpool_knn_k: int = int(cfg.get("unpool_knn_k", 4))
        if self.unpool_knn_k <= 0:
            raise ValueError(
                f"unpool_knn_k must be > 0, got {self.unpool_knn_k}."
            )

        self._model: nn.Module = resolved_cls(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            dim=self.dim,
            cond_dim=self.cond_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            spatial_dim=self.effective_spatial_dim,
            dropout=self.dropout,
            activation=self.activation,
            mlp_ratio=self.mlp_ratio,
            ball_size=self.ball_size,
            strides=self.strides,
            rotate=self.rotate,
            use_checkpointing=self.use_checkpointing,
            precision=self.precision,
            surface_channels=self.surface_channels,
            volume_channels=self.volume_channels,
            query_percentage=self.query_percentage,
            unpool_knn_k=self.unpool_knn_k,
        )

    def _prepare_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """Optionally zero-pad 2D coordinates to 3D for 3D-only balltree builds.

        Parameters
        ----------
        coords : torch.Tensor
            Coordinate tensor of shape ``(B, N, D)``.

        Returns
        -------
        torch.Tensor
            Original tensor if ``pad_2d_to_3d`` is False, or zero-padded tensor
            of shape ``(B, N, 3)`` if ``pad_2d_to_3d`` is True.
        """
        if not self.pad_2d_to_3d:
            return coords
        zeros = torch.zeros(
            (*coords.shape[:-1], 1),
            device=coords.device,
            dtype=coords.dtype,
        )
        return torch.cat([coords, zeros], dim=-1)

    def _prepare_params(
        self,
        params: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Normalize conditioning parameters to 2D ``(B, cond_dim)`` or None.

        Parameters
        ----------
        params : Optional[torch.Tensor]
            Conditioning parameter tensor from ``SurfVolBatch.params``.

        Returns
        -------
        Optional[torch.Tensor]
            2D tensor of shape ``(B, cond_dim)``, or None when ``cond_dim == 0``.

        Raises
        ------
        ValueError
            If ``cond_dim > 0`` and ``params`` is None or has an incompatible shape.
        """
        if self.cond_dim == 0:
            return None
        if params is None:
            raise ValueError(
                f"batch.params must be provided when cond_dim={self.cond_dim} > 0."
            )
        if params.ndim == 3 and params.shape[1] == 1:
            params = params.squeeze(1)
        if params.ndim != 2 or params.shape[-1] != self.cond_dim:
            raise ValueError(
                f"Expected params of shape (B, {self.cond_dim}) or "
                f"(B, 1, {self.cond_dim}), got {tuple(params.shape)}."
            )
        return params

    def forward(self, batch: SurfVolBatch) -> Dict[str, torch.Tensor]:
        """Execute forward pass through uPDEt-KNN and return partitioned outputs.

        Parameters
        ----------
        batch : SurfVolBatch
            Typed surface/volume batch contract carrying ``geo``,
            ``surf_query_pos``, ``vol_query_pos``, and optional ``params``.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing:
            - ``'surf_pred'``: ``(B, N_surf, C_surf)`` surface predictions.
            - ``'vol_pred'``: ``(B, N_vol, C_vol)`` volume predictions.
        """
        pos = self._prepare_coords(batch.geo)
        surf_query_pos = self._prepare_coords(batch.surf_query_pos)
        vol_query_pos = self._prepare_coords(batch.vol_query_pos)
        params = self._prepare_params(batch.params)

        _support_out, y_hat_surf, y_hat_vol = self._model(
            pos=pos,
            values=None,
            params=params,
            surf_query_pos=surf_query_pos,
            vol_query_pos=vol_query_pos,
        )

        return {
            "surf_pred": y_hat_surf,
            "vol_pred": y_hat_vol,
        }

    def get_torch_module(self) -> nn.Module:
        """Return encapsulated PointCloudModel PyTorch module.

        Returns
        -------
        nn.Module
            The internal uPDEt ``PointCloudModel`` instance.
        """
        return self._model

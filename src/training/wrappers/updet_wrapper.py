"""ModelWrapper implementation for the uPDEt-KNN surrogate architecture."""

from pathlib import Path
import sys
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type, Union
import warnings

import torch
import torch.nn as nn

# Ensure external/updet directory is discoverable on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_UPDET_DIR = _PROJECT_ROOT / "external" / "updet"
if _UPDET_DIR.exists() and str(_UPDET_DIR) not in sys.path:
    sys.path.insert(0, str(_UPDET_DIR))

try:
    import updet as _updet_module
    from updet import (
        BallFlashAttention,
        PointCloudCrossAttention,
        PointCloudModel,
    )
except ImportError:
    _updet_module = None
    BallFlashAttention = None  # Fallback if external/updet is unavailable
    PointCloudCrossAttention = None
    PointCloudModel = None

try:
    from updet_sdpa import (
        BallSDPAAttention,
        PointCloudCrossSDPAAttention,
    )
except ImportError:
    BallSDPAAttention = None
    PointCloudCrossSDPAAttention = None

from src.training.contracts import SurfVolBatch
from src.training.interfaces import ModelWrapper


def _resolve_device_arg(
    device: Optional[Union[str, torch.device]],
) -> Optional[torch.device]:
    """Normalize an optional device specifier into a ``torch.device`` or None.

    Parameters
    ----------
    device : Optional[Union[str, torch.device]]
        Target device string (e.g., ``'cuda'``, ``'cpu'``), ``torch.device``,
        or ``None``.

    Returns
    -------
    Optional[torch.device]
        Parsed ``torch.device`` instance or ``None``.
    """
    if device is None:
        return None
    return device if isinstance(device, torch.device) else torch.device(device)


def _cuda_ampere_bf16_available(
    device: Optional[torch.device] = None,
) -> bool:
    """Return True when the target CUDA GPU supports native Ampere+ bf16 (SM >= 8.0).

    Checking compute capability ``major >= 8`` avoids false positives from
    PyTorch 2.3+ ``is_bf16_supported(including_emulation=True)`` on Pascal or
    Turing hardware.

    Parameters
    ----------
    device : Optional[torch.device], default=None
        Optional target device. If CPU, returns False immediately.

    Returns
    -------
    bool
        True if CUDA is available, compute capability is SM >= 8.0, and
        ``torch.cuda.is_bf16_supported()`` is True.
    """
    if device is not None and device.type == "cpu":
        return False
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    return bool(torch.cuda.is_bf16_supported())


def _is_pascal_gp102(device: Optional[torch.device] = None) -> bool:
    """Return True when the target CUDA device is a Pascal SM 6.1 GPU (e.g., GTX 1080 Ti).

    Parameters
    ----------
    device : Optional[torch.device], default=None
        Optional target device.

    Returns
    -------
    bool
        True if CUDA is available and compute capability is ``(6, 1)``.
    """
    if device is not None and device.type == "cpu":
        return False
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) == (6, 1)


def _flash_attn_available() -> bool:
    """Return True when ``flash_attn`` functions were imported by ``external/updet/updet.py``.

    Returns
    -------
    bool
        True if both ``flash_attn_func`` and ``flash_attn_qkvpacked_func`` are
        available in ``updet``.
    """
    if _updet_module is None:
        return False
    return (
        getattr(_updet_module, "flash_attn_func", None) is not None
        and getattr(_updet_module, "flash_attn_qkvpacked_func", None) is not None
    )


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


class _UPDEtModelBuilder:
    """Internal Factory / Builder for constructing hardware-adapted uPDEt models.

    Inspects the active host environment (CUDA availability, SM >= 8.0 native
    ``bf16`` support, and ``flash_attn`` availability), resolves the attention
    backend and effective precision, instantiates ``PointCloudModel``, and
    applies post-construction Module Surgery to replace ``BallFlashAttention``
    and ``PointCloudCrossAttention`` with ``BallSDPAAttention`` and
    ``PointCloudCrossSDPAAttention`` only when SDPA fallback is selected.

    On Ampere+ GPUs with ``flash_attn`` installed, the returned
    ``PointCloudModel`` is left completely unmodified.
    """

    VALID_BACKENDS: ClassVar[Tuple[str, ...]] = ("auto", "flash", "sdpa")

    @classmethod
    def resolve_backend(
        cls,
        mode: str = "auto",
        device: Optional[torch.device] = None,
    ) -> str:
        """Resolve the concrete attention backend (``'flash'`` or ``'sdpa'``).

        Parameters
        ----------
        mode : str, default='auto'
            Requested attention backend mode: ``'auto'``, ``'flash'``, or ``'sdpa'``.
        device : Optional[torch.device], default=None
            Optional target execution device.

        Returns
        -------
        str
            Concrete backend identifier: ``'flash'`` or ``'sdpa'``.

        Raises
        ------
        ValueError
            If ``mode`` is not one of ``{'auto', 'flash', 'sdpa'}``.
        """
        normalized = str(mode).strip().lower()
        if normalized not in cls.VALID_BACKENDS:
            raise ValueError(
                f"Unsupported attention_backend '{mode}'. "
                f"Expected one of {set(cls.VALID_BACKENDS)}."
            )
        if normalized in {"flash", "sdpa"}:
            return normalized
        if (
            (device is None or device.type != "cpu")
            and _flash_attn_available()
            and _cuda_ampere_bf16_available(device)
        ):
            return "flash"
        return "sdpa"

    @staticmethod
    def resolve_precision(
        requested_precision: str,
        resolved_backend: str,
        device: Optional[torch.device] = None,
    ) -> str:
        """Resolve effective internal model precision for the target hardware.

        Auto-downgrades ``'bf16'`` to ``'fp32'`` with a warning when native
        Ampere+ ``bf16`` is unavailable, and warns if ``'fp16'`` is explicitly
        requested on consumer Pascal GP102 (SM 6.1) where FP16 runs at 1/64th
        of FP32 throughput.

        Parameters
        ----------
        requested_precision : str
            Validated precision string (``'fp32'``, ``'bf16'``, or ``'fp16'``).
        resolved_backend : str
            Concrete attention backend (``'flash'`` or ``'sdpa'``).
        device : Optional[torch.device], default=None
            Optional target execution device.

        Returns
        -------
        str
            Effective precision passed into ``PointCloudModel``.
        """
        if requested_precision == "bf16" and not _cuda_ampere_bf16_available(device):
            warnings.warn(
                "Requested precision='bf16' is unsupported on this device "
                "(requires CUDA SM >= 8.0 with native bf16 support). "
                f"Downgrading precision to 'fp32' with attention_backend='{resolved_backend}'.",
                UserWarning,
                stacklevel=3,
            )
            return "fp32"

        if requested_precision == "fp16" and _is_pascal_gp102(device):
            warnings.warn(
                "Requested precision='fp16' on Pascal SM 6.1 (GP102, e.g. GTX 1080 Ti), "
                "which lacks Tensor Cores and executes FP16 at 1/64th of FP32 throughput. "
                "Consider using precision='fp32' instead.",
                UserWarning,
                stacklevel=3,
            )

        return requested_precision

    @staticmethod
    def _inject_sdpa_attention(model: nn.Module, spatial_dim: int) -> int:
        """Replace FlashAttention submodules on ``model`` with SDPA subclasses in-place.

        Iterates over ``PointCloudModel``'s public block lists
        (``encoder_blocks``, ``decoder_blocks``, ``query_encoder_blocks``,
        ``query_decoder_blocks``), instantiates ``BallSDPAAttention`` or
        ``PointCloudCrossSDPAAttention``, copies weights via ``load_state_dict``
        to guarantee exact ``state_dict`` key compatibility, and assigns the
        replacement directly to ``block.attention``.

        Parameters
        ----------
        model : nn.Module
            Instantiated ``PointCloudModel`` (or compatible stub module).
        spatial_dim : int
            Effective coordinate dimensionality used by RoPE layers.

        Returns
        -------
        int
            Total number of attention submodules replaced.

        Raises
        ------
        ImportError
            If FlashAttention modules are present on ``model`` but
            ``external/updet/updet_sdpa.py`` could not be imported.
        """
        replaced = 0

        ball_collections = [
            getattr(model, attr, None)
            for attr in ("encoder_blocks", "decoder_blocks")
        ]
        for level_list in ball_collections:
            if level_list is None:
                continue
            for level_blocks in level_list:
                for block in level_blocks:
                    old_attn = getattr(block, "attention", None)
                    if (
                        BallFlashAttention is not None
                        and isinstance(old_attn, BallFlashAttention)
                        and (
                            BallSDPAAttention is None
                            or not isinstance(old_attn, BallSDPAAttention)
                        )
                    ):
                        if BallSDPAAttention is None:
                            raise ImportError(
                                "Failed to import BallSDPAAttention from "
                                "external/updet/updet_sdpa.py."
                            )
                        new_attn = BallSDPAAttention(
                            dim=old_attn.dim,
                            num_heads=old_attn.num_heads,
                            ball_size=old_attn.ball_size,
                            spatial_dim=spatial_dim,
                            dropout=old_attn.dropout.p,
                        )
                        new_attn.load_state_dict(old_attn.state_dict())
                        new_attn.train(old_attn.training)
                        block.attention = new_attn
                        replaced += 1

        query_collections = [
            getattr(model, attr, None)
            for attr in ("query_encoder_blocks", "query_decoder_blocks")
        ]
        for level_list in query_collections:
            if level_list is None:
                continue
            for level_blocks in level_list:
                for block in level_blocks:
                    old_attn = getattr(block, "attention", None)
                    if (
                        PointCloudCrossAttention is not None
                        and isinstance(old_attn, PointCloudCrossAttention)
                        and (
                            PointCloudCrossSDPAAttention is None
                            or not isinstance(old_attn, PointCloudCrossSDPAAttention)
                        )
                    ):
                        if PointCloudCrossSDPAAttention is None:
                            raise ImportError(
                                "Failed to import PointCloudCrossSDPAAttention from "
                                "external/updet/updet_sdpa.py."
                            )
                        new_attn = PointCloudCrossSDPAAttention(
                            dim_q=int(old_attn.norm_q.normalized_shape[0]),
                            dim_kv=int(old_attn.norm_kv.normalized_shape[0]),
                            out_dim=old_attn.out_dim,
                            num_heads=old_attn.num_heads,
                            spatial_dim=spatial_dim,
                            dropout=old_attn.dropout.p,
                        )
                        new_attn.load_state_dict(old_attn.state_dict())
                        new_attn.train(old_attn.training)
                        block.attention = new_attn
                        replaced += 1

        return replaced

    @classmethod
    def build(
        cls,
        model_cls: Type[nn.Module],
        model_kwargs: Dict[str, Any],
        attention_backend_mode: str = "auto",
        device: Optional[torch.device] = None,
    ) -> Tuple[nn.Module, str, str]:
        """Construct and optionally adapt a uPDEt ``PointCloudModel`` instance.

        Parameters
        ----------
        model_cls : Type[nn.Module]
            Model class to instantiate (``PointCloudModel`` or test stub).
        model_kwargs : Dict[str, Any]
            Validated keyword arguments for ``model_cls``.
        attention_backend_mode : str, default='auto'
            Requested attention backend mode (``'auto'``, ``'flash'``, or ``'sdpa'``).
        device : Optional[torch.device], default=None
            Optional target execution device for hardware capability checks.

        Returns
        -------
        Tuple[nn.Module, str, str]
            ``(model, resolved_backend, effective_precision)``.
        """
        resolved_backend = cls.resolve_backend(
            mode=attention_backend_mode,
            device=device,
        )
        effective_precision = cls.resolve_precision(
            requested_precision=str(model_kwargs["precision"]),
            resolved_backend=resolved_backend,
            device=device,
        )

        resolved_kwargs = dict(model_kwargs)
        resolved_kwargs["precision"] = effective_precision
        model = model_cls(**resolved_kwargs)

        if resolved_backend == "sdpa":
            cls._inject_sdpa_attention(
                model=model,
                spatial_dim=int(resolved_kwargs["spatial_dim"]),
            )

        return model, resolved_backend, effective_precision


class UPDEtModelWrapper(ModelWrapper):
    """Dataset-agnostic wrapper encapsulating uPDEt-KNN (PointCloudModel).

    Consumes typed ``SurfVolBatch`` contracts, unpacks boundary geometry and
    surface/volume query coordinates into ``PointCloudModel`` in query mode,
    and returns native partitioned surface and volume prediction tensors.
    Canonical physical field reconstruction is owned by the paired
    ``BatchLoader``.

    Model construction is delegated to ``_UPDEtModelBuilder`` (Factory/Builder
    + post-construction Module Surgery): on Ampere+ GPUs with ``flash_attn``,
    ``PointCloudModel`` runs untouched; on pre-Ampere GPUs (e.g., GTX 1080 Ti
    SM 6.1) or CPU, ``BallFlashAttention`` and ``PointCloudCrossAttention`` are
    replaced with SDPA subclasses from ``external/updet/updet_sdpa.py`` while
    preserving exact ``state_dict`` checkpoint portability.

    Parameters
    ----------
    config : Optional[Dict[str, Any]], default=None
        Hyperparameter configuration dictionary for ``PointCloudModel``.
        Defaults target the 2D elastoplastic forging benchmark
        (``spatial_dim=2``, ``dim=[64, 128]``, ``num_layers=[2, 2]``,
        ``num_heads=[4, 8]``, ``ball_size=[32, 32]``, ``strides=[4]``).
        Supports optional ``attention_backend`` (``'auto'``, ``'flash'``, or
        ``'sdpa'``) and optional ``device`` hint for hardware capability checks.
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
        coordinate-padding, precision, or attention_backend constraints.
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
        self.requested_precision: str = str(cfg.get("precision", "fp32"))
        if self.requested_precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError(
                f"Unsupported precision '{self.requested_precision}'. "
                "Expected one of {'fp32', 'bf16', 'fp16'}."
            )

        self.attention_backend_mode: str = str(
            cfg.get("attention_backend", "auto")
        ).strip().lower()
        target_device = _resolve_device_arg(cfg.get("device", None))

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

        model_kwargs: Dict[str, Any] = {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "dim": self.dim,
            "cond_dim": self.cond_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "spatial_dim": self.effective_spatial_dim,
            "dropout": self.dropout,
            "activation": self.activation,
            "mlp_ratio": self.mlp_ratio,
            "ball_size": self.ball_size,
            "strides": self.strides,
            "rotate": self.rotate,
            "use_checkpointing": self.use_checkpointing,
            "precision": self.requested_precision,
            "surface_channels": self.surface_channels,
            "volume_channels": self.volume_channels,
            "query_percentage": self.query_percentage,
            "unpool_knn_k": self.unpool_knn_k,
        }

        (
            self._model,
            self.resolved_attention_backend,
            self.precision,
        ) = _UPDEtModelBuilder.build(
            model_cls=resolved_cls,
            model_kwargs=model_kwargs,
            attention_backend_mode=self.attention_backend_mode,
            device=target_device,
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

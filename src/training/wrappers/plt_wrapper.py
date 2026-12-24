"""ModelWrapper implementation for the Point-Set Local Transformer (PLT)."""

import math
from pathlib import Path
import sys
from typing import Any, ClassVar, Dict, Optional, Tuple, Type, Union
import warnings

import torch
import torch.nn as nn

# Ensure external/PLT/src package directory is discoverable on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PLT_SRC_DIR = _PROJECT_ROOT / "external" / "PLT" / "src"
if _PLT_SRC_DIR.exists() and str(_PLT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_PLT_SRC_DIR))

try:
    from pointset_transformer import (
        PLT,
        BatchedRaggedNeighborhood,
        BoxDomain,
        Neighborhood,
        build_neighborhood,
        neighborhood_to_batched_csr,
        triton_csr_attention_available,
    )
except ImportError:
    PLT = None  # Fallback if external/PLT is unavailable
    BatchedRaggedNeighborhood = None
    BoxDomain = None
    Neighborhood = None
    build_neighborhood = None
    neighborhood_to_batched_csr = None
    triton_csr_attention_available = None

from src.training.contracts import PointSetBatch
from src.training.interfaces import ModelWrapper

_VALID_BACKENDS: Tuple[str, ...] = ("auto", "csr_fused", "csr")
_VALID_EXECUTIONS: Tuple[str, ...] = ("full", "active_compact")
_VALID_NORMALIZATIONS: Tuple[str, ...] = ("softmax", "integral")
_VALID_GLOBAL_WEIGHTINGS: Tuple[str, ...] = ("quadrature", "uniform")
_VALID_POS_ENCODINGS: Tuple[str, ...] = ("none", "sine_cosine")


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


def _cuda_triton_sm70_available(
    device: Optional[torch.device] = None,
) -> bool:
    """Return True when CUDA SM >= 7.0 and Triton fused CSR kernels are available.

    Modern Triton requires Compute Capability SM >= 7.0 (Volta/Turing/Ampere+).
    Checking ``major >= 7`` prevents JIT compilation failures on Pascal GPUs
    such as GTX 1080 Ti (SM 6.1) where ``triton`` may still be installed.

    Parameters
    ----------
    device : Optional[torch.device], default=None
        Optional target execution device. If CPU, returns False immediately.

    Returns
    -------
    bool
        True if CUDA is available, SM >= 7.0, and PLT's Triton backend is
        importable.
    """
    if device is not None and device.type == "cpu":
        return False
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 7:
        return False
    if triton_csr_attention_available is None:
        return False
    return bool(triton_csr_attention_available())


def _resolve_attention_backend(
    mode: str = "auto",
    device: Optional[torch.device] = None,
    dropout: float = 0.0,
    attention_normalization: str = "softmax",
) -> str:
    """Resolve the concrete PLT CSR attention backend (``'csr_fused'`` or ``'csr'``).

    Parameters
    ----------
    mode : str, default='auto'
        Requested backend mode: ``'auto'``, ``'csr_fused'``, or ``'csr'``.
    device : Optional[torch.device], default=None
        Optional target execution device hint.
    dropout : float, default=0.0
        Attention dropout probability (Triton fused path requires 0.0).
    attention_normalization : str, default='softmax'
        Attention normalization strategy (Triton fused path requires ``'softmax'``).

    Returns
    -------
    str
        Resolved backend identifier accepted by ``PLT``: ``'csr_fused'`` or ``'csr'``.

    Raises
    ------
    ValueError
        If ``mode`` is not one of ``{'auto', 'csr_fused', 'csr'}``.
    """
    normalized = str(mode).strip().lower()
    if normalized not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported attention_backend '{mode}'. "
            f"Expected one of {set(_VALID_BACKENDS)}."
        )
    if normalized == "csr":
        return "csr"

    can_fuse = (
        _cuda_triton_sm70_available(device)
        and float(dropout) == 0.0
        and str(attention_normalization).strip().lower() == "softmax"
    )
    if normalized == "auto":
        return "csr_fused" if can_fuse else "csr"

    # Explicit 'csr_fused' requested: downgrade safely if SM < 7.0 or CPU/no Triton
    if not _cuda_triton_sm70_available(device):
        warnings.warn(
            "Requested attention_backend='csr_fused' requires CUDA SM >= 7.0 with "
            "Triton available (unsupported on Pascal SM 6.1 or CPU). "
            "Downgrading attention_backend to 'csr' (exact PyTorch CSR reference).",
            UserWarning,
            stacklevel=3,
        )
        return "csr"
    return "csr_fused"


class _FourierConditionEncoder(nn.Module):
    """Sinusoidal Fourier feature + SiLU MLP encoder for PLT zero-AdaNorm.

    Replicates PLT's ``ScalarTimeEncoder`` exactly for ``cond_dim == 1`` and
    generalizes across arbitrary multi-parameter vectors ``cond_dim >= 1``.

    Parameters
    ----------
    cond_dim : int
        Input conditioning vector dimensionality (>= 1).
    embedding_dim : int
        Output condition embedding dimensionality (>= 1).
    frequencies : int, default=32
        Number of log-spaced Fourier frequencies per conditioning channel.
    max_frequency : float, default=32.0
        Upper frequency bound (> 0.0).
    """

    def __init__(
        self,
        cond_dim: int,
        embedding_dim: int,
        *,
        frequencies: int = 32,
        max_frequency: float = 32.0,
    ) -> None:
        super().__init__()
        if cond_dim < 1 or embedding_dim < 1 or frequencies < 1 or max_frequency <= 0.0:
            raise ValueError("Invalid Fourier condition encoder dimensions.")
        self.cond_dim: int = int(cond_dim)
        self.embedding_dim: int = int(embedding_dim)
        frequency_values = torch.exp(
            torch.linspace(0.0, math.log(float(max_frequency)), int(frequencies))
        )
        self.register_buffer("frequencies", frequency_values, persistent=True)
        feature_dim = self.cond_dim * (1 + 2 * int(frequencies))
        self.network = nn.Sequential(
            nn.Linear(feature_dim, self.embedding_dim),
            nn.SiLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, cond_dim)`` conditioning vectors into ``(B, embedding_dim)``.

        Parameters
        ----------
        condition : torch.Tensor
            Global conditioning tensor of shape ``(B, cond_dim)`` or ``(B,)``
            when ``cond_dim == 1``.

        Returns
        -------
        torch.Tensor
            Encoded conditioning embedding of shape ``(B, embedding_dim)``.
        """
        if condition.ndim == 1:
            condition = condition[:, None]
        if condition.ndim != 2 or int(condition.shape[1]) != self.cond_dim:
            raise ValueError(
                f"Expected condition of shape [batch, {self.cond_dim}], "
                f"got {tuple(condition.shape)}."
            )
        batch_size = int(condition.shape[0])
        freqs = self.frequencies.to(device=condition.device, dtype=condition.dtype)
        angles = 2.0 * math.pi * condition[:, :, None] * freqs[None, None, :]
        features = torch.cat(
            (
                condition,
                angles.sin().reshape(batch_size, -1),
                angles.cos().reshape(batch_size, -1),
            ),
            dim=-1,
        )
        return self.network(features)


def _materialize_neighborhood_from_indices(
    source_coords: torch.Tensor,
    source_weights: torch.Tensor,
    neighbor_indices: torch.Tensor,
    *,
    domain: Any,
    radius: float,
    query_indices: Optional[torch.Tensor] = None,
    cutoff_power: Optional[float] = None,
    query_mask: Optional[torch.Tensor] = None,
) -> Any:
    """Materialize a padded PLT ``Neighborhood`` from cached ``-1``-padded indices.

    Vectorized GPU-friendly equivalent of ``capped_graph_batch`` that reconstructs
    normalized relative displacements and quadrature log-weights directly from
    cached neighbor index rows without running KD-tree or ``O(N^2)`` searches.

    Parameters
    ----------
    source_coords : torch.Tensor
        Source coordinates of shape ``(B, N_src, D)``.
    source_weights : torch.Tensor
        Positive physical quadrature weights of shape ``(B, N_src)``.
    neighbor_indices : torch.Tensor
        Cached ``-1``-padded neighbor indices of shape ``(1, N_src, K)`` or
        ``(B, N_src, K)``.
    domain : BoxDomain
        Physical domain providing ``minimum_image`` displacement computation.
    radius : float
        Physical neighborhood radius (> 0.0).
    query_indices : Optional[torch.Tensor], default=None
        Optional query row indices into ``source_coords``, shape ``(B, N_qry)``.
        If None, queries all ``N_src`` source nodes.
    cutoff_power : Optional[float], default=None
        Optional polynomial radial cutoff exponent.
    query_mask : Optional[torch.Tensor], default=None
        Optional boolean query validity mask, shape ``(B, N_qry)``.

    Returns
    -------
    Neighborhood
        Padded PLT ``Neighborhood`` ready for ``neighborhood_to_batched_csr``.
    """
    batch_size = int(source_coords.shape[0])
    n_sources = int(source_coords.shape[1])
    device = source_coords.device
    dtype = source_coords.dtype

    nbr_idx = neighbor_indices.to(device=device, dtype=torch.long)
    if nbr_idx.ndim == 2:
        nbr_idx = nbr_idx[None]
    if nbr_idx.shape[0] == 1 and batch_size > 1:
        nbr_idx = nbr_idx.expand(batch_size, -1, -1)

    if query_indices is None:
        rows = nbr_idx
        query_coords = source_coords
        n_queries = n_sources
    else:
        q_idx = query_indices.to(device=device, dtype=torch.long)
        if q_idx.ndim == 1:
            q_idx = q_idx[None].expand(batch_size, -1)
        elif q_idx.shape[0] == 1 and batch_size > 1:
            q_idx = q_idx.expand(batch_size, -1)
        batch_rows = torch.arange(batch_size, device=device)[:, None]
        rows = nbr_idx[batch_rows, q_idx]
        query_coords = source_coords[batch_rows, q_idx]
        n_queries = int(q_idx.shape[1])

    valid = rows >= 0
    safe_rows = rows.clamp_min(0)
    edge_batches = (
        torch.arange(batch_size, device=device)[:, None, None].expand_as(safe_rows)
    )

    gathered_src_coords = source_coords[edge_batches, safe_rows]
    displacement = domain.minimum_image(
        gathered_src_coords - query_coords[..., None, :]
    )
    safe_radius = max(float(radius), float(torch.finfo(dtype).eps))
    normalized_disp = displacement / safe_radius
    normalized_dist = normalized_disp.norm(dim=-1)
    relative_features = torch.cat(
        (normalized_disp, normalized_dist[..., None]),
        dim=-1,
    )

    effective_weights = source_weights[edge_batches, safe_rows]
    if cutoff_power is not None:
        cutoff = (
            (1.0 - normalized_dist.square()).clamp_min(0.0).pow(float(cutoff_power))
        )
        effective_weights = effective_weights * cutoff
        valid = valid & (effective_weights > 0)

    if query_mask is None:
        resolved_query_mask = torch.ones(
            (batch_size, n_queries),
            dtype=torch.bool,
            device=device,
        )
    else:
        resolved_query_mask = query_mask.to(device=device, dtype=torch.bool)
        if resolved_query_mask.ndim == 1:
            resolved_query_mask = resolved_query_mask[None].expand(batch_size, -1)
        valid = valid & resolved_query_mask[..., None]

    # Zero out invalid padding features so backward never sees 0 * inf = NaN
    relative_features = torch.where(
        valid[..., None],
        relative_features,
        torch.zeros_like(relative_features),
    )
    tiny = torch.finfo(dtype).tiny
    log_weights = torch.where(
        valid,
        effective_weights.clamp_min(tiny).log(),
        torch.zeros_like(effective_weights),
    )

    return Neighborhood(
        source_indices=safe_rows,
        relative_features=relative_features,
        valid_mask=valid,
        log_weights=log_weights,
        query_mask=resolved_query_mask,
    )


class PLTModelWrapper(ModelWrapper):
    """Dataset-agnostic wrapper encapsulating the Point-Set Local Transformer (PLT).

    Consumes typed ``PointSetBatch`` contracts, resolves hardware-compatible CSR
    attention backends (Triton ``csr_fused`` on CUDA SM >= 7.0, exact PyTorch
    ``csr`` reference on Pascal SM 6.1 or CPU), constructs batched CSR
    neighborhood graphs on the fly (using an O(1) GPU fast path when
    ``source_neighbor_indices`` are precomputed), and returns native query
    predictions ``{'field_pred': (B, N_qry, out_channels)}``.

    Canonical physical field reconstruction (e.g., reshaping flat point-set
    predictions to ``(B, nx, ny, 2)``) is owned exclusively by the paired
    ``BatchLoader``.

    Parameters
    ----------
    config : Optional[Dict[str, Any]], default=None
        Hyperparameter configuration dictionary for ``PLT``. Defaults align with
        the 2D Geo-FNO plasticity benchmark (``spatial_dim=2``,
        ``source_channels=1``, ``out_channels=2``, ``hidden_channels=128``,
        ``source_layers=4``, ``layers=4``, ``heads=8``, ``qk_channels=64``,
        ``radius=0.075``, ``max_neighbors=48``, ``global_tokens=16``).
        Supports both ``cond_dim`` and SMART-compatible ``parameter_channels``.
    model_cls : Optional[Type[nn.Module]], default=None
        Optional model class override for dependency injection in CPU unit
        tests. Defaults to ``PLT`` imported from
        ``external/PLT/src/pointset_transformer``.

    Raises
    ------
    ImportError
        If ``PLT`` cannot be imported from ``external/PLT/src`` and
        ``model_cls`` is None.
    ValueError
        If any architectural hyperparameter violates PLT constraints.
    """

    EXPECTED_BATCH_TYPE: ClassVar[type] = PointSetBatch

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        model_cls: Optional[Type[nn.Module]] = None,
    ) -> None:
        resolved_cls = model_cls if model_cls is not None else PLT
        if resolved_cls is None:
            raise ImportError(
                "Failed to import PLT from external/PLT/src/pointset_transformer. "
                "Ensure external/PLT is populated and scipy/torch are installed."
            )

        cfg = config or {}

        self.spatial_dim: int = int(cfg.get("spatial_dim", 2))
        if self.spatial_dim not in {1, 2, 3}:
            raise ValueError(
                f"spatial_dim must be 1, 2, or 3, got {self.spatial_dim}."
            )

        self.source_channels: int = int(cfg.get("source_channels", 1))
        if self.source_channels < 0:
            raise ValueError(
                f"source_channels must be >= 0, got {self.source_channels}."
            )

        self.out_channels: int = int(cfg.get("out_channels", 2))
        if self.out_channels < 1:
            raise ValueError(
                f"out_channels must be >= 1, got {self.out_channels}."
            )

        # Support both native 'cond_dim' and SMART-compatible 'parameter_channels'
        if "cond_dim" in cfg:
            self.cond_dim: int = int(cfg["cond_dim"])
        else:
            self.cond_dim = int(cfg.get("parameter_channels", 0))
        if self.cond_dim < 0:
            raise ValueError(f"cond_dim must be >= 0, got {self.cond_dim}.")

        self.hidden_channels: int = int(cfg.get("hidden_channels", 128))
        self.source_layers: int = int(cfg.get("source_layers", 4))
        self.layers: int = int(cfg.get("layers", 4))
        self.heads: int = int(cfg.get("heads", 8))
        self.qk_channels: int = int(cfg.get("qk_channels", 64))

        if self.hidden_channels < 1 or self.heads < 1:
            raise ValueError("hidden_channels and heads must be positive.")
        if self.hidden_channels % self.heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"heads ({self.heads})."
            )
        if self.qk_channels < self.heads or self.qk_channels % self.heads != 0:
            raise ValueError(
                f"qk_channels ({self.qk_channels}) must be >= heads ({self.heads}) "
                "and divisible by heads."
            )
        if self.source_layers < 1 or self.layers < 1:
            raise ValueError("source_layers and layers must both be >= 1.")

        self.radius: float = float(cfg.get("radius", 0.075))
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}.")

        raw_decoder_radius = cfg.get("decoder_radius", None)
        self.decoder_radius: float = (
            self.radius if raw_decoder_radius is None else float(raw_decoder_radius)
        )
        if self.decoder_radius <= 0.0:
            raise ValueError(
                f"decoder_radius must be positive, got {self.decoder_radius}."
            )

        raw_max_neighbors = cfg.get("max_neighbors", 48)
        self.max_neighbors: Optional[int] = (
            None if raw_max_neighbors is None else int(raw_max_neighbors)
        )
        if self.max_neighbors is not None and self.max_neighbors < 1:
            raise ValueError(
                f"max_neighbors must be >= 1 or None, got {self.max_neighbors}."
            )

        self.global_tokens: int = int(cfg.get("global_tokens", 16))
        self.global_every: int = int(cfg.get("global_every", 1))
        if self.global_tokens < 0 or self.global_every < 1:
            raise ValueError(
                "global_tokens must be >= 0 and global_every must be >= 1."
            )

        self.global_weighting: str = str(
            cfg.get("global_weighting", "quadrature")
        ).strip().lower()
        if self.global_weighting not in _VALID_GLOBAL_WEIGHTINGS:
            raise ValueError(
                f"Unsupported global_weighting '{self.global_weighting}'. "
                f"Expected one of {set(_VALID_GLOBAL_WEIGHTINGS)}."
            )

        self.mlp_ratio: float = float(cfg.get("mlp_ratio", 1.0))
        if self.mlp_ratio <= 0.0:
            raise ValueError(f"mlp_ratio must be positive, got {self.mlp_ratio}.")

        self.relative_hidden_channels: int = int(
            cfg.get("relative_hidden_channels", 32)
        )
        self.dropout: float = float(cfg.get("dropout", 0.0))
        if self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")

        self.attention_normalization: str = str(
            cfg.get("attention_normalization", "softmax")
        ).strip().lower()
        if self.attention_normalization not in _VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported attention_normalization '{self.attention_normalization}'."
            )

        self.source_execution: str = str(
            cfg.get("source_execution", "full")
        ).strip().lower()
        if self.source_execution not in _VALID_EXECUTIONS:
            raise ValueError(
                f"Unsupported source_execution '{self.source_execution}'. "
                f"Expected one of {set(_VALID_EXECUTIONS)}."
            )

        self.volume_estimator: str = str(
            cfg.get("volume_estimator", "auto")
        ).strip().lower()

        raw_cutoff = cfg.get("cutoff_power", None)
        self.cutoff_power: Optional[float] = (
            None if raw_cutoff is None else float(raw_cutoff)
        )
        if self.cutoff_power is not None and self.cutoff_power <= 0.0:
            raise ValueError(
                f"cutoff_power must be positive or None, got {self.cutoff_power}."
            )

        self.position_encoding: str = str(
            cfg.get("position_encoding", "sine_cosine")
        ).strip().lower()
        if self.position_encoding not in _VALID_POS_ENCODINGS:
            raise ValueError(
                f"Unsupported position_encoding '{self.position_encoding}'."
            )
        self.position_encoding_scale: float = float(
            cfg.get("position_encoding_scale", 200.0)
        )
        self.position_encoding_max_wavelength: float = float(
            cfg.get("position_encoding_max_wavelength", 10_000.0)
        )

        self.attention_backend_mode: str = str(
            cfg.get("attention_backend", "auto")
        ).strip().lower()
        target_device = _resolve_device_arg(cfg.get("device", None))
        self.resolved_attention_backend: str = _resolve_attention_backend(
            mode=self.attention_backend_mode,
            device=target_device,
            dropout=self.dropout,
            attention_normalization=self.attention_normalization,
        )

        # Configure conditioning (zero_adanorm when cond_dim > 0, else none)
        if self.cond_dim > 0:
            self.conditioning: str = "zero_adanorm"
            self.condition_embedding_dim: Optional[int] = int(
                cfg.get("condition_embedding_dim", 192)
            )
            self.condition_fourier_frequencies: int = int(
                cfg.get("condition_fourier_frequencies", 32)
            )
            self.condition_max_frequency: float = float(
                cfg.get("condition_max_frequency", 32.0)
            )
            condition_encoder: Optional[nn.Module] = _FourierConditionEncoder(
                cond_dim=self.cond_dim,
                embedding_dim=self.condition_embedding_dim,
                frequencies=self.condition_fourier_frequencies,
                max_frequency=self.condition_max_frequency,
            )
        else:
            self.conditioning = "none"
            self.condition_embedding_dim = None
            self.condition_fourier_frequencies = 0
            self.condition_max_frequency = 0.0
            condition_encoder = None

        self._domain: Any = (
            BoxDomain.unit(self.spatial_dim, periodic=False)
            if BoxDomain is not None
            else None
        )

        model_kwargs: Dict[str, Any] = {
            "source_channels": self.source_channels,
            "out_channels": self.out_channels,
            "spatial_dim": self.spatial_dim,
            "hidden_channels": self.hidden_channels,
            "source_layers": self.source_layers,
            "layers": self.layers,
            "heads": self.heads,
            "qk_channels": self.qk_channels,
            "radius": self.radius,
            "max_neighbors": self.max_neighbors,
            "global_tokens": self.global_tokens,
            "global_every": self.global_every,
            "global_weighting": self.global_weighting,
            "mlp_ratio": self.mlp_ratio,
            "relative_hidden_channels": self.relative_hidden_channels,
            "dropout": self.dropout,
            "attention_normalization": self.attention_normalization,
            "attention_backend": self.resolved_attention_backend,
            "source_execution": self.source_execution,
            "source_processing": "center_compress",
            "decoder_source_mode": "centers",
            "domain": self._domain,
            "volume_estimator": self.volume_estimator,
            "cutoff_power": self.cutoff_power,
            "position_encoding": self.position_encoding,
            "position_encoding_scale": self.position_encoding_scale,
            "position_encoding_max_wavelength": self.position_encoding_max_wavelength,
            "conditioning": self.conditioning,
            "condition_embedding_dim": self.condition_embedding_dim,
            "condition_encoder": condition_encoder,
        }

        if self.source_execution == "active_compact":
            for opt_key in (
                "checkpoint_source_blocks",
                "checkpoint_decoder",
                "decoder_chunk_size",
                "compact_decoder_sources",
                "decoder_order",
                "decoder_execution",
            ):
                if opt_key in cfg:
                    model_kwargs[opt_key] = cfg[opt_key]

        self._model: nn.Module = resolved_cls(**model_kwargs)

    def _prepare_condition(
        self,
        condition: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Normalize conditioning parameters to 2D ``(B, cond_dim)`` or None.

        Parameters
        ----------
        condition : Optional[torch.Tensor]
            Conditioning tensor from ``PointSetBatch.condition``.

        Returns
        -------
        Optional[torch.Tensor]
            2D tensor of shape ``(B, cond_dim)``, or None when ``cond_dim == 0``.

        Raises
        ------
        ValueError
            If ``cond_dim > 0`` and ``condition`` is missing or has an
            incompatible shape.
        """
        if self.cond_dim == 0:
            return None
        if condition is None:
            raise ValueError(
                f"batch.condition must be provided when cond_dim={self.cond_dim} > 0."
            )
        if condition.ndim == 1 and self.cond_dim == 1:
            condition = condition[:, None]
        elif condition.ndim == 3 and condition.shape[1] == 1:
            condition = condition.squeeze(1)
        if condition.ndim != 2 or int(condition.shape[-1]) != self.cond_dim:
            raise ValueError(
                f"Expected condition of shape (B, {self.cond_dim}) or "
                f"(B, 1, {self.cond_dim}), got {tuple(condition.shape)}."
            )
        return condition

    def _prepare_source_values(
        self,
        source_values: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Validate ``source_values`` against ``self.source_channels``."""
        if self.source_channels == 0:
            return None
        if source_values is None:
            raise ValueError(
                "batch.source_values must be provided when "
                f"source_channels={self.source_channels} > 0."
            )
        if source_values.ndim != 3 or int(source_values.shape[-1]) != self.source_channels:
            raise ValueError(
                f"Expected source_values of shape (B, N_src, {self.source_channels}), "
                f"got {tuple(source_values.shape)}."
            )
        return source_values

    def _resolve_weights(self, batch: PointSetBatch) -> torch.Tensor:
        """Return ``(B, N_src)`` positive quadrature weights for graph construction."""
        batch_size = batch.batch_size
        n_sources = int(batch.source_coords.shape[1])
        device = batch.source_coords.device
        dtype = batch.source_coords.dtype

        if batch.source_weights is not None:
            weights = batch.source_weights.to(device=device, dtype=dtype)
            if weights.ndim == 1:
                weights = weights[None]
            if weights.shape[0] == 1 and batch_size > 1:
                weights = weights.expand(batch_size, -1)
            return weights

        if hasattr(self._model, "_weights"):
            src_mask = (
                batch.source_mask.to(device=device, dtype=torch.bool)
                if batch.source_mask is not None
                else torch.ones((batch_size, n_sources), dtype=torch.bool, device=device)
            )
            return self._model._weights(batch.source_coords, None, src_mask)

        return torch.full(
            (batch_size, n_sources),
            1.0 / max(1, n_sources),
            device=device,
            dtype=dtype,
        )

    def _build_graphs(
        self,
        batch: PointSetBatch,
        weights: torch.Tensor,
    ) -> Tuple[Any, Any, Any, torch.Tensor]:
        """Build ``(source_nbr, center_nbr, decoder_nbr, center_indices)`` CSR graphs.

        Uses a vectorized O(1) GPU fast path when ``batch.source_neighbor_indices``
        is present and all source nodes are retained as centers at ``radius``.
        Falls back to PLT's ``build_neighborhood`` for arbitrary dynamic point clouds
        or subsampled center sets.

        Parameters
        ----------
        batch : PointSetBatch
            Input batch contract on the target device.
        weights : torch.Tensor
            Resolved ``(B, N_src)`` quadrature weights.

        Returns
        -------
        Tuple[Any, Any, Any, torch.Tensor]
            ``(source_neighborhood, center_neighborhood, decoder_neighborhood,
            source_center_indices)``.
        """
        batch_size = batch.batch_size
        n_sources = int(batch.source_coords.shape[1])
        n_queries = int(batch.query_coords.shape[1])
        device = batch.source_coords.device

        if batch.source_center_indices is None:
            center_indices = (
                torch.arange(n_sources, device=device, dtype=torch.long)[None]
                .expand(batch_size, -1)
            )
            retain_all_centers = True
        else:
            center_indices = batch.source_center_indices.to(
                device=device,
                dtype=torch.long,
            )
            if center_indices.ndim == 1:
                center_indices = center_indices[None].expand(batch_size, -1)
            elif center_indices.shape[0] == 1 and batch_size > 1:
                center_indices = center_indices.expand(batch_size, -1)
            retain_all_centers = False

        if neighborhood_to_batched_csr is None or build_neighborhood is None or self._domain is None:
            return None, None, None, center_indices

        compact = self.resolved_attention_backend != "csr_fused"
        same_radius = abs(self.decoder_radius - self.radius) <= 1e-12

        # Fast path: cached capped neighbor indices with all points retained as centers
        if (
            batch.source_neighbor_indices is not None
            and retain_all_centers
            and same_radius
            and batch.source_mask is None
        ):
            source_padded = _materialize_neighborhood_from_indices(
                batch.source_coords,
                weights,
                batch.source_neighbor_indices,
                domain=self._domain,
                radius=self.radius,
                query_indices=None,
                cutoff_power=self.cutoff_power,
                query_mask=None,
            )
            shared_csr = neighborhood_to_batched_csr(
                source_padded,
                batch_size=batch_size,
                n_sources=n_sources,
                compact=compact,
            )

            same_query_cloud = (
                batch.query_indices is None
                and n_queries == n_sources
                and batch.query_mask is None
                and (
                    batch.query_coords is batch.source_coords
                    or batch.query_coords.data_ptr() == batch.source_coords.data_ptr()
                    or bool(torch.equal(batch.query_coords, batch.source_coords))
                )
            )
            if same_query_cloud:
                decoder_csr = shared_csr
            elif batch.query_indices is not None:
                dec_padded = _materialize_neighborhood_from_indices(
                    batch.source_coords,
                    weights,
                    batch.source_neighbor_indices,
                    domain=self._domain,
                    radius=self.decoder_radius,
                    query_indices=batch.query_indices,
                    cutoff_power=self.cutoff_power,
                    query_mask=batch.query_mask,
                )
                decoder_csr = neighborhood_to_batched_csr(
                    dec_padded,
                    batch_size=batch_size,
                    n_sources=n_sources,
                    compact=compact,
                )
            else:
                dec_padded = build_neighborhood(
                    batch.query_coords,
                    batch.source_coords,
                    weights,
                    domain=self._domain,
                    radius=self.decoder_radius,
                    max_neighbors=self.max_neighbors,
                    source_mask=batch.source_mask,
                    query_mask=batch.query_mask,
                    cutoff_power=self.cutoff_power,
                    ensure_nearest=False,
                )
                decoder_csr = neighborhood_to_batched_csr(
                    dec_padded,
                    batch_size=batch_size,
                    n_sources=n_sources,
                    compact=compact,
                )

            return shared_csr, shared_csr, decoder_csr, center_indices

        # General path: dynamic point clouds, subsampled centers, or distinct decoder_radius
        n_centers = int(center_indices.shape[1])
        gather_coords = center_indices[..., None].expand(-1, -1, self.spatial_dim)
        center_coords = batch.source_coords.gather(1, gather_coords)
        center_weights = weights.gather(1, center_indices)
        center_mask = (
            batch.source_mask.gather(1, center_indices)
            if batch.source_mask is not None
            else None
        )

        if batch.source_neighbor_indices is not None and batch.source_mask is None:
            source_padded = _materialize_neighborhood_from_indices(
                batch.source_coords,
                weights,
                batch.source_neighbor_indices,
                domain=self._domain,
                radius=self.radius,
                query_indices=None if retain_all_centers else center_indices,
                cutoff_power=self.cutoff_power,
                query_mask=center_mask,
            )
        else:
            source_padded = build_neighborhood(
                center_coords,
                batch.source_coords,
                weights,
                domain=self._domain,
                radius=self.radius,
                max_neighbors=self.max_neighbors,
                source_mask=batch.source_mask,
                query_mask=center_mask,
                cutoff_power=self.cutoff_power,
            )
        source_csr = neighborhood_to_batched_csr(
            source_padded,
            batch_size=batch_size,
            n_sources=n_sources,
            compact=compact,
        )

        if retain_all_centers and same_radius:
            center_csr = source_csr
        else:
            center_padded = build_neighborhood(
                center_coords,
                center_coords,
                center_weights,
                domain=self._domain,
                radius=self.decoder_radius,
                max_neighbors=self.max_neighbors,
                source_mask=center_mask,
                query_mask=center_mask,
                cutoff_power=self.cutoff_power,
            )
            center_csr = neighborhood_to_batched_csr(
                center_padded,
                batch_size=batch_size,
                n_sources=n_centers,
                compact=compact,
            )

        dec_padded = build_neighborhood(
            batch.query_coords,
            center_coords,
            center_weights,
            domain=self._domain,
            radius=self.decoder_radius,
            max_neighbors=self.max_neighbors,
            source_mask=center_mask,
            query_mask=batch.query_mask,
            cutoff_power=self.cutoff_power,
            ensure_nearest=False,
        )
        decoder_csr = neighborhood_to_batched_csr(
            dec_padded,
            batch_size=batch_size,
            n_sources=n_centers,
            compact=compact,
        )

        return source_csr, center_csr, decoder_csr, center_indices

    def forward(self, batch: PointSetBatch) -> Dict[str, torch.Tensor]:
        """Execute forward pass through PLT and return native query predictions.

        Parameters
        ----------
        batch : PointSetBatch
            Typed point-set batch contract carrying ``source_coords``,
            ``query_coords``, optional ``source_values``, ``source_weights``,
            ``condition``, and optional precomputed neighbor caches.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing:
            - ``'field_pred'``: ``(B, N_qry, out_channels)`` predicted nodal field.
        """
        source_values = self._prepare_source_values(batch.source_values)
        condition = self._prepare_condition(batch.condition)
        weights = self._resolve_weights(batch)
        source_nbr, center_nbr, decoder_nbr, center_indices = self._build_graphs(
            batch,
            weights,
        )

        field_pred = self._model(
            source_values,
            batch.source_coords,
            batch.query_coords,
            source_weights=weights,
            source_mask=batch.source_mask,
            query_mask=batch.query_mask,
            neighborhood=decoder_nbr,
            source_neighborhood=source_nbr,
            center_neighborhood=center_nbr,
            source_center_indices=center_indices,
            global_source_indices=batch.global_source_indices,
            condition=condition,
        )

        return {"field_pred": field_pred}

    def get_torch_module(self) -> nn.Module:
        """Return encapsulated PLT PyTorch module for optimizer registration.

        Returns
        -------
        nn.Module
            The internal ``PLT`` instance (including its optional Fourier
            condition encoder when ``cond_dim > 0``).
        """
        return self._model

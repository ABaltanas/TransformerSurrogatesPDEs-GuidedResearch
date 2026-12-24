"""Input preparation, positional embeddings, and quadrature helpers for PLT."""

from __future__ import annotations


import torch
from torch import nn

from ..domains import BoxDomain, as_box_domain
from ..measures import estimate_cell_volumes


def point_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    final_dim: int,
) -> torch.Tensor:
    if tensor.ndim == 2:
        tensor = tensor[None]
    if tensor.ndim != 3 or tensor.shape[-1] != final_dim:
        raise ValueError(f"{name} must have shape [batch or 1, points, {final_dim}]")
    return tensor


def batch_mask(
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    n_points: int,
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.ones(batch_size, n_points, dtype=torch.bool, device=device)
    if mask.ndim == 1:
        mask = mask[None]
    if mask.shape[1] != n_points or mask.shape[0] not in {1, batch_size}:
        raise ValueError("point mask has an incompatible shape")
    return mask.to(device=device, dtype=torch.bool).expand(batch_size, -1)


def expand_batch(tensor: torch.Tensor, batch_size: int, *, name: str) -> torch.Tensor:
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    raise ValueError(f"{name} batch size must be 1 or {batch_size}")


class ContinuousSincosEmbedding(nn.Module):
    """Fixed sinusoidal embeddings for continuous physical coordinates.

    The embedding follows the standard Transformer wavelength schedule while
    accepting continuous coordinates rather than integer positions.  A
    configurable coordinate scale makes the useful wavelength range explicit;
    no trainable parameters are introduced.
    """

    def __init__(
        self,
        channels: int,
        spatial_dim: int,
        *,
        coordinate_scale: float = 1.0,
        max_wavelength: float = 10_000.0,
    ) -> None:
        super().__init__()
        if channels < 2 * spatial_dim:
            raise ValueError("channels must provide a sine/cosine pair per axis")
        if coordinate_scale <= 0.0:
            raise ValueError("coordinate_scale must be positive")
        if max_wavelength <= 0.0:
            raise ValueError("max_wavelength must be positive")
        dimension_padding = channels % spatial_dim
        channels_per_axis = (channels - dimension_padding) // spatial_dim
        sincos_padding = channels_per_axis % 2
        self.channels = int(channels)
        self.spatial_dim = int(spatial_dim)
        self.coordinate_scale = float(coordinate_scale)
        self.padding = dimension_padding + sincos_padding * spatial_dim
        effective_channels = (channels - self.padding) // spatial_dim
        frequencies = 1.0 / float(max_wavelength) ** (
            torch.arange(0, effective_channels, 2, dtype=torch.float32)
            / effective_channels
        )
        self.register_buffer("frequencies", frequencies, persistent=True)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        if coordinates.ndim != 3 or coordinates.shape[-1] != self.spatial_dim:
            raise ValueError(
                "coordinates must have shape [batch, points, spatial_dim]"
            )
        angles = (
            coordinates[..., None].to(self.frequencies.dtype)
            * self.coordinate_scale
            * self.frequencies
        )
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(2)
        embedding = embedding.to(coordinates.dtype)
        if self.padding:
            embedding = torch.cat(
                (
                    embedding,
                    embedding.new_zeros(*embedding.shape[:-1], self.padding),
                ),
                dim=-1,
            )
        return embedding


class WeightEstimatorMixin:
    """One-entry non-persistent cache for estimated physical point weights."""

    domain: BoxDomain
    volume_estimator: str

    def _initialize_weight_cache(self) -> None:
        self._estimated_weight_key: tuple[object, ...] | None = None
        self._estimated_weights: torch.Tensor | None = None

    def clear_geometry_cache(self) -> None:
        self._estimated_weight_key = None
        self._estimated_weights = None

    def _weights(
        self,
        coordinates: torch.Tensor,
        supplied: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if supplied is not None:
            if supplied.ndim == 1:
                supplied = supplied[None]
            if supplied.shape[1] != coordinates.shape[1] or supplied.shape[0] not in {
                1,
                coordinates.shape[0],
            }:
                raise ValueError("weights must have shape [batch, points] or [points]")
            if bool((supplied < 0).any()):
                raise ValueError("weights cannot be negative")
            supplied = supplied.to(device=coordinates.device, dtype=coordinates.dtype)
            return supplied.expand(coordinates.shape[0], -1) * mask
        key = (
            tuple(coordinates.shape),
            coordinates.device.type,
            coordinates.device.index,
            coordinates.dtype,
            int(coordinates.data_ptr()),
            int(getattr(coordinates, "_version", 0)),
            hash(mask.detach().cpu().numpy().tobytes()),
            self.volume_estimator,
        )
        if self._estimated_weight_key != key or self._estimated_weights is None:
            self._estimated_weights = estimate_cell_volumes(
                coordinates,
                self.domain,
                mask=mask,
                method=self.volume_estimator,
            )
            self._estimated_weight_key = key
        return self._estimated_weights


def resolve_domain(domain: BoxDomain | None, spatial_dim: int) -> BoxDomain:
    return as_box_domain(domain, spatial_dim)

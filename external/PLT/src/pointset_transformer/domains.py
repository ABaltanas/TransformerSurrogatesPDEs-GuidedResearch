"""Physical box domains and periodic coordinate operations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Sequence

import torch


@dataclass(frozen=True)
class BoxDomain:
    """An axis-aligned one-, two-, or three-dimensional physical domain.

    Parameters
    ----------
    bounds:
        One ``(lower, upper)`` pair per spatial dimension.
    periodic:
        Either one flag applied to every axis or one flag per axis. Periodic
        structured grids use unique degrees of freedom and omit the upper
        endpoint of a periodic axis.
    """

    bounds: tuple[tuple[float, float], ...]
    periodic: tuple[bool, ...] | bool = False

    def __post_init__(self) -> None:
        bounds = tuple((float(lower), float(upper)) for lower, upper in self.bounds)
        if len(bounds) not in {1, 2, 3}:
            raise ValueError("BoxDomain currently supports one, two, or three dimensions")
        if any(upper <= lower for lower, upper in bounds):
            raise ValueError("Every domain upper bound must exceed its lower bound")
        periodic = self.periodic
        if isinstance(periodic, bool):
            periodic = (periodic,) * len(bounds)
        else:
            periodic = tuple(bool(value) for value in periodic)
        if len(periodic) != len(bounds):
            raise ValueError("periodic must contain one flag per spatial dimension")
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "periodic", periodic)

    @classmethod
    def unit(cls, dimension: int, *, periodic: bool | Sequence[bool] = False) -> "BoxDomain":
        """Construct ``[0, 1]`` in each dimension."""

        if dimension not in {1, 2, 3}:
            raise ValueError("dimension must be 1, 2, or 3")
        return cls(tuple((0.0, 1.0) for _ in range(dimension)), periodic=periodic)

    @property
    def dimension(self) -> int:
        return len(self.bounds)

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(upper - lower for lower, upper in self.bounds)

    @property
    def volume(self) -> float:
        return float(reduce(mul, self.lengths, 1.0))

    def _bounds_tensor(self, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lower = reference.new_tensor([bound[0] for bound in self.bounds])
        upper = reference.new_tensor([bound[1] for bound in self.bounds])
        return lower, upper

    def minimum_image(self, displacement: torch.Tensor) -> torch.Tensor:
        """Apply the minimum-image convention along periodic axes."""

        if displacement.shape[-1] != self.dimension:
            raise ValueError("Displacement dimension does not match the domain")
        result = displacement
        if any(self.periodic):
            lengths = displacement.new_tensor(self.lengths)
            periodic = torch.tensor(self.periodic, device=displacement.device, dtype=torch.bool)
            wrapped = displacement - lengths * torch.round(displacement / lengths)
            result = torch.where(periodic, wrapped, displacement)
        return result

    def wrap(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Wrap periodic coordinates into the fundamental box."""

        if coordinates.shape[-1] != self.dimension:
            raise ValueError("Coordinate dimension does not match the domain")
        lower, upper = self._bounds_tensor(coordinates)
        lengths = upper - lower
        periodic = torch.tensor(self.periodic, device=coordinates.device, dtype=torch.bool)
        wrapped = lower + torch.remainder(coordinates - lower, lengths)
        return torch.where(periodic, wrapped, coordinates)

    def project(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Wrap periodic axes and clamp open axes to the physical box."""

        wrapped = self.wrap(coordinates)
        lower, upper = self._bounds_tensor(wrapped)
        clamped = torch.maximum(lower, torch.minimum(upper, wrapped))
        periodic = torch.tensor(self.periodic, device=coordinates.device, dtype=torch.bool)
        return torch.where(periodic, wrapped, clamped)

    def contains(self, coordinates: torch.Tensor, *, tolerance: float = 0.0) -> torch.Tensor:
        """Return a mask identifying coordinates inside non-periodic axes."""

        lower, upper = self._bounds_tensor(coordinates)
        inside = (coordinates >= lower - tolerance) & (coordinates <= upper + tolerance)
        periodic = torch.tensor(self.periodic, device=coordinates.device, dtype=torch.bool)
        return torch.where(periodic, torch.ones_like(inside), inside).all(dim=-1)

    def grid_coordinates(
        self,
        shape: Sequence[int],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return flattened tensor-product coordinates in physical units.

        The returned coordinate order follows tensor indexing: the last axis
        varies fastest. Periodic axes omit their upper endpoint.
        """

        shape = tuple(int(size) for size in shape)
        if len(shape) != self.dimension or any(size < 2 for size in shape):
            raise ValueError("shape must contain at least two points per domain axis")
        axes = []
        for size, (lower, upper), periodic in zip(shape, self.bounds, self.periodic, strict=True):
            if periodic:
                axis = lower + (upper - lower) * torch.arange(size, device=device, dtype=dtype) / size
            else:
                axis = torch.linspace(lower, upper, size, device=device, dtype=dtype)
            axes.append(axis)
        mesh = torch.meshgrid(*axes, indexing="ij")
        return torch.stack(mesh, dim=-1).reshape(-1, self.dimension)


def as_box_domain(
    domain: BoxDomain | None,
    dimension: int,
) -> BoxDomain:
    """Return ``domain`` or a non-periodic unit box with validation."""

    resolved = BoxDomain.unit(dimension) if domain is None else domain
    if resolved.dimension != dimension:
        raise ValueError("Domain dimension does not match the model")
    return resolved

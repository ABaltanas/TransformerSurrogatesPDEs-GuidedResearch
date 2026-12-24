"""Benchmark-independent point-cloud geometry construction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pointset_transformer import BoxDomain, RadiusGraphIndex


@dataclass(frozen=True)
class PointCloudGeometry:
    """Coordinates, physical measures, and a reusable fixed-radius graph.

    ``field_shape`` is optional because unstructured benchmarks do not need a
    tensor-grid representation. Coordinates and measures may therefore be
    supplied independently for every sample by constructing one geometry per
    discretization.
    """

    coordinates: torch.Tensor
    weights: torch.Tensor
    domain: BoxDomain
    radius_graph: RadiusGraphIndex
    field_shape: tuple[int, ...] | None = None

    @property
    def n_points(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def resolution(self) -> int:
        if (
            self.field_shape is None
            or len(self.field_shape) != 2
            or self.field_shape[0] != self.field_shape[1]
        ):
            raise AttributeError("geometry does not represent a square grid")
        return int(self.field_shape[0])


def build_point_cloud_geometry(
    coordinates: torch.Tensor,
    weights: torch.Tensor,
    *,
    domain: BoxDomain,
    radius: float,
    cutoff_power: float | None = None,
    compress_relative_offsets: bool | str = False,
    field_shape: tuple[int, ...] | None = None,
) -> PointCloudGeometry:
    """Build the geometry used by PLT from explicit collocation data."""

    coordinates = torch.as_tensor(coordinates, dtype=torch.float32).contiguous()
    weights = torch.as_tensor(weights, dtype=torch.float32).contiguous()
    if coordinates.ndim != 2:
        raise ValueError("coordinates must have shape [points, spatial_dim]")
    if weights.ndim != 1 or weights.shape[0] != coordinates.shape[0]:
        raise ValueError("weights must have shape [points]")
    if coordinates.shape[1] != domain.dimension:
        raise ValueError("coordinate dimension does not match the domain")
    if bool((weights <= 0).any()):
        raise ValueError("physical point weights must be positive")
    if field_shape is not None:
        expected = 1
        for extent in field_shape:
            expected *= int(extent)
        if expected != coordinates.shape[0]:
            raise ValueError("field_shape does not match the point count")
        field_shape = tuple(int(extent) for extent in field_shape)
    return PointCloudGeometry(
        coordinates=coordinates,
        weights=weights,
        domain=domain,
        radius_graph=RadiusGraphIndex(
            coordinates,
            weights,
            domain=domain,
            radius=float(radius),
            cutoff_power=cutoff_power,
            compress_relative_offsets=compress_relative_offsets,
        ),
        field_shape=field_shape,
    )


__all__ = ["PointCloudGeometry", "build_point_cloud_geometry"]

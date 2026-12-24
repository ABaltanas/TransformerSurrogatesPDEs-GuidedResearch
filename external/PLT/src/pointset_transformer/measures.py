"""Physical cell-volume estimation for sampled point clouds."""

from __future__ import annotations

import itertools
import logging
import math
from typing import Iterable

import numpy as np
import torch
from scipy.spatial import QhullError, Voronoi

from .domains import BoxDomain

logger = logging.getLogger(__name__)


def _clip_polygon_axis(
    polygon: np.ndarray,
    *,
    axis: int,
    value: float,
    keep_greater: bool,
) -> np.ndarray:
    if polygon.size == 0:
        return polygon
    output: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = previous[axis] >= value if keep_greater else previous[axis] <= value
    for current in polygon:
        current_inside = current[axis] >= value if keep_greater else current[axis] <= value
        if current_inside != previous_inside:
            denominator = current[axis] - previous[axis]
            fraction = 0.0 if abs(denominator) < 1.0e-15 else (value - previous[axis]) / denominator
            output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return np.asarray(output, dtype=np.float64)


def _clip_to_box(polygon: np.ndarray, domain: BoxDomain) -> np.ndarray:
    result = polygon
    for axis, (lower, upper) in enumerate(domain.bounds):
        result = _clip_polygon_axis(result, axis=axis, value=lower, keep_greater=True)
        result = _clip_polygon_axis(result, axis=axis, value=upper, keep_greater=False)
    return result


def _polygon_area(polygon: np.ndarray) -> float:
    if polygon.shape[0] < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _finite_voronoi_regions(voronoi: Voronoi, radius: float) -> list[np.ndarray]:
    """Reconstruct finite 2D Voronoi polygons, including boundary regions."""

    if voronoi.points.shape[1] != 2:
        raise ValueError("Finite Voronoi reconstruction is only defined in 2D")
    center = voronoi.points.mean(axis=0)
    ridge_map: dict[int, list[tuple[int, int, int]]] = {}
    for (point_a, point_b), (vertex_a, vertex_b) in zip(
        voronoi.ridge_points, voronoi.ridge_vertices, strict=True
    ):
        ridge_map.setdefault(int(point_a), []).append((int(point_b), vertex_a, vertex_b))
        ridge_map.setdefault(int(point_b), []).append((int(point_a), vertex_a, vertex_b))

    vertices = voronoi.vertices.tolist()
    regions: list[np.ndarray] = []
    for point_index, region_index in enumerate(voronoi.point_region):
        region = voronoi.regions[region_index]
        if region and all(vertex >= 0 for vertex in region):
            regions.append(np.asarray([vertices[vertex] for vertex in region], dtype=np.float64))
            continue

        finite_vertices = [vertex for vertex in region if vertex >= 0]
        for other_index, vertex_a, vertex_b in ridge_map.get(point_index, []):
            if vertex_a >= 0 and vertex_b >= 0:
                continue
            finite_vertex = vertex_b if vertex_a < 0 else vertex_a
            tangent = voronoi.points[other_index] - voronoi.points[point_index]
            tangent /= np.linalg.norm(tangent)
            normal = np.asarray((-tangent[1], tangent[0]))
            midpoint = 0.5 * (voronoi.points[point_index] + voronoi.points[other_index])
            direction = np.sign(np.dot(midpoint - center, normal)) * normal
            far_point = voronoi.vertices[finite_vertex] + direction * radius
            vertices.append(far_point.tolist())
            finite_vertices.append(len(vertices) - 1)

        polygon = np.asarray([vertices[vertex] for vertex in finite_vertices], dtype=np.float64)
        if polygon.shape[0] > 2:
            centroid = polygon.mean(axis=0)
            angles = np.arctan2(polygon[:, 1] - centroid[1], polygon[:, 0] - centroid[0])
            polygon = polygon[np.argsort(angles)]
        regions.append(polygon)
    return regions


def _periodic_tiling(points: np.ndarray, domain: BoxDomain) -> tuple[np.ndarray, np.ndarray]:
    shifts: list[Iterable[float]] = []
    for length, periodic in zip(domain.lengths, domain.periodic, strict=True):
        shifts.append((-length, 0.0, length) if periodic else (0.0,))
    tiled = []
    central_indices = np.empty(points.shape[0], dtype=np.int64)
    for shift in itertools.product(*shifts):
        start = len(tiled) * points.shape[0]
        tiled.append(points + np.asarray(shift, dtype=np.float64))
        if all(component == 0.0 for component in shift):
            central_indices[:] = np.arange(start, start + points.shape[0])
    return np.concatenate(tiled, axis=0), central_indices


def _voronoi_areas_2d(points: np.ndarray, domain: BoxDomain) -> np.ndarray:
    tiled_points, central_indices = _periodic_tiling(points, domain)
    voronoi = Voronoi(tiled_points)
    radius = 8.0 * max(domain.lengths)
    regions = _finite_voronoi_regions(voronoi, radius)
    areas = np.asarray(
        [_polygon_area(_clip_to_box(regions[index], domain)) for index in central_indices],
        dtype=np.float64,
    )
    if not np.isfinite(areas).all() or np.any(areas <= 0.0):
        raise ValueError("Voronoi construction produced a non-positive cell")
    return areas


def _cell_lengths_1d(points: np.ndarray, domain: BoxDomain) -> np.ndarray:
    order = np.argsort(points[:, 0])
    sorted_points = points[order, 0]
    lower, upper = domain.bounds[0]
    if domain.periodic[0]:
        length = upper - lower
        forward = np.remainder(np.roll(sorted_points, -1) - sorted_points, length)
        backward = np.roll(forward, 1)
        sorted_weights = 0.5 * (forward + backward)
    else:
        boundaries = np.empty(sorted_points.size + 1, dtype=np.float64)
        boundaries[0], boundaries[-1] = lower, upper
        boundaries[1:-1] = 0.5 * (sorted_points[:-1] + sorted_points[1:])
        sorted_weights = np.diff(boundaries)
    weights = np.empty_like(sorted_weights)
    weights[order] = sorted_weights
    return weights


def _knn_volumes(points: np.ndarray, domain: BoxDomain, *, neighbours: int = 8) -> np.ndarray:
    n_points, dimension = points.shape
    if n_points == 1:
        return np.asarray([domain.volume], dtype=np.float64)
    delta = points[None, :, :] - points[:, None, :]
    for axis, (periodic, length) in enumerate(zip(domain.periodic, domain.lengths, strict=True)):
        if periodic:
            delta[..., axis] -= length * np.round(delta[..., axis] / length)
    distances = np.linalg.norm(delta, axis=-1)
    k = min(max(1, neighbours), n_points - 1)
    radius = np.partition(distances, k, axis=1)[:, k]
    unit_ball = 2.0 if dimension == 1 else math.pi
    volumes = unit_ball * np.maximum(radius, np.finfo(np.float64).eps) ** dimension / k
    return volumes * (domain.volume / volumes.sum())


def _estimate_row(points: np.ndarray, domain: BoxDomain, method: str) -> np.ndarray:
    if points.shape[0] < 1:
        raise ValueError("Cannot estimate volumes for an empty point set")
    delta = points[None] - points[:, None]
    distances = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distances, np.inf)
    if points.shape[0] > 1 and float(distances.min()) <= 1.0e-12 * max(domain.lengths):
        raise ValueError("Point coordinates contain duplicates or near-duplicates")

    if method not in {"auto", "voronoi", "knn"}:
        raise ValueError("method must be 'auto', 'voronoi', or 'knn'")
    if method == "knn":
        return _knn_volumes(points, domain)
    try:
        weights = (
            _cell_lengths_1d(points, domain)
            if domain.dimension == 1
            else _voronoi_areas_2d(points, domain)
        )
    except (QhullError, ValueError, FloatingPointError) as error:
        if method == "voronoi":
            raise
        logger.warning("Voronoi volume estimation failed (%s); using normalized kNN volumes", error)
        weights = _knn_volumes(points, domain)
    return weights * (domain.volume / weights.sum())


def estimate_cell_volumes(
    coordinates: torch.Tensor,
    domain: BoxDomain,
    *,
    mask: torch.Tensor | None = None,
    method: str = "auto",
    log_estimate: bool = True,
) -> torch.Tensor:
    """Estimate physical Voronoi-like cell volumes for a point cloud.

    One-dimensional cells use exact midpoint boundaries. Two-dimensional cells
    use box-clipped Voronoi polygons, with normalized kNN volumes as the
    automatic fallback. Returned weights sum to the physical domain volume for
    each batch row. The estimator is intentionally detached from autograd.
    """

    if coordinates.ndim == 2:
        coordinates = coordinates[None]
    if coordinates.ndim != 3 or coordinates.shape[-1] != domain.dimension:
        raise ValueError("coordinates must have shape [batch or 1, points, dimension]")
    if mask is None:
        mask = torch.ones(coordinates.shape[:2], dtype=torch.bool, device=coordinates.device)
    elif mask.ndim == 1:
        mask = mask[None]
    if mask.shape != coordinates.shape[:2]:
        raise ValueError("mask shape must match coordinate batch and point dimensions")
    if log_estimate:
        logger.warning("No physical point weights supplied; estimating local cell volumes using %s", method)

    coordinates_np = coordinates.detach().cpu().double().numpy()
    mask_np = mask.detach().cpu().numpy()
    weights = np.zeros(coordinates.shape[:2], dtype=np.float64)
    for batch_index, row in enumerate(coordinates_np):
        valid = mask_np[batch_index]
        weights[batch_index, valid] = _estimate_row(row[valid], domain, method)
    return torch.as_tensor(weights, device=coordinates.device, dtype=coordinates.dtype)

"""Deterministic farthest-point sampling for reusable geometry preprocessing."""

from __future__ import annotations

import numpy as np


def farthest_point_indices(
    coordinates: np.ndarray, count: int, *, seed: int = 0,
) -> np.ndarray:
    """Exact Euclidean FPS with a seeded first point and stable index tie breaks.

    Only O(N) distances are stored. Selected indices remain unique even when
    several input points have identical coordinates. This selects centers, not
    a guaranteed cover of a separately radius-limited/capped attention graph.
    """

    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("coordinates must be a finite [points, dimensions] array")
    if points.shape[1] < 1 or not 1 <= count <= len(points):
        raise ValueError("FPS count must be between 1 and the number of points")
    selected = np.empty(count, dtype=np.int64)
    distances = np.full(len(points), np.inf)
    displacement = np.empty_like(points)
    squared = np.empty(len(points))
    current = int(np.random.default_rng(seed).integers(len(points)))
    for index in range(count):
        selected[index] = current
        np.subtract(points, points[current], out=displacement)
        np.einsum("ij,ij->i", displacement, displacement, out=squared)
        np.minimum(distances, squared, out=distances)
        distances[current] = -np.inf
        current = int(distances.argmax())
    return selected

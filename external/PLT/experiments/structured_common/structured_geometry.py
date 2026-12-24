"""Area weights and capped neighborhoods for the Plasticity grid."""

from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

def structured_quad_lumped_weights(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Lump every physical quadrilateral's area equally to its four nodes."""

    grid = np.asarray(points, dtype=np.float64).reshape(*shape, 2)
    p00 = grid[:-1, :-1]
    p10 = grid[1:, :-1]
    p11 = grid[1:, 1:]
    p01 = grid[:-1, 1:]
    cross_a = np.abs(
        (p10[..., 0] - p00[..., 0]) * (p01[..., 1] - p00[..., 1])
        - (p10[..., 1] - p00[..., 1]) * (p01[..., 0] - p00[..., 0])
    )
    cross_b = np.abs(
        (p11[..., 0] - p10[..., 0]) * (p01[..., 1] - p10[..., 1])
        - (p11[..., 1] - p10[..., 1]) * (p01[..., 0] - p10[..., 0])
    )
    cell_area = 0.5 * (cross_a + cross_b)
    nodal = np.zeros(shape, dtype=np.float64)
    contribution = 0.25 * cell_area
    nodal[:-1, :-1] += contribution
    nodal[1:, :-1] += contribution
    nodal[1:, 1:] += contribution
    nodal[:-1, 1:] += contribution
    nodal = nodal.reshape(-1)
    positive = nodal[nodal > 0.0]
    if positive.size != nodal.size:
        # Degenerate duplicate seam nodes retain a small, mesh-scale measure.
        nodal[nodal <= 0.0] = positive.min() if positive.size else 1.0
    return nodal / nodal.sum()


def capped_radius_neighbors(points: np.ndarray, radius: float, cap: int) -> np.ndarray:
    """Return the nearest ``cap`` members of every physical-radius ball."""

    tree = cKDTree(points)
    distances, indices = tree.query(
        points, k=min(cap, points.shape[0]), distance_upper_bound=radius, workers=-1
    )
    if indices.ndim == 1:
        indices = indices[:, None]
    output = np.full((points.shape[0], cap), -1, dtype=np.int16)
    valid = indices < points.shape[0]
    width = indices.shape[1]
    selected = np.where(valid, indices, 0).astype(np.int64)
    output[:, :width] = np.where(valid, selected, -1).astype(np.int16)
    if np.any(output[:, 0] < 0):
        raise ValueError("Every point must be present in its own radius ball")
    return output

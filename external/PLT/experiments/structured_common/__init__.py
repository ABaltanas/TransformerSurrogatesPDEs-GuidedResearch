"""Shared numerical helpers for the solid-mechanics benchmarks."""
from .metrics import per_sample_relative_l2
from .structured_geometry import capped_radius_neighbors, structured_quad_lumped_weights

__all__ = ["capped_radius_neighbors", "per_sample_relative_l2", "structured_quad_lumped_weights"]

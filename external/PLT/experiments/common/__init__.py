"""Reusable experiment infrastructure shared by PDE benchmarks."""

from .pointcloud import PointCloudGeometry, build_point_cloud_geometry
from .plt import build_plt
from .capped_graph import capped_graph_batch
from .config import (
    config_fingerprint,
    configured_resolution,
    dump_config,
    positive_float,
    positive_int,
    serializable_config,
)
from .reproducibility import (
    count_trainable_parameters,
    decode_pointwise_values,
    package_source_fingerprint,
    reconcile_metrics,
    source_tree_fingerprint,
    synchronize,
)
from .schedulers import build_batch_scheduler, validate_batch_scheduler

__all__ = [
    "PointCloudGeometry",
    "build_point_cloud_geometry",
    "build_plt",
    "build_batch_scheduler",
    "capped_graph_batch",
    "config_fingerprint",
    "configured_resolution",
    "count_trainable_parameters",
    "decode_pointwise_values",
    "dump_config",
    "package_source_fingerprint",
    "positive_float",
    "positive_int",
    "reconcile_metrics",
    "source_tree_fingerprint",
    "synchronize",
    "serializable_config",
    "validate_batch_scheduler",
]

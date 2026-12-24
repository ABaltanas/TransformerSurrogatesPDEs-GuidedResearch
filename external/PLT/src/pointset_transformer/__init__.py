"""Point-Set Local Transformer and point-cloud geometry utilities."""

from .conditioning import ConditionEmbedding
from .csr_attention import triton_csr_attention_available
from .domains import BoxDomain
from .geometry import (
    BatchedRaggedNeighborhood,
    Neighborhood,
    RadiusSearchIndex,
    RaggedNeighborhood,
    build_neighborhood,
    neighborhood_to_batched_csr,
)
from .measures import estimate_cell_volumes
from .models import PLT
from .sampling import (
    InducedCrossPointCloudBatch,
    InducedPointCloud,
    InducedPointCloudBatch,
    RandomPointSampler,
    RadiusGraphIndex,
    ShuffledPointSampler,
    batch_induced_point_clouds,
)

__version__ = "0.1.0"

__all__ = [
    "BatchedRaggedNeighborhood",
    "BoxDomain",
    "PLT",
    "ConditionEmbedding",
    "InducedCrossPointCloudBatch",
    "InducedPointCloud",
    "InducedPointCloudBatch",
    "Neighborhood",
    "RadiusGraphIndex",
    "RadiusSearchIndex",
    "RaggedNeighborhood",
    "RandomPointSampler",
    "ShuffledPointSampler",
    "batch_induced_point_clouds",
    "build_neighborhood",
    "estimate_cell_volumes",
    "neighborhood_to_batched_csr",
    "triton_csr_attention_available",
]

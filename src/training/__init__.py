"""Surrogate model training subsystem.

Provides orchestrators, typed batch contracts, interfaces, and strategies for
neural operator optimization, batch preparation, model wrapping, and real-time
execution telemetry.
"""

from src.training import (
    batch_loaders,
    checkpoints,
    contracts,
    interfaces,
    loggers,
    losses,
    optimizers,
    wrappers,
)
from src.training.batch_loaders import (
    DieDatasetSurfVolBatchLoader,
    StandardBatchLoader,
    SurfVolBatchLoader,
)
from src.training.checkpoints import TorchCheckpointHandler
from src.training.contracts import SurfVolBatch
from src.training.engine import TrainingEngine
from src.training.interfaces import (
    BatchLoader,
    CheckpointHandler,
    KillSwitch,
    LossEngine,
    ModelWrapper,
    Optimizer,
    TelemetryLogger,
)
from src.training.loggers import (
    CliProgressMonitor,
    CompositeTelemetryLogger,
    JsonMetricsLogger,
)
from src.training.losses import (
    CompositePhysicsLossEngine,
    MSELossEngine,
    RelativeL2LossEngine,
)
from src.training.optimizers import (
    CompositeKillSwitch,
    ConvergenceRateKillSwitch,
    EarlyStoppingKillSwitch,
    Lion,
    NaNOrDivergenceKillSwitch,
    OptimizerController,
    OptimizerFactory,
    StandardOptimizer,
)
from src.training.wrappers.smart_wrapper import SMARTModelWrapper
from src.training.wrappers.updet_wrapper import UPDEtModelWrapper

__all__ = [
    # Role Submodules (IDE-discoverable namespaces)
    "batch_loaders",
    "checkpoints",
    "contracts",
    "interfaces",
    "loggers",
    "losses",
    "optimizers",
    "wrappers",
    # Batch Contracts
    "SurfVolBatch",
    # Interfaces
    "BatchLoader",
    "ModelWrapper",
    "LossEngine",
    "Optimizer",
    "KillSwitch",
    "CheckpointHandler",
    "TelemetryLogger",
    # Concrete & Abstract Loaders
    "SurfVolBatchLoader",
    "DieDatasetSurfVolBatchLoader",
    "StandardBatchLoader",
    # Concrete Wrappers
    "SMARTModelWrapper",
    "UPDEtModelWrapper",
    # Concrete Losses
    "RelativeL2LossEngine",
    "MSELossEngine",
    "CompositePhysicsLossEngine",
    # Optimizer & Strategies
    "OptimizerController",
    "OptimizerFactory",
    "StandardOptimizer",
    "Lion",
    "NaNOrDivergenceKillSwitch",
    "EarlyStoppingKillSwitch",
    "ConvergenceRateKillSwitch",
    "CompositeKillSwitch",
    # Checkpointing
    "TorchCheckpointHandler",
    # Telemetry
    "CliProgressMonitor",
    "JsonMetricsLogger",
    "CompositeTelemetryLogger",
    # Orchestrator
    "TrainingEngine",
]

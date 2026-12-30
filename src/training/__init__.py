"""Surrogate model training subsystem.

Provides orchestrators, typed batch contracts, interfaces, and strategies for
neural operator optimization, batch preparation, model wrapping, and real-time
execution telemetry.
"""

from src.training import (
    batch_loaders,
    budgets,
    checkpoints,
    contracts,
    interfaces,
    loggers,
    losses,
    optimizers,
    safeguards,
    schedulers,
    wrappers,
)
from src.training.batch_loaders import (
    DieDatasetPointSetBatchLoader,
    DieDatasetSurfVolBatchLoader,
    StandardBatchLoader,
    SurfVolBatchLoader,
)
from src.training.drivaer_loaders import (
    DrivAerPointSetBatchLoader,
    DrivAerPoolDataset,
    DrivAerSurfVolBatchLoader,
)
from src.training.budgets import (
    EpochBudget,
    FLOPsBudget,
    IndefiniteBudget,
    StepBudget,
    WallClockBudget,
)
from src.training.checkpoints import TorchCheckpointHandler
from src.training.contracts import PointSetBatch, SurfVolBatch
from src.training.engine import TrainingEngine
from src.training.interfaces import (
    BatchLoader,
    Budget,
    CheckpointHandler,
    KillSwitch,
    LossEngine,
    LRPolicy,
    LRReductionTrigger,
    ModelWrapper,
    Optimizer,
    SafeguardPolicy,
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
    PLTPerSampleRelL2LossEngine,
    RelativeL2LossEngine,
    SMARTCombinedRelL2LossEngine,
    UPDEtChannelRelL2LossEngine,
)
from src.training.optimizers import (
    CompositeKillSwitch,
    ConvergenceRateKillSwitch,
    EarlyStoppingKillSwitch,
    FLOPsKillSwitch,
    Lion,
    MinLRKillSwitch,
    NaNOrDivergenceKillSwitch,
    OptimizerController,
    OptimizerFactory,
    StandardOptimizer,
    StepKillSwitch,
    WallClockKillSwitch,
)
from src.training.safeguards import (
    CompositeSafeguardPolicy,
    NumericalDivergencePolicy,
    RollbackWeightSafeguard,
    TrainSpikeSafeguardPolicy,
    ValSpikeSafeguardPolicy,
)
from src.training.schedulers import (
    CompositeLRReductionTrigger,
    ConstantLRPolicy,
    CosineAnnealingPolicy,
    DynamicLRPolicy,
    DynamicLRScheduler,
    LinearLRPolicy,
    LRSchedulerStage,
    OLSConvergenceTrigger,
    PlateauMetricTrigger,
    PowerLawGainTrigger,
    SequentialLRScheduler,
    StaticLRPolicy,
)
from src.training.wrappers.plt_wrapper import PLTModelWrapper
from src.training.wrappers.smart_wrapper import SMARTModelWrapper
from src.training.wrappers.updet_wrapper import UPDEtModelWrapper

__all__ = [
    # Role Submodules (IDE-discoverable namespaces)
    "batch_loaders",
    "budgets",
    "checkpoints",
    "contracts",
    "interfaces",
    "loggers",
    "losses",
    "optimizers",
    "safeguards",
    "schedulers",
    "wrappers",
    # Batch Contracts
    "PointSetBatch",
    "SurfVolBatch",
    # Interfaces
    "BatchLoader",
    "ModelWrapper",
    "LossEngine",
    "Optimizer",
    "KillSwitch",
    "Budget",
    "LRPolicy",
    "LRReductionTrigger",
    "SafeguardPolicy",
    "CheckpointHandler",
    "TelemetryLogger",
    # Concrete & Abstract Loaders
    "SurfVolBatchLoader",
    "DieDatasetSurfVolBatchLoader",
    "DieDatasetPointSetBatchLoader",
    "DrivAerPoolDataset",
    "DrivAerSurfVolBatchLoader",
    "DrivAerPointSetBatchLoader",
    "StandardBatchLoader",
    # Concrete Wrappers
    "PLTModelWrapper",
    "SMARTModelWrapper",
    "UPDEtModelWrapper",
    # Concrete Losses
    "RelativeL2LossEngine",
    "SMARTCombinedRelL2LossEngine",
    "UPDEtChannelRelL2LossEngine",
    "PLTPerSampleRelL2LossEngine",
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
    "MinLRKillSwitch",
    "WallClockKillSwitch",
    "FLOPsKillSwitch",
    "StepKillSwitch",
    "CompositeKillSwitch",
    # Orthogonal Compute Budgets
    "EpochBudget",
    "StepBudget",
    "WallClockBudget",
    "FLOPsBudget",
    "IndefiniteBudget",
    # Staged LR Schedulers, Policies & Triggers
    "SequentialLRScheduler",
    "LRSchedulerStage",
    "StaticLRPolicy",
    "LinearLRPolicy",
    "CosineAnnealingPolicy",
    "ConstantLRPolicy",
    "DynamicLRPolicy",
    "DynamicLRScheduler",
    "PowerLawGainTrigger",
    "PlateauMetricTrigger",
    "OLSConvergenceTrigger",
    "CompositeLRReductionTrigger",
    # Anti-Explosion Safeguards & Policies
    "RollbackWeightSafeguard",
    "NumericalDivergencePolicy",
    "ValSpikeSafeguardPolicy",
    "TrainSpikeSafeguardPolicy",
    "CompositeSafeguardPolicy",
    # Checkpointing
    "TorchCheckpointHandler",
    # Telemetry
    "CliProgressMonitor",
    "JsonMetricsLogger",
    "CompositeTelemetryLogger",
    # Orchestrator
    "TrainingEngine",
]

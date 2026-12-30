"""Data processing package implementing the DatasetEngine architecture."""

from src.data import (
    exporters,
    importers,
    interfaces,
    modelers,
    normalizer,
    setups,
    splitter,
)
from src.data.drivaer import (
    DRIVAER_CONST_REF_AREA,
    DRIVAER_Q_KIN,
    DRIVAER_U_INF,
    build_plt_hybrid_support_and_cache,
    integrate_aerodynamic_coefficients,
    load_drivaer_boundary_h5,
    load_drivaer_metadata,
    load_drivaer_volume_h5,
    normalize_coords_isotropic,
    stratified_cd_split,
)
from src.data.engine import DatasetEngine
from src.data.exporters import NpzExporter
from src.data.importers import MatlabImporter
from src.data.interfaces import (
    DatasetModeler,
    FormatExporter,
    FormatImporter,
    PhysicalSetup,
)
from src.data.modelers import (
    CompositeModeler,
    ConsiderOnlyFinalStepModeler,
    TemporalTrajectoryModeler,
)
from src.data.normalizer import DatasetNormalizer
from src.data.setups import PlasticitySetup
from src.data.splitter import DatasetSplitter

__all__ = [
    # Role Submodules (IDE-discoverable namespaces)
    "exporters",
    "importers",
    "interfaces",
    "modelers",
    "normalizer",
    "setups",
    "splitter",
    # Orchestrator & Components
    "DatasetEngine",
    "DatasetModeler",
    "ConsiderOnlyFinalStepModeler",
    "TemporalTrajectoryModeler",
    "CompositeModeler",
    "FormatImporter",
    "MatlabImporter",
    "PhysicalSetup",
    "PlasticitySetup",
    "DatasetSplitter",
    "DatasetNormalizer",
    "FormatExporter",
    "NpzExporter",
    # DrivAerML 3D Utilities
    "DRIVAER_U_INF",
    "DRIVAER_Q_KIN",
    "DRIVAER_CONST_REF_AREA",
    "load_drivaer_metadata",
    "load_drivaer_boundary_h5",
    "load_drivaer_volume_h5",
    "integrate_aerodynamic_coefficients",
    "stratified_cd_split",
    "build_plt_hybrid_support_and_cache",
    "normalize_coords_isotropic",
]

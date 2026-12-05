# ==============================================================================
# DATA GENERATION MODULE INIT
# ------------------------------------------------------------------------------
# INLET-OUTLET Synthetic Training Data Generator & SPEC-DG-V4.1 Core Package.
# Exposes configuration loaders (legacy) and lightweight v4.1 lineage helpers.
# ==============================================================================

from .config import (
    SimulationConfig,
    MLPrepConfig,
    load_simulation_config,
    load_ml_prep_config,
    validate_simulation_config,
)
from .lineage import (
    AssetIntegrityError,
    DirtyRepositoryError,
    build_dataset_card,
    get_git_lineage,
    get_package_versions,
    load_dataset_card,
    lock_engine_assets,
    verify_assets_lock,
    write_dataset_card,
)

__all__ = [
    "SimulationConfig",
    "MLPrepConfig",
    "load_simulation_config",
    "load_ml_prep_config",
    "validate_simulation_config",
    "AssetIntegrityError",
    "DirtyRepositoryError",
    "build_dataset_card",
    "get_git_lineage",
    "get_package_versions",
    "load_dataset_card",
    "lock_engine_assets",
    "verify_assets_lock",
    "write_dataset_card",
]

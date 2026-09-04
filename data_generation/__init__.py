# ==============================================================================
# DATA GENERATION MODULE INIT
# ------------------------------------------------------------------------------
# KBA-HRM Synthetic Training Data Generator Core Package.
# This module exposes the primary configuration classes to the rest of the 
# pipeline, allowing external scripts to load and validate generation parameters.
# ==============================================================================

from .config import GenerationConfig, load_generation_config, validate_config

__all__ = [
    'GenerationConfig',
    'load_generation_config',
    'validate_config',
]

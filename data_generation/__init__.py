"""
KBA-HRM Synthetic Training Data Generator Core Package.
"""

from .config import GenerationConfig, load_generation_config, validate_config

__all__ = [
    'GenerationConfig',
    'load_generation_config',
    'validate_config',
]

"""PipeTwin-450 Visual EDA, Data QA & Configuration Studio (SPEC-EDA-V1.0).

Lightweight, local-first, zero-database Python workbench for two-phase
Physics Pool datasets (`data/physics_pool/` -> `data/projections/`).
"""

from __future__ import annotations

__title__ = "pipepool-studio"
__version__ = "1.0.0"
__spec_version__ = "SPEC-EDA-V1.0"
__upstream_contract__ = "SPEC-DG-V4.1"
__license__ = "MIT"


class ImmutableArtifactError(PermissionError):
    """Raised when an operation attempts to modify a protected or sealed artifact.

    Protected artifacts include:
    - ``configs/simulation_config.json``
    - ``data/physics_pool/**`` (and any resolved path inside a configured physics pool)
    - ``engine/**``
    - Any campaign or view directory marked ``sealed == True`` in its card/registry
      or read-only on disk (``chmod -R a-w``).
    """


__all__ = [
    "ImmutableArtifactError",
    "__license__",
    "__spec_version__",
    "__title__",
    "__upstream_contract__",
    "__version__",
]

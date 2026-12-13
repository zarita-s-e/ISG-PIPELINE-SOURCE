"""Streamlit Community Cloud root entrypoint for PipeTwin-450 EDA Studio."""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Pin single-threaded BLAS/Numba pools and headless Matplotlib backend for Cloud containers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

# Point EDA Studio to the self-contained Cloud Data Pack shipped on deploy/streamlit-cloud.
os.environ.setdefault("PIPEPOOL_PHYSICS_POOL_DIR", "data/physics_pool")
os.environ.setdefault("PIPEPOOL_PROJECTIONS_DIR", "data/projections")
os.environ.setdefault("PIPEPOOL_DEFAULT_VIEW", "pool-v4.1-pilot")

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eda_studio.app import main  # noqa: E402

main()

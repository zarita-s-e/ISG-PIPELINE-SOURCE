"""
Benchmarking, profiling, and accelerated CPU/GPU solver suite for the PipeTwin-450
1-D transient compressible gas pipeline digital twin.
"""

from .common import (
    BARG_TO_PA_OFFSET,
    CELSIUS_TO_KELVIN_OFFSET,
    GRAVITY,
    PRESET_NAMES,
    REPO_ROOT,
    BenchmarkCase,
    build_benchmark_batch,
    build_benchmark_case,
    build_simulation_config_batch,
    build_simulation_config_case,
    case_to_batch,
    compute_accuracy_metrics,
    compute_cfl_safe_dt,
    compute_reference_solution,
    extract_case_from_batch,
    load_shipped_kelvin_pvt_and_survey,
    make_output_grid,
)
from .cpu_profiling import profile_baseline_engine
from .cpu_solvers import (
    SUPPORTED_SCIPY_METHODS,
    build_sparse_jacobian_structure,
    fused_pvt_lookup_1d,
    solve_numba_batch_prange,
    solve_numba_batch_rk45_prange,
    solve_numba_rk4,
    solve_numba_rk45,
    solve_scipy,
)

__all__ = [
    "BARG_TO_PA_OFFSET",
    "CELSIUS_TO_KELVIN_OFFSET",
    "GRAVITY",
    "PRESET_NAMES",
    "REPO_ROOT",
    "SUPPORTED_SCIPY_METHODS",
    "BenchmarkCase",
    "build_benchmark_batch",
    "build_benchmark_case",
    "build_simulation_config_batch",
    "build_simulation_config_case",
    "build_sparse_jacobian_structure",
    "case_to_batch",
    "compute_accuracy_metrics",
    "compute_cfl_safe_dt",
    "compute_reference_solution",
    "extract_case_from_batch",
    "fused_pvt_lookup_1d",
    "load_shipped_kelvin_pvt_and_survey",
    "make_output_grid",
    "profile_baseline_engine",
    "solve_numba_batch_prange",
    "solve_numba_batch_rk45_prange",
    "solve_numba_rk4",
    "solve_numba_rk45",
    "solve_scipy",
]

"""
Reproducible 5-experiment CPU & GPU benchmark harness for the PipeTwin-450 1-D
transient compressible gas pipeline digital twin.

Usage:
    ./venv/bin/python -m benchmarks.run_benchmarks --mode [quick|full|colab] --output-dir <dir> [--plot]

Experiments executed:
  1. Baseline Cost Anatomy (`exp1_cost_anatomy.csv`):
     Calls `profile_baseline_engine` on `abrupt_demand` (`N=50, 12h` in `full`/`colab`),
     attributing exact call counts, exclusive wall times (ms & % share), and
     theoretical/practical optimization margins across stages (a)-(h).
  2. Grid Stiffness & Integrator Scaling (`exp2_grid_scaling.csv`):
     Sweeps `N in [25, 50, 100, 200, 400]` (`[25, 50]` in `quick`) comparing
     Baseline `RK45`, SciPy `RK23`, `DOP853`, `BDF (sparse Jac)`, `Radau (sparse Jac)`,
     compiled `fastRHS` variants, Fused Numba `RK45` & CFL-scaled `RK4`, vectorized
     `NumpyBatchedSolver`, and any available PyTorch CUDA / JAX XLA GPU backends.
  3. Single-Scenario Method Comparison (`exp3_method_comparison.csv`):
     Evaluates all available CPU & GPU solvers across all 4 physical transient
     presets (`steady_hold`, `scheduled_ramp`, `abrupt_demand`, `supply_drop`) at
     `N=50, 12h`, separating cold JIT/XLA compilation from warm integration time
     and measuring accuracy against a tight `DOP853 (rtol=1e-9, atol=1e-11)` reference.
  4. Batch Throughput Vectorization Scaling (`exp4_batch_scaling.csv`):
     Sweeps batch size `B` (`[1..256]` locally, `[1..2048]` in `colab`) across
     Sequential Baseline CPU, Multi-Core Numba `prange` (`RK4` & `RK45`),
     Vectorized `(B, N)` `NumpyBatchedSolver`, and GPU `TorchBatchedSolver` /
     `JaxBatchedSolver` (`vmap + lax.scan`), reporting total wall time,
     scenarios/sec, and simulated pipeline-hours/sec.
  5. IEEE-754 Float64 vs Raw Float32 vs Gauge-Conditioned Float32 (`exp5_precision_conditioning.csv`):
     Quantifies pressure error (Pa / mbar), pure mantissa rounding error vs `float64`,
     flow drift (kg/s), and linepack mass drift (kg) at ~70 bar (`7.1e6 Pa`) with and
     without `use_gauge_state=True` (`P - P_ref`, `P_ref = 6.5e6 Pa`).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt_mod
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (
    PRESET_NAMES,
    BenchmarkCase,
    build_benchmark_batch,
    build_benchmark_case,
    compute_accuracy_metrics,
    compute_cfl_safe_dt,
    compute_reference_solution,
    extract_case_from_batch,
)
from .cpu_profiling import profile_baseline_engine
from .cpu_solvers import (
    solve_numba_batch_prange,
    solve_numba_batch_rk45_prange,
    solve_numba_rk4,
    solve_numba_rk45,
    solve_scipy,
)
from .gpu_solvers import (
    P_REF_GAUGE_PA,
    fused_bilinear_pvt_batch,
    get_compute_environment,
    list_available_gpu_backends,
    solve_batched,
)

MODES = ("quick", "full", "colab")


# ==============================================================================
# Mode Configuration & Helpers
# ==============================================================================


def get_mode_config(mode: str) -> Dict[str, Any]:
    """Return deterministic experiment hyperparameters for `quick`, `full`, or `colab`."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}.")

    if mode == "quick":
        return {
            "mode": "quick",
            "exp1_n_nodes": 12,
            "exp1_t_end": 600.0,
            "exp1_repeats": 1,
            "exp2_grid_nodes": [12, 24],
            "exp2_t_end": 300.0,
            "exp2_fast_repeats": 1,
            "exp3_n_nodes": 12,
            "exp3_t_end": 300.0,
            "exp3_presets": ["steady_hold", "abrupt_demand"],
            "exp3_fast_repeats": 1,
            "exp4_batch_sizes": [1, 4],
            "exp4_n_nodes": 12,
            "exp4_t_end": 300.0,
            "exp4_seq_measure_max_b": 1,
            "exp4_numpy_rk4_max_b": 4,
            "exp4_numpy_rk45_max_b": 4,
            "exp5_n_nodes": 12,
            "exp5_t_end": 600.0,
            "exp5_presets": ["abrupt_demand"],
            "exp5_batch_size": 4,
            "exp5_batch_t_end": 300.0,
            "dt_out": 60.0,
        }

    if mode == "full":
        return {
            "mode": "full",
            "exp1_n_nodes": 50,
            "exp1_t_end": 43200.0,
            "exp1_repeats": 3,
            "exp2_grid_nodes": [25, 50, 100, 200, 400],
            "exp2_t_end": 14400.0,
            "exp2_fast_repeats": 3,
            "exp3_n_nodes": 50,
            "exp3_t_end": 43200.0,
            "exp3_presets": list(PRESET_NAMES),
            "exp3_fast_repeats": 3,
            "exp4_batch_sizes": [1, 4, 16, 64, 256],
            "exp4_n_nodes": 50,
            "exp4_t_end": 14400.0,
            "exp4_seq_measure_max_b": 4,
            "exp4_numpy_rk4_max_b": 256,
            "exp4_numpy_rk45_max_b": 64,
            "exp5_n_nodes": 50,
            "exp5_t_end": 43200.0,
            "exp5_presets": list(PRESET_NAMES),
            "exp5_batch_size": 64,
            "exp5_batch_t_end": 14400.0,
            "dt_out": 60.0,
        }

    # mode == "colab"
    return {
        "mode": "colab",
        "exp1_n_nodes": 50,
        "exp1_t_end": 43200.0,
        "exp1_repeats": 3,
        "exp2_grid_nodes": [25, 50, 100, 200, 400],
        "exp2_t_end": 14400.0,
        "exp2_fast_repeats": 3,
        "exp3_n_nodes": 50,
        "exp3_t_end": 43200.0,
        "exp3_presets": list(PRESET_NAMES),
        "exp3_fast_repeats": 3,
        "exp4_batch_sizes": [1, 4, 16, 64, 256, 1024, 2048],
        "exp4_n_nodes": 50,
        "exp4_t_end": 14400.0,
        "exp4_seq_measure_max_b": 4,
        "exp4_numpy_rk4_max_b": 256,
        "exp4_numpy_rk45_max_b": 64,
        "exp5_n_nodes": 50,
        "exp5_t_end": 43200.0,
        "exp5_presets": list(PRESET_NAMES),
        "exp5_batch_size": 256,
        "exp5_batch_t_end": 14400.0,
        "dt_out": 60.0,
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Write a list of flat dictionaries to `path` as UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _compute_reference_fast_for_fine_grid(
    case: BenchmarkCase,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> Dict[str, Any]:
    """
    Compute tight `DOP853 (rtol=1e-9, atol=1e-11)` reference trajectory.
    Uses `compute_reference_solution` directly for `N <= 100` and compiled
    machine-identical `use_fast_rhs=True` for `N >= 200` (identical to 4.7e-9 Pa).
    """
    if case.n_nodes <= 100:
        return compute_reference_solution(case, rtol=rtol, atol=atol)
    return solve_scipy(
        case,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=min(14.0, case.dt_out),
        use_fast_rhs=True,
    )


def _run_repeated_solver(
    fn: Callable[[], Dict[str, Any]],
    repeats: int = 1,
) -> Dict[str, Any]:
    """
    Execute `fn()` `repeats` times, preserving the first call's `compile_warmup_s`
    while taking the median warm `solve_wall_s` across runs.
    """
    first = fn()
    if repeats <= 1:
        return first
    walls = [float(first["solve_wall_s"])]
    for _ in range(repeats - 1):
        res = fn()
        walls.append(float(res["solve_wall_s"]))
    med_wall = float(np.median(walls))
    out = dict(first)
    out["solve_wall_s"] = med_wall
    out["solve_wall_std_s"] = float(np.std(walls))
    return out


def _compute_linepack_series_kg(
    P_traj: np.ndarray,
    case: BenchmarkCase,
) -> np.ndarray:
    """
    Vectorized `float64` linepack inventory `M(t) = kc * V_node * sum_i rho(P_i(t), T_i(t))` [kg]
    evaluated at `case.t_eval` (`P_traj` shape `(T_out, N)` or `(1, T_out, N)`).
    """
    P_2d = np.asarray(P_traj, dtype=np.float64)
    if P_2d.ndim == 3 and P_2d.shape[0] == 1:
        P_2d = P_2d[0]
    t_eval = case.t_eval
    T_in_t = np.interp(t_eval, case.schedule_t, case.T_in_sched)
    T_out_t = np.interp(t_eval, case.schedule_t, case.T_out_sched)
    T_2d = T_in_t[:, None] + (T_out_t - T_in_t)[:, None] * case.f_shape[None, :]
    rho_2d, _, _ = fused_bilinear_pvt_batch(
        P_2d,
        T_2d,
        case.P_min,
        case.dP,
        case.nP,
        case.T_min,
        case.dT,
        case.nT,
        case.rho_grid,
        case.drho_dp_grid,
        case.mu_grid,
        p_offset=0.0,
    )
    return float(case.kc_multiplier * case.V_node) * np.sum(rho_2d, axis=1)


def _select_single_scenario_gpu_specs(available_backends: Sequence[str]) -> List[Tuple[str, str, str]]:
    """
    Return `(label, backend, integrator)` specs for accelerator backends in Exp 2 & Exp 3.
    Prioritizes real GPU backends (`torch_cuda`, `torch_cuda_compiled`, `jax_gpu`),
    and includes CPU `torch_cpu`/`jax_cpu` when installed without CUDA.
    """
    specs: List[Tuple[str, str, str]] = []
    has_gpu = any(b in available_backends for b in ("torch_cuda", "jax_gpu"))
    if "torch_cuda" in available_backends:
        specs.append(("TorchCUDA_Eager_RK4", "torch_cuda", "rk4"))
    if "torch_cuda_compiled" in available_backends:
        specs.append(("TorchCUDA_Compiled_RK4", "torch_cuda_compiled", "rk4"))
        specs.append(("TorchCUDA_Compiled_RK45", "torch_cuda_compiled", "rk45"))
    elif "torch_cuda" in available_backends:
        specs.append(("TorchCUDA_Eager_RK45", "torch_cuda", "rk45"))

    if "jax_gpu" in available_backends:
        specs.append(("JaxGPU_XLAScan_RK4", "jax_gpu", "rk4"))
        specs.append(("JaxGPU_XLAScan_RK45", "jax_gpu", "rk45"))

    if not has_gpu:
        if "torch_cpu" in available_backends:
            specs.append(("TorchCPU_RK4", "torch_cpu", "rk4"))
        if "jax_cpu" in available_backends:
            specs.append(("JaxCPU_XLAScan_RK4", "jax_cpu", "rk4"))
    return specs


# ==============================================================================
# Experiment 1: Baseline Engine Cost Anatomy
# ==============================================================================


STAGE_OPTIMIZATION_NOTES: Dict[str, Tuple[str, str]] = {
    "steady_state_solve": (
        "Initialization (1x)",
        "Batched @njit steady-state march amortizes across B scenarios",
    ),
    "bc_interp1d_closures": (
        "High Margin (~100% eliminable)",
        "Eliminated by inline @njit / tensor linear schedule interpolation",
    ),
    "temperature_profile": (
        "Medium Margin (fusable)",
        "Fused into nodal/segment loops without temporary array allocation",
    ),
    "pvt_bilinear_lookups": (
        "High Margin (2x redundant + allocs)",
        "Single-pass fused (i_p, i_t, u, v) lookup cuts 4 table calls to 2 & removes duplicate rho_func",
    ),
    "haaland_friction": (
        "Medium Margin (fusable)",
        "Inlined scalar/SIMD Haaland inside momentum loop avoids intermediate Re/f buffers",
    ),
    "rhs_mass_momentum_assembly": (
        "High Margin (11 heap allocs/stage)",
        "Zero-allocation scratchpad / XLA scan eliminates np.concatenate & Python<->Numba crossings",
    ),
    "scipy_solve_ivp_overhead": (
        "High Margin (~100% eliminable)",
        "Eliminated by compiling entire RK4 / RK45 FSAL stepper inside @njit or XLA lax.scan",
    ),
    "postprocessing": (
        "High Margin (scalar NxT loop)",
        "Vectorized/batched density evaluation eliminates nested Python loop in compute_line_pack",
    ),
}


def run_exp1_cost_anatomy(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Experiment 1: Stage-level cost breakdown & optimization margin analysis."""
    case = build_benchmark_case(
        preset="abrupt_demand",
        n_nodes=int(cfg["exp1_n_nodes"]),
        t_end=float(cfg["exp1_t_end"]),
        dt_out=float(cfg["dt_out"]),
    )
    prof = profile_baseline_engine(case, repeats=int(cfg["exp1_repeats"]))

    rows: List[Dict[str, Any]] = []
    for st in prof["stages"]:
        cat, margin_note = STAGE_OPTIMIZATION_NOTES.get(
            st["stage"], ("Core Compute", "")
        )
        rows.append(
            {
                "stage": st["stage"],
                "label": st["label"],
                "calls": int(st["calls"]),
                "estimated_clean_ms": round(float(st["estimated_clean_ms"]), 4),
                "instrumented_ms": round(float(st["instrumented_ms"]), 4),
                "share_pct": round(float(st["share_pct"]), 3),
                "us_per_call": round(float(st["us_per_call"]), 4),
                "optimization_category": cat,
                "optimization_margin_note": margin_note,
            }
        )

    summary = {
        "case_name": prof["case_name"],
        "n_nodes": prof["n_nodes"],
        "t_end_s": prof["t_end_s"],
        "t_end_hours": prof["t_end_s"] / 3600.0,
        "repeats": prof["repeats"],
        "warmup_total_ms": prof["warmup_total_ms"],
        "baseline_total_ms": prof["baseline_total_ms"],
        "baseline_total_std_ms": prof["baseline_total_std_ms"],
        "baseline_ode_ms": prof["baseline_ode_ms"],
        "baseline_steady_state_ms": prof["baseline_steady_state_ms"],
        "baseline_postprocessing_ms": prof["baseline_postprocessing_ms"],
        "n_steps": prof["n_steps"],
        "n_rhs_evals": prof["n_rhs_evals"],
        "sim_hours_per_sec_total": prof["sim_hours_per_sec_total"],
        "sim_hours_per_sec_ode": prof["sim_hours_per_sec_ode"],
        "optimization_margins": prof["optimization_margins"],
        "stages": rows,
    }
    return summary, rows


# ==============================================================================
# Experiment 2: Grid Stiffness & Integrator Scaling
# ==============================================================================


def run_exp2_grid_scaling(
    cfg: Dict[str, Any],
    available_backends: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Experiment 2: Sweep spatial discretization `N` across explicit, implicit, and fused solvers."""
    grid_nodes: List[int] = list(cfg["exp2_grid_nodes"])
    t_end = float(cfg["exp2_t_end"])
    dt_out = float(cfg["dt_out"])
    fast_repeats = int(cfg["exp2_fast_repeats"])
    gpu_specs = _select_single_scenario_gpu_specs(available_backends)

    rows: List[Dict[str, Any]] = []

    for n_nodes in grid_nodes:
        case = build_benchmark_case(
            preset="abrupt_demand",
            n_nodes=n_nodes,
            t_end=t_end,
            dt_out=dt_out,
        )
        cfl_dt = compute_cfl_safe_dt(case)
        ref = _compute_reference_fast_for_fine_grid(case)

        # 1. Baseline explicit RK45 (reference denominator for speedup at this N)
        base_res = solve_scipy(
            case, method="RK45", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
        )
        baseline_wall_s = max(float(base_res["solve_wall_s"]), 1e-12)

        method_runners: List[Tuple[str, str, Callable[[], Dict[str, Any]], int]] = [
            (
                "Baseline_SciPy_RK45",
                "scipy_explicit",
                lambda c=case: base_res,
                1,
            ),
            (
                "SciPy_RK23",
                "scipy_explicit",
                lambda c=case: solve_scipy(
                    c, method="RK23", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_DOP853",
                "scipy_explicit",
                lambda c=case: solve_scipy(
                    c, method="DOP853", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_BDF_sparse",
                "scipy_implicit_sparse",
                lambda c=case: solve_scipy(
                    c, method="BDF", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_Radau_sparse",
                "scipy_implicit_sparse",
                lambda c=case: solve_scipy(
                    c, method="Radau", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_RK45_fastRHS",
                "scipy_fast_rhs",
                lambda c=case: solve_scipy(
                    c, method="RK45", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=True
                ),
                1,
            ),
            (
                "SciPy_BDF_fastRHS",
                "scipy_fast_rhs",
                lambda c=case: solve_scipy(
                    c, method="BDF", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=True
                ),
                1,
            ),
            (
                "SciPy_Radau_fastRHS",
                "scipy_fast_rhs",
                lambda c=case: solve_scipy(
                    c, method="Radau", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=True
                ),
                1,
            ),
            (
                "Numba_RK45_fused",
                "numba_fused",
                lambda c=case: solve_numba_rk45(
                    c, rtol=1e-4, atol=1e-6, max_step=14.0
                ),
                fast_repeats,
            ),
            (
                "Numba_RK4_fused",
                "numba_fused",
                lambda c=case: solve_numba_rk4(c, dt=None),
                fast_repeats,
            ),
            (
                "NumpyBatched_RK4_f64",
                "tensor_batched_cpu",
                lambda c=case: solve_batched(
                    c, backend="numpy_batched", integrator="rk4", dt=None, dtype="float64"
                ),
                1,
            ),
        ]

        for label, backend_name, integ_name in gpu_specs:
            method_runners.append(
                (
                    label,
                    "tensor_batched_gpu",
                    lambda c=case, b=backend_name, ig=integ_name: solve_batched(
                        c,
                        backend=b,
                        integrator=ig,
                        dt=None,
                        rtol=1e-4,
                        atol=1e-6,
                        max_step=14.0,
                        dtype="float64",
                    ),
                    fast_repeats if "cuda" in backend_name or "gpu" in backend_name else 1,
                )
            )

        if cfg["mode"] == "quick":
            method_runners = [
                mr
                for mr in method_runners
                if mr[0]
                in {
                    "Baseline_SciPy_RK45",
                    "SciPy_BDF_sparse",
                    "SciPy_Radau_fastRHS",
                    "Numba_RK45_fused",
                    "Numba_RK4_fused",
                    "NumpyBatched_RK4_f64",
                }
                or mr[1] == "tensor_batched_gpu"
            ]

        for method_name, family, runner, reps in method_runners:
            res = _run_repeated_solver(runner, repeats=reps)
            wall_s = max(float(res["solve_wall_s"]), 1e-12)
            warmup_s = float(
                res.get("compile_warmup_s", 0.0) or res.get("first_jit_compile_s", 0.0)
            )
            acc = compute_accuracy_metrics(res["P"], res["m"], ref["P"], ref["m"])
            rows.append(
                {
                    "n_nodes": int(n_nodes),
                    "dx_m": round(float(case.dx), 2),
                    "cfl_dt_s": round(float(cfl_dt), 4),
                    "t_end_s": float(t_end),
                    "method": method_name,
                    "family": family,
                    "solve_wall_ms": round(wall_s * 1e3, 4),
                    "compile_warmup_ms": round(warmup_s * 1e3, 4),
                    "n_steps": int(res["n_steps"]),
                    "n_rhs_evals": int(res["n_rhs_evals"]),
                    "sim_hours_per_sec": round((t_end / 3600.0) / wall_s, 3),
                    "speedup_vs_baseline": round(baseline_wall_s / wall_s, 3),
                    "max_pressure_err_Pa": round(acc["max_pressure_err_Pa"], 6),
                    "rmse_pressure_Pa": round(acc["rmse_pressure_Pa"], 6),
                    "max_pressure_err_mbar": round(acc["max_pressure_err_mbar"], 6),
                    "max_flow_err_kg_s": round(acc["max_flow_err_kg_s"], 6),
                    "rmse_flow_kg_s": round(acc["rmse_flow_kg_s"], 6),
                }
            )

    summary = {
        "grid_nodes": grid_nodes,
        "t_end_s": t_end,
        "t_end_hours": t_end / 3600.0,
        "preset": "abrupt_demand",
        "rows": rows,
    }
    return summary, rows


# ==============================================================================
# Experiment 3: Single-Scenario Method Comparison Across All 4 Presets
# ==============================================================================


def run_exp3_method_comparison(
    cfg: Dict[str, Any],
    available_backends: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Experiment 3: Latency, JIT warmup separation, and accuracy across all 4 presets."""
    n_nodes = int(cfg["exp3_n_nodes"])
    t_end = float(cfg["exp3_t_end"])
    dt_out = float(cfg["dt_out"])
    presets: List[str] = list(cfg["exp3_presets"])
    fast_repeats = int(cfg["exp3_fast_repeats"])
    gpu_specs = _select_single_scenario_gpu_specs(available_backends)

    rows: List[Dict[str, Any]] = []

    for preset in presets:
        case = build_benchmark_case(
            preset=preset,
            n_nodes=n_nodes,
            t_end=t_end,
            dt_out=dt_out,
        )
        ref = compute_reference_solution(case, rtol=1e-9, atol=1e-11)

        base_res = solve_scipy(
            case, method="RK45", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
        )
        baseline_wall_s = max(float(base_res["solve_wall_s"]), 1e-12)

        method_runners: List[Tuple[str, str, Callable[[], Dict[str, Any]], int]] = [
            ("Baseline_SciPy_RK45", "scipy_explicit", lambda c=case: base_res, 1),
            (
                "SciPy_RK23",
                "scipy_explicit",
                lambda c=case: solve_scipy(
                    c, method="RK23", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_DOP853",
                "scipy_explicit",
                lambda c=case: solve_scipy(
                    c, method="DOP853", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_BDF_sparse",
                "scipy_implicit_sparse",
                lambda c=case: solve_scipy(
                    c, method="BDF", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_Radau_sparse",
                "scipy_implicit_sparse",
                lambda c=case: solve_scipy(
                    c, method="Radau", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=False
                ),
                1,
            ),
            (
                "SciPy_RK45_fastRHS",
                "scipy_fast_rhs",
                lambda c=case: solve_scipy(
                    c, method="RK45", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=True
                ),
                1,
            ),
            (
                "SciPy_BDF_fastRHS",
                "scipy_fast_rhs",
                lambda c=case: solve_scipy(
                    c, method="BDF", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=True
                ),
                1,
            ),
            (
                "SciPy_Radau_fastRHS",
                "scipy_fast_rhs",
                lambda c=case: solve_scipy(
                    c, method="Radau", rtol=1e-4, atol=1e-6, max_step=60.0, use_fast_rhs=True
                ),
                1,
            ),
            (
                "Numba_RK45_fused",
                "numba_fused",
                lambda c=case: solve_numba_rk45(c, rtol=1e-4, atol=1e-6, max_step=14.0),
                fast_repeats,
            ),
            (
                "Numba_RK4_fused",
                "numba_fused",
                lambda c=case: solve_numba_rk4(c, dt=5.0),
                fast_repeats,
            ),
            (
                "NumpyBatched_RK4_f64",
                "tensor_batched_cpu",
                lambda c=case: solve_batched(
                    c, backend="numpy_batched", integrator="rk4", dt=5.0, dtype="float64"
                ),
                1,
            ),
            (
                "NumpyBatched_RK45_f64",
                "tensor_batched_cpu",
                lambda c=case: solve_batched(
                    c,
                    backend="numpy_batched",
                    integrator="rk45",
                    rtol=1e-4,
                    atol=1e-6,
                    max_step=14.0,
                    dtype="float64",
                ),
                1,
            ),
            (
                "NumpyBatched_RK4_f32_gauge",
                "tensor_batched_cpu",
                lambda c=case: solve_batched(
                    c,
                    backend="numpy_batched",
                    integrator="rk4",
                    dt=5.0,
                    dtype="float32",
                    use_gauge_state=True,
                ),
                1,
            ),
        ]

        for label, backend_name, integ_name in gpu_specs:
            method_runners.append(
                (
                    label,
                    "tensor_batched_gpu",
                    lambda c=case, b=backend_name, ig=integ_name: solve_batched(
                        c,
                        backend=b,
                        integrator=ig,
                        dt=5.0,
                        rtol=1e-4,
                        atol=1e-6,
                        max_step=14.0,
                        dtype="float64",
                    ),
                    fast_repeats if "cuda" in backend_name or "gpu" in backend_name else 1,
                )
            )

        if cfg["mode"] == "quick":
            method_runners = [
                mr
                for mr in method_runners
                if mr[0]
                in {
                    "Baseline_SciPy_RK45",
                    "SciPy_BDF_sparse",
                    "SciPy_Radau_fastRHS",
                    "Numba_RK45_fused",
                    "Numba_RK4_fused",
                    "NumpyBatched_RK4_f64",
                }
                or mr[1] == "tensor_batched_gpu"
            ]

        for method_name, family, runner, reps in method_runners:
            res = _run_repeated_solver(runner, repeats=reps)
            wall_s = max(float(res["solve_wall_s"]), 1e-12)
            warmup_s = float(res.get("compile_warmup_s", 0.0))
            first_jit_s = float(res.get("first_jit_compile_s", warmup_s))
            acc = compute_accuracy_metrics(res["P"], res["m"], ref["P"], ref["m"])
            rows.append(
                {
                    "preset": preset,
                    "n_nodes": n_nodes,
                    "t_end_s": t_end,
                    "method": method_name,
                    "family": family,
                    "solve_wall_ms": round(wall_s * 1e3, 4),
                    "compile_warmup_ms": round(warmup_s * 1e3, 4),
                    "first_jit_compile_ms": round(first_jit_s * 1e3, 4),
                    "n_steps": int(res["n_steps"]),
                    "n_rhs_evals": int(res["n_rhs_evals"]),
                    "sim_hours_per_sec": round((t_end / 3600.0) / wall_s, 3),
                    "speedup_vs_baseline": round(baseline_wall_s / wall_s, 3),
                    "max_pressure_err_Pa": round(acc["max_pressure_err_Pa"], 6),
                    "rmse_pressure_Pa": round(acc["rmse_pressure_Pa"], 6),
                    "max_pressure_err_mbar": round(acc["max_pressure_err_mbar"], 6),
                    "max_flow_err_kg_s": round(acc["max_flow_err_kg_s"], 6),
                    "rmse_flow_kg_s": round(acc["rmse_flow_kg_s"], 6),
                }
            )

    # Aggregate across presets per method
    methods_order: List[str] = []
    for r in rows:
        if r["method"] not in methods_order:
            methods_order.append(r["method"])

    aggregated: List[Dict[str, Any]] = []
    for m_name in methods_order:
        sub = [r for r in rows if r["method"] == m_name]
        aggregated.append(
            {
                "method": m_name,
                "family": sub[0]["family"],
                "mean_solve_wall_ms": round(
                    float(np.mean([r["solve_wall_ms"] for r in sub])), 4
                ),
                "max_first_jit_compile_ms": round(
                    float(np.max([r["first_jit_compile_ms"] for r in sub])), 4
                ),
                "mean_sim_hours_per_sec": round(
                    float(np.mean([r["sim_hours_per_sec"] for r in sub])), 3
                ),
                "mean_speedup_vs_baseline": round(
                    float(np.mean([r["speedup_vs_baseline"] for r in sub])), 3
                ),
                "worst_max_pressure_err_Pa": round(
                    float(np.max([r["max_pressure_err_Pa"] for r in sub])), 6
                ),
                "mean_rmse_pressure_Pa": round(
                    float(np.mean([r["rmse_pressure_Pa"] for r in sub])), 6
                ),
                "worst_max_flow_err_kg_s": round(
                    float(np.max([r["max_flow_err_kg_s"] for r in sub])), 6
                ),
            }
        )

    summary = {
        "n_nodes": n_nodes,
        "t_end_s": t_end,
        "t_end_hours": t_end / 3600.0,
        "presets": presets,
        "aggregated_by_method": aggregated,
        "rows": rows,
    }
    return summary, rows


# ==============================================================================
# Experiment 4: Batch Throughput & Vectorization Scaling
# ==============================================================================


def run_exp4_batch_scaling(
    cfg: Dict[str, Any],
    available_backends: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Experiment 4: Batch scaling across multi-core Numba `prange`, SIMD NumPy, PyTorch CUDA, and JAX XLA."""
    batch_sizes: List[int] = list(cfg["exp4_batch_sizes"])
    n_nodes = int(cfg["exp4_n_nodes"])
    t_end = float(cfg["exp4_t_end"])
    dt_out = float(cfg["dt_out"])
    seq_max_b = int(cfg["exp4_seq_measure_max_b"])
    np_rk4_max_b = int(cfg["exp4_numpy_rk4_max_b"])
    np_rk45_max_b = int(cfg["exp4_numpy_rk45_max_b"])

    rows: List[Dict[str, Any]] = []
    seq_per_scenario_s: Optional[float] = None
    np_rk4_f64_per_scen_s: Optional[float] = None
    np_rk4_f32g_per_scen_s: Optional[float] = None
    np_rk45_f64_per_scen_s: Optional[float] = None

    for B in batch_sizes:
        batch = build_benchmark_batch(
            batch_size=B,
            n_nodes=n_nodes,
            t_end=t_end,
            dt_out=dt_out,
            seed=42,
        )
        case0 = extract_case_from_batch(batch, 0)
        ref0 = compute_reference_solution(case0, rtol=1e-9, atol=1e-11)

        # 1. Sequential Baseline CPU (`solve_scipy` RK45, measured at small B, extrapolated at large B)
        if B <= seq_max_b or seq_per_scenario_s is None:
            t0 = time.perf_counter()
            last_res = None
            for b_idx in range(B):
                cb = extract_case_from_batch(batch, b_idx)
                last_res = solve_scipy(
                    cb, method="RK45", rtol=1e-4, atol=1e-6, max_step=14.0, use_fast_rhs=False
                )
                if b_idx == 0:
                    first_res0 = last_res
            seq_wall_s = time.perf_counter() - t0
            seq_per_scenario_s = seq_wall_s / float(B)
            seq_extrapolated = False
            acc_seq0 = compute_accuracy_metrics(
                first_res0["P"], first_res0["m"], ref0["P"], ref0["m"]
            )
            seq_err0_pa = acc_seq0["max_pressure_err_Pa"]
        else:
            seq_wall_s = float(B) * float(seq_per_scenario_s)
            seq_extrapolated = True
            seq_err0_pa = rows[0]["item0_max_pressure_err_Pa"]

        seq_wall_safe = max(seq_wall_s, 1e-12)
        rows.append(
            {
                "batch_size": B,
                "n_nodes": n_nodes,
                "t_end_s": t_end,
                "method": "Sequential_Baseline_RK45",
                "backend": "scipy_sequential",
                "integrator": "rk45",
                "dtype": "float64",
                "use_gauge_state": False,
                "extrapolated": seq_extrapolated,
                "compile_warmup_ms": 0.0,
                "solve_wall_s": round(seq_wall_s, 5),
                "scenarios_per_sec": round(float(B) / seq_wall_safe, 4),
                "sim_hours_per_sec": round(
                    float(B) * (t_end / 3600.0) / seq_wall_safe, 4
                ),
                "speedup_vs_seq_baseline": 1.0,
                "item0_max_pressure_err_Pa": round(float(seq_err0_pa), 6),
            }
        )

        # 2. Multi-core Numba `prange` RK45 & RK4
        for m_label, fn_batch, integ_tag in (
            (
                "Numba_prange_RK45",
                lambda bd=batch: solve_numba_batch_rk45_prange(
                    bd, rtol=1e-4, atol=1e-6, max_step=14.0
                ),
                "rk45",
            ),
            (
                "Numba_prange_RK4",
                lambda bd=batch: solve_numba_batch_prange(bd, dt=5.0),
                "rk4",
            ),
        ):
            res_nb = _run_repeated_solver(
                fn_batch, repeats=3 if B <= 64 and cfg["mode"] != "quick" else 1
            )
            wall_s = max(float(res_nb["solve_wall_s"]), 1e-12)
            acc0 = compute_accuracy_metrics(
                res_nb["P"][0], res_nb["m"][0], ref0["P"], ref0["m"]
            )
            rows.append(
                {
                    "batch_size": B,
                    "n_nodes": n_nodes,
                    "t_end_s": t_end,
                    "method": m_label,
                    "backend": "numba_prange",
                    "integrator": integ_tag,
                    "dtype": "float64",
                    "use_gauge_state": False,
                    "extrapolated": False,
                    "compile_warmup_ms": round(
                        float(res_nb.get("first_jit_compile_s", 0.0)) * 1e3, 4
                    ),
                    "solve_wall_s": round(wall_s, 5),
                    "scenarios_per_sec": round(float(B) / wall_s, 4),
                    "sim_hours_per_sec": round(
                        float(B) * (t_end / 3600.0) / wall_s, 4
                    ),
                    "speedup_vs_seq_baseline": round(seq_wall_safe / wall_s, 3),
                    "item0_max_pressure_err_Pa": round(acc0["max_pressure_err_Pa"], 6),
                }
            )

        # 3. Vectorized `(B, N)` NumpyBatchedSolver (`rk4` float64, `rk4` float32+gauge, `rk45` float64)
        np_configs = [
            ("NumpyBatched_RK4_f64", "rk4", "float64", False, np_rk4_max_b),
            ("NumpyBatched_RK4_f32_gauge", "rk4", "float32", True, np_rk4_max_b),
            ("NumpyBatched_RK45_f64", "rk45", "float64", False, np_rk45_max_b),
        ]
        for m_label, ig, dt_str, gauge_flag, max_b_meas in np_configs:
            if B <= max_b_meas:
                res_np = solve_batched(
                    batch,
                    backend="numpy_batched",
                    integrator=ig,
                    dt=5.0,
                    rtol=1e-4,
                    atol=1e-6,
                    max_step=14.0,
                    dtype=dt_str,
                    use_gauge_state=gauge_flag,
                )
                wall_s = max(float(res_np["solve_wall_s"]), 1e-12)
                warmup_ms = float(res_np["compile_warmup_s"]) * 1e3
                acc0 = compute_accuracy_metrics(
                    res_np["P"][0], res_np["m"][0], ref0["P"], ref0["m"]
                )
                err0_pa = acc0["max_pressure_err_Pa"]
                extrap = False
                if m_label == "NumpyBatched_RK4_f64":
                    np_rk4_f64_per_scen_s = wall_s / float(B)
                elif m_label == "NumpyBatched_RK4_f32_gauge":
                    np_rk4_f32g_per_scen_s = wall_s / float(B)
                else:
                    np_rk45_f64_per_scen_s = wall_s / float(B)
            else:
                rate = (
                    np_rk4_f64_per_scen_s
                    if m_label == "NumpyBatched_RK4_f64"
                    else np_rk4_f32g_per_scen_s
                    if m_label == "NumpyBatched_RK4_f32_gauge"
                    else np_rk45_f64_per_scen_s
                )
                wall_s = max(float(B) * float(rate or 0.1), 1e-12)
                warmup_ms = 0.0
                err0_pa = next(
                    (
                        r["item0_max_pressure_err_Pa"]
                        for r in reversed(rows)
                        if r["method"] == m_label
                    ),
                    0.0,
                )
                extrap = True

            rows.append(
                {
                    "batch_size": B,
                    "n_nodes": n_nodes,
                    "t_end_s": t_end,
                    "method": m_label,
                    "backend": "numpy_batched",
                    "integrator": ig,
                    "dtype": dt_str,
                    "use_gauge_state": gauge_flag,
                    "extrapolated": extrap,
                    "compile_warmup_ms": round(warmup_ms, 4),
                    "solve_wall_s": round(wall_s, 5),
                    "scenarios_per_sec": round(float(B) / wall_s, 4),
                    "sim_hours_per_sec": round(
                        float(B) * (t_end / 3600.0) / wall_s, 4
                    ),
                    "speedup_vs_seq_baseline": round(seq_wall_safe / wall_s, 3),
                    "item0_max_pressure_err_Pa": round(float(err0_pa), 6),
                }
            )

        # 4. GPU / XLA Tensor Backends (executed automatically on Google Colab / CUDA hosts)
        gpu_batch_configs: List[Tuple[str, str, str, str, bool]] = []
        if "torch_cuda" in available_backends:
            gpu_batch_configs.append(
                ("TorchCUDA_Eager_RK4_f64", "torch_cuda", "rk4", "float64", False)
            )
        if "torch_cuda_compiled" in available_backends:
            gpu_batch_configs.extend(
                [
                    (
                        "TorchCUDA_Compiled_RK4_f64",
                        "torch_cuda_compiled",
                        "rk4",
                        "float64",
                        False,
                    ),
                    (
                        "TorchCUDA_Compiled_RK4_f32_gauge",
                        "torch_cuda_compiled",
                        "rk4",
                        "float32",
                        True,
                    ),
                    (
                        "TorchCUDA_Compiled_RK45_f64",
                        "torch_cuda_compiled",
                        "rk45",
                        "float64",
                        False,
                    ),
                ]
            )
        elif "torch_cuda" in available_backends:
            gpu_batch_configs.extend(
                [
                    (
                        "TorchCUDA_Eager_RK4_f32_gauge",
                        "torch_cuda",
                        "rk4",
                        "float32",
                        True,
                    ),
                    (
                        "TorchCUDA_Eager_RK45_f64",
                        "torch_cuda",
                        "rk45",
                        "float64",
                        False,
                    ),
                ]
            )

        if "jax_gpu" in available_backends:
            gpu_batch_configs.extend(
                [
                    ("JaxGPU_XLAScan_RK4_f64", "jax_gpu", "rk4", "float64", False),
                    (
                        "JaxGPU_XLAScan_RK4_f32_gauge",
                        "jax_gpu",
                        "rk4",
                        "float32",
                        True,
                    ),
                    ("JaxGPU_XLAScan_RK45_f64", "jax_gpu", "rk45", "float64", False),
                ]
            )

        # Optional CPU torch/jax if installed without GPU and B <= 256
        if not gpu_batch_configs and B <= 256:
            if "torch_cpu" in available_backends:
                gpu_batch_configs.append(
                    ("TorchCPU_RK4_f64", "torch_cpu", "rk4", "float64", False)
                )
            if "jax_cpu" in available_backends:
                gpu_batch_configs.append(
                    ("JaxCPU_XLAScan_RK4_f64", "jax_cpu", "rk4", "float64", False)
                )

        for m_label, b_name, ig, dt_str, gauge_flag in gpu_batch_configs:
            res_g = solve_batched(
                batch,
                backend=b_name,
                integrator=ig,
                dt=5.0,
                rtol=1e-4,
                atol=1e-6,
                max_step=14.0,
                dtype=dt_str,
                use_gauge_state=gauge_flag,
            )
            wall_s = max(float(res_g["solve_wall_s"]), 1e-12)
            acc0 = compute_accuracy_metrics(
                res_g["P"][0], res_g["m"][0], ref0["P"], ref0["m"]
            )
            rows.append(
                {
                    "batch_size": B,
                    "n_nodes": n_nodes,
                    "t_end_s": t_end,
                    "method": m_label,
                    "backend": b_name,
                    "integrator": ig,
                    "dtype": dt_str,
                    "use_gauge_state": gauge_flag,
                    "extrapolated": False,
                    "compile_warmup_ms": round(
                        float(res_g["compile_warmup_s"]) * 1e3, 4
                    ),
                    "solve_wall_s": round(wall_s, 5),
                    "scenarios_per_sec": round(float(B) / wall_s, 4),
                    "sim_hours_per_sec": round(
                        float(B) * (t_end / 3600.0) / wall_s, 4
                    ),
                    "speedup_vs_seq_baseline": round(seq_wall_safe / wall_s, 3),
                    "item0_max_pressure_err_Pa": round(acc0["max_pressure_err_Pa"], 6),
                }
            )

    peak_row = max(rows, key=lambda r: r["sim_hours_per_sec"])
    summary = {
        "batch_sizes": batch_sizes,
        "n_nodes": n_nodes,
        "t_end_s": t_end,
        "t_end_hours": t_end / 3600.0,
        "sequential_baseline_per_scenario_s": seq_per_scenario_s,
        "peak_throughput": peak_row,
        "rows": rows,
    }
    return summary, rows


# ==============================================================================
# Experiment 5: IEEE-754 Float64 vs Raw Float32 vs Gauge-Conditioned Float32
# ==============================================================================


def run_exp5_precision_conditioning(
    cfg: Dict[str, Any],
    available_backends: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Experiment 5: Quantify pressure error (Pa / mbar), pure rounding error vs `float64`,
    flow drift (kg/s), and linepack inventory drift (kg) at 70 bar operating pressure.
    """
    n_nodes = int(cfg["exp5_n_nodes"])
    t_end = float(cfg["exp5_t_end"])
    dt_out = float(cfg["dt_out"])
    presets: List[str] = list(cfg["exp5_presets"])
    batch_b = int(cfg["exp5_batch_size"])
    batch_t_end = float(cfg["exp5_batch_t_end"])

    # Determine tensor backends to test in Exp 5
    precision_backends = ["numpy_batched"]
    if "torch_cuda_compiled" in available_backends:
        precision_backends.append("torch_cuda_compiled")
    elif "torch_cuda" in available_backends:
        precision_backends.append("torch_cuda")
    if "jax_gpu" in available_backends:
        precision_backends.append("jax_gpu")

    # Exact IEEE-754 ULP spacing diagnostics around 70.05 barg (7.106e6 Pa) and 64.77 barg (6.578e6 Pa)
    p_in_nom = 7106325.0
    p_out_nom = 6578325.0
    ulp_diagnostics = {
        "p_ref_gauge_Pa": float(P_REF_GAUGE_PA),
        "float64_ulp_at_71bar_Pa": float(np.spacing(np.float64(p_in_nom))),
        "raw_float32_ulp_at_71bar_Pa": float(np.spacing(np.float32(p_in_nom))),
        "raw_float32_ulp_at_66bar_Pa": float(np.spacing(np.float32(p_out_nom))),
        "gauge_float32_ulp_at_71bar_Pa": float(
            np.spacing(np.float32(p_in_nom - P_REF_GAUGE_PA))
        ),
        "gauge_float32_ulp_at_66bar_Pa": float(
            np.spacing(np.float32(p_out_nom - P_REF_GAUGE_PA))
        ),
        "ulp_improvement_inlet_x": float(
            np.spacing(np.float32(p_in_nom))
            / np.spacing(np.float32(p_in_nom - P_REF_GAUGE_PA))
        ),
        "ulp_improvement_outlet_x": float(
            np.spacing(np.float32(p_out_nom))
            / np.spacing(np.float32(p_out_nom - P_REF_GAUGE_PA))
        ),
    }

    rows: List[Dict[str, Any]] = []
    precision_modes = [
        ("float64", "float64", False),
        ("float32_raw", "float32", False),
        ("float32_gauge", "float32", True),
    ]

    for preset in presets:
        case = build_benchmark_case(
            preset=preset, n_nodes=n_nodes, t_end=t_end, dt_out=dt_out
        )
        ref = compute_reference_solution(case, rtol=1e-9, atol=1e-11)
        pack_ref = _compute_linepack_series_kg(ref["P"], case)
        pack_ref_span = max(float(np.ptp(pack_ref)), 1.0)

        integrators_e5 = ("rk4",) if cfg["mode"] == "quick" else ("rk4", "rk45")
        for backend_name in precision_backends:
            for integ in integrators_e5:
                # First run float64 on this exact (backend, integrator) to isolate pure precision error
                f64_res = solve_batched(
                    case,
                    backend=backend_name,
                    integrator=integ,
                    dt=5.0,
                    rtol=1e-4,
                    atol=1e-6,
                    max_step=14.0,
                    dtype="float64",
                    use_gauge_state=False,
                    p_ref=P_REF_GAUGE_PA,
                )
                pack_f64 = _compute_linepack_series_kg(f64_res["P"], case)

                raw_f32_vs_f64_max_pa: Optional[float] = None
                for prec_label, dt_str, gauge_flag in precision_modes:
                    res = (
                        f64_res
                        if prec_label == "float64"
                        else solve_batched(
                            case,
                            backend=backend_name,
                            integrator=integ,
                            dt=5.0,
                            rtol=1e-4,
                            atol=1e-6,
                            max_step=14.0,
                            dtype=dt_str,
                            use_gauge_state=gauge_flag,
                            p_ref=P_REF_GAUGE_PA,
                        )
                    )
                    acc_ref = compute_accuracy_metrics(
                        res["P"], res["m"], ref["P"], ref["m"]
                    )
                    acc_f64 = compute_accuracy_metrics(
                        res["P"], res["m"], f64_res["P"][0], f64_res["m"][0]
                    )
                    pack_cur = (
                        pack_f64
                        if prec_label == "float64"
                        else _compute_linepack_series_kg(res["P"], case)
                    )
                    lp_diff_vs_ref = pack_cur - pack_ref
                    lp_diff_vs_f64 = pack_cur - pack_f64
                    m_cur_final = np.asarray(res["m"][0, -1, :], dtype=np.float64)
                    m_f64_final = np.asarray(f64_res["m"][0, -1, :], dtype=np.float64)
                    term_flow_drift = float(np.max(np.abs(m_cur_final - m_f64_final)))

                    if prec_label == "float32_raw":
                        raw_f32_vs_f64_max_pa = max(acc_f64["max_pressure_err_Pa"], 1e-12)
                        reduction_x = 1.0
                    elif prec_label == "float32_gauge" and raw_f32_vs_f64_max_pa is not None:
                        reduction_x = raw_f32_vs_f64_max_pa / max(
                            acc_f64["max_pressure_err_Pa"], 1e-12
                        )
                    else:
                        reduction_x = 0.0

                    rows.append(
                        {
                            "preset": preset,
                            "backend": backend_name,
                            "integrator": integ,
                            "precision_mode": prec_label,
                            "dtype": dt_str,
                            "use_gauge_state": gauge_flag,
                            "p_ref_Pa": P_REF_GAUGE_PA if gauge_flag else 0.0,
                            "solve_wall_ms": round(float(res["solve_wall_s"]) * 1e3, 4),
                            "n_steps": int(res["n_steps"]),
                            "max_pressure_err_Pa": round(
                                acc_ref["max_pressure_err_Pa"], 6
                            ),
                            "rmse_pressure_Pa": round(acc_ref["rmse_pressure_Pa"], 6),
                            "max_pressure_err_mbar": round(
                                acc_ref["max_pressure_err_mbar"], 6
                            ),
                            "max_precision_err_vs_f64_Pa": round(
                                acc_f64["max_pressure_err_Pa"], 6
                            ),
                            "rmse_precision_err_vs_f64_Pa": round(
                                acc_f64["rmse_pressure_Pa"], 6
                            ),
                            "max_flow_err_kg_s": round(acc_ref["max_flow_err_kg_s"], 6),
                            "terminal_flow_drift_vs_f64_kg_s": round(term_flow_drift, 6),
                            "linepack_max_err_vs_ref_kg": round(
                                float(np.max(np.abs(lp_diff_vs_ref))), 4
                            ),
                            "linepack_final_drift_vs_f64_kg": round(
                                float(lp_diff_vs_f64[-1]), 4
                            ),
                            "linepack_drift_vs_f64_pct": round(
                                100.0 * abs(float(lp_diff_vs_f64[-1])) / pack_ref_span, 6
                            ),
                            "gauge_precision_err_reduction_x": round(
                                float(reduction_x), 2
                            ),
                        }
                    )

    # Batch precision/throughput comparison across `batch_b` diverse scenarios
    batch = build_benchmark_batch(
        batch_size=batch_b,
        n_nodes=n_nodes,
        t_end=batch_t_end,
        dt_out=dt_out,
        seed=123,
    )
    batch_throughput_comparison: List[Dict[str, Any]] = []
    for backend_name in precision_backends:
        res_b_f64 = solve_batched(
            batch,
            backend=backend_name,
            integrator="rk4",
            dt=5.0,
            dtype="float64",
            use_gauge_state=False,
        )
        f64_wall = max(float(res_b_f64["solve_wall_s"]), 1e-12)
        for prec_label, dt_str, gauge_flag in precision_modes:
            res_b = (
                res_b_f64
                if prec_label == "float64"
                else solve_batched(
                    batch,
                    backend=backend_name,
                    integrator="rk4",
                    dt=5.0,
                    dtype=dt_str,
                    use_gauge_state=gauge_flag,
                    p_ref=P_REF_GAUGE_PA,
                )
            )
            dP_all = np.abs(res_b["P"] - res_b_f64["P"])
            dm_all = np.abs(res_b["m"] - res_b_f64["m"])
            w_s = max(float(res_b["solve_wall_s"]), 1e-12)
            batch_throughput_comparison.append(
                {
                    "backend": backend_name,
                    "batch_size": batch_b,
                    "precision_mode": prec_label,
                    "solve_wall_s": round(w_s, 5),
                    "scenarios_per_sec": round(float(batch_b) / w_s, 4),
                    "sim_hours_per_sec": round(
                        float(batch_b) * (batch_t_end / 3600.0) / w_s, 4
                    ),
                    "speedup_vs_f64": round(f64_wall / w_s, 3),
                    "batch_max_p_err_vs_f64_Pa": round(float(np.max(dP_all)), 6),
                    "batch_rmse_p_err_vs_f64_Pa": round(
                        float(np.sqrt(np.mean(dP_all * dP_all))), 6
                    ),
                    "batch_max_flow_err_vs_f64_kg_s": round(float(np.max(dm_all)), 6),
                }
            )

    summary = {
        "n_nodes": n_nodes,
        "t_end_s": t_end,
        "t_end_hours": t_end / 3600.0,
        "presets": presets,
        "ulp_diagnostics": ulp_diagnostics,
        "batch_precision_throughput": batch_throughput_comparison,
        "rows": rows,
    }
    return summary, rows


# ==============================================================================
# Publication-Grade Matplotlib Charts (`--plot`)
# ==============================================================================


def generate_benchmark_plots(
    summary: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, str]:
    """
    Render 4 publication-grade PNG charts into `output_dir`:
      1. `cost_breakdown.png`
      2. `grid_scaling.png`
      3. `method_accuracy_speed.png`
      4. `batch_throughput_scaling.png`
    Always closes all figures (`plt.close('all')`) to avoid memory leaks in headless/Colab runs.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.close("all")

    dpi = 100 if summary.get("mode") == "quick" else 180
    palette = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
        "#bcbd22",
        "#7f7f7f",
    ]
    saved_paths: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. `cost_breakdown.png` — Exp 1 Baseline Stage Cost Anatomy
    # ------------------------------------------------------------------
    exp1 = summary["experiment_1_cost_anatomy"]
    stages = sorted(exp1["stages"], key=lambda s: s["share_pct"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    labels = [s["stage"] for s in stages]
    shares = [s["share_pct"] for s in stages]
    ms_vals = [s["estimated_clean_ms"] for s in stages]
    colors = [
        "#d62728" if "High" in s["optimization_category"] else "#1f77b4"
        for s in stages
    ]

    bars = ax1.barh(labels, ms_vals, color=colors, edgecolor="black", alpha=0.88)
    ax1.set_xlabel("Estimated Clean Wall Time [ms]")
    ax1.set_title(
        f"Baseline Engine Cost Breakdown (N={exp1['n_nodes']}, {exp1['t_end_hours']:.1f}h)"
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    max_ms = max(ms_vals) if ms_vals else 1.0
    ax1.set_xlim(0.0, max_ms * 1.28)
    for bar, sh, ms_v in zip(bars, shares, ms_vals):
        ax1.text(
            bar.get_width() + max_ms * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{ms_v:.1f} ms ({sh:.1f}%)",
            va="center",
            fontsize=8.5,
        )

    margins = exp1["optimization_margins"]
    rec_pct = margins["estimated_recoverable_share_pct"]
    core_pct = max(0.0, 100.0 - rec_pct)
    ax2.bar(
        ["Baseline Total\n(100%)", "Recoverable Overhead\n(Python/Alloc/Dup PVT)", "Irreducible Physics\n(Fused Kernel Floor)"],
        [100.0, rec_pct, core_pct],
        color=["#7f7f7f", "#d62728", "#2ca02c"],
        edgecolor="black",
        width=0.55,
    )
    ax2.set_ylabel("Share of Baseline Runtime [%]")
    ax2.set_ylim(0.0, 115.0)
    ax2.set_title(
        f"Single-Core Optimization Margin (~{margins['theoretical_single_core_speedup_x']:.1f}x Ceiling)"
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for idx_b, val_b in enumerate([100.0, rec_pct, core_pct]):
        ax2.text(idx_b, val_b + 2.5, f"{val_b:.1f}%", ha="center", fontweight="bold")

    fig.tight_layout()
    p1 = output_dir / "cost_breakdown.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved_paths["cost_breakdown"] = str(p1)

    # ------------------------------------------------------------------
    # 2. `grid_scaling.png` — Exp 2 Grid Stiffness & Integrator Scaling
    # ------------------------------------------------------------------
    exp2_rows = summary["experiment_2_grid_scaling"]["rows"]
    methods_e2: List[str] = []
    for r in exp2_rows:
        if r["method"] not in methods_e2:
            methods_e2.append(r["method"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    for idx_m, m_name in enumerate(methods_e2):
        sub = sorted(
            [r for r in exp2_rows if r["method"] == m_name], key=lambda x: x["n_nodes"]
        )
        ns = [r["n_nodes"] for r in sub]
        ts = [r["solve_wall_ms"] for r in sub]
        fevs = [r["n_rhs_evals"] for r in sub]
        col = palette[idx_m % len(palette)]
        ls = "--" if "fastRHS" in m_name else "-"
        ax1.plot(ns, ts, marker="o", linestyle=ls, color=col, linewidth=1.8, label=m_name)
        ax2.plot(ns, fevs, marker="s", linestyle=ls, color=col, linewidth=1.8, label=m_name)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Spatial Grid Nodes N")
    ax1.set_ylabel("Warm Solve Wall Time [ms] (log)")
    ax1.set_title("Wall-Clock Scaling vs Spatial Resolution N")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.5, loc="best")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Spatial Grid Nodes N")
    ax2.set_ylabel("RHS Function Evaluations (log)")
    ax2.set_title("Acoustic CFL Stiffness: Explicit vs Implicit RHS Calls")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)

    fig.tight_layout()
    p2 = output_dir / "grid_scaling.png"
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    saved_paths["grid_scaling"] = str(p2)

    # ------------------------------------------------------------------
    # 3. `method_accuracy_speed.png` — Exp 3 Pareto Speed vs Accuracy + JIT Warmup
    # ------------------------------------------------------------------
    agg3 = summary["experiment_3_method_comparison"]["aggregated_by_method"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)

    for idx_m, item in enumerate(agg3):
        spd = max(item["mean_sim_hours_per_sec"], 1e-6)
        err = max(item["worst_max_pressure_err_Pa"], 1e-6)
        col = palette[idx_m % len(palette)]
        ax1.scatter(spd, err, s=85, color=col, edgecolors="black", zorder=3)
        ax1.annotate(
            item["method"],
            (spd, err),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Throughput [Simulated Pipeline-Hours / Wall-Sec] (higher is faster)")
    ax1.set_ylabel("Worst-Case Max Pressure Error vs DOP853 [Pa] (lower is better)")
    ax1.set_title("Single-Scenario Pareto Frontier: Speed vs Pressure Accuracy")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)

    m_labels = [it["method"] for it in agg3]
    warm_ms = [it["mean_solve_wall_ms"] for it in agg3]
    jit_ms = [it["max_first_jit_compile_ms"] for it in agg3]
    y_pos = np.arange(len(m_labels))
    ax2.barh(y_pos - 0.18, warm_ms, height=0.35, label="Warm Solve [ms]", color="#2ca02c")
    ax2.barh(
        y_pos + 0.18,
        [max(v, 0.05) for v in jit_ms],
        height=0.35,
        label="Cold JIT/Compile Warmup [ms]",
        color="#ff7f0e",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m_labels, fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xlabel("Latency [ms] (log scale)")
    ax2.set_title("Warm Execution Latency vs One-Time JIT Compilation")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    p3 = output_dir / "method_accuracy_speed.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved_paths["method_accuracy_speed"] = str(p3)

    # ------------------------------------------------------------------
    # 4. `batch_throughput_scaling.png` — Exp 4 Batch Scaling + Exp 5 FP32 Gauge Conditioning
    # ------------------------------------------------------------------
    exp4_rows = summary["experiment_4_batch_scaling"]["rows"]
    methods_e4: List[str] = []
    for r in exp4_rows:
        if r["method"] not in methods_e4:
            methods_e4.append(r["method"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)
    for idx_m, m_name in enumerate(methods_e4):
        sub = sorted(
            [r for r in exp4_rows if r["method"] == m_name],
            key=lambda x: x["batch_size"],
        )
        bs = [r["batch_size"] for r in sub]
        sim_hps = [r["sim_hours_per_sec"] for r in sub]
        col = palette[idx_m % len(palette)]
        ls = ":" if any(r["extrapolated"] for r in sub) and "Sequential" in m_name else "-"
        ax1.plot(bs, sim_hps, marker="o", linestyle=ls, linewidth=2.0, color=col, label=m_name)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Batch Size B (Concurrent Scenarios)")
    ax1.set_ylabel("Throughput [Simulated Pipeline-Hours / Sec]")
    ax1.set_title("Batch Throughput Scaling Across CPU & GPU Backends")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.5, loc="best")

    # Right panel: Exp 5 Raw Float32 vs Gauge-Conditioned Float32 Pressure Error
    exp5_rows = [
        r
        for r in summary["experiment_5_precision_conditioning"]["rows"]
        if r["integrator"] == "rk4" and r["backend"] == "numpy_batched"
    ]
    presets_e5: List[str] = []
    for r in exp5_rows:
        if r["preset"] not in presets_e5:
            presets_e5.append(r["preset"])

    x_idx = np.arange(len(presets_e5))
    w = 0.26
    for offset_idx, (p_mode, bar_label, col) in enumerate(
        [
            ("float32_raw", "Raw float32 (P_abs)", "#d62728"),
            ("float32_gauge", "Gauge float32 (P - 6.5 MPa)", "#2ca02c"),
            ("float64", "IEEE float64 (vs DOP853)", "#1f77b4"),
        ]
    ):
        vals = []
        for pr in presets_e5:
            match = next(
                (
                    r
                    for r in exp5_rows
                    if r["preset"] == pr and r["precision_mode"] == p_mode
                ),
                None,
            )
            vals.append(max(match["max_pressure_err_Pa"] if match else 1e-4, 1e-4))
        ax2.bar(
            x_idx + (offset_idx - 1) * w,
            vals,
            width=w,
            color=col,
            edgecolor="black",
            label=bar_label,
        )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(presets_e5, rotation=15, fontsize=8.5)
    ax2.set_yscale("log")
    ax2.set_ylabel("Max Pressure Error vs DOP853 [Pa] (log)")
    ax2.set_title("Exp 5: Gauge-State Conditioning Recovers Float32 Accuracy")
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="best")

    fig.tight_layout()
    p4 = output_dir / "batch_throughput_scaling.png"
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    plt.close("all")
    saved_paths["batch_throughput_scaling"] = str(p4)

    return saved_paths


# ==============================================================================
# Markdown Report Formatter (`benchmark_report.md`)
# ==============================================================================


def build_markdown_report(summary: Dict[str, Any]) -> str:
    """Format a self-contained GitHub-Flavored Markdown report from `summary`."""
    env = summary["compute_environment"]
    exp1 = summary["experiment_1_cost_anatomy"]
    exp2 = summary["experiment_2_grid_scaling"]
    exp3 = summary["experiment_3_method_comparison"]
    exp4 = summary["experiment_4_batch_scaling"]
    exp5 = summary["experiment_5_precision_conditioning"]

    lines: List[str] = [
        "# PipeTwin-450 Transient Pipeline Solver Benchmark Report",
        "",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Total Suite Wall Time:** `{summary['total_suite_wall_s']:.2f} s`",
        f"- **Platform:** `{env['platform']}` | Python `{env['python_version']}` | Logical CPUs: `{env['cpu_count_logical']}` | Numba Threads: `{env['numba_threads']}`",
        f"- **Available Tensor Backends:** `{', '.join(env['available_gpu_backends'])}`",
        f"- **CUDA Device:** `{env['torch_device_name'] or 'None (CPU-only host)'}` | **JAX Devices:** `{', '.join(env['jax_devices']) if env['jax_devices'] else 'None'}`",
        "",
        "---",
        "",
        f"## Experiment 1: Baseline Engine Cost Anatomy (`N={exp1['n_nodes']}`, `{exp1['t_end_hours']:.1f} h`, `abrupt_demand`)",
        "",
        f"- **Clean Baseline Total Median:** `{exp1['baseline_total_ms']:.2f} ms` (`ODE`: `{exp1['baseline_ode_ms']:.2f} ms`, `Steady-State`: `{exp1['baseline_steady_state_ms']:.2f} ms`, `Post-Processing`: `{exp1['baseline_postprocessing_ms']:.2f} ms`)",
        f"- **Steps / RHS Evaluations:** `{exp1['n_steps']}` steps, `{exp1['n_rhs_evals']}` RHS calls (`{exp1['sim_hours_per_sec_total']:.2f} sim-h/s` end-to-end)",
        f"- **Estimated Recoverable Single-Core Share:** `{exp1['optimization_margins']['estimated_recoverable_share_pct']:.1f}%` (theoretical ceiling `~{exp1['optimization_margins']['theoretical_single_core_speedup_x']:.1f}x`)",
        "",
        "| Stage | Calls | Est. Clean [ms] | Share [%] | us/call | Optimization Margin |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for s in exp1["stages"]:
        lines.append(
            f"| `{s['stage']}` | {s['calls']:,} | {s['estimated_clean_ms']:.2f} | {s['share_pct']:.1f}% | {s['us_per_call']:.2f} | {s['optimization_category']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Experiment 2: Grid Stiffness & Integrator Scaling (`{exp2['t_end_hours']:.1f} h`, `abrupt_demand`)",
            "",
            "| N | dx [m] | Method | Warm Solve [ms] | RHS Evals | Sim-h/s | Speedup vs Baseline | Max Err [Pa] | RMSE [Pa] |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in exp2["rows"]:
        lines.append(
            f"| {r['n_nodes']} | {r['dx_m']:.1f} | `{r['method']}` | {r['solve_wall_ms']:.2f} | {r['n_rhs_evals']:,} | {r['sim_hours_per_sec']:.2f} | {r['speedup_vs_baseline']:.2f}x | {r['max_pressure_err_Pa']:.4f} | {r['rmse_pressure_Pa']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Experiment 3: Single-Scenario Method Summary (`N={exp3['n_nodes']}`, `{exp3['t_end_hours']:.1f} h`, 4 Presets)",
            "",
            "| Method | Family | Mean Warm [ms] | Cold JIT [ms] | Mean Sim-h/s | Mean Speedup | Worst Max Err [Pa] | Mean RMSE [Pa] |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ag in exp3["aggregated_by_method"]:
        lines.append(
            f"| `{ag['method']}` | `{ag['family']}` | {ag['mean_solve_wall_ms']:.2f} | {ag['max_first_jit_compile_ms']:.2f} | {ag['mean_sim_hours_per_sec']:.2f} | {ag['mean_speedup_vs_baseline']:.2f}x | {ag['worst_max_pressure_err_Pa']:.4f} | {ag['mean_rmse_pressure_Pa']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Experiment 4: Batch Throughput Vectorization Scaling (`N={exp4['n_nodes']}`, `{exp4['t_end_hours']:.1f} h`)",
            "",
            "| B | Method | Extrapolated | Solve Wall [s] | Scenarios/s | Pipeline-Hours/s | Speedup vs Seq Baseline | Item-0 Max Err [Pa] |",
            "|---:|---|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in exp4["rows"]:
        lines.append(
            f"| {r['batch_size']} | `{r['method']}` | {'yes' if r['extrapolated'] else 'no'} | {r['solve_wall_s']:.4f} | {r['scenarios_per_sec']:.2f} | {r['sim_hours_per_sec']:.2f} | {r['speedup_vs_seq_baseline']:.2f}x | {r['item0_max_pressure_err_Pa']:.4f} |"
        )

    ulp = exp5["ulp_diagnostics"]
    lines.extend(
        [
            "",
            "---",
            "",
            f"## Experiment 5: Float64 vs Raw Float32 vs Gauge-Conditioned Float32 (`P_ref = {ulp['p_ref_gauge_Pa']/1e6:.2f} MPa`)",
            "",
            f"- **IEEE-754 ULP at 71.1 bar (`7.106e6 Pa`):** `float64 = {ulp['float64_ulp_at_71bar_Pa']:.3e} Pa`, `raw float32 = {ulp['raw_float32_ulp_at_71bar_Pa']:.4f} Pa`, **`gauge float32 = {ulp['gauge_float32_ulp_at_71bar_Pa']:.5f} Pa`** (`{ulp['ulp_improvement_inlet_x']:.0f}x` finer; `{ulp['ulp_improvement_outlet_x']:.0f}x` finer near outlet `65.8 bar`).",
            "",
            "| Preset | Backend | Integrator | Precision Mode | Max Err vs DOP853 [Pa] | Pure Rounding Err vs f64 [Pa] | Final Linepack Drift [kg] | Gauge Reduction |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in exp5["rows"]:
        red_str = (
            f"{r['gauge_precision_err_reduction_x']:.1f}x"
            if r["precision_mode"] == "float32_gauge"
            else "-"
        )
        lines.append(
            f"| `{r['preset']}` | `{r['backend']}` | `{r['integrator']}` | `{r['precision_mode']}` | {r['max_pressure_err_Pa']:.4f} | {r['max_precision_err_vs_f64_Pa']:.4f} | {r['linepack_final_drift_vs_f64_kg']:.3f} | {red_str} |"
        )
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# Top-Level Suite Runner & CLI
# ==============================================================================


def run_benchmark_suite(
    mode: str = "full",
    output_dir: str | Path = "/tmp/pipetwin_solver_benchmarks",
    plot: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute all 5 solver benchmark experiments and write JSON, CSV, Markdown,
    and optional PNG figures into `output_dir`.
    """
    cfg = get_mode_config(mode)
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    t_suite0 = time.perf_counter()
    env = get_compute_environment()
    available_backends = env["available_gpu_backends"]

    if verbose:
        print(
            f"[run_benchmarks] Starting mode={mode!r} -> {out_path} "
            f"(backends={available_backends})"
        )

    t0 = time.perf_counter()
    exp1_sum, exp1_rows = run_exp1_cost_anatomy(cfg)
    _write_csv(out_path / "exp1_cost_anatomy.csv", exp1_rows)
    if verbose:
        print(f"  [1/5] Exp 1 Cost Anatomy done in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    exp2_sum, exp2_rows = run_exp2_grid_scaling(cfg, available_backends)
    _write_csv(out_path / "exp2_grid_scaling.csv", exp2_rows)
    if verbose:
        print(f"  [2/5] Exp 2 Grid Scaling done in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    exp3_sum, exp3_rows = run_exp3_method_comparison(cfg, available_backends)
    _write_csv(out_path / "exp3_method_comparison.csv", exp3_rows)
    if verbose:
        print(f"  [3/5] Exp 3 Method Comparison done in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    exp4_sum, exp4_rows = run_exp4_batch_scaling(cfg, available_backends)
    _write_csv(out_path / "exp4_batch_scaling.csv", exp4_rows)
    if verbose:
        print(f"  [4/5] Exp 4 Batch Scaling done in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    exp5_sum, exp5_rows = run_exp5_precision_conditioning(cfg, available_backends)
    _write_csv(out_path / "exp5_precision_conditioning.csv", exp5_rows)
    if verbose:
        print(
            f"  [5/5] Exp 5 Precision Conditioning done in {time.perf_counter() - t0:.2f}s"
        )

    total_suite_wall_s = time.perf_counter() - t_suite0

    summary: Dict[str, Any] = {
        "mode": mode,
        "timestamp_utc": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat(),
        "output_dir": str(out_path),
        "total_suite_wall_s": round(total_suite_wall_s, 3),
        "mode_config": cfg,
        "compute_environment": env,
        "experiment_1_cost_anatomy": exp1_sum,
        "experiment_2_grid_scaling": exp2_sum,
        "experiment_3_method_comparison": exp3_sum,
        "experiment_4_batch_scaling": exp4_sum,
        "experiment_5_precision_conditioning": exp5_sum,
        "artifacts": {
            "summary_json": str(out_path / "benchmark_summary.json"),
            "report_md": str(out_path / "benchmark_report.md"),
            "csv_files": {
                "exp1_cost_anatomy": str(out_path / "exp1_cost_anatomy.csv"),
                "exp2_grid_scaling": str(out_path / "exp2_grid_scaling.csv"),
                "exp3_method_comparison": str(out_path / "exp3_method_comparison.csv"),
                "exp4_batch_scaling": str(out_path / "exp4_batch_scaling.csv"),
                "exp5_precision_conditioning": str(
                    out_path / "exp5_precision_conditioning.csv"
                ),
            },
            "plots": {},
        },
    }

    if plot:
        plot_paths = generate_benchmark_plots(summary, out_path)
        summary["artifacts"]["plots"] = plot_paths
        if verbose:
            print(f"  [plots] Saved {len(plot_paths)} PNG charts to {out_path}")

    report_md = build_markdown_report(summary)
    (out_path / "benchmark_report.md").write_text(report_md, encoding="utf-8")
    (out_path / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default),
        encoding="utf-8",
    )

    if verbose:
        print(
            f"[run_benchmarks] Complete in {total_suite_wall_s:.2f}s -> "
            f"{out_path / 'benchmark_summary.json'}"
        )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible CPU & GPU numerical solver benchmarks for the "
            "PipeTwin-450 1-D transient compressible gas pipeline model."
        )
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="full",
        help="Benchmark suite scale: 'quick' (<5s smoke), 'full' (local CPU suite), or 'colab' (GPU B=1..2048 suite).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/pipetwin_solver_benchmarks",
        help="Directory for JSON, CSV, Markdown, and PNG benchmark outputs (default: /tmp/pipetwin_solver_benchmarks).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Render publication-grade Matplotlib PNG charts into --output-dir.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress log lines.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_benchmark_suite(
        mode=args.mode,
        output_dir=args.output_dir,
        plot=args.plot,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

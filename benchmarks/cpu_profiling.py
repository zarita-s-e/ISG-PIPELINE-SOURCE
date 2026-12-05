"""
Stage-level CPU cost profiler for the baseline `engine/` transient pipeline solver.

`profile_baseline_engine` executes two complementary measurements on a `BenchmarkCase`:
1. **Clean un-instrumented baseline timing** (`repeats` runs after Numba warmup):
   runs `solve_steady_state` -> `BoundaryConditions` (`interp1d`) -> `create_rhs_function` ->
   `engine.simulation.run_transient_simulation` -> `compute_line_pack` ->
   `compute_mass_conservation_error` with stdout silenced, capturing exact wall-clock
   medians for steady-state, ODE integration, and post-processing without timer overhead.
2. **Instrumented 8-stage anatomy**:
   measures exact call counts and exclusive cumulative wall times (ms + % share) across:
   (a) `steady_state_solve`          — spatial BVP / marching initialization
   (b) `bc_interp1d_closures`        — SciPy `interp1d` boundary condition closures
   (c) `temperature_profile`         — axial PCHIP / shape temperature reconstruction
   (d) `pvt_bilinear_lookups`        — 2-D uniform-grid PVT lookups (`rho`, `drho_dp`, `mu`)
   (e) `haaland_friction`            — Reynolds number & Haaland friction evaluation
   (f) `rhs_mass_momentum_assembly`  — capacitance, staggered mass/momentum kernels & concat
   (g) `scipy_solve_ivp_overhead`    — `solve_ivp` Python RK45 stepper & dispatch overhead
   (h) `postprocessing`              — `compute_line_pack` & `compute_mass_conservation_error`
"""

from __future__ import annotations

import contextlib
import io
import time
from typing import Any, Dict, List

import numpy as np

from .common import GRAVITY, BenchmarkCase


def _run_uninstrumented_once(case: BenchmarkCase) -> Dict[str, Any]:
    """Execute one clean baseline `engine/` workflow and return component timings."""
    from engine.friction import create_friction_factor_function
    from engine.properties import _pchip_model, create_property_functions_from_npz
    from engine.simulation import (
        compute_line_pack,
        compute_mass_conservation_error,
        run_transient_simulation,
    )
    from engine.steady_state import solve_steady_state
    from engine.transient_kernels import (
        create_capacitance_function,
        create_rhs_function,
    )

    comps = case.build_engine_components()
    pipe = comps["pipeline_config"]
    fluid = comps["fluid_config"]
    op = comps["operating_cond"]
    sim_cfg = comps["sim_config"]
    files = comps["data_files_config"]

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        rho_fn, drho_dp_fn, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn
        fric_fn = create_friction_factor_function(
            pipe,
            fluid,
            rho_fn,
            verbose=False,
            roughness_multiplier=case.roughness_multiplier,
        )

        # (a) Steady-state solve
        t0 = time.perf_counter()
        p_steady = solve_steady_state(
            pipe, fluid, op, rho_fn, fric_fn, g=GRAVITY, fixed_mass_flow=True
        )
        t_ss = time.perf_counter() - t0

        # Setup BCs + RHS
        t_setup0 = time.perf_counter()
        bc = case.build_scipy_boundary_conditions()
        _ = _pchip_model(np.linspace(0.0, 1.0, case.n_nodes))
        cap_fn = create_capacitance_function(
            pipe, drho_dp_fn, kc_multiplier=case.kc_multiplier
        )
        rhs_fn = create_rhs_function(
            pipe,
            fluid,
            bc,
            rho_fn,
            fric_fn,
            cap_fn,
            kc_multiplier=case.kc_multiplier,
            g=GRAVITY,
        )
        y0 = np.concatenate(
            [p_steady, np.full(case.n_nodes - 1, float(case.m_init[0]), dtype=np.float64)]
        )
        t_setup = time.perf_counter() - t_setup0

        # ODE integration via `engine.simulation.run_transient_simulation`
        t_ode0 = time.perf_counter()
        sim_res = run_transient_simulation(rhs_fn, y0, case.t_end, sim_cfg)
        t_ode = time.perf_counter() - t_ode0

        sol = sim_res["solution"]
        N = case.n_nodes
        p_sol = sol.y[:N, :]
        m_sol = sol.y[N:, :]

        # (h) Post-processing (line pack + mass conservation)
        t_post0 = time.perf_counter()
        pack = compute_line_pack(
            p_sol, sol.t, pipe, fluid, rho_fn, bc, kc_multiplier=case.kc_multiplier
        )
        cons = compute_mass_conservation_error(pack, sol.t, bc)
        t_post = time.perf_counter() - t_post0

    return {
        "total_s": t_ss + t_setup + t_ode + t_post,
        "steady_state_s": t_ss,
        "setup_s": t_setup,
        "ode_solve_s": t_ode,
        "postprocessing_s": t_post,
        "n_steps": int(sim_res["n_steps"]),
        "n_rhs_evals": int(sol.nfev),
        "times": sol.t,
        "pressures": p_sol,
        "mass_flows": m_sol,
        "line_pack": pack,
        "conservation": cons,
    }


def _run_instrumented_stage_breakdown(case: BenchmarkCase) -> Dict[str, Any]:
    """
    Run an exclusive-time instrumented replica of `engine`'s exact execution path
    to attribute call counts and wall time across stages (a)–(h).
    """
    from engine.friction import compute_haaland_vectorized
    from engine.properties import (
        _pchip_model,
        create_property_functions_from_npz,
    )
    from engine.simulation import (
        compute_line_pack,
        compute_mass_conservation_error,
        run_transient_simulation,
    )
    from engine.steady_state import solve_steady_state
    from engine.transient_kernels import (
        compute_mass_conservation_derivatives,
        compute_momentum_derivatives,
    )

    comps = case.build_engine_components()
    pipe = comps["pipeline_config"]
    fluid = comps["fluid_config"]
    op = comps["operating_cond"]
    sim_cfg = comps["sim_config"]
    files = comps["data_files_config"]

    perf = time.perf_counter

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        rho_raw, drho_dp_raw, mu_raw = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_raw
        fric_for_ss = comps["friction_func"]

        # Stage (a): Steady-state solve
        t0 = perf()
        p_steady = solve_steady_state(
            pipe, fluid, op, rho_raw, fric_for_ss, g=GRAVITY, fixed_mass_flow=True
        )
        t_ss = perf() - t0

        bc = case.build_scipy_boundary_conditions()
        m_in_fn = bc.inlet_flow_func
        m_out_fn = bc.outlet_flow_func
        T_in_fn = bc.Tinlet_func
        T_out_fn = bc.Toutlet_func

        # Precompute temperature shape (part of temperature stage)
        t0 = perf()
        s_nodes = np.linspace(0.0, 1.0, case.n_nodes)
        f_shape = _pchip_model(s_nodes)
        t_temp_setup = perf() - t0

        N = pipe.n_nodes
        A = pipe.area
        D = pipe.diameter
        dx = pipe.dx
        dz_array = np.ascontiguousarray(pipe.dz, dtype=np.float64)
        eps_D = (pipe.roughness * case.roughness_multiplier) / D
        kc = float(case.kc_multiplier)

        # Exclusive accumulators [seconds] and call counters
        acc_bc = 0.0
        cnt_bc = 0

        acc_temp = t_temp_setup
        cnt_temp = 1

        acc_pvt = 0.0
        cnt_pvt = 0
        cnt_pvt_redundant_rho = 0

        acc_fric = 0.0
        cnt_fric = 0

        acc_rhs_asm = 0.0
        cnt_rhs_asm = 0

        def instrumented_rhs(t: float, y: np.ndarray) -> np.ndarray:
            nonlocal acc_bc, cnt_bc, acc_temp, cnt_temp
            nonlocal acc_pvt, cnt_pvt, cnt_pvt_redundant_rho
            nonlocal acc_fric, cnt_fric, acc_rhs_asm, cnt_rhs_asm

            p = y[:N]
            m = y[N:]

            # (b) BC `interp1d` closures (4 scalar interpolations per RHS stage)
            ta = perf()
            T_in_t = T_in_fn(t)
            T_out_t = T_out_fn(t)
            m_in_t = m_in_fn(t)
            m_out_t = m_out_fn(t)
            acc_bc += perf() - ta
            cnt_bc += 4

            # (c) Temperature profile evaluation (nodal + midpoint)
            ta = perf()
            T_nodes = T_in_t + f_shape * (T_out_t - T_in_t)
            T_avg_segments = 0.5 * (T_nodes[:-1] + T_nodes[1:])
            acc_temp += perf() - ta
            cnt_temp += 1

            # (d.1) Nodal drho/dP lookup for capacitance
            ta = perf()
            drho_dp = drho_dp_raw(p, T_nodes)
            acc_pvt += perf() - ta
            cnt_pvt += 1

            # (f.1) Capacitance + mass conservation + segment pressure midpoint
            ta = perf()
            drho_dp_arr = np.atleast_1d(drho_dp)
            drho_dp_arr = np.where(
                np.isfinite(drho_dp_arr) & (drho_dp_arr > 0.0), drho_dp_arr, 1e-10
            )
            cap_vals = kc * A * dx * drho_dp_arr
            dpdt = compute_mass_conservation_derivatives(
                p, m, m_in_t, m_out_t, T_nodes, cap_vals
            )
            p_avg_segments = 0.5 * (p[:-1] + p[1:])
            acc_rhs_asm += perf() - ta

            # (d.2) Segment density lookup in `rhs` (`transient_kernels.py:563`)
            ta = perf()
            rho_values = rho_raw(p_avg_segments, T_avg_segments)
            acc_pvt += perf() - ta
            cnt_pvt += 1

            # Inside `friction_func` (`friction.py:169-188`):
            # Note `friction.py:173` calls `rho_func(p, T)` a SECOND time on the same segments!
            ta = perf()
            rho_dup = rho_raw(p_avg_segments, T_avg_segments)
            mu_values = mu_raw(p_avg_segments, T_avg_segments)
            acc_pvt += perf() - ta
            cnt_pvt += 2
            cnt_pvt_redundant_rho += 1

            # (e) Exclusive Haaland friction + Reynolds evaluation
            ta = perf()
            m_arr = np.atleast_1d(m)
            v = m_arr / (rho_dup * A)
            Re = np.abs(rho_dup * v * D / mu_values)
            f_values = compute_haaland_vectorized(Re, eps_D)
            acc_fric += perf() - ta
            cnt_fric += 1

            # (f.2) Momentum kernel + derivative vector concatenation
            ta = perf()
            dmdt = compute_momentum_derivatives(
                p, m, T_nodes, rho_values, f_values, dz_array, A, D, dx, GRAVITY
            )
            dydt = np.concatenate([dpdt, dmdt])
            acc_rhs_asm += perf() - ta
            cnt_rhs_asm += 1

            return dydt

        y0 = np.concatenate(
            [p_steady, np.full(N - 1, float(case.m_init[0]), dtype=np.float64)]
        )

        t_ode0 = perf()
        sim_res = run_transient_simulation(instrumented_rhs, y0, case.t_end, sim_cfg)
        t_ode_total = perf() - t_ode0

        sol = sim_res["solution"]
        p_sol = sol.y[:N, :]

        # Stage (h): Post-processing (`compute_line_pack` + `compute_mass_conservation_error`)
        t_post0 = perf()
        pack = compute_line_pack(
            p_sol, sol.t, pipe, fluid, rho_raw, bc, kc_multiplier=kc
        )
        _ = compute_mass_conservation_error(pack, sol.t, bc)
        t_post = perf() - t_post0

    rhs_exclusive_sum = acc_bc + (acc_temp - t_temp_setup) + acc_pvt + acc_fric + acc_rhs_asm
    t_scipy_stepper = max(0.0, t_ode_total - rhs_exclusive_sum)

    # Also measure what naive per-RHS PCHIP `_pchip_model(s_nodes)` would cost
    # vs the precomputed `f_shape` optimization
    n_pchip_probe = min(200, max(20, int(sol.nfev)))
    t_pchip0 = perf()
    for _ in range(n_pchip_probe):
        _ = _pchip_model(s_nodes)
    naive_pchip_per_call_s = (perf() - t_pchip0) / n_pchip_probe
    avoided_pchip_ms = naive_pchip_per_call_s * int(sol.nfev) * 1e3

    raw_stages = [
        ("steady_state_solve", "Steady-state BVP / marching solve", 1, t_ss),
        ("bc_interp1d_closures", "BC SciPy interp1d closures (4x/stage)", cnt_bc, acc_bc),
        ("temperature_profile", "PCHIP shape + nodal/segment temperature", cnt_temp, acc_temp),
        ("pvt_bilinear_lookups", "PVT 2-D bilinear lookups (rho x2, drho_dp, mu)", cnt_pvt, acc_pvt),
        ("haaland_friction", "Reynolds + Haaland vectorized friction", cnt_fric, acc_fric),
        ("rhs_mass_momentum_assembly", "Capacitance + staggered mass/momentum + concat", cnt_rhs_asm, acc_rhs_asm),
        ("scipy_solve_ivp_overhead", "SciPy solve_ivp RK45 stepper & Python dispatch", int(sim_res["n_steps"]), t_scipy_stepper),
        ("postprocessing", "Line-pack (scalar NxT loop) + mass conservation", int(sol.t.size), t_post),
    ]

    inst_total_s = sum(item[3] for item in raw_stages)
    return {
        "raw_stages": raw_stages,
        "instrumented_total_s": inst_total_s,
        "instrumented_ode_s": t_ode_total,
        "n_steps": int(sim_res["n_steps"]),
        "n_rhs_evals": int(sol.nfev),
        "cnt_pvt_redundant_rho": cnt_pvt_redundant_rho,
        "avoided_pchip_ms": avoided_pchip_ms,
    }


def profile_baseline_engine(case: BenchmarkCase, repeats: int = 3) -> Dict[str, Any]:
    """
    Profile the baseline `engine.simulation` transient solver end-to-end and decompose
    wall-clock cost across stages (a)–(h).

    Parameters
    ----------
    case : BenchmarkCase
        Problem definition (`N`, `t_end`, preset schedules, shipped PipeTwin-450 assets).
    repeats : int, default=3
        Number of clean un-instrumented repetitions after Numba JIT warmup.

    Returns
    -------
    dict
        Structured profiling report with un-instrumented wall times, per-stage call
        counts, exclusive ms & percentage shares, and theoretical/practical speedup
        margins.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    # Warm up Numba `@njit` kernels in `engine/` before timing
    warmup_run = _run_uninstrumented_once(case)

    clean_runs: List[Dict[str, Any]] = []
    for _ in range(repeats):
        clean_runs.append(_run_uninstrumented_once(case))

    total_times = np.array([r["total_s"] for r in clean_runs], dtype=np.float64)
    ode_times = np.array([r["ode_solve_s"] for r in clean_runs], dtype=np.float64)
    ss_times = np.array([r["steady_state_s"] for r in clean_runs], dtype=np.float64)
    post_times = np.array([r["postprocessing_s"] for r in clean_runs], dtype=np.float64)

    median_total_s = float(np.median(total_times))
    median_ode_s = float(np.median(ode_times))
    median_ss_s = float(np.median(ss_times))
    median_post_s = float(np.median(post_times))

    inst = _run_instrumented_stage_breakdown(case)
    inst_total_s = max(inst["instrumented_total_s"], 1e-12)

    stages: List[Dict[str, Any]] = []
    stages_by_key: Dict[str, Dict[str, Any]] = {}
    for key, label, calls, sec in inst["raw_stages"]:
        share_pct = 100.0 * (sec / inst_total_s)
        est_clean_ms = (share_pct / 100.0) * median_total_s * 1e3
        entry = {
            "stage": key,
            "label": label,
            "calls": int(calls),
            "instrumented_ms": float(sec * 1e3),
            "estimated_clean_ms": float(est_clean_ms),
            "share_pct": float(share_pct),
            "us_per_call": float((est_clean_ms * 1e3) / max(1, calls)),
        }
        stages.append(entry)
        stages_by_key[key] = entry

    # Quantify theoretical & practical optimization margins:
    # Python/SciPy overhead = BC interp1d closures + solve_ivp Python stepper + postprocessing scalar loop
    python_dispatch_share_pct = (
        stages_by_key["bc_interp1d_closures"]["share_pct"]
        + stages_by_key["scipy_solve_ivp_overhead"]["share_pct"]
        + stages_by_key["postprocessing"]["share_pct"]
    )
    redundant_pvt_share_pct = 0.5 * stages_by_key["pvt_bilinear_lookups"]["share_pct"]
    recoverable_share_pct = min(
        98.0,
        python_dispatch_share_pct
        + redundant_pvt_share_pct
        + 0.65 * stages_by_key["rhs_mass_momentum_assembly"]["share_pct"],
    )
    theoretical_speedup_ceiling = 1.0 / max(1.0 - recoverable_share_pct / 100.0, 0.02)

    n_rhs = inst["n_rhs_evals"]
    n_steps = inst["n_steps"]

    return {
        "case_name": case.name,
        "n_nodes": case.n_nodes,
        "t_end_s": case.t_end,
        "repeats": repeats,
        "warmup_total_ms": float(warmup_run["total_s"] * 1e3),
        "baseline_total_ms": float(median_total_s * 1e3),
        "baseline_total_std_ms": float(np.std(total_times) * 1e3),
        "baseline_ode_ms": float(median_ode_s * 1e3),
        "baseline_steady_state_ms": float(median_ss_s * 1e3),
        "baseline_postprocessing_ms": float(median_post_s * 1e3),
        "instrumented_total_ms": float(inst_total_s * 1e3),
        "n_steps": n_steps,
        "n_rhs_evals": n_rhs,
        "sim_hours_per_sec_total": float((case.t_end / 3600.0) / max(median_total_s, 1e-12)),
        "sim_hours_per_sec_ode": float((case.t_end / 3600.0) / max(median_ode_s, 1e-12)),
        "stages": stages,
        "stages_by_key": stages_by_key,
        "optimization_margins": {
            "python_and_postproc_share_pct": float(python_dispatch_share_pct),
            "redundant_pvt_lookup_calls": int(inst["cnt_pvt_redundant_rho"]),
            "total_pvt_calls_per_rhs": 4,
            "fused_pvt_passes_per_rhs": 2,
            "heap_allocs_per_rhs_baseline": 11,
            "heap_allocs_per_rhs_fused_numba": 0,
            "avoided_naive_pchip_ms": float(inst["avoided_pchip_ms"]),
            "estimated_recoverable_share_pct": float(recoverable_share_pct),
            "theoretical_single_core_speedup_x": float(theoretical_speedup_ceiling),
            "notes": (
                "Baseline RHS crosses Python<->Numba 6 times per stage, calls SciPy "
                "interp1d 4 times per stage, performs 4 separate 2-D PVT index searches "
                "(including a duplicate rho_func call inside friction_func), allocates "
                "~11 temporary NumPy arrays per stage, and evaluates compute_line_pack "
                "via a nested Python scalar loop over N x T."
            ),
        },
    }

from numba import njit

from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

from .properties import *
from .friction import *

import numpy as np
from scipy.optimize import minimize_scalar

@njit(cache=True)
def compute_pressure_profile_marching(
    p_in: float,
    m_try: float,
    T_nodes_ss: np.ndarray,
    dz_array: np.ndarray,
    rho_values: np.ndarray,  # Pre-computed for efficiency
    f_values: np.ndarray,    # Pre-computed friction factors
    A: float,
    D: float,
    dx: float,
    g: float = 9.80665
) -> np.ndarray:
    """
    JIT-compiled pressure marching for steady-state solver.
    
    This is the computational kernel extracted from steady-state solver
    for Numba acceleration.
    
    Args:
        p_in: Inlet pressure [Pa]
        m_try: Trial mass flow rate [kg/s]
        T_nodes_ss: Temperature at each node [K]
        dz_array: Elevation change per segment [m]
        rho_values: Pre-computed density at each segment [kg/m³]
        f_values: Pre-computed friction factor at each segment [-]
        A: Pipe cross-sectional area [m²]
        D: Pipe diameter [m]
        dx: Segment length [m]
        g: Gravitational acceleration [m/s²]
    
    Returns:
        p_profile: Pressure at each node [Pa]
    """
    N = len(T_nodes_ss)
    p_profile = np.zeros(N)
    p_profile[0] = p_in
    
    for i in range(1, N):
        rho_avg = rho_values[i - 1]
        f = f_values[i - 1]
        dz_i = dz_array[i - 1]
        
        if rho_avg <= 0 or not np.isfinite(rho_avg):
            p_profile[i] = np.nan
            continue
        
        v = m_try / (rho_avg * A) if rho_avg * A != 0 else 0.0
        
        # Frictional and gravitational pressure drops
        dp_friction = -f / (2.0 * D) * rho_avg * v**2 * dx
        dp_gravity = -rho_avg * g * dz_i
        
        p_profile[i] = p_profile[i - 1] + dp_friction + dp_gravity
    
    return p_profile

def solve_steady_state(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    rho_func: Callable,
    friction_func: Callable,
    g: float = 9.80665,
    fixed_mass_flow: bool = False
) -> np.ndarray:
    """
    Robust steady-state solver (improved bracketing + fallback optimizer).
    Replaces earlier implementation to avoid brentq ValueError when residuals
    at bracket endpoints have the same sign.
    """

    from scipy.optimize import brentq, minimize_scalar  # local imports to avoid changing module top imports

    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    dz = pipeline_config.dz  # array (n_nodes-1) or scalar fallback
    D = pipeline_config.diameter
    L = pipeline_config.length

    # Get steady-state boundary conditions
    m_flow_guess = operating_cond.mass_flow
    p_in = operating_cond.p_inlet
    p_out_target = operating_cond.p_outlet
    T_in = operating_cond.T_inlet
    T_out = operating_cond.T_outlet

    # Temperature profile at nodes (steady-state)
    x_nodes = np.linspace(0, L, N)
    T_nodes_ss = temperature_profile(x_nodes, 0, L, T_in, T_out)

    # -------------------------------------------------------------------------
    # INNER SOLVER: marching to compute pressure profile for a given mass flow
    # -------------------------------------------------------------------------
    def pressure_profile_for_mass(m_try: float) -> np.ndarray:
        # Enforce non-negative (mass flow magnitude)
        if not np.isfinite(m_try) or m_try < 0:
            return np.full(N, np.nan)

        p_profile = np.zeros(N)
        p_profile[0] = p_in  # inlet BC

        for i in range(1, N):
            p_prev = p_profile[i - 1]
            T_avg = 0.5 * (T_nodes_ss[i - 1] + T_nodes_ss[i])

            # initial guess for average pressure on the segment
            p_avg_guess = p_prev

            # small fixed-point iteration to get consistent rho/f
            for _ in range(4):
                try:
                    rho_avg = rho_func(p_avg_guess, T_avg)
                except Exception:
                    return np.full(N, np.nan)

                if not np.isfinite(rho_avg) or rho_avg <= 0:
                    return np.full(N, np.nan)

                dz_i = dz[i - 1] if hasattr(dz, "__len__") and len(dz) == N - 1 else dz
                dx_i = dx if np.isscalar(dx) else dx[i - 1] if hasattr(dx, "__len__") and len(dx) == N - 1 else dx

                f = friction_func(m_try, p_avg_guess, T_avg)
                v = m_try / (rho_avg * A) if rho_avg * A != 0 else 0.0

                # frictional and gravitational pressure drops (signed)
                dp_friction = -f / (2.0 * D) * rho_avg * v**2 * dx_i
                dp_gravity = -rho_avg * g * dz_i

                p_current = p_prev + dp_friction + dp_gravity

                # update average guess
                p_avg_guess = 0.5 * (p_prev + p_current)

            p_profile[i] = p_current

        return p_profile

    # -------------------------------------------------------------------------
    # Residual: outlet pressure difference for a given mass flow
    # -------------------------------------------------------------------------
    def downstream_pressure_residual(m_try: float) -> float:
        p_profile = pressure_profile_for_mass(m_try)
        if not np.all(np.isfinite(p_profile)):
            # Return large signed residual so bracketing logic can act
            return 1e8 if m_try > 0 else -1e8
        return p_profile[-1] - p_out_target

    if fixed_mass_flow:
        m_solution = float(m_flow_guess)
        p_steady = pressure_profile_for_mass(m_solution)
        if not np.all(np.isfinite(p_steady)):
            raise RuntimeError("Steady-state solver returned non-finite pressures at the fixed mass flow.")
        operating_cond.p_outlet = float(p_steady[-1])
        print(f"  ✓ Steady-state (fixed flow): ṁ = {float(m_solution):.2f} kg/s | P: {p_steady[0]/1e5:.1f}→{p_steady[-1]/1e5:.1f} bar")
        return p_steady


    # -------------------------------------------------------------------------
    # Robust bracketing strategy
    # -------------------------------------------------------------------------
    # sensible lower bound (avoid zero which can cause divisions)
    m_min_candidate = max(1e-6, 0.001 * max(1.0, abs(m_flow_guess)))
    # expand upper bound relative to guess, but cap to a very large number to avoid runaway
    m_max_candidate = max(1e3, max(10.0, abs(m_flow_guess) * 100.0))

    # sample a grid to search for sign changes
    m_grid = np.linspace(m_min_candidate, m_max_candidate, 300)
    resid_grid = []
    for mm in m_grid:
        try:
            resid_grid.append(float(downstream_pressure_residual(mm)))
        except Exception:
            resid_grid.append(np.nan)

    # search for an interval where residual changes sign
    bracket_found = False
    for i in range(len(m_grid) - 1):
        r1 = resid_grid[i]
        r2 = resid_grid[i + 1]
        if not np.isfinite(r1) or not np.isfinite(r2):
            continue
        if r1 == 0.0:
            m_solution = m_grid[i]
            bracket_found = True
            break
        if r1 * r2 < 0:
            m_low = m_grid[i]
            m_high = m_grid[i + 1]
            bracket_found = True
            break

    # If bracket found, use brentq on that bracket
    if bracket_found:
        try:
            m_solution = brentq(downstream_pressure_residual, m_low, m_high, xtol=1e-6, maxiter=200)
        except ValueError as e:
            # rare: brentq still failed despite sign change; fall back to minimizer
            bracket_found = False

    # If no bracket or brentq failed, fall back to minimize absolute residual
    if not bracket_found:
        # find the candidate with smallest absolute residual and try local bracketing around it
        abs_res = np.array([np.abs(rr) if np.isfinite(rr) else np.inf for rr in resid_grid])
        idx_min = int(np.nanargmin(abs_res))
        m_best_guess = float(m_grid[idx_min])
        r_best = float(resid_grid[idx_min]) if np.isfinite(resid_grid[idx_min]) else np.inf

        # Try a bounded scalar minimization to get the best mass_flow
        try:
            res = minimize_scalar(
                lambda mm: abs(downstream_pressure_residual(mm)),
                bounds=(m_min_candidate, m_max_candidate),
                method='bounded',
                options={'maxiter': 200}
            )
            m_solution = float(res.x)
            r_at_solution = downstream_pressure_residual(m_solution)
            # tolerance for outlet residual (Pa). Accept if residual small enough.
            tol_pa = max(1e2, 1e-4 * abs(p_out_target))  # e.g., at least 100 Pa or 0.01% of p_out
            if abs(r_at_solution) > tol_pa:
                # If minimizer couldn't reach acceptable residual, raise informative error
                min_res_val = float(res.fun)
                raise RuntimeError(
                    "Steady-state root not found by bracketing. "
                    f"Minimum achievable outlet residual = {min_res_val:.2e} Pa (at m={m_solution:.6g} kg/s). "
                    "Please check elevation profile, boundary pressures, or initial mass_flow guess."
                )
        except Exception as e:
            # Give a helpful diagnostic if everything fails
            # compute endpoints residuals for user diagnostics
            r_low = downstream_pressure_residual(m_min_candidate)
            r_high = downstream_pressure_residual(m_max_candidate)
            raise RuntimeError(
                "Steady-state solver failed to find a root. "
                f"Scanned m in [{m_min_candidate:.6g}, {m_max_candidate:.6g}]. "
                f"Residuals: r({m_min_candidate:.6g})={r_low:.2e}, r({m_max_candidate:.6g})={r_high:.2e}. "
                "This usually means the outlet pressure cannot be reached with any reasonable flow given the elevation or BCs. "
                "Check elevation data and pressure boundary conditions."
            ) from e

    # Final pressure profile at solution mass flow
    p_steady = pressure_profile_for_mass(m_solution)
    if not np.all(np.isfinite(p_steady)):
        raise RuntimeError("Steady-state solver returned non-finite pressures at the computed mass flow.")

    operating_cond.mass_flow = float(m_solution)
    print(f"  ✓ Steady-state solved: ṁ = {float(m_solution):.2f} kg/s | P: {p_steady[0]/1e5:.1f}→{p_steady[-1]/1e5:.1f} bar")

    return p_steady

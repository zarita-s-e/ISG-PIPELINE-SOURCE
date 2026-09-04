"""
===============================================================================
      ____  _____  _____   _    ____  __   __     ____  _____  _  _____  ____ 
     / ___||_   _|| ____| / \  |  _ \ \ \ / /    / ___||_   _|/ \|_   _|| ____|
     \___ \  | |  |  _|  / _ \ | | | | \ V /     \___ \  | | / _ \ | |  |  _|  
      ___) | | |  | |___/ ___ \| |_| |  | |       ___) | | |/ ___ \| |  | |___ 
     |____/  |_|  |_____/_/   \_\____/   |_|      |____/  |_|/_/   \_\_|  |_____|
                                                                             
                  INITIAL CONDITIONS & STEADY STATE SOLVER           
===============================================================================

This module determines the equilibrium pressure profile and mass flow rate 
prior to the start of a transient simulation (t = 0).

Context:
A transient ODE solver requires an initial state vector perfectly balanced 
according to the governing physics. If the initial conditions violate momentum 
conservation, the ODE solver will experience a violent, non-physical numerical 
"shockwave" on the first time step. 

We solve a Boundary Value Problem (BVP) where the inlet pressure and outlet 
pressure are known, but the mass flow rate is unknown. We guess a mass flow, 
integrate the pressure drop forward using the Method of Lines (marching), and 
evaluate the residual at the outlet. We use robust bracketing and Brent's 
method to drive this residual to zero.
===============================================================================
"""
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
    rho_values: np.ndarray,
    f_values: np.ndarray,
    A: float,
    D: float,
    dx: float,
    g: float = 9.80665
) -> np.ndarray:
    """
    JIT-compiled spatial marching algorithm to compute the steady-state pressure profile.
    
    This function acts as the computational kernel inside the root-finding loop. 
    Because it is called repeatedly by `scipy.optimize.brentq`, it is compiled 
    via Numba to execute at near-C speeds.

    Context:
    At steady state (∂/∂t = 0), the momentum equation simplifies to a spatial 
    balance of pressure, friction, and gravity forces. We march node-by-node 
    from the inlet to the outlet:
        P_{i} = P_{i-1} - ΔP_friction - ΔP_gravity
    
    Parameters
    ----------
    p_in : float
        Boundary inlet pressure [Pa].
    m_try : float
        The trial mass flow rate [kg/s].
    T_nodes_ss : np.ndarray
        Temperature at each node [K].
    dz_array : np.ndarray
        Elevation change per segment [m].
    rho_values : np.ndarray
        Pre-computed density at each segment [kg/m³].
    f_values : np.ndarray
        Pre-computed friction factor at each segment [-].
    A : float
        Pipe cross-sectional area [m²].
    D : float
        Pipe internal diameter [m].
    dx : float
        Segment length [m].
    g : float, optional
        Gravitational acceleration constant (default 9.80665 m/s²).

    Returns
    -------
    np.ndarray
        The resulting pressure profile array of length N [Pa].
    """
    N = len(T_nodes_ss)
    p_profile = np.zeros(N)
    p_profile[0] = p_in
    
    for i in range(1, N):
        rho_avg = rho_values[i - 1]
        f = f_values[i - 1]
        dz_i = dz_array[i - 1]
        
        # Safeguard against unphysical densities causing mathematical domain errors
        if rho_avg <= 0 or not np.isfinite(rho_avg):
            p_profile[i] = np.nan
            continue
        
        v = m_try / (rho_avg * A) if rho_avg * A != 0 else 0.0
        
        # Convective pressure losses (friction and gravity)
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
    Robust non-linear root finder to solve the boundary value problem for 
    steady-state initialization.
    
    Context:
    We know P_inlet and P_outlet, but not the mass flow rate (ṁ) that connects 
    them under the current friction and elevation profile. Since friction and 
    density depend non-linearly on pressure, we cannot solve for ṁ analytically.
    We define a residual function R(ṁ) = Computed_P_outlet(ṁ) - Target_P_outlet.
    We seek the root where R(ṁ) = 0.
    
    Numerical Methodology:
    1. A grid search establishes a rigorous bracket where the residual changes sign.
    2. Brent's method (brentq) rapidly converges to the root within the bracket.
    3. An inner fixed-point iteration updates density and friction locally 
       during the pressure march to ensure tight coupling.
    4. A fallback bounded minimizer handles pathological elevation profiles 
       where standard sign-change bracketing fails.

    Parameters
    ----------
    pipeline_config : PipelineConfig
        Geometry of the pipeline.
    fluid_config : FluidConfig
        Thermodynamic fluid properties.
    operating_cond : OperatingConditions
        Target boundary conditions containing P_inlet, P_outlet, and initial ṁ guess.
    rho_func : Callable
        Function to compute density.
    friction_func : Callable
        Function to compute friction factor.
    g : float, optional
        Gravity.
    fixed_mass_flow : bool, optional
        If True, skip root finding, use the guessed mass flow, and accept 
        whatever outlet pressure results (used for flow-controlled operations).

    Returns
    -------
    np.ndarray
        The fully resolved steady-state pressure profile [Pa].
        
    Raises
    ------
    RuntimeError
        If the solver cannot find a mass flow rate that reaches the target 
        outlet pressure (often implying an unphysical target or extreme terrain).
    """

    from scipy.optimize import brentq, minimize_scalar

    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    dz = pipeline_config.dz
    D = pipeline_config.diameter
    L = pipeline_config.length

    m_flow_guess = operating_cond.mass_flow
    p_in = operating_cond.p_inlet
    p_out_target = operating_cond.p_outlet
    T_in = operating_cond.T_inlet
    T_out = operating_cond.T_outlet

    x_nodes = np.linspace(0, L, N)
    T_nodes_ss = temperature_profile(x_nodes, 0, L, T_in, T_out)

    def pressure_profile_for_mass(m_try: float) -> np.ndarray:
        """Inner spatial marching logic with localized fixed-point iteration."""
        if not np.isfinite(m_try) or m_try < 0:
            return np.full(N, np.nan)

        p_profile = np.zeros(N)
        p_profile[0] = p_in

        for i in range(1, N):
            p_prev = p_profile[i - 1]
            T_avg = 0.5 * (T_nodes_ss[i - 1] + T_nodes_ss[i])

            p_avg_guess = p_prev

            # Fixed-point iteration to resolve the tight coupling between 
            # pressure, density, and friction over the spatial step.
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

                dp_friction = -f / (2.0 * D) * rho_avg * v**2 * dx_i
                dp_gravity = -rho_avg * g * dz_i

                p_current = p_prev + dp_friction + dp_gravity

                p_avg_guess = 0.5 * (p_prev + p_current)

            p_profile[i] = p_current

        return p_profile

    def downstream_pressure_residual(m_try: float) -> float:
        """Evaluates how far the computed outlet pressure is from the target."""
        p_profile = pressure_profile_for_mass(m_try)
        if not np.all(np.isfinite(p_profile)):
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

    m_min_candidate = max(1e-6, 0.001 * max(1.0, abs(m_flow_guess)))
    m_max_candidate = max(1e3, max(10.0, abs(m_flow_guess) * 100.0))

    # Grid search for robust bracketing
    m_grid = np.linspace(m_min_candidate, m_max_candidate, 300)
    resid_grid = []
    for mm in m_grid:
        try:
            resid_grid.append(float(downstream_pressure_residual(mm)))
        except Exception:
            resid_grid.append(np.nan)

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

    if bracket_found:
        try:
            m_solution = brentq(downstream_pressure_residual, m_low, m_high, xtol=1e-6, maxiter=200)
        except ValueError:
            bracket_found = False

    if not bracket_found:
        # Fallback to bounded scalar minimization if bracketing fails
        abs_res = np.array([np.abs(rr) if np.isfinite(rr) else np.inf for rr in resid_grid])
        idx_min = int(np.nanargmin(abs_res))
        m_best_guess = float(m_grid[idx_min])
        
        try:
            res = minimize_scalar(
                lambda mm: abs(downstream_pressure_residual(mm)),
                bounds=(m_min_candidate, m_max_candidate),
                method='bounded',
                options={'maxiter': 200}
            )
            m_solution = float(res.x)
            r_at_solution = downstream_pressure_residual(m_solution)
            
            # Tolerance mapping: require < 100 Pa error for convergence
            tol_pa = max(1e2, 1e-4 * abs(p_out_target))
            if abs(r_at_solution) > tol_pa:
                raise RuntimeError(
                    "Steady-state root not found by bracketing. "
                    f"Minimum achievable outlet residual = {float(res.fun):.2e} Pa (at m={m_solution:.6g} kg/s). "
                    "Please check elevation profile, boundary pressures, or initial mass_flow guess."
                )
        except Exception as e:
            raise RuntimeError(
                "Steady-state solver failed to find a root. "
                "This usually means the outlet pressure cannot be reached with any reasonable flow given the elevation or BCs. "
                "Check elevation data and pressure boundary conditions."
            ) from e

    p_steady = pressure_profile_for_mass(m_solution)
    if not np.all(np.isfinite(p_steady)):
        raise RuntimeError("Steady-state solver returned non-finite pressures at the computed mass flow.")

    operating_cond.mass_flow = float(m_solution)
    print(f"  ✓ Steady-state solved: ṁ = {float(m_solution):.2f} kg/s | P: {p_steady[0]/1e5:.1f}→{p_steady[-1]/1e5:.1f} bar")

    return p_steady

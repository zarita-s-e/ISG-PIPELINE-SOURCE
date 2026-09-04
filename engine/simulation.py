# ==============================================================================
# TRANSIENT PIPELINE SIMULATION ORCHESTRATOR
# ------------------------------------------------------------------------------
# This script is the backbone of the transient fluid flow simulator. It coordinates
# the initialization, boundary condition application, and time-integration of the
# 1D Navier-Stokes equations (mass and momentum conservation) using SciPy's 
# adaptive ODE solvers (solve_ivp).
# 
# Key Responsibilities:
#   1. External Data Integration: Loading elevation profiles and thermodynamic
#      properties (via NPZ tables or HEOS).
#   2. Steady-State Initialization: Computing the initial state (t=0) using
#      spatial marching (see steady_state.py).
#   3. ODE System Setup: Constructing the state vector y = [P, m] and invoking
#      the right-hand side (RHS) functions.
#   4. Time Integration: Advancing the solution in time with RK45 or BDF methods.
#   5. Mass Conservation Verification: Integrating the density profile over the
#      pipeline volume to compute Line Pack (inventory) and verifying mass balance.
# 
# The module integrates the geometric configuration (`data_structures.py`),
# fluid properties (`properties.py`), and boundary conditions to provide a holistic
# simulation output used by the plotting and summary engines.
# ==============================================================================
from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

from .properties import *
from .friction import *
from .steady_state import *
from .transient_kernels import *

import numpy as np
import time
from datetime import datetime, timedelta
from scipy.integrate import solve_ivp
from engine.utils import rmse, r_squared

def run_transient_simulation(
    rhs_func: Callable,
    y0: np.ndarray,
    t_end: float,
    sim_config: SimulationConfig,
    progress_callback: Optional[Callable[[float], None]] = None
) -> dict:
    """
    Run the transient simulation using an adaptive Ordinary Differential Equation (ODE) solver.

    MATHEMATICAL FORMULATION:
    -------------------------
    The pipeline transient flow is governed by a system of stiff, non-linear ODEs derived
    from the spatial discretization (Method of Lines) of the Navier-Stokes equations.
    
    dy/dt = f(t, y)
    
    where the state vector y encapsulates both nodal pressures (P) and segment mass flows (m).
    
    SOLVER CONFIGURATION:
    ---------------------
    We utilize SciPy's `solve_ivp` with the Runge-Kutta 4(5) method (RK45) by default.
    The solver adaptively adjusts the time-step (Δt) to bound the local truncation error
    within specified relative (rtol) and absolute (atol) tolerances. This is essential 
    for capturing sharp transient waves (e.g., sudden valve closures) while maintaining
    computational efficiency during steady-state approach.
    
    Args:
        rhs_func: Callable returning dy/dt for a given t and y.
        y0: Initial state vector at t=0.
        t_end: Total simulation duration [s].
        sim_config: SimulationConfig instance containing solver tolerances.
        progress_callback: Optional hook for GUI progress bars.
        
    Returns:
        dict: Contains the SciPy ODE solution object, execution metrics, and step counts.
    """

    print("")
    print(f" TRANSIENT SIMULATION ".center(80, '━'))
    print("  Integrating ODEs...")
    start_time = time.time()

    # Progress tracking wrapper
    last_p = [0.0]
    def tracked_rhs(t, y):
        if progress_callback and t_end > 0:
            p = (t / t_end) * 100
            # Only update every 1% to avoid overhead
            if p - last_p[0] >= 1.0:
                progress_callback(p)
                last_p[0] = p
        return rhs_func(t, y)

    # Solve ODE system
    sol = solve_ivp(
        tracked_rhs,                 # Wrapped function
        [0, t_end],                  # Time span [t0, tf]
        y0,                          # Initial conditions
        method='RK45',               # Runge-Kutta 4/5 adaptive method
        rtol=sim_config.rtol,        # Relative tolerance
        atol=sim_config.atol,        # Absolute tolerance
        max_step=sim_config.max_step # Maximum time step [s]
    )

    end_time = time.time()

    # Final 100% update
    if progress_callback:
        progress_callback(100.0)

    # Check if integration was successful
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    return {
        'solution': sol,
        'execution_time': end_time - start_time,
        'n_steps': len(sol.t)
    }

def compute_line_pack(
    p_solution: np.ndarray,
    times: np.ndarray,
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    boundary_conditions: BoundaryConditions,
    kc_multiplier: float = 1.0,
    kc_model: Optional[dict] = None
) -> np.ndarray:
    """
    Compute total gas inventory (line pack) in pipeline over time.

    LINE PACK DEFINITION (NON-ISOTHERMAL):
    -------------------------------------
    Line pack is the total mass of gas stored in the pipeline:
        M_total = ∫ ρ dV = Σ (ρ_i · V_node_i)

    In our discretization, each node 'i' represents a control volume
    of V_node = A * dx.
    
    The density `ρ_i` must be computed at the pressure `P_i` and
    temperature `T_i` *at time t*.

        M_total(t) = Σ (ρ(P_i(t), T_i(t)) · A · dx)

    Args:
        p_solution: Pressure at all nodes over time [N×T array]
        times: Time points [T array]
        pipeline_config: Pipeline geometry
        fluid_config: Fluid properties
        rho_func: Density function rho(P, T)
        boundary_conditions: BC object with Tinlet_func and Toutlet_func
        kc_multiplier: Capacitance multiplier to apply to line pack [float]

    Returns:
        pack: Total line pack at each time [T array] [kg]
    """

    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    L = pipeline_config.length

    n_times = len(times)

    # Pre-calculate node volume and positions
    V_node = A * dx
    x_nodes = np.linspace(0, L, N)

    # DEBUG: Verify geometry
    total_volume = V_node * N
    print(f"  [LINEPACK_DEBUG] Pipeline: L={L:.0f}m, D={pipeline_config.diameter:.3f}m, N={N}")
    print(f"  [LINEPACK_DEBUG] Node volume: V_node={V_node:.1f} m³, Total vol={total_volume:.1f} m³")
    
    # Get T boundary functions
    T_in_func = boundary_conditions.Tinlet_func
    T_out_func = boundary_conditions.Toutlet_func

    # Pre-compute density grid [N × T] for all nodes and all times
    # This allows vectorized computation and parallel JIT execution
    rho_grid = np.zeros((N, n_times))
    
    for j in range(n_times):
        t_j = times[j]
        
        # Get temperature profile at this time
        T_in_j = T_in_func(t_j)
        T_out_j = T_out_func(t_j)
        T_nodes_j = temperature_profile(x_nodes, 0, L, T_in_j, T_out_j)
        
        # Compute density at each node for this time
        for i in range(N):
            rho_grid[i, j] = rho_func(p_solution[i, j], T_nodes_j[i])
    
    # DEBUG: Check density after computation
    print(f"  [LINEPACK_DEBUG] Initial density range: [{np.min(rho_grid[:,0]):.2f}, {np.max(rho_grid[:,0]):.2f}] kg/m³")

    # Use JIT-compiled parallel kernel for line pack computation
    pack = compute_line_pack_kernel(p_solution, rho_grid, V_node)

    # DEBUG: Unscaled pack
    print(f"  [LINEPACK_DEBUG] Unscaled pack: initial={pack[0]/1000:.1f}t, final={pack[-1]/1000:.1f}t, change={(pack[-1]-pack[0])/1000:.1f}t")

    # Apply capacitance multiplier to inventory to remain consistent with GEO methodology.
    # Scalar k_c: pack_scaled(t) = k_c * pack(t)
    # Adaptive k_c model: pack_scaled(t) = k_c(t) * pack(t)
    if kc_model and isinstance(kc_model, dict) and kc_model.get('coefficients') and kc_model.get('normalization'):
        try:
            norm = kc_model['normalization']
            coeffs = kc_model['coefficients']
            k0 = float(kc_model.get('k0_base', 1.0))

            # Boundary flows for features (drift-corrected if drift was enabled upstream)
            m_in_series = np.array([float(boundary_conditions.inlet_flow_func(t)) for t in times], dtype=float)
            m_out_series = np.array([float(boundary_conditions.outlet_flow_func(t)) for t in times], dtype=float)
            net_flow_series = m_in_series - m_out_series

            # Pressure and temperature features (use system-wide averages)
            p_avg_barg_series = (np.mean(p_solution, axis=0) - 101325.0) / 1e5

            # Temperature profile average at each time (consistent with solver temperature model)
            t_avg_degC_series = np.empty_like(times, dtype=float)
            for j, t_j in enumerate(times):
                T_in_j = float(T_in_func(t_j))
                T_out_j = float(T_out_func(t_j))
                T_nodes_j = temperature_profile(x_nodes, 0, L, T_in_j, T_out_j)
                t_avg_degC_series[j] = float(np.mean(T_nodes_j) - 273.15)

            # dp/dt feature in barg/h from simulated pressure state
            try:
                dp_dt_barg_per_h_series = np.abs(np.gradient(p_avg_barg_series, times / 3600.0))
            except Exception:
                dp_dt_barg_per_h_series = np.zeros_like(times, dtype=float)

            kc_series = np.full_like(times, k0, dtype=float)
            for fname, beta in coeffs.items():
                beta_f = float(beta)
                if fname == 'pressure':
                    f_series = p_avg_barg_series
                elif fname == 'temperature':
                    f_series = t_avg_degC_series
                elif fname == 'net_flow':
                    f_series = net_flow_series
                elif fname == 'flow_in':
                    f_series = m_in_series
                elif fname == 'flow_out':
                    f_series = m_out_series
                elif fname == 'dp_dt':
                    f_series = dp_dt_barg_per_h_series
                else:
                    f_series = np.zeros_like(times, dtype=float)

                f_mean = float(norm.get(f"{fname}_mean", 0.0))
                f_std = float(norm.get(f"{fname}_std", 1.0))
                if f_std > 0.0:
                    f_norm = (f_series - f_mean) / f_std
                else:
                    f_norm = np.zeros_like(times, dtype=float)
                kc_series += beta_f * f_norm

            kc_series = np.where(np.isfinite(kc_series), kc_series, float(kc_multiplier))
            kc_series = np.maximum(kc_series, 0.01)

            # DEBUG: Compare k_c series with expected range
            print(f"  [LINEPACK_KC_DEBUG] k0={k0:.4f}, kc_series range: [{np.min(kc_series):.4f}, {np.max(kc_series):.4f}], mean={np.mean(kc_series):.4f}")
            print(f"  [LINEPACK_KC_DEBUG] pack unscaled: [{np.min(pack):.1f}, {np.max(pack):.1f}] kg")
            print(f"  [LINEPACK_KC_DEBUG] pack scaled: [{np.min(pack*kc_series):.1f}, {np.max(pack*kc_series):.1f}] kg")

            return pack * kc_series
        except Exception as e:
            print(f"  [LINEPACK_KC_DEBUG] Exception in adaptive kc: {e}, using scalar {kc_multiplier}")
            return pack * float(kc_multiplier)

    return pack * float(kc_multiplier)

def compute_mass_conservation_error(
    pack: np.ndarray,
    times: np.ndarray,
    boundary_conditions: BoundaryConditions
) -> dict:
    """
    Verify mass conservation by comparing rate of change of line pack
    with net boundary flow.

    Always returns keys expected by GUI & plotting code, including:
      'pack_rate', 'net_flow', 'error', 'relative_error',
      'mean_abs_error', 'max_abs_error', 'rms_error',
      'mean_rel_error', 'max_rel_error', 'norm_mean_abs_error'
    """
    pack = np.asarray(pack)
    times = np.asarray(times)

    # 1. Compute d(LinePack)/dt (shape: len(times))
    # np.gradient handles non-uniform time spacing
    try:
        pack_rate = np.gradient(pack, times)
    except Exception:
        # Fallback: finite diff (safe)
        dt = np.diff(times)
        dp = np.diff(pack)
        rate = np.empty_like(pack)
        rate[0] = dp[0] / (dt[0] if dt[0] != 0 else 1.0)
        rate[-1] = dp[-1] / (dt[-1] if dt[-1] != 0 else 1.0)
        if len(times) > 2:
            rate[1:-1] = (pack[2:] - pack[:-2]) / (times[2:] - times[:-2])
        pack_rate = rate

    # 2. Compute net flow (ṁ_in - ṁ_out) at each time point
    try:
        net_flow = np.array([
            float(boundary_conditions.inlet_flow_func(t) - boundary_conditions.outlet_flow_func(t))
            for t in times
        ])
    except Exception:
        # If BC functions fail, fallback to zeros and warn
        print("Warning: failed to evaluate boundary flow functions in compute_mass_conservation_error; using zeros.")
        net_flow = np.zeros_like(times, dtype=float)

    # 3. Compute error (absolute)
    error = pack_rate - net_flow

    # DEBUG: Log pack_rate vs net_flow for diagnosis
    if len(times) > 0:
        print(f"  [MASS_CONS_DEBUG] t=0: pack_rate={pack_rate[0]:.3f}, net_flow={net_flow[0]:.3f}, error={error[0]:.3f}")
        print(f"  [MASS_CONS_DEBUG] t=mid: pack_rate={pack_rate[len(times)//2]:.3f}, net_flow={net_flow[len(times)//2]:.3f}")
        print(f"  [MASS_CONS_DEBUG] t=end: pack_rate={pack_rate[-1]:.3f}, net_flow={net_flow[-1]:.3f}")
        print(f"  [MASS_CONS_DEBUG] pack total range: [{np.min(pack):.1f}, {np.max(pack):.1f}] kg")
        print(f"  [MASS_CONS_DEBUG] net_flow mean: {np.mean(net_flow):.3f} kg/s, integrated: {np.trapz(net_flow, times)/1000:.1f} tonnes")

    # 4. Relative error (%) per time step (safe divide)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_error = np.abs(error) / (np.abs(net_flow) + 1e-12) * 100.0

    # Clean up numeric issues: make sure arrays are finite and same length as times
    def safe_array(a, fallback):
        a = np.asarray(a)
        if a.shape != times.shape:
            return np.full_like(times, fallback, dtype=float)
        a = np.where(np.isfinite(a), a, fallback).astype(float)
        return a

    pack_rate = safe_array(pack_rate, 0.0)
    net_flow = safe_array(net_flow, 0.0)
    error = safe_array(error, 0.0)
    relative_error = safe_array(relative_error, 0.0)

    # Statistics (use finite values)
    finite_err = error[np.isfinite(error)]
    finite_rel = relative_error[np.isfinite(relative_error)]

    mean_abs_error = float(np.mean(np.abs(finite_err))) if finite_err.size else 0.0
    max_abs_error = float(np.max(np.abs(finite_err))) if finite_err.size else 0.0
    rms_error = float(np.sqrt(np.mean(finite_err**2))) if finite_err.size else 0.0

    mean_rel_error = float(np.mean(finite_rel)) if finite_rel.size else 0.0
    max_rel_error = float(np.max(finite_rel)) if finite_rel.size else 0.0

    # Normalized mean absolute error (as % of mean abs boundary flow) when sensible
    mean_abs_flow = np.mean(np.abs(net_flow))
    if mean_abs_flow < 1e-6:
        norm_mean_abs_error = mean_abs_error  # absolute error fallback
    else:
        norm_mean_abs_error = float(mean_abs_error / mean_abs_flow * 100.0)

    return {
        'pack_rate': pack_rate,                 # dM/dt [kg/s]
        'net_flow': net_flow,                   # ṁ_in - ṁ_out [kg/s]
        'error': error,                         # Absolute error [kg/s]
        'relative_error': relative_error,       # Relative error (%) per time step
        'mean_abs_error': mean_abs_error,       # mean absolute error [kg/s]
        'max_abs_error': max_abs_error,         # max absolute error [kg/s]
        'rms_error': rms_error,                 # RMS error [kg/s]
        'mean_rel_error': mean_rel_error,       # mean relative error (%)
        'max_rel_error': max_rel_error,         # max relative error (%)
        'norm_mean_abs_error': norm_mean_abs_error
    }

def run_pipeline_simulation(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    sim_config: SimulationConfig,
    data_files_config: DataFilesConfig,  # NEW PARAMETER
    inlet_schedule_override: Optional[dict] = None,
    outlet_schedule_override: Optional[dict] = None,
    inlet_temp_schedule_override: Optional[dict] = None,
    outlet_temp_schedule_override: Optional[dict] = None,
    boundary_conditions_override: Optional[BoundaryConditions] = None,
    kc_multiplier: float = 1.0,
    kc_model: Optional[dict] = None,
    drift_info: Optional[dict] = None,
    verbose: bool = True,
    progress_callback: Optional[Callable[[float], None]] = None,
    fixed_mass_flow: bool = False
) -> dict:
    """
    Main orchestration function for the complete transient pipeline simulation workflow.

    ALGORITHMIC WORKFLOW:
    ---------------------
    1. Pre-Processing: 
       - Load elevation profile (Δz) and initialize thermodynamic properties (ρ, μ).
       - Construct friction factor kernels incorporating fluid viscosity.
    2. Steady-State Initialization:
       - Solve the Boundary Value Problem (BVP) at t=0 using a spatial marching algorithm.
       - Ensures the transient solver begins from an equilibrium state, preventing 
         artificial numerical shocks.
    3. Boundary Condition Synthesis:
       - Interpolate user-defined mass flow and temperature schedules.
       - Inject artificial drift (mass imbalance) if requested for calibration studies.
    4. Time Integration:
       - Assemble the full ODE state vector y0 = [P_steady, m_steady].
       - March forward in time using adaptive step-size integration.
    5. Post-Processing:
       - Compute fluid inventory (Line Pack) by spatially integrating density.
       - Validate simulation fidelity via mass conservation analysis.

    Args:
        pipeline_config: Pipeline geometry and discretisation config.
        fluid_config: Target fluid composition and physical constraints.
        operating_cond: Steady-state baseline operational parameters.
        sim_config: ODE solver parameters (tolerances, duration).
        data_files_config: Paths to auxiliary data (elevation, property grids).
        ... (override flags and drift settings) ...
        
    Returns:
        dict: A comprehensive results payload containing spatiotemporal matrices of P, m, T, 
              alongside derived metrics (Line Pack, Mass Error) for the plotting engine.
    """

    # =========================================================================
    # STEP 0: Load external data files
    # =========================================================================
    if verbose:
        print("")
        print(f" LOADING EXTERNAL DATA FILES ".center(80, '━'))
    
    # Load elevation profile
    dz_array = load_elevation_profile(data_files_config, pipeline_config)
    pipeline_config.dz_array = dz_array  # Update config
    
    # Load gas properties from NPZ
    rho_func, drho_dp_func, viscosity_func = create_property_functions_from_npz(
        data_files_config,
        fluid_config
    )
    
    # Set viscosity function in fluid_config
    fluid_config.viscosity_func = viscosity_func
    
    # =========================================================================
    # STEP 2: Build friction factor function
    # =========================================================================
    friction_func = create_friction_factor_function(
        pipeline_config, fluid_config, rho_func, sim_config.use_lru_cache
    )

    # =========================================================================
    # STEP 3: Solve steady-state
    # =========================================================================
    if verbose:
        print("")
        print(f" SOLVING STEADY STATE ".center(80, '━'))

    p_steady = solve_steady_state(
        pipeline_config, fluid_config, operating_cond,
        rho_func, friction_func, fixed_mass_flow=fixed_mass_flow
    )

    if verbose:
        print(f"  Steady state solved:")
        print(f"  p_in={p_steady[0]/1e5:.2f} bar, p_out={p_steady[-1]/1e5:.2f} bar")
        print(f"  T_in={operating_cond.T_inlet:.2f} K, T_out={operating_cond.T_outlet:.2f} K")
        # Note: operating_cond.mass_flow is updated in-place
        print(f"  mass_flow={operating_cond.mass_flow:.4f} kg/s")

    # =========================================================================
    # STEP 4: Create transient boundary conditions
    # =========================================================================
    if verbose:
        print("")
        print(f" CREATING BOUNDARY CONDITIONS ".center(80, '━'))

    # Use default schedules if overrides are not provided
    
    if boundary_conditions_override is not None:
            print("  > Using provided BoundaryConditions override (e.g., Absolute Schedule).")
            boundary_conditions = boundary_conditions_override
            
            if drift_info and drift_info.get('enabled'):
                print(f"  > Drift Correction Active: {drift_info['value']:.4f} kg/s")
                print(f"  > Allocation Policy: {drift_info['policy'].capitalize()}")
    else:
        # This is all the previous logic, now in an 'else' block
        print("  > Using multiplier-based schedules.")
        # Default FLOW schedules
        inlet_schedule = inlet_schedule_override if inlet_schedule_override is not None else {
            'times_hr': np.array([0.0, 2.0, 6.0]),
            'multipliers': np.array([1.0, 0.7, 1.0]),
            'transition_time': 600.0 # 10 minutes
        }
        outlet_schedule = outlet_schedule_override if outlet_schedule_override is not None else {
            'times_hr': np.array([0.0, 6.0]),
            'multipliers': np.array([1.0, 1.2]),
            'transition_time': 1800.0 # 30 minutes
        }

        # Default TEMPERATURE schedules (constant at steady-state)
        inlet_temp_schedule = inlet_temp_schedule_override # Default is None (constant)
        outlet_temp_schedule = outlet_temp_schedule_override # Default is None (constant)

        if any(s is not None for s in [inlet_schedule_override, outlet_schedule_override,
                                      inlet_temp_schedule_override, outlet_temp_schedule_override]):
             print("  > Using provided multiplier/value schedules.")
        else:
             print("  > Using default internal schedules (flow changes, temp constant).")

        boundary_conditions = create_boundary_conditions_from_schedule(
            base_mass_flow=operating_cond.mass_flow,
            T_inlet_base=operating_cond.T_inlet,
            T_outlet_base= operating_cond.T_outlet,
            inlet_schedule=inlet_schedule,
            outlet_schedule=outlet_schedule,
            inlet_temp_schedule=inlet_temp_schedule,
            outlet_temp_schedule=outlet_temp_schedule
        )

    # Apply drift as a true boundary mass imbalance inside the engine so it cannot be bypassed.
    if drift_info and drift_info.get('enabled'):
        eps = float(drift_info.get('value', 0.0) or 0.0)
        policy = str(drift_info.get('policy', 'split'))
        inlet_raw = boundary_conditions.inlet_flow_func
        outlet_raw = boundary_conditions.outlet_flow_func

        # DEBUG: Verify raw boundary flows before drift
        print(f"  [DRIFT_DEBUG] BEFORE: inlet(0)={inlet_raw(0.0):.3f}, outlet(0)={outlet_raw(0.0):.3f}, net={inlet_raw(0.0)-outlet_raw(0.0):.3f}")
        if policy == 'inlet':
            inlet_corr = (lambda t, f=inlet_raw, e=eps: float(f(t)) - e)
            outlet_corr = outlet_raw
        elif policy == 'outlet':
            inlet_corr = inlet_raw
            outlet_corr = (lambda t, f=outlet_raw, e=eps: float(f(t)) + e)
        else:
            inlet_corr = (lambda t, f=inlet_raw, e=eps: float(f(t)) - 0.5 * e)
            outlet_corr = (lambda t, f=outlet_raw, e=eps: float(f(t)) + 0.5 * e)

        boundary_conditions = BoundaryConditions(
            inlet_flow_func=inlet_corr,
            outlet_flow_func=outlet_corr,
            Tinlet_func=boundary_conditions.Tinlet_func,
            Toutlet_func=boundary_conditions.Toutlet_func,
        )

        # DEBUG: Verify corrected boundary flows after drift
        print(f"  [DRIFT_DEBUG] AFTER:  inlet(0)={inlet_corr(0.0):.3f}, outlet(0)={outlet_corr(0.0):.3f}, net={inlet_corr(0.0)-outlet_corr(0.0):.3f}, eps={eps:.3f}")

    # =========================================================================
    # STEP 5: Setup initial conditions for ODE system
    # =========================================================================
    N = pipeline_config.n_nodes
    nM = N - 1

    # Initial pressure: steady-state profile
    p0 = p_steady.copy()

    # Initial mass flow: uniform steady-state flow
    try:
        m_in0 = float(boundary_conditions.inlet_flow_func(0.0))
        m_out0 = float(boundary_conditions.outlet_flow_func(0.0))
        m0_val = 0.5 * (m_in0 + m_out0)
        print(f"  [DRIFT_DEBUG] Initial m0: m_in0={m_in0:.3f}, m_out0={m_out0:.3f}, m0_val={m0_val:.3f}")
        if not np.isfinite(m0_val):
            raise ValueError("non-finite boundary flows")
        m0 = np.ones(nM) * float(m0_val)
    except Exception as e:
        print(f"  [DRIFT_DEBUG] Exception in m0 init: {e}, using operating.mass_flow={operating_cond.mass_flow:.3f}")
        m0 = np.ones(nM) * operating_cond.mass_flow

    # Concatenate into state vector y0 = [P_nodes, m_segments]
    y0 = np.concatenate([p0, m0])

    # =========================================================================
    # STEP 6: Create ODE system functions
    # =========================================================================
    capacitance_func = create_capacitance_function(pipeline_config, drho_dp_func, kc_multiplier, kc_model)
    
    if verbose:
        if kc_model:
            print(f"  > Applying Adaptive k_c model (Features: {list(kc_model.get('coefficients', {}).keys())})")
            print(f"  > Initial/Base k_c: {kc_model.get('k0_base', 1.0):.4f}")
        elif kc_multiplier != 1.0:
            print(f"  > Applying scalar k_c multiplier: {kc_multiplier:.4f}")

    # DEBUG: Verify boundary conditions passed to RHS
    print(f"  [DRIFT_DEBUG] RHS setup: inlet(0)={boundary_conditions.inlet_flow_func(0.0):.3f}, outlet(0)={boundary_conditions.outlet_flow_func(0.0):.3f}, net={boundary_conditions.inlet_flow_func(0.0)-boundary_conditions.outlet_flow_func(0.0):.3f}")

    rhs_func = create_rhs_function(
        pipeline_config, fluid_config, boundary_conditions,
        rho_func, friction_func, capacitance_func,
        kc_multiplier=kc_multiplier,
        kc_model=kc_model
    )

    # =========================================================================
    # STEP 7: Run transient simulation
    # =========================================================================
    if verbose:
        print("")
        print(f" RUNNING TRANSIENT SIMULATION ".center(80, '━'))
        print(f"  Simulation time: {sim_config.t_end/3600:.1f} hours")

    result = run_transient_simulation(rhs_func, y0, sim_config.t_end, sim_config, progress_callback)

    if verbose:
        print(f"  Simulation complete: {result['n_steps']} steps in {result['execution_time']:.2f} seconds")

    # =========================================================================
    # STEP 8: Post-process results
    # =========================================================================

    # Extract solution
    sol = result['solution']
    p_solution = sol.y[:N, :]
    m_solution = sol.y[N:, :]

    if verbose:
        print("")
        print(f" POST-PROCESSING RESULTS ".center(80, '━'))
        print("  Computing line pack (using variable temperature)...")

    pack = compute_line_pack(
        p_solution, sol.t, pipeline_config,
        fluid_config, rho_func, boundary_conditions,
        kc_multiplier=kc_multiplier,
        kc_model=kc_model
    )

    # Compute conservation error
    conservation = compute_mass_conservation_error(
        pack, sol.t, boundary_conditions
    )

    if verbose:
        print(f"\n  Mass Conservation Analysis:")
        print(f"    Mean abs error: {conservation['mean_abs_error']:.4f} kg/s")
        print(f"    Max abs error:  {conservation['max_abs_error']:.4f} kg/s")
        print(f"    Mean rel error: {conservation['mean_rel_error']:.4f}%")


    # Return all results
    return {
        'times': sol.t,
        'pressures': p_solution,
        'mass_flows': m_solution,
        'line_pack': pack,
        'p_steady': p_steady,
        'execution_time': result['execution_time'],
        'n_steps': result['n_steps'],
        'conservation': conservation,
        'functions': {
            'rho': rho_func,
            'drho_dp': drho_dp_func,
            'friction': friction_func
        },
        'boundaries': boundary_conditions,
        'config': {
            'pipeline': pipeline_config,
            'fluid': fluid_config,
            'operating': operating_cond,
            'simulation': sim_config
        }
    }

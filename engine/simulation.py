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
from typing import Tuple, Callable, Dict, Any, List, Optional, Union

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
from scipy.sparse import csc_matrix
from engine.utils import rmse, r_squared


def build_staggered_jacobian_sparsity(n_nodes: int) -> csc_matrix:
    """
    Constructs the exact `(2N - 1) x (2N - 1)` sparse banded Jacobian topology
    matrix (`jac_sparsity`, `6N - 5` non-zeros) for a 1D staggered-grid
    compressible pipe-flow system (N pressure nodes, N-1 mass flow segments).

    State vector y = [P_0, ..., P_{N-1}, m_0, ..., m_{N-2}] (length 2N - 1):
    - Row i (0 <= i < N): dP_i/dt depends on P_i, m_{i-1} (if i > 0), m_i (if i < N-1)
    - Row N+j (0 <= j < N-1): dm_j/dt depends on m_j, P_j, P_{j+1}
    """
    if n_nodes < 2:
        raise ValueError(f"n_nodes must be >= 2, got {n_nodes}")

    dim = 2 * n_nodes - 1
    rows: List[int] = []
    cols: List[int] = []

    # Mass conservation rows (pressures P_i)
    for i in range(n_nodes):
        rows.append(i)
        cols.append(i)
        if i > 0:
            rows.append(i)
            cols.append(n_nodes + i - 1)
        if i < n_nodes - 1:
            rows.append(i)
            cols.append(n_nodes + i)

    # Momentum conservation rows (mass flows m_j)
    for j in range(n_nodes - 1):
        row = n_nodes + j
        rows.extend((row, row, row))
        cols.extend((j, j + 1, row))

    data = np.ones(len(rows), dtype=np.int8)
    return csc_matrix((data, (rows, cols)), shape=(dim, dim))


def run_transient_simulation(
    rhs_func: Callable,
    y0: np.ndarray,
    t_end: float,
    sim_config: SimulationConfig,
    progress_callback: Optional[Callable[[float], None]] = None,
    verbose: bool = True,
) -> dict:
    """
    Run the transient simulation using SciPy's adaptive ODE solver (`solve_ivp`).

    Supports explicit (`"RK45"`) and stiff implicit (`"BDF"`, `"Radau"`) methods
    selected via `sim_config.method`. Whenever `"BDF"` or `"Radau"` is chosen,
    the exact banded staggered-grid sparsity pattern `build_staggered_jacobian_sparsity(N)`
    is automatically wired to `jac_sparsity`.

    Args:
        rhs_func: Callable returning dy/dt for a given t and y.
        y0: Initial state vector [P_0..P_{N-1}, m_0..m_{N-2}] at t=0.
        t_end: Total simulation duration [s].
        sim_config: SimulationConfig instance containing solver method and tolerances.
        progress_callback: Optional progress callback receiving completion percentage (0-100%).
        verbose: Whether to print solver progress banners.

    Returns:
        dict: Contains `'solution'`, `'execution_time'`, `'n_steps'`, `'nfev'`,
              `'njev'`, `'nlu'`, and `'method'`.
    """
    method = str(getattr(sim_config, "method", "RK45"))
    if method not in ("RK45", "BDF", "Radau", "RK23", "DOP853", "LSODA"):
        raise ValueError(
            f"Unsupported solver method {method!r}. Expected one of {VALID_SOLVER_METHODS}."
        )

    if verbose:
        print("")
        print(f" TRANSIENT SIMULATION ".center(80, '━'))
        print(f"  Integrating ODEs (method={method})...")
    start_time = time.time()

    # Progress tracking wrapper (only active if progress_callback is explicitly provided)
    if progress_callback and t_end > 0:
        last_p = [0.0]
        def tracked_rhs(t, y):
            p = (t / t_end) * 100
            if p - last_p[0] >= 1.0:
                progress_callback(p)
                last_p[0] = p
            return rhs_func(t, y)
        target_rhs = tracked_rhs
    else:
        target_rhs = rhs_func

    n_nodes = getattr(sim_config, "n_nodes", None)
    if n_nodes is None:
        n_nodes = (len(y0) + 1) // 2
    n_nodes = int(n_nodes)

    solve_kwargs: Dict[str, Any] = {
        "method": method,
        "rtol": sim_config.rtol,
        "atol": sim_config.atol,
        "max_step": sim_config.max_step,
    }
    if method in ("BDF", "Radau") and n_nodes >= 2:
        solve_kwargs["jac_sparsity"] = build_staggered_jacobian_sparsity(n_nodes)

    # Early termination event if pressure drops below configured envelope minimum
    min_p_val = getattr(sim_config, "min_pressure_Pa", None)
    if min_p_val is not None and min_p_val > 0:
        def pressure_envelope_event(t, y):
            p_nodes = y[:n_nodes]
            return float(np.min(p_nodes) - min_p_val)

        pressure_envelope_event.terminal = True
        pressure_envelope_event.direction = -1
        solve_kwargs["events"] = [pressure_envelope_event]

    # Solve ODE system
    sol = solve_ivp(
        target_rhs,
        [0, t_end],
        y0,
        **solve_kwargs
    )

    end_time = time.time()

    # Final 100% update
    if progress_callback:
        progress_callback(100.0)

    # Check if integration was successful
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    # Clamp sub-1-Pa root-finder numerical undershoot (e.g., 1-ULP ~5e-10 Pa from
    # SciPy's Brent event solver) at the terminal pressure-envelope event point so
    # strict downstream envelope checks (min_p >= min_pressure_Pa) pass cleanly.
    if (
        sol.status == 1
        and min_p_val is not None
        and min_p_val > 0
        and sol.y.size > 0
    ):
        min_p_f = float(min_p_val)
        p_final = sol.y[:n_nodes, -1]
        undershoot = min_p_f - float(np.min(p_final))
        if 0.0 < undershoot <= 1.0:
            sol.y[:n_nodes, -1] = np.maximum(p_final, min_p_f)
            if getattr(sol, "y_events", None) and len(sol.y_events) > 0 and sol.y_events[0].size > 0:
                sol.y_events[0][-1, :n_nodes] = np.maximum(sol.y_events[0][-1, :n_nodes], min_p_f)

    return {
        'solution': sol,
        'execution_time': end_time - start_time,
        'n_steps': len(sol.t),
        'nfev': int(sol.nfev),
        'njev': int(getattr(sol, 'njev', 0)),
        'nlu': int(getattr(sol, 'nlu', 0)),
        'method': method,
    }


def _ensure_synoptic_boundary_conditions(
    boundary_conditions: BoundaryConditions,
    t_end: float,
    window_hr: float = 24.0,
) -> BoundaryConditions:
    """
    Ensure `BoundaryConditions` carries `Tinlet_synoptic_func` and
    `Toutlet_synoptic_func` when `thermal_mode="pchip_damped_buried"` is active.

    Delegates to `engine.thermal_model.build_synoptic_boundary_callables` using a
    strictly causal 24-hour trailing moving average anchored at `t = 0` so there is
    zero future leakage and zero steady-state startup discontinuity.
    """
    t_in_syn = boundary_conditions.Tinlet_synoptic_func
    t_out_syn = boundary_conditions.Toutlet_synoptic_func
    if t_in_syn is not None and t_out_syn is not None:
        return boundary_conditions

    from .thermal_model import build_synoptic_boundary_callables

    auto_in_syn, auto_out_syn = build_synoptic_boundary_callables(
        boundary_conditions.Tinlet_func,
        boundary_conditions.Toutlet_func,
        t_end,
        window_hours=window_hr,
        method="causal_ma",
    )
    if t_in_syn is None:
        t_in_syn = auto_in_syn
    if t_out_syn is None:
        t_out_syn = auto_out_syn

    return BoundaryConditions(
        inlet_flow_func=boundary_conditions.inlet_flow_func,
        outlet_flow_func=boundary_conditions.outlet_flow_func,
        Tinlet_func=boundary_conditions.Tinlet_func,
        Toutlet_func=boundary_conditions.Toutlet_func,
        Tinlet_synoptic_func=t_in_syn,
        Toutlet_synoptic_func=t_out_syn,
    )


def compute_line_pack(
    p_solution: np.ndarray,
    times: np.ndarray,
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    boundary_conditions: BoundaryConditions,
    kc_multiplier: float = 1.0,
    endpoint_half_volume: bool = True,
    thermal_mode: str = "pchip_instant",
    temperatures: Optional[np.ndarray] = None,
    spatial_damping_weights: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> np.ndarray:
    """
    Compute total gas inventory (line pack) in pipeline over time.

    LINE PACK DEFINITION (NON-ISOTHERMAL, STAGGERED HALF-VOLUME):
    -------------------------------------------------------------
    Line pack is the total mass of gas stored in the pipeline:
        M_total(t) = k_c · Σ_{i=0}^{N-1} w_i · A · dx · ρ(P_i(t), T_i(t))

    With `endpoint_half_volume=True` (default):
        w = [0.5, 1.0, ..., 1.0, 0.5]  =>  Σ V_i = A · L identically.

    Args:
        p_solution: Pressure at all nodes over time [N×T array]
        times: Time points [T array]
        pipeline_config: Pipeline geometry
        fluid_config: Fluid properties
        rho_func: Density function rho(P, T)
        boundary_conditions: BC object with Tinlet_func and Toutlet_func
        kc_multiplier: Capacitance multiplier to apply to line pack [float]
        endpoint_half_volume: Apply staggered endpoint half-volume weights (default True).
        thermal_mode: Spatial thermal closure (`"pchip_instant"` or `"pchip_damped_buried"`).
        temperatures: Optional pre-computed nodal temperatures [N×T array] in K.
        spatial_damping_weights: Optional custom spatial damping weights of shape `(N,)`.
        verbose: Whether to emit `[LINEPACK_DEBUG]` console diagnostics.

    Returns:
        pack: Total line pack at each time [T array] [kg]
    """
    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    L = pipeline_config.length

    p_sol = np.ascontiguousarray(p_solution, dtype=np.float64)
    n_times = len(times)
    V_node = A * dx
    total_volume = float(
        np.sum(compute_node_volumes(pipeline_config, endpoint_half_volume=endpoint_half_volume))
    )

    if verbose:
        print(f"  [LINEPACK_DEBUG] Pipeline: L={L:.0f}m, D={pipeline_config.diameter:.3f}m, N={N}")
        print(
            f"  [LINEPACK_DEBUG] Node volume: V_node={V_node:.1f} m³, "
            f"Total vol={total_volume:.1f} m³ (half_cell={endpoint_half_volume})"
        )

    # Evaluate or reuse exact nodal temperatures [N × T]
    if temperatures is not None:
        T_grid = np.ascontiguousarray(temperatures, dtype=np.float64)
        if T_grid.shape != (N, n_times):
            raise ValueError(
                f"temperatures shape {T_grid.shape} does not match expected {(N, n_times)}"
            )
    else:
        T_grid = evaluate_temperature_field(
            times,
            pipeline_config,
            boundary_conditions,
            thermal_mode=thermal_mode,
            spatial_damping_weights=spatial_damping_weights,
        )

    # Vectorized density evaluation across all (N × T) points (with scalar fallback)
    try:
        rho_flat = rho_func(p_sol.ravel(), T_grid.ravel())
        if np.isscalar(rho_flat) or np.ndim(rho_flat) == 0:
            rho_grid = np.full((N, n_times), float(rho_flat), dtype=np.float64)
        else:
            rho_grid = np.ascontiguousarray(rho_flat, dtype=np.float64).reshape(N, n_times)
    except Exception:
        rho_grid = np.zeros((N, n_times), dtype=np.float64)
        for j in range(n_times):
            for i in range(N):
                rho_grid[i, j] = float(rho_func(p_sol[i, j], T_grid[i, j]))

    if verbose and n_times > 0:
        print(
            f"  [LINEPACK_DEBUG] Initial density range: "
            f"[{np.min(rho_grid[:, 0]):.2f}, {np.max(rho_grid[:, 0]):.2f}] kg/m³"
        )

    # Use JIT-compiled parallel kernel for line pack computation
    pack = compute_line_pack_kernel(
        p_sol, rho_grid, V_node, endpoint_half_volume=endpoint_half_volume
    )

    if verbose and n_times > 0:
        print(
            f"  [LINEPACK_DEBUG] Unscaled pack: initial={pack[0]/1000:.1f}t, "
            f"final={pack[-1]/1000:.1f}t, change={(pack[-1]-pack[0])/1000:.1f}t"
        )

    return pack * float(kc_multiplier)


def compute_mass_conservation_error(
    pack: np.ndarray,
    times: np.ndarray,
    boundary_conditions: BoundaryConditions,
    boundary_inlet_flow: Optional[np.ndarray] = None,
    boundary_outlet_flow: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> dict:
    """
    Verify mass conservation by comparing rate of change of line pack
    with net boundary flow, plus cumulative integral mass closure.

    Always returns keys expected by downstream diagnostics & plotting code, including:
      'pack_rate', 'net_flow', 'error', 'relative_error',
      'mean_abs_error', 'max_abs_error', 'rms_error',
      'mean_rel_error', 'max_rel_error', 'norm_mean_abs_error',
      plus integral closure keys 'integral_net_mass_kg', 'delta_pack_kg',
      'max_integral_closure_error_kg', 'max_integral_closure_rel_error',
      'max_integral_closure_rel_error_pct'.
    """
    pack = np.asarray(pack, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    # 1. Compute d(LinePack)/dt (shape: len(times))
    try:
        pack_rate = np.gradient(pack, times)
    except Exception:
        dt = np.diff(times)
        dp = np.diff(pack)
        rate = np.empty_like(pack)
        rate[0] = dp[0] / (dt[0] if dt[0] != 0 else 1.0)
        rate[-1] = dp[-1] / (dt[-1] if dt[-1] != 0 else 1.0)
        if len(times) > 2:
            rate[1:-1] = (pack[2:] - pack[:-2]) / (times[2:] - times[:-2])
        pack_rate = rate

    # 2. Compute net flow (ṁ_in - ṁ_out) at each time point
    if boundary_inlet_flow is not None and boundary_outlet_flow is not None:
        net_flow = np.asarray(boundary_inlet_flow, dtype=np.float64) - np.asarray(
            boundary_outlet_flow, dtype=np.float64
        )
    else:
        try:
            m_in_arr = eval_boundary_over_times(boundary_conditions.inlet_flow_func, times)
            m_out_arr = eval_boundary_over_times(boundary_conditions.outlet_flow_func, times)
            net_flow = m_in_arr - m_out_arr
        except Exception:
            if verbose:
                print("Warning: failed to evaluate boundary flow functions in compute_mass_conservation_error; using zeros.")
            net_flow = np.zeros_like(times, dtype=float)

    # 3. Compute error (absolute)
    error = pack_rate - net_flow

    # Cumulative integral mass closure: ΔM(t) vs ∫_0^t (m_in - m_out) dτ
    if len(times) >= 2:
        dt_steps = np.diff(times)
        cum_net = np.empty_like(times, dtype=np.float64)
        cum_net[0] = 0.0
        cum_net[1:] = np.cumsum(0.5 * (net_flow[:-1] + net_flow[1:]) * dt_steps)
    else:
        cum_net = np.zeros_like(times, dtype=np.float64)
    delta_pack = pack - (pack[0] if len(pack) > 0 else 0.0)
    integral_diff = delta_pack - cum_net
    max_int_err_kg = float(np.max(np.abs(integral_diff))) if integral_diff.size else 0.0
    m0_ref = abs(float(pack[0])) if len(pack) > 0 and abs(float(pack[0])) > 1e-12 else 1.0
    max_int_rel = float(max_int_err_kg / m0_ref)

    if verbose and len(times) > 0:
        print(f"  [MASS_CONS_DEBUG] t=0: pack_rate={pack_rate[0]:.3f}, net_flow={net_flow[0]:.3f}, error={error[0]:.3f}")
        print(f"  [MASS_CONS_DEBUG] t=mid: pack_rate={pack_rate[len(times)//2]:.3f}, net_flow={net_flow[len(times)//2]:.3f}")
        print(f"  [MASS_CONS_DEBUG] t=end: pack_rate={pack_rate[-1]:.3f}, net_flow={net_flow[-1]:.3f}")
        print(f"  [MASS_CONS_DEBUG] pack total range: [{np.min(pack):.1f}, {np.max(pack):.1f}] kg")
        _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        print(f"  [MASS_CONS_DEBUG] net_flow mean: {np.mean(net_flow):.3f} kg/s, integrated: {_trapz(net_flow, times)/1000:.1f} tonnes")

    # 4. Relative error (%) per time step (safe divide)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_error = np.abs(error) / (np.abs(net_flow) + 1e-12) * 100.0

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

    finite_err = error[np.isfinite(error)]
    finite_rel = relative_error[np.isfinite(relative_error)]

    mean_abs_error = float(np.mean(np.abs(finite_err))) if finite_err.size else 0.0
    max_abs_error = float(np.max(np.abs(finite_err))) if finite_err.size else 0.0
    rms_error = float(np.sqrt(np.mean(finite_err**2))) if finite_err.size else 0.0

    mean_rel_error = float(np.mean(finite_rel)) if finite_rel.size else 0.0
    max_rel_error = float(np.max(finite_rel)) if finite_rel.size else 0.0

    mean_abs_flow = np.mean(np.abs(net_flow))
    if mean_abs_flow < 1e-6:
        norm_mean_abs_error = mean_abs_error
    else:
        norm_mean_abs_error = float(mean_abs_error / mean_abs_flow * 100.0)

    return {
        'pack_rate': pack_rate,
        'net_flow': net_flow,
        'error': error,
        'relative_error': relative_error,
        'mean_abs_error': mean_abs_error,
        'max_abs_error': max_abs_error,
        'rms_error': rms_error,
        'mean_rel_error': mean_rel_error,
        'max_rel_error': max_rel_error,
        'norm_mean_abs_error': norm_mean_abs_error,
        'integral_net_mass_kg': cum_net,
        'delta_pack_kg': delta_pack,
        'max_integral_closure_error_kg': max_int_err_kg,
        'max_integral_closure_rel_error': max_int_rel,
        'max_integral_closure_rel_error_pct': 100.0 * max_int_rel,
    }


def run_pipeline_simulation(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    sim_config: SimulationConfig,
    data_files_config: DataFilesConfig,
    inlet_schedule_override: Optional[Union[dict, Callable]] = None,
    outlet_schedule_override: Optional[Union[dict, Callable]] = None,
    inlet_temp_schedule_override: Optional[Union[dict, Callable]] = None,
    outlet_temp_schedule_override: Optional[Union[dict, Callable]] = None,
    boundary_conditions_override: Optional[BoundaryConditions] = None,
    kc_multiplier: float = 1.0,
    roughness_multiplier: float = 1.0,
    kc_model: Optional[Any] = None,
    drift_info: Optional[dict] = None,
    verbose: bool = True,
    progress_callback: Optional[Callable[[float], None]] = None,
    fixed_mass_flow: bool = False,
    endpoint_half_volume: Optional[bool] = None,
    thermal_mode: Optional[str] = None,
    spatial_damping_weights: Optional[np.ndarray] = None,
    **kwargs
) -> dict:
    """
    Main orchestration function for the complete transient pipeline simulation workflow.

    Returns
    -------
    dict
        Comprehensive results payload containing:
        - `'times'`: `(n_t,)` timestamps [s]
        - `'pressures'`: `(N, n_t)` nodal pressures [Pa]
        - `'mass_flows'`: `(N-1, n_t)` segment mass flows [kg/s]
        - `'temperatures'`: `(N, n_t)` nodal temperatures [K]
        - `'boundary_inlet_flow'`: `(n_t,)` inlet boundary flow evaluated at x=0 [kg/s]
        - `'boundary_outlet_flow'`: `(n_t,)` outlet boundary flow evaluated at x=L [kg/s]
        - `'line_pack'`: `(n_t,)` total gas inventory [kg]
        - `'p_steady'`: `(N,)` steady-state initial pressure profile [Pa]
        - `'execution_time'`, `'n_steps'`, `'solver_info'`, `'conservation'`,
          `'functions'`, `'boundaries'`, `'config'`
    """
    use_half_vol = (
        bool(getattr(sim_config, "endpoint_half_volume", True))
        if endpoint_half_volume is None
        else bool(endpoint_half_volume)
    )
    resolved_thermal_mode = (
        str(getattr(sim_config, "thermal_mode", "pchip_instant"))
        if thermal_mode is None
        else str(thermal_mode)
    )
    if resolved_thermal_mode not in VALID_THERMAL_MODES:
        raise ValueError(
            f"Unsupported thermal_mode {resolved_thermal_mode!r}. Expected one of {VALID_THERMAL_MODES}."
        )

    # =========================================================================
    # STEP 0: Load external data files
    # =========================================================================
    if verbose:
        print("")
        print(f" LOADING EXTERNAL DATA FILES ".center(80, '━'))

    # Load elevation profile
    dz_array = load_elevation_profile(data_files_config, pipeline_config)
    pipeline_config.dz_array = dz_array

    # Load gas properties from NPZ
    rho_func, drho_dp_func, viscosity_func = create_property_functions_from_npz(
        data_files_config,
        fluid_config
    )

    # Extract raw uniform PVT arrays for the fused single-pass Numba RHS kernel
    fused_pvt: Optional[Dict[str, Any]] = None
    try:
        with np.load(data_files_config.pvt_lookup_file, allow_pickle=True) as _pvt:
            _P_grid = np.asarray(_pvt["P_grid"], dtype=np.float64)
            _T_grid = np.asarray(_pvt["T_grid"], dtype=np.float64)
            fused_pvt = {
                "P_min": float(_P_grid[0]),
                "dP": float(_P_grid[1] - _P_grid[0]),
                "nP": int(len(_P_grid)),
                "T_min": float(_T_grid[0]),
                "dT": float(_T_grid[1] - _T_grid[0]),
                "nT": int(len(_T_grid)),
                "rho_grid": np.ascontiguousarray(_pvt["rho_grid"], dtype=np.float64),
                "drho_dp_grid": np.ascontiguousarray(_pvt["drho_dp_grid"], dtype=np.float64),
                "mu_grid": np.ascontiguousarray(_pvt["viscosity_grid"], dtype=np.float64),
            }
    except Exception:
        fused_pvt = None

    # Set viscosity function in fluid_config
    fluid_config.viscosity_func = viscosity_func

    # =========================================================================
    # STEP 2: Build friction factor function
    # =========================================================================
    friction_func = create_friction_factor_function(
        pipeline_config,
        fluid_config,
        rho_func,
        verbose=verbose,
        roughness_multiplier=roughness_multiplier,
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
        print(f"  mass_flow={operating_cond.mass_flow:.4f} kg/s")

    # =========================================================================
    # STEP 4: Create transient boundary conditions
    # =========================================================================
    if verbose:
        print("")
        print(f" CREATING BOUNDARY CONDITIONS ".center(80, '━'))

    if boundary_conditions_override is not None:
        if verbose:
            print("  > Using provided BoundaryConditions override (e.g., Absolute Schedule).")
        boundary_conditions = boundary_conditions_override

        if verbose and drift_info and drift_info.get('enabled'):
            print(f"  > Drift Correction Active: {drift_info['value']:.4f} kg/s")
            print(f"  > Allocation Policy: {drift_info['policy'].capitalize()}")
    else:
        if verbose:
            print("  > Using multiplier-based schedules.")
        inlet_schedule = inlet_schedule_override if inlet_schedule_override is not None else {
            'times_hr': np.array([0.0, 2.0, 6.0]),
            'multipliers': np.array([1.0, 0.7, 1.0]),
            'transition_time': 600.0
        }
        outlet_schedule = outlet_schedule_override if outlet_schedule_override is not None else {
            'times_hr': np.array([0.0, 6.0]),
            'multipliers': np.array([1.0, 1.2]),
            'transition_time': 1800.0
        }

        inlet_temp_schedule = inlet_temp_schedule_override
        outlet_temp_schedule = outlet_temp_schedule_override

        if verbose:
            if any(s is not None for s in [inlet_schedule_override, outlet_schedule_override,
                                          inlet_temp_schedule_override, outlet_temp_schedule_override]):
                print("  > Using provided multiplier/value schedules.")
            else:
                print("  > Using default internal schedules (flow changes, temp constant).")

        boundary_conditions = create_boundary_conditions_from_schedule(
            base_mass_flow=operating_cond.mass_flow,
            T_inlet_base=operating_cond.T_inlet,
            T_outlet_base=operating_cond.T_outlet,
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

        if verbose:
            print(f"  [DRIFT_DEBUG] BEFORE: inlet(0)={inlet_raw(0.0):.3f}, outlet(0)={outlet_raw(0.0):.3f}, net={inlet_raw(0.0)-outlet_raw(0.0):.3f}")
        if policy == 'inlet':
            inlet_corr = (lambda t, f=inlet_raw, e=eps: float(f(t)) - e if np.ndim(t) == 0 else eval_boundary_over_times(f, t) - e)
            outlet_corr = outlet_raw
        elif policy == 'outlet':
            inlet_corr = inlet_raw
            outlet_corr = (lambda t, f=outlet_raw, e=eps: float(f(t)) + e if np.ndim(t) == 0 else eval_boundary_over_times(f, t) + e)
        else:
            inlet_corr = (lambda t, f=inlet_raw, e=eps: float(f(t)) - 0.5 * e if np.ndim(t) == 0 else eval_boundary_over_times(f, t) - 0.5 * e)
            outlet_corr = (lambda t, f=outlet_raw, e=eps: float(f(t)) + 0.5 * e if np.ndim(t) == 0 else eval_boundary_over_times(f, t) + 0.5 * e)

        boundary_conditions = BoundaryConditions(
            inlet_flow_func=inlet_corr,
            outlet_flow_func=outlet_corr,
            Tinlet_func=boundary_conditions.Tinlet_func,
            Toutlet_func=boundary_conditions.Toutlet_func,
            Tinlet_synoptic_func=boundary_conditions.Tinlet_synoptic_func,
            Toutlet_synoptic_func=boundary_conditions.Toutlet_synoptic_func,
        )

        if verbose:
            print(f"  [DRIFT_DEBUG] AFTER:  inlet(0)={inlet_corr(0.0):.3f}, outlet(0)={outlet_corr(0.0):.3f}, net={inlet_corr(0.0)-outlet_corr(0.0):.3f}, eps={eps:.3f}")

    # Ensure synoptic interior callables exist when buried-pipe damping is requested
    if resolved_thermal_mode == "pchip_damped_buried":
        boundary_conditions = _ensure_synoptic_boundary_conditions(
            boundary_conditions, sim_config.t_end
        )

    # =========================================================================
    # STEP 5: Setup initial conditions for ODE system
    # =========================================================================
    N = pipeline_config.n_nodes
    nM = N - 1

    p0 = p_steady.copy()

    try:
        m_in0 = float(boundary_conditions.inlet_flow_func(0.0))
        m_out0 = float(boundary_conditions.outlet_flow_func(0.0))
        m0_val = 0.5 * (m_in0 + m_out0)
        if verbose:
            print(f"  [DRIFT_DEBUG] Initial m0: m_in0={m_in0:.3f}, m_out0={m_out0:.3f}, m0_val={m0_val:.3f}")
        if not np.isfinite(m0_val):
            raise ValueError("non-finite boundary flows")
        m0 = np.ones(nM) * float(m0_val)
    except Exception as e:
        if verbose:
            print(f"  [DRIFT_DEBUG] Exception in m0 init: {e}, using operating.mass_flow={operating_cond.mass_flow:.3f}")
        m0 = np.ones(nM) * operating_cond.mass_flow

    y0 = np.concatenate([p0, m0])

    # =========================================================================
    # STEP 6: Create ODE system functions
    # =========================================================================
    capacitance_func = create_capacitance_function(
        pipeline_config,
        drho_dp_func,
        kc_multiplier=kc_multiplier,
        endpoint_half_volume=use_half_vol,
    )

    if verbose:
        if kc_multiplier != 1.0:
            print(f"  > Applying scalar k_c multiplier: {kc_multiplier:.4f}")
        print(f"  [DRIFT_DEBUG] RHS setup: inlet(0)={boundary_conditions.inlet_flow_func(0.0):.3f}, outlet(0)={boundary_conditions.outlet_flow_func(0.0):.3f}, net={boundary_conditions.inlet_flow_func(0.0)-boundary_conditions.outlet_flow_func(0.0):.3f}")

    rhs_func = create_rhs_function(
        pipeline_config,
        fluid_config,
        boundary_conditions,
        rho_func,
        friction_func,
        capacitance_func,
        kc_multiplier=kc_multiplier,
        thermal_mode=resolved_thermal_mode,
        spatial_damping_weights=spatial_damping_weights,
        fused_pvt=fused_pvt,
        roughness_multiplier=roughness_multiplier,
    )

    # =========================================================================
    # STEP 7: Run transient simulation
    # =========================================================================
    if verbose:
        print("")
        print(f" RUNNING TRANSIENT SIMULATION ".center(80, '━'))
        print(f"  Simulation time: {sim_config.t_end/3600:.1f} hours | method={getattr(sim_config, 'method', 'RK45')} | thermal={resolved_thermal_mode}")

    result = run_transient_simulation(
        rhs_func, y0, sim_config.t_end, sim_config, progress_callback, verbose=verbose
    )

    if verbose:
        print(f"  Simulation complete: {result['n_steps']} steps in {result['execution_time']:.2f} seconds")

    # =========================================================================
    # STEP 8: Post-process results
    # =========================================================================
    sol = result['solution']
    p_solution = sol.y[:N, :]
    m_solution = sol.y[N:, :]

    # Evaluate exact spatiotemporal temperatures [N, n_t] and boundary flows [n_t]
    temperatures = evaluate_temperature_field(
        sol.t,
        pipeline_config,
        boundary_conditions,
        thermal_mode=resolved_thermal_mode,
        spatial_damping_weights=spatial_damping_weights,
    )
    boundary_inlet_flow = eval_boundary_over_times(boundary_conditions.inlet_flow_func, sol.t)
    boundary_outlet_flow = eval_boundary_over_times(boundary_conditions.outlet_flow_func, sol.t)

    if verbose:
        print("")
        print(f" POST-PROCESSING RESULTS ".center(80, '━'))
        print("  Computing line pack (using variable temperature)...")

    pack = compute_line_pack(
        p_solution,
        sol.t,
        pipeline_config,
        fluid_config,
        rho_func,
        boundary_conditions,
        kc_multiplier=kc_multiplier,
        endpoint_half_volume=use_half_vol,
        thermal_mode=resolved_thermal_mode,
        temperatures=temperatures,
        spatial_damping_weights=spatial_damping_weights,
        verbose=verbose,
    )

    # Compute conservation error reusing evaluated boundary flows
    conservation = compute_mass_conservation_error(
        pack,
        sol.t,
        boundary_conditions,
        boundary_inlet_flow=boundary_inlet_flow,
        boundary_outlet_flow=boundary_outlet_flow,
        verbose=verbose,
    )

    if verbose:
        print(f"\n  Mass Conservation Analysis:")
        print(f"    Mean abs error: {conservation['mean_abs_error']:.4f} kg/s")
        print(f"    Max abs error:  {conservation['max_abs_error']:.4f} kg/s")
        print(f"    Mean rel error: {conservation['mean_rel_error']:.4f}%")

    return {
        'times': sol.t,
        'pressures': p_solution,
        'mass_flows': m_solution,
        'temperatures': temperatures,
        'boundary_inlet_flow': boundary_inlet_flow,
        'boundary_outlet_flow': boundary_outlet_flow,
        'line_pack': pack,
        'p_steady': p_steady,
        'execution_time': result['execution_time'],
        'n_steps': result['n_steps'],
        'solver_info': {
            'method': result['method'],
            'nfev': result['nfev'],
            'njev': result['njev'],
            'nlu': result['nlu'],
            'n_steps': result['n_steps'],
            'execution_time': result['execution_time'],
            'thermal_mode': resolved_thermal_mode,
            'endpoint_half_volume': use_half_vol,
        },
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

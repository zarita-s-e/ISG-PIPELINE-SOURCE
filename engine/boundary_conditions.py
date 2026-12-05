r"""

This module acts as the translation layer between discrete user-defined schedules 
in the UI and the continuous differential functions required by the ODE solver.

Context:
Differential solvers (like RK45) require continuous inputs to calculate 
derivatives. Instantaneous "step" changes in boundary mass flows or temperatures 
introduce infinite derivatives, causing the solver to stall, reduce step-size to 
near-zero, or diverge entirely due to numerical shocks. 
To preserve mathematical stability, we interpolate the discrete schedules into 
smooth "ramped" transitions over a short user-defined transition time.
===============================================================================
"""
from bisect import bisect_right
import numpy as np
from scipy.interpolate import CubicSpline, PPoly, interp1d
from typing import Callable, Optional, Tuple, Union
from engine.data_structures import BoundaryConditions

_SCALAR_TYPES = (int, float, np.floating, np.integer)


def _make_fast_pwl_callable(time_points_sec: list, values: list) -> Callable:
    """
    Build a fast piecewise-linear scalar/array callable matching
    `scipy.interpolate.interp1d(..., kind='linear', bounds_error=False,
    fill_value=(v[0], v[-1]))` (including stable sorting of overlapping/
    non-monotonic knot times via mergesort) without per-call SciPy overhead.
    """
    t_arr = np.asarray(time_points_sec, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    if t_arr.size > 1 and np.any(np.diff(t_arr) < 0.0):
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        v_arr = v_arr[order]
    t_list = t_arr.tolist()
    v_list = v_arr.tolist()
    n_pts = len(t_list)
    t_first = t_list[0]
    t_last = t_list[-1]
    v_first = v_list[0]
    v_last = v_list[-1]

    def bc_function(t):
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            tf = float(t)
            if tf <= t_first:
                return v_first
            if tf >= t_last:
                return v_last
            idx = bisect_right(t_list, tf) - 1
            if idx < 0:
                return v_first
            if idx >= n_pts - 1:
                return v_last
            t0 = t_list[idx]
            t1 = t_list[idx + 1]
            v0 = v_list[idx]
            v1 = v_list[idx + 1]
            if t1 <= t0 or v1 == v0:
                return v0
            return v0 + (v1 - v0) * ((tf - t0) / (t1 - t0))
        return np.asarray(np.interp(np.asarray(t, dtype=np.float64), t_arr, v_arr), dtype=np.float64)

    return bc_function


def create_step_boundary_condition(
    base_value: float,
    schedule_times_hr: np.ndarray,
    schedule_multipliers: np.ndarray,
    transition_time: float = 1800.0,
    bc_type: str = "outlet"
) -> Callable:
    """
    Constructs a continuous piece-wise linear interpolation function for 
    mass flow boundary schedules.

    This maps scheduled step-changes (e.g., valve closure, compressor trip) 
    into ramped mathematical functions. 

    Parameters
    ----------
    base_value : float
        The reference steady-state flow rate [kg/s].
    schedule_times_hr : np.ndarray
        Array of chronological event trigger times [hours].
    schedule_multipliers : np.ndarray
        Array of multipliers applied to the base_value at each event time.
    transition_time : float or np.ndarray, optional
        Duration over which the flow transitions from the old state to the 
        new state [s]. Defaults to 1800s (30 minutes). Can be an array for 
        custom transition times per event.
    bc_type : str, optional
        Logging identifier, e.g., "inlet" or "outlet".

    Returns
    -------
    Callable
        A continuous function f(t) returning the mass flow [kg/s] at simulation time t [s].
    """
    print(f"  > {bc_type.capitalize()} Flow BC: {base_value:.2f} kg/s (base) | {len(schedule_times_hr)} schedule points")

    time_points_sec = []
    flow_values = []

    current_val = schedule_multipliers[0] * base_value

    for i in range(len(schedule_times_hr)):
        t_start = schedule_times_hr[i] * 3600
        new_val = schedule_multipliers[i] * base_value

        if isinstance(transition_time, (np.ndarray, list)):
            t_trans = float(transition_time[i])
        else:
            t_trans = float(transition_time)

        # Flat segment prior to transition
        time_points_sec.append(t_start)
        flow_values.append(current_val)

        # Sloped segment defining the numerical ramp
        t_end = t_start + t_trans
        time_points_sec.append(t_end)
        flow_values.append(new_val)

        current_val = new_val

    # Constant extrapolation to infinity
    time_points_sec.append(1e10)
    flow_values.append(current_val)

    return _make_fast_pwl_callable(time_points_sec, flow_values)


def create_temperature_boundary_condition(
    schedule_times_hr: np.ndarray,
    schedule_values: np.ndarray,
    transition_time: float = 1800.0,
    bc_type: str = "outlet"
) -> Callable:
    """
    Constructs a continuous piece-wise linear interpolation function for 
    temperature boundary schedules.

    Parameters
    ----------
    schedule_times_hr : np.ndarray
        Array of chronological event trigger times [hours].
    schedule_values : np.ndarray
        Array of absolute target temperatures [K] at each event time.
    transition_time : float or np.ndarray, optional
        Duration over which the temperature transitions [s].
    bc_type : str, optional
        Logging identifier.

    Returns
    -------
    Callable
        A continuous function f(t) returning the temperature [K] at simulation time t [s].
    """
    print(f"  > {bc_type.capitalize()} Temperature BC: {len(schedule_times_hr)} schedule points")

    time_points_sec = []
    temp_values = []

    current_val = schedule_values[0]

    for i in range(len(schedule_times_hr)):
        t_start = schedule_times_hr[i] * 3600
        new_val = schedule_values[i]

        if isinstance(transition_time, (np.ndarray, list)):
            t_trans = float(transition_time[i])
        else:
            t_trans = float(transition_time)

        time_points_sec.append(t_start)
        temp_values.append(current_val)

        t_end = t_start + t_trans
        time_points_sec.append(t_end)
        temp_values.append(new_val)

        current_val = new_val

    time_points_sec.append(1e10)
    temp_values.append(current_val)

    return _make_fast_pwl_callable(time_points_sec, temp_values)


def wrap_temperature_callable(
    func: Callable,
    t_bounds: Optional[Tuple[float, float]] = None,
    clamp: bool = True,
    bc_type: str = "temperature",
) -> Callable:
    """
    Wrap a `CubicSpline`, `PPoly`, or arbitrary Python callable `T(t)` [K] into
    a solver-safe continuous boundary function.

    - Returns a plain Python `float` when called with scalar `t` (fast ODE RHS path).
    - Supports 1-D NumPy array `t` for fast vectorized post-processing.
    - When `clamp=True` and domain bounds are available (either supplied via
      `t_bounds` or inferred from `func.x` on a SciPy spline), clamps queries to
      `[t_min, t_max]` so adaptive solver overshoot steps never produce NaN or
      divergent polynomial extrapolation.
    """
    if not callable(func):
        raise TypeError(f"{bc_type} boundary condition must be callable, got {type(func)!r}")

    inferred_bounds = t_bounds
    if inferred_bounds is None and isinstance(func, PPoly) and func.x.size >= 1:
        inferred_bounds = (float(func.x[0]), float(func.x[-1]))
    elif inferred_bounds is None and hasattr(func, "t_bounds"):
        tb = getattr(func, "t_bounds")
        if tb is not None and len(tb) == 2:
            inferred_bounds = (float(tb[0]), float(tb[1]))

    if clamp and inferred_bounds is not None:
        t_min, t_max = float(inferred_bounds[0]), float(inferred_bounds[1])

        def bc_function(t):
            if np.ndim(t) == 0:
                tf = float(t)
                if tf < t_min:
                    tf = t_min
                elif tf > t_max:
                    tf = t_max
                return float(func(tf))
            t_arr = np.clip(np.asarray(t, dtype=np.float64), t_min, t_max)
            try:
                vals = func(t_arr)
                if np.ndim(vals) == 0:
                    return np.full(t_arr.shape, float(vals), dtype=np.float64)
                vals_arr = np.asarray(vals, dtype=np.float64)
                if vals_arr.shape == t_arr.shape:
                    return vals_arr
            except Exception:
                pass
            return np.array([float(func(float(ti))) for ti in t_arr], dtype=np.float64)

        bc_function.t_bounds = (t_min, t_max)
    else:
        def bc_function(t):
            if np.ndim(t) == 0:
                return float(func(float(t)))
            t_arr = np.asarray(t, dtype=np.float64)
            try:
                vals = func(t_arr)
                if np.ndim(vals) == 0:
                    return np.full(t_arr.shape, float(vals), dtype=np.float64)
                vals_arr = np.asarray(vals, dtype=np.float64)
                if vals_arr.shape == t_arr.shape:
                    return vals_arr
            except Exception:
                pass
            return np.array([float(func(float(ti))) for ti in t_arr], dtype=np.float64)

    if isinstance(func, PPoly):
        bc_function.spline = func
    elif hasattr(func, "spline"):
        bc_function.spline = getattr(func, "spline")
    return bc_function


def create_spline_temperature_boundary_condition(
    times_sec: np.ndarray,
    values_K: np.ndarray,
    bc_type: str = "outlet",
    clamp: bool = True,
    bc_spline_type: str = "not-a-knot",
) -> Callable:
    """
    Construct a C^2-smooth `CubicSpline` temperature boundary callable T(t) [K]
    over timestamps `times_sec` [s] with safe endpoint clamping.
    """
    t_arr = np.asarray(times_sec, dtype=np.float64).ravel()
    v_arr = np.asarray(values_K, dtype=np.float64).ravel()
    if t_arr.size == 0 or t_arr.size != v_arr.size:
        raise ValueError(
            f"times_sec (len={t_arr.size}) and values_K (len={v_arr.size}) must be non-empty and equal length."
        )
    if t_arr.size == 1:
        return create_constant_temperature_boundary_condition(float(v_arr[0]), bc_type)
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("times_sec must be strictly increasing for spline interpolation.")

    if t_arr.size == 2:
        interp_fn = interp1d(
            t_arr,
            v_arr,
            kind="linear",
            bounds_error=False,
            fill_value=(float(v_arr[0]), float(v_arr[-1])),
        )
        return wrap_temperature_callable(
            interp_fn,
            t_bounds=(float(t_arr[0]), float(t_arr[-1])),
            clamp=clamp,
            bc_type=bc_type,
        )

    cs = CubicSpline(t_arr, v_arr, bc_type=bc_spline_type, extrapolate=True)
    return wrap_temperature_callable(
        cs,
        t_bounds=(float(t_arr[0]), float(t_arr[-1])),
        clamp=clamp,
        bc_type=bc_type,
    )


def eval_boundary_over_times(func: Callable, times: np.ndarray) -> np.ndarray:
    """
    Evaluate any scalar or vectorized boundary callable `f(t)` cleanly over a
    1-D timestamp array `times`, returning a contiguous `float64` array of shape `(len(times),)`.
    """
    t_arr = np.asarray(times, dtype=np.float64).ravel()
    if t_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    try:
        vals = func(t_arr)
        if np.ndim(vals) == 0:
            return np.full(t_arr.shape, float(vals), dtype=np.float64)
        vals_arr = np.asarray(vals, dtype=np.float64)
        if vals_arr.shape == t_arr.shape:
            return np.ascontiguousarray(vals_arr, dtype=np.float64)
    except Exception:
        pass
    return np.array([float(func(float(t))) for t in t_arr], dtype=np.float64)


def create_constant_boundary_condition(value: float, bc_type: str = "unknown") -> Callable:
    """Creates a time-invariant (constant) flow boundary condition function."""
    print(f"  > {bc_type.capitalize()} Flow BC: {value:.2f} kg/s (constant)")

    def bc_function(t: float) -> float:
        return value

    return bc_function


def create_constant_temperature_boundary_condition(value: float, bc_type: str = "unknown") -> Callable:
    """Creates a time-invariant (constant) temperature boundary condition function."""
    print(f"  > {bc_type.capitalize()} Temperature BC: {value:.1f} K (constant)")

    def bc_function(t: float) -> float:
        return value

    return bc_function


def create_shutoff_boundary_condition(
    shutoff_time: float,
    initial_value: float,
    bc_type: str = "unknown"
) -> Callable:
    """
    Creates an immediate shutoff boundary condition (emergency block valve closure).
    Note: Highly abrupt transitions can stress the ODE solver. Use with caution.
    """
    print(f"  > {bc_type.capitalize()} Shutoff BC: {initial_value:.2f} kg/s -> 0 at t={shutoff_time:.0f}s")

    def bc_function(t: float) -> float:
        return 0.0 if t >= shutoff_time else initial_value

    return bc_function


def create_boundary_conditions_from_schedule(
    base_mass_flow: float,
    T_inlet_base: float,
    T_outlet_base: float,
    inlet_schedule: Optional[Union[dict, Callable]] = None,
    outlet_schedule: Optional[Union[dict, Callable]] = None,
    inlet_temp_schedule: Optional[Union[dict, Callable]] = None,
    outlet_temp_schedule: Optional[Union[dict, Callable]] = None,
    inlet_temp_func: Optional[Callable[[float], float]] = None,
    outlet_temp_func: Optional[Callable[[float], float]] = None,
    inlet_temp_synoptic_func: Optional[Callable[[float], float]] = None,
    outlet_temp_synoptic_func: Optional[Callable[[float], float]] = None,
) -> BoundaryConditions:
    """
    Factory aggregator that produces a comprehensive BoundaryConditions object
    containing all required temporal constraint functions.

    Supports:
    - Legacy piecewise-linear ramp schedule dictionaries (`times_hr`, `multipliers`/`values`, `transition_time`)
    - Direct `CubicSpline` or arbitrary Python callables passed either via
      `inlet_temp_schedule`/`outlet_temp_schedule` or `inlet_temp_func`/`outlet_temp_func`
    - Spline schedule dictionaries (`{'kind': 'cubic_spline', 'times_sec': ..., 'values': ...}`
      or `{'callable': fn}` / `{'spline': cs}`)
    - Optional 24-hour low-pass / synoptic callables (`inlet_temp_synoptic_func`,
      `outlet_temp_synoptic_func`) for `thermal_mode="pchip_damped_buried"`.

    Returns
    -------
    BoundaryConditions
        A dataclass instance packing the temporal functions required by
        the transient solver.
    """
    print("")
    print(f" BOUNDARY CONDITIONS ".center(80, '━'))
    print(f"  Base Mass Flow: {base_mass_flow * 3600:.2f} kg/h")

    if inlet_schedule is None:
        inlet_func = create_constant_boundary_condition(base_mass_flow, "inlet_flow")
    elif callable(inlet_schedule):
        print("  > Using provided callable for inlet flow boundary condition")
        inlet_func = wrap_temperature_callable(inlet_schedule, bc_type="inlet_flow")
    else:
        print("Creating inlet flow boundary condition from schedule")
        inlet_func = create_step_boundary_condition(
            base_value=base_mass_flow,
            schedule_times_hr=inlet_schedule['times_hr'],
            schedule_multipliers=inlet_schedule['multipliers'],
            transition_time=inlet_schedule.get('transition_time', 1800.0),
            bc_type="inlet_flow"
        )

    if outlet_schedule is None:
        print("  > No outlet flow schedule provided - using constant boundary condition")
        outlet_func = create_constant_boundary_condition(base_mass_flow, "outlet_flow")
    elif callable(outlet_schedule):
        print("  > Using provided callable for outlet flow boundary condition")
        outlet_func = wrap_temperature_callable(outlet_schedule, bc_type="outlet_flow")
    else:
        print("  > Creating outlet flow boundary condition from schedule")
        outlet_func = create_step_boundary_condition(
            base_value=base_mass_flow,
            schedule_times_hr=outlet_schedule['times_hr'],
            schedule_multipliers=outlet_schedule['multipliers'],
            transition_time=outlet_schedule.get('transition_time', 1800.0),
            bc_type="outlet_flow"
        )

    def _resolve_temp_bc(
        explicit_func: Optional[Callable],
        schedule: Optional[Union[dict, Callable]],
        base_temp: float,
        bc_label: str,
    ) -> Callable:
        if explicit_func is not None:
            print(f"  > Using provided callable for {bc_label} boundary condition")
            return wrap_temperature_callable(explicit_func, bc_type=bc_label)
        if schedule is None:
            return create_constant_temperature_boundary_condition(base_temp, bc_label)
        if callable(schedule):
            print(f"  > Using provided callable/spline for {bc_label} boundary condition")
            return wrap_temperature_callable(schedule, bc_type=bc_label)
        if isinstance(schedule, dict):
            if "callable" in schedule and schedule["callable"] is not None:
                return wrap_temperature_callable(schedule["callable"], bc_type=bc_label)
            if "spline" in schedule and schedule["spline"] is not None:
                return wrap_temperature_callable(schedule["spline"], bc_type=bc_label)
            if schedule.get("kind") == "cubic_spline":
                times_sec = (
                    np.asarray(schedule["times_sec"], dtype=np.float64)
                    if "times_sec" in schedule
                    else np.asarray(schedule["times_hr"], dtype=np.float64) * 3600.0
                )
                return create_spline_temperature_boundary_condition(
                    times_sec=times_sec,
                    values_K=np.asarray(schedule["values"], dtype=np.float64),
                    bc_type=bc_label,
                    clamp=bool(schedule.get("clamp", True)),
                )
            print(f"  > Creating {bc_label} boundary condition from schedule")
            return create_temperature_boundary_condition(
                schedule_times_hr=schedule['times_hr'],
                schedule_values=schedule['values'],
                transition_time=schedule.get('transition_time', 1800.0),
                bc_type=bc_label
            )
        raise TypeError(f"Unsupported {bc_label} schedule type: {type(schedule)!r}")

    print(f"  Base Temperatures: Inlet={T_inlet_base:.1f} K, Outlet={T_outlet_base:.1f} K")
    Tinlet_func = _resolve_temp_bc(inlet_temp_func, inlet_temp_schedule, T_inlet_base, "inlet_temp")
    Toutlet_func = _resolve_temp_bc(outlet_temp_func, outlet_temp_schedule, T_outlet_base, "outlet_temp")

    Tinlet_syn_wrapped = (
        wrap_temperature_callable(inlet_temp_synoptic_func, bc_type="inlet_temp_synoptic")
        if inlet_temp_synoptic_func is not None
        else None
    )
    Toutlet_syn_wrapped = (
        wrap_temperature_callable(outlet_temp_synoptic_func, bc_type="outlet_temp_synoptic")
        if outlet_temp_synoptic_func is not None
        else None
    )

    # Validate boundaries at time t=0
    t_test = 0.0
    print(f"\n  BC Verification (t=0s): ✓")
    print(f"    Flows: In={inlet_func(t_test):.2f} | Out={outlet_func(t_test):.2f} kg/s")
    print(f"    Temps: In={Tinlet_func(t_test):.1f} | Out={Toutlet_func(t_test):.1f} K")

    return BoundaryConditions(
        inlet_flow_func=inlet_func,
        outlet_flow_func=outlet_func,
        Tinlet_func=Tinlet_func,
        Toutlet_func=Toutlet_func,
        Tinlet_synoptic_func=Tinlet_syn_wrapped,
        Toutlet_synoptic_func=Toutlet_syn_wrapped,
    )

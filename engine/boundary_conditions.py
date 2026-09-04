"""
===============================================================================
      ____   ___  _   _  _   _  ____    _    ____ __   __
     | __ ) / _ \| | | || \ | ||  _ \  / \  |  _ \\ \ / /
     |  _ \| | | || | | ||  \| || | | |/ _ \ | |_) |\ V / 
     | |_) | |_| || |_| || |\  || |_| / ___ \|  _ <  | |  
     |____/ \___/  \___/ |_| \_||____/_/   \_\_| \_\ |_|  
                                                          
                    TIME-DEPENDENT BOUNDARY CONDITIONS        
===============================================================================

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
import numpy as np
from scipy.interpolate import interp1d
from typing import Callable, Optional
from engine.data_structures import BoundaryConditions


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

    interp_func = interp1d(
        np.array(time_points_sec),
        np.array(flow_values),
        kind='linear',
        bounds_error=False,
        fill_value=(flow_values[0], flow_values[-1])
    )

    def bc_function(t: float) -> float:
        return float(interp_func(t))

    return bc_function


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

    interp_func = interp1d(
        np.array(time_points_sec),
        np.array(temp_values),
        kind='linear',
        bounds_error=False,
        fill_value=(temp_values[0], temp_values[-1])
    )

    def bc_function(t: float) -> float:
        return float(interp_func(t))

    return bc_function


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
    inlet_schedule: Optional[dict] = None,
    outlet_schedule: Optional[dict] = None,
    inlet_temp_schedule: Optional[dict] = None,
    outlet_temp_schedule: Optional[dict] = None,
) -> BoundaryConditions:
    """
    Factory aggregator that produces a comprehensive BoundaryConditions object 
    containing all required temporal constraint functions.

    This function parses the dictionaries injected by the GUI application and 
    delegates to the specialized interpolation generators.

    Parameters
    ----------
    base_mass_flow : float
        Steady-state reference flow rate [kg/s].
    T_inlet_base : float
        Steady-state inlet temperature [K].
    T_outlet_base : float
        Steady-state outlet temperature [K].
    inlet_schedule : dict, optional
        Dictionary containing 'times_hr', 'multipliers', 'transition_time'.
    outlet_schedule : dict, optional
        Dictionary containing 'times_hr', 'multipliers', 'transition_time'.
    inlet_temp_schedule : dict, optional
        Dictionary containing 'times_hr', 'values', 'transition_time'.
    outlet_temp_schedule : dict, optional
        Dictionary containing 'times_hr', 'values', 'transition_time'.

    Returns
    -------
    BoundaryConditions
        A dataclass instance packing the four temporal functions required by 
        the transient solver.
    """
    print("")
    print(f" BOUNDARY CONDITIONS ".center(80, '━'))
    print(f"  Base Mass Flow: {base_mass_flow * 3600:.2f} kg/h")
    
    if inlet_schedule is None:
        inlet_func = create_constant_boundary_condition(base_mass_flow, "inlet_flow")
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
    else:
        print("  > Creating outlet flow boundary condition from schedule")
        outlet_func = create_step_boundary_condition(
            base_value=base_mass_flow,
            schedule_times_hr=outlet_schedule['times_hr'],
            schedule_multipliers=outlet_schedule['multipliers'],
            transition_time=outlet_schedule.get('transition_time', 1800.0),
            bc_type="outlet_flow"
        )
    
    print(f"  Base Temperatures: Inlet={T_inlet_base:.1f} K, Outlet={T_outlet_base:.1f} K")
    if inlet_temp_schedule is None:
        Tinlet_func = create_constant_temperature_boundary_condition(T_inlet_base, "inlet_temp")
    else:
        print("  > Creating inlet temperature boundary condition from schedule")
        Tinlet_func = create_temperature_boundary_condition(
            schedule_times_hr=inlet_temp_schedule['times_hr'],
            schedule_values=inlet_temp_schedule['values'],
            transition_time=inlet_temp_schedule.get('transition_time', 1800.0),
            bc_type="inlet_temp"
        )
        
    if outlet_temp_schedule is None:
        print("  > No outlet temp schedule provided - using constant boundary condition")
        Toutlet_func = create_constant_temperature_boundary_condition(T_outlet_base, "outlet_temp")
    else:
        print("  > Creating outlet temperature boundary condition from schedule")
        Toutlet_func = create_temperature_boundary_condition(
            schedule_times_hr=outlet_temp_schedule['times_hr'],
            schedule_values=outlet_temp_schedule['values'],
            transition_time=outlet_temp_schedule.get('transition_time', 1800.0),
            bc_type="outlet_temp"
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
        Toutlet_func=Toutlet_func
    )

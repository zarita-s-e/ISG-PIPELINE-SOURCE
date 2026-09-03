import numpy as np
from scipy.interpolate import interp1d
from typing import Callable, Optional
from engine.data_structures import BoundaryConditions

# ==================================================================================
# SECTION 2: BOUNDARY CONDITION BUILDERS
# ==================================================================================
# These functions create time-dependent boundary condition functions.
# They implement different operational scenarios (steps, ramps, shutoffs, etc.)

def create_step_boundary_condition(
    base_value: float,
    schedule_times_hr: np.ndarray,
    schedule_multipliers: np.ndarray,
    transition_time: float = 1800.0,
    bc_type: str = "outlet"
) -> Callable:
    """
    Create a boundary condition with smooth step changes for FLOW.

    This simulates scheduled changes in flow rate.

    Args:
        base_value: Reference flow rate [kg/s]
        schedule_times_hr: Times when changes occur [hours]
        schedule_multipliers: Flow = base_value × multiplier at each time
        transition_time: Duration of transition between levels [s]
        bc_type: Label for debugging ("inlet" or "outlet")

    Returns:
        Function f(t) that returns flow rate at time t
    """
    print(f"  > {bc_type.capitalize()} Flow BC: {base_value:.2f} kg/s (base) | {len(schedule_times_hr)} schedule points")

    # Build arrays of time points and corresponding flow values
    time_points_sec = []
    flow_values = []

    current_val = schedule_multipliers[0] * base_value

    # For each scheduled change, add points before and after transition
    for i in range(len(schedule_times_hr)):
        t_start = schedule_times_hr[i] * 3600  # Convert hours to seconds
        new_val = schedule_multipliers[i] * base_value

        # Get transition time for this step
        if isinstance(transition_time, (np.ndarray, list)):
            t_trans = float(transition_time[i])
        else:
            t_trans = float(transition_time)

        # Start of transition: still at old value
        time_points_sec.append(t_start)
        flow_values.append(current_val)

        # End of transition: reached new value
        t_end = t_start + t_trans
        time_points_sec.append(t_end)
        flow_values.append(new_val)

        current_val = new_val

    # Add final point for extrapolation beyond simulation time
    time_points_sec.append(1e10)
    flow_values.append(current_val)

    # Create interpolation function for smooth evaluation at any time
    interp_func = interp1d(
        np.array(time_points_sec),
        np.array(flow_values),
        kind='linear',  # Linear interpolation between points
        bounds_error=False,  # Don't error outside bounds
        fill_value=(flow_values[0], flow_values[-1])  # Constant extrapolation
    )

    # Wrapper function
    def bc_function(t: float) -> float:
        result = float(interp_func(t))
        return result

    return bc_function


def create_temperature_boundary_condition(
    schedule_times_hr: np.ndarray,
    schedule_values: np.ndarray,
    transition_time: float = 1800.0,
    bc_type: str = "outlet"
) -> Callable:
    """
    Create a boundary condition with smooth step changes for TEMPERATURE.

    This simulates scheduled changes in temperature.

    Args:
        schedule_times_hr: Times when changes occur [hours]
        schedule_values: Absolute temperature [K] at each time
        transition_time: Duration of transition between levels [s]
        bc_type: Label for debugging ("inlet_temp" or "outlet_temp")

    Returns:
        Function f(t) that returns temperature at time t
    """
    print(f"  > {bc_type.capitalize()} Temperature BC: {len(schedule_times_hr)} schedule points")

    # Build arrays of time points and corresponding temp values
    time_points_sec = []
    temp_values = []

    current_val = schedule_values[0]

    # For each scheduled change, add points before and after transition
    for i in range(len(schedule_times_hr)):
        t_start = schedule_times_hr[i] * 3600  # Convert hours to seconds
        new_val = schedule_values[i]

        # Get transition time for this step
        if isinstance(transition_time, (np.ndarray, list)):
            t_trans = float(transition_time[i])
        else:
            t_trans = float(transition_time)

        # Start of transition: still at old value
        time_points_sec.append(t_start)
        temp_values.append(current_val)

        # End of transition: reached new value
        t_end = t_start + t_trans
        time_points_sec.append(t_end)
        temp_values.append(new_val)

        current_val = new_val

    # Add final point for extrapolation beyond simulation time
    time_points_sec.append(1e10)
    temp_values.append(current_val)

    # Create interpolation function for smooth evaluation at any time
    interp_func = interp1d(
        np.array(time_points_sec),
        np.array(temp_values),
        kind='linear',  # Linear interpolation between points
        bounds_error=False,  # Don't error outside bounds
        fill_value=(temp_values[0], temp_values[-1])  # Constant extrapolation
    )

    # Wrapper function
    def bc_function(t: float) -> float:
        result = float(interp_func(t))
        return result

    return bc_function


def create_constant_boundary_condition(value: float, bc_type: str = "unknown") -> Callable:
    """
    Create a constant (time-invariant) flow boundary condition.
    """
    print(f"  > {bc_type.capitalize()} Flow BC: {value:.2f} kg/s (constant)")

    def bc_function(t: float) -> float:
        return value

    return bc_function


def create_constant_temperature_boundary_condition(value: float, bc_type: str = "unknown") -> Callable:
    """
    Create a constant (time-invariant) temperature boundary condition.
    """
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
    Create a shutoff boundary condition (emergency shutdown scenario).
    """
    print(f"  > {bc_type.capitalize()} Shutoff BC: {initial_value:.2f} kg/s -> 0 at t={shutoff_time:.0f}s")

    def bc_function(t: float) -> float:
        result = 0.0 if t >= shutoff_time else initial_value
        return result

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
    Create boundary conditions from schedule dictionaries.

    This factory function encapsulates the creation of boundary conditions,
    making it easy to specify schedules in a user-friendly format.

    Args:
        base_mass_flow: Steady-state reference flow rate [kg/s]
        T_inlet_base: Steady-state inlet temperature [K]
        T_outlet_base: Steady-state outlet temperature [K]
        inlet_schedule: Dict for flow: 'times_hr', 'multipliers', 'transition_time'
        outlet_schedule: Dict for flow: 'times_hr', 'multipliers', 'transition_time'
        inlet_temp_schedule: Dict for temp: 'times_hr', 'values', 'transition_time'
        outlet_temp_schedule: Dict for temp: 'times_hr', 'values', 'transition_time'

    Returns:
        BoundaryConditions object with all four functions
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

    # Test boundary conditions at t=0 (validation check)
    t_test = 0.0
    inlet_test = inlet_func(t_test)
    outlet_test = outlet_func(t_test)
    Tinlet_test = Tinlet_func(t_test)
    Toutlet_test = Toutlet_func(t_test)
    print(f"\n  BC Verification (t=0s): ✓")
    print(f"    Flows: In={inlet_test:.2f} | Out={outlet_test:.2f} kg/s")
    print(f"    Temps: In={Tinlet_test:.1f} | Out={Toutlet_test:.1f} K")

    return BoundaryConditions(
        inlet_flow_func=inlet_func,
        outlet_flow_func=outlet_func,
        Tinlet_func=Tinlet_func,
        Toutlet_func=Toutlet_func
    )

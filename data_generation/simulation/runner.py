# ==============================================================================
# SIMULATION RUNNER AND ADAPTER
# ------------------------------------------------------------------------------
# This module acts as the critical bridge between the high-level Data Generation
# framework and the low-level physical Pipeline Simulation Engine (PipeTwin-450).
# It takes the abstract `Scenario` definition, converts it into the strict config
# objects required by the engine, runs the numerical ODE solver, and packages the
# raw Numpy outputs into a structured `SimulationResult`.
# ==============================================================================

import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional

import engine as pipeline_engine
from engine.boundary_conditions import BoundaryConditions
from .scenario import Scenario
from ..config import SimulationConfig


@dataclass
class SimulationResult:
    """
    A standardized container holding the raw, continuous time-series outputs
    directly from the SciPy ODE solver.
    """

    status: str
    reason: str

    # 1D array of absolute simulation timestamps (non-uniform due to adaptive stepping)
    times: Optional[np.ndarray] = None

    # 1D arrays of critical boundary variables over time
    inlet_pressure: Optional[np.ndarray] = None
    inlet_flow: Optional[np.ndarray] = None
    inlet_temperature: Optional[np.ndarray] = None

    outlet_pressure: Optional[np.ndarray] = None
    outlet_flow: Optional[np.ndarray] = None
    outlet_temperature: Optional[np.ndarray] = None

    # Optional full 2D spatio-temporal matrices (nodes x time) for deep inspection
    full_pressures: Optional[np.ndarray] = None
    full_mass_flows: Optional[np.ndarray] = None
    full_temperatures: Optional[np.ndarray] = None

    # Total mass of gas inside the pipeline over time
    linepack: Optional[np.ndarray] = None

    # Numerical validation metric representing how well mass was conserved
    mass_conservation_error: Optional[float] = None

    # Metadata detailing SciPy ODE solver performance (step counts, evaluations)
    solver_metadata: Optional[Dict[str, Any]] = None


def make_absolute_bc(times_hr, values, transition):
    """
    Create an absolute boundary condition function that returns values at given times.

    Context:
    The core pipeline engine requires boundary conditions (like flow rate) to be defined
    as callable continuous functions f(t). This function takes discrete schedule points
    (from our Scenario configs) and constructs a continuous linear interpolator.
    """
    time_points = []
    flow_vals = []

    if len(times_hr) == 0:
        return lambda t: values[0] if len(values) > 0 else 0.0

    current_val = values[0]

    # Unroll the schedule into a strict list of time coordinates and flow coordinates
    for i in range(len(times_hr)):
        t_start = times_hr[i] * 3600.0  # Convert hours to seconds for the solver
        new_val = values[i]

        # Determine the transition duration (ramp time)
        if isinstance(transition, (list, np.ndarray)):
            t_trans = float(transition[i]) * 3600.0 if i < len(transition) else 0.0
        else:
            t_trans = float(transition) * 3600.0

        if i > 0 and t_start < time_points[-1]:
            # Safeguard against "time travel" in user configs
            time_points.pop()
            flow_vals.pop()
            time_points.append(t_start)
            flow_vals.append(current_val)  # Start from current value
            time_points.append(t_start + t_trans)
            flow_vals.append(new_val)  # Ramp to new value
        else:
            time_points.append(t_start)
            flow_vals.append(current_val)
            time_points.append(t_start + t_trans)
            flow_vals.append(new_val)

        current_val = new_val

    # Cap the interpolator off at a functionally infinite time to prevent out-of-bounds errors
    time_points.append(1e10)
    flow_vals.append(current_val)

    from data_generation.events import scurve_unit

    t_list = [float(x) for x in time_points]
    v_list = [float(x) for x in flow_vals]
    n_pts = len(t_list)

    def sigmoid_interp(t: float) -> float:
        if t <= t_list[0]:
            return v_list[0]
        if t >= t_list[-1]:
            return v_list[-1]

        # Fast linear scan for small boundary condition arrays (4-8 points)
        idx = 0
        while idx < n_pts - 1 and t_list[idx + 1] <= t:
            idx += 1
        idx = min(idx, n_pts - 2)

        t0, t1 = t_list[idx], t_list[idx + 1]
        v0, v1 = v_list[idx], v_list[idx + 1]

        if t0 == t1:
            return v1
        if v0 == v1:
            return v0

        norm_t = (t - t0) / (t1 - t0)
        s = float(scurve_unit(norm_t))
        return v0 + (v1 - v0) * s

    return sigmoid_interp


def build_boundary_conditions(
    scenario: Scenario, config: SimulationConfig
) -> BoundaryConditions:
    """
    Synthesize pre-event, event, and post-event schedules into the singular
    `BoundaryConditions` object expected by the simulation engine.
    """

    pre = scenario.pre_event_schedule
    event = scenario.event_schedule
    post = scenario.post_event_schedule

    # FIX-01: Exhaustive match/case dispatch on scenario_family (never silently
    # collapse maintenance_intervention or unknown families to steady holds).
    if event.get("is_dual"):
        if scenario.scenario_family not in {"inlet_shutdown", "fsm_continuous"}:
            raise ValueError(
                f"Unrecognized dual scenario_family: {scenario.scenario_family!r}."
            )
        inlet_sched = event["inlet"]
        outlet_sched = event["outlet"]
    else:
        match scenario.scenario_family:
            case (
                "inlet_shutdown"
                | "inlet_reduction"
                | "inlet_recovery"
                | "maintenance_intervention"
            ):
                inlet_sched = event
                outlet_sched = pre
            case "outlet_withdrawal_change":
                inlet_sched = pre
                outlet_sched = event
            case "combined_disturbance":
                inlet_sched = event
                outlet_sched = event
            case "no_event_control":
                inlet_sched = pre
                outlet_sched = pre
            case "fsm_continuous":
                inlet_sched = event.get("inlet", event)
                outlet_sched = event.get("outlet", pre)
            case _:
                raise ValueError(
                    f"Unrecognized scenario_family: {scenario.scenario_family!r}. "
                    "Silent fallback to steady holds is forbidden (FIX-01)."
                )

    inlet_func = make_absolute_bc(
        inlet_sched["times_hr"], inlet_sched["values"], inlet_sched["transition_time"]
    )
    outlet_func = make_absolute_bc(
        outlet_sched["times_hr"],
        outlet_sched["values"],
        outlet_sched["transition_time"],
    )

    # Isothermal assumption simplifies boundary temperatures to a constant
    T_in = scenario.initial_conditions["T_inlet"]
    T_out = scenario.initial_conditions["T_outlet"]

    T_in_func = lambda t: T_in
    T_out_func = lambda t: T_out

    return BoundaryConditions(
        inlet_flow_func=inlet_func,
        outlet_flow_func=outlet_func,
        Tinlet_func=T_in_func,
        Toutlet_func=T_out_func,
    )


def run_single_scenario(
    scenario: Scenario, config: SimulationConfig
) -> SimulationResult:
    """
    Execute one complete scenario through the PipeTwin-450 physics simulator.

    Context:
    This function translates the Scenario dataclass into the specific config dataclasses
    defined inside `engine/data_structures.py`. It invokes the main orchestrator
    (`run_pipeline_simulation`), suppresses CLI spam, and extracts the numpy matrices.
    """

    # Compile the continuous boundary condition functions BEFORE try/except so
    # FIX-01 ValueError on unrecognized scenario_family propagates explicitly.
    bc = build_boundary_conditions(scenario, config)

    try:
        # 1. Translate Geometry Configuration
        pipeline = pipeline_engine.PipelineConfig(
            length=config.simulator.length,
            diameter=config.simulator.diameter,
            roughness=config.simulator.roughness,
            elevation_change=0.0,  # Handled by the external CSV file
            n_nodes=config.simulator.n_nodes,
        )

        # 2. Translate Fluid Configuration
        fluid = pipeline_engine.FluidConfig(name=config.simulator.fluid_name, viscosity=None)

        # 3. Translate Initial Operations (t=0)
        operating = pipeline_engine.OperatingConditions(
            mass_flow=scenario.initial_conditions["mass_flow"],
            p_inlet=scenario.initial_conditions["p_inlet"],
            p_outlet=scenario.initial_conditions["p_outlet"],
            T_inlet=scenario.initial_conditions["T_inlet"],
            T_outlet=scenario.initial_conditions["T_outlet"],
            outlet_trip_pressure=config.envelope.outlet_trip_pressure_barg * 1e5
            + 101325.0,
        )

        # 4. Translate ODE Solver Configuration
        simulation = pipeline_engine.SimulationConfig(
            t_end=scenario.simulation_end,
            rtol=config.simulator.rtol,
            atol=config.simulator.atol,
            max_step=config.simulator.max_step,
            use_lookup_table=False,
            use_lru_cache=False,
            lookup_table_points=2000,
        )
        setattr(simulation, "min_pressure_Pa", config.validation.pressure_min_Pa)
        setattr(simulation, "n_nodes", config.simulator.n_nodes)

        # 5. Translate Data File Paths
        data_files = pipeline_engine.DataFilesConfig(
            pvt_lookup_file=config.simulator.pvt_file,
            elevation_file=config.simulator.elevation_file,
        )

        import builtins
        import contextlib
        import os

        # Mute standard print statements to prevent log flooding during bulk generation
        with builtins.open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
            # INVOKE THE CORE SIMULATOR
            results = pipeline_engine.run_pipeline_simulation(
                pipeline_config=pipeline,
                fluid_config=fluid,
                operating_cond=operating,
                sim_config=simulation,
                data_files_config=data_files,
                boundary_conditions_override=bc,
                fixed_mass_flow=False,
                kc_multiplier=scenario.kc_multiplier,
                roughness_multiplier=scenario.roughness_multiplier,
                drift_info={
                    'enabled': False,
                    'value': scenario.inlet_drift_kg_s,
                    'policy': 'inlet',
                },
            )

        # Synchronize initial conditions with the solved steady-state operating point from engine
        if "config" in results and "operating" in results["config"]:
            solved_op = results["config"]["operating"]
            scenario.initial_conditions["mass_flow"] = float(solved_op.mass_flow)
            scenario.initial_conditions["p_outlet"] = float(solved_op.p_outlet)
            scenario.initial_conditions["p_inlet"] = float(solved_op.p_inlet)

        # -------------------------------------------------------------
        # EXTRACT RELEVANT DATA FROM SIMULATOR OUTPUT
        # -------------------------------------------------------------
        times = results["times"]
        N = pipeline.n_nodes

        # Extract edge variables (Inlet=0, Outlet=N-1)
        # FIX-03: Use true endpoint boundary fluxes from engine v4 when available
        # rather than staggered interior segment midpoints F_seg[0] / F_seg[N-2].
        inlet_p = results["pressures"][0, :]
        outlet_p = results["pressures"][N - 1, :]
        inlet_m = (
            results["boundary_inlet_flow"]
            if "boundary_inlet_flow" in results and results["boundary_inlet_flow"] is not None
            else results["mass_flows"][0, :]
        )
        outlet_m = (
            results["boundary_outlet_flow"]
            if "boundary_outlet_flow" in results and results["boundary_outlet_flow"] is not None
            else results["mass_flows"][N - 2, :]
        )

        if "temperatures" in results:
            inlet_t = results["temperatures"][0, :]
            outlet_t = results["temperatures"][N - 1, :]
        else:
            inlet_t = np.full_like(times, scenario.initial_conditions["T_inlet"])
            outlet_t = np.full_like(times, scenario.initial_conditions["T_outlet"])

        linepack = results.get("line_pack", np.zeros_like(times))
        mass_error = results.get("conservation", {}).get("norm_mean_abs_error", 0.0)

        # Memory optimization: Only keep the massive 2D matrices if strictly requested
        full_p = results["pressures"] if config.save_full_state else None
        full_m = results["mass_flows"] if config.save_full_state else None
        full_t = results.get("temperatures") if config.save_full_state else None

        # Synthetic noise injection removed as per user request
        return SimulationResult(
            status="SUCCESS",
            reason="",
            times=times,
            inlet_pressure=inlet_p,
            inlet_flow=inlet_m,
            inlet_temperature=inlet_t,
            outlet_pressure=outlet_p,
            outlet_flow=outlet_m,
            outlet_temperature=outlet_t,
            full_pressures=full_p,
            full_mass_flows=full_m,
            full_temperatures=full_t,
            linepack=linepack,
            mass_conservation_error=mass_error,
            solver_metadata=results.get("solver_info", {}),
        )

    except Exception as e:
        # Catch solver failures (e.g. LSODA aborting due to extreme stiffness) gracefully
        import traceback

        return SimulationResult(
            status="FAILED",
            reason=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
        )

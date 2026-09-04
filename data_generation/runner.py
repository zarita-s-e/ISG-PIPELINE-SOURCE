# ==============================================================================
# SIMULATION RUNNER AND ADAPTER
# ------------------------------------------------------------------------------
# This module acts as the critical bridge between the high-level Data Generation 
# framework and the low-level physical Pipeline Simulation Engine (ISG).
# It takes the abstract `Scenario` definition, converts it into the strict config 
# objects required by the engine, runs the numerical ODE solver, and packages the 
# raw Numpy outputs into a structured `SimulationResult`.
# ==============================================================================

import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional

import engine as ISG
from engine.boundary_conditions import BoundaryConditions
from .scenario import Scenario
from .config import GenerationConfig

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
    kba_pressure: Optional[np.ndarray] = None
    kba_flow: Optional[np.ndarray] = None
    kba_temperature: Optional[np.ndarray] = None
    
    hrm_pressure: Optional[np.ndarray] = None
    hrm_flow: Optional[np.ndarray] = None
    hrm_temperature: Optional[np.ndarray] = None
    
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
        t_start = times_hr[i] * 3600.0 # Convert hours to seconds for the solver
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
            flow_vals.append(new_val)
        else:
            time_points.append(t_start)
            flow_vals.append(current_val)
            time_points.append(t_start + t_trans)
            flow_vals.append(new_val)
        
        current_val = new_val
    
    # Cap the interpolator off at a functionally infinite time to prevent out-of-bounds errors
    time_points.append(1e10) 
    flow_vals.append(current_val)
    
    # Build a SciPy linear interpolator
    from scipy.interpolate import interp1d
    interp = interp1d(time_points, flow_vals, kind='linear', bounds_error=False, fill_value=(flow_vals[0], flow_vals[-1]))
    
    return lambda t: float(interp(t))

def build_boundary_conditions(scenario: Scenario, config: GenerationConfig) -> BoundaryConditions:
    """
    Synthesize pre-event, event, and post-event schedules into the singular 
    `BoundaryConditions` object expected by the simulation engine.
    """
    
    pre = scenario.pre_event_schedule
    event = scenario.event_schedule
    post = scenario.post_event_schedule
    
    # Determine which schedule drives which end of the pipeline.
    # Note: A fully robust implementation would chronologically concatenate pre+event+post.
    kba_sched = event if ("kba" in scenario.scenario_family or "combined" in scenario.scenario_family) else pre
    hrm_sched = event if ("hrm" in scenario.scenario_family or "combined" in scenario.scenario_family) else pre
    
    inlet_func = make_absolute_bc(kba_sched['times_hr'], kba_sched['values'], kba_sched['transition_time'])
    outlet_func = make_absolute_bc(hrm_sched['times_hr'], hrm_sched['values'], hrm_sched['transition_time'])
    
    # Isothermal assumption simplifies boundary temperatures to a constant
    T_in = scenario.initial_conditions['T_inlet']
    T_out = scenario.initial_conditions['T_outlet']
    
    T_in_func = lambda t: T_in
    T_out_func = lambda t: T_out
    
    return BoundaryConditions(
        inlet_flow_func=inlet_func,
        outlet_flow_func=outlet_func,
        Tinlet_func=T_in_func,
        Toutlet_func=T_out_func
    )

def run_single_scenario(scenario: Scenario, config: GenerationConfig) -> SimulationResult:
    """
    Execute one complete scenario through the ISG physics simulator.
    
    Context:
    This function translates the Scenario dataclass into the specific config dataclasses
    defined inside `engine/data_structures.py`. It invokes the main orchestrator 
    (`run_pipeline_simulation`), suppresses CLI spam, and extracts the numpy matrices.
    """
    
    try:
        # 1. Translate Geometry Configuration
        pipeline = ISG.PipelineConfig(
            length=config.simulator.length if hasattr(config.simulator, 'length') else 450085.0,
            diameter=config.simulator.diameter,
            roughness=config.simulator.roughness,
            elevation_change=0.0, # Handled by the external CSV file
            n_nodes=config.simulator.n_nodes
        )
        
        # 2. Translate Fluid Configuration
        fluid = ISG.FluidConfig(
            name=config.simulator.fluid_name,
            viscosity=None
        )
        
        # 3. Translate Initial Operations (t=0)
        operating = ISG.OperatingConditions(
            mass_flow=scenario.initial_conditions['mass_flow'],
            p_inlet=scenario.initial_conditions['p_inlet'],
            p_outlet=scenario.initial_conditions['p_outlet'],
            T_inlet=scenario.initial_conditions['T_inlet'],
            T_outlet=scenario.initial_conditions['T_outlet'],
            hrm_trip_pressure=config.envelope.hrm_trip_pressure_barg * 1e5 + 101325.0
        )
        
        # 4. Translate ODE Solver Configuration
        simulation = ISG.SimulationConfig(
            t_end=scenario.simulation_end,
            rtol=config.simulator.rtol,
            atol=config.simulator.atol,
            max_step=config.simulator.max_step,
            use_lookup_table=False,
            use_lru_cache=False,
            lookup_table_points=2000
        )
        
        # 5. Translate Data File Paths
        data_files = ISG.DataFilesConfig(
            pvt_lookup_file=config.simulator.pvt_file,
            elevation_file=config.simulator.elevation_file
        )
        
        # Compile the continuous boundary condition functions
        bc = build_boundary_conditions(scenario, config)
        
        import builtins
        import contextlib
        import os
        
        # Mute standard print statements to prevent log flooding during bulk generation
        with builtins.open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
            # INVOKE THE CORE SIMULATOR
            results = ISG.run_pipeline_simulation(
                pipeline_config=pipeline,
                fluid_config=fluid,
                operating_cond=operating,
                sim_config=simulation,
                data_files_config=data_files,
                boundary_conditions_override=bc,
                kc_multiplier=config.simulator.kc_multiplier,
                kc_model=None, 
                drift_info={'enabled': False}, # We do not use empirical drift in synthetic generation
                verbose=False,
                fixed_mass_flow=True
            )
        
        # -------------------------------------------------------------
        # EXTRACT RELEVANT DATA FROM SIMULATOR OUTPUT
        # -------------------------------------------------------------
        times = results['times']
        N = pipeline.n_nodes
        
        # Extract edge variables (Inlet=0, Outlet=N-1)
        kba_p = results['pressures'][0, :]
        hrm_p = results['pressures'][N-1, :]
        kba_m = results['mass_flows'][0, :] # Mass flow evaluated at center of first segment
        hrm_m = results['mass_flows'][N-2, :] # Mass flow evaluated at center of last segment
        
        if 'temperatures' in results:
            kba_t = results['temperatures'][0, :]
            hrm_t = results['temperatures'][N-1, :]
        else:
            kba_t = np.full_like(times, scenario.initial_conditions['T_inlet'])
            hrm_t = np.full_like(times, scenario.initial_conditions['T_outlet'])
        
        linepack = results.get('line_pack', np.zeros_like(times))
        mass_error = results.get('conservation', {}).get('norm_mean_abs_error', 0.0)
        
        # Memory optimization: Only keep the massive 2D matrices if strictly requested
        full_p = results['pressures'] if config.save_full_state else None
        full_m = results['mass_flows'] if config.save_full_state else None
        full_t = results.get('temperatures') if config.save_full_state else None
        
        # Apply synthetic gaussian noise if configured (simulating sensor noise for ML robustness)
        if config.noise.get('enabled', False):
            rng = np.random.default_rng(scenario.seed)
            def add_noise(arr, amplitude=0.01):
                return arr + rng.normal(0, np.mean(np.abs(arr)) * amplitude, size=arr.shape)
                
            kba_p = add_noise(kba_p, 0.005)
            hrm_p = add_noise(hrm_p, 0.005)
            kba_m = add_noise(kba_m, 0.01)
            hrm_m = add_noise(hrm_m, 0.01)
        
        return SimulationResult(
            status="SUCCESS",
            reason="",
            times=times,
            kba_pressure=kba_p,
            kba_flow=kba_m,
            kba_temperature=kba_t,
            hrm_pressure=hrm_p,
            hrm_flow=hrm_m,
            hrm_temperature=hrm_t,
            full_pressures=full_p,
            full_mass_flows=full_m,
            full_temperatures=full_t,
            linepack=linepack,
            mass_conservation_error=mass_error,
            solver_metadata=results.get('solver_info', {})
        )
        
    except Exception as e:
        # Catch solver failures (e.g. LSODA aborting due to extreme stiffness) gracefully
        import traceback
        return SimulationResult(
            status="FAILED",
            reason=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        )

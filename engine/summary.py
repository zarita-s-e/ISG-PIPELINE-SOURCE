from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

import numpy as np
from datetime import timedelta

def print_summary_statistics(results: dict):
    """
    Print summary statistics from simulation.
    """
    psol = results['pressures']
    msol = results['mass_flows']
    pack = results['line_pack']
    conservation = results['conservation']
    
    # Get config objects
    pipeline_config = results['config']['pipeline']
    fluid_config = results['config']['fluid']
    operating_cond = results['config']['operating']

    print(f"\n{'='*80}")
    print("SIMULATION RESULTS SUMMARY")
    print(f"{'='*80}")

    # Get datetime info if available
    start_dt = results.get('simulation_start_datetime')
    
    print(f"\nConfiguration:")
    print(f"  Pipeline: {pipeline_config.length/1000:.1f} km, {pipeline_config.diameter*1000:.0f} mm")
    print(f"  Nodes: {pipeline_config.n_nodes}")
    print(f"  Fluid: {fluid_config.name}")
    
    if start_dt:
        times = results['times']
        end_dt = start_dt + timedelta(seconds=float(times[-1]))
        print(f"  Simulation Period: {start_dt.strftime('%Y-%m-%d %H:%M:%S')} to {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Duration: {times[-1]/3600:.2f} hours")

    print(f"\nSteady State (t=0):")
    print(f"  Inlet Pressure: {operating_cond.p_inlet/1e5 - 1.01325:.2f} barg")
    print(f"  Outlet Pressure: {operating_cond.p_outlet/1e5 - 1.01325:.2f} barg")
    print(f"  Inlet Temperature: {operating_cond.T_inlet - 273.15:.2f} °C")
    print(f"  Outlet Temperature: {operating_cond.T_outlet - 273.15:.2f} °C")
    print(f"  Mass Flow: {operating_cond.mass_flow * 3600:.2f} kg/h")

    print(f"\nTransient Results:")
    print(f"  Pressure Range: {np.min(psol)/1e5 - 1.01325:.1f} - {np.max(psol)/1e5 - 1.01325:.1f} barg")
    print(f"  Mass Flow Range: {np.min(msol)*3600:.1f} - {np.max(msol)*3600:.1f} kg/h")

    print(f"\nLine Pack Analysis:")
    print(f"  Initial: {pack[0]/1000:.1f} tonnes")
    print(f"  Final: {pack[-1]/1000:.1f} tonnes")
    print(f"  Change: {(pack[-1]-pack[0])/1000:.1f} tonnes")

    print(f"\nMass Conservation Statistics:")
    print(f"  Mean absolute error: {conservation['mean_abs_error']:.4f} kg/s")
    print(f"  Max absolute error: {conservation['max_abs_error']:.4f} kg/s")
    print(f"  RMS error: {conservation['rms_error']:.4f} kg/s")
    print(f"  Norm. mean abs error: {conservation['norm_mean_abs_error']:.4f}%")


    print(f"\nPerformance:")
    print(f"  Execution time: {results['execution_time']:.2f} seconds")
    print(f"  Time steps: {results['n_steps']}")

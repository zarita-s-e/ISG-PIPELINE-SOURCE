import multiprocessing as mp
from typing import List, Dict, Any, Tuple
from pathlib import Path

import os

from .scenario import Scenario
from .config import GenerationConfig
from .runner import run_single_scenario, SimulationResult
from .validation import validate_result, ValidationResult
from .serialization import save_trajectory
from .manifest import ManifestManager

def _worker_init():
    """Initializer for worker processes to silence any global prints if needed."""
    pass

def _worker_run(args: Tuple[Scenario, GenerationConfig, Path]) -> Tuple[Scenario, SimulationResult, ValidationResult]:
    """Worker function to execute a single scenario."""
    scenario, config, output_dir = args
    
    # Run the simulator
    sim_result = run_single_scenario(scenario, config)
    
    # Validate the result
    val_result = validate_result(sim_result, scenario, config)
    
    labels = None
    # Save if accepted
    if val_result.status == "ACCEPTED":
        out_path = output_dir / scenario.split / "trajectories" / f"{scenario.scenario_id}.parquet"
        save_trajectory(sim_result, scenario, out_path)
        
        import pandas as pd
        from .derived_labels import compute_critical_pressure_time, compute_linepack_recovery_time
        df = pd.DataFrame({
            'time_s': sim_result.times,
            'hrm_pressure_Pa': sim_result.hrm_pressure,
            'linepack_kg': sim_result.linepack
        })
        crit_t = compute_critical_pressure_time(df)
        rec_t = compute_linepack_recovery_time(df, sim_result.linepack[0])
        labels = {
            'critical_pressure_time_s': crit_t,
            'linepack_recovery_time_s': rec_t
        }
    
    return scenario, sim_result, val_result, labels

def run_parallel(
    scenarios: List[Scenario], 
    config: GenerationConfig, 
    manifest: ManifestManager,
    output_dir: Path,
    n_workers: int
) -> None:
    """Execute multiple scenarios in parallel."""
    
    # Filter out completed scenarios
    pending_scenarios = [s for s in scenarios if not manifest.is_completed(s.scenario_id)]
    
    if not pending_scenarios:
        print("All scenarios already completed.")
        return
        
    print(f"Running {len(pending_scenarios)} scenarios across {n_workers} workers...")
    
    # Prepare arguments
    worker_args = [(s, config, output_dir) for s in pending_scenarios]
    
    # Run pool
    with mp.Pool(processes=n_workers, initializer=_worker_init) as pool:
        # Use imap_unordered for better progress bar updates
        results_iter = pool.imap_unordered(_worker_run, worker_args)
        
        print(f"Dispatching {len(pending_scenarios)} scenarios to pool (this may take ~40 seconds before the first result returns)...")
        
        completed = 0
        total = len(pending_scenarios)
        for scenario, sim_result, val_result, labels in pool.imap_unordered(_worker_run, worker_args):
            completed += 1
            print(f"[{completed}/{total}] Completed scenario {scenario.scenario_id} ({val_result.status})")
                
            out_path = output_dir / scenario.split / "trajectories" / f"{scenario.scenario_id}.parquet"
            if val_result.status != "ACCEPTED":
                out_path = ""
                
            manifest.append(scenario, val_result, str(out_path), labels)

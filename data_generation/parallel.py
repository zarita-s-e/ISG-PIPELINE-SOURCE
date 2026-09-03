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
    
    # Save if accepted
    if val_result.status == "ACCEPTED":
        out_path = output_dir / scenario.split / "trajectories" / f"{scenario.scenario_id}.parquet"
        save_trajectory(sim_result, scenario, out_path)
    
    return scenario, sim_result, val_result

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
        
        has_tqdm = False
        try:
            from tqdm import tqdm
            import sys
            # Force tqdm to write to standard output instead of standard error
            results_iter = tqdm(results_iter, total=len(pending_scenarios), file=sys.stdout)
            has_tqdm = True
        except ImportError:
            pass
            
        completed = 0
        total = len(pending_scenarios)
        for scenario, sim_result, val_result in results_iter:
            if not has_tqdm:
                completed += 1
                print(f"Progress: {completed}/{total} scenarios completed...")
                
            out_path = output_dir / scenario.split / "trajectories" / f"{scenario.scenario_id}.parquet"
            if val_result.status != "ACCEPTED":
                out_path = ""
                
            manifest.append(scenario, val_result, str(out_path))

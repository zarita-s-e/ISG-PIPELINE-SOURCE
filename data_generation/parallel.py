# ==============================================================================
# MULTI-PROCESSING ORCHESTRATOR
# ------------------------------------------------------------------------------
# Fluid dynamics simulations are extremely computationally intensive and strictly
# CPU-bound (not IO bound). Python's Global Interpreter Lock (GIL) prevents
# standard threads from achieving true concurrency. This module uses the 
# `multiprocessing` library to spawn independent Python processes, scaling 
# dataset generation linearly across all available CPU cores.
# ==============================================================================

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
    """
    Initializer function for worker processes.
    Can be used to silence global prints or set environment variables 
    that prevent underlying C-libraries (like OpenBLAS) from spawning their own threads,
    which causes CPU thrashing.
    """
    pass

def _worker_run(args: Tuple[Scenario, GenerationConfig, Path]) -> Tuple[Scenario, SimulationResult, ValidationResult, Any]:
    """
    The isolated execution function for a single worker process.
    """
    scenario, config, output_dir = args
    
    # 1. Execute the physics simulation
    sim_result = run_single_scenario(scenario, config)
    
    # 2. Validate the result against physical criteria
    val_result = validate_result(sim_result, scenario, config)
    
    labels = None
    # 3. Save all trajectories to disk (rejected ones go to a separate folder)
    if val_result.status == "ACCEPTED":
        out_path = output_dir / scenario.split / "trajectories" / f"{scenario.scenario_id}.parquet"
    else:
        out_path = output_dir / "rejected" / "trajectories" / f"{scenario.scenario_id}.parquet"
        
    save_trajectory(sim_result, scenario, out_path)
        
    # 4. Only calculate ML labels if accepted
    if val_result.status == "ACCEPTED":
        import pandas as pd
        from .derived_labels import compute_critical_pressure_time, compute_linepack_recovery_time
        df = pd.DataFrame({
            'time_s': sim_result.times,
            'hrm_pressure_Pa': sim_result.hrm_pressure,
            'linepack_kg': sim_result.linepack
        })
        crit_t = compute_critical_pressure_time(df)
        rec_t = compute_linepack_recovery_time(df, config.validation.nominal_target_linepack_kg)
        labels = {
            'critical_pressure_time_s': crit_t,
            'linepack_recovery_time_s': rec_t
        }
    
    # Return all context back to the main orchestrator process
    return scenario, sim_result, val_result, labels

def run_parallel(
    scenarios: List[Scenario], 
    config: GenerationConfig, 
    manifest: ManifestManager,
    output_dir: Path,
    n_workers: int
) -> None:
    """
    Execute a massive batch of scenarios concurrently using a multiprocessing pool.
    """
    
    # Resume capability: Check the manifest to see which scenarios we've already finished.
    # This ensures a crashed job doesn't waste days recomputing finished scenarios.
    pending_scenarios = [s for s in scenarios if not manifest.is_completed(s.scenario_id)]
    
    if not pending_scenarios:
        print("All scenarios already completed.")
        return
        
    print(f"Running {len(pending_scenarios)} scenarios across {n_workers} workers...")
    
    # Pack the arguments for the worker pool
    worker_args = [(s, config, output_dir) for s in pending_scenarios]
    
    # Spawn the process pool. 
    with mp.Pool(processes=n_workers, initializer=_worker_init) as pool:
        
        print(f"Dispatching {len(pending_scenarios)} scenarios to pool (this may take ~40 seconds before the first result returns)...")
        
        completed = 0
        total = len(pending_scenarios)
        
        # Use imap_unordered to yield results as soon as any worker finishes, 
        # providing a real-time progress update regardless of submission order.
        for scenario, sim_result, val_result, labels in pool.imap_unordered(_worker_run, worker_args):
            completed += 1
            print(f"[{completed}/{total}] Completed scenario {scenario.scenario_id} ({val_result.status})")
                
            if val_result.status == "ACCEPTED":
                out_path = output_dir / scenario.split / "trajectories" / f"{scenario.scenario_id}.parquet"
            else:
                out_path = output_dir / "rejected" / "trajectories" / f"{scenario.scenario_id}.parquet"
                
            # Immediately commit the result to the manifest ledger
            manifest.append(scenario, val_result, str(out_path), labels)

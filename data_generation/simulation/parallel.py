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
import time
import datetime
import socket

from .scenario import Scenario
from ..config import SimulationConfig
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


def _worker_run(
    args: Tuple[Scenario, SimulationConfig, Path]
) -> Tuple[Scenario, ValidationResult, Dict[str, Any]]:
    """
    The isolated execution function for a single worker process.

    This worker is purely concerned with physics: simulate, validate, serialize.
    ML concerns (splits, derived labels, windowing) are handled in Phase 2.
    """
    scenario, config, output_dir = args

    t0 = time.time()
    # 1. Execute the physics simulation
    sim_result = run_single_scenario(scenario, config)
    t1 = time.time()

    metadata = {
        "generation_time_s": t1 - t0,
        "timestamp": datetime.datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "worker_pid": os.getpid(),
    }

    # 2. Validate the result against physical criteria
    val_result = validate_result(sim_result, scenario, config)

    # 3. Save all trajectories to flat directory (no split-aware routing)
    if val_result.status == "ACCEPTED":
        out_path = output_dir / "trajectories" / f"{scenario.scenario_id}.parquet"
    else:
        out_path = (
            output_dir / "rejected" / "trajectories" / f"{scenario.scenario_id}.parquet"
        )

    if sim_result.status == "SUCCESS":
        save_trajectory(sim_result, scenario, out_path)

    # Return physics context to main orchestrator (strip heavy sim_result arrays to save memory/IPC)
    return scenario, val_result, metadata


def run_parallel(
    scenarios: List[Scenario],
    config: SimulationConfig,
    manifest: ManifestManager,
    output_dir: Path,
    n_workers: int,
) -> None:
    """
    Execute a massive batch of scenarios concurrently using a multiprocessing pool.
    """

    # Resume capability: Check the manifest to see which scenarios we've already finished.
    # This ensures a crashed job doesn't waste days recomputing finished scenarios.
    pending_scenarios = [
        s for s in scenarios if not manifest.is_completed(s.scenario_id)
    ]

    if not pending_scenarios:
        print("All scenarios already completed.")
        return

    print(f"Running {len(pending_scenarios)} scenarios across {n_workers} workers...")

    # Pack the arguments for the worker pool
    worker_args = [(s, config, output_dir) for s in pending_scenarios]

    # Spawn the process pool with worker recycling to prevent memory leaks over thousands of runs
    try:
        with mp.Pool(
            processes=n_workers, initializer=_worker_init, maxtasksperchild=50
        ) as pool:

            print(
                f"Dispatching {len(pending_scenarios)} scenarios to pool (this may take ~40 seconds before the first result returns)..."
            )

            completed = 0
            total = len(pending_scenarios)

            # Use imap_unordered to yield results as soon as any worker finishes,
            # providing a real-time progress update regardless of submission order.
            for scenario, val_result, metadata in pool.imap_unordered(
                _worker_run, worker_args, chunksize=1
            ):
                completed += 1
                print(
                    f"[{completed}/{total}] Completed scenario {scenario.scenario_id} ({val_result.status})"
                )

                if val_result.status == "ACCEPTED":
                    out_path = (
                        output_dir / "trajectories" / f"{scenario.scenario_id}.parquet"
                    )
                else:
                    out_path = (
                        output_dir
                        / "rejected"
                        / "trajectories"
                        / f"{scenario.scenario_id}.parquet"
                    )

                # Immediately commit the result to the simulation manifest ledger
                manifest.append(scenario, val_result, str(out_path), metadata=metadata)
    finally:
        manifest.flush()

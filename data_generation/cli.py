# ==============================================================================
# COMMAND LINE INTERFACE (CLI)
# ------------------------------------------------------------------------------
# This module acts as the user-facing entry point for the synthetic data 
# generation pipeline. It parses terminal arguments, constructs the root 
# configuration, coordinates the randomized sampling of physical scenarios, 
# manages directory structures, and orchestrates the massive parallel 
# simulation processes via the multiprocessing pool.
# ==============================================================================

import argparse
import sys
from pathlib import Path
import numpy as np

from .config import load_generation_config, validate_config
from .scenario import Scenario
from .distributions import sample_operating_point, _get_steady_state_flow_bounds
from .history import generate_history
from .events import generate_event, event_to_schedule
from .parallel import run_parallel
from .manifest import ManifestManager, compute_config_hash
from .serialization import save_metadata, compute_and_save_normalization
from .coverage import compute_coverage_report, save_coverage_report
from .windows import generate_windows, save_windows

def _sample_scenarios(config, n_scenarios, seed, args=None):
    """
    Procedurally generate the definitions for N distinct pipeline scenarios.
    
    Context:
    Before any heavy simulations are run, we first pre-generate all the lightweight
    `Scenario` dataclasses. This involves sampling initial conditions from the physical 
    envelope, selecting an event family, and synthesizing the dynamic historical boundary 
    schedules. The master seed ensures this entire dataset definition is 100% deterministic.
    """
    rng = np.random.default_rng(seed)
    scenarios = []
    
    # ---------------------------------------------------------
    # 1. Dataset Splitting Assignment
    # ---------------------------------------------------------
    if args.split:
        # Force all generated scenarios into a single split (useful for isolated generation)
        splits = [args.split] * n_scenarios
    else:
        # Pre-calculate proportionate splits based on config ratios
        splits = []
        n_train = int(n_scenarios * config.splitting.train)
        n_val = int(n_scenarios * config.splitting.validation)
        n_test = n_scenarios - n_train - n_val
        splits.extend(["train"] * n_train)
        splits.extend(["validation"] * n_val)
        splits.extend(["test"] * n_test)
        
        # Shuffle the splits so that sequential simulation isn't biased towards Train
        rng.shuffle(splits)
        
    # ---------------------------------------------------------
    # 2. Probability Distribution Setup
    # ---------------------------------------------------------
    if args.scenario_family:
        families = [args.scenario_family]
        family_weights = [1.0]
    else:
        families = list(config.events.weights.keys())
        family_weights = list(config.events.weights.values())
    
    patterns = list(config.history.patterns.keys())
    pattern_weights = list(config.history.patterns.values())
    
    # ---------------------------------------------------------
    # 3. Procedural Generation Loop
    # ---------------------------------------------------------
    for i in range(n_scenarios):
        scenario_id = f"S{i:06d}"
        
        # Give each scenario its own deterministic seed isolated from the master RNG
        s_seed = int(rng.integers(0, 2**32 - 1))
        s_rng = np.random.default_rng(s_seed)
        
        # Determine dataset class (A: Clean baseline, B: Complex dynamic history)
        scenario_class = "A" if s_rng.random() < config.class_a_ratio else "B"
        family = s_rng.choice(families, p=family_weights)
        pattern = s_rng.choice(patterns, p=pattern_weights)
        
        # Convert user-configured minutes into solver-required hours
        steady_hold_dur_hr = config.steady_hold.duration_minutes / 60.0
        
        if scenario_class == "A":
            dyn_hist_dur_hr = 0.0
            pattern = "stable"  # Override to prevent dynamic drift
        else:
            dyn_hist_dur_hr = s_rng.choice(config.history.duration_minutes) / 60.0
            
        total_pre_incident_hr = steady_hold_dur_hr + dyn_hist_dur_hr
        
        # Hardcoded to 12 hours of simulation *after* the event begins to observe the full transient
        sim_end = total_pre_incident_hr * 3600 + 12 * 3600 
        
        # Sample physical thermodynamics (P, T, Mass Flow)
        ic = sample_operating_point(s_rng, config.envelope)
        
        # For history generation, we use the intersection of KBA and HRM bounds 
        # so that neither envelope is violated during pre-event dynamic periods.
        steady_state_bounds = _get_steady_state_flow_bounds(config.envelope)
        
        # Build the pre-event historical drift/noise schedule
        pre_times, pre_vals, pre_trans = generate_history(
            s_rng, pattern, dyn_hist_dur_hr, steady_hold_dur_hr,
            ic['mass_flow'], steady_state_bounds
        )
        pre_sched = {
            'times_hr': pre_times,
            'values': pre_vals,
            'transition_time': pre_trans
        }
        
        # Build the main transient anomaly event schedule
        event = generate_event(
            s_rng, family, ic['mass_flow'], config.envelope,
            total_pre_incident_hr, sim_end / 3600.0,
            parameters=config.events.parameters
        )
        
        event_sched = event_to_schedule(event, sim_end / 3600.0)
        
        # Compile all generated logic into the final structural dataclass
        s = Scenario(
            scenario_id=scenario_id,
            seed=s_seed,
            scenario_family=family,
            history_pattern=pattern,
            initial_conditions=ic,
            pre_event_schedule=pre_sched,
            event_schedule=event_sched,
            post_event_schedule=event_sched, # Future placeholder mapping
            simulation_start=0.0,
            event_time=total_pre_incident_hr * 3600.0,
            simulation_end=sim_end,
            output_sampling_interval=config.windows.ml_sampling_dt_seconds,
            scenario_class=scenario_class,
            steady_hold_duration=steady_hold_dur_hr * 3600.0,
            dynamic_history_duration=dyn_hist_dur_hr * 3600.0,
            total_pre_incident_duration=total_pre_incident_hr * 3600.0,
            split=splits[i]
        )
        scenarios.append(s)
        
    # Stratified re-assignment: ensure each scenario_family is proportionally
    # represented across train/validation/test splits
    if not args.split:
        from collections import defaultdict
        family_groups = defaultdict(list)
        for s in scenarios:
            family_groups[s.scenario_family].append(s)
        
        split_labels = []
        for family, group in family_groups.items():
            n = len(group)
            n_train = max(1, int(n * config.splitting.train))
            n_val = max(1, int(n * config.splitting.validation)) if n > 2 else 0
            n_test = n - n_train - n_val
            family_splits = ['train'] * n_train + ['validation'] * n_val + ['test'] * n_test
            rng.shuffle(family_splits)
            for s, sp in zip(group, family_splits):
                s.split = sp

    return scenarios

def cmd_generate(args):
    """
    Main handler for the 'generate' CLI command.
    Orchestrates the entire end-to-end dataset creation process.
    """
    
    import time
    start_time = time.time()

    # 1. Bootstrapping and Config Validation
    config = load_generation_config(args.config)
    config.save_full_state = args.save_full_state
    validate_config(config)
    
    output_dir = Path(args.output)
    if args.overwrite and output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Metadata Archiving for Reproducibility
    from .config import _load_yaml_with_includes
    import json
    
    full_yaml_dict = _load_yaml_with_includes(Path(args.config))
    project_root = Path(__file__).parent.parent
    sim_json_path = project_root / full_yaml_dict.get('simulation_config_path', 'configs/simulation_config.json')
    with open(sim_json_path, 'r') as f:
        sim_data = json.load(f)
        
    # Remove boundary conditions from the base simulator config as they are 
    # dynamically overridden during synthetic generation.
    bc_keys = [
        'mass_flow', 'p_inlet', 'p_outlet', 'T_inlet', 'T_outlet', 
        'bc_mode', 'inlet_times_hr', 'inlet_abs_values', 'inlet_transition',
        'outlet_times_hr', 'outlet_abs_values', 'outlet_transition',
        'inlet_file', 'outlet_file', 'tm_file', 'ss_file', 'ss_matching_data'
    ]
    for k in bc_keys:
        sim_data.pop(k, None)
        
    full_metadata = {
        'generation_time_seconds': None,  # Will be updated at the end
        'generator_config': full_yaml_dict,
        'simulator_config': sim_data
    }
    
    # Initial save of metadata before running (in case of crash)
    save_metadata(full_metadata, output_dir)
    config_hash = compute_config_hash(full_metadata)
    
    # Initialize the ledger tracking simulation successes/failures
    manifest = ManifestManager(
        output_dir, 
        generator_version="1.0.0", 
        simulator_version="ISG_1.0",
        config_hash=config_hash
    )
    
    # 3. Procedural Scenario Sampling
    scenarios = _sample_scenarios(config, args.n_scenarios, args.seed, args)
    
    if args.dry_run:
        print(f"DRY RUN: Sampled {len(scenarios)} scenarios.")
        print("First 3 scenarios:")
        for s in scenarios[:3]:
            print(f"  {s.scenario_id}: {s.scenario_family} | {s.history_pattern} | {s.split}")
        return
        
    # 4. Multi-Processing Simulation Execution
    # Resume is natively handled inside run_parallel via manifest.is_completed
    run_parallel(scenarios, config, manifest, output_dir, args.workers)
    
    # -------------------------------------------------------------
    # 5. POST-PROCESSING (ML Prep)
    # -------------------------------------------------------------
    
    print("Computing normalization statistics for train split...")
    # Computes global mean/std over the training set to prevent data leakage from val/test
    compute_and_save_normalization(output_dir)
    
    print("Generating ML sliding windows...")
    manifest_df = manifest._load()
    accepted_cases = manifest_df[manifest_df['status'] == 'ACCEPTED']
    
    windows_created = 0
    # Flatten continuous trajectories into supervised ML sliding windows
    for _, row in accepted_cases.iterrows():
        sid = row['scenario_id']
        split = row['split']
        out_path = row['output_path']
        
        p = Path(out_path)
        if not p.exists():
            # Fallback if out_path was saved as truly relative to output_dir
            p = output_dir / p
            
        if p.exists():
            import pandas as pd
            traj_df = pd.read_parquet(p)
            windows = generate_windows(traj_df, sid, config.windows, seed=hash(sid) % (2**32))
            if windows:
                win_path = output_dir / split / "windows" / f"{sid}_windows.parquet"
                save_windows(windows, str(win_path))
                windows_created += len(windows)
                
    print(f"Successfully generated {windows_created} ML sliding windows.")
    
    end_time = time.time()
    generation_time = end_time - start_time
    print(f"Total generation time: {generation_time:.2f} seconds.")
    
    # Update metadata with final timing
    full_metadata['generation_time_seconds'] = generation_time
    save_metadata(full_metadata, output_dir)

def cmd_coverage(args):
    """Handler for 'coverage' command: Outputs statistical distribution of dataset."""
    output_dir = Path(args.dataset)
    manifest = ManifestManager(output_dir)
    report = compute_coverage_report(manifest)
    
    save_coverage_report(report, output_dir / "metadata" / "coverage.json")
    print("Coverage report generated:")
    import pprint
    pprint.pprint(report)

def cmd_validate(args):
    """Handler for 'validate' command: Checks dataset physical integrity."""
    output_dir = Path(args.dataset)
    manifest = ManifestManager(output_dir)
    df = manifest._load()
    print(f"Validating dataset at {args.dataset}...")
    print(f"Total scenarios in manifest: {len(df)}")
    print(f"Accepted: {len(df[df['status'] == 'ACCEPTED'])}")
    print(f"Rejected: {len(df[df['status'] == 'REJECTED'])}")
    
    # Check if files exist to catch data corruption or accidental deletions
    missing_files = 0
    for p in df['output_path']:
        path = Path(p)
        if not path.is_absolute():
            path = output_dir / path
        if not path.exists():
            missing_files += 1
    
    print(f"Missing parquet files: {missing_files}")
    if missing_files == 0:
        print("Dataset validation passed!")

def main():
    """Main CLI router mapping terminal arguments to internal functions."""
    parser = argparse.ArgumentParser(description="KBA-HRM Synthetic Training Data Generator")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Generate command config
    parser_gen = subparsers.add_parser("generate", help="Generate synthetic dataset")
    parser_gen.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser_gen.add_argument("--output", type=str, required=True, help="Output directory")
    parser_gen.add_argument("--n-scenarios", type=int, default=100, help="Number of scenarios")
    parser_gen.add_argument("--seed", type=int, default=42, help="Master random seed")
    parser_gen.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    parser_gen.add_argument("--dry-run", action="store_true", help="Sample scenarios without simulating")
    parser_gen.add_argument("--resume", action="store_true", help="Resume from existing manifest")
    parser_gen.add_argument("--scenario-family", type=str, help="Filter to specific family")
    parser_gen.add_argument("--split", type=str, help="Force a specific split (train, validation, test)")
    parser_gen.add_argument("--max-failures", type=int, default=0, help="Abort if failures exceed this number")
    parser_gen.add_argument("--overwrite", action="store_true", help="Overwrite existing dataset directory")
    parser_gen.add_argument("--scenario-file", type=str, help="Load scenarios from YAML")
    parser_gen.add_argument("--save-full-state", action="store_true", help="Save full simulator state")
    
    # Coverage command config
    parser_cov = subparsers.add_parser("coverage", help="Generate coverage report")
    parser_cov.add_argument("--dataset", type=str, required=True, help="Dataset directory")
    
    # Validate command config
    parser_val = subparsers.add_parser("validate", help="Validate dataset integrity")
    parser_val.add_argument("--dataset", type=str, required=True, help="Dataset directory")
    
    args = parser.parse_args()
    
    if args.command == "generate":
        cmd_generate(args)
    elif args.command == "coverage":
        cmd_coverage(args)
    elif args.command == "validate":
        cmd_validate(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

#!/bin/bash
# run_generation_full.sh
# This script runs the data generation process using all possible CLI arguments
# with their default or illustrative values.

# Exit immediately if a command exits with a non-zero status
set -e

# ==============================================================================
# REQUIRED ARGUMENTS
# ==============================================================================
# --config: Path to the Phase 1 simulation configuration YAML file
CONFIG_FILE="data_generation/configs/simulation.yaml"

# --output: Directory where the dataset will be generated
OUTPUT_DIR="data/full_dataset_run"

# ==============================================================================
# OPTIONAL ARGUMENTS (Set to defaults or example values)
# ==============================================================================
# --n-scenarios: Number of scenarios to generate (default: 100)
N_SCENARIOS=5000

# --seed: Master random seed for reproducibility (default: 42)
SEED=42

# --workers: Number of parallel workers (default: 1, set higher for actual runs)
WORKERS=1

# --max-failures: Abort if failures exceed this number (default: 0)
MAX_FAILURES=0

# ==============================================================================
# FLAGS (Uncomment to enable)
# ==============================================================================
# --dry-run: Sample scenarios without actually simulating them
# DRY_RUN_FLAG="--dry-run"
DRY_RUN_FLAG=""

# --resume: Resume generation from an existing manifest in the output directory
# RESUME_FLAG="--resume"
RESUME_FLAG=""

# --overwrite: Overwrite the existing dataset output directory if it exists
# OVERWRITE_FLAG="--overwrite"
OVERWRITE_FLAG=""

# --save-full-state: Extract and save full spatial state matrices (P, F, T) for every node
# SAVE_FULL_STATE_FLAG="--save-full-state"
SAVE_FULL_STATE_FLAG=""

# ==============================================================================
# OVERRIDE ARGUMENTS (Leave empty to use config values)
# ==============================================================================
# --scenario-family: Force all generated scenarios to belong to a specific family
# (e.g. "outlet_flow_step", "inlet_pressure_drop", "fsm_continuous")
SCENARIO_FAMILY_ARG=""
# SCENARIO_FAMILY_ARG="--scenario-family outlet_flow_step"

# Note: Train/validation/test splits are assigned during Phase 2 (`prepare-ml`)
# via `data_generation/configs/ml_prep.yaml`, not during Phase 1 `generate`.

# --scenario-file: Directly load a specific list of pre-defined scenarios from a YAML file
SCENARIO_FILE_ARG=""
# SCENARIO_FILE_ARG="--scenario-file my_scenarios.yaml"

echo "Running data generation with all possible arguments..."

python -m data_generation generate \
    --config "$CONFIG_FILE" \
    --output "$OUTPUT_DIR" \
    --n-scenarios "$N_SCENARIOS" \
    --seed "$SEED" \
    --workers "$WORKERS" \
    --max-failures "$MAX_FAILURES" \
    $DRY_RUN_FLAG \
    $RESUME_FLAG \
    $OVERWRITE_FLAG \
    $SAVE_FULL_STATE_FLAG \
    $SCENARIO_FAMILY_ARG \
    $SCENARIO_FILE_ARG

echo "Generation script finished successfully."

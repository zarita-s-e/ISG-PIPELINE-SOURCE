#!/bin/bash
# ==============================================================================
# DATA GENERATION PIPELINE RUNNER
# ==============================================================================
# This script runs both Phase 1 (Physics Simulation) and Phase 2 (ML Prep).
# You can override the default number of scenarios and workers by passing arguments:
# Usage: ./run_pipeline.sh [N_SCENARIOS] [WORKERS]
# Example: ./run_pipeline.sh 5000 16
# ==============================================================================

# Default arguments (if not provided via terminal)
N_SCENARIOS=${1:-1000}       # Default: 1000 scenarios
WORKERS=${2:-8}              # Default: 8 CPU workers

# Fixed Paths
DATASET_DIR="dataset_output"
ML_READY_DIR="dataset_output_ml"

SIM_CONFIG="data_generation/configs/simulation.yaml"
ML_CONFIG="data_generation/configs/ml_prep.yaml"

echo "========================================================"
echo " Starting PipeTwin-450 Pipeline Generation"
echo "========================================================"
echo " - Scenarios: $N_SCENARIOS"
echo " - Workers:   $WORKERS"
echo " - Output:    $DATASET_DIR"
echo "========================================================"

# ---------------------------------------------------------
# PHASE 1: PHYSICS GENERATION
# ---------------------------------------------------------
echo ""
echo "[PHASE 1] Generating Physics Simulations..."
python -m data_generation.cli generate \
  --config "$SIM_CONFIG" \
  --output "$DATASET_DIR" \
  --n-scenarios "$N_SCENARIOS" \
  --workers "$WORKERS" \
  --overwrite

if [ $? -ne 0 ]; then
    echo "Error: Phase 1 Generation failed."
    exit 1
fi

# ---------------------------------------------------------
# PHASE 2: ML PREPARATION
# ---------------------------------------------------------
echo ""
echo "[PHASE 2] Formatting ML Dataset..."
python -m data_generation.cli prepare-ml \
  --dataset "$DATASET_DIR" \
  --config "$ML_CONFIG" \
  --output "$ML_READY_DIR"

if [ $? -ne 0 ]; then
    echo "Error: Phase 2 ML Prep failed."
    exit 1
fi

echo ""
echo "========================================================"
echo " Pipeline Complete! 🎉"
echo " ML Dataset is ready at: $ML_READY_DIR"
echo "========================================================"

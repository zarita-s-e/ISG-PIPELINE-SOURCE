#!/bin/bash
# ==============================================================================
# KAGGLE & CLOUD EXECUTION PIPELINE RUNNER
# ==============================================================================
# Usage: ./archive/legacy_scripts/run_kaggle.sh [N_SCENARIOS] [WORKERS] [GDRIVE_TARGET_PATH]
# Example: ./archive/legacy_scripts/run_kaggle.sh 5000 16 /content/drive/MyDrive/PipeTwin_Outputs
# ==============================================================================

N_SCENARIOS=${1:-5000}
WORKERS=${2:-16}
GDRIVE_PATH=${3:-"/content/drive/MyDrive/PipeTwin_Outputs"}

SIM_DIR="dataset_output"
ML_DIR="dataset_output_ml"

SIM_CONFIG="data_generation/configs/simulation.yaml"
ML_CONFIG="data_generation/configs/simulation.yaml"

echo "========================================================"
echo " Starting PipeTwin-450 Kaggle High-Performance Execution"
echo "========================================================"
echo " - Scenarios:     $N_SCENARIOS"
echo " - Workers:       $WORKERS"
echo " - Sim Directory: $SIM_DIR"
echo " - ML Directory:  $ML_DIR"
echo " - GDrive Target: $GDRIVE_PATH"
echo "========================================================"

# 1. Environment & Package Verification
echo "[STEP 1] Verifying Dependencies..."
pip install -q pyarrow pandas scipy numpy numba pyyaml plotly duckdb

# 2. Phase 1: Physics Simulation Generation
echo ""
echo "[STEP 2] Phase 1: Running Physics Simulations ($N_SCENARIOS scenarios across $WORKERS workers)..."
python -m data_generation generate \
  --config "$SIM_CONFIG" \
  --output "$SIM_DIR" \
  --n-scenarios "$N_SCENARIOS" \
  --workers "$WORKERS" \
  --overwrite

if [ $? -ne 0 ]; then
    echo "❌ Error: Phase 1 Generation failed."
    exit 1
fi

# 3. Phase 2: ML Dataset Formatting & Window Extraction
echo ""
echo "[STEP 3] Phase 2: Preparing ML Datasets..."
python -m data_generation prepare-ml \
  --dataset "$SIM_DIR" \
  --config "$ML_CONFIG" \
  --output "$ML_DIR"

if [ $? -ne 0 ]; then
    echo "❌ Error: Phase 2 ML Prep failed."
    exit 1
fi

# 4. Phase 3: Zipping & Exporting (Disabled)
echo ""
echo "[STEP 4] Phase 3: Compressing (Google Drive Export Skipped)..."
# python export_to_gdrive.py \
#   --sim-dir "$SIM_DIR" \
#   --ml-dir "$ML_DIR" \
#   --gdrive-folder "$GDRIVE_PATH"

echo ""
echo "========================================================"
echo " Kaggle Execution Complete! ML datasets are in $ML_DIR 🎉"
echo "========================================================"

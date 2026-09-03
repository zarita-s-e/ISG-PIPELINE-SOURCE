# KBA-HRM Pipeline Simulator Tests

This directory contains unit tests for verifying the simulation logic and GUI data handling.

## Running Tests

### 1. Simulation Logic Tests
Verifies the physics engine and boundary condition interpolation.
```bash
python3 tests/test_boundary_logic.py
```

### 2. GUI Logic Tests
Verifies CSV import, table validation, and dynamic UI updates (using offscreen rendering).
```bash
QT_QPA_PLATFORM=offscreen python3 tests/test_gui_manual.py
```

## Test Contents
- `test_boundary_logic.py`: Tests `ISGpipelineModel.py` functions for individual transition times (scalar vs array support).
- `test_gui_manual.py`: Tests `GUI.py` methods for CSV parsing (2 and 3 columns) and table-to-array conversion.

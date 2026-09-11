# KBA-HRM Synthetic Data Generator

The **Synthetic Data Generator** is a modular framework designed to automatically synthesize massive datasets of realistic transient pipeline operations. It bridges a high-fidelity gas dynamics simulator with a stochastic scenario generation engine, allowing the automated creation of training data for data-driven surrogate models (e.g., PINNs, LSTMs).

## Core Philosophy
The core principle of this generator is that **synthetic data quality depends on scenario coverage and realistic temporal histories, not on replacing simulator physics**. Thus, the generator strictly acts as an orchestration layer—crafting dynamic boundary constraints (mass flow and pressure schedules) and feeding them into the authoritative high-fidelity ODE simulator engine.

## Pipeline Architecture

The data generation pipeline operates in a sequential, highly decoupled architecture:

### 1. Hybrid Configuration Layer (`config.py` & `configs/`)
The engine leverages a dual-configuration architecture to maintain a strict separation between physical constants and dynamic ML training boundaries:
* **Static Simulator Config (`TRANSIENT CASE.json`)**: Sourced directly from the physics engine directory. Contains fundamental pipeline properties (diameter, roughness, elevation grids, PVT fluid composition paths, spatial node counts) and rigorous numerical solver limits (e.g., `rtol`, `atol`).
* **Dynamic Scenario Config (`configs/*.yaml`)**: A modular YAML tree composed of:
  * `simulation.yaml`: The entry point for Phase 1 simulation (aggregates events, envelope, etc.).
  * `ml_prep.yaml`: The entry point for Phase 2 ML prep (aggregates windows, splitting, etc.).
  * `envelope.yaml`: Defines operational boundaries (max/min pressures, flow limits).
  * `events.yaml`: Defines transient injection probabilities (e.g., ramp-ups, sudden shutdowns, oscillating demands).
  * `windows.yaml`: Defines historical simulation timing and the train/test/val dataset split ratios.

### 2. Scenario Generation (`scenario.py`)
This module is responsible for the stochastic synthesis of the operational scenarios. For a given random seed, it:
1. Samples a valid initial **base operating point** from the `envelope.yaml`.
2. Sprinkles time-series **operational events** governed by the probability matrices in `events.yaml` across the simulation duration.
3. Compiles these events into a dense, interpolated **Absolute Boundary Schedule** (timeseries arrays for `m_inlet_kg_s` and `m_outlet_kg_s`).

### 3. Simulation Orchestrator (`runner.py`)
The runner bridges the gap between the synthetic schedules and the `Engine`.
* It bypasses the simulator's standard boundary logic using the **Absolute Schedule Boundary Override**, forcing the physics engine to strictly adhere to the synthesized `scenario.py` mass flows.
* It parses the static constraints from the `TRANSIENT CASE.json` file (including Drift Correction policies) and initializes the ODE solver.
* Executed scenarios that violate pressure safety constraints or fail solver integration are caught, tagged as `REJECTED`, and discarded, ensuring only physically-valid training data is exported.

### 4. Data Export & Verification
* **Trajectories (`.parquet`)**: Successful runs are saved as compressed Parquet arrays partitioned securely into `train/`, `test/`, and `val/` subdirectories.
* **Manifest (`manifest.parquet`)**: A centralized ledger tracking the generated seed, scenario ID, configuration metadata, split assignment, and ultimate generation status (SUCCESS vs REJECTED).

## Usage

### 1. Generating Data
Run the generator using the CLI module. You can dictate the number of parallel workers and the scenarios:

```bash
# Activate your environment
source venv/bin/activate

# Execute a 5-scenario batch with 5 parallel workers
python -m data_generation generate \
  --config data_generation/configs/simulation.yaml \
  --output data/validation_5_runs \
  --n-scenarios 5 \
  --seed 42 \
  --workers 5
```

### 2. Visual Validation Reports
A standalone verification script (`generate_report.py`) is provided in the project root to aggregate generated parquet data and produce visual plots (mass flow boundaries and resultant pipeline pressure dynamics) to ensure the scenario configurations translate to realistic physical behavior.

```bash
python generate_report.py --dir data/validation_5_runs
```

This will output `validation_data.csv`, `flows_report.png`, and `pressures_report.png` in the specified directory.

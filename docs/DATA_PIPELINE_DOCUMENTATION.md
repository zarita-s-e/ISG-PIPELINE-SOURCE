# KBA-HRM Synthetic Training Data Pipeline Documentation

## 1. Overview
The primary purpose of the data generation workflow is to automatically produce high-quality, physics-compliant synthetic trajectories for training a fast Machine Learning (ML) surrogate model (e.g., LSTM, Transformer) of the KBA-HRM high-fidelity transient simulator. The core design principle is that the **simulator is the teacher**—the ML model should learn the simulator mapping without independently rediscovering fixed pipeline physics.

## 2. Pipeline Architecture
The pipeline automates the generation of temporal ML windows via a rigorous end-to-end lifecycle:

1. **Scenario Generation**: Sample valid operating envelopes (e.g., KBA/HRM flow and pressure limits).
2. **Initial Steady State**: Solve for a physically valid initial state using the steady-state solver.
3. **Pre-Event History**: Generate a realistic operational history (stable, drift, ramp, oscillation) before injecting an event, allowing ML to learn dynamic state and linepack memory.
4. **Event Injection**: Inject defined operational events (e.g., KBA shutdown, partial reductions, HRM withdrawal changes, combined disturbances).
5. **Transient Simulation**: Run the high-fidelity simulator and capture outputs at KBA, HRM, and (optionally) internal nodes.
6. **Numerical Validation**: Run strict validation checks (mass conservation, solver success, finite values, pressure/temperature limits). Reject and log cases that fail.
7. **Serialization**: Save the continuous trajectory output as compressed Parquet files.
8. **Window Extraction**: Slide a window across the continuous trajectory to create discrete, fixed-timestep ML samples comprising a **history slice** and a **target slice**, strictly avoiding temporal data leakage.
9. **Manifest & Normalization**: Record metadata for reproducibility in a ledger (`manifest.parquet`) and compute global normalization statistics (mean/std/min/max) using *only* the training split to avoid test leakage.

## 3. Codebase Directory Structure
The implementation of the pipeline resides primarily in the `data_generation/` package. The structure with descriptions is as follows:

```text
data_generation/
├── __init__.py             
├── __main__.py             # Entry point for module execution (python -m data_generation)
├── cli.py                  # Command-line interface for the generator
├── config.py               # Configuration schemas and validation logic
├── coverage.py             # Generates coverage metrics and dataset histograms
├── derived_labels.py       # Calculates ML labels from trajectories (e.g., critical pressure time)
├── distributions.py        # Logic for sampling variables from defined operating envelopes
├── events.py               # Definitions for operational events (shutdown, reduction, etc.)
├── generate_report.py      # Generates summaries and plots from the manifest ledger
├── history.py              # Generates realistic pre-event operational histories (ramps, drift, etc.)
├── manifest.py             # Ledger manager tracking all simulation outcomes and metadata
├── parallel.py             # Multiprocessing orchestrator for parallel case execution
├── runner.py               # Adapter interfacing with the core high-fidelity pipeline simulator
├── scenario.py             # Dataclasses defining the abstract simulation scenario objects
├── serialization.py        # Saves pipeline states to Parquet files and calculates normalization
├── showcase.py             # Script to demonstrate and plot specific event scenarios
├── validation.py           # Physical and numerical acceptance tests (mass balance, solver success, etc.)
├── windows.py              # Slices continuous trajectories into strict history/future ML windows
├── event_showcase/         # Output directory for event visualizations
└── tests/                  # Unit and integration tests for the generation pipeline
```

## 4. Data Flow & Processing Steps

### 4.1. Simulation Configuration (`configs/simulation_config.json`)
The simulator relies on a fixed geometry and physical properties configuration. 
- **Fixed properties**: Diameter, roughness, number of nodes, PVT tables, gas composition.
- **Dynamic operating states**: Boundary conditions (`mass_flow`, `p_inlet`, `p_outlet`, `T_inlet`), time endpoints (`t_end`), solver tolerances (`rtol`, `atol`), maximum step size (`max_step`), and model calibration settings (e.g., `kc_multiplier`, drift info).

### 4.2. Generation and Slicing (`windows.py`)
To train ML models, the raw, variable-timestep outputs from the SciPy ODE solver are processed:
- **Resampling**: The trajectory is linearly interpolated onto a rigid, regularly spaced time array (e.g., every 60 seconds).
- **History Masking**: A sliding window of size `history_length_minutes` is extracted (`time <= t_start`).
- **Target Masking**: The forecast block is extracted exclusively after `t_start` (`t_start < time <= t_start + forecast_horizon_minutes`).
- **Modes**: Windows can support "forecasting" (predicting based purely on history) or "what-if" modeling (predicting based on history plus a hypothetical future operating schedule).

### 4.3. Serialization & Normalization (`serialization.py`)
- **Continuous Trajectories**: Saved in Parquet with custom JSON metadata injected directly into the PyArrow schema metadata for self-description.
- **Normalization Ledger**: A pass over all **ACCEPTED** simulations in the **train** split computes global statistics (`mean`, `std`, `min`, `max`, `p05`, `p95`) for all physical variables.

---

## 5. Final Dataset Structure and Schemas (As Implemented)

### 5.1. Directory Structure
Based on the implementation in the codebase, the generated dataset strictly follows this structure:
```text
data_out/
├── manifest.parquet              # Global ledger tracking all simulated scenarios
├── metadata/
│   ├── generation_config.json    # The configuration used to generate this dataset
│   └── normalization.json        # Global scaling statistics (computed on train split)
├── train/
│   ├── trajectories/             # Continuous Parquet trajectories (e.g. S000000.parquet)
│   └── windows/                  # Sliced ML window files
│       └── S000000_windows.parquet
├── validation/
│   ├── trajectories/
│   └── windows/
└── test/
    ├── trajectories/
    └── windows/
```

### 5.2. `manifest.parquet` Exact Schema
The manifest acts as an append-only ledger. Actual extraction from `manifest.parquet` shows the following strict columns:

| Column | Data Type | Description |
|--------|-----------|-------------|
| `scenario_id` | String | Unique identifier (e.g., `"S000000"`). |
| `seed` | Integer | Deterministic random seed used (e.g., `383329927`). |
| `scenario_family` | String | Event class (e.g., `"kba_recovery"`, `"normal"`). |
| `history_pattern` | String | Pre-event pattern (e.g., `"stable"`, `"ramp"`). |
| `generator_version` | String | Generator software version string. |
| `simulator_version` | String | Underlying simulator version string. |
| `config_hash` | String | MD5 hash of the generation config dict. |
| `event_time` | Float | Timestamp of the event injection (seconds). |
| `simulation_end` | Float | Final simulation time (seconds). |
| `history_duration` | Float | Duration of the history period before the event. |
| `forecast_horizon` | Float | Duration of the simulated future after the event. |
| `status` | String | Simulator status (`"ACCEPTED"` or `"REJECTED"`). |
| `validation_status` | String | Result of validation (`"PASS"` / `"FAIL"`). |
| `reason` | String | Reason for rejection, if any. |
| `output_path` | String | Relative or absolute path to the trajectory Parquet file. |
| `split` | String | Data split (`"train"`, `"validation"`, `"test"`). |
| `critical_pressure_time_s` | Float | **Derived label**: Time when pressure crossed critical threshold. |
| `linepack_recovery_time_s` | Float | **Derived label**: Time when linepack recovered. |

### 5.3. Continuous Trajectory Schema (`trajectories/Sxxxxxx.parquet`)
The actual generated `.parquet` files for trajectories contain a flat, columnar time-series representing the pipeline state, along with heavy internal matrices if enabled.

**Columns:**
- **Time**: `time_s` (Float)
- **KBA Boundary**: `kba_pressure_Pa`, `kba_flow_kg_s`, `kba_temperature_K` (Floats)
- **HRM Boundary**: `hrm_pressure_Pa`, `hrm_flow_kg_s`, `hrm_temperature_K` (Floats)
- **Control Targets**: `inlet_target_kg_s`, `outlet_target_kg_s` (Floats)
- **Global States**: `linepack_kg` (Float)
- **Derived Flow**: `delta_linepack_kg_s` (Float)
- **Internal Spatial Nodes (Pressures)**: `P_node_0` through `P_node_79` (Floats)
- **Internal Spatial Segments (Flows)**: `F_seg_0` through `F_seg_78` (Floats)

**PyArrow Metadata:**
Crucially, every trajectory file embeds a JSON string in its PyArrow schema metadata under the key `b"scenario"`. This makes every Parquet file 100% self-describing. The embedded JSON contains:
- `scenario_id`, `seed`, `scenario_family`, `history_pattern`
- `initial_conditions`: `{mass_flow, p_inlet, p_outlet, T_inlet, T_outlet}`
- `pre_event_schedule`: `{times_hr: [...], values: [...], transition_time: [...]}`
- `event_schedule`: `{times_hr: [...], values: [...], transition_time: [...]}`
- `post_event_schedule`: `{times_hr: [...], values: [...], transition_time: [...]}`
- `simulation_start`, `event_time`, `simulation_end`, `output_sampling_interval`
- `steady_hold_duration`, `dynamic_history_duration`, `total_pre_incident_duration`
- `split`, `scenario_class`

### 5.4. ML Windows Schema (`windows/Sxxxxxx_windows.parquet`)
Windows are sliced from the resampled trajectories and then vertically flattened to optimize PyTorch `DataLoader` performance. 

The schema contains **all 169 columns from the trajectory file** (e.g., `time_s`, KBA/HRM boundary states, and all `P_node_X` and `F_seg_X` columns), plus the following window-specific metadata columns:

| Column | Data Type | Description |
|--------|-----------|-------------|
| `window_id` | Integer | Unique ID for the specific slice. |
| `scenario_id` | String | Identifies the parent scenario (e.g., `"S000000"`). |
| `window_t_start` | Float | The `t=0` absolute simulation time marking the division between history and forecast. |
| `mode` | String | Intended application mode (e.g., `"forecasting"`, `"what_if"`). |
| `partition` | String | **Critical key**. Denotes the row's purpose. Values are: `"history"` (the past lookback features), `"future_prescribed_inputs"` (the boundary flow controls for the future), or `"future_responses"` (the target labels to predict). |

*Note: In the `history` and `future_responses` partitions, `time_s` represents normalized time offsets relative to `window_t_start` (e.g., `-3600.0` for one hour ago, `0.0` for current time, `3600.0` for one hour ahead).*

### 5.5. `normalization.json` Schema
Global scaling factors for neural network normalization, strictly calculated *only* over the `train` split.
```json
{
  "kba_pressure_Pa": {
    "mean": 6500000.0,
    "std": 150000.0,
    "min": 6000000.0,
    "max": 7200000.0,
    "p05": 6100000.0,
    "p95": 7100000.0
  }
}
```

---
id: REF-DG-SERIALIZATION
title: "data_generation/simulation/serialization.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Serialization"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/serialization.py"
  - "data_generation/pool_io.py"
---

# `data_generation/simulation/serialization.py`

Verified against `data_generation/simulation/serialization.py` (74 lines) and `test_dataset_full_state/`.

---

## 1. Overview

`data_generation/simulation/serialization.py` handles disk persistence for Phase-1 raw physics trajectories (`.parquet` via `pyarrow`) and dataset-level reproducibility metadata (`metadata/generation_config.json`).

> [!NOTE]
> **Stale Module Header Comment (`lines 5-7`):** The header comment states *"Also calculates the global normalization statistics (mean/std/min/max) across the training set"*. No normalization logic exists in `serialization.py` (or anywhere in Phase 1).

---

## 2. Function Reference

### 2.1 `save_trajectory` (`serialization.py:19-65`)

```python
def save_trajectory(
    result: SimulationResult,
    scenario: Scenario,
    output_path: Path,
) -> None:
```

#### Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `result` | `SimulationResult` | Successful simulation output (`result.status == "SUCCESS"`, length-$M$ time series). |
| `scenario` | `Scenario` | Scenario specification; provides conditioning multipliers and full JSON header metadata. |
| `output_path` | `Path` | Target `.parquet` file (`<output>/trajectories/SXXXXXX.parquet` or `<output>/rejected/trajectories/SXXXXXX.parquet`). Parent directories are created automatically (`line 64`). |

#### Step-by-Step Serialization

1. **Base Boundary & Inventory Columns (`lines 29-38`):** Builds an 8-key dict (`time_s`, `inlet_pressure_Pa`, `inlet_flow_kg_s`, `inlet_temperature_K`, `outlet_pressure_Pa`, `outlet_flow_kg_s`, `outlet_temperature_K`, `linepack_kg`).
2. **Broadcast Conditioning Scalars (`lines 41-43`):** Repeats `scenario.roughness_multiplier`, `scenario.kc_multiplier`, and `scenario.inlet_drift_kg_s` across all $M$ rows using `np.full_like(result.times, ...)` (stored safely as `float64` matching `result.times`; Parquet run-length / dictionary encoding compresses constant columns to negligible bytes).
3. **Optional 2D Spatial State Columns (`lines 46-54`):**
   - If `result.full_pressures is not None` (`--save-full-state`): appends `P_node_0` … `P_node_{N-1}` (`shape[0] == N`).
   - If `result.full_mass_flows is not None`: appends `F_seg_0` … `F_seg_{N-2}` (`shape[0] == N - 1` staggered segments).
   - If `result.full_temperatures is not None`: appends `T_node_0` … `T_node_{N-1}` (**never triggered in practice** because `engine.run_pipeline_simulation` omits `"temperatures"`, leaving `result.full_temperatures = None`).
4. **PyArrow Custom Schema Metadata & Write (`lines 60-65`):**
   - Converts `data_dict` via `pa.Table.from_pydict(data_dict)` (note: `import pandas as pd` at `line 11` is unused!).
   - Replaces table schema metadata with `{b"scenario": json.dumps(scenario.to_dict()).encode()}` via `table.replace_schema_metadata(custom_metadata)`.
   - Writes compressed Apache Parquet (`SNAPPY` default in PyArrow) via `pq.write_table(table, output_path)`.

---

### 2.2 `save_metadata` (`serialization.py:68-74`)

```python
def save_metadata(config_dict: Dict[str, Any], output_dir: Path) -> None:
```

| Parameter | Type | Meaning |
|---|---|---|
| `config_dict` | `Dict[str, Any]` | Reproducibility payload assembled in `cli.cmd_generate` (`cli.py:289-293`). |
| `output_dir` | `Path` | Root dataset directory; writes `<output_dir>/metadata/generation_config.json` with `json.dump(..., indent=2)`. |

---

## 3. File Schemas on Disk

### 3.1 Trajectory Parquet Schema (`trajectories/SXXXXXX.parquet`)

Row count $M$ equals the **non-uniform adaptive RK45 solver step count** (e.g. $M = 23\,151$ rows over $90\text{ h}$ in `test_dataset_full_state/trajectories/S000000.parquet`; Phase-2 `ml_prep/windows.py` later resamples onto a uniform `ml_sampling_dt_seconds` grid).

| Column Group | Column Name(s) | Dtype | Units | Present Without `--save-full-state`? | Present With `--save-full-state`? |
|---|---|---|---|---|---|
| Time | `time_s` | `float64` | $\text{s}$ | Yes | Yes |
| Inlet (Inlet) | `inlet_pressure_Pa` | `float64` | $\text{Pa}$ (abs) | Yes | Yes (`== P_node_0`) |
| Inlet (Inlet) | `inlet_flow_kg_s` | `float64` | $\text{kg/s}$ | Yes | Yes (`== F_seg_0`) |
| Inlet (Inlet) | `inlet_temperature_K` | `float64` | $\text{K}$ | Yes | Yes |
| Outlet (Outlet) | `outlet_pressure_Pa` | `float64` | $\text{Pa}$ (abs) | Yes | Yes (`== P_node_{N-1}`) |
| Outlet (Outlet) | `outlet_flow_kg_s` | `float64` | $\text{kg/s}$ | Yes | Yes (`== F_seg_{N-2}`) |
| Outlet (Outlet) | `outlet_temperature_K` | `float64` | $\text{K}$ | Yes | Yes |
| Inventory | `linepack_kg` | `float64` | $\text{kg}$ | Yes | Yes |
| Conditioning | `roughness_multiplier` | `float64` | — | Yes (constant) | Yes (constant) |
| Conditioning | `kc_multiplier` | `float64` | — | Yes (constant) | Yes (constant) |
| Conditioning | `inlet_drift_kg_s` | `float64` | $\text{kg/s}$ | Yes (constant) | Yes (constant) |
| Spatial $P$ | `P_node_0` … `P_node_{N-1}` | `float64` | $\text{Pa}$ (abs) | No | **Yes ($N$ cols)** |
| Spatial $\dot{m}$ | `F_seg_0` … `F_seg_{N-2}` | `float64` | $\text{kg/s}$ | No | **Yes ($N - 1$ cols)** |
| Spatial $T$ | `T_node_0` … `T_node_{N-1}` | `float64` | $\text{K}$ | No | **No** (`full_temperatures` is `None`) |

**Total column count:**
- Standard mode: **$11$ columns**.
- `--save-full-state` mode: **$11 + N + (N - 1) = 2N + 10$ columns** (verified on `test_dataset_full_state/trajectories/S000000.parquet` with $N = 40 \implies 90$ columns).

**Embedded Custom Schema Metadata:**
- Key `b"scenario"` $\to$ UTF-8 JSON bytes of `Scenario.to_dict()`.

---

### 3.2 `metadata/generation_config.json` Schema

Written twice during `cmd_generate` (`cli.py:296` before simulation with `"generation_time_seconds": null`, and `cli.py:327` after completion with elapsed seconds):

```json
{
  "generation_time_seconds": 142.87,
  "generator_config": {
    "simulation_config_path": "configs/simulation_config.json",
    "save_full_state": true,
    "class_a_ratio": 0.0,
    "steady_hold": { "duration_minutes": 30.0, "tolerances": { "...": 0.01 } },
    "parameter_sweep": { "roughness_multiplier": { "...": 1.0 }, "...": {} },
    "envelope": { "...": {} },
    "history": { "duration_minutes": [60, 120, 240, 360, 720], "patterns": { "...": 0.2375 } },
    "events": { "weights": { "...": 0.49 }, "ramp_minutes": [30, 45, 60, 120, 240], "parameters": { "...": {} } },
    "finite_values": { "enabled": true },
    "...all other top-level validation.yaml & windows.yaml sections...": {}
  },
  "simulator_config": {
    "diameter": 1.2192,
    "roughness": 7.47e-05,
    "n_nodes": 40,
    "pvt_file": "lookup_tables/pvt_...npz",
    "elevation_file": "data/elevation_profile.csv",
    "elevation_data": { "...": [] },
    "fluid_name": "Methane_96.4pct_...",
    "outlet_trip_pressure_barg": 40.0,
    "t_end": 324000.0,
    "rtol": 1e-05,
    "atol": 1e-05,
    "max_step": 14.0,
    "kc_multiplier": 1.024,
    "drift_info": { "...": false },
    "...all simulation_config.json keys EXCEPT the 18 stripped BC keys (cli.py:267-285)...": {}
  }
}
```

---

## 4. Worked Python Example: Inspecting a Trajectory & Its Embedded `Scenario` (Verified)

```python
import json
import pyarrow.parquet as pq
from data_generation.simulation.scenario import Scenario

path = "test_dataset_full_state/trajectories/S000000.parquet"
table = pq.read_table(path)

print("Rows:", table.num_rows, "| Cols:", len(table.column_names))
# Rows: 23151 | Cols: 90

# Recover full Scenario dataclass from Parquet footer without loading manifest.parquet
raw_scenario = json.loads(table.schema.metadata[b"scenario"].decode("utf-8"))
scenario = Scenario.from_dict(raw_scenario)
print(scenario.scenario_id, scenario.scenario_family, scenario.initial_conditions["mass_flow"])
```

---

## 5. Edge Cases & Gotchas

1. **`table.replace_schema_metadata` wipes Pandas metadata (`line 62`):** Because `pa.Table.from_pydict` has no Pandas index metadata anyway, `pq.read_table(path).to_pandas()` still works cleanly, though custom metadata readers must look up `b"scenario"` via `pyarrow.parquet.read_schema(path).metadata`.
2. **Duplicate boundary vs spatial columns in `--save-full-state`:** `inlet_pressure_Pa` duplicates `P_node_0`, `outlet_pressure_Pa` duplicates `P_node_{N-1}`, `inlet_flow_kg_s` duplicates `F_seg_0`, and `outlet_flow_kg_s` duplicates `F_seg_{N-2}`. Phase-2 `ml_prep` filters spatial columns as needed (see [../ml_and_analysis/README.md](../ml_and_analysis/README.md)).
3. **Non-uniform `time_s` spacing:** Never feed raw Phase-1 `trajectories/*.parquet` directly into fixed-step sequence models without resampling first (`time_s` step sizes vary dynamically between $<0.01\text{ s}$ and `max_step = 14.0 s`).

---

## 6. Cross-Links

- Upstream producer (`SimulationResult`, `_worker_run`): [runner.md](runner.md), [parallel.md](parallel.md)
- Companion ledger (`manifest.parquet`): [manifest.md](manifest.md)
- Downstream Phase-2 window extractor (`ml_prep`): [../ml_and_analysis/README.md](../ml_and_analysis/README.md)

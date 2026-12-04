# `configs/` — Simulator JSON Configurations

This document is the complete reference for the JSON configuration files under [`configs/`](../../configs/) (`simulation_config.json` and `17-9-26.json`), how every subsystem reads or mutates them, how their schema diverges from the GUI's current export format, and how they connect to the modular YAML configurations in [`data_generation/configs/`](../../data_generation/configs/).

---

## 1. Files in `configs/`

| File | Size | Modified | Tracked in Git | Role |
|---|---|---|---|---|
| `configs/simulation_config.json` | 12,932 B | 2026-09-17 | Yes (`M` in working tree) | **Live shared base configuration.** Default target of GUI export, `data_generation` Phase 1 (`simulation_config_path`), and `scenario_configurator.py`. |
| `configs/17-9-26.json` | 12,931 B | 2026-09-17 | Untracked (`??`) | **Point-in-time snapshot** saved on 17 Sep 2026 before changing operating point, roughness, and duration (`43200 s` = 12 h vs `324000 s` = 90 h). Never referenced in Python or shell code; loaded manually via the GUI's *Import Configuration* dialog. |

Both files have **identical top-level keys (38 keys)** and identical nested schemas. Only 9 leaf values differ between them (see [§4 Exact Diff](#4-exact-diff-simulation_configjson-vs-17-9-26json)).

---

## 2. Architecture & Data Flow (Shared-State Gotcha)

```
                     ┌──────────────────────────────────────────────┐
                     │        configs/simulation_config.json        │
                     └──────▲───────────────▲────────────────┬──────┘
                            │               │                │
       Export Configuration │               │ Save All       │ Read via simulation_config_path
       (default save path)  │               │ Configurations │ (default "configs/simulation_config.json")
                            │               │                ▼
                 ┌──────────┴───┐   ┌───────┴────────┐   ┌───────────────────────────────┐
                 │ GUI/         │   │ scenario_      │   │ data_generation/              │
                 │ main_window  │   │ configurator   │   │  • config.py (SimulatorSettings)
                 │ .py          │   │ .py (Streamlit)│   │  • cli.py (metadata archive)  │
                 └──────────────┘   └────────────────┘   └───────────────────────────────┘
```

> [!WARNING]
> **`configs/simulation_config.json` is mutable shared state.**
> 1. `GUI/main_window.py:1443` pre-fills `QFileDialog.getSaveFileName` with `<repo>/configs/simulation_config.json`. Saving a GUI session overwrites the base config used by synthetic data generation.
> 2. `data_generation/scenario_configurator.py:39,129-130,842` (`SIM_JSON = project_root / "configs" / "simulation_config.json"`) overwrites `simulation_config.json` in place whenever the user clicks *Save All Configurations*.
> 3. Re-exporting from the current GUI (`get_config_dict_for_export`, `GUI/main_window.py:2155-2255`) **changes the key set** (adds `mass_flow` and `hrm_trip_pressure_barg`, drops `outlet_trip_pressure_barg`, and sets `drift_info` to `null` unless a calibration run is active in memory — see [§5 Schema Drift](#5-schema-drift-on-disk-json-vs-gui-importexport)).

---

## 3. Complete Key-by-Key Reference

All units in the JSON files are **SI (`m`, `Pa` absolute, `K`, `kg/s`, `s`, dimensionless mole fractions)** except where explicitly noted in the key name or table (`outlet_trip_pressure_barg`, `optimal_roughness_mm`, `inlet_times_hr`, `ss_matching_data`, and human-readable `tm_models` diagnostics).

### 3.1 Pipeline Geometry & Discretization

| Key | Type | Units | `simulation_config.json` | `17-9-26.json` | Readers / Writers (`file:line`) | Notes |
|---|---|---|---|---|---|---|
| `diameter` | `float` | m | `1.2192` | `1.2192` | `data_generation/config.py:218`, `GUI/main_window.py:1155`, `data_generation/scenario_configurator.py:816` | 48-inch nominal pipeline internal diameter. |
| `roughness` | `float` | m | `7.47e-05` | `7.950000000000001e-05` | `data_generation/config.py:219`, `GUI/main_window.py:1157`, `scenario_configurator.py:817` | Stored in **meters** (`0.0747 mm` / `0.0795 mm`). GUI multiplies by `1000` on import (`L1157`) and divides by `1000` on export (`L2191`). |
| `n_nodes` | `int` | — | `40` | `40` | `data_generation/config.py:217`, `GUI/main_window.py:1159`, `scenario_configurator.py:217` | Number of spatial grid nodes ($N = 40 \implies 39$ segments of $\Delta x \approx 11{,}540.6\text{ m}$). |
| *(absent)* `length` | `float` | m | *(not in file; defaults to `450085.0`)* | *(not in file)* | `data_generation/config.py:226` (`sim_data.get("length", 450085.0)`), `scenario_configurator.py:815` | Total KBA→HRM length comes from `BV_x_z.csv` (`x[-1] = 450085.0 m`) in the engine, or `450085.0` fallback in `SimulatorSettings`. |
| `elevation_file` | `str \| null` | path | `"data/BV_x_z.csv"` | `"data/BV_x_z.csv"` | `data_generation/config.py:210,212,216`, `GUI/main_window.py:1228`, `scenario_configurator.py:818` | **Path gotcha:** `config.py:210,212` strips directory components with `os.path.basename()` and always resolves under `<repo>/data/<basename>`. |
| `elevation_data` | `list[list[str]] \| null` | `[m, m]` | `null` | `null` | `GUI/main_window.py:1303,2195` | Inline fallback table (`[["0.0","462"], ...]`) exported by GUI only when *Export file paths only* is unchecked or no `elevation_file` is set. Ignored by `data_generation`. |

### 3.2 Fluid & Thermodynamics

| Key | Type | Units | `simulation_config.json` | `17-9-26.json` | Readers / Writers (`file:line`) | Notes |
|---|---|---|---|---|---|---|
| `pvt_file` | `str` | path | `"lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"` | same | `data_generation/config.py:209,211,215`, `GUI/main_window.py:1210` | **Path gotcha:** `config.py:209,211` takes `os.path.basename()` and resolves under `<repo>/lookup_tables/<basename>`. |
| `fluid_name` | `str` | — | `"Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct"` | same | `data_generation/config.py:220`, `GUI/main_window.py:2196` (exported; not read in `import_configuration`), `engine/properties.py:188` | Compared case-insensitively against `metadata["fluid_name"]` in the NPZ (`"Multi-Component Mixture"`), triggering a benign mismatch warning on every load. |
| `use_lru_cache` | `bool` | — | `true` | `true` | `GUI/main_window.py:1195,1590,2211`, `GUI/threads.py:206` | Passed by GUI worker threads to `run_pipeline_simulation`. Ignored by `data_generation` (`SimulatorSettings` does not read it). |
| `gas_composition` | `dict[str, float]` | mol frac | 15 components (see table below) | same | `GUI/main_window.py:1307,2212`, `data_generation/analysis/dashboard.py` | Used by the GUI Fluid tab and dashboard display; **not** read by the engine at runtime (the engine uses the pre-tabulated `pvt_file`). Sum = `0.999695` (re-normalized to `1.0` when generating NPZ tables). |

#### `gas_composition` exact values (identical in both files)

| Component | Value | Component | Value | Component | Value |
|---|---:|---|---:|---|---:|
| `Methane` | `0.963636` | `Propane` | `0.00144` | `Isopentane` | `6.6e-05` |
| `Nitrogen` | `0.021844` | `IsoButane` | `0.000175` | `n-Hexane` | `3.5e-05` |
| `Ethane` | `0.01216` | `n-Butane` | `0.000163` | `n-Pentane` | `2e-05` |
| `CarbonDioxide` | `0.000156` | `Neopentane`, `n-Heptane`, `n-Octane`, `n-Nonane`, `n-Decane` | `0.0` (each) | **Total** | **`0.999695`** |

### 3.3 Steady-State / Initial Operating Point & Trip Threshold

| Key | Type | Units | `simulation_config.json` | `17-9-26.json` | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|---|
| `p_inlet` | `float` | Pa (abs) | `7106325.0` (`70.05 barg`) | `6013325.0` (`59.00 barg`) | `GUI/main_window.py:1164`, stripped in `data_generation/cli.py:269` | Converted in GUI via $P_{\text{barg}} = P_{\text{Pa}}/10^5 - 1.01325$. Overridden per scenario in `data_generation`. |
| `p_outlet` | `float` | Pa (abs) | `6578324.999999999` (`64.77 barg`) | `5888325.0` (`57.75 barg`) | `GUI/main_window.py:1167`, stripped in `cli.py:270` | Initial/steady-state HRM outlet pressure. |
| `T_inlet` | `float` | K | `319.15` (`46.00 °C`) | `309.15` (`36.00 °C`) | `GUI/main_window.py:1170`, stripped in `cli.py:271` | Converted via $T_{^\circ\text{C}} = T_{\text{K}} - 273.15$. |
| `T_outlet` | `float` | K | `291.01` (`17.86 °C`) | `299.15` (`26.00 °C`) | `GUI/main_window.py:1173`, stripped in `cli.py:272` | Safe at `60–75 bar`, though low-$P$ + low-$T$ excursions near `39 bar` / `288.78 K` hit `NaN` viscosity in the shipped NPZ (see [`data.md`](data.md)). |
| `outlet_trip_pressure_barg` | `float` | barg | `40.0` | `40.0` | **None (orphan key)** | **Bug / orphan key:** GUI reads/writes `hrm_trip_pressure_barg` (`GUI/main_window.py:1178,2202`), while `data_generation/config.py:238` reads `envelope.outlet_trip_pressure_barg` from `envelope.yaml` (not from this JSON). |

### 3.4 Time Integration & Solver Tolerances

| Key | Type | Units | `simulation_config.json` | `17-9-26.json` | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|---|
| `t_end` | `float` | s | `324000.0` (90 h) | `43200.0` (12 h) | `data_generation/config.py:227`, `GUI/main_window.py:1187`, `scenario_configurator.py:207` | Total transient horizon in seconds. |
| `simulation_start_datetime` | `str` | ISO-8601 | `"2026-02-06T00:00:00"` | `"2026-02-06T00:00:00"` | `GUI/main_window.py:1182,1463`, `engine/plotting.py`, `engine/summary.py` | Anchor timestamp mapping `t = 0` to wall-clock time. |
| `rtol` | `float` | — | `1e-05` | `1e-05` | `data_generation/config.py:221`, `GUI/main_window.py:1191`, `scenario_configurator.py:238` | `scipy.integrate.solve_ivp` (`RK45`) relative tolerance. |
| `atol` | `float` | — | `1e-05` | `1e-05` | `data_generation/config.py:222`, `GUI/main_window.py:1193`, `scenario_configurator.py:248` | `scipy.integrate.solve_ivp` (`RK45`) absolute tolerance. |
| `max_step` | `float` | s | `14.0` | `14.0` | `data_generation/config.py:223`, `GUI/main_window.py:1189`, `scenario_configurator.py:228` | Maximum internal RK45 step size in seconds. |

### 3.5 Linepack Capacitance ($k_c$) & Mass-Balance Drift Correction

| Key | Type | Units | Value (both files) | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|
| `kc_multiplier` | `float` | — | `1.0` | `data_generation/config.py:224`, `GUI/main_window.py:1588,2208`, `scenario_configurator.py:259` | Scales effective acoustic capacitance $(\partial\rho/\partial P)_T$. Overridden per scenario in `data_generation` when `parameter_sweep.kc_multiplier` is active. |
| `kc_model` | `dict \| null` | — | `null` | `GUI/main_window.py:1592,2209`, `GUI/threads.py:326` | Optional dynamic $k_c$ model hook; GUI hardcodes `None` on export. |
| `drift_info` | `dict \| null` | — | `{"enabled": true, "value": 1.452701740762806, "policy": "inlet"}` | `data_generation/config.py:225`, `GUI/main_window.py:1553,2181`, `GUI/threads.py:327` | Meter-bias compensation: adds `value` (`1.4527 kg/s` $= -\text{drift\_kg\_per\_h}/3600$) to inlet flow when `enabled` is `true` and `policy == "inlet"`. |

### 3.6 Boundary-Condition Files & Schedule Settings

All keys in this group are **stripped from archived metadata** by `data_generation/cli.py:267-288` because synthetic scenarios construct their own boundary schedules.

| Key | Type | Units | `simulation_config.json` | `17-9-26.json` | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|---|
| `inlet_file` | `str \| null` | path | `"data/KBA-HRM - KBA.csv"` | same | `GUI/main_window.py:1247` | Hourly KBA inlet flow CSV for GUI runs. |
| `outlet_file` | `str \| null` | path | `"data/KBA-HRM - HRM.csv"` | same | `GUI/main_window.py:1268` | Hourly HRM outlet flow CSV for GUI runs. |
| `bc_mode` | `str` | enum | `"absolute"` | `"absolute"` | `GUI/main_window.py:1199,1290`, `GUI/threads.py:224,239` | One of `"auto"` (index 0), `"multiplier"` (index 1), `"absolute"` (index 2). |
| `inlet_times_hr` | `list[float] \| null` | h | `null` | `null` | `GUI/main_window.py:1292,1297` | Schedule breakpoints in hours from `simulation_start_datetime` (`null` when read from `inlet_file` with paths-only export). |
| `inlet_abs_values` | `list[float] \| null` | kg/s | `null` | `null` | `GUI/main_window.py:1297` | Present when `bc_mode == "absolute"`. Replaced by `inlet_multipliers` when `bc_mode == "multiplier"`. |
| `inlet_transition` | `float` | s | `3600.0` | `3600.0` | `GUI/main_window.py:1204-1205` | Ramp transition duration in **seconds** (GUI displays hours, dividing/multiplying by `3600.0`). |
| `outlet_times_hr` | `list[float] \| null` | h | `null` | `null` | `GUI/main_window.py:1294,1299` | Outlet schedule breakpoints in hours. |
| `outlet_abs_values` | `list[float] \| null` | kg/s | `null` | `null` | `GUI/main_window.py:1299` | Outlet absolute flow targets in `kg/s`. |
| `outlet_transition` | `float` | s | `3600.0` (1.0 h) | `1800.0` (0.5 h) | `GUI/main_window.py:1206-1207` | Outlet ramp transition duration in **seconds**. |

### 3.7 Calibration & Matching State (GUI Persistence)

| Key | Type | `simulation_config.json` | `17-9-26.json` | Readers / Writers (`file:line`) | Meaning |
|---|---|---|---|---|---|
| `ss_file` | `str \| null` | `null` | `null` | `GUI/main_window.py:2215` (exported; not read in `import_configuration`), stripped in `cli.py:283` | Optional CSV path for Steady-State Matching tab. |
| `ss_matching_data` | `list[list[str]]` | `[["113.3", "70.05", "64.77", "46.0", "17.86"]]` | `[["19.72", "59.129", "57.871", "36", "26"]]` | `GUI/main_window.py:1337,2217` | String rows for `ss_matching_table`: `[Q (kg/s), P_in (barg), P_out (barg), T_in (°C), T_out (°C)]`. |
| `ss_results` | `dict` | `{"optimal_roughness_mm": 0.07466656545453458, "mae_mf": 0.005215653711161394}` | `{"optimal_roughness_mm": 0.07948188505720773, "mae_mf": 6.3904436154870865}` | `GUI/main_window.py:1383,2224` | Cached output of last steady-state roughness optimization (`mae_mf` in `kg/s`). |
| `tm_file` | `str \| null` | `"data/TRANSIENT.csv"` | `"data/TRANSIENT.csv"` | `GUI/main_window.py:1316,2216` | Field dataset path for Transient Matching tab. |
| `tm_full_data` | `list[dict] \| null` | `null` | `null` | `GUI/main_window.py:1339,2218` | Inline `orient='records'` dump of `transient_df` when exported without `paths_only`. |
| `tm_settings` | `dict` | `{"enable_kc": false, "enable_drift": true, "kc_value": 0.9909}` | same | `GUI/main_window.py:1376,2219` | Checkbox/spinbox state in Transient Matching tab (`enable_kc` is `false` → `kc_multiplier` stays `1.0`). |
| `tm_models` | `dict` | `{ "calibrated": {...}, "html_path": "lookup_tables/geo_kc_calibration_result.html" }` | same | `GUI/main_window.py:1394,2225`, `GUI/tabs/transient.py` | Cached OLS linepack calibration model (`kc_mean = 0.9909462935479345`, `drift_kg_per_h = -5229.726266746102` [`-125.513 t/day`], `eps_inlet_kg_per_s = 1.452701740762806`, `r2 = 0.983442`, `rmse = 185579.97 kg`, `prediction`: 371-element `list[float]` of cumulative mass-change predictions in `kg`). |

---

## 4. Exact Diff: `simulation_config.json` vs `17-9-26.json`

Every difference between the two files is listed below:

| Key | `configs/simulation_config.json` (90 h nominal flow) | `configs/17-9-26.json` (12 h low-flow case) |
|---|---|---|
| `p_inlet` | `7106325.0` Pa (`70.05 barg`) | `6013325.0` Pa (`59.00 barg`) |
| `p_outlet` | `6578324.999999999` Pa (`64.77 barg`) | `5888325.0` Pa (`57.75 barg`) |
| `T_inlet` | `319.15` K (`46.00 °C`) | `309.15` K (`36.00 °C`) |
| `T_outlet` | `291.01` K (`17.86 °C`) | `299.15` K (`26.00 °C`) |
| `roughness` | `7.47e-05` m (`0.0747 mm`) | `7.950000000000001e-05` m (`0.0795 mm`) |
| `t_end` | `324000.0` s (`90.0 h`) | `43200.0` s (`12.0 h`) |
| `outlet_transition` | `3600.0` s (`1.0 h`) | `1800.0` s (`0.5 h`) |
| `ss_matching_data` | `[["113.3", "70.05", "64.77", "46.0", "17.86"]]` | `[["19.72", "59.129", "57.871", "36", "26"]]` |
| `ss_results` | `{"optimal_roughness_mm": 0.07466656545453458, "mae_mf": 0.005215653711161394}` | `{"optimal_roughness_mm": 0.07948188505720773, "mae_mf": 6.3904436154870865}` |

---

## 5. Schema Drift: On-Disk JSON vs GUI Import/Export

Inspecting `GUI/main_window.py` (`import_configuration` at `L1135-1425`, `get_config_dict` at `L1481-1645`, and `get_config_dict_for_export` at `L2155-2255`) reveals four subtle mismatches against the checked-in JSON files:

1. **`outlet_trip_pressure_barg` vs `hrm_trip_pressure_barg`**:
   - Both JSON files contain `"outlet_trip_pressure_barg": 40.0`.
   - `GUI/main_window.py:1178` checks `if 'hrm_trip_pressure_barg' in config:` and `L2202` exports `'hrm_trip_pressure_barg'`. Consequently, importing `simulation_config.json` into the GUI silently ignores `outlet_trip_pressure_barg` and leaves the spinbox at its widget default.
2. **`mass_flow` absent on disk, exported by GUI**:
   - Neither JSON file has `"mass_flow"`, whereas `get_config_dict_for_export` (`L2197`) writes `'mass_flow': self.mass_flow_input['spinbox'].value()`, and `data_generation/cli.py:268` explicitly pops `"mass_flow"` when archiving metadata.
3. **`tm_matching_data` legacy import fallback**:
   - `GUI/main_window.py:1371` checks `elif config.get('tm_matching_data') is not None:` as a legacy fallback when `tm_full_data` is `null`.
4. **Runtime-only keys in `get_config_dict()` (not exported)**:
   - `get_config_dict()` (`L1589,1591`) injects `'use_lookup_table': False` and `'lookup_table_points': 2000` for `SimulationThread`, which are omitted from `get_config_dict_for_export()`.

---

## 6. Connection to `data_generation/configs/*.yaml`

Synthetic data generation uses modular YAML files in [`data_generation/configs/`](../../data_generation/configs/) loaded via `_load_yaml_with_includes` (`data_generation/config.py:181-200`):

- **`simulation.yaml`**: Sets `simulation_config_path: configs/simulation_config.json`, includes `envelope.yaml`, `events.yaml`, `validation.yaml`, and `windows.yaml`, and defines `save_full_state: true`, `class_a_ratio: 0.0`, `steady_hold`, and `parameter_sweep` (`roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`).
- **`ml_prep.yaml`**: Includes `windows.yaml` and `validation.yaml` for Phase 2 (`prepare-ml`).
- See [`docs/data_generation/config.md`](../data_generation/config.md) for the full YAML schema and dataclass mapping.

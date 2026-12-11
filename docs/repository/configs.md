---
id: REF-REPO-CONFIGS
title: "configs/ — Simulator JSON & v4.1 Pipeline Configurations"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Repository Configs"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "configs/simulation_config.json"
  - "configs/dg_v4_1_pilot.yaml"
  - "configs/prepare_v4_1_1h_168h.yaml"
---

# `configs/` — Simulator JSON & v4.1 Pipeline Configurations

This document is the complete reference for the JSON base configuration [`configs/simulation_config.json`](../../configs/simulation_config.json) and the v4.1 pipeline YAML configurations under [`configs/`](../../configs/), how every subsystem reads or mutates them, and how they connect to the modular YAML configurations in [`data_generation/configs/`](../../data_generation/configs/).

---

## 1. Files in `configs/`

| File | Tracked in Git | Role |
|---|---|---|
| `configs/simulation_config.json` | Yes | **Live shared base configuration (38 top-level keys).** Default physics/geometry/solver baseline consumed by `data_generation` (`simulation_config_path`), `benchmarks/`, `scripts/run_engine_benchmarks.py`, and `data_generation/scenario_configurator.py`. |
| `configs/dg_v4_1_pilot.yaml` | Yes | Phase-1 v4.1 scrambled Sobol-2$^m$ pilot Physics Pool generation config. |
| `configs/dg_v4_1_prod.yaml` | Yes | Phase-1 v4.1 production Physics Pool generation config. |
| `configs/dg_v4_1_prod8k_b0.yaml` | Yes | Production 8k Physics Pool batch-0 generation config (`scripts/run_prod_8k_local.sh`). |
| `configs/dg_v4_1_prod8k_bnext.yaml` | Yes | Production 8k Physics Pool incremental batch generation config. |
| `configs/prepare_v4_1_1h_168h.yaml` | Yes | Phase-2 v4.1 `modal_scada` (`1 h` / `168 h`) Virtual SCADA ML projection config. |
| `configs/prepare_v4_1_1h_168h_clean.yaml` | Yes | Phase-2 v4.1 `modal_clean` (`1 h` / `168 h`) clean oracle ML projection config. |

---

## 2. Architecture & Data Flow (Shared-State Gotcha)

```text
                     ┌──────────────────────────────────────────────┐
                     │        configs/simulation_config.json        │
                     └──────────────▲───────────────────────┬───────┘
                                    │                       │
                           Save All │                       │ Read via simulation_config_path
                     Configurations │                       │ (default "configs/simulation_config.json")
                                    │                       ▼
                        ┌───────────┴────┐   ┌──────────────────────────────────────┐
                        │ scenario_      │   │ data_generation/, engine/ &          │
                        │ configurator   │   │ benchmarks/                          │
                        │ .py (Streamlit)│   │  • config.py (SimulatorSettings)     │
                        └────────────────┘   │  • cli.py (metadata archive)         │
                                             │  • benchmarks/{common,scada_*}.py    │
                                             └──────────────────────────────────────┘
```

> [!WARNING]
> **`configs/simulation_config.json` is mutable shared state.**
> 1. `data_generation/scenario_configurator.py:39,129-130,842` (`SIM_JSON = project_root / "configs" / "simulation_config.json"`) overwrites `simulation_config.json` in place whenever the user clicks *Save All Configurations*.
> 2. Tests and benchmarks MUST treat `configs/simulation_config.json` as read-only (`validate_repo.py` and `tests/test_benchmarks.py` assert its SHA-256 digest is unchanged before and after runs).

---

## 3. Complete Key-by-Key Reference (`configs/simulation_config.json`)

All units inside `configs/simulation_config.json` are **strict SI (`m`, `Pa` absolute, `K`, `kg/s`, `s`, dimensionless mole fractions)** except where explicitly suffixed or noted (`outlet_trip_pressure_barg`, `optimal_roughness_mm`, `inlet_times_hr`, `ss_matching_data`, and human-readable `tm_models` diagnostics). For external SCADA CSV conversion boundaries:
$$P_{\text{Pa}} = (P_{\text{barg}} + 1.01325) \times 10^5, \qquad T_{\text{K}} = T_{^\circ\text{C}} + 273.15$$

### 3.1 Pipeline Geometry & Discretization

| Key | Type | Units | Shipped Value | Readers / Writers (`file:line`) | Notes |
|---|---|---|---|---|---|
| `diameter` | `float` | m | `1.2192` | `data_generation/config.py:218`, `data_generation/scenario_configurator.py:816`, `benchmarks/common.py` | 48-inch nominal pipeline internal diameter. |
| `roughness` | `float` | m | `7.47e-05` | `data_generation/config.py:219`, `scenario_configurator.py:817`, `benchmarks/common.py` | Stored in **meters** (`0.0747 mm`). |
| `n_nodes` | `int` | — | `40` | `data_generation/config.py:217`, `scenario_configurator.py:217`, `benchmarks/common.py` | Number of spatial grid nodes ($N = 40 \implies 39$ segments of $\Delta x \approx 11{,}540.6\text{ m}$). |
| *(absent)* `length` | `float` | m | *(defaults to `450085.0`)* | `data_generation/config.py:226` (`sim_data.get("length", 450085.0)`), `scenario_configurator.py:815` | Total Inlet → Outlet length comes from `data/elevation_profile.csv` (`x[-1] = 450085.0 m`), or the `450085.0` fallback in `SimulatorSettings`. |
| `elevation_file` | `str \| null` | path | `"data/elevation_profile.csv"` | `data_generation/config.py:210,212,216`, `scenario_configurator.py:818`, `benchmarks/common.py` | **Path gotcha:** `config.py:210,212` strips directory components with `os.path.basename()` and always resolves under `<repo>/data/<basename>`. |
| `elevation_data` | `list[list[str]] \| null` | `[m, m]` | `null` | *(optional inline fallback)* | Optional inline `[x, z]` table; `null` when referencing `elevation_file`. Ignored by `data_generation`. |

### 3.2 Fluid & Thermodynamics

| Key | Type | Units | Shipped Value | Readers / Writers (`file:line`) | Notes |
|---|---|---|---|---|---|
| `pvt_file` | `str` | path | `"lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"` | `data_generation/config.py:209,211,215`, `benchmarks/common.py` | **Path gotcha:** `config.py:209,211` takes `os.path.basename()` and resolves under `<repo>/lookup_tables/<basename>`. |
| `fluid_name` | `str` | — | `"Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct"` | `data_generation/config.py:220`, `engine/properties.py:188` | Compared case-insensitively against `metadata["fluid_name"]` in the NPZ (`"Multi-Component Mixture"`), triggering a benign mismatch warning on every load. |
| `use_lru_cache` | `bool` | — | `true` | `engine/simulation.py:455` (legacy) | Legacy friction cache toggle superseded by Numba `compute_haaland_vectorized`. Ignored by `data_generation` (`SimulatorSettings` does not read it). |
| `gas_composition` | `dict[str, float]` | mol frac | 15 components (see table below) | `data_generation/analysis/dashboard.py`, `engine/PVT_lookup_multicomponent.py` | Stores the reference gas mixture mole fractions; **not** read by the engine at runtime (the engine uses the pre-tabulated `pvt_file`). Sum = `0.999695` (re-normalized to `1.0` when generating NPZ tables). |

#### `gas_composition` Exact Values

| Component | Value | Component | Value | Component | Value |
|---|---:|---|---:|---|---:|
| `Methane` | `0.963636` | `Propane` | `0.00144` | `Isopentane` | `6.6e-05` |
| `Nitrogen` | `0.021844` | `IsoButane` | `0.000175` | `n-Hexane` | `3.5e-05` |
| `Ethane` | `0.01216` | `n-Butane` | `0.000163` | `n-Pentane` | `2e-05` |
| `CarbonDioxide` | `0.000156` | `Neopentane`, `n-Heptane`, `n-Octane`, `n-Nonane`, `n-Decane` | `0.0` (each) | **Total** | **`0.999695`** |

### 3.3 Steady-State / Initial Operating Point & Trip Threshold

| Key | Type | Units | Shipped Value | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|
| `p_inlet` | `float` | Pa (abs) | `7106325.0` (`70.05 barg`) | `benchmarks/common.py`, stripped in `data_generation/cli.py:269` | Initial/steady-state Inlet pressure ($P_{\text{barg}} = P_{\text{Pa}}/10^5 - 1.01325$). Overridden per scenario in `data_generation`. |
| `p_outlet` | `float` | Pa (abs) | `6578324.999999999` (`64.77 barg`) | `benchmarks/common.py`, stripped in `cli.py:270` | Initial/steady-state Outlet pressure. |
| `T_inlet` | `float` | K | `319.15` (`46.00 °C`) | `benchmarks/common.py`, stripped in `cli.py:271` | Inlet gas temperature ($T_{^\circ\text{C}} = T_{\text{K}} - 273.15$). |
| `T_outlet` | `float` | K | `291.01` (`17.86 °C`) | `benchmarks/common.py`, stripped in `cli.py:272` | Safe at `60–75 bar`, though low-$P$ + low-$T$ excursions near `39 bar` / `288.78 K` touch the `NaN` viscosity pocket in the shipped NPZ (see [`data.md`](data.md)). |
| `outlet_trip_pressure_barg` | `float` | barg | `40.0` | `benchmarks/` / standalone callers | Contractual low-pressure trip setpoint (`40.0 barg` = `4,101,325.0 Pa`). Note: `data_generation/config.py` reads `envelope.outlet_trip_pressure_barg` from `envelope.yaml` (and v4.1 configs read `dg_v4_1_*.yaml`). |

### 3.4 Time Integration & Solver Tolerances

| Key | Type | Units | Shipped Value | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|
| `t_end` | `float` | s | `324000.0` (90 h) | `data_generation/config.py:227`, `scenario_configurator.py:207`, `benchmarks/` | Total transient horizon in seconds. |
| `simulation_start_datetime` | `str` | ISO-8601 | `"2026-02-06T00:00:00"` | `engine/plotting.py`, `engine/summary.py` | Optional wall-clock reference anchor mapping `t = 0` to calendar display labels when parsed as `datetime.datetime`. |
| `rtol` | `float` | — | `1e-05` | `data_generation/config.py:221`, `scenario_configurator.py:238` | `scipy.integrate.solve_ivp` relative tolerance. |
| `atol` | `float` | — | `1e-05` | `data_generation/config.py:222`, `scenario_configurator.py:248` | `scipy.integrate.solve_ivp` absolute tolerance. |
| `max_step` | `float` | s | `14.0` | `data_generation/config.py:223`, `scenario_configurator.py:228` | Maximum internal RK45 step size in seconds. |

### 3.5 Linepack Capacitance ($k_c$) & Mass-Balance Drift Correction

| Key | Type | Units | Shipped Value | Readers (`file:line`) | Notes |
|---|---|---|---|---|---|
| `kc_multiplier` | `float` | — | `1.0` | `data_generation/config.py:224`, `scenario_configurator.py:259` | Scales effective acoustic capacitance $(\partial\rho/\partial P)_T$. Overridden per scenario in `data_generation` (and locked to calibrated `k_c_engine = 0.921482` in v4.1 Physics Pool configs). |
| `kc_model` | `dict \| null` | — | `null` | *(optional hook)* | Optional dynamic $k_c$ model hook (`null` in shipped config; unused by `engine/simulation.py`). |
| `drift_info` | `dict \| null` | — | `{"enabled": true, "value": 1.452701740762806, "policy": "inlet"}` | `data_generation/config.py:225`, `benchmarks/scada_accuracy.py` | Meter-bias compensation: subtracts `value` (`kg/s`) from inlet flow when `enabled` is `true` and `policy == "inlet"`. |

### 3.6 Boundary-Condition Files & Schedule Settings

All keys in this group are **stripped from archived metadata** by `data_generation/cli.py:267-288` because synthetic scenarios construct their own boundary schedules.

| Key | Type | Units | Shipped Value | Notes |
|---|---|---|---|---|
| `inlet_file` | `str \| null` | path | `"data/scada_transient_317h.csv"` | Hourly Inlet flow SCADA CSV path for field replay runs. |
| `outlet_file` | `str \| null` | path | `"data/scada_transient_317h.csv"` | Hourly Outlet flow SCADA CSV path for field replay runs. |
| `bc_mode` | `str` | enum | `"absolute"` | Boundary schedule interpretation mode (`"auto"`, `"multiplier"`, or `"absolute"`). |
| `inlet_times_hr` | `list[float] \| null` | h | `null` | Inline Inlet schedule breakpoints in hours (`null` when reading from `inlet_file`). |
| `inlet_abs_values` | `list[float] \| null` | kg/s | `null` | Inline Inlet absolute flow targets (`kg/s`) when `bc_mode == "absolute"`. |
| `inlet_transition` | `float` | s | `3600.0` | Inlet ramp transition duration in **seconds**. |
| `outlet_times_hr` | `list[float] \| null` | h | `null` | Inline Outlet schedule breakpoints in hours. |
| `outlet_abs_values` | `list[float] \| null` | kg/s | `null` | Inline Outlet absolute flow targets in `kg/s`. |
| `outlet_transition` | `float` | s | `3600.0` (1.0 h) | Outlet ramp transition duration in **seconds**. |

### 3.7 Cached Calibration & Matching Metadata

| Key | Type | Shipped Value | Meaning |
|---|---|---|---|
| `ss_file` | `str \| null` | `null` | Optional CSV path for steady-state roughness matching (stripped in `cli.py:283`). |
| `ss_matching_data` | `list[list[str]]` | `[["113.3", "70.05", "64.77", "46.0", "17.86"]]` | Reference steady-state operating point row: `[Q (kg/s), P_in (barg), P_out (barg), T_in (°C), T_out (°C)]`. |
| `ss_results` | `dict` | `{"optimal_roughness_mm": 0.07466656545453458, "mae_mf": 0.005215653711161394}` | Cached steady-state roughness optimization summary (`mae_mf` in `kg/s`). |
| `tm_file` | `str \| null` | `"data/scada_transient_317h.csv"` | Field dataset path for transient capacitance/drift calibration (`engine/geo_kc_calibration.py`). |
| `tm_full_data` | `list[dict] \| null` | `null` | Optional inline `orient='records'` snapshot of calibration SCADA data (`null` when referencing `tm_file`). |
| `tm_settings` | `dict` | `{"enable_kc": false, "enable_drift": true, "kc_value": 0.9909}` | Legacy calibration toggle metadata. |
| `tm_models` | `dict` | `{ "calibrated": {...}, "html_path": "lookup_tables/geo_kc_calibration_result.html" }` | Cached OLS linepack calibration summary (`kc_mean`, `drift_kg_per_h`, `eps_inlet_kg_per_s`, `r2`, `rmse`, and 371-point `prediction` array in `kg`). |

---

## 4. Connection to v4.1 & Modular `data_generation/configs/*.yaml`

- **v4.1 Physics Pool & ML Projection YAML (`configs/dg_v4_1_*.yaml`, `configs/prepare_v4_1_*.yaml`):** Configure scrambled Sobol-2$^m$ Phase-1 generation (`240 h @ 900 s`, `policy="inlet"`, $k_c^{\text{engine}} = 0.921482$, $\varepsilon_{\text{drift}} = 1.605457\text{ kg/s}$, `enable_outlet_T_deadband`, `outlet_T_deadband_K`) and disposable Phase-2 38-mode DST-I projections (`modal_scada`, `modal_clean`).
- **Modular Phase-1/2 YAML (`data_generation/configs/`):** Loaded via `_load_yaml_with_includes` (`data_generation/config.py:181-200`):
  - **`simulation.yaml`**: Sets `simulation_config_path: configs/simulation_config.json`, includes `envelope.yaml`, `events.yaml`, `validation.yaml`, and `windows.yaml`, and defines `save_full_state: true`, `class_a_ratio: 0.0`, `steady_hold`, and `parameter_sweep` (`roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`).
  - **`ml_prep.yaml`**: Includes `windows.yaml` and `validation.yaml` for Phase 2 (`prepare-ml`).
  - See [`docs/data_generation/config.md`](../data_generation/config.md) for the full YAML schema and dataclass mapping.

# `data/` & `lookup_tables/` — Field Data, Models, PVT Grids & Sample Datasets

This document catalogs every static file and generated dataset folder under [`data/`](../../data/) and [`lookup_tables/`](../../lookup_tables/), including exact schemas, row counts, value ranges, units, consumers, and gotchas verified against the code and files on disk.

---

## 1. Static Field & Reference Files in `data/`

All four CSV files use **CRLF (`\r\n`)** line endings. Field pressures are in **barg** ($P_{\text{Pa}} = (P_{\text{barg}} + 1.01325) \times 10^5$), temperatures in **°C** ($T_{\text{K}} = T_{^\circ\text{C}} + 273.15$), and mass flow rates in **kg/s**.

### 1.1 `data/BV_x_z.csv` — Pipeline Elevation Profile

- **Rows / Columns:** 13 data rows (+ 1 header row = 14 lines), 3 columns: `,x,z` (`Unnamed: 0` integer index `0..12`, axial chainage `x` in `m`, ground/pipe elevation `z` in `m` AMSL).
- **Physical span:** KBA inlet (`x = 0.0 m, z = 462 m`) through 11 intermediate block-valve stations (`BV-1`..`BV-11`) to HRM outlet (`x = 450085.0 m` [450.085 km], `z = 751 m`), net elevation gain $\Delta z = +289\text{ m}$, minimum `z = 374 m` (at `x = 382136 m`), maximum `z = 751 m`.
- **Complete 13-point table:**

| Index | Station | `x` (m) | `z` (m) | Index | Station | `x` (m) | `z` (m) |
|---:|---|---:|---:|---:|---|---:|---:|
| 0 | KBA | `0.0` | `462` | 7 | BV-7 | `266235.0` | `493` |
| 1 | BV-1 | `3744.0` | `465` | 8 | BV-8 | `306110.0` | `526` |
| 2 | BV-2 | `75945.0` | `474` | 9 | BV-9 | `345502.0` | `544` |
| 3 | BV-3 | `113716.0` | `425` | 10 | BV-10 | `382136.0` | `374` |
| 4 | BV-4 | `151989.0` | `400` | 11 | BV-11 | `419873.0` | `729` |
| 5 | BV-5 | `190949.0` | `412` | 12 | HRM | `450085.0` | `751` |
| 6 | BV-6 | `228671.0` | `581` | | *(Note: `notebooks/ss.ipynb` has BV-1 at `37.44 km` = `37440 m`; `BV_x_z.csv` stores `3744`)* | | |

- **Readers:**
  - `engine/properties.py:115-159` (`load_elevation_profile`) linearly interpolates `z(x)` onto the `n_nodes` uniform grid and returns segment $\Delta z_i = z_{i+1} - z_i$ (`n_nodes - 1` floats).
  - `GUI/tabs/pipeline.py:153` and `GUI/main_window.py:1218` populate `elevation_table`.
  - `data_generation/config.py:208,210` extracts `os.path.basename(sim_data["elevation_file"])` and resolves `<repo>/data/BV_x_z.csv`.

### 1.2 `data/KBA-HRM - KBA.csv` — Hourly KBA Inlet Mass Flow

- **Rows / Span:** 371 hourly data rows (+ 1 header line = 372 lines; note `wc -l` reports `371` because the final line has no trailing newline), spanning `2026-02-06 00:00:00` to `2026-02-21 10:00:00` (370 h = 15.42 days).
- **Columns:** `DATE`, `'INLET Q '` (**gotcha: trailing space in column header `'INLET Q '`**).
- **Value statistics (`kg/s`):** min `41.986`, mean `115.247`, max `150.724`.
- **Readers:** `GUI/main_window.py:1236` and `GUI/tabs/boundary.py:217` (via `inlet_file` in `simulation_config.json`).

### 1.3 `data/KBA-HRM - HRM.csv` — Hourly HRM Outlet Mass Flow

- **Rows / Span:** 371 hourly rows, `2026-02-06 00:00:00` to `2026-02-21 10:00:00`.
- **Columns:** `DATE`, `OUTLET Q` (no trailing space).
- **Value statistics (`kg/s`):** min `109.816`, mean `114.056`, max `118.003`.
- **Readers:** `GUI/main_window.py:1257` and `GUI/tabs/boundary.py:217` (via `outlet_file`).

### 1.4 `data/TRANSIENT.csv` — Combined DCS Field Dataset for Transient Calibration

- **Rows / Span:** 371 hourly rows, `2026-02-06 00:00:00` to `2026-02-21 10:00:00` (exact superset of `KBA-HRM - KBA.csv` and `KBA-HRM - HRM.csv`).
- **Columns & Summary Statistics:**

| Column | Exact Header | Units | Min | Mean | Max |
|---|---|---|---:|---:|---:|
| Timestamp | `'DATE'` | `YYYY-MM-DD HH:MM:SS` | `2026-02-06 00:00:00` | — | `2026-02-21 10:00:00` |
| Inlet mass flow | `'INLET Q '` *(trailing space!)* | kg/s | `41.986` | `115.247` | `150.724` |
| Inlet pressure | `'INLET P'` | barg | `56.006` | `63.143` | `70.160` |
| Inlet temperature | `'INLET T'` | °C | `38.638` | `45.998` | `53.375` |
| Outlet mass flow | `'OUTLET Q'` | kg/s | `109.816` | `114.056` | `118.003` |
| Outlet pressure | `'OUTLET P'` | barg | `50.687` | `57.453` | `64.776` |
| Outlet temperature | `'OUTLET T'` | °C | `15.511` | `17.865` | `21.225` |

- **Readers:**
  - `engine/geo_kc_calibration.py:273` (`__main__` standalone CLI hardcodes `SCRIPT_DIR.parent / "data" / "TRANSIENT.csv"`, stripping column whitespace).
  - `GUI/tabs/transient.py:199` and `GUI/main_window.py:1319` (`tm_file` in `simulation_config.json`).

### 1.5 `data/temperature_shape_model.pkl` — Axial Temperature Shape Interpolator

- **Format:** `joblib`-serialized `scipy.interpolate.PchipInterpolator` (`878` bytes), originally fitted and pickled in [`notebooks/ss.ipynb`](../../notebooks/ss.ipynb) (cells 6–7) from steady-state block-valve temperature measurements.
- **Mathematical definition:** Maps normalized axial coordinate $s = (x - x_{\min})/(x_{\max} - x_{\min}) \in [0, 1]$ to normalized temperature drop fraction $f(s) \in [0, 1]$ (`c.shape == (4, 12)`, `extrapolate=True`), so `engine/properties.py:106-113` (`temperature_profile`) evaluates:
  $$T(x) = T_{\text{start}} + f(s)\,(T_{\text{end}} - T_{\text{start}})$$
- **Exact 13 knots $(s_k, f(s_k))$:**
  - `s`: `[0.0, 0.08318, 0.16873, 0.25265, 0.33769, 0.42425, 0.50806, 0.59152, 0.68012, 0.76764, 0.84903, 0.93287, 1.0]`
  - `f(s)`: `[0.0, 0.16186, 0.34432, 0.49924, 0.60081, 0.68340, 0.72130, 0.75917, 0.78153, 0.80392, 0.85556, 0.89343, 1.0]`
- **Import-time dependency (`engine/properties.py:33`):**
  ```python
  _pchip_model = joblib.load(str(_project_root / "data" / "temperature_shape_model.pkl"))
  ```
  Executed **at module import time**. Moving or deleting this file breaks `import engine` and every downstream script/test.

---

## 2. `lookup_tables/` — Pre-Computed CoolProp PVT Grids & Plots

### 2.1 Shipped NPZ Lookup Table

- **File:** `lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz` (`74,320` bytes), generated by `engine/PVT_lookup_multicomponent.py` on `2026-04-16 10:39:15` (`108.83 s` compute time).
- **Arrays inside the `.npz` archive:**

| Array key | Shape | Dtype | Min (finite) | Max (finite) | NaN count | Units / Description |
|---|---|---|---|---|---:|---|
| `P_grid` | `(50,)` | `float64` | `1.0e5` (`1 bar`) | `1.0e7` (`100 bar`) | `0` | Uniform pressure grid ($\Delta P = 202{,}040.82\text{ Pa}$) |
| `T_grid` | `(50,)` | `float64` | `230.0` | `350.0` | `0` | Uniform temperature grid ($\Delta T = 2.44898\text{ K}$) |
| `rho_grid` | `(50, 50)` | `float64` | `0.56894` | `157.936` | `0` | Mass density $\rho(P, T)$ [`kg/m³`] |
| `viscosity_grid` | `(50, 50)` | `float64` | `8.9974e-06` | `1.6577e-05` | **`418`** | Dynamic viscosity $\mu(P, T)$ [`Pa·s`] |
| `drho_dp_grid` | `(50, 50)` | `float64` | `5.6946e-06` | `2.3252e-05` | `0` | Isothermal compressibility derivative $(\partial\rho/\partial P)_T$ [`kg/(m³·Pa)`] |
| `z_factor_grid` | `(50, 50)` | `float64` | `0.54767` | `0.99907` | `0` | Compressibility factor $Z(P, T)$ [`—`] (not loaded by `properties.py`) |
| `metadata` | `()` | `<U...` | — | — | — | Scalar JSON string (`fluid_name: "Multi-Component Mixture"`, `mixture_name`, 10-component normalized composition, `p_min`, `p_max`, `T_min`, `T_max`, `nP: 50`, `nT: 50`) |

> [!CAUTION]
> **418 `NaN` cells in `viscosity_grid` (two-phase dome near `40 bar`):**
> Although `PVT_lookup_multicomponent.py` now includes nearest-neighbor NaN filling, the **shipped `.npz` file on disk** still contains **418 `NaN` entries** in `viscosity_grid` inside the mixture's two-phase envelope ($P \in [11.1, 53.5]\text{ bar}$ and cryogenic high-$P$, peaking at $T \le 288.78\text{ K}$ [`15.63 °C`] around $P \approx 39.4\text{ bar}$). At normal operating pressures ($59.6\text{–}75.8\text{ bar}$, above the cricondenbar) all temperatures are finite (`mu(60e5, 288.5) = 1.226e-5 Pa·s`), **but** if a depressurization scenario approaches the `40 barg` trip pressure while $T_{\text{outlet}}$ is near the `288.0 K` lower bound of `envelope.yaml`, `bilinear_interp_2d_uniform` (`engine/properties.py:36-104`) touches a `NaN` corner and returns `NaN` for viscosity.

### 2.2 HTML Diagnostic Plots in `lookup_tables/`

- **`lookup_tables/geo_kc_calibration_result.html`**: Interactive Plotly calibration report referenced by `tm_models.html_path` in `configs/simulation_config.json` (identical copy in `misc/geo_kc_calibration_result.html`).
- **32 property surface/contour HTML files** (`compressibility_factor_*.html`, `density_*.html`, `drho_dp_*.html`, `viscosity_*.html`, both 3D surface and `*_contour_*` variants across 4 fluids: `Methane_100.0pct`, `Methane_88.4pct_Water_8.0pct_Nitrogen_2.2pct`, `Methane_93.4pct_Water_3.0pct_Nitrogen_2.2pct`, and `Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct`). Generated offline by `PVT_lookup*.py`; never read at runtime.

---

## 3. Sample Generated Datasets in `data/` & Repo Root

> **PyArrow Compatibility Note:** All `.parquet` files in the repo were written with `pyarrow==25.0.1` (`pandas==3.0.5`). Reading them with an older system `pyarrow` fails with `OSError: Repetition level histogram size mismatch`; always use `./venv/bin/python`.

### 3.1 Inventory of On-Disk Dataset Directories

| Directory | Scenarios | Accepted / Rejected | Layout Era & Contents |
|---|---:|---:|---|
| `data/fsm_test/` | 2 | 1 / 1 | Legacy 15-col `manifest.parquet` (no `split`), flat `trajectories/S000001.parquet` (8 cols, no `net_boundary_flow_kg_s`), `rejected/trajectories/S000000.parquet`, `metadata/generation_config.json`. Family: `kba_fsm_continuous`. |
| `data/validation_run_cfg/` | 10 | 3 / 7 | Legacy 15-col `manifest.parquet`, flat `trajectories/`, plus `ml_ready/` (`ml_manifest.parquet` with 18 cols, `train\|validation\|test/{trajectories,windows}`, `metadata/`). |
| `data/full_dataset_run_50/` | 50 | 6 / 44 | Split-first layout: 18-col `manifest.parquet` (`train: 28, validation: 6, test: 16`; 44 rejected for `Numeric instability (Ringing)`), `train\|validation\|test/{trajectories,windows}`, `rejected/trajectories/`, `metadata/{generation_config.json, normalization.json}`. |
| `data/full_dataset_run_1000_new/` | 1,000 | 718 / 282 | Split-first layout (`train: 597, validation: 147, test: 256`) across 7 families (`maintenance_intervention: 234`, `kba_reduction: 225`, `kba_shutdown: 148`, `no_event_control: 138`, `kba_recovery: 125`, `hrm_withdrawal_change: 81`, `combined_disturbance: 49`), with `metadata/{generation_config.json, normalization.json}`. |
| `dataset_output/` & `dataset_output_ml/` | — | — | Default output targets of `run_pipeline.sh` and `run_kaggle.sh` (gitignored). |

### 3.2 Current Code Parquet Schemas vs Legacy `data/` Samples

> [!IMPORTANT]
> **All four dataset directories under `data/` (`fsm_test`, `validation_run_cfg`, `full_dataset_run_50`, `full_dataset_run_1000_new`) are legacy-era runs** that predate the column-naming and schema updates in `data_generation/simulation/{serialization,manifest}.py` and `data_generation/ml_prep/{ml_prep,windows}.py`. Do not confuse their legacy `kba_*/hrm_*` columns with what the current code writes!

#### Current Code vs Legacy `data/` Comparison

| Artifact | **Current Code Schema** (see [`manifest.md`](../data_generation/manifest.md), [`serialization.md`](../data_generation/serialization.md), [`windows.md`](../ml_and_analysis/windows.md)) | **Legacy `data/` Sample Runs on Disk** (`full_dataset_run_50`, `full_dataset_run_1000_new`) |
|---|---|---|
| **Station prefix** | **`inlet_*` / `outlet_*`** (`inlet_pressure_Pa`, `inlet_flow_kg_s`, `inlet_temperature_K`, `outlet_pressure_Pa`, `outlet_flow_kg_s`, `outlet_temperature_K`) | **`kba_*` / `hrm_*`** (`kba_pressure_Pa`, `kba_flow_kg_s`, `kba_temperature_K`, `hrm_pressure_Pa`, `hrm_flow_kg_s`, `hrm_temperature_K`) |
| **Phase 1 `manifest.parquet`** | **24 columns** (`scenario_id`, `seed`, `scenario_family`, `history_pattern`, `generator_version`, `simulator_version`, `config_hash`, `event_time`, `simulation_end`, `history_duration`, `forecast_horizon`, `status`, `validation_status`, `reason`, `output_path`, plus `generation_time_s`, `timestamp`, `hostname`, `worker_pid`, `initial_conditions_json`, `pre_event_schedule_json`, `event_schedule_json`, `post_event_schedule_json`, `scenario_metadata_json`) | **15 columns** (`fsm_test`, `validation_run_cfg`) or **18 columns** (`full_dataset_run_*`, which mutated `manifest.parquet` in place with `split`, `critical_pressure_time_s`, `linepack_recovery_time_s`) |
| **Phase 2 `ml_manifest.parquet`** | **27 columns** (24 Phase-1 columns + `split`, `critical_pressure_time_s`, `linepack_recovery_time_s`) | **18 columns** (`validation_run_cfg/ml_ready/ml_manifest.parquet`) |
| **Trajectory `SXXXXXX.parquet`** | **11 base columns** (`time_s`, 6 `inlet_*/outlet_*` channels, `linepack_kg`, plus constant conditioning columns `roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`), or **`2N + 10` columns** (`90` at $N=40$) when `save_full_state: true` (`P_node_0..N-1`, `F_seg_0..N-2`, `net_boundary_flow_kg_s`) | **8 columns** (`fsm_test`: `time_s`, 6 `kba_*/hrm_*`, `linepack_kg`) or **9 columns** (`full_dataset_run_*`: + `net_boundary_flow_kg_s`) |
| **Window `SXXXXXX_windows.parquet`** | **22 boundary columns** (`time_s`, `inlet_*/outlet_*`, `linepack_kg`, `net_boundary_flow_kg_s`, `delta_*`, `p0_*`, `cond_*` conditioning, `window_id`, `scenario_id`, `window_t_start`, `mode`, `window_class`, `partition`) | **15 columns** (`time_s`, 6 `kba_*/hrm_*`, `linepack_kg`, `net_boundary_flow_kg_s`, `window_id`, `scenario_id`, `window_t_start`, `mode`, `window_class`, `partition`) |

#### Legacy `data/full_dataset_run_*` Manifest Columns on Disk (18 columns)

| Column | Dtype | Units / Values | Description |
|---|---|---|---|
| `scenario_id` | `string` | `"S000000"`.. | Zero-padded scenario identifier |
| `seed` | `int64` | — | Per-scenario deterministic RNG seed |
| `scenario_family` | `string` | enum | Sampled event family name |
| `history_pattern` | `string` | enum | Pre-event history pattern (`slow_drift`, `ramp`, etc.) |
| `generator_version`, `simulator_version` | `string` | semver | Version tags recorded by `data_generation` |
| `config_hash` | `string` | hex | SHA-256 hash prefix of generation config |
| `event_time`, `simulation_end`, `history_duration`, `forecast_horizon` | `float64` | `s` | Scenario timing landmarks in seconds |
| `status` | `string` | `"ACCEPTED"` \| `"REJECTED"` | Overall acceptance status |
| `validation_status` | `string` | `"PASS"` \| `"FAIL"` | Physics/stability validation outcome |
| `reason` | `string` | text | Pipe-delimited failure diagnostics (`""` when accepted) |
| `output_path` | `string` | rel path | Relative path to saved trajectory parquet |
| `split` | `string` | `"train"` \| `"validation"` \| `"test"` | Assigned ML partition |
| `critical_pressure_time_s` | `object` (`float \| None`) | `s` | Derived label added by `prepare-ml` |
| `linepack_recovery_time_s` | `float64` | `s` | Derived label added by `prepare-ml` |

#### Legacy `data/full_dataset_run_*` Trajectory & Metadata Files on Disk

- **Legacy trajectory columns (`float64`, SI units):** `time_s`, `kba_pressure_Pa`, `kba_flow_kg_s`, `kba_temperature_K`, `hrm_pressure_Pa`, `hrm_flow_kg_s`, `hrm_temperature_K`, `linepack_kg`, `net_boundary_flow_kg_s`.
- **Legacy window metadata columns in `*_windows.parquet`:** `window_id` (`int64`), `scenario_id` (`string`), `window_t_start` (`float64`, `s`), `mode` (`string`), `window_class` (`string`), `partition` (`string`).
- **`metadata/normalization.json`:** Maps each physical channel name to `{"mean", "std", "min", "max", "p05", "p95"}` computed over accepted training trajectories.
- **`metadata/generation_config.json`:** Stores `{"generation_time_seconds", "generator_config", "simulator_config"}` written by `data_generation/cli.py:289-293`.

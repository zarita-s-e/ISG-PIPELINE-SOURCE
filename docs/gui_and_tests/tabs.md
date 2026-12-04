# Tab Mixins Reference (`GUI/tabs/*.py`)

Verified against `GUI/tabs/__init__.py` and all 8 tab modules in `GUI/tabs/` on 2026-11-30.

## Overview

`GUI/tabs/__init__.py` (lines 1–7) is a comment-only package marker. Each module in `GUI/tabs/*.py` defines a single mixin class inherited by `PipelineSimulatorGUI` (`GUI/main_window.py:73`) and mounted into the main `QTabWidget` inside `PipelineSimulatorGUI.create_input_panel()` (`GUI/main_window.py:375-401`) in the exact order below:

| Tab Index | UI Tab Title | Module | Mixin Class | Builder Method |
|---|---|---|---|---|
| `0` | `"Geometry"` | `GUI/tabs/pipeline.py` | `PipelineTabMixin` (`:30`) | `create_pipeline_tab` (`:36`) |
| `1` | `"Fluid"` | `GUI/tabs/fluid.py` | `FluidTabMixin` (`:31`) | `create_fluid_tab` (`:37`) |
| `2` | `"Simulation"` | `GUI/tabs/simulation.py` | `SimulationTabMixin` (`:30`) | `create_simulation_tab` (`:36`) |
| `3` | `"Boundary Conditions"` | `GUI/tabs/boundary.py` | `BoundaryTabMixin` (`:30`) | `create_boundary_tab` (`:36`) |
| `4` | `"Steady State Matching"` | `GUI/tabs/steady_state.py` | `SteadyStateMatchingTabMixin` (`:17`) | `create_steady_state_matching_tab` (`:24`) |
| `5` | `"Transient Matching"` | `GUI/tabs/transient.py` | `TransientMatchingTabMixin` (`:17`) | `create_transient_matching_tab` (`:23`) |
| `6` | `"Results"` | `GUI/tabs/results.py` | `ResultsTabMixin` (`:16`) | `create_results_tab` (`:21`) |
| `7` | `"Export"` | `GUI/tabs/export.py` | `ExportTabMixin` (`:17`) | `create_export_tab` (`:22`) |

> [!NOTE]
> Inputs created with `self.create_input_row(...)` or `self.create_spinbox_row(...)` (`GUI/main_window.py:908, 929`) are stored on `self` as `{'layout': QHBoxLayout, 'spinbox': QDoubleSpinBox | QSpinBox}` dictionaries; access their numeric value via `self.<attr>['spinbox'].value()`.

---

## 1. Geometry Tab (`GUI/tabs/pipeline.py`)

**Class:** `PipelineTabMixin` (`GUI/tabs/pipeline.py:30`, lines 1–235). Configures internal diameter, absolute wall roughness, spatial discretization node count, and the $(x, z)$ elevation profile. Note that **pipeline length is not a spinbox**: `get_config_dict()` computes `length = float(np.max(x_data))` (`GUI/main_window.py:1500`) and `elevation_change = float(z_data[-1] - z_data[0])` (`:1564`) directly from `self.elevation_table`.

### Widget & State Attributes (`GUI/tabs/pipeline.py:48-136`)

| Attribute on `self` | Type | Default | Range / Decimals / Step | Units | Connected Handler |
|---|---|---|---|---|---|
| `self.diameter_input` | `dict` (`QDoubleSpinBox`) | `1.2192` | `[0.1, 5.0]`, `4` dec, step `1e-4` | `m` (48 in) | Read by `get_config_dict` |
| `self.roughness_input` | `dict` (`QDoubleSpinBox`) | `0.045` | `[0.001, 1.0]`, `4` dec, step `1e-4` | `mm` | Converted `/ 1000` → `m`; also updated by `on_ss_optimization_finished` (`tabs/steady_state.py:256`) |
| `self.nodes_input` | `dict` (`QSpinBox`) | `80` | `[10, 500]`, step `1` | nodes `[-]` | Read by `get_config_dict` |
| `self.elevation_file_btn` | `QPushButton` | `"📁  Load Elevation CSV"` | — | — | `self.load_elevation_file` (`:79`) |
| `self.elevation_file_label` | `QLabel` | `"No file loaded"` | — | — | Status display |
| `self.elevation_table` | `QTableWidget(0, 2)` | `0` rows | Headers: `["Distance (m)", "Elevation (m)"]` | `m`, `m` | Editable cells |
| `self.elev_add_btn` | `QPushButton` | `"➕  Add Row"` | — | — | `self.add_elevation_row()` (`:107`) |
| `self.elev_remove_btn` | `QPushButton` | `"➖  Remove Row"` | — | — | `self.remove_table_row(self.elevation_table)` (`:111`) |
| `self.elev_clear_btn` | `QPushButton` | `"🗑️  Clear All"` | — | — | `self.clear_elevation_table()` (`:115`) |
| `self.elevation_file_path` | `str \| None` | `None` | — | path | Set on CSV load (`:181`) or temp CSV save (`main_window.py:1496`) |

### Methods

- **`create_pipeline_tab(self) -> QWidget` (`:36`):** Constructs `"Pipeline Physical Properties"` and `"Elevation Profile"` `QGroupBox` sections.
- **`load_elevation_file(self) -> None` (`:141`):** Opens `QFileDialog.getOpenFileName` (initial dir `self.get_repo_path("Elevation Survey")` — directory does not exist in repo, so Qt falls back cleanly; actual survey CSVs such as `data/BV_x_z.csv` live in `data/`). Validates `'x'` and `'z'` columns exist (`:156`), values are finite floats (`:164`), and `len(x_data) >= 2` (`:167`). Populates `self.elevation_table` formatted to `3` decimal places (`f"{x:.3f}"`, `:177-178`), sets `self.elevation_file_path = file_path`, and logs distance/elevation min–max to `self.output_text`.
- **`add_elevation_row(self) -> None` (`:202`):** Appends a row with `x = last_x + 100.0` (or `0.0` if empty/unparseable) and `z = 0.0`.
- **`clear_elevation_table(self) -> None` (`:222`):** After confirmation dialog, clears `elevation_table`, resets `self.elevation_file_path = None`, and resets `elevation_file_label`.

### Elevation CSV Format

Required columns (case-sensitive, extra columns ignored):
```csv
x,z
0.0,315.0
12500.0,342.5
```
- `x`: Cumulative axial distance along pipeline (`m`). Note `load_elevation_file` does **not** check monotonicity on load, whereas `validate_elevation_data()` (`main_window.py:1042`) requires strict monotonicity `x[i] < x[i+1]` when starting a simulation.
- `z`: Elevation above datum (`m`).

> [!WARNING]
> **Manual table edit ignored when `elevation_file_path` is already set (`GUI/main_window.py:1495`):** If a user loads an elevation CSV (`self.elevation_file_path != None`) and subsequently edits cells in `self.elevation_table` (or adds/removes rows), `get_config_dict()` validates the edited table for `length` and `elevation_change`, **but passes the original unmodified `self.elevation_file_path` to `SimulationThread`** because `save_elevation_to_temp_csv()` is only called when `self.elevation_file_path is None`! Clear the table first or save a new CSV before editing an imported profile.

---

## 2. Fluid Tab (`GUI/tabs/fluid.py`)

**Class:** `FluidTabMixin` (`GUI/tabs/fluid.py:31`, lines 1–381). Manages loading pre-computed CoolProp `.npz` lookup tables, editing the 21-component gas composition via `CompositionDialog`, launching background `PVTGenerationThreadMulti` grid generation, and opening Plotly diagnostic HTML plots.

### Widget & State Attributes (`GUI/tabs/fluid.py:53-286`)

| Attribute on `self` | Type | Default | Options / Units | Connected Handler |
|---|---|---|---|---|
| `self.pvt_file_btn` | `QPushButton` | `"📁  Load PVT Lookup NPZ"` | — | `self.load_pvt_file` (`:54`) |
| `self.pvt_file_label` | `QLabel` | `"No file loaded"` | — | Status display |
| `self.composition_btn` | `QPushButton` | `"🧪  Define Gas Composition"` | — | `self.open_composition_dialog` (`main_window.py:967`) |
| `self.composition_label` | `QLabel` | `"  ✔  Methane: 96.4%, Nitrogen: 2.2%, Ethane: 1.2% (default)"` | — | Updated on composition edit/import |
| `self.pvt_plot_combo` | `QComboBox` | Index `0` (`"Density (3D Surface)"`) | 8 items: Density / Viscosity / `drho/dP` / Compressibility Factor × (`3D Surface`, `Contour`) | Read by `view_pvt_plot` (`main_window.py:2017`) |
| `self.pvt_view_btn` | `QPushButton` | `"🔍  View Selected Gas Property"` (disabled) | Enabled when `*.html` found in `pvt_plot_dir` | `self.view_pvt_plot` (`main_window.py:1991`) |
| `self.pvt_p_min`, `self.pvt_p_max`, `self.pvt_p_points` | `QLineEdit` | `"1"`, `"100"`, `"50"` | Pressure bounds (`bar` abs) & grid count ($\ge 10$) | Read by `generate_pvt_lookup` (`main_window.py:1857-1859`) |
| `self.pvt_t_min`, `self.pvt_t_max`, `self.pvt_t_points` | `QLineEdit` | `"273"`, `"350"`, `"30"` | Temperature bounds (`K`) & grid count ($\ge 10$) | Read by `generate_pvt_lookup` (`main_window.py:1860-1862`) |
| `self.pvt_generate_btn` | `QPushButton` | `"⚙️  Generate PVT Gas Properties"` (enabled) | — | `self.generate_pvt_lookup` (`main_window.py:1847`) |
| `self.pvt_file_path` | `str \| None` | `None` | Path to active `.npz` | Required by `get_config_dict` |
| `self.pvt_plot_dir` | `Path \| None` | `None` | Directory containing PVT `.html` plots | Set on NPZ load/generation |
| `self.loaded_fluid_name`, `self.loaded_mixture_name` | `str \| None` | `None`, `None` | Extracted from NPZ `metadata` JSON | Used for `fluid_name` and HTML plot filename |
| `self.gas_composition` | `dict[str, float]` | 15-key ISG gas mix (`sum = 0.999695`) | Mole fractions `[-]` | Normalized in `generate_pvt_lookup` |

### Methods

- **`create_fluid_tab(self) -> QWidget` (`:37`):** Builds `"Gas Property Lookup Table (NPZ)"`, `"Gas Composition"`, `"View PVT Property Plots"`, and `"Generate PVT Lookup Table"` groups, and initializes `self.gas_composition` (`:264-280`).
- **`load_pvt_file(self) -> None` (`:294`):**
  1. Opens `QFileDialog.getOpenFileName` in `self.get_repo_path("lookup_tables")`.
  2. Loads `np.load(file_path, allow_pickle=True)` and verifies required keys `['P_grid', 'T_grid', 'rho_grid', 'drho_dp_grid', 'viscosity_grid']` (`:312-316`).
  3. Parses JSON string `data['metadata']` (`:319-330`) for `fluid_name`, `mixture_name`, `composition`, `p_min`, `p_max`, `T_min`, `T_max`, `nP`, `nT`.
  4. Stores `pvt_file_path`, `loaded_fluid_name`, `loaded_mixture_name`, sets `pvt_plot_dir = Path(file_path).parent`, and enables `pvt_view_btn` iff `list(parent_dir.glob("*.html"))` is non-empty (`:367-370`).

---

## 3. Simulation Tab (`GUI/tabs/simulation.py`)

**Class:** `SimulationTabMixin` (`GUI/tabs/simulation.py:30`, lines 1–199). Merges initial steady-state boundary conditions, simulation start/end wall-clock datetimes, ODE solver step/tolerance settings, HRM outlet trip threshold, and friction LRU caching.

### Widget Attributes (`GUI/tabs/simulation.py:48-194`)

| Attribute on `self` | Type | Default | Range / Decimals / Step | Units (GUI) | Engine / Config Mapping |
|---|---|---|---|---|---|
| `self.mass_flow_input` | `dict` (`QDoubleSpinBox`) | `160.0` | `[0.1, 1000.0]`, `2` dec, step `0.01` | `kg/s` | `config['mass_flow']` (initial BVP guess; overwritten in-place by `solve_steady_state`) |
| `self.p_inlet_input` | `dict` (`QDoubleSpinBox`) | `69.0` | `[-50.0, 200.0]`, `2` dec, step `0.01` | `barg` | `config['p_inlet']` (`Pa` abs) |
| `self.p_outlet_input` | `dict` (`QDoubleSpinBox`) | `62.0` | `[-50.0, 200.0]`, `2` dec, step `0.01` | `barg` | `config['p_outlet']` (`Pa` abs) |
| `self.t_inlet_input` | `dict` (`QDoubleSpinBox`) | `25.0` | `[-100.0, 500.0]`, `2` dec, step `0.01` | `°C` | `config['T_inlet']` (`K`) |
| `self.t_outlet_input` | `dict` (`QDoubleSpinBox`) | `15.0` | `[-100.0, 500.0]`, `2` dec, step `0.01` | `°C` | `config['T_outlet']` (`K`) |
| `self.start_datetime` | `QDateTimeEdit` | `QDateTime.currentDateTime()` | Format `"yyyy-MM-dd HH:mm:ss"`, calendar popup | Local datetime | `config['simulation_start_datetime']`; `dateTimeChanged` → `on_datetime_changed` |
| `self.end_datetime` | `QDateTimeEdit` | `now + 9 hours` (`+32400 s`) | Format `"yyyy-MM-dd HH:mm:ss"`, calendar popup | Local datetime | `config['t_end'] = (end - start).total_seconds()`; `dateTimeChanged` → `on_datetime_changed` |
| `self.simulation_duration_label` | `QLabel` | `"Total Duration: 9.00 hours"` | — | `hours` | Updated live by `on_datetime_changed` (`main_window.py:585`) |
| `self.max_step_input` | `dict` (`QDoubleSpinBox`) | `120.0` | `[1.0, 3600.0]`, `1` dec, step `0.1` | `s` | `config['max_step']` (`SimulationConfig.max_step`) |
| `self.hrm_trip_pressure_input` | `dict` (`QDoubleSpinBox`) | `40.0` | `[0.0, 200.0]`, `2` dec, step `0.01` | `barg` | `config['hrm_trip_pressure']` (`Pa` abs) |
| `self.rtol_input` | `QDoubleSpinBox` *(unwrapped!)* | `1e-5` | `[1e-8, 1e-2]`, `8` dec, step `1e-6` | `[-]` | `config['rtol']` (**note:** stored directly as `QDoubleSpinBox`, NOT a dict, `:171`) |
| `self.atol_input` | `QDoubleSpinBox` *(unwrapped!)* | `1e-5` | `[1e-8, 1e-2]`, `8` dec, step `1e-6` | `[-]` | `config['atol']` (**note:** stored directly as `QDoubleSpinBox`, NOT a dict, `:179`) |
| `self.use_cache_check` | `QCheckBox` | `True` | `"Use LRU Cache for Friction Factor"` | `bool` | `config['use_lru_cache']` |

---

## 4. Boundary Conditions Tab (`GUI/tabs/boundary.py`)

**Class:** `BoundaryTabMixin` (`GUI/tabs/boundary.py:30`, lines 1–397). Schedules time-dependent mass-flow disturbances at KBA (inlet) and HRM (outlet) in either dimensionless multiplier mode or absolute `kg/s` mode, with global or per-event ramp transition times.

### Widget & State Attributes (`GUI/tabs/boundary.py:47-195`)

| Attribute on `self` | Type | Default | Range / Options | Units | Connected Handler |
|---|---|---|---|---|---|
| `self.bc_mode_combo` | `QComboBox` | Index `0` | `0`: `"Auto (Default)"`, `1`: `"Multiplier Schedule"`, `2`: `"Absolute Schedule"` | — | `self.on_bc_mode_changed` (`main_window.py:948`) |
| `self.inlet_group` / `self.outlet_group` | `QGroupBox` | `setEnabled(False)` | Enabled iff `bc_mode_combo.currentIndex() != 0` | — | Toggled in `on_bc_mode_changed` |
| `self.inlet_table` | `QTableWidget(3, 2)` | `3` rows (`[0, 4, 8] h`, `[1.0, 0.7, 1.0]`) | Col 0 (`200 px`): `QDateTimeEdit`; Col 1 (`100 px`): value; optional Col 2 (`120 px`): `"Transition (h)"` | Datetime, `[-]` or `kg/s`, `h` | Initialized in `main_window.initialize_boundary_tables` (`:126-132`) |
| `self.outlet_table` | `QTableWidget(2, 2)` | `2` rows (`[0, 6] h`, `[1.0, 1.2]`) | Same column structure as `inlet_table` | Datetime, `[-]` or `kg/s`, `h` | Initialized in `main_window.initialize_boundary_tables` (`:135-140`) |
| `self.inlet_default_hours` / `self.inlet_default_values` | `list[float]` | `[0.0, 4.0, 8.0]` / `[1.0, 0.7, 1.0]` | — | `h` / `[-]` | Used by `initialize_boundary_tables` |
| `self.outlet_default_hours` / `self.outlet_default_values` | `list[float]` | `[0.0, 6.0]` / `[1.0, 1.2]` | — | `h` / `[-]` | Used by `initialize_boundary_tables` |
| `self.inlet_add_btn`, `self.outlet_add_btn` | `QPushButton` | `"➕  Add Row"` | — | — | `self.add_table_row(table)` |
| `self.inlet_import_btn`, `self.outlet_import_btn` | `QPushButton` | `"📥  Import CSV"` | — | — | `self.import_boundary_csv(table)` (`:200`) |
| `self.inlet_remove_btn`, `self.outlet_remove_btn` | `QPushButton` | `"➖  Remove Row"` | — | — | `self.remove_table_row(table)` |
| `self.inlet_clear_btn`, `self.outlet_clear_btn` | `QPushButton` | `"🗑️  Clear All"` | — | — | `self.clear_table(table)` |
| `self.inlet_transition_input` | `dict` (`QDoubleSpinBox`) | `0.167` ($\approx 10\text{ min}$) | `[0.001, 24.0]`, `3` dec, step `0.001` | `hours` | Converted `* 3600` → `s` in `get_config_dict` |
| `self.outlet_transition_input` | `dict` (`QDoubleSpinBox`) | `0.5` ($30\text{ min}$) | `[0.001, 24.0]`, `3` dec, step `0.001` | `hours` | Converted `* 3600` → `s` in `get_config_dict` |
| `self.inlet_individual_check`, `self.outlet_individual_check` | `QCheckBox` | `False` | `"Define individual transitions in table"` | `bool` | `on_individual_transition_changed` (**triggers `KeyError: 'label'` in `main_window.py:510`**) |

### Methods (`GUI/tabs/boundary.py`)

| Method | Def Line | Signature | Returns | Algorithm & Validation Rules |
|---|---|---|---|---|
| `create_boundary_tab` | `:36` | `create_boundary_tab(self) -> QWidget` | `QWidget` | Builds mode combo, inlet group, and outlet group; disables both groups initially (`Auto` mode). |
| `import_boundary_csv` | `:200` | `import_boundary_csv(self, table) -> None` | `None` | Prompts `QFileDialog.getOpenFileName` and delegates to `load_boundary_from_file_direct`. |
| `load_boundary_from_file_direct` | `:210` | `load_boundary_from_file_direct(self, file_path, table) -> None` | `None` | Reads CSV via `pd.read_csv(file_path)`. Requires `len(df.columns) >= 2` (positional indexing `row.iloc[0]`, `row.iloc[1]`, optional `row.iloc[2]` — column header names are ignored!). Parses col 0 with `pd.to_datetime` → `QDateTimeEdit` cell, col 1 as `float`, and if `table.columnCount() > 2`, col 2 as `float` (falling back to global spinbox value if missing/invalid). Sets `self.inlet_file_path` or `self.outlet_file_path`. Note: `is_individual` at `:224-228` is computed and **never used** (`table.columnCount() > 2` at `:258` is checked instead). |
| `validate_boundary_table` | `:284` | `validate_boundary_table(self, table, table_name) -> tuple[np.ndarray, np.ndarray, np.ndarray \| None]` | `(times_hr, values, transitions_hr_or_None)` | Enforces: (1) `rowCount > 0`; (2) every `event_dt` satisfies `start_dt <= event_dt <= end_dt` (`:310-315`); (3) finite `float` in col 1 (and col 2 if `columnCount > 2`); (4) no duplicate timestamps (`len(times_hr) == len(set(times_hr))`, `:342`); (5) strictly chronological order (`times_hr == sorted(times_hr)`, `:347-357`). Converts `event_dt` to hours elapsed since `start_dt`. |
| `set_datetime_cell` | `:363` | `set_datetime_cell(self, table, row, col, datetime_value) -> None` | `None` | Embeds a styled `QDateTimeEdit` (`"yyyy-MM-dd HH:mm:ss"`, calendar popup) via `table.setCellWidget`. |
| `get_datetime_from_cell` | `:379` | `get_datetime_from_cell(self, table, row, col) -> datetime \| None` | `datetime \| None` | Extracts `widget.dateTime().toPyDateTime()` if cell holds a `QDateTimeEdit`; otherwise falls back to `table.item(row, col).text()` parsed first as ISO datetime, then as float hour offset from `start_dt` (`:386-396`). |

### Boundary CSV Format (2-Column or 3-Column, Positional)

```csv
Datetime,Value,Transition
2026-02-08 10:00:00,1.2,0.1
2026-02-08 12:00:00,0.8,0.2
```
*(Also accepts field files like `data/KBA-HRM - KBA.csv` where column 0 is timestamp and column 1 is mass flow in `kg/s`; header names are not checked.)*

---

## 5. Steady State Matching Tab (`GUI/tabs/steady_state.py`)

**Class:** `SteadyStateMatchingTabMixin` (`GUI/tabs/steady_state.py:17`, lines 1–274). Calibrates pipe wall roughness $\varepsilon$ (`mm`) from observed steady-state DCS snapshots via `SteadyStateMatchingThread` (see [threads.md](threads.md#5-steadystatematchingthread-guithreadspy458)).

> [!WARNING]
> **Banner text vs actual objective (`GUI/tabs/steady_state.py:31-32`):** The UI banner states *"minimizes the error between predicted and measured outlet pressures"*, whereas `SteadyStateMatchingThread` fixes both `p_in` and `p_out` and minimizes the **mass-flow SSE** $\sum (\hat{\dot{m}}(\varepsilon) - \dot{m}_{\text{meas}})^2$ (`GUI/threads.py:579-580`).

### Widget & State Attributes (`GUI/tabs/steady_state.py:41-154, 250-262`)

| Attribute on `self` | Type | Default | Range / Decimals | Units | Connected Handler |
|---|---|---|---|---|---|
| `self.ss_matching_table` | `QTableWidget(1, 5)` | 1 sample row: `[114.0, 70.05, 67.77, 46.0, 17.86]` | Headers: `["Mass Flow (kg/s)", "Inlet Pressure (barg)", "Outlet Pressure (barg)", "Inlet Temp (°C)", "Outlet Temp (°C)"]` | `kg/s`, `barg`, `barg`, `°C`, `°C` | Parsed by `run_steady_state_matching` |
| `self.ss_add_btn`, `self.ss_remove_btn`, `self.ss_clear_btn` | `QPushButton` | Add / Remove / Clear | — | — | `add_table_row`, `remove_table_row`, `clear_table` |
| `self.ss_lower_bound` | `QDoubleSpinBox` | `0.04` | `[0.0001, 100.0]`, `4` dec | `mm` | Divided `/ 1000` → `m` (`:213`) |
| `self.ss_upper_bound` | `QDoubleSpinBox` | `0.08` | `[0.0001, 100.0]`, `4` dec | `mm` | Divided `/ 1000` → `m` (`:214`) |
| `self.ss_maxiter` | `QSpinBox` | `50` | `[10, 10000]` | iterations | Passed in `opt_settings['maxiter']` |
| `self.ss_xatol` | `QDoubleSpinBox` | `1e-6` | `[1e-9, 1e-2]`, `8` dec | `m` | Passed in `opt_settings['xatol']` (**note:** `xatol` is in **meters**, while bounds spinboxes are in **mm**!) |
| `self.ss_run_btn` | `QPushButton` | `"⚙️ Calibrate Roughness"` | — | — | `self.run_steady_state_matching` (`:135`) |
| `self.ss_status_label` | `QLabel` | `"Ready"` | — | — | Updated by `ss_thread.progress` |
| `self.ss_result_roughness`, `self.ss_result_error` | `QLabel` | `""` (hidden) | Shown on completion | `mm`, `kg/s` | Populated in `on_ss_optimization_finished` |
| `self.ss_matching_results` | `dict` | *created on finish* | `{'optimal_roughness_mm', 'mae_mf'}` | `mm`, `kg/s` | Exported to JSON (`main_window.py:2224`) |
| `self.roughness_updated_label` | `QLabel` | *created lazily on finish* (`:259-262`) | `" (Automatically Updated by Matching Tab)"` | — | Appended to `self.roughness_input['layout']` |

### Methods

- **`run_steady_state_matching(self) -> None` (`:162`):**
  1. Parses valid 5-float rows from `ss_matching_table` (silently skipping incomplete/non-numeric rows, `:166-178`); warns and aborts if `0` valid rows remain (`:180-182`).
  2. Checks soft warnings (`flow <= 0`, `p_in <= p_out`, `T_in_K` or `T_out_K` outside hardcoded `[293, 323] K`, `:186-197`) and prompts `"Proceed anyway?"` (`:199-203`). *(Note: default sample `T_out = 17.86 °C = 291.01 K < 293 K` triggers this warning immediately even though the shipped PVT NPZ covers `230–350 K`.)*
  3. Calls `self.get_config_dict()` (`:207` — note this unnecessarily requires valid simulation start/end datetimes and boundary tables if `bc_mode != 'auto'`), verifies `lower_bound_m < upper_bound_m` (`:219`), and launches `self.ss_thread = SteadyStateMatchingThread(data_rows, config, opt_settings)` (`:230-235`).
- **`on_ss_optimization_finished(self, results) -> None` (`:237`):** Displays `optimal_roughness_mm` and `mae_mf`, saves `self.ss_matching_results`, **auto-writes `r_mm` into `self.roughness_input['spinbox']` (`:256`)**, and shows `roughness_updated_label`. *(Note: if `r_mm > 1.0 mm`, `roughness_input['spinbox']` clamps it to its `1.0 mm` maximum even though `ss_upper_bound` allows up to `100.0 mm`!)*
- **`on_ss_optimization_error(self, err_msg) -> None` (`:269`):** Re-enables `ss_run_btn`, marks status red, and shows `QMessageBox.critical`.

---

## 6. Transient Matching Tab (`GUI/tabs/transient.py`)

**Class:** `TransientMatchingTabMixin` (`GUI/tabs/transient.py:17`, lines 1–390). Calibrates linepack capacitance multiplier $k_c$ and systematic flow-meter drift ($b$ in `kg/h`, $\varepsilon_{\text{inlet}} = -b/3600$ in `kg/s`) from historical DCS time series via `TransientMatchingThread` → `engine.geo_kc_calibration.run_geo_calibration_gui` (see [../engine/geo_calibration.md](../engine/geo_calibration.md)).

### Widget & State Attributes (`GUI/tabs/transient.py:41-185`)

| Attribute on `self` | Type | Default | Range / Options | Units | Connected Handler |
|---|---|---|---|---|---|
| `self.tm_table` | `QTableWidget(0, 7)` | `0` rows (read-only preview of `df.head(20)`) | Headers: `["Date", "Inlet Mass Flow (kg/s)", "Inlet Pressure (barg)", "Inlet Temp (°C)", "Outlet Mass Flow (kg/s)", "Outlet Pressure (barg)", "Outlet Temp (°C)"]` | ISO, `kg/s`, `barg`, `°C` | Populated by `load_transient_csv_direct` (`:214-223`) |
| `self.tm_load_csv_btn`, `self.tm_clear_data_btn` | `QPushButton` | `"📂 Load DCS CSV"`, `"🗑️ Clear Data"` | — | — | `load_transient_csv` (`:188`), `clear_transient_data` (`:228`) |
| `self.tm_status_label`, `self.tm_data_summary` | `QLabel` | `"Status: No data loaded"`, `""` | — | — | Record count & date span |
| `self.tm_segments_spin` | `QSpinBox` | `50` | `[10, 500]`, step `10` | segments | Injected as `config['n_segments']` (`:243`) |
| `self.tm_run_btn` | `QPushButton` | `"⚙️ Run Calibration"` | — | — | `run_transient_matching` (`:236`) |
| `self.tm_exec_status` | `QLabel` | `"Ready"` | — | — | Updated by `tm_thread.progress` |
| `self.tm_res_cal`, `self.tm_res_drift` | `QLabel` | `""`, `""` | Displays `k_c`, `R²`, `RMSE (t)` and `b (kg/h)`, `eps_inlet (kg/s)` | — | Updated on finish/import |
| `self.tm_enable_kc_cb` | `QCheckBox` | `False` | `"Enable Capacitance Coefficient K"` | `bool` | `on_kc_enable_changed` (`:307`); read in `get_config_dict` (`main_window.py:1548`) |
| `self.tm_enable_drift_cb` | `QCheckBox` | `False` (auto-set `True` on calibration finish, `:293`) | `"Enable inlet drift correction in simulation"` | `bool` | Read in `get_config_dict` (`main_window.py:1552`) |
| `self.tm_val_box` | `QDoubleSpinBox` | `1.0` | `[0.01, 10.0]`, `4` dec, step `0.01` | `[-]` | Active $k_c$ value when `tm_enable_kc_cb` is checked |
| `self.tm_view_plots_btn` | `QPushButton` | `"🔍 View Diagnostic Plots"` (disabled) | Opens `self.tm_html_path` via `QDesktopServices.openUrl` (`:318`) | — | `view_kc_plots` (`:315`) |
| `self.tm_export_btn`, `self.tm_import_btn` | `QPushButton` | Export (disabled) / Import (enabled) | Standalone `kc_model.json` | — | `export_kc_model` (`:322`), `import_kc_model` (`:348`) |
| `self.transient_df` | `pd.DataFrame \| None` | `None` | Full DCS DataFrame | — | Passed to `TransientMatchingThread` |
| `self.tm_models`, `self.tm_calibrated_model`, `self.tm_html_path` | `dict \| None`, `dict \| None`, `str \| None` | `None` | Calibration outputs | — | Used by simulation `drift_info` and JSON export |

### DCS CSV Schema (`load_transient_csv_direct`, `:194-205`) & `kc_model.json` Schema (`:332-341`)

- **Required DCS CSV columns** (whitespace-stripped via `df.columns.str.strip()`, e.g. `data/TRANSIENT.csv`):
  `DATE` (datetime), `INLET Q` (`kg/s`), `INLET P` (`barg`), `INLET T` (`°C`), `OUTLET Q` (`kg/s`), `OUTLET P` (`barg`), `OUTLET T` (`°C`).
- **Standalone `kc_model.json` schema (`export_kc_model` / `import_kc_model`, `:322-390`):**
  ```json
  {
    "version": "2.1",
    "calibrated": {
      "kc_mean": 0.9909,
      "drift_kg_per_h": -5229.73,
      "eps_inlet_kg_per_s": 1.4527,
      "r2": 0.9834,
      "rmse": 185579.97
    }
  }
  ```
- **Note on `clear_transient_data` (`:228-235`):** Resets `transient_df` and `tm_table`, but leaves `self.tm_file_path` untouched on `self`. Also note `update_kc_state` (`:302-305`) is a backward-compatible no-op.

---

## 7. Results Tab (`GUI/tabs/results.py`)

**Class:** `ResultsTabMixin` (`GUI/tabs/results.py:16`, lines 1–157). Provides a 14-item `QCheckBox` selector (`self.plot_checkboxes: dict[str, QCheckBox]`, all unchecked by default) for post-simulation Matplotlib plots generated by `engine/plotting.py` (see [../engine/plotting.md](../engine/plotting.md)).

> [!NOTE]
> Module comment (`GUI/tabs/results.py:4`) mentions *"Plotly HTML files"*, which is inaccurate: both `view_selected_plots()` (`main_window.py:2041`) and `view_all_plots()` (`main_window.py:2133`) render native **Matplotlib** windows (`ISG.plot_*` + `plt.show()`).

### Plot Keys in `self.plot_checkboxes` (`GUI/tabs/results.py:40-69`)

| Checkbox Key | Label | Dispatched Engine Function (`main_window.py:2068-2122`) |
|---|---|---|
| `"pressure_profiles"` | Pressure Profiles (Spatial Evolution) | `ISG.plot_pressure_profiles(results, pipeline_config)` |
| `"pressure_time_series"` | Pressure Time Series | `ISG.plot_pressure_time_series(results, pipeline_config)` |
| `"pressure_time_series_interactive"` | Interactive Pressure Time Series | `ISG.plot_pressure_time_series_interactive_simple(results, pipeline_config)` |
| `"pressure_heatmap"` | Pressure Heatmap (2D) | `ISG.plot_pressure_heatmap(results, pipeline_config)` |
| `"mass_flow_profiles"` | Mass Flow Profiles (Spatial Evolution) | `ISG.plot_mass_flow_profiles(results, pipeline_config)` |
| `"temperature_profile"` | Temperature Profile | `ISG.plot_temperature_profile(results, pipeline_config)` |
| `"density_profiles"` | Density Profiles (Spatial Evolution) | `ISG.plot_density_profiles(results, pipeline_config)` |
| `"viscosity_profiles"` | Viscosity Profiles (Spatial Evolution) | `ISG.plot_viscosity_profiles(results, pipeline_config)` |
| `"boundary_flows"` | Boundary Mass Flows | `ISG.plot_boundary_flows(results)` |
| `"boundary_temps"` | Boundary Temperatures | `ISG.plot_boundary_temps(results)` |
| `"mass_flow_heatmap"` | Mass Flow Heatmap | `ISG.plot_mass_flow_heatmap(results, pipeline_config)` |
| `"line_pack"` | Line Pack Evolution | `ISG.plot_line_pack(results)` |
| `"elevation_profile"` | Pipeline Elevation Profile | `ISG.plot_elevation_profile(results, pipeline_config)` |
| `"mass_conservation"` | Mass Conservation Analysis | `ISG.plot_mass_conservation(results)` |

**Buttons & methods:**
- `"  ✔  Select All"` → `select_all_plots(self)` (`:149`), `"✗ Deselect All"` → `deselect_all_plots(self)` (`:154`) *(buttons are local variables in `create_results_tab`, not attributes on `self`)*.
- `self.view_selected_btn` (`"🔍  View Selected Plots"`, initially disabled; enabled in `on_simulation_finished`) → `self.view_selected_plots` (`main_window.py:2041`).
- `self.view_all_btn` (`"View All Plots"`, initially disabled; enabled in `on_simulation_finished`) → `self.view_all_plots` (`main_window.py:2133`).

---

## 8. Export Tab (`GUI/tabs/export.py`)

**Class:** `ExportTabMixin` (`GUI/tabs/export.py:17`, lines 1–653). Exports `self.results` trajectories and summary tables into `<export_dir>/simulation_<data_type>.<csv|tsv|xlsx>`.

### Widget Attributes (`GUI/tabs/export.py:39-150`)

| Attribute on `self` | Type | Default | Options / Description |
|---|---|---|---|
| `self.export_checkboxes` | `dict[str, QCheckBox]` | `"times"`, `"pressures"`, `"mass_flows"`, `"summary"` checked (`True`); other 5 unchecked (`False`) | 9 selectable export datasets (table below) |
| `self.export_format_combo` | `QComboBox` | Index `0` (`"CSV (Comma Separated)"`) | `0`: `.csv` (`,`), `1`: `.tsv` (`\t`), `2`: `.xlsx` (`df.to_excel`) |
| `self.include_headers_check` | `QCheckBox` | `True` | Passed as `header=include_headers` |
| `self.include_timestamps_check` | `QCheckBox` | `True` | Adds `'DateTime'` column (`%Y-%m-%d %H:%M:%S`) when `results['simulation_start_datetime']` exists |
| `self.convert_units_check` | `QCheckBox` | `True` | Converts `Pa → barg` (`(P - 101325)/1e5`), `kg/s → kg/h` (`* 3600`), `K → °C` (`- 273.15`) |
| `self.export_selected_btn` | `QPushButton` | `"📁 Export Selected Data"` (disabled until simulation finishes) | Connected to `self.export_selected_data` (`:170`) |

### Exported File Schemas (`export_selected_data`, `:170-273` & `_export_*`, `:274-653`)

| Key & Output Basename | Helper Method | Default Checked | Columns Written (`convert_units=True` vs `False`) |
|---|---|---|---|
| `"times"` → `simulation_times.*` | `_export_times_data` (`:274`) | **Yes** | `Time_seconds`, `[DateTime]` |
| `"pressures"` → `simulation_pressures.*` | `_export_pressures_data` (`:292`) | **Yes** | `Time_seconds`, `[DateTime]`, `Pressure_Node_1_barg` … `Pressure_Node_N_barg` (or `Pressure_Node_i_Pa`) |
| `"mass_flows"` → `simulation_mass_flows.*` | `_export_mass_flows_data` (`:333`) | **Yes** | `Time_seconds`, `[DateTime]`, `MassFlow_Segment_1_kg_per_h` … `MassFlow_Segment_{N-1}_kg_per_h` (or `*_kg_per_s`) |
| `"line_pack"` → `simulation_line_pack.*` | `_export_line_pack_data` (`:372`) | No | `Time_seconds`, `[DateTime]`, `LinePack_kg`, `LinePack_tonnes` (always writes both) |
| `"temperatures"` → `simulation_temperatures.*` | `_export_temperatures_data` (`:393`) | No | `Time_seconds`, `[DateTime]`, `Inlet_Temp_C`, `Outlet_Temp_C` (or `*_K`) — **repeats static `operating.T_inlet` / `T_outlet` across all rows** |
| `"conservation"` → `simulation_conservation.*` | `_export_conservation_data` (`:460`) | No | `Metric`, `Value`, `Unit` (4 rows: Mean Abs Error, Max Abs Error, RMS Error, Normalized Mean Abs Error) |
| `"config"` → `simulation_config.*` | `_export_config_data` (`:482`) | No | `Parameter`, `Value` (flattened `get_config_dict_for_export()`) |
| `"trip_events"` → `simulation_trip_events.*` | `_export_trip_events_data` (`:513`) | No | `Time_seconds`, `Event_Type`, `Description`, `[DateTime]` (writes 1 `'No Trip Events'` placeholder row if empty) |
| `"summary"` → `simulation_summary.*` | `_export_summary_data` (`:546`) | **Yes** | `Parameter`, `Value`, `Units` (~25 KPI rows: duration, steps, nodes, outlet P min/max/avg, inlet flow min/max/avg, line pack stats, conservation, HRM trip, config) |
| *`"densities"`, `"viscosities"`* | `_export_densities_data` (`:422`), `_export_viscosities_data` (`:441`) | *Unreachable* | **Dead branches** in `export_selected_data` (`:241-244`): omitted from `export_types` (`:41-51`); write `'Density/Viscosity calculation not yet implemented'`. |

### Known Export Bugs & Caveats

1. **Excel (`.xlsx`) export fails without `openpyxl` (`GUI/tabs/export.py:97, 288`):** `openpyxl` is neither listed in `requirements.txt` nor installed in `./venv`. Selecting `"Excel (.xlsx)"` raises `ModuleNotFoundError: No module named 'openpyxl'` inside `df.to_excel(...)`, caught per-file at `:256` and ending with `"No files were successfully exported"`.
2. **Summary omits `"Config: ..."` rows when `convert_units=False` (`GUI/tabs/export.py:625-638`):** In `_export_summary_data`, `if convert_units:` has no `else:` branch for the 5 `operating` rows, silently omitting them in raw SI export mode.
3. **Static temperatures exported (`GUI/tabs/export.py:403-414`):** `_export_temperatures_data` exports constant initial `operating.T_inlet` and `operating.T_outlet` rather than `results` nodal or scheduled boundary temperatures.

---

## 9. Cross-Links

- Host window, shared table helpers, and `get_config_dict`: [main_window.md](main_window.md)
- Background execution & calibration threads: [threads.md](threads.md)
- Gas composition modal dialog: [dialogs.md](dialogs.md)
- Unit tests for boundary, steady-state, and transient tabs: [tests.md](tests.md)

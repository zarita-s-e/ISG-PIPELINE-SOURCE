# Application Entry Points & Main Window (`GUI.py`, `GUI/main.py`, `GUI/__init__.py`, `GUI/main_window.py`)

Verified against `GUI.py` (lines 1–12), `GUI/main.py` (lines 1–36), `GUI/__init__.py` (lines 1–19), and `GUI/main_window.py` (lines 1–2366) on 2026-11-30.

---

## 1. Entry Points & Package Exports

### 1.1 `GUI.py` (Repo-Root Launcher, lines 1–12)

Thin command-line entry point at repository root:
```python
from GUI.main import main

if __name__ == "__main__":
    main()
```

Run from the **repository root** so relative asset and repo-root path resolution succeed:
```bash
./venv/bin/python GUI.py
```

### 1.2 `GUI/main.py` (`main()`, lines 13–36)

| Function | Def Line | Signature | Returns |
|---|---|---|---|
| `main` | `GUI/main.py:13` | `main() -> NoReturn` | Calls `sys.exit(app.exec())` (`:33`) |

**Startup sequence (`GUI/main.py:17-33`):**
1. Creates `app = QApplication(sys.argv)` (`:17`).
2. Scales global application font to `10 pt` (`font = app.font(); font.setPointSize(10); app.setFont(font)`, `:20-22`).
3. Forces Qt cross-platform `"Fusion"` style (`app.setStyle("Fusion")`, `:25`).
4. Instantiates `window = PipelineSimulatorGUI()` (`:27`, which runs `init_ui()` and `apply_dark_theme()` internally).
5. Calls `window.apply_dark_theme()` a second time (`:30`), `window.show()` (`:32`), and enters the event loop via `sys.exit(app.exec())` (`:33`).

### 1.3 `GUI/__init__.py` (lines 1–19)

Re-exports public GUI symbols (used by `tests/test_gui_manual.py:13` and `tests/test_steady_state_matching.py:11`):
- `PipelineSimulatorGUI` (`from GUI.main_window import PipelineSimulatorGUI`, `:10`)
- `PVTGenerationThread`, `PVTGenerationThreadMulti`, `SimulationThread`, `SteadyStateMatchingThread`, `TransientMatchingThread` (`from GUI.threads import ...`, `:11-17`)
- `minimize_scalar` (`from scipy.optimize import minimize_scalar`, `:19` — legacy re-export; note `GUI/threads.py:17` imports `minimize_scalar` directly into `GUI.threads`).

---

## 2. Class Architecture: `PipelineSimulatorGUI` (`GUI/main_window.py:73`)

```python
class PipelineSimulatorGUI(
    QMainWindow,
    PipelineTabMixin,
    FluidTabMixin,
    SimulationTabMixin,
    BoundaryTabMixin,
    SteadyStateMatchingTabMixin,
    TransientMatchingTabMixin,
    ResultsTabMixin,
    ExportTabMixin,
):
```

`PipelineSimulatorGUI` uses **cooperative flat multiple inheritance**: every tab mixin in `GUI/tabs/*.py` reads and writes widget/data attributes directly on `self` (there are no isolated sub-controller instances or private namespaces).

- **Window geometry & title (`init_ui`, `:92-93`):** `"Pipeline Transient Flow Simulator"`, initial geometry `(100, 100, 1400, 900)`.
- **Central layout (`:99-118`):** Horizontal `QSplitter` (`[840, 560]` px = 60% / 40% split):
  - **Left (`create_input_panel`, `:315`):** Scrollable container (`minWidth=500`) with header (`"ISG KBA-HRM PIPELINE\nver.18042026"` + ISG logo), 8-tab `QTabWidget` (`:375-401`), and 4 bottom action buttons (`▶ Run Simulation`, `🔄 Reset to Defaults`, `📥 Import Config`, `💾 Export Config`, `:408-440`).
  - **Right (`create_output_panel`, `:609`):** `"Status"` readiness grid (`self.status_group`, `:625`), `"General"` live parameter summary (`self.info_group`, `:696`), and monospace read-only console `self.output_text` (`Courier 10pt`, `NoWrap`, `:754-759`).
- **Modal busy helper:** `WaitDialog(QDialog)` (`GUI/main_window.py:46-71`; documented in [dialogs.md](dialogs.md#3-waitdialog-guimain_windowpy46)).

### Core Instance State Initialized on `PipelineSimulatorGUI`

| Attribute | Initialized At | Type | Purpose |
|---|---|---|---|
| `self.results` | `main_window.py:82` | `dict \| None` | Latest simulation output payload returned by `SimulationThread.finished` |
| `self.simulation_thread` | `main_window.py:83, 1735` | `SimulationThread \| None` | Active or last transient solver `QThread` |
| `self.pvt_thread` | `main_window.py:1926` | `PVTGenerationThreadMulti` | Active or last PVT generation `QThread` |
| `self.inlet_file_path`, `self.outlet_file_path` | `main_window.py:84-85` | `str \| None` | Last imported KBA/HRM boundary CSV paths |
| `self.ss_file_path` | `main_window.py:86` | `str \| None` | Reserved steady-state CSV path (`None`; never set in UI) |
| `self.tm_file_path` | `main_window.py:87` | `str \| None` | Last loaded DCS transient CSV path |
| `self.status_timer` | `main_window.py:143-145` | `QTimer` | Fires every `500 ms` calling `self.check_simulation_readiness()` |
| `self.export_paths_only_cb` | `main_window.py:680-681` | `QCheckBox` | `"Save data as file paths only (keeps config small)"` (default `True`) |
| `self.output_text` | `main_window.py:754` | `QTextEdit` | Read-only monospace simulation/calibration console |

*(Tab-specific widget and data attributes are cataloged in [tabs.md](tabs.md).)*

---

## 3. Unit Conversion Conventions (GUI $\leftrightarrow$ Engine / JSON)

All GUI spinboxes use field engineering units (**barg**, **°C**, **mm** for roughness, **hours** for transitions and schedule offsets), while `engine/` and exported JSON operating keys use **SI units**:

| Quantity | GUI Widget & Unit | Conversion to SI (`get_config_dict`, `:1511-1646`) | Inverse Conversion on JSON Import (`:1156-1208`) |
|---|---|---|---|
| Pipe roughness $\varepsilon$ | `roughness_input` (`mm`) | $\varepsilon_{\text{m}} = \varepsilon_{\text{mm}} / 1000$ (`:1563`) | $\varepsilon_{\text{mm}} = \varepsilon_{\text{m}} \times 1000$ (`:1157`) |
| Pressures $P_{\text{in}}, P_{\text{out}}$ | `p_inlet_input`, `p_outlet_input` (`barg`) | $P_{\text{Pa}} = (P_{\text{barg}} + 1.01325) \times 10^5$ (`:1515-1517`) | $P_{\text{barg}} = (P_{\text{Pa}} / 10^5) - 1.01325$ (`:1164, 1167`) |
| HRM trip pressure $P_{\text{trip}}$ | `hrm_trip_pressure_input` (`barg`) | $P_{\text{trip, Pa}} = (P_{\text{trip, barg}} + 1.01325) \times 10^5$ (`:1526-1527`) | Stored directly in **barg** in JSON (`hrm_trip_pressure_barg`, `:1178, 2202`) |
| Temperatures $T_{\text{in}}, T_{\text{out}}$ | `t_inlet_input`, `t_outlet_input` (`°C`) | $T_{\text{K}} = T_{\text{°C}} + 273.15$ (`:1522-1523`) | $T_{\text{°C}} = T_{\text{K}} - 273.15$ (`:1170, 1173`) |
| Simulation duration $t_{\text{end}}$ | `end_datetime - start_datetime` | `(end_dt - start_dt).total_seconds()` (`s`, `:1541`) | `end_dt = start_dt + timedelta(seconds=config['t_end'])` (`:1187`) |
| Ramp transition $\Delta t_{\text{trans}}$ | `inlet_transition_input` / col 2 (`hours`) | $\Delta t_{\text{s}} = \Delta t_{\text{hr}} \times 3600.0$ (`:1610-1623`) | $\Delta t_{\text{hr}} = \Delta t_{\text{s}} / 3600.0$ (`:1205, 1207`) |
| BC event timestamps | `QDateTimeEdit` cell widgets | `times_hr = (event_dt - start_dt).total_seconds() / 3600.0` (`h`, `tabs/boundary.py:318`) | `dt = start_dt + timedelta(hours=float(t_hr))` (`:2287`) |

---

## 4. Configuration Dictionaries & JSON Schema

`PipelineSimulatorGUI` produces two slightly different configuration dictionaries:
1. **`get_config_dict()` (`GUI/main_window.py:1481-1648`):** Validated runtime dictionary passed to `SimulationThread`, `SteadyStateMatchingThread`, and `TransientMatchingThread`. Raises `ValueError` if PVT file is missing, elevation has $<2$ or non-monotonic points, `end_dt <= start_dt`, or active boundary tables fail chronological validation. If `elevation_table` has rows while `self.elevation_file_path is None`, writes a temporary CSV via `save_elevation_to_temp_csv()` (`:1495-1497`).
2. **`get_config_dict_for_export()` (`GUI/main_window.py:2155-2261`):** Unvalidated serialization dictionary written to disk by `export_configuration()` (`:1434`, using `engine.utils.NumpyEncoder` and converting `simulation_start_datetime` via `.isoformat()` at `:1463`). Also formatted as a 2-column table by `ExportTabMixin._export_config_data` (`tabs/export.py:485`).

> [!CAUTION]
> **Shared-state hazard (`GUI/main_window.py:1443`):** `export_configuration()` defaults the save dialog path to `configs/simulation_config.json`. Overwriting `configs/simulation_config.json` mutates the baseline configuration consumed by `data_generation/` and `scenario_configurator.py` (see [../repository/configs.md](../repository/configs.md)).

### Complete Key Mapping (`get_config_dict` vs Exported JSON vs `import_configuration`)

| Key | In `get_config_dict()` (`:1559`) | In Export JSON (`:2189`) | Units / Type | Notes & Differences |
|---|---|---|---|---|
| `'length'` | Yes (`max(x_data)`) | **No** | `m` (`float`) | Recomputed from elevation `x` data at runtime (`:1500`) |
| `'elevation_change'` | Yes (`z[-1] - z[0]`) | **No** | `m` (`float`) | Recomputed from elevation `z` data at runtime (`:1564`) |
| `'diameter'` | Yes | Yes | `m` (`float`) | Default `1.2192` (48 in) |
| `'roughness'` | Yes | Yes | `m` (`float`) | Spinbox `mm / 1000` |
| `'n_nodes'` | Yes | Yes | `int` | Default `80` (`configs/simulation_config.json` uses `40`) |
| `'pvt_file'` | Yes (abs/current path) | Yes (`get_relative_path`) | `str \| None` | On import (`:1210-1226`), searches repo-relative and basenames in `lookup_tables/`, `data/`, `configs/`, `""` |
| `'elevation_file'` | Yes (or temp CSV) | Yes (`get_relative_path`) | `str \| None` | Same 4-folder fallback search on import (`:1228-1244`) |
| `'elevation_data'` | **No** | Yes (`list[list[str]] \| None`) | `[[x, z], ...]` | `None` when `export_paths_only_cb` is checked AND `elevation_file_path` is set (`:2195`) |
| `'fluid_name'` | Yes | Yes | `str` | `loaded_mixture_name or loaded_fluid_name or "Unknown"` |
| `'mass_flow'` | Yes | Yes | `kg/s` (`float`) | Initial guess (`160.0`); omitted in shipped `configs/simulation_config.json` |
| `'p_inlet'`, `'p_outlet'` | Yes | Yes | `Pa` abs (`float`) | Converted via `(barg + 1.01325) * 1e5` |
| `'T_inlet'`, `'T_outlet'` | Yes | Yes | `K` (`float`) | Converted via `°C + 273.15` |
| `'hrm_trip_pressure'` | Yes | **No** | `Pa` abs (`float`) | Runtime key consumed by `SimulationThread` |
| `'hrm_trip_pressure_barg'` | **No** | Yes | `barg` (`float`) | **Key mismatch with shipped configs** (see §6 Bug #3: `configs/*.json` use `'outlet_trip_pressure_barg'`) |
| `'t_end'` | Yes | Yes | `s` (`float`) | `end_dt - start_dt` in seconds |
| `'simulation_start_datetime'` | Yes (`datetime`) | Yes (`str` ISO-8601) | `datetime` / `str` | Converted via `.isoformat()` in `export_configuration` (`:1463`) |
| `'rtol'`, `'atol'` | Yes | Yes | `float` | Default `1e-5` |
| `'max_step'` | Yes | Yes | `s` (`float`) | Default `120.0` |
| `'use_lru_cache'` | Yes | Yes | `bool` | Default `True` |
| `'use_lookup_table'` | Yes (`False`) | **No** | `bool` | Hardcoded `False` (NPZ table always used) |
| `'lookup_table_points'` | Yes (`2000`) | **No** | `int` | Legacy constant `2000` |
| `'kc_multiplier'` | Yes | Yes | `float` | `tm_val_box.value()` if `tm_enable_kc_cb` is checked else `1.0` (`:1547-1549`) |
| `'kc_model'` | Yes (`None`) | Yes (`None`) | `None` | Always `None` |
| `'drift_info'` | Yes | Yes | `dict \| None` | `{'enabled': True, 'value': eps_inlet_kg_per_s, 'policy': 'inlet'}` if `tm_enable_drift_cb` checked and `tm_calibrated_model` loaded (`:1551-1557`) |
| `'gas_composition'` | **No** | Yes | `dict[str, float]` | Restored on import (`:1307-1313`) |
| `'inlet_file'`, `'outlet_file'` | **No** | Yes (`get_relative_path`) | `str \| None` | Loaded via `load_boundary_from_file_direct` on import when `*_times_hr` is `None` (`:1261, 1282`) |
| `'ss_file'`, `'tm_file'` | **No** | Yes (`get_relative_path`) | `str \| None` | `tm_file` auto-loaded on import when `tm_full_data` is `None` (`:1330`) |
| `'ss_matching_data'` | **No** | Yes (`list[list[str]] \| None`) | 5-col rows | Restored into `ss_matching_table` (`:1337-1338`) |
| `'tm_full_data'` | **No** | Yes (`list[dict] \| None`) | Records of `transient_df` | `None` when `paths_only and tm_file_path`; legacy fallback reads `'tm_matching_data'` (`:1371-1373`) |
| `'tm_settings'` | **No** | Yes (`dict`) | `{'enable_kc', 'enable_drift', 'kc_value'}` | Restores checkboxes & spinbox (`:1376-1380`) |
| `'ss_results'`, `'tm_models'` | **No** | Yes (`dict \| None`) | Calibration outputs | Restores calibrated labels and buttons (`:1383-1415`) |
| `'bc_mode'` | Yes | Yes | `'auto' \| 'multiplier' \| 'absolute'` | Mapped from `bc_mode_combo.currentIndex()` |
| `'inlet_times_hr'`, `'outlet_times_hr'` | If `bc_mode != 'auto'` | If `bc_mode != 'auto'` | `np.ndarray` / `list[float] \| None` | `None` in export if `paths_only` and `*_file_path` set (`:2236, 2241`) |
| `'inlet_multipliers'`, `'outlet_multipliers'` | If `'multiplier'` | If `'multiplier'` | `np.ndarray` / `list[float] \| None` | Dimensionless scaling factors |
| `'inlet_abs_values'`, `'outlet_abs_values'` | If `'absolute'` | If `'absolute'` | `np.ndarray` / `list[float] \| None` | Mass flow setpoints in `kg/s` |
| `'inlet_transition'`, `'outlet_transition'` | If `bc_mode != 'auto'` | If `bc_mode != 'auto'` | `float \| np.ndarray` (`s`) | Array in `get_config_dict` when 3-col table active; **always scalar** in export (`:2238, 2252`) |

---

## 5. Complete Method Reference (`GUI/main_window.py`)

### 5.1 Initialization, Layout, Theming & Paths

| Method | Def Line | Signature | Description & Behavior |
|---|---|---|---|
| `__init__` | `:80` | `__init__(self) -> None` | Initializes `results`, `simulation_thread`, and 4 `*_file_path` attributes to `None`, then calls `self.init_ui()`. |
| `init_ui` | `:90` | `init_ui(self) -> None` | Sets title/geometry (`1400×900`), calls `apply_dark_theme()`, builds horizontal `QSplitter` with `create_input_panel()` (`840 px`) and `create_output_panel()` (`560 px`), and calls `initialize_boundary_tables()`. |
| `initialize_boundary_tables` | `:122` | `initialize_boundary_tables(self) -> None` | Populates `inlet_table` (offsets `[0, 4, 8] h`, values `[1.0, 0.7, 1.0]`) and `outlet_table` (offsets `[0, 6] h`, values `[1.0, 1.2]`) relative to `start_datetime`, and starts `self.status_timer` (`500 ms` interval → `check_simulation_readiness`). |
| `apply_dark_theme` | `:147` | `apply_dark_theme(self) -> None` | Configures dark `QPalette` (`Window=#1e1e1e`, `Base=#2d2d2d`, `Highlight=#2a82da`) and widget stylesheet (`:165-252`). |
| `load_logo_pixmap` | `:254` | `load_logo_pixmap(self, filename="assets/In-Salah-Gas.png") -> QPixmap \| None` | Tries `GUI/<filename>` first (absent on disk), then CWD `<filename>` (`assets/In-Salah-Gas-Bordered.png` succeeds when launched from repo root). Returns `None` if missing/invalid. |
| `get_repo_path` | `:278` | `get_repo_path(self, subfolder=None) -> str` | Resolves repo root as `dirname(dirname(abspath(__file__)))` (parent of `GUI/`), optionally joining `subfolder`. Falls back to `os.getcwd()`. |
| `get_relative_path` | `:291` | `get_relative_path(self, file_path) -> str \| None` | Returns forward-slash path relative to `get_repo_path()` if `file_path` lies inside repo root; otherwise returns `file_path` unchanged (`None` if falsy). |
| `update_logo_size` | `:305` | `update_logo_size(self, coef: float) -> None` | Rescales `self.original_logo_pixmap` to `max(8, int(64 * coef))` px height. **Unused** anywhere in codebase. |
| `create_input_panel` | `:315` | `create_input_panel(self) -> QScrollArea` | Builds header, adds all 8 tabs in order (`Geometry`, `Fluid`, `Simulation`, `Boundary Conditions`, `Steady State Matching`, `Transient Matching`, `Results`, `Export`), and wires the 4 bottom control buttons. |
| `create_output_panel` | `:609` | `create_output_panel(self) -> QWidget` | Builds `"Status"` group (`Geometry`, `Fluid`, `Settings`, `Boundaries`, `Overall`, `Results` rows + `export_paths_only_cb`), `"General"` summary group (10 live fields), and `self.output_text`. |
| `create_input_row` | `:908` | `create_input_row(self, label_text, default_value, min_val, max_val, decimals, tooltip="") -> dict` | Creates `QHBoxLayout` with `QLabel` (`minWidth=200`) + `QDoubleSpinBox` (`fixedWidth=150`, `singleStep=10**(-decimals)`). Returns `{'layout': layout, 'spinbox': spinbox}` (**note: no `'label'` key**). |
| `create_spinbox_row` | `:929` | `create_spinbox_row(self, label_text, default_value, min_val, max_val, tooltip="") -> dict` | Integer counterpart using `QSpinBox`. Returns `{'layout': layout, 'spinbox': spinbox}`. |

### 5.2 Readiness Polling (`check_simulation_readiness`, `:763`)

Executed every `500 ms` by `self.status_timer` (`:143-145`). Evaluates 4 subsystem gates and updates `"Overall"` (`READY` green `#00ff00` iff all 4 pass, else `NOT READY` red `#a83232`) plus the 10 `"General"` summary labels (`:847-905`):

| Status Row | Pass Condition (`OK`) | Failure Messages (`NOT OK`) |
|---|---|---|
| `Fluid` (`status_fluid_row`, `:777-786`) | `bool(self.pvt_file_path)` and `bool(self.gas_composition)` | `"Missing PVT file"`, `"Missing Gas Composition"` |
| `Geometry` (`status_geometry_row`, `:789-801`) | `diameter > 0`, `nodes > 0`, and `bool(get_table_data(elevation_table))` (`rowCount > 0`) | `"Invalid diameter"`, `"Invalid nodes"`, `"Missing elevation data"` |
| `Boundaries` (`status_bc_row`, `:804-819`) | `bc_mode_index == 0` (`Auto`), OR both `inlet_table` and `outlet_table` have `rowCount > 0` | `"Missing inlet data"`, `"Missing outlet data"`, `"Initializing..."` |
| `Settings` (`status_settings_row`, `:822-834`) | `start_datetime.dateTime() < end_datetime.dateTime()` | `"End time must be after start time"`, `"Initializing..."` |

> [!NOTE]
> `check_simulation_readiness` is **advisory only**: it does not disable `self.run_button`. Authoritative validation runs inside `run_simulation()` → `get_config_dict()`. Also note at `:849-853`: `self.info_length` displays `"-"` unless `self.elevation_file_path` is truthy, so manually entered elevation rows show `"-"` until the first run saves a temp CSV.

### 5.3 Table, Boundary & File Helper Methods

| Method | Def Line | Signature | Behavior |
|---|---|---|---|
| `add_table_row` | `:446` | `add_table_row(self, table) -> None` | Appends a row. If `table is self.ss_matching_table`, fills all 5 cells with `"0.0"` (`:452-455`). Otherwise (boundary tables), sets col 0 to `last_dt + 1 h` (or `start_dt` if empty), col 1 to `"1.0"`, and (if 3 cols) col 2 to global transition spinbox value (`:458-488`). |
| `on_individual_transition_changed` | `:493` | `on_individual_transition_changed(self, checked, table, global_input_row) -> None` | Toggles boundary table between 2 columns (`["Date/Time", "Value"]`) and 3 columns (`["Date/Time", "Value", "Transition (h)"]`), populating empty col-2 cells from `global_input_row['spinbox'].value()`. **Contains `KeyError: 'label'` bug at `:510, :518`** (see §6 Bug #1). |
| `remove_table_row` | `:520` | `remove_table_row(self, table) -> None` | Removes `table.currentRow()` (prompts confirmation if removing the last remaining row, `:526-533`; shows info dialog if no row selected, `:542-545`). Shared by Geometry, Boundary, and Steady-State tabs. |
| `clear_table` | `:547` | `clear_table(self, table) -> None` | Prompts `QMessageBox.question` confirmation and calls `table.setRowCount(0)`. |
| `sort_table_by_time` | `:559` | `sort_table_by_time(self, table) -> None` | **Orphan legacy helper** (never called). Reads `float(table.item(row, 0).text())` — incompatible with `QDateTimeEdit` cell widgets (see §6 Bug #4). |
| `on_datetime_changed` | `:585` | `on_datetime_changed(self) -> None` | Slot on `start_datetime` / `end_datetime.dateTimeChanged`; updates `self.simulation_duration_label` in hours (green) or error banner (red if `end_dt <= start_dt`). |
| `on_bc_mode_changed` | `:948` | `on_bc_mode_changed(self, index) -> None` | Slot on `bc_mode_combo.currentIndexChanged`. Enables `inlet_group` and `outlet_group` iff `index != 0`, and renames column-1 header to `"Value"` (`0`), `"Multiplier"` (`1`), or `"Flow (kg/s)"` (`2`). |
| `open_composition_dialog` | `:967` | `open_composition_dialog(self) -> None` | Opens modal `CompositionDialog(self, self.gas_composition)`. If accepted, updates `self.gas_composition`, `self.composition_label` (top 3 components), enables `self.pvt_generate_btn`, and logs full composition to `output_text`. |
| `save_elevation_to_temp_csv` | `:994` | `save_elevation_to_temp_csv(self) -> str` | Writes `self.elevation_table` columns `(0, 1)` to `tempfile.NamedTemporaryFile(suffix='.csv', delete=False)` with header `x,z` and returns its path. |
| `validate_elevation_data` | `:1019` | `validate_elevation_data(self) -> tuple[np.ndarray, np.ndarray]` | Requires $\ge 2$ rows, finite floats in cols 0–1, and strictly increasing `x` (`x_data[i] < x_data[i+1]`). Returns `(x_data, z_data)`. |
| `reset_to_defaults` | `:1047` | `reset_to_defaults(self) -> None` | After confirmation dialog, resets geometry (`D=1.2192 m`, `roughness=0.045 mm`, `nodes=80`), clears elevation & PVT files, restores 11-component `gas_composition` dict, sets `T_in=25°C`, `T_out=15°C`, `mass_flow=160 kg/s`, `P_in=69 barg`, `P_out=62 barg`, `start=now`, `end=now+9h`, `max_step=120 s`, `rtol=atol=1e-5`, `use_cache=True`, `bc_mode=Auto`, and re-runs `initialize_boundary_tables()`. |
| `import_configuration` | `:1124` | `import_configuration(self, file_path=None) -> None` | Prompts for `.json` (default dir `configs/`), shows `WaitDialog`, converts SI → GUI units, resolves external file paths with 4-directory basename fallback (`lookup_tables`, `data`, `configs`, `""`), and restores elevation, boundary tables, composition, steady-state matching, and transient matching state. |
| `export_configuration` | `:1434` | `export_configuration(self) -> None` | Calls `get_config_dict_for_export()`, prompts `QFileDialog.getSaveFileName` (default `configs/simulation_config.json`), shows `WaitDialog`, serializes `simulation_start_datetime` to ISO string, and writes indented JSON with `NumpyEncoder`. |
| `get_table_data` / `set_table_data` | `:2263`, `:2274` | `get_table_data(table) -> list[list[str]]` / `set_table_data(table, data) -> None` | Generic `QTableWidgetItem` string-matrix serializer/deserializer. |
| `populate_boundary_table` | `:2281` | `populate_boundary_table(self, table, times_hr, values) -> None` | Converts hour offsets `times_hr` to `start_dt + timedelta(hours=t_hr)` `QDateTimeEdit` cells in col 0 and string values in col 1. |
| `read_boundary_table` | `:2292` | `read_boundary_table(self, table) -> tuple[list[float], list[float]]` | Unvalidated reader for export: extracts `hours_elapsed` from col-0 `QDateTimeEdit` widgets and `float` values from col 1 (ignores col 2). |
| `load_pvt_file_direct` | `:2312` | `load_pvt_file_direct(self, file_path) -> None` | Non-interactive NPZ loader called by `import_configuration`; parses `metadata` JSON, updates `pvt_file_label`, sets `pvt_plot_dir = Path(file_path).parent`, and enables `pvt_view_btn` if `*.html` files exist alongside the NPZ. |
| `load_elevation_file_direct` | `:2347` | `load_elevation_file_direct(self, file_path) -> None` | Non-interactive CSV loader requiring `'x'` and `'z'` columns; populates `elevation_table`. |

### 5.4 Simulation Execution, PVT Generation & Plot Viewers

| Method | Def Line | Signature | Behavior |
|---|---|---|---|
| `run_simulation` | `:1650` | `run_simulation(self) -> None` | Clears `output_text`, sets `"Results"` badge to `"WAIT"` (amber), validates `end_dt > start_dt`, disables `run_button` (`"⏳ Running..."`), calls `get_config_dict()`, prints human-readable config summary, spawns `SimulationThread(config)`, wires `finished` / `error` / `log`, and calls `.start()`. |
| `on_simulation_log` | `:1744` | `on_simulation_log(self, log_text) -> None` | Appends captured solver stdout to `output_text` and scrolls vertical scrollbar to `maximum()`. |
| `on_simulation_finished` | `:1751` | `on_simulation_finished(self, results) -> None` | Saves `self.results = results`, calls `display_results_summary(results)`, sets `"Results"` badge to `"READY"` (green), re-enables `run_button`, `view_selected_btn`, `view_all_btn`, and `export_selected_btn`. |
| `on_simulation_error` | `:1778` | `on_simulation_error(self, error_msg) -> None` | Appends error banner + traceback to `output_text`, re-enables `run_button`, and opens `QMessageBox.critical`. |
| `display_results_summary` | `:1791` | `display_results_summary(self, results) -> None` | Formats min/max/range of `pressures` (`barg`), `mass_flows` (`kg/h`), initial/final/delta `line_pack` (`tonnes` and `%`), `conservation` (`mean_abs_error`, `max_abs_error` in `kg/s`), `execution_time`, `n_steps`, and average step size (`times[-1] / n_steps`). |
| `generate_plots` | `:1824` | `generate_plots(self) -> None` | Calls `ISG.generate_all_plots(self.results)`. **Orphan method** (superseded by `view_all_plots` at `:2133`; nothing connects to `generate_plots`). |
| `generate_pvt_lookup` | `:1847` | `generate_pvt_lookup(self) -> None` | Validates `gas_composition`, parses `pvt_p_min`/`max` (`bar` → `Pa` via `* 1e5`), `pvt_t_min`/`max` (`K`), `nP >= 10`, `nT >= 10`, normalizes composition via `normalize_composition()`, asks user confirmation, builds `PVT_multi.LookupTableConfig(..., output_dir="lookup_tables")`, and starts `PVTGenerationThreadMulti`. |
| `on_pvt_progress` / `on_pvt_finished` / `on_pvt_error` | `:1939`, `:1943`, `:1981` | Slots for `PVTGenerationThreadMulti` | `on_pvt_finished` auto-loads the new NPZ (`self.pvt_file_path = output_file`, reads `metadata`), sets `pvt_plot_dir = Path("lookup_tables")`, enables `pvt_view_btn`, and shows completion stats (`success_rate`, `computation_time_sec`). |
| `view_pvt_plot` | `:1991` | `view_pvt_plot(self) -> None` | Maps `pvt_plot_combo.currentText()` to `{property}_{fluid_identifier}.html` inside `self.pvt_plot_dir` and calls `webbrowser.open(...)` (**raises `NameError` — see §6 Bug #2**). |
| `view_selected_plots` | `:2041` | `view_selected_plots(self) -> None` | Iterates checked keys in `self.plot_checkboxes`, dispatches each to the corresponding `ISG.plot_*` function in `engine/plotting.py` (`:2068-2122`), and calls `plt.show()` (`:2125`). |
| `view_all_plots` | `:2133` | `view_all_plots(self) -> None` | Calls `ISG.generate_all_plots(self.results)` (`:2146`). |

---

## 6. Verified Bugs & Edge Cases in `GUI/main_window.py`

1. **`KeyError: 'label'` when toggling individual boundary transitions (`GUI/main_window.py:510, 518`):**
   `on_individual_transition_changed` executes `global_input_row['label'].setEnabled(False)` (and `True` on uncheck), where `global_input_row` is `self.inlet_transition_input` or `self.outlet_transition_input` created by `self.create_input_row(...)` (`:908-927`). Because `create_input_row` returns only `{'layout': layout, 'spinbox': spinbox}`, checking `"Define individual transitions in table"` raises an unhandled `KeyError: 'label'` after adding the 3rd column (leaving `global_input_row['spinbox']` disabled and never reaching `label`).
2. **`NameError: name 'webbrowser' is not defined` in `view_pvt_plot` (`GUI/main_window.py:2035`):**
   `webbrowser` is imported in `GUI/tabs/fluid.py:21` (unused there) instead of `GUI/main_window.py`. Clicking **🔍 View Selected Gas Property** catches `NameError` at `:2037` and displays `"Failed to open plot in browser: name 'webbrowser' is not defined"`.
3. **Trip-pressure JSON key mismatch with `configs/*.json` (`GUI/main_window.py:1178, 2202`):**
   Both `configs/simulation_config.json:13` and `configs/17-9-26.json:13` (and `data_generation/configs/envelope.yaml:26`) use `"outlet_trip_pressure_barg"`, whereas `import_configuration` (`:1178`) and `get_config_dict_for_export` (`:2202`) read and write `"hrm_trip_pressure_barg"`. Importing `configs/simulation_config.json` silently ignores `"outlet_trip_pressure_barg"`, and re-exporting replaces it with `"hrm_trip_pressure_barg"`.
4. **Orphan `sort_table_by_time` wipes `QDateTimeEdit` tables (`GUI/main_window.py:559-584`):**
   `sort_table_by_time` expects numeric strings in `table.item(row, 0)`. Calling it on `inlet_table` or `outlet_table` (which use `table.cellWidget(row, 0)` and have `table.item(row, 0) is None`) catches `AttributeError` on every row and then clears the table via `table.setRowCount(0)`.
5. **Individual per-row transitions are not exported to JSON (`GUI/main_window.py:2235-2258, 2292-2310`):**
   `read_boundary_table` reads only columns `0` and `1`, and `get_config_dict_for_export` always writes scalar `self.inlet_transition_input['spinbox'].value() * 3600.0`. Per-row transitions in column `2` and the checked state of `inlet_individual_check` / `outlet_individual_check` are discarded on export.
6. **`reset_to_defaults` UI/state inconsistency (`GUI/main_window.py:1080-1093, 1104`):**
   Sets `self.gas_composition` to a valid 11-component dict (passing the `Fluid` readiness check for composition) while simultaneously setting `self.composition_label` to `"No composition defined"` (`:1092`), and does not reset `hrm_trip_pressure_input` (leaving whatever value was previously entered).
7. **Temporary elevation CSV cleanup (`GUI/main_window.py:1012`):**
   `save_elevation_to_temp_csv` creates `NamedTemporaryFile(..., delete=False)` and never unlinks it on exit. Furthermore, once `self.elevation_file_path` is assigned to that temp file (`:1496`), subsequent edits to `self.elevation_table` do **not** trigger a fresh `save_elevation_to_temp_csv()` call because `self.elevation_file_path is None` (`:1495`) is now `False` — `SimulationThread` will keep reading the stale temp CSV!
8. **Minor button caption drift (`GUI/main_window.py:1709, 1989`):**
   On pre-flight validation error (`:1709`), `run_button` text becomes `"▶ Start Simulation"` instead of `"▶ Run Simulation"` (`:408`). On PVT generation error (`:1989`), `pvt_generate_btn` text becomes `"⚙️ Generate PVT Lookup & Plots"` instead of `"⚙️  Generate PVT Gas Properties"` (`tabs/fluid.py:227`).

---

## 7. Cross-Links

- Tab mixins (`PipelineTabMixin` … `ExportTabMixin`): [tabs.md](tabs.md)
- Worker threads (`SimulationThread`, `PVTGenerationThreadMulti`, etc.): [threads.md](threads.md)
- Modal dialogs (`CompositionDialog`, `WaitDialog`): [dialogs.md](dialogs.md)
- Automated GUI & calibration tests: [tests.md](tests.md)
- Shared config gotchas: [../repository/configs.md](../repository/configs.md)

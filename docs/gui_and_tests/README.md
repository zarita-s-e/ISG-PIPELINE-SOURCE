# GUI & Tests — Reference Documentation Index

Verified against codebase on 2026-11-30.

The `GUI/` package (launched via repo-root `GUI.py`) provides an interactive dark-themed **PyQt6** desktop application for configuring, calibrating, running, visualizing, and exporting KBA–HRM gas pipeline simulations powered by `engine/` (imported as `ISG`). The `tests/` directory holds unit and integration tests covering engine boundary schedules, GUI table/CSV workflows, steady-state roughness calibration, and transient linepack/drift calibration.

---

## 1. Quick Commands

```bash
# Launch the PyQt6 desktop application (always run from repo root)
./venv/bin/python GUI.py

# Run the GUI & calibration test suite (verified: 7 passed in ~18.4 s)
./venv/bin/python -m pytest tests -q

# Run tests in headless / SSH / CI environments without an X server
QT_QPA_PLATFORM=offscreen ./venv/bin/python -m pytest tests -v

# Separate synthetic data-generation test suite (documented in docs/data_generation/)
./venv/bin/python -m pytest data_generation/tests -q
```

---

## 2. Module Documentation Map

| Document | Source Files Covered | Contents |
|---|---|---|
| **[main_window.md](main_window.md)** | `GUI.py`, `GUI/main.py`, `GUI/__init__.py`, `GUI/main_window.py` | Application startup, `PipelineSimulatorGUI` MRO & layout, 500 ms readiness polling (`check_simulation_readiness`), unit conversions (`barg`/`°C`/`mm`/`h` $\leftrightarrow$ SI), `get_config_dict()` vs JSON import/export schema, shared table helpers, plot viewers, and verified bugs. |
| **[tabs.md](tabs.md)** | `GUI/tabs/__init__.py`, `pipeline.py`, `fluid.py`, `simulation.py`, `boundary.py`, `steady_state.py`, `transient.py`, `results.py`, `export.py` | All 8 tab mixins in UI tab-bar order: complete `self.<widget>` inventories with defaults/ranges/units, slot handlers, input CSV formats (Elevation, Boundary 2/3-col, DCS Transient), `kc_model.json` v2.1 schema, and all `simulation_<type>` export schemas. |
| **[threads.md](threads.md)** | `GUI/threads.py` | All 5 `QThread` workers (`PVTGenerationThread`, `PVTGenerationThreadMulti`, `SimulationThread`, `SteadyStateMatchingThread`, `TransientMatchingThread`): signals, `run()` algorithms, `make_absolute_bc` ramp spline, `detect_hrm_trips` crossing interpolation, and roughness SSE optimization. |
| **[dialogs.md](dialogs.md)** | `GUI/dialogs.py`, `WaitDialog` (`GUI/main_window.py:46`) | `CompositionDialog` (21 CoolProp components, ISG defaults, live sum color-coding, validation rules) and modal `WaitDialog` busy indicator. |
| **[tests.md](tests.md)** | `tests/test_boundary_logic.py`, `test_gui_manual.py`, `test_steady_state_matching.py`, `test_transient_matching.py`, `test_bc.csv` | Every test case, mock/patch topology, `test_bc.csv` fixture, `QApplication` singleton import-order caveat, and untested GUI coverage gaps. |

---

## 3. High-Level GUI Architecture

```mermaid
flowchart TB
    Launcher["GUI.py → GUI/main.py:main()"] --> MW["PipelineSimulatorGUI<br/>(GUI/main_window.py:73)"]

    subgraph Mixins["8 Cooperative Tab Mixins (GUI/tabs/*.py, shared self namespace)"]
        T1["1. PipelineTabMixin<br/>(Geometry & Elevation)"]
        T2["2. FluidTabMixin<br/>(NPZ & Composition)"]
        T3["3. SimulationTabMixin<br/>(ICs, Time, Trip, Solver)"]
        T4["4. BoundaryTabMixin<br/>(KBA/HRM Schedules)"]
        T5["5. SteadyStateMatchingTabMixin<br/>(Roughness ε Calibration)"]
        T6["6. TransientMatchingTabMixin<br/>(k_c & Drift Calibration)"]
        T7["7. ResultsTabMixin<br/>(14 Matplotlib Plots)"]
        T8["8. ExportTabMixin<br/>(CSV / TSV / XLSX)"]
    end

    MW --- Mixins
    T2 -->|"open_composition_dialog"| CD["CompositionDialog<br/>(GUI/dialogs.py:17)"]
    MW -->|"import / export"| CFG["configs/simulation_config.json<br/>(Shared Repo State)"]
    T2 -->|"generate_pvt_lookup"| TH_PVT["PVTGenerationThreadMulti"]
    MW -->|"run_simulation<br/>get_config_dict()"| TH_SIM["SimulationThread"]
    T5 -->|"run_steady_state_matching"| TH_SS["SteadyStateMatchingThread"]
    T6 -->|"run_transient_matching"| TH_TM["TransientMatchingThread"]

    TH_PVT & TH_SIM & TH_SS & TH_TM --> ENG["engine/ (imported as ISG)"]
    TH_SIM -->|"self.results"| T7 & T8
```

---

## 4. Key Conventions & Critical Gotchas

- **Engineering units at the UI boundary, SI inside `engine/`:** GUI inputs use `barg`, `°C`, `mm` (roughness), `kg/s`, and `hours` (transitions & schedule offsets); `get_config_dict()` (`GUI/main_window.py:1481`) converts pressures via $P_{\text{Pa}} = (P_{\text{barg}} + 1.01325)\times 10^5$, temperatures via $T_{\text{K}} = T_{\text{°C}} + 273.15$, roughness via $\varepsilon_{\text{m}} = \varepsilon_{\text{mm}} / 1000$, and transitions via $\Delta t_{\text{s}} = \Delta t_{\text{hr}} \times 3600$.
- **`configs/simulation_config.json` is shared mutable state:** Exporting configuration defaults to `configs/simulation_config.json` (`GUI/main_window.py:1443`), overwriting the base config read by `data_generation/`. Also note the key-name divergence between `"outlet_trip_pressure_barg"` in shipped `configs/*.json` and `"hrm_trip_pressure_barg"` in `GUI/main_window.py:1178, 2202`.
- **High-impact GUI bugs verified in code (do not assume these work without fixes):**
  1. Toggling `"Define individual transitions in table"` raises `KeyError: 'label'` in `on_individual_transition_changed` (`GUI/main_window.py:510, 518`).
  2. Clicking `"View Selected Gas Property"` raises `NameError: name 'webbrowser' is not defined` in `view_pvt_plot` (`GUI/main_window.py:2035`).
  3. Generating new PVT tables on Plotly 7 saves the `.npz` file (`GUI/threads.py:129`) and then errors during surface plotting due to deprecated Plotly `titleside`.
  4. Exporting in `"Excel (.xlsx)"` format (`GUI/tabs/export.py:97`) fails with `ModuleNotFoundError: No module named 'openpyxl'` because `openpyxl` is not installed in `./venv`.

---

## 5. Related Documentation Areas

- Root index: [../INDEX.md](../INDEX.md)
- Physics & calibration engine: [../engine/README.md](../engine/README.md)
- Repository configs & field CSV datasets: [../repository/configs.md](../repository/configs.md), [../repository/data.md](../repository/data.md)
- ML windowing & QA/dashboard analysis: [../ml_and_analysis/README.md](../ml_and_analysis/README.md)

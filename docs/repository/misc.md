# `misc/` — Legacy Monoliths, Refactor Utilities & Survey Archive

Everything under [`misc/`](../../misc/) is **archived development scaffolding or source survey material**. Verified via AST import scanning across `engine/`, `data_generation/`, `GUI/`, `tests/`, and root scripts: **zero live modules import anything from `misc/`**. Do not edit these files when maintaining the simulator, and do not execute the refactor scripts.

---

## 1. Pre-Refactor Monolithic Sources

Before the codebase was modularized into the `engine/` and `GUI/` packages, the entire simulator and desktop application lived in two monolithic Python files preserved here for historical reference:

| File | Lines | Size | Top-Level Classes / Functions | Superseded By |
|---|---:|---:|---|---|
| `misc/ISGpipelineModel ORIGINAL.py` | 3,866 | 161.3 KB | `_pchip_model` (`L110`), `temperature_profile` (`L112`), `load_elevation_profile` (`L170`), `create_property_functions_from_npz` (`L234`), `haaland_friction_factor` (`L347`), `create_friction_factor_function` (`L444`), `compute_pressure_profile_marching` (`L526`), `compute_mass_conservation_derivatives` (`L584`), `compute_momentum_derivatives` (`L735`), `compute_line_pack_kernel` (`L917`), `solve_steady_state` (`L952`), `create_capacitance_function` (`L1143`), `create_rhs_function` (`L1230`), `run_transient_simulation`, `run_pipeline_simulation`, plotting & summary helpers, dataclasses | [`engine/`](../../engine/) (`properties.py`, `friction.py`, `steady_state.py`, `transient_kernels.py`, `simulation.py`, `boundary_conditions.py`, `data_structures.py`, `plotting.py`, `summary.py`, `utils.py`) |
| `misc/GUI ORIGINAL.py` | 5,361 | 235.0 KB | `PVTGenerationThread` (`L40`), `PVTGenerationThreadMulti` (`L95`), `SimulationThread` (`L152`), `SteadyStateMatchingThread` (`L474`), `TransientMatchingThread` (`L680`), `CompositionDialog` (`L716`), `PipelineSimulatorGUI` (`L1029`), `main` (`L5345`) | [`GUI/`](../../GUI/) (`threads.py`, `dialogs.py`, `main_window.py`, `tabs/*.py`, `main.py`) + [`GUI.py`](../../GUI.py) |
| `misc/GUI_PipelineSimulatorGUI_only.py` | 4,334 | 193.7 KB | `PipelineSimulatorGUI` (`L1`), `main` (`L4317`) — intermediate slice created after extracting threads and dialogs out of `GUI ORIGINAL.py` | [`GUI/main_window.py`](../../GUI/main_window.py) + [`GUI/tabs/`](../../GUI/tabs/) |

---

## 2. Backward-Compatibility Re-Export Shims

Four tiny wrapper scripts created right after splitting the monoliths and later moved out of the repo root into `misc/`:

| File | Lines | Exact Contents | Note |
|---|---:|---|---|
| `misc/ISGpipelineModel.py` | 9 | `from engine import *` | Broken unless `PYTHONPATH=.` includes repo root |
| `misc/PVT_lookup.py` | 2 | `from engine.PVT_lookup import *` | Same |
| `misc/PVT_lookup_multicomponent.py` | 2 | `from engine.PVT_lookup_multicomponent import *` | Same |
| `misc/geo_kc_calibration.py` | 2 | `from engine.geo_kc_calibration import *` | Same |

---

## 3. One-Off AST Refactor & Lint Helpers

> [!CAUTION]
> **Never execute `generate_mixins.py`, `extract_main.py`, `generate_main.py`, or `split_isg.py`.** They open relative paths such as `"GUI.py"` expecting the 5,361-line monolith and overwrite target files in place.

| File | Lines | Functions / Classes | What It Did During the Refactor |
|---|---:|---|---|
| `misc/split_isg.py` | 78 | `slice_methods(source_path, target_path, methods, prefix="")` (`L3`) | Parsed `ISGpipelineModel.py` with `ast.parse` and sliced top-level functions by line range into `engine/*.py`. |
| `misc/generate_mixins.py` | 30 | `write_mixin(filename, class_name, start_line, end_line, extra_methods=None)` (`L7`) | Opened `"GUI.py"` (`L3`) and sliced hardcoded line ranges into `GUI/tabs/*.py` mixin classes. |
| `misc/extract_main.py` | 76 | `extract_methods(source_path, target_path, keep_methods)` (`L3`) | Extracted core `PipelineSimulatorGUI` methods into `GUI/main_window.py`. |
| `misc/generate_main.py` | 84 | `get_extracted_methods(directory)` (`L5`) | Scanned `GUI/tabs/*.py` ASTs to verify which `PipelineSimulatorGUI` methods had already been extracted into tab mixins. |
| `misc/get_imports.py` | 38 | `get_undefined_names(filename)` (`L4`) | Walked AST nodes of newly split `engine/*.py` modules to detect missing imports after removing wildcard globals. |
| `misc/check_imports.py` | 25 | `Reporter` (`L5`) | Ran `pyflakes.api.checkPath` across refactored packages (`pyflakes` is not installed in `venv/`). |
| `misc/hello.py` | 7 | *(none)* | Smoke test (`print('hello world')`). |

---

## 4. Pipeline Alignment & Elevation Survey Archive

### 4.1 `misc/alignment.py` (300 lines)

Standalone 3D geometry reconstruction and Plotly visualization tool:
- Reads `'Elevation Survey/alignment1.csv'` (`L8`, relative to current working directory — must be run with `cd misc && ../venv/bin/python alignment.py`).
- **`calculate_pipeline_coordinates(df)` (`L11`):** Integrates horizontal bearing changes (`Deviation (°)`) and chainage increments (`Chainage (m)`) into 3D `(x, y, z)` trajectory arrays and chainage in `km`.
- **`get_coords_at_chainage(target_chainage, x, y, z, chainages)` (`L72`):** Interpolates 3D station markers (KBA, block valves, HRM) onto the 3D route and builds an interactive Plotly 3D scene with `assets/In-Salah-Gas.png` branding.

### 4.2 `misc/geo_kc_calibration_result.html`

Duplicate copy of [`lookup_tables/geo_kc_calibration_result.html`](../../lookup_tables/geo_kc_calibration_result.html) produced when running `geo_kc_calibration.py` before it was moved into `engine/`.

### 4.3 `misc/Elevation Survey/` Directory

Contains the engineering source drawings and digitized route survey from which `data/BV_x_z.csv` was derived:
- **`alignment.csv` & `alignment1.csv`:** 238 survey rows × 3 columns (`Ground Elevation (m)`, `Chainage (m)`, `Deviation (°)`).
- **`QT00-F-EEHR-032-0001B.pdf` .. `QT00-F-EEHR-032-0011B.pdf`:** 11 alignment sheet PDFs covering the KBA–HRM route.
- **`1.png` .. `9.png`:** 9 rasterized survey profile extracts.
- **`Elevation Survey.zip`:** Compressed archive of the survey bundle.

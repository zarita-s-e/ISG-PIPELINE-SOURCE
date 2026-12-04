# Dependencies & Python Environment (`requirements.txt`)

This document details every package pinned in [`requirements.txt`](../../requirements.txt), maps each direct dependency to the exact repository modules that import it, lists unpinned packages imported by optional tools, and documents critical binary/ABI compatibility constraints.

---

## 1. Python Interpreter & Virtual Environment

- **Target Python:** **Python 3.12.3** in the checked-in local virtualenv (`./venv/bin/python --version` → `Python 3.12.3`, `venv/lib/python3.12`; note some `__pycache__` folders also contain `cpython-313` `.pyc` files from a system Anaconda interpreter). Compatible with Python $\ge 3.10$ provided binary wheels exist for `CoolProp`, `numba`/`llvmlite`, `pyarrow`, and `PyQt6`.
- **Broken `./venv/bin/pip` shebang gotcha:** `venv/bin/pip` has a hardcoded shebang pointing to an older folder name (`"/home/zarita/Desktop/KBA-HRM PIPELINE data generation/venv/bin/python3"`). Always invoke pip via `./venv/bin/python -m pip ...`.
- **Setup & verification:**
  ```bash
  python3 -m venv venv
  ./venv/bin/python -m pip install -r requirements.txt
  MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen ./venv/bin/python -m pytest -q
  ./venv/bin/python validate_repo.py
  ```

---

## 2. Complete Reference of Pinned Packages (`requirements.txt` — 30 Packages)

`requirements.txt` is an exact-pin (`==`) snapshot of 30 packages (15 direct imports + 15 transitive runtime dependencies):

### 2.1 Direct Dependencies (Imported by Repo Modules)

| Package | Pinned Version | Role | Importing Modules (Verified via AST) |
|---|---|---|---|
| `numpy` | `1.26.4` | Core array & linear algebra types | Every numerical module across `engine/`, `data_generation/`, `GUI/`, and `tests/` (42 files) |
| `scipy` | `1.11.4` | `solve_ivp` (`RK45`), `brentq`, `PchipInterpolator`, `RegularGridInterpolator`, `interp1d`, `minimize_scalar`, `qmc` | `engine/{simulation,steady_state,properties,boundary_conditions,geo_kc_calibration,pvt_helpers,PVT_lookup*}.py`, `data_generation/simulation/{distributions,events}.py`, `GUI/{__init__,threads,tabs/*}.py` |
| `numba` | `0.67.0` | `@njit(cache=True)` JIT compilation of inner PDE, friction, and bilinear lookup loops | `engine/{properties,friction,steady_state,transient_kernels}.py` |
| `CoolProp` | `8.0.0` | Offline GERG-2008 / HEOS thermodynamic & transport property tabulation (`PropsSI`, `AbstractState`) | `engine/{PVT_lookup,PVT_lookup_multicomponent,data_structures}.py` |
| `pandas` | `3.0.5` | CSV & Parquet tabular I/O, datetime handling, QA aggregation | `engine/{properties,plotting,geo_kc_calibration}.py`, `data_generation/{scenario_configurator,simulation/*,ml_prep/*,analysis/*}.py`, `GUI/*`, `extract_stats.py` |
| `pyarrow` | `25.0.1` | Apache Parquet serialization engine (`pd.read_parquet` / `to_parquet` + direct `pyarrow` tables) | `data_generation/simulation/serialization.py` (+ `pandas` parquet backend everywhere) |
| `joblib` | `1.6.0` | Deserializing `data/temperature_shape_model.pkl` at `engine.properties` import time | `engine/properties.py:33` |
| `PyYAML` | `6.0.3` | Modular YAML config loading (`yaml.safe_load` / `safe_dump`) | `data_generation/{config,scenario_configurator,analysis/dashboard}.py` |
| `PyQt6` | `6.11.0` | Desktop GUI widgets, layouts, `QThread` signals/slots, offscreen test harness | `GUI/{main,main_window,dialogs,threads,tabs/*}.py`, `engine/plotting.py`, `tests/{test_gui_manual,test_steady_state_matching}.py` |
| `matplotlib` | `3.11.1` | Static & embedded `FigureCanvasQTAgg` engineering plots | `engine/plotting.py`, `GUI/{main_window,tabs/*}.py`, `data_generation/analysis/generate_report.py` |
| `seaborn` | `0.13.2` | Plot styling & statistical distributions | `engine/plotting.py`, `data_generation/analysis/generate_report.py` |
| `plotly` | `7.0.0` | Interactive HTML 3D PVT surfaces, calibration diagnostics, and Streamlit charts | `engine/{PVT_lookup,PVT_lookup_multicomponent,geo_kc_calibration}.py`, `data_generation/{scenario_configurator,analysis/dashboard}.py` |
| `pillow` (`PIL`) | `12.3.0` | Image loading (`assets/In-Salah-Gas*.png`) and figure export | `data_generation/analysis/dashboard.py`, `misc/alignment.py` |
| `pytest` | `9.1.1` | Unit and integration test runner | `data_generation/tests/test_*.py` (+ executes `tests/test_*.py`) |

### 2.2 Transitive Dependencies Pinned in `requirements.txt`

| Package | Version | Pulled In By |
|---|---|---|
| `llvmlite` | `0.49.0` | `numba==0.67.0` (LLVM JIT backend — tightly coupled to `numba` version) |
| `PyQt6-Qt6`, `PyQt6_sip` | `6.11.2`, `13.12.0` | `PyQt6==6.11.0` Qt6 C++ binaries and SIP bindings |
| `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `pyparsing` | `1.3.3`, `0.12.1`, `4.64.0`, `1.5.1`, `3.3.2` | `matplotlib==3.11.1` |
| `narwhals` | `2.25.0` | `plotly==7.0.0` DataFrame compatibility layer |
| `python-dateutil`, `six` | `2.9.0.post0`, `1.17.0` | `pandas`, `matplotlib` |
| `pluggy`, `iniconfig`, `Pygments` | `1.6.0`, `2.3.0`, `2.21.0` | `pytest==9.1.1` |
| `cloudpickle`, `packaging` | `3.1.2`, `26.3` | Multiprocessing / general packaging utilities |

---

## 3. Optional Unpinned Packages Imported in Auxiliary Tools

All core simulation (`engine/`), Phase 1 generation, Phase 2 ML preparation (`prepare-ml`), dataset QA (`qa_analysis.py`), `extract_stats.py`, and desktop GUI workflows run out-of-the-box with `requirements.txt` (standardized on `pyarrow==25.0.1` for Parquet I/O). Several optional web UIs, DuckDB reports, spreadsheet exports, and legacy notebooks import third-party libraries omitted from `requirements.txt`:

| Package | Imported / Required By | Impact When Missing | Install Command |
|---|---|---|---|
| `streamlit` | `data_generation/scenario_configurator.py:1`, `data_generation/analysis/dashboard.py:1` | Launching either Streamlit web UI raises `ModuleNotFoundError`. | `./venv/bin/python -m pip install streamlit` |
| `duckdb` | `data_generation/analysis/dashboard.py`, `data_generation/analysis/generate_report.py` (`run_kaggle.sh:31` installs it) | Running `generate_report.py` or `dashboard.py` fails without `duckdb`. | `./venv/bin/python -m pip install duckdb` |
| `openpyxl` | `pandas.DataFrame.to_excel` in `GUI/tabs/export.py:97,288` | Exporting `.xlsx` spreadsheets from the GUI Export tab raises `ModuleNotFoundError: No module named 'openpyxl'`; CSV export works normally. | `./venv/bin/python -m pip install openpyxl` |
| `pydrive2` | `export_to_gdrive.py:52` (inside `try/except`), `kaggle_notebook.ipynb` cell 1 | Caught gracefully in `export_to_gdrive.py`, falling back to `rclone` or local zips. | `./venv/bin/python -m pip install pydrive2` |
| `scikit-learn` (`sklearn`) | `notebooks/ss.ipynb` cells 3–4, 8 | Only affects re-running historical regression cells in `notebooks/ss.ipynb`. | `./venv/bin/python -m pip install scikit-learn` |
| `pyflakes` | `misc/check_imports.py:1` | Legacy refactor lint script only; unused. | `./venv/bin/python -m pip install pyflakes` |

---

## 4. Version & Compatibility Gotchas

1. **`pyarrow==25.0.1` Parquet format compatibility:**
   - All checked-in `.parquet` datasets under `data/` were written with `pyarrow 25.0.1` + `pandas 3.0.5` (`StringDtype` / Parquet v2 repetition levels). Older system installations (e.g. Anaconda base `pyarrow < 18`) raise `OSError: Repetition level histogram size mismatch` on `pd.read_parquet(...)`. Always use `./venv/bin/python`.
2. **`plotly==7.0.0` deprecated colorbar `titleside` property:**
   - `engine/PVT_lookup.py` and `engine/PVT_lookup_multicomponent.py` pass `colorbar=dict(..., titleside='right')`, which Plotly 7 removed (`ValueError` during optional HTML plot generation *after* the `.npz` lookup table is already saved to disk; see [`docs/engine/pvt.md`](../engine/pvt.md)).
3. **`numpy==1.26.4` + `scipy==1.11.4` + `numba==0.67.0` + `joblib` pickle:**
   - `data/temperature_shape_model.pkl` is a pickled `scipy.interpolate._cubic.PchipInterpolator` (`scipy 1.11.4`). Upgrading `scipy` across major internal module reorganizations or upgrading `numpy` to `2.x` without rebuilding `scipy`/`numba` can break `joblib.load` or `@njit(cache=True)` cached bitcode (`__pycache__/*.nbc`, `*.nbi`).
4. **Headless / CI PyQt6 execution:**
   - When running GUI or plotting tests without an X11/Wayland display server, prefix commands with `QT_QPA_PLATFORM=offscreen` (e.g. `QT_QPA_PLATFORM=offscreen ./venv/bin/python -m pytest tests -q`).

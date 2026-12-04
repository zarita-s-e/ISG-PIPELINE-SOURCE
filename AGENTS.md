# AGENTS.md — Orientation for Coding Agents

Read this file first before inspecting or modifying the repository, then follow [`docs/INDEX.md`](docs/INDEX.md) to the verified module-level reference for the subsystem you are touching.

---

## 1. System Map

```text
configs/simulation_config.json ──► engine/  (1-D transient + steady-state solver, CoolProp PVT .npz, Haaland friction, k_c/drift calibration)
        ▲              ▲               ▲
        │              │               │
        │        data_generation/ ─────┘  Phase 1 (simulation/): YAML configs -> scenarios -> engine runs -> trajectories + manifest
        │              │                  Phase 2 (ml_prep/):    splits + sliding windows + normalization + derived labels
        │              ▼                  QA/Viz  (analysis/):   qa_analysis, generate_report, showcase, Streamlit dashboard
   GUI/ (PyQt6)    scenario_configurator.py (Streamlit)
   imports/exports JSON & runs engine/ via GUI/threads.py
```

| Area | Source Paths | Verified Documentation |
|---|---|---|
| **Physics Engine** | `engine/` (`simulation.py`, `transient_kernels.py`, `steady_state.py`, `properties.py`, `friction.py`, `boundary_conditions.py`, `data_structures.py`, `PVT_lookup*.py`, `pvt_helpers.py`, `geo_kc_calibration.py`, `plotting.py`, `summary.py`, `utils.py`) | [`docs/engine/README.md`](docs/engine/README.md) |
| **Synthetic Data (Phase 1)** | `data_generation/` (`cli.py`, `config.py`, `configs/*.yaml`, `scenario_configurator.py`, `simulation/*.py`, `tests/*.py`) | [`docs/data_generation/README.md`](docs/data_generation/README.md) |
| **ML Prep & Analysis (Phase 2)** | `data_generation/ml_prep/*.py`, `data_generation/analysis/*.py`, `extract_stats.py` | [`docs/ml_and_analysis/README.md`](docs/ml_and_analysis/README.md) |
| **Desktop GUI & Engine Tests** | `GUI.py`, `GUI/` (`main.py`, `main_window.py`, `threads.py`, `dialogs.py`, `tabs/*.py`), `tests/*.py`, `pytest.ini` | [`docs/gui_and_tests/README.md`](docs/gui_and_tests/README.md) |
| **Solver Benchmarks & GPU/Colab** | `benchmarks/` (`common.py`, `cpu_profiling.py`, `cpu_solvers.py`, `gpu_solvers.py`, `run_benchmarks.py`), `colab_solver_benchmark.ipynb`, `tests/test_benchmarks.py` | [`docs/benchmarks/README.md`](docs/benchmarks/README.md) |
| **Repo, Configs, Data & Runners** | `configs/`, `data/`, `lookup_tables/`, `misc/`, `validate_repo.py`, `*.sh`, `export_to_gdrive.py`, `*.ipynb`, `requirements.txt` | [`docs/repository/README.md`](docs/repository/README.md) |
| **Mathematical Formulation** | — | [`docs/latex/`](docs/latex/) |

---

## 2. Where Documentation Lives

- **[`docs/`](docs/INDEX.md):** Authoritative, code-verified reference documentation. Always start at [`docs/INDEX.md`](docs/INDEX.md). (Superseded historical unverified docs remain preserved in git history at pre-v4 commits.)
- **[`README.md`](README.md):** Environment setup, optional packages, and CLI/GUI quickstart.

---

## 3. Core Conventions

1. **Always run from the repository root (`KBA-HRM PIPELINE (STABLE 3-9-26)/`) using `./venv/bin/python`.**
   - `engine/properties.py`, `data_generation/config.py`, `data_generation/cli.py`, and `GUI/main_window.py` (`get_repo_path()`) resolve paths relative to `<repo_root>`.
   - For headless PyQt6 tests, set `QT_QPA_PLATFORM=offscreen`.
2. **Unit boundaries (SI inside code/datasets vs Plant units in GUI/CSVs):**
   - **Engine, `simulation_config.json` state, and Parquet datasets:** strict SI — **Pa (absolute)**, **K**, **kg/s**, **m**, **s** (roughness in **m** in JSON, e.g. `7.47e-5`).
   - **Raw DCS CSVs (`data/*.csv`) and GUI spinboxes:** **kg/s**, **barg**, **°C**, roughness in **mm**, transition times in **hours**. Conversion: $P_{\text{Pa}} = (P_{\text{barg}} + 1.01325) \times 10^5$, $T_{\text{K}} = T_{^\circ\text{C}} + 273.15$.
3. **Station & column naming:** **KBA** = pipeline inlet ($x = 0\text{ m}$, $z = 462\text{ m}$); **HRM** = pipeline outlet ($x = 450{,}085\text{ m}$, $z = 751\text{ m}$). **Current code** (`data_generation/simulation/serialization.py:29-42`, `ml_prep/windows.py`) writes **`inlet_*` / `outlet_*`** prefixes (`inlet_pressure_Pa`, `outlet_flow_kg_s`, etc.; 24-col `manifest.parquet`, 27-col `ml_manifest.parquet`, 11 base trajectory cols, 22 boundary window cols). **Legacy sample runs on disk** under `data/{full_dataset_run_50,full_dataset_run_1000_new,fsm_test,validation_run_cfg}` use older `kba_*` / `hrm_*` prefixes and 15/18-col manifests.
4. **Two-phase data pipeline:**
   - **Phase 1 (`python -m data_generation generate`):** Reads `data_generation/configs/simulation.yaml` (which resolves `includes:` and loads `configs/simulation_config.json`) and writes `manifest.parquet`, `metadata/generation_config.json`, `rejected/trajectories/`, and accepted `trajectories/`.
   - **Phase 2 (`python -m data_generation prepare-ml`):** Reads a Phase 1 directory + `ml_prep.yaml` and writes `ml_manifest.parquet`, `metadata/normalization.json`, and partitioned `train|validation|test/{trajectories,windows}/`.

---

## 4. Critical Gotchas

- **`configs/simulation_config.json` is mutable shared state:** GUI *Export Configuration* defaults to overwriting it (`GUI/main_window.py:1443`), `scenario_configurator.py` overwrites it (`L39,842`), and `data_generation` reads it (`config.py:203`). Furthermore, `outlet_trip_pressure_barg` in the JSON is an orphan key — the GUI reads/writes `hrm_trip_pressure_barg`, while `data_generation` reads `envelope.outlet_trip_pressure_barg` from `envelope.yaml`. See [`docs/repository/configs.md`](docs/repository/configs.md).
- **Import-time file load in `engine/properties.py:33`:** Importing `engine` immediately executes `joblib.load("<repo>/data/temperature_shape_model.pkl")`. Never move or rename that file.
- **Basename-only path resolution in `data_generation/config.py:209-212`:** `load_simulation_config` strips directory prefixes from `pvt_file` and `elevation_file` via `os.path.basename()` and forces lookup under `lookup_tables/` and `data/`.
- **Trailing space in field CSV headers:** Both `data/KBA-HRM - KBA.csv` and `data/TRANSIENT.csv` spell the inlet flow column `'INLET Q '` (with a trailing space) and use CRLF line endings.
- **Two-phase `NaN` viscosity pocket in shipped `.npz`:** `lookup_tables/gas_properties_mixture_..._table.npz` has 418 `NaN` cells in `viscosity_grid` inside the hydrocarbon phase envelope (peaking at $T \le 288.78\text{ K}$ near $P \approx 39.4\text{ bar}$). Normal `60–75 bar` operation is unaffected, but low-pressure + low-temperature excursions near `40 barg` / `288 K` return `NaN` viscosity. Also, `metadata["fluid_name"]` in the `.npz` is `"Multi-Component Mixture"`, which triggers a benign fluid-name mismatch warning on every load.
- **PyArrow version requirement:** Parquet I/O across `data_generation` and `extract_stats.py` uses `pyarrow` (`./venv/bin/python` ships `pyarrow == 25.0.1`); older system `pyarrow` builds fail on checked-in `data/` Parquet files with `Repetition level histogram size mismatch`.
- **Optional imports (missing from `requirements.txt` and `venv/`):**
  - `streamlit` & `duckdb`: required by `scenario_configurator.py` and `data_generation/analysis/{dashboard,generate_report}.py`.
  - `openpyxl`: required for `.xlsx` export in `GUI/tabs/export.py:97,288`.
  - `pydrive2`: optional Google Drive API backend in `export_to_gdrive.py`.
  - *(Note: `./venv/bin/pip` has a stale shebang from a renamed folder; always invoke `./venv/bin/python -m pip`.)*
- **Validation & testing (`validate_repo.py` & `pytest.ini`):**
  - Run `MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen ./venv/bin/python -m pytest` (discovers `tests/` and `data_generation/tests/` via `pytest.ini` with `-p no:cacheprovider`).
  - Run `./venv/bin/python validate_repo.py` (`[--skip-pytest] [--skip-e2e]`) to verify data/PVT/PCHIP assets, JSON/YAML/ipynb/bash parsing, Markdown relative links, headless `pytest`, an isolated `tempfile.TemporaryDirectory()` Phase 1 → Phase 2 → QA smoke run, and SHA-256 immutability of `configs/simulation_config.json`.
- **Numba `@njit(cache=True)` bitcode cache:** After modifying signatures or globals in `engine/{properties,friction,steady_state,transient_kernels}.py`, clear `engine/__pycache__/` if stale cached bitcode masks changes.
- **Ignore legacy & generated directories:** Do not import or run anything in `misc/` (refactor scripts overwrite files!). Always write test outputs to `pytest`'s `tmp_path` or `tempfile.TemporaryDirectory()`, never to the repo root (`dataset_output*/`, `test_*/`, `test_out/`, and `test_eval_output/` are gitignored). Ignore `venv/` and `lookup_tables/*.html` (except `geo_kc_calibration_result.html`).

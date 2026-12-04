# Repository Layout & File Inventory

This document maps every directory and top-level file in the KBA–HRM Pipeline Digital Twin repository (`KBA-HRM PIPELINE (STABLE 3-9-26)`), distinguishing tracked source code and reference assets from generated datasets and scratch artifacts.

---

## 1. Directory Tree Overview

```text
KBA-HRM PIPELINE (STABLE 3-9-26)/
├── README.md                       # Project overview, installation & quickstart
├── AGENTS.md                       # Orientation, conventions & gotchas for coding agents
├── GUI.py                          # Desktop launcher -> GUI.main.main()
├── validate_repo.py                # Non-intrusive CLI validation & isolated E2E smoke-test suite
├── pytest.ini                      # Pytest discovery config (`tests` + `data_generation/tests`)
├── requirements.txt                # Pinned Python dependencies (30 packages)
├── run_pipeline.sh                 # Local Phase 1 (generate) + Phase 2 (prepare-ml) runner
├── run_kaggle.sh                   # Cloud/Kaggle runner (installs deps + Phase 1 + Phase 2)
├── run_generation_full.sh          # Template illustrating all `generate` CLI flags
├── extract_stats.py                # Phase 2 ML manifest & window stats reporter (`compute_ml_stats`)
├── export_to_gdrive.py             # Dataset zip + Google Drive / PyDrive2 / Rclone exporter
├── kaggle_notebook.ipynb           # Cloud wrapper notebook (`run_kaggle.sh`)
│
├── engine/                         # 1-D transient/steady-state gas pipeline physics core (15 .py files)
│   ├── __init__.py                 # Public package exports
│   ├── data_structures.py          # PipelineConfig, FluidConfig, BoundaryConditions, SimulationConfig, DataFilesConfig
│   ├── properties.py               # Numba 2-D bilinear PVT lookup, PCHIP temperature profile, elevation loader
│   ├── friction.py                 # Numba Haaland turbulent + laminar Darcy friction factor
│   ├── boundary_conditions.py      # Piecewise-linear ramp schedule -> callable f(t)
│   ├── steady_state.py             # Spatial marching + Brent root-finding steady-state solver
│   ├── transient_kernels.py        # Isothermal/non-isothermal mass & momentum PDE RHS kernels
│   ├── simulation.py               # RK45 time integration, trip events, linepack, top-level orchestrator
│   ├── PVT_lookup.py               # Pure-fluid CoolProp PropsSI NPZ table builder
│   ├── PVT_lookup_multicomponent.py# Multi-component CoolProp HEOS parallel NPZ table builder
│   ├── pvt_helpers.py              # Auxiliary RegularGridInterpolator wrapper for density
│   ├── geo_kc_calibration.py       # OLS linepack capacitance (k_c) & meter drift calibration
│   ├── plotting.py                 # Matplotlib/Seaborn engineering plots & Hovmöller heatmaps
│   ├── summary.py                  # Console & text run summaries
│   └── utils.py                    # Formatting & helper utilities
│
├── data_generation/                # Synthetic scenario generation (Phase 1) & ML windowing (Phase 2)
│   ├── __init__.py
│   ├── __main__.py                 # Enables `python -m data_generation`
│   ├── cli.py                      # Subcommands: generate, prepare-ml, coverage, validate
│   ├── config.py                   # Modular YAML (`includes:`) + simulation_config.json loader
│   ├── scenario_configurator.py    # Interactive Streamlit YAML + JSON configuration editor
│   ├── configs/                    # simulation.yaml, ml_prep.yaml, envelope.yaml, events.yaml, validation.yaml, windows.yaml
│   ├── simulation/                 # Phase 1: distributions, history, events, scenario, runner, validation, parallel, serialization, manifest
│   ├── ml_prep/                    # Phase 2: ml_prep, windows, derived_labels, coverage
│   ├── analysis/                   # Post-hoc QA & reporting: dashboard, generate_report, qa_analysis, showcase
│   └── tests/                      # 7 pytest suites for config, sampling, history, events, validation, windows, integration
│
├── GUI/                            # PyQt6 desktop application package
│   ├── __init__.py
│   ├── main.py                     # QApplication bootstrap & stylesheet setup
│   ├── main_window.py              # PipelineSimulatorGUI main window, config import/export, plot viewers
│   ├── threads.py                  # QThread workers: PVT gen, transient sim, SS matching, transient calibration
│   ├── dialogs.py                  # Gas composition editor, wait dialog, interactive viewers
│   └── tabs/                       # 8 tab mixins: pipeline, fluid, boundary, simulation, steady_state, transient, results, export
│
├── configs/                        # Base simulator JSON configs (simulation_config.json, 17-9-26.json)
├── data/                           # Field CSVs, elevation profile, PCHIP .pkl model, sample generated runs
├── lookup_tables/                  # Shipped 50x50 CoolProp .npz table + calibration/PVT .html plots
├── assets/                         # In-Salah-Gas.png & In-Salah-Gas-Bordered.png branding logos
├── tests/                          # Engine & GUI pytest suite (4 test modules + test_bc.csv)
├── notebooks/                      # Historical research notebooks (preprocessing_data.ipynb, ss.ipynb)
├── misc/                           # Archived pre-refactor monoliths, AST split scripts & Elevation Survey PDFs/CSVs
└── docs/                           # Verified reference documentation + LaTeX methodology (docs/latex/)
```

---

## 2. Subsystem Ownership & Documentation Cross-Reference

| Path | Tracked Files | Primary Entry Points | Reference Documentation |
|---|---:|---|---|
| `engine/` | 15 | `engine.run_pipeline_simulation` | [`docs/engine/README.md`](../engine/README.md) |
| `data_generation/simulation/`, `cli.py`, `config.py`, `configs/` | 18 | `python -m data_generation generate` | [`docs/data_generation/README.md`](../data_generation/README.md) |
| `data_generation/ml_prep/`, `data_generation/analysis/`, `extract_stats.py` | 10 | `python -m data_generation prepare-ml` | [`docs/ml_and_analysis/README.md`](../ml_and_analysis/README.md) |
| `GUI.py`, `GUI/`, `tests/` | 20 | `python GUI.py`, `pytest tests` | [`docs/gui_and_tests/README.md`](../gui_and_tests/README.md) |
| `configs/` | 1 (+1 untracked) | `configs/simulation_config.json` | [`configs.md`](configs.md) |
| `data/`, `lookup_tables/`, `assets/` | 45 | `BV_x_z.csv`, `TRANSIENT.csv`, `*.npz` | [`data.md`](data.md) |
| Root `*.py`, `*.sh`, `*.ipynb`, `notebooks/` | 8 | `run_pipeline.sh`, `export_to_gdrive.py` | [`top_level_scripts.md`](top_level_scripts.md) |
| `requirements.txt` | 1 | `pip install -r requirements.txt` | [`requirements.md`](requirements.md) |
| `misc/` | 39 | *(none — legacy/archive)* | [`misc.md`](misc.md) |
| Research mathematical formulation | — | `docs/latex/main.tex` | [`docs/latex/`](../latex/) |

---

## 3. Generated, Scratch & Gitignored Paths (Ignore During Code Changes)

The working directory contains several generated dataset outputs and scratch folders. Some match [`.gitignore`](../../.gitignore) rules while others are untracked local test directories:

| Path Pattern | In `.gitignore`? | Origin / Contents |
|---|---|---|
| `venv/` | Yes | Local Python 3.12.3 virtual environment (`venv/lib/python3.12`; use `./venv/bin/python -m pip` as `venv/bin/pip` has a stale shebang) |
| `dataset_output/`, `dataset_output_ml/` | Yes | Default outputs of `run_pipeline.sh` and `run_kaggle.sh` |
| `data/full_dataset_run_50/`, `data/full_dataset_run_1000_new/`, `data/validation_run_cfg/` | Yes (`data/*_run*/`, `data/*_dataset*/`) | Sample generated runs kept locally under `data/` |
| `data/fsm_test/` | Tracked (4 files) / mixed | Small 2-scenario FSM test output |
| `data_generation/event_showcase/` | Yes | Showcase trajectories/plots from `data_generation/analysis/showcase.py` |
| `test_*/`, `test_out/`, `test_eval_output/` | Yes | Temporary/scratch test output patterns (tests use `pytest` `tmp_path` or `tempfile.TemporaryDirectory()`) |
| `lookup_tables/*.html` (except `geo_kc_calibration_result.html`) | Tracked (33 HTMLs) | Offline Plotly 3D/contour visualizations — never loaded at runtime |
| `__pycache__/`, `.pytest_cache/` | Yes | Python bytecode & Numba `@njit(cache=True)` `.nbc`/`.nbi` caches |

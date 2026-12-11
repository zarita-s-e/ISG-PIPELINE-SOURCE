---
id: REF-REPO-LAYOUT
title: "Repository Layout & File Inventory"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Repository Layout"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "validate_repo.py"
  - "pyproject.toml"
---

# Repository Layout & File Inventory

This document maps every directory and top-level file in the **PipeTwin-450** Pipeline Digital Twin repository (`PipeTwin-450`), distinguishing tracked source code and reference assets from generated datasets and scratch artifacts.

---

## 1. Directory Tree Overview

```text
PipeTwin-450/
├── .obsidian/                      # Obsidian Markdown-link vault config (app.json: useMarkdownLinks=true, relative)
├── README.md                       # Project overview, quantitative scorecard, installation & quickstarts
├── AGENTS.md                       # Orientation, conventions & gotchas for coding agents
├── CHANGELOG.md                    # Release milestone history
├── LICENSE                         # MIT license
├── pyproject.toml                  # Package metadata, dependencies & optional extras ([studio], [colab], [dev])
├── requirements.txt                # Core runtime Python dependencies (pure PyArrow Parquet I/O)
├── pytest.ini                      # Pytest discovery config (`tests` + `data_generation/tests`)
├── validate_repo.py                # Non-intrusive CLI validation & isolated E2E smoke-test suite
│
├── engine/                         # 1-D transient/steady-state gas pipeline physics core (16 .py files)
│   ├── __init__.py                 # Public package exports
│   ├── data_structures.py          # PipelineConfig, FluidConfig, BoundaryConditions, SimulationConfig, DataFilesConfig
│   ├── properties.py               # Numba 2-D bilinear PVT lookup, PCHIP temperature profile, elevation loader
│   ├── friction.py                 # Numba Haaland turbulent + laminar Darcy friction factor
│   ├── boundary_conditions.py      # Piecewise-linear ramp schedule -> callable f(t)
│   ├── thermal_model.py            # Saharan Two-Scale buried-pipeline thermal model
│   ├── steady_state.py             # Spatial marching + Brent root-finding steady-state solver
│   ├── transient_kernels.py        # Half-cell FVM mass & momentum PDE RHS Numba kernels
│   ├── simulation.py               # BDF/Radau/RK45 time integration, trip events, linepack, top-level orchestrator
│   ├── PVT_lookup.py               # Pure-fluid CoolProp PropsSI NPZ table builder
│   ├── PVT_lookup_multicomponent.py# Multi-component CoolProp HEOS parallel NPZ table builder
│   ├── pvt_helpers.py              # Auxiliary RegularGridInterpolator wrapper for density
│   ├── geo_kc_calibration.py       # OLS linepack capacitance (k_c) & meter drift calibration
│   ├── plotting.py                 # Matplotlib/Seaborn engineering plots & Hovmöller heatmaps
│   ├── summary.py                  # Console & text run summaries
│   └── utils.py                    # Statistical, composition normalization & JSON helper utilities
│
├── data_generation/                # Phase-1 Physics Pool (v4.1) & Phase-2 Disposable ML Projections
│   ├── __init__.py
│   ├── __main__.py                 # Enables `python -m data_generation`
│   ├── cli.py                      # Subcommands: generate, prepare-ml, audit, coverage, validate
│   ├── config.py                   # Modular YAML (`includes:`) + simulation_config.json loader
│   ├── runner.py, sampling.py, events.py, ood_generators.py, quadrature.py, pool_io.py, lineage.py
│   ├── modal.py, observation.py, prepare_ml.py, baselines.py, qa_audit.py
│   ├── scenario_configurator.py    # Interactive Streamlit YAML + JSON configuration editor
│   ├── configs/                    # Modular YAML configs (simulation, ml_prep, envelope, events, validation, windows)
│   ├── simulation/                 # Modular simulation helpers (distributions, history, events, scenario, runner, validation, parallel, serialization, manifest)
│   ├── ml_prep/                    # Window slicing, derived labels & coverage utilities
│   ├── analysis/                   # Post-hoc QA & reporting: dashboard, generate_report, qa_analysis, showcase
│   └── tests/                      # Unit & integration pytest modules for data_generation
│
├── eda_studio/                     # Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena
│   ├── app.py, cli.py, io_layer.py, diagnostics.py, plots.py, config_schema.py, runner_bridge.py
│   └── pages_impl/                 # Multi-page Streamlit views
│
├── kaggle/                         # pipetwin_train v2.4.0 package, dataset manifests & 10 GPU T4 x2 kernels
│   ├── README.md                   # Kaggle orchestration, secrets & 10-kernel queue runbook
│   ├── datasets/                   # Private dataset manifests (prod8k_scada_metadata.json, prod8k_clean_metadata.json)
│   ├── lib/                        # Kaggle code dataset (`dataset-metadata.json`, `README.txt`)
│   │   └── pipetwin_train/         # data_loader, physics, models, engine, hpo_runner, mhe_eval, persistence, telemetry, benchmark_viz, calibration_bench/, configs/
│   └── kernels/                    # 10 queueable GPU T4 x2 kernels (`hpo_{pi_gru,pi_lstm,fno_film,transformer}`, `train_{pi_gru,pi_lstm,fno_film,transformer}`, `bench_calibration_pi_gru`, `bench_final_multi_arch`)
│
├── benchmarks/                     # Solver V&V, CPU/GPU vectorization, SCADA accuracy & V&V report JSON
│   ├── common.py, cpu_profiling.py, cpu_solvers.py, gpu_solvers.py
│   ├── run_benchmarks.py, run_sim_config_perf.py, scada_accuracy.py, scada_plots.py
│   └── engine_vv_report.json       # Verified engine/SCADA/thermal V&V metrics
│
├── scripts/                        # Production 8k ops, Kaggle automation, calibration/final/engine V&V runners & release verifier
│   ├── prod8k_ops.py               # Production 8k scaling views, locked PVT locator & dist_kaggle/ dataset bundler
│   ├── run_prod_8k_local.sh        # 7-stage local production 8k Physics Pool runner
│   ├── push_kaggle_assets.sh       # Idempotent uploader for dist_kaggle/, pipetwin-train-lib & 10 kernels
│   ├── pull_kaggle_results.sh      # Kernel output downloader & predictions_eval.parquet schema verifier
│   ├── run_calibration_bench.py    # Local CLI wrapper for online calibration benchmark & D-1..D-5 diagnostics
│   ├── run_final_benchmark_suite.py# Local CLI wrapper for 4-architecture final benchmark & LaTeX/figure export
│   ├── run_engine_benchmarks.py    # Engine & SCADA V&V benchmark runner -> benchmarks/engine_vv_report.json
│   └── verify_release.py           # Strict 4-gate release verifier (Gates R-1..R-4)
│
├── configs/                        # simulation_config.json + v4.1 YAML configs (dg_v4_1_*.yaml, prepare_v4_1_*.yaml)
├── data/                           # Canonical elevation_profile.csv, scada_transient_317h.csv, temperature_shape_model.pkl
├── lookup_tables/                  # Shipped 50x50 CoolProp GERG-2008/HEOS mixture .npz table
├── notebooks/                      # Companion solver/surrogate benchmark notebook (`colab_gpu_train_benchmark_v4_1.ipynb`)
├── tests/                          # Root pytest suite (engine, benchmarks, data_generation, eda_studio, kaggle/ [6 modules, 30 tests], notebooks, prod8k, release gates)
├── archive/                        # Provenance-tracked archive (`archive/README.md`)
│   ├── legacy_notebooks/           # Superseded v4.1 Colab HPO notebook (`colab_gpu_train_hpo_v4_1.ipynb`)
│   ├── legacy_scripts/             # Sanitized pre-v4 runner scripts & exploratory notebooks
│   ├── reports_legacy/             # Superseded Colab guide & raw v2.4.0 calibration implementation logs
│   └── specs_superseded/           # Superseded `SPEC-COLAB-TRAIN-HPO-V1.0`
├── specs/                          # Active v4.1 / v2.4.0 engineering specifications (`specs/README.md`)
└── docs/                           # Obsidian MOCs (`00_MOC_PipeTwin_450.md`..`02_MOC_Codebase_Index.md`), guides, v2.3/v2.4 reports, literature review, BibTeX (`references.bib`), module docs & LaTeX monograph (`docs/latex/`)
```

---

## 2. Subsystem Ownership & Documentation Cross-Reference

| Path | Primary Entry Points | Reference Documentation |
|---|---|---|
| `engine/` | `engine.run_pipeline_simulation`, `engine.steady_state.solve_steady_state` | [`docs/engine/README.md`](../engine/README.md) |
| `data_generation/` (Phase 1 & CLI) | `python -m data_generation generate`, `audit` | [`docs/data_generation/README.md`](../data_generation/README.md) |
| `data_generation/{ml_prep,analysis}/` | `python -m data_generation prepare-ml` | [`docs/ml_and_analysis/README.md`](../ml_and_analysis/README.md) |
| `eda_studio/` | `python -m eda_studio` / `pipepool-studio` | [`docs/eda_studio_guide.md`](../eda_studio_guide.md) |
| `kaggle/` | `kaggle/lib/pipetwin_train/` (`v2.4.0`), 10 `kaggle/kernels/*` | [`kaggle/README.md`](../../kaggle/README.md), [`docs/kaggle_training_guide.md`](../kaggle_training_guide.md) |
| `benchmarks/`, `scripts/run_engine_benchmarks.py` | `python -m benchmarks.run_benchmarks`, `python scripts/run_engine_benchmarks.py` | [`docs/benchmarks/README.md`](../benchmarks/README.md) |
| `tests/` | `MPLBACKEND=Agg ./venv/bin/python -m pytest` | [`docs/testing/README.md`](../testing/README.md) |
| `configs/` | `configs/simulation_config.json`, `configs/{dg,prepare}_v4_1_*.yaml` | [`configs.md`](configs.md) |
| `data/`, `lookup_tables/` | `elevation_profile.csv`, `scada_transient_317h.csv`, `*.npz` | [`data.md`](data.md) |
| `validate_repo.py`, `pytest.ini`, `scripts/` | `./venv/bin/python validate_repo.py`, `./venv/bin/python scripts/verify_release.py --strict` | [`top_level_scripts.md`](top_level_scripts.md) |
| `requirements.txt`, `pyproject.toml` | `pip install -r requirements.txt` / `pip install -e ".[studio]"` | [`requirements.md`](requirements.md) |
| `archive/` | Provenance manifest & archived v3.x/Colab artifacts | [`archive/README.md`](../../archive/README.md), [`misc.md`](misc.md) |
| Research mathematical formulation | `docs/latex/main.tex` | [`docs/latex/`](../latex/) |

---

## 3. Generated, Scratch & Gitignored Paths (Ignore During Code Changes)

Generated dataset outputs, caches, and scratch folders are listed in [`.gitignore`](../../.gitignore):

| Path Pattern | In `.gitignore`? | Origin / Contents |
|---|---|---|
| `venv/` | Yes | Local Python 3.12 virtual environment (`./venv/bin/python`) |
| `data/physics_pool*/`, `data/projections*/` | Yes | Generated Phase-1 Physics Pools & Phase-2 ML projections (plus `eval_runs/`) |
| `dist_kaggle/` | Yes | Private Kaggle Dataset bundles (`prod8k_scada/`, `prod8k_clean/`) staged by `scripts/prod8k_ops.py export-kaggle-dataset` |
| `dist_colab/` | Yes | Legacy/optional Colab bundle output directory |
| `dataset_output/`, `dataset_output_ml/` | Yes | Default outputs of archived Phase 1 / Phase 2 shell runners |
| `data/full_dataset_run_*/`, `data/validation_run_cfg/`, `data/fsm_test/` | Yes | Local/legacy generated runs under `data/` |
| `data_generation/event_showcase/` | Yes | Showcase trajectories/plots from `data_generation/analysis/showcase.py` |
| `benchmark_results/`, `colab_benchmark_results.zip`, `kaggle_zips/` | Yes | Local/Colab solver benchmark and legacy zip outputs |
| `test_*/`, `test_out/`, `test_eval_output/` | Yes | Temporary/scratch test outputs (automated tests write exclusively to `tmp_path` or `tempfile.TemporaryDirectory()`) |
| `lookup_tables/*.html` | Yes | Offline Plotly 3D/contour visualizations and calibration HTML reports — never tracked in release tree |
| `archive/private_scada/` | Yes | Raw pre-anonymization SCADA files excluded from git tracking |
| `__pycache__/`, `.pytest_cache/` | Yes | Python bytecode & Numba `@njit(cache=True)` `.nbc`/`.nbi` caches |

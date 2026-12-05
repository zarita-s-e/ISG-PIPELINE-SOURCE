# Documentation Index (`docs/INDEX.md`)

Authoritative, code-verified documentation for **PipeTwin-450** (1-D Compressible Natural Gas Transmission Pipeline Digital Twin, Physics Pool & MHE Framework in the Algerian Sahara).  
Author & Maintainer: **Phd. PE. S. E. ZARITA**

- **New to the repo?** Start with root [`README.md`](../README.md) (overview, benchmarks & quickstart) and [`AGENTS.md`](../AGENTS.md) (system map, unit conventions & invariants).
- **Engineering Specifications:** Active `v4.1` design & verification specs live in [`specs/README.md`](../specs/README.md).

---

## 1. Publishable v4.1 User & Engineering Guides

- [`architecture.md`](architecture.md) — System architecture, governing 1-D compressible PDEs, half-cell finite-volume stencil, GERG-2008 PVT lookup, and Saharan Two-Scale thermal closure
- [`data_generation_guide.md`](data_generation_guide.md) — Decoupled Phase-1 Physics Pool (`Sobol-2^m` + OOD packs), Phase-2 38-mode DST-I projections (`modal_scada` / `modal_clean`), and 8k dyadic local runner
- [`benchmarks_and_assurance.md`](benchmarks_and_assurance.md) — Consolidated 5-gate Engine V&V + 12-gate `ISO/IEC 5259-2:2024` / `DNV-RP-A204 / 0497 / 0513 / 0665` scorecard with high-DPI figures ([`figures/`](figures/))
- [`eda_studio_guide.md`](eda_studio_guide.md) — Local Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena workbench (`pipepool-studio`)
- [`kaggle_training_guide.md`](kaggle_training_guide.md) — **Active (`SPEC-KAGGLE-TRAIN-V1.0`):** Modular Kaggle `GPU T4 x2` surrogate training (`pipetwin-train-lib`), 8 queueable HPO/DDP kernels, dual-layer persistence, webhook telemetry, L-BFGS MHE, and Two-Layer CUSUM
- [`colab_training_guide.md`](colab_training_guide.md) — *Superseded by `kaggle_training_guide.md`:* Legacy self-contained Google Colab GPU surrogate training & Optuna HPO notebook reference

### Detailed Campaign Benchmark & Execution Reports
- [`dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md) — Pilot-128 quantitative benchmarks, 1-core vs. 8-worker SMT probe, 16-scenario MHE Gramian table, and sanitized execution logs
- [`prod_8k_generation_report.md`](prod_8k_generation_report.md) — Production 8k (`8,191/8,192` + `240` OOD) dyadic generation, dual `modal_scada` / `modal_clean` projections, and Colab handoff telemetry

---

## 2. Repository, Configs, Data & Runners (`docs/repository/`)

- [`repository/README.md`](repository/README.md) — Section overview
- [`repository/layout.md`](repository/layout.md) — Annotated directory tree, subsystem ownership map, and generated/gitignored folder inventory
- [`repository/configs.md`](repository/configs.md) — Keys in `configs/simulation_config.json`, `configs/*_v4_1_*.yaml`, readers/writers, and legacy `data_generation/configs/*.yaml`
- [`repository/data.md`](repository/data.md) — Elevation survey (`data/elevation_profile.csv`), anonymized 371 h SCADA benchmark (`data/scada_transient_317h.csv`), `data/temperature_shape_model.pkl`, and `50×50` GERG-2008 `.npz` lookup table
- [`repository/top_level_scripts.md`](repository/top_level_scripts.md) — `validate_repo.py`, `pytest.ini`, v4.1 operational scripts (`scripts/`), active Colab notebooks, and archived legacy scripts
- [`repository/requirements.md`](repository/requirements.md) — Core PyArrow/SciPy/PyTorch/Numba/CoolProp dependencies, optional extras (`[studio]`, `[colab]`, `[dev]`), and binary compatibility notes
- [`repository/misc.md`](repository/misc.md) — Historical archive notes for pre-refactor v3.x prototypes moved to `archive/legacy_scripts/`

---

## 3. Physics Engine Reference (`docs/engine/`)

- [`engine/README.md`](engine/README.md) — Physics engine architecture & data flow overview
- [`engine/package_init.md`](engine/package_init.md) — `engine/__init__.py`: export order and import-time behavior
- [`engine/data_structures.md`](engine/data_structures.md) — `engine/data_structures.py`: configuration dataclasses (`PipelineConfig`, `FluidConfig`, `OperatingConditions`, `SimulationConfig`, `DataFilesConfig`)
- [`engine/simulation.md`](engine/simulation.md) — `engine/simulation.py`: top-level orchestration, `BDF`/`Radau`/`RK45` integration, trip events, and linepack postprocessing
- [`engine/transient_kernels.md`](engine/transient_kernels.md) — `engine/transient_kernels.py`: Numba `@njit` staggered half-cell mass & momentum PDE kernels
- [`engine/steady_state.md`](engine/steady_state.md) — `engine/steady_state.py`: spatial pressure marching & Brent root-finding steady-state initialization
- [`engine/properties.md`](engine/properties.md) — `engine/properties.py`: 2-D Numba bilinear PVT interpolation, PCHIP Saharan axial temperature profile, and elevation interpolation
- [`engine/friction.md`](engine/friction.md) — `engine/friction.py`: Numba Haaland turbulent & laminar Darcy–Weisbach friction kernels
- [`engine/boundary_conditions.md`](engine/boundary_conditions.md) — `engine/boundary_conditions.py`: piecewise-linear ramp schedule interpolation
- [`engine/pvt.md`](engine/pvt.md) — `engine/PVT_lookup.py`, `PVT_lookup_multicomponent.py`, and `pvt_helpers.py`: CoolProp HEOS grid generation & lookup helpers
- [`engine/geo_calibration.md`](engine/geo_calibration.md) — `engine/geo_kc_calibration.py`: OLS linepack capacitance ($k_c$) & inlet-policy meter drift calibration
- [`engine/plotting.md`](engine/plotting.md) — `engine/plotting.py`: static profiles, time series, and space-time heatmaps
- [`engine/summary.md`](engine/summary.md) — `engine/summary.py`: `print_summary_statistics` results formatting & unit conversions
- [`engine/utils.md`](engine/utils.md) — `engine/utils.py`: `NumpyEncoder`, `normalize_composition`, `r_squared`, and `rmse`

---

## 4. Synthetic Data Generation Reference (`docs/data_generation/`)

- [`data_generation/README.md`](data_generation/README.md) — Phase-1 synthetic scenario generation architecture & workflow
- [`data_generation/cli.md`](data_generation/cli.md) — `data_generation/cli.py` & `__main__.py`: v4.1 (`generate`, `prepare-ml`, `audit`) and legacy subcommands
- [`data_generation/config.md`](data_generation/config.md) — `data_generation/config.py` & modular YAML config loading
- [`data_generation/scenario.md`](data_generation/scenario.md) — `data_generation/simulation/scenario.py`: scenario specification & assembly
- [`data_generation/distributions.md`](data_generation/distributions.md) — `data_generation/simulation/distributions.py`: operating-point & parameter-sweep sampling
- [`data_generation/history.md`](data_generation/history.md) — `data_generation/simulation/history.py`: pre-event history trajectory patterns
- [`data_generation/events.md`](data_generation/events.md) — `data_generation/simulation/events.py`: disturbance event families & boundary schedules
- [`data_generation/runner.md`](data_generation/runner.md) — `data_generation/simulation/runner.py`: single-scenario engine execution & trajectory extraction
- [`data_generation/parallel.md`](data_generation/parallel.md) — `data_generation/simulation/parallel.py`: multiprocessing worker pool orchestration
- [`data_generation/validation.md`](data_generation/validation.md) — `data_generation/simulation/validation.py`: physics, bounds, continuity, and stability QA checks
- [`data_generation/serialization.md`](data_generation/serialization.md) — `data_generation/simulation/serialization.py`: trajectory & full-state Parquet serialization
- [`data_generation/manifest.md`](data_generation/manifest.md) — `data_generation/simulation/manifest.py`: `manifest.parquet` record schema & atomic updates
- [`data_generation/scenario_configurator.md`](data_generation/scenario_configurator.md) — `data_generation/scenario_configurator.py`: legacy Streamlit interactive configuration editor
- [`data_generation/tests.md`](data_generation/tests.md) — `data_generation/tests/` & `tests/data_generation/`: unit, acceptance & integration test references

---

## 5. ML Windowing & Dataset Analysis Reference (`docs/ml_and_analysis/`)

- [`ml_and_analysis/README.md`](ml_and_analysis/README.md) — ML dataset preparation & QA analysis overview
- [`ml_and_analysis/ml_prep.md`](ml_and_analysis/ml_prep.md) — `data_generation/ml_prep/ml_prep.py`: legacy Phase-2 orchestrator & split assignment
- [`ml_and_analysis/windows.md`](ml_and_analysis/windows.md) — `data_generation/ml_prep/windows.py`: resampling & sliding lookback/forecast window extraction
- [`ml_and_analysis/derived_labels.md`](ml_and_analysis/derived_labels.md) — `data_generation/ml_prep/derived_labels.py`: `critical_pressure_time_s` & `linepack_recovery_time_s` targets
- [`ml_and_analysis/coverage.md`](ml_and_analysis/coverage.md) — `data_generation/ml_prep/coverage.py`: scenario & operating-space coverage reporting
- [`ml_and_analysis/qa_analysis.md`](ml_and_analysis/qa_analysis.md) — `data_generation/analysis/qa_analysis.py`: dataset health checks
- [`ml_and_analysis/generate_report.md`](ml_and_analysis/generate_report.md) — `data_generation/analysis/generate_report.py`: statistical summary text & PNG figure generator
- [`ml_and_analysis/showcase.md`](ml_and_analysis/showcase.md) — `data_generation/analysis/showcase.py`: per-family scenario generation & plot showcase runner
- [`ml_and_analysis/dashboard.md`](ml_and_analysis/dashboard.md) — `data_generation/analysis/dashboard.py`: legacy Streamlit dataset dashboard (superseded for v4.1 pools by `eda_studio/`)
- [`ml_and_analysis/extract_stats.md`](ml_and_analysis/extract_stats.md) — Archived `extract_stats.py` ML manifest & window statistics helper

---

## 6. Automated Test Suite Reference (`docs/testing/`)

- [`testing/README.md`](testing/README.md) — `tests/` & `data_generation/tests/`: engine core, PVT/calibration, plotting/utils, solver benchmarks, v4.1 acceptance, data generation, EDA studio, Colab notebook, and release-gate test suites

---

## 7. Solver Numerical Cost & CPU/GPU Vectorization (`docs/benchmarks/`)

- [`benchmarks/README.md`](benchmarks/README.md) — Benchmarking subsystem overview (`benchmarks/*`), CLI quickstart (`--mode quick|full|colab`), and headline speedups
- [`benchmarks/solver_cost_and_margins.md`](benchmarks/solver_cost_and_margins.md) — Complexity analysis, acoustic CFL stiffness, 8-stage `engine/` cost anatomy, fused `@njit` CPU & batched `(B, N)` PyTorch/JAX solvers, and gauge-conditioned `float32` precision analysis
- [`benchmarks/colab_setup.md`](benchmarks/colab_setup.md) — Google Colab GPU solver scaling setup (T4, L4, A100) and batch scaling regimes ($B = 1 \dots 2048$)

---

## 8. Research Monograph & Publication-Grade LaTeX Reports (`docs/latex/`)

- [`latex/main.pdf`](latex/main.pdf) & [`latex/main.tex`](latex/main.tex) — Master 15-chapter + 3-appendix LaTeX research & methodology monograph
- [`latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf`](latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf) — Standalone `SPEC-DG-V4.1` Pilot-128 Benchmarks & ISO 5259-2 Audit Report
- [`latex/v4_vv_audit_report/v4_vv_audit_report.pdf`](latex/v4_vv_audit_report/v4_vv_audit_report.pdf) — Standalone Engine v4.0 Verification, Validation & Audit Report

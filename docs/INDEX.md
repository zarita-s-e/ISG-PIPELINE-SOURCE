# Documentation Index (`docs/INDEX.md`)

Authoritative, code-verified documentation for the **KBA–HRM Gas Pipeline Digital Twin**.
Every claim, function signature, config key, and schema in `docs/` is verified directly against the repository source code and data files.

- **New to the repo?** Start with root [`README.md`](../README.md) (install & quickstart) and [`AGENTS.md`](../AGENTS.md) (system map, unit conventions & critical gotchas).
- **Looking for older docs?** Superseded historical unverified docs remain preserved in git history (`7eda617`).

---

## 1. Repository, Configs, Data & Runners (`docs/repository/`)

- [`repository/README.md`](repository/README.md) — Section overview
- [`repository/layout.md`](repository/layout.md) — Annotated directory tree, subsystem ownership map, and generated/gitignored folder inventory
- [`repository/configs.md`](repository/configs.md) — Every key in `configs/simulation_config.json` and `configs/17-9-26.json`, exact diff, readers/writers, GUI schema drift, and connection to `data_generation/configs/*.yaml`
- [`repository/data.md`](repository/data.md) — Static field CSVs (`BV_x_z.csv`, `KBA-HRM - KBA.csv`, `KBA-HRM - HRM.csv`, `TRANSIENT.csv`), `temperature_shape_model.pkl` PCHIP knots, shipped 50×50 CoolProp `.npz` grid, and sample Parquet dataset schemas
- [`repository/top_level_scripts.md`](repository/top_level_scripts.md) — `validate_repo.py`, `pytest.ini`, `extract_stats.py`, `export_to_gdrive.py`, `run_pipeline.sh`, `run_kaggle.sh`, `run_generation_full.sh`, `kaggle_notebook.ipynb`, and `notebooks/*.ipynb`
- [`repository/requirements.md`](repository/requirements.md) — All 30 pinned packages in `requirements.txt`, module import map, unpinned optional dependencies (`streamlit`, `duckdb`, `pydrive2`), and binary compatibility notes
- [`repository/misc.md`](repository/misc.md) — Pre-refactor monoliths (`ISGpipelineModel ORIGINAL.py`, `GUI ORIGINAL.py`), compatibility shims, AST refactor scripts, and `Elevation Survey/` archive

---

## 2. Physics Engine (`docs/engine/`)

- [`engine/README.md`](engine/README.md) — Physics engine architecture & data flow overview
- [`engine/package_init.md`](engine/package_init.md) — `engine/__init__.py`: star-import order, exported symbol surface, and import-time side effects
- [`engine/data_structures.md`](engine/data_structures.md) — `engine/data_structures.py`: configuration dataclasses (`PipelineConfig`, `FluidConfig`, `BoundaryConditions`, `SimulationConfig`, `DataFilesConfig`), computed properties, and JSON/YAML mappings
- [`engine/simulation.md`](engine/simulation.md) — `engine/simulation.py`: top-level orchestration, `solve_ivp` (`RK45`) time integration, pressure-envelope trip events, linepack & mass-conservation postprocessing
- [`engine/transient_kernels.md`](engine/transient_kernels.md) — `engine/transient_kernels.py`: Numba `@njit` mass & momentum PDE spatial discretization kernels, capacitance & RHS closures
- [`engine/steady_state.md`](engine/steady_state.md) — `engine/steady_state.py`: spatial pressure marching & Brent root-finding (`brentq`) steady-state initialization
- [`engine/properties.md`](engine/properties.md) — `engine/properties.py`: 2-D uniform-grid Numba bilinear PVT interpolation, PCHIP axial temperature profile, and elevation profile interpolation
- [`engine/friction.md`](engine/friction.md) — `engine/friction.py`: Numba Haaland turbulent & laminar Darcy-Weisbach friction factor kernels
- [`engine/boundary_conditions.md`](engine/boundary_conditions.md) — `engine/boundary_conditions.py`: piecewise-linear ramp schedule interpolation (`f(t)`)
- [`engine/pvt.md`](engine/pvt.md) — `engine/PVT_lookup.py`, `PVT_lookup_multicomponent.py`, and `pvt_helpers.py`: CoolProp `PropsSI` / `AbstractState("HEOS")` grid generation & interpolation
- [`engine/geo_calibration.md`](engine/geo_calibration.md) — `engine/geo_kc_calibration.py`: OLS linepack capacitance ($k_c$) & meter drift calibration against DCS field data
- [`engine/plotting.md`](engine/plotting.md) — `engine/plotting.py`: Matplotlib/Seaborn static profiles, time series, Hovmöller heatmaps, and interactive time markers
- [`engine/summary.md`](engine/summary.md) — `engine/summary.py`: `print_summary_statistics` results formatting & unit conversions
- [`engine/utils.md`](engine/utils.md) — `engine/utils.py`: `NumpyEncoder`, `normalize_composition`, `r_squared`, `rmse`, and logo encoding

---

## 3. Synthetic Data Generation — Phase 1 (`docs/data_generation/`)

- [`data_generation/README.md`](data_generation/README.md) — Phase 1 synthetic scenario generation architecture & workflow
- [`data_generation/cli.md`](data_generation/cli.md) — `data_generation/cli.py` & `__main__.py`: `generate`, `prepare-ml`, `coverage`, and `validate` subcommands
- [`data_generation/config.md`](data_generation/config.md) — `data_generation/config.py` & `configs/*.yaml`: modular YAML `includes:` loader, dataclasses, and `simulation_config.json` integration
- [`data_generation/scenario.md`](data_generation/scenario.md) — `data_generation/simulation/scenario.py`: scenario specification & assembly
- [`data_generation/distributions.md`](data_generation/distributions.md) — `data_generation/simulation/distributions.py`: operating-point & parameter-sweep sampling
- [`data_generation/history.md`](data_generation/history.md) — `data_generation/simulation/history.py`: pre-event history trajectory patterns
- [`data_generation/events.md`](data_generation/events.md) — `data_generation/simulation/events.py`: disturbance event families & boundary schedules
- [`data_generation/runner.md`](data_generation/runner.md) — `data_generation/simulation/runner.py`: single-scenario engine execution & trajectory extraction
- [`data_generation/parallel.md`](data_generation/parallel.md) — `data_generation/simulation/parallel.py`: multiprocessing worker pool orchestration
- [`data_generation/validation.md`](data_generation/validation.md) — `data_generation/simulation/validation.py`: physics, bounds, continuity, and ringing QA checks
- [`data_generation/serialization.md`](data_generation/serialization.md) — `data_generation/simulation/serialization.py`: trajectory & full-state Parquet serialization
- [`data_generation/manifest.md`](data_generation/manifest.md) — `data_generation/simulation/manifest.py`: `manifest.parquet` record schema & atomic updates
- [`data_generation/scenario_configurator.md`](data_generation/scenario_configurator.md) — `data_generation/scenario_configurator.py`: Streamlit interactive configuration editor
- [`data_generation/tests.md`](data_generation/tests.md) — `data_generation/tests/`: unit & integration test suite reference

---

## 4. ML Windowing & Dataset Analysis — Phase 2 (`docs/ml_and_analysis/`)

- [`ml_and_analysis/README.md`](ml_and_analysis/README.md) — Phase 2 ML dataset preparation & QA analysis overview
- [`ml_and_analysis/ml_prep.md`](ml_and_analysis/ml_prep.md) — `data_generation/ml_prep/ml_prep.py`: end-to-end Phase 2 orchestrator, split assignment, and normalization statistics
- [`ml_and_analysis/windows.md`](ml_and_analysis/windows.md) — `data_generation/ml_prep/windows.py`: resampling, sliding lookback/forecast window extraction, and window classification
- [`ml_and_analysis/derived_labels.md`](ml_and_analysis/derived_labels.md) — `data_generation/ml_prep/derived_labels.py`: `critical_pressure_time_s` & `linepack_recovery_time_s` target computation
- [`ml_and_analysis/coverage.md`](ml_and_analysis/coverage.md) — `data_generation/ml_prep/coverage.py`: scenario & operating-space coverage reporting
- [`ml_and_analysis/qa_analysis.md`](ml_and_analysis/qa_analysis.md) — `data_generation/analysis/qa_analysis.py`: automated dataset health checks & `qa_report.json` generation
- [`ml_and_analysis/generate_report.md`](ml_and_analysis/generate_report.md) — `data_generation/analysis/generate_report.py`: DuckDB/Seaborn statistical summary text & PNG figure generator
- [`ml_and_analysis/showcase.md`](ml_and_analysis/showcase.md) — `data_generation/analysis/showcase.py`: per-family scenario generation & plot showcase runner
- [`ml_and_analysis/dashboard.md`](ml_and_analysis/dashboard.md) — `data_generation/analysis/dashboard.py`: Streamlit + DuckDB interactive dataset exploration dashboard
- [`ml_and_analysis/extract_stats.md`](ml_and_analysis/extract_stats.md) — `extract_stats.py`: standalone ML manifest & window statistics reporter

---

## 5. Desktop GUI & Engine Test Suite (`docs/gui_and_tests/`)

- [`gui_and_tests/README.md`](gui_and_tests/README.md) — Desktop GUI & test suite architecture overview
- [`gui_and_tests/main_window.md`](gui_and_tests/main_window.md) — `GUI.py`, `GUI/main.py`, `GUI/__init__.py`, `GUI/main_window.py`: `PipelineSimulatorGUI`, unit conversions, config import/export, readiness checks, and plot viewers
- [`gui_and_tests/tabs.md`](gui_and_tests/tabs.md) — `GUI/tabs/*.py`: all 8 tab mixins (`pipeline`, `fluid`, `simulation`, `boundary`, `steady_state`, `transient`, `results`, `export`), widget attributes, handlers, and file schemas
- [`gui_and_tests/threads.md`](gui_and_tests/threads.md) — `GUI/threads.py`: background `QThread` workers (`PVTGenerationThread*`, `SimulationThread`, `SteadyStateMatchingThread`, `TransientMatchingThread`)
- [`gui_and_tests/dialogs.md`](gui_and_tests/dialogs.md) — `GUI/dialogs.py`: `CompositionDialog`, `WaitDialog`, and modal helpers
- [`gui_and_tests/tests.md`](gui_and_tests/tests.md) — `tests/`: engine boundary, steady-state matching, transient matching, CPU/GPU solver benchmarks (`test_benchmarks.py`), and headless GUI tests

---

## 6. Solver Numerical Cost, CPU/GPU Vectorization & Colab Benchmarks (`docs/benchmarks/`)

- [`benchmarks/README.md`](benchmarks/README.md) — Benchmarking subsystem overview (`benchmarks/*` & [`colab_solver_benchmark.ipynb`](../colab_solver_benchmark.ipynb)), Mermaid data-flow architecture, CLI quickstart (`--mode quick|full|colab`), and headline speedups
- [`benchmarks/solver_cost_and_margins.md`](benchmarks/solver_cost_and_margins.md) — Theoretical $O(B \cdot N \cdot N_{\text{stages}} \cdot N_{\text{steps}})$ complexity, acoustic CFL stiffness, 8-stage baseline `engine/` cost anatomy, fused `@njit` & batched `(B, N)` PyTorch/JAX solver reference (`file:line`), measured 8-core benchmark tables, and gauge-conditioned `float32` (`P - 6.5 MPa`) numerical precision analysis
- [`benchmarks/colab_setup.md`](benchmarks/colab_setup.md) — Step-by-step Google Colab GPU guide (T4, L4, A100), non-destructive CUDA `torch`/`jax` dependency setup, GPU batch scaling regimes ($B = 1 \dots 2048$), and `colab_benchmark_results.zip` export

---

## 7. Research & Mathematical Formulation (`docs/latex/`)

- [`latex/main.pdf`](latex/main.pdf), [`latex/main.tex`](latex/main.tex) & [`latex/references.bib`](latex/references.bib) — Compiled PDF & master LaTeX research monograph (16 chapters `latex/chapters/ch01_introduction.tex`..`ch16_solver_benchmarks.tex` + 3 appendices `latex/appendices/appA_nomenclature.tex`..`appC_configuration.tex`) covering governing equations, CoolProp HEOS PVT tabulation, Haaland friction, PCHIP thermal & elevation geometry, staggered-grid RK45 numerics, boundary conditions, $k_c$/drift calibration, synthetic scenario generation, QA validation, ML windowing, GUI architecture, testing, known limitations, and CPU/GPU solver benchmarking & gauge-conditioned FP32 vectorization.

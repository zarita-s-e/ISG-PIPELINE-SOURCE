# Engine & GUI Test Suite (`tests/`)

Verified against `tests/` (10 files: 9 Python test modules + 1 CSV fixture) and executed with `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg ./venv/bin/python -m pytest tests -v` on 2026-11-30 (**58 passed, 2 skipped** locally; `torch`/`jax` GPU parity tests run automatically on Google Colab).

---

## 1. Overview & How to Run

The repository configures unified pytest discovery via [`pytest.ini`](../../pytest.ini) (`testpaths = tests data_generation/tests`, `addopts = -p no:cacheprovider`) across two complementary test directories:

- **`tests/`** (documented here — **9 modules, 60 test cases: 58 passed + 2 Colab-GPU `skipif`**):
  - Core physics engine (`data_structures`, `properties`, `friction`, `boundary_conditions`, `steady_state`, `transient_kernels`, `simulation`): [`test_engine_core.py`](../../tests/test_engine_core.py), [`test_boundary_logic.py`](../../tests/test_boundary_logic.py)
  - CoolProp PVT table generation, helpers, and empirical $k_c$/drift calibration: [`test_engine_pvt_and_cal.py`](../../tests/test_engine_pvt_and_cal.py), [`test_transient_matching.py`](../../tests/test_transient_matching.py)
  - Engine utilities, console summary, and headless Matplotlib plotting: [`test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py)
  - Headless PyQt6 `PipelineSimulatorGUI` 8-tab construction, SI unit conversions, JSON export/import roundtrip, `CompositionDialog`, and `GUI/threads.py` helpers: [`test_gui_headless.py`](../../tests/test_gui_headless.py), [`test_gui_manual.py`](../../tests/test_gui_manual.py), [`test_steady_state_matching.py`](../../tests/test_steady_state_matching.py)
  - CPU & batched `(B, N)` GPU solver benchmarks, `float32` gauge-state conditioning, `--mode quick` CLI smoke run, and `colab_solver_benchmark.ipynb` AST/import validation: [`test_benchmarks.py`](../../tests/test_benchmarks.py) (see [`../benchmarks/README.md`](../benchmarks/README.md))
- **`data_generation/tests/`**: Phase-1 synthetic scenario generation and Phase-2 ML windowing, normalization, coverage, QA analysis, and `extract_stats.py` tests (including [`test_ml_and_analysis.py`](../../data_generation/tests/test_ml_and_analysis.py); see [`../data_generation/README.md`](../data_generation/README.md) and [`../ml_and_analysis/README.md`](../ml_and_analysis/README.md)).

### Commands (Run from Repository Root)

```bash
# Run the entire repository test suite (tests/ + data_generation/tests/) headlessly
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg ./venv/bin/python -m pytest -v

# Run only the engine + GUI test suite (48 tests in ~21.7 s)
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg ./venv/bin/python -m pytest tests -v

# Run headless GUI + Phase-2 ML/QA tests specifically (14 tests in ~13.1 s)
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg ./venv/bin/python -m pytest \
  tests/test_gui_headless.py data_generation/tests/test_ml_and_analysis.py -v
```

> [!WARNING]
> **Legacy doc warning:** Archived `docs_legacy/tests/README_TESTS.md` refers to monolithic `ISGpipelineModel.py` and `GUI.py` prior to package modularization into `engine/` and `GUI/`. Do not rely on `docs_legacy/tests/README_TESTS.md`.

---

## 2. Module Summary Table (`tests/`)

| Module | Tests | Subsystems Covered |
|---|---|---|
| [`test_engine_core.py`](../../tests/test_engine_core.py) | `20` | `data_structures.py`, `properties.py`, `friction.py`, `boundary_conditions.py`, `steady_state.py`, `transient_kernels.py`, `simulation.py` (incl. 3 parametrized `drift_info` policies + min-pressure trip event) |
| [`test_benchmarks.py`](../../tests/test_benchmarks.py) | `12` (`10` pass + `2` Colab GPU `skipif`) | `benchmarks/common.py` (`BenchmarkCase`, `build_benchmark_batch`), `cpu_profiling.py` (`profile_baseline_engine`), `cpu_solvers.py` (`solve_scipy`, `fused_pvt_lookup_1d`, `solve_numba_rk4`/`rk45` & `prange`), `gpu_solvers.py` (`NumpyBatchedSolver`, `float32` gauge conditioning, `TorchBatchedSolver`, `JaxBatchedSolver`), `run_benchmarks.py --mode quick --plot`, and `colab_solver_benchmark.ipynb` AST/import checks |
| [`test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py) | `8` | `utils.py` (`r_squared`, `rmse`, `normalize_composition`, `NumpyEncoder`, `encode_logo_to_base64`), `summary.py`, and all 15 plot functions in `plotting.py` (`Agg` backend, `plt.close('all')` hygiene) |
| [`test_engine_pvt_and_cal.py`](../../tests/test_engine_pvt_and_cal.py) | `7` | `pvt_helpers.py`, `PVT_lookup.py` (3×3 Methane NPZ), `PVT_lookup_multicomponent.py` (HEOS mixture, EDT `NaN` infill), `geo_kc_calibration.py` (`fit_calibrated_model` + `TRANSIENT.csv` GUI wrapper in `tmp_path`) |
| [`test_gui_headless.py`](../../tests/test_gui_headless.py) | `6` | Full `PipelineSimulatorGUI` 8-tab construction (`simulation_config.json` SHA-256 guard), `get_config_dict()` plant-to-SI conversions, JSON export/import roundtrip in `tmp_path`, `CompositionDialog`, `detect_hrm_trips`, and `SimulationThread` ramp/BC helpers |
| [`test_boundary_logic.py`](../../tests/test_boundary_logic.py) | `3` | `create_step_boundary_condition` (scalar & array transitions) and `create_temperature_boundary_condition` |
| [`test_steady_state_matching.py`](../../tests/test_steady_state_matching.py) | `2` | `SteadyStateMatchingTabMixin.run_steady_state_matching` table parsing and `SteadyStateMatchingThread.run()` bounded optimization workflow |
| [`test_gui_manual.py`](../../tests/test_gui_manual.py) | `1` | `BoundaryTabMixin.import_boundary_csv` (using [`test_bc.csv`](../../tests/test_bc.csv)) and `validate_boundary_table` |
| [`test_transient_matching.py`](../../tests/test_transient_matching.py) | `1` | `run_geo_calibration_gui` OLS $k_c$ + drift output contract with mocked density interpolator and Plotly output |

---

## 3. Test Fixture: `tests/test_bc.csv`

4-line, 3-column boundary-condition schedule fixture ([`tests/test_bc.csv`](../../tests/test_bc.csv)) consumed by `tests/test_gui_manual.py:40-50`:

```csv
Datetime,Value,Transition
2026-02-08 10:00:00,1.2,0.1
2026-02-08 12:00:00,0.8,0.2
2026-02-08 14:00:00,1.0,0.15
```

---

## 4. Per-Module Test Reference

### 4.1 `tests/test_engine_core.py` (lines 1–781, 20 tests)

Covers the complete 1-D isothermal/prescribed-$T(x)$ compressible gas solver stack against shipped KBA–HRM assets (`data/BV_x_z.csv` and `lookup_tables/gas_properties_mixture_..._table.npz`) without writing outside `tmp_path`.

| Class & Test Method | Def Line | What Is Verified |
|---|---|---|
| `TestDataStructures.test_pipeline_config_geometry_properties` | `:96` | `area`, `dx`, uniform `dz`, custom `dz_array` override, and `n_nodes == 1` degenerate branch. |
| `TestDataStructures.test_fluid_config_coolprop_properties` | `:120` | `FluidConfig("Methane")` CoolProp `molar_mass` ($\approx 0.01604\,\text{kg/mol}$) and `specific_gas_constant`. |
| `TestDataStructures.test_operating_simulation_datafiles_and_bc_configs` | `:127` | `OperatingConditions`, `SimulationConfig` defaults, `DataFilesConfig`, and `BoundaryConditions` callables. |
| `TestProperties.test_load_elevation_profile_kba_hrm_and_errors` | `:168` | `BV_x_z.csv` (`x: 0 → 450,085 m`, `z: 462 → 751 m`), `dz` sum, `FileNotFoundError`, out-of-range length, and missing-column `ValueError`. |
| `TestProperties.test_temperature_profile_pchip_endpoints_and_shape` | `:220` | PCHIP cooling curve boundary endpoints (`T_in`, `T_out`), monotonicity bounds, non-linear midpoint cooling, and isothermal flat limit. |
| `TestProperties.test_bilinear_interp_2d_uniform_knots_linearity_and_clamping` | `:238` | Numba `bilinear_interp_2d_uniform` exactness on grid knots and interior bilinear polynomials, plus domain clamping on out-of-bounds `(P, T)`. |
| `TestProperties.test_create_property_functions_from_npz_operating_range` | `:276` | Shipped `.npz` `rho_func`, `drho_dp_func`, `visc_func` vector & scalar behavior across `60–75 bar` and `FileNotFoundError` handling. |
| `TestFriction.test_laminar_ultralow_and_turbulent_haaland_kernels` | `:315` | `haaland_friction_factor` and `compute_haaland_vectorized` across $\text{Re} < 10^{-3}$ (`0.0`), laminar ($64/\text{Re}$), turbulent Haaland, and `NaN`. |
| `TestFriction.test_friction_factory_roughness_multiplier_and_vector_shape` | `:334` | `create_friction_factor_function` `roughness_multiplier` monotonicity, flow-reversal symmetry $f(-\dot{m}) = f(\dot{m})$, and constant-$\mu$ fallback. |
| `TestBoundaryConditions.test_step_and_temperature_ramp_interpolation_and_clamping` | `:381` | Linear ramp interpolation (`25%`, `50%`, `75%`) and pre/post clamping in `create_step_boundary_condition` & `create_temperature_boundary_condition`. |
| `TestBoundaryConditions.test_constant_shutoff_and_schedule_aggregator` | `:415` | `create_constant_boundary_condition`, `create_shutoff_boundary_condition`, and `create_boundary_conditions_from_schedule`. |
| `TestSteadyState.test_kba_hrm_bvp_and_fixed_flow_modes` | `:454` | BVP shooting mode (`70.05 → 64.77 barg` $\Rightarrow \dot{m} \approx 113.3\,\text{kg/s}$) and exact agreement with `fixed_mass_flow=True` marching mode. |
| `TestSteadyState.test_spatial_pressure_drop_and_hydrostatic_consistency` | `:522` | Monotonic frictional pressure drop on flat pipe and exact hydrostatic head $\Delta P \approx -\rho g \Delta z$ at zero flow (`compute_pressure_profile_marching`). |
| `TestTransientAndSimulation.test_low_level_kernels_and_jacobian_sparsity` | `:597` | `compute_mass_conservation_derivatives`, `compute_momentum_derivatives`, `compute_line_pack_kernel`, and `build_staggered_jacobian_sparsity`. |
| `TestTransientAndSimulation.test_steady_hold_invariance` | `:635` | `run_pipeline_simulation` under constant unit multipliers preserves steady pressure, mass flow, and linepack. |
| `TestTransientAndSimulation.test_inlet_ramp_response_and_mass_balance` | `:666` | `+30%` inlet flow ramp increases inlet pressure and linepack matching $\int (\dot{m}_{\text{in}} - \dot{m}_{\text{out}})\,dt$; verifies `progress_callback` reaches `100%`. |
| `TestTransientAndSimulation.test_drift_info_modes[inlet\|outlet\|split]` | `:703` | Parametrized verification of all 3 `drift_info` policies (`inlet`, `outlet`, `split`) yielding net flow $-\varepsilon$ and expected inventory change. |
| `TestTransientAndSimulation.test_min_pressure_trip_event_early_termination` | `:745` | `run_transient_simulation` `solve_ivp` terminal event stops integration (`sol.status == 1`) accurately when nodal pressure crosses `min_pressure_Pa`. |

---

### 4.2 `tests/test_engine_pvt_and_cal.py` (lines 1–342, 7 tests)

| Class & Test Method | Def Line | What Is Verified |
|---|---|---|
| `TestPvtHelpers.test_load_density_interpolator_and_compute_density` | `:63` | `load_density_interpolator` & `compute_density(P_bar, T_C)` match engine SI `rho_func` and satisfy $(\partial\rho/\partial P)_T > 0$, $(\partial\rho/\partial T)_P < 0$. |
| `TestPureFluidPVTLookup.test_methane_3x3_table_generation_and_save` | `:93` | `GasPropertyTableGenerator` (`Methane`, $3\times 3$ grid) fills, validates, saves `.npz` strictly in `tmp_path` (no HTML side effects), and builds `RegularGridInterpolator`s. |
| `TestMulticomponentPVTLookup.test_build_heos_mix_string_and_validation` | `:158` | `build_heos_mix_string` empty-dict error, zero-component stripping, and mole-fraction normalization. |
| `TestMulticomponentPVTLookup.test_compute_props_heos_at_70bar_300k` | `:172` | Pointwise CoolProp HEOS evaluation on 11-component ISG gas at `(70 bar, 300 K)` vs shipped `.npz` density. |
| `TestMulticomponentPVTLookup.test_handle_invalid_points_edt_imputation_and_sequential_save` | `:189` | Euclidean Distance Transform (`distance_transform_edt`) nearest-neighbor `NaN` imputation, all-`NaN` `RuntimeError`, and sequential $2\times 2$ mixture `.npz` save in `tmp_path`. |
| `TestGeoKcCalibration.test_fit_calibrated_model_exact_linear_recovery` | `:262` | Exact OLS parameter recovery ($k_c$, $b$, $\varepsilon_{\text{inlet}} = -b/3600$, $R^2 = 1$, $\text{RMSE} = 0$) on synthetic mass-balance data. |
| `TestGeoKcCalibration.test_empirical_calibration_on_transient_csv_without_touching_repo` | `:282` | End-to-end calibration on `data/TRANSIENT.csv` copying the `.npz` to `tmp_path` so `geo_kc_calibration_result.html` is written strictly inside `tmp_path` ($k_c \approx 1.024$, $R^2 > 0.98$). |

---

### 4.3 `tests/test_engine_plotting_and_utils.py` (lines 1–326, 8 tests)

Uses `matplotlib.use("Agg")` and an `autouse` `cleanup_matplotlib_figures` fixture (`:66-71`) calling `plt.close("all")` before and after every test.

| Class & Test Method | Def Line | What Is Verified |
|---|---|---|
| `TestUtils.test_r_squared_and_rmse` | `:124` | `r_squared` (`1.0`, `0.0`, constant-target `ss_tot == 0` guard) and `rmse`. |
| `TestUtils.test_normalize_composition` | `:142` | Sum-to-unity scaling, zero-component removal, and zero-sum `ValueError`. |
| `TestUtils.test_numpy_encoder_json_roundtrip_and_logo_base64` | `:156` | `NumpyEncoder` (`np.int32/64`, `np.float32/64`, 1D/2D `ndarray`, `datetime`) and `encode_logo_to_base64`. |
| `TestSummary.test_print_summary_statistics_stdout` | `:197` | `print_summary_statistics` formatted `stdout` both with and without `simulation_start_datetime`. |
| `TestPlotting.test_plot_steady_state_profiles` | `:227` | Spatial profile plots (`pressure`, `mass_flow`, `temperature`, `density`, `viscosity`, `elevation`) + PNG render to `tmp_path`. |
| `TestPlotting.test_plot_transient_pressure_flow` | `:246` | Time-series, boundary flow/temp, 2D heatmaps, `trip_events` overlays, and interactive marker callbacks (`add_marker`, `remove_last_marker`). |
| `TestPlotting.test_plot_linepack_and_mass_balance` | `:283` | `plot_line_pack` and `plot_mass_conservation` across numeric/datetime axes, missing-key fallbacks, and empty-array guard. |
| `TestPlotting.test_generate_all_plots_saves_to_tmp_path` | `:309` | `generate_all_plots` creates all 13 standard figures with `plt.show` monkeypatched and renders sample PNGs to `tmp_path`. |

---

### 4.4 `tests/test_gui_headless.py` (lines 1–562, 6 tests)

Headless (`QT_QPA_PLATFORM=offscreen`) integration suite exercising the real unmocked `PipelineSimulatorGUI` widget tree, `CompositionDialog`, and `GUI/threads.py` helpers.

- **`QApplication` singleton safety (`:60-66`):** `qapp` is a `@pytest.fixture(scope="module")` calling `QApplication.instance() or QApplication([])` at **execution time** (not import time), avoiding singleton collisions with `tests/test_gui_manual.py:11` during pytest collection.
- **Shared-config immutability guard (`:69-78`):** An `autouse` module fixture records `(st_mtime_ns, sha256)` of `configs/simulation_config.json` before and after the module and fails immediately if touched.
- **Timer cleanup (`:80-92`):** `gui_window` stops `win.status_timer` and closes the window on teardown.

| Test Function | Def Line | What Is Verified |
|---|---|---|
| `test_gui_construction_all_8_tabs_and_default_widgets` | `:100` | Real `PipelineSimulatorGUI()` builds all 8 tabs in order (`Geometry`, `Fluid`, `Simulation`, `Boundary Conditions`, `Steady State Matching`, `Transient Matching`, `Results`, `Export`) and initializes default spinboxes, tables, 14 plot checkboxes, and 9 export checkboxes. |
| `test_get_config_dict_plant_to_si_unit_conversions` | `:153` | `get_config_dict()` converts `barg` $\to \text{Pa}$ abs (`+ 1.01325 bar`), `°C` $\to \text{K}$ (`+ 273.15`), `mm` $\to \text{m}$ (`/ 1000`), datetime span $\to \text{s}$, and transition `hours` $\to \text{s}$ (`* 3600`). |
| `test_export_and_import_configuration_roundtrip` | `:214` | `export_configuration()` writes JSON to `tmp_path / "test_cfg.json"` (never touching `configs/simulation_config.json`), and `import_configuration()` restores geometry, operating conditions, trip threshold, absolute BC schedules, and transition times. |
| `test_composition_dialog_defaults_normalization_and_validation` | `:318` | `CompositionDialog` 21 CoolProp spinboxes, default ISG mixture sum (`0.99969500`, green `#00ff00`), `normalize_composition` unity rescaling, valid `Accepted` save, `> 1.0` rejection (`#ff0000`), and `0.0` empty rejection (`#ffaa00`). |
| `test_detect_hrm_trips_linear_crossing_and_edge_cases` | `:385` | `SimulationThread.detect_hrm_trips` exact linear crossing interpolation (`t = 140.0 s`), transposed `(n_nodes, n_times)` handling, healthy no-trip `[]`, and fallback already-below-threshold detection. |
| `test_simulation_thread_absolute_and_multiplier_bc_ramp_helpers` | `:437` | `SimulationThread.run()` `make_absolute_bc` piecewise-linear splines (scalar ramp, array ramp, overlapping-ramp pop/merge, boundary clamping) and `'multiplier'` schedule wiring. |

---

### 4.5 Existing Boundary & Calibration Tests (`tests/test_boundary_logic.py`, `test_gui_manual.py`, `test_steady_state_matching.py`, `test_transient_matching.py`)

- **[`test_boundary_logic.py`](../../tests/test_boundary_logic.py) (`:5-70`, 3 tests):** `TestBoundaryLogic` testing `create_step_boundary_condition` (`test_step_bc_scalar_transition`, `test_step_bc_array_transition`) and `create_temperature_boundary_condition` (`test_temp_bc_array_transition`).
- **[`test_gui_manual.py`](../../tests/test_gui_manual.py) (`:15-75`, 1 test):** `test_manual()` testing 3-column CSV import (`tests/test_bc.csv`) via `BoundaryTabMixin.import_boundary_csv` and chronological validation via `validate_boundary_table`. *(Note: line `11` calls `app = QApplication([])` at import time; keep new Qt tests using `QApplication.instance() or QApplication([])` inside fixtures rather than top-level `QApplication([])` calls.)*
- **[`test_steady_state_matching.py`](../../tests/test_steady_state_matching.py) (`:13-145`, 2 tests):** `TestSteadyStateMatching` testing incomplete-row skipping in `run_steady_state_matching` (`:17`) and `SteadyStateMatchingThread.run()` (`:70`) with mocked `minimize_scalar` and `solve_steady_state`.
- **[`test_transient_matching.py`](../../tests/test_transient_matching.py) (`:10-53`, 1 test):** `TestTransientMatching.test_run_geo_calibration_gui` verifying `'kc_mean'`, `'prediction'`, `'drift_kg_per_h'`, and `'eps_inlet_kg_per_s'` keys from `run_geo_calibration_gui`.

---

### 4.6 `tests/test_benchmarks.py` (lines 1–490, 12 tests: 10 local + 2 Colab GPU `skipif`)

Fast (`< 15 s`) verification suite for [`benchmarks/`](../../benchmarks/) and [`colab_solver_benchmark.ipynb`](../../colab_solver_benchmark.ipynb), guarded by an `autouse` module SHA-256 immutability check on `configs/simulation_config.json` (`:63-70`):

| Class & Test Method | Def Line | What Is Verified |
|---|---|---|
| `TestBenchmarkCommon.test_all_presets_and_roundtrip` | `:91` | All 4 presets (`steady_hold`, `scheduled_ramp`, `abrupt_demand`, `supply_drop`), `case_to_batch` / `extract_case_from_batch` roundtrip, and `compute_cfl_safe_dt`. |
| `TestBenchmarkCommon.test_build_benchmark_batch_diversity_and_bounds` | `:109` | `build_benchmark_batch` tensor shapes, `[68, 74] barg` inlet bounds, `[65, 135] kg/s` flow schedules, and scenario diversity. |
| `TestCpuProfiling.test_profile_baseline_engine_stages` | `:131` | `profile_baseline_engine` 8-stage cost breakdown (`share_pct` sums to `100%`) and speedup ceiling metrics. |
| `TestCpuSolvers.test_sparse_jacobian_and_fused_pvt_parity` | `:151` | `build_sparse_jacobian_structure` (`nnz = 6N - 5`) exact match with `engine` and `fused_pvt_lookup_1d` `1e-13` parity. |
| `TestCpuSolvers.test_scipy_and_fused_numba_accuracy_vs_reference` | `:192` | `solve_scipy` (`RK45`, `BDF`, `use_fast_rhs=True`), `solve_numba_rk45`, and `solve_numba_rk4` accuracy vs `DOP853` reference. |
| `TestCpuSolvers.test_numba_prange_batch_solvers_match_single_trajectory` | `:223` | `solve_numba_batch_prange` and `solve_numba_batch_rk45_prange` exact `1e-9` parity with single-scenario solvers. |
| `TestGpuAndBatchedSolvers.test_environment_and_batched_primitives` | `:246` | `get_compute_environment`, `interp_schedule_batch`, `haaland_friction_batch`, and `fused_bilinear_pvt_batch` with `p_offset`. |
| `TestGpuAndBatchedSolvers.test_numpy_batched_rk4_rk45_and_gauge_float32_precision` | `:312` | `NumpyBatchedSolver` (`rk4`/`rk45`) parity and `use_gauge_state=True` (`P - 6.5 MPa`) `> 4x` `float32` error reduction (`< 1 Pa`). |
| `TestGpuAndBatchedSolvers.test_torch_batched_solver_parity` | `:356` | `@pytest.mark.skipif(not TORCH_AVAILABLE)`: `torch_cpu`, `torch_cuda`, and `torch_cuda_compiled` (`float64` & gauge-`float32`) parity on Colab. |
| `TestGpuAndBatchedSolvers.test_jax_batched_solver_xla_scan_parity` | `:390` | `@pytest.mark.skipif(not JAX_AVAILABLE)`: `jax_cpu` and `jax_gpu` XLA `lax.scan` parity on Colab. |
| `TestHarnessAndColabNotebook.test_run_benchmarks_cli_quick_mode` | `:413` | `benchmarks.run_benchmarks --mode quick --plot` in `tmp_path`, checking `benchmark_summary.json`, `benchmark_report.md`, 5 CSVs, and 4 PNGs. |
| `TestHarnessAndColabNotebook.test_colab_solver_benchmark_notebook_valid_nbformat_and_ast` | `:455` | Validates `colab_solver_benchmark.ipynb` nbformat v4 JSON, `ast.parse` on all 9 code cells, and live symbol import resolution for every `from benchmarks.* import ...`. |

---

## 5. Remaining GUI Edge Cases & Known Code Caveats

While core construction, unit conversion, JSON import/export, `CompositionDialog`, and worker thread helpers are covered by automated tests, contributors editing `GUI/` should remain aware of the verified code bugs documented in [`main_window.md`](main_window.md#6-verified-bugs--edge-cases-in-guimain_windowpy) and [`tabs.md`](tabs.md#known-export-bugs--caveats):
1. `on_individual_transition_changed` (`GUI/main_window.py:510, 518`) raises `KeyError: 'label'` because `create_input_row` returns only `{'layout', 'spinbox'}`.
2. `view_pvt_plot` (`GUI/main_window.py:2035`) raises `NameError: name 'webbrowser' is not defined`.
3. `.xlsx` export in `ExportTabMixin` (`GUI/tabs/export.py:97, 288`) requires optional `openpyxl` (not installed in `./venv`).

---

## 6. Cross-Links

- GUI main window & config schemas: [`main_window.md`](main_window.md)
- Worker threads (`SimulationThread`, `SteadyStateMatchingThread`, `TransientMatchingThread`): [`threads.md`](threads.md)
- Tab mixins (`PipelineTabMixin` … `ExportTabMixin`): [`tabs.md`](tabs.md)
- Modal dialogs (`CompositionDialog`, `WaitDialog`): [`dialogs.md`](dialogs.md)
- Physics engine reference: [`../engine/README.md`](../engine/README.md)
- Data generation & ML/QA suites: [`../data_generation/README.md`](../data_generation/README.md), [`../ml_and_analysis/README.md`](../ml_and_analysis/README.md)

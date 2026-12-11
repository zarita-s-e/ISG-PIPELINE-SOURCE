---
id: REF-TESTING-INDEX
title: "Automated Test Suite Reference (tests/ & data_generation/tests/)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/benchmark
  - pipetwin/architecture
aliases:
  - "Automated Test Suite Reference"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "pytest.ini"
  - "tests/test_engine_core.py"
  - "tests/test_v4_spec_acceptance.py"
  - "tests/test_release_gates.py"
  - "tests/kaggle/test_kaggle_pipeline_smoke.py"
  - "tests/kaggle/test_v2_3_mass_skip_and_final_bench.py"
---

# Automated Test Suite Reference (`tests/` & `data_generation/tests/`)

**Author:** Phd. PE. S. E. ZARITA  
**Scope:** Unified `pytest` test architecture covering the 1-D compressible physics engine, CoolProp PVT & empirical $k_c$/drift calibration, Matplotlib visualization & utilities, CPU/GPU solver benchmarks, `SPEC-DG-V4.1` Physics Pool & ML projections, `SPEC-EDA-V1.0` Visual EDA Studio, `SPEC-OPS-8K-V1.0` production pipeline, `SPEC-KAGGLE-TRAIN-V1.0` through `SPEC-PIPETWIN-V2.3-FINAL` (`pipetwin_train v2.4.0`), archived `SPEC-COLAB-TRAIN-HPO-V1.0` GPU notebook regression, and `SPEC-REL-V4.1` release verification gates.

---

## 1. Overview & How to Run

The repository configures unified `pytest` discovery via [`pytest.ini`](../../pytest.ini) (`testpaths = tests data_generation/tests`, `addopts = -p no:cacheprovider`) across two complementary test roots:

- **`tests/`** (documented here):
  - **Core Physics Engine & Boundaries:** [`test_engine_core.py`](../../tests/test_engine_core.py), [`test_boundary_logic.py`](../../tests/test_boundary_logic.py)
  - **PVT Lookup, Roughness & $k_c$/Drift Calibration:** [`test_engine_pvt_and_cal.py`](../../tests/test_engine_pvt_and_cal.py), [`test_steady_state_matching.py`](../../tests/test_steady_state_matching.py), [`test_transient_matching.py`](../../tests/test_transient_matching.py)
  - **Plotting, Summary & Utility Helpers:** [`test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py)
  - **v4.0 Engine Quantitative Acceptance Suite:** [`test_v4_spec_acceptance.py`](../../tests/test_v4_spec_acceptance.py)
  - **CPU & Batched `(B, N)` GPU Solver Benchmarks:** [`test_benchmarks.py`](../../tests/test_benchmarks.py) (see [`../benchmarks/README.md`](../benchmarks/README.md))
  - **`SPEC-DG-V4.1` Physics Pool, DST-I Modal, Virtual SCADA & QA Gates:** [`tests/data_generation/`](../../tests/data_generation/) (`11` modules, `47` tests)
  - **`SPEC-EDA-V1.0` Visual EDA & QA Studio:** [`tests/eda_studio/`](../../tests/eda_studio/) (`4` modules)
  - **`SPEC-OPS-8K-V1.0` Production 8k Pipeline & Handoff:** [`test_prod_8k_ops_spec.py`](../../tests/test_prod_8k_ops_spec.py)
  - **`pipetwin_train v2.4.0` Kaggle Training, HPO, DDP, Calibration Bench & Final Multi-Arch Suite:** [`tests/kaggle/`](../../tests/kaggle/) (`6` modules, `30` tests)
  - **Archived `SPEC-COLAB-TRAIN-HPO-V1.0` Notebook Regression:** [`tests/notebooks/test_colab_train_hpo_notebook.py`](../../tests/notebooks/test_colab_train_hpo_notebook.py)
  - **`SPEC-REL-V4.1` Release Gates (R-1..R-4):** [`test_release_gates.py`](../../tests/test_release_gates.py)
- **`data_generation/tests/`**: Legacy and modular Phase-1 scenario generation, CLI/YAML config merging, and Phase-2 ML windowing/QA tests (including [`test_ml_and_analysis.py`](../../data_generation/tests/test_ml_and_analysis.py); see [`../data_generation/tests.md`](../data_generation/tests.md) and [`../ml_and_analysis/README.md`](../ml_and_analysis/README.md)).

### Commands (Run from Repository Root)

```bash
# Run the entire repository test suite (tests/ + data_generation/tests/) headlessly
MPLBACKEND=Agg ./venv/bin/python -m pytest -v

# Run core physics engine, calibration, v4 acceptance & benchmark suites
MPLBACKEND=Agg ./venv/bin/python -m pytest \
  tests/test_engine_core.py \
  tests/test_engine_pvt_and_cal.py \
  tests/test_engine_plotting_and_utils.py \
  tests/test_boundary_logic.py \
  tests/test_steady_state_matching.py \
  tests/test_transient_matching.py \
  tests/test_v4_spec_acceptance.py \
  tests/test_benchmarks.py -v

# Run v4.1 Physics Pool, EDA Studio, Production Ops, Kaggle v2.4.0, Notebook & Release Gate suites
MPLBACKEND=Agg ./venv/bin/python -m pytest \
  tests/data_generation/ \
  tests/eda_studio/ \
  tests/kaggle/ \
  tests/notebooks/ \
  tests/test_prod_8k_ops_spec.py \
  tests/test_release_gates.py -v

# Run Kaggle pipetwin_train v2.4.0 acceptance suite (30 tests)
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/kaggle/ -v

# Run automated release gate verification (Gate R-1 zero-leak, Gate R-2 regression, Gate R-3 hygiene)
./venv/bin/python scripts/verify_release.py --strict
```

> [!IMPORTANT]
> **Immutability Invariant:** All automated tests write temporary artifacts exclusively inside `pytest`'s `tmp_path` or `tempfile.TemporaryDirectory()`. `configs/simulation_config.json` and shipped `data/` / `lookup_tables/` files are guarded by SHA-256 immutability assertions and must never be mutated by test runs.

---

## 2. Module Summary Table (`tests/`)

| Module / Directory | Subsystems Covered |
|---|---|
| [`test_engine_core.py`](../../tests/test_engine_core.py) | `data_structures.py`, `properties.py`, `friction.py`, `boundary_conditions.py`, `steady_state.py`, `transient_kernels.py`, `simulation.py` (`20` tests, including 3 parametrized `drift_info` policies and min-pressure trip event) |
| [`test_engine_pvt_and_cal.py`](../../tests/test_engine_pvt_and_cal.py) | `pvt_helpers.py`, `PVT_lookup.py` (`3×3` Methane `.npz`), `PVT_lookup_multicomponent.py` (HEOS mixture + EDT `NaN` infill), `geo_kc_calibration.py` (`fit_calibrated_model` + `run_geo_calibration` on `data/scada_transient_317h.csv` in `tmp_path`) |
| [`test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py) | `utils.py` (`r_squared`, `rmse`, `normalize_composition`, `NumpyEncoder`, `encode_logo_to_base64`), `summary.py`, and all Matplotlib plotting helpers in `plotting.py` (`Agg` backend, `plt.close('all')` hygiene) |
| [`test_boundary_logic.py`](../../tests/test_boundary_logic.py) | `create_step_boundary_condition` (scalar & array transitions) and `create_temperature_boundary_condition` |
| [`test_steady_state_matching.py`](../../tests/test_steady_state_matching.py) | Pure-engine steady-state roughness optimization against operating records via `solve_steady_state` and bounded scalar minimization |
| [`test_transient_matching.py`](../../tests/test_transient_matching.py) | `run_geo_calibration` OLS $k_c$ + inlet meter drift output contract with mocked density interpolator and Plotly output |
| [`test_v4_spec_acceptance.py`](../../tests/test_v4_spec_acceptance.py) | `6` quantitative v4.0 engine acceptance tests: half-cell volume conservation, PVT zero-NaN operational envelope & dome friction, `RK45` vs. sparse `BDF` equivalence ($N=40, 120$), `barg` + reciprocal $k_c$ calibration, Two-Scale Saharan thermal statistics, and causal Kalman thermal forecaster OOS coverage |
| [`test_benchmarks.py`](../../tests/test_benchmarks.py) | `benchmarks/common.py`, `cpu_profiling.py`, `cpu_solvers.py` (sparse Jacobian, fused `@njit` PVT, `RK4`/`RK45`/`prange`), `gpu_solvers.py` (`NumpyBatchedSolver`, gauge-conditioned `float32`, `TorchBatchedSolver`, `JaxBatchedSolver`), and `benchmarks.run_benchmarks --mode quick --plot` (`12` tests: `10` local + `2` Colab GPU `skipif`) |
| [`tests/data_generation/`](../../tests/data_generation/) | `11` modules (`47` tests): scrambled Sobol-2$^m$ sampling, HMAC hierarchical seeding, GL-16 quadrature, dual mass closure, B4 `policy="inlet"` reference, 38-mode DST-I modal transform, trajectory-first Virtual SCADA, OOD packs, MHE Gramian conditioning, causal baselines, Gate D `TorchPVTTable` autograd & 4-worker `DataLoader`, and CLI exit-code-2 enforcement |
| [`tests/eda_studio/`](../../tests/eda_studio/) | `4` modules: lazy PyArrow row-group trajectory I/O, bounded LRU cache & mtime invalidation, immutability guards, Pydantic YAML config validator, `shell=False` runner bridge, Plotly diagnostic figures, and headless Streamlit `AppTest` rendering |
| [`test_prod_8k_ops_spec.py`](../../tests/test_prod_8k_ops_spec.py) | `12` tests verifying dyadic 4-block Sobol-8192 parity, `scripts/run_prod_8k_local.sh` guards & lifecycle, cumulative scaling views, pool sealing, SHA-256 Kaggle/handoff bundles, EDA Studio CLI precedence, and 8k RSS/latency ceilings |
| [`tests/kaggle/`](../../tests/kaggle/) | `6` modules (`30` tests): hermetic CPU smoke & telemetry (`K-01`–`K-03`), Option A `relative_m0` EOS loss & `JournalStorage` parallel HPO (`K-05`–`K-09`), Dual-rank `gloo` DDP lockstep & `fresh_start` (`K-10`–`K-13`), Calibration Arena `M0`–`M7` & 1-ULP FD parity (`C-01`–`C-05`), `v2.2` boundary de-biasing, `M6_huber`, & AR(1)-CUSUM (`R-01`–`R-06`), and `v2.3` Analytical Barotropic Mass-Balance Skip, `M6_iukf`, Dual-Timescale CUSUM + EWMA & `benchmark_viz.py` export (`R-07`–`R-12`) |
| [`tests/notebooks/test_colab_train_hpo_notebook.py`](../../tests/notebooks/test_colab_train_hpo_notebook.py) | Regression suite for archived [`colab_gpu_train_hpo_v4_1.ipynb`](../../archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb): `nbformat` v4 + `ast.parse` structural checks, dataset/PVT parity, 2-step CPU forward/backward smoke tests for all 4 surrogate architectures, L-BFGS MHE + Two-Layer CUSUM smoke test, and `predictions_eval.parquet` EDA Studio roundtrip |
| [`test_release_gates.py`](../../tests/test_release_gates.py) | Automated tests for Gate R-1 zero-leak anonymization scanner, Gate R-2 numerical invariance & regression wiring, Gate R-3 artifact size / exclusion / notebook / Markdown link hygiene, and Gate R-4 git history audit |

---

## 3. Core Engine & Benchmark Test Details

### 3.1 `tests/test_engine_core.py` (`20` tests)

Exercises the complete 1-D compressible gas solver stack against shipped Inlet–Outlet assets ([`data/elevation_profile.csv`](../../data/elevation_profile.csv) and [`lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz`](../../lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz)):

| Test Class | Verified Behavior |
|---|---|
| `TestDataStructures` | `PipelineConfig` geometry (`area`, `dx`, `dz`, custom `dz_array`), `FluidConfig("Methane")` CoolProp molar mass & $R_{\text{spec}}$, `OperatingConditions`, `SimulationConfig`, `DataFilesConfig`, and `BoundaryConditions` |
| `TestProperties` | Elevation profile loading (`0 → 450,085 m`, `462 → 751 m`), PCHIP Saharan axial cooling curve, Numba `bilinear_interp_2d_uniform` linearity & clamping, and shipped `.npz` property evaluators across `60–75 bar` |
| `TestFriction` | Scalar and vectorized Haaland turbulent/laminar kernels, flow-reversal symmetry $f(-\dot{m}) = f(\dot{m})$, `roughness_multiplier` monotonicity, and constant-$\mu$ fallback |
| `TestBoundaryConditions` | Linear ramp interpolation (`25%`, `50%`, `75%`), pre/post clamping, constant/shutoff factories, and schedule aggregation |
| `TestSteadyState` | BVP shooting (`70.05 → 64.77 barg` $\Rightarrow \dot{m} \approx 113.3\text{ kg/s}$), `fixed_mass_flow=True` marching agreement, monotonic frictional drop, and zero-flow hydrostatic consistency |
| `TestTransientAndSimulation` | Mass/momentum/linepack `@njit` kernels, Jacobian sparsity structure, steady-hold invariance, `+30%` inlet ramp mass balance, all 3 `drift_info` policies (`inlet`, `outlet`, `split`), and terminal `min_pressure_Pa` trip event |

### 3.2 `tests/test_engine_pvt_and_cal.py` (`7` tests)

- **`TestPvtHelpers`:** Validates `load_density_interpolator` and `compute_density(P_bar, T_C)` parity with engine SI `rho_func` and thermodynamic derivative signs ($(\partial\rho/\partial P)_T > 0$, $(\partial\rho/\partial T)_P < 0$).
- **`TestPureFluidPVTLookup` & `TestMulticomponentPVTLookup`:** Validates pure Methane $3\times 3$ and 11-component HEOS mixture generation, `build_heos_mix_string`, Euclidean Distance Transform (`distance_transform_edt`) `NaN` imputation, and `.npz` roundtrips strictly inside `tmp_path`.
- **`TestGeoKcCalibration`:** Verifies exact linear OLS recovery in `fit_calibrated_model` and end-to-end empirical calibration (`run_geo_calibration`) on [`data/scada_transient_317h.csv`](../../data/scada_transient_317h.csv) inside `tmp_path`.

### 3.3 `tests/test_engine_plotting_and_utils.py` (`8` tests)

Runs under `matplotlib.use("Agg")` with an `autouse` `plt.close("all")` teardown fixture:
- **`TestUtils`:** `r_squared` (including constant-target `ss_tot == 0`), `rmse`, `normalize_composition`, `NumpyEncoder`, and `encode_logo_to_base64`.
- **`TestSummary`:** `print_summary_statistics` formatted output with and without `simulation_start_datetime`.
- **`TestPlotting`:** Steady-state spatial profiles, transient time series, 2-D space-time heatmaps, trip overlays, linepack/mass conservation plots, and `generate_all_plots` rendering to `tmp_path`.

### 3.4 `tests/test_v4_spec_acceptance.py` (`6` tests)

Quantitative acceptance checks enforcing the locked v4.0 physics invariants:
1. `test_endpoint_half_volume_conservation` — exact geometric volume ($525{,}453.5479\text{ m}^3$) and nominal steady linepack (`26,777.2 t ± 0.5 t`).
2. `test_pvt_archive_zero_nans_and_dome_friction` — zero `NaN`s across `[35, 75] bar × [285, 330] K` and dome-safe friction evaluation.
3. `test_rk45_vs_sparse_bdf_equivalence` — trajectory equivalence between `RK45` and sparse-Jacobian `BDF` at $N \in \{40, 120\}$.
4. `test_geo_kc_calibration_barg_and_reciprocal` — `barg`-to-absolute pressure conversion and reciprocal $k_c^{\text{engine}}$ calibration consistency.
5. `test_twoscale_thermal_statistics_and_bounds` — Saharan Two-Scale ensemble variance, diurnal spread, and Inlet–Outlet lag-0 correlation bounds.
6. `test_kalman_thermal_causality_and_coverage` — strict causality and OOS 90% prediction-interval coverage (`[82%, 98%]`).

### 3.5 `tests/test_benchmarks.py` (`12` tests: `10` local + `2` Colab GPU `skipif`)

Fast verification suite for [`benchmarks/`](../../benchmarks/) guarded by an `autouse` SHA-256 check on [`configs/simulation_config.json`](../../configs/simulation_config.json):
- `TestBenchmarkCommon`: presets (`steady_hold`, `scheduled_ramp`, `abrupt_demand`, `supply_drop`), batch packing/unpacking, and CFL timestep bounds.
- `TestCpuProfiling` & `TestCpuSolvers`: 8-stage RHS cost anatomy, sparse Jacobian (`nnz = 6N - 5`), fused `@njit` bilinear PVT parity (`1e-13`), SciPy `RK45`/`BDF` and Numba `RK4`/`RK45`/`prange` accuracy vs. `DOP853`.
- `TestGpuAndBatchedSolvers`: `NumpyBatchedSolver`, gauge-conditioned `float32` (`P - 6.5 MPa`), and Colab `TorchBatchedSolver` / `JaxBatchedSolver` parity.
- `TestHarnessAndColabNotebook`: `benchmarks.run_benchmarks --mode quick --plot` CLI smoke test inside `tmp_path`.

### 3.6 `tests/kaggle/` — `pipetwin_train v2.4.0` Verification Matrix (`6` modules, `30` tests)

Exercises [`kaggle/lib/pipetwin_train/`](../../kaggle/lib/pipetwin_train/__init__.py), all 10 [`kaggle/kernels/`](../../kaggle/README.md) entrypoints/manifests, and `scripts/` Kaggle automation without requiring live GPU hardware:

| Module | Tests | Matrix IDs & Verified Behavior |
|---|---:|---|
| [`test_kaggle_pipeline_smoke.py`](../../tests/kaggle/test_kaggle_pipeline_smoke.py) | `4` | `K-01`–`K-03`: Kernel/dataset JSON manifest validation, AST syntax, synthetic projection fallback, full CPU dry run (all 4 architectures, 5-term loss, HPO, Stage-B, L-BFGS MHE, 10-column `predictions_eval.parquet` & `eda_studio` roundtrip), `WatchdogTimer` `10.5 h` exit-0 + `ArtifactMirror` & mocked `ntfy.sh`/Telegram telemetry (`test_metadata_manifests_valid`, `test_synthetic_projection_fallback_hermetic`, `test_lib_cpu_dry_run`, `test_watchdog_and_telemetry_mock`) |
| [`test_kaggle_v2_patches.py`](../../tests/kaggle/test_kaggle_v2_patches.py) | `5` | `K-05`–`K-09`: Option A dimensionless `relative_m0` EOS loss & FP16 safety, 2-worker `JournalStorage` parallel Optuna HPO with zero duplicate trials, graceful export when one worker fails, `best_hparams_pi_gru.json` Stage-B dry run, and Gate R-1/R-3 hygiene (`test_option_a_eos_loss_math_and_fp16_safety`, `test_dual_worker_journal_storage_zero_duplicate_trials`, `test_graceful_export_when_one_worker_fails`, `test_pi_gru_stage_b_trial06_option_a_dry_run`, `test_release_gates_r1_r3_hygiene`) |
| [`test_ddp_hotfix_v2_1.py`](../../tests/kaggle/test_ddp_hotfix_v2_1.py) | `4` | `K-10`–`K-13`: 2-rank CPU `gloo` DDP lockstep uneven-batch termination, asymmetric steady-mask `L_grad` collective synchronization, `fresh_start=True` stale state clearing + early-stop broadcast, and `v2.1` Gate R-1/R-3 hygiene (`test_ddp_uneven_batch_lockstep_termination`, `test_ddp_asymmetric_steady_mask_lgrad_no_desync`, `test_fresh_start_clears_stale_state_and_syncs_early_stop`, `test_release_gates_r1_r3_v2_1_hygiene`) |
| [`test_calibration_bench.py`](../../tests/kaggle/test_calibration_bench.py) | `5` | `C-01`–`C-05`: `W=48` truncated rollout parity (`< 1e-6`), batched `M2`/`M3` FD Jacobian vs. `torch.autograd.functional.jacobian` (`< 1e-3`), `M3` Fisher arrival-cost observability gating, `M0`–`M7` smoke + `calibration_leaderboard.csv` / `calibration_decision_report.json` / `calibration_predictions.parquet` schemas, and Gate R-1 zero-leak check (`test_truncated_rollout_exact_prefix_parity`, `test_batched_lm_jacobian_and_step_sanity`, `test_fisher_arrival_cost_observability_gating`, `test_ukf_and_huber_calibrators_smoke`, `test_release_gate_r1_zero_leaks_and_manifests`) |
| [`test_remediation_v2_2.py`](../../tests/kaggle/test_remediation_v2_2.py) | `6` | `R-01`–`R-06`: Boundary de-biasing exact linearity & $t_0$ continuity across all 4 architectures, train-only `X_hist` flow dropout, per-timestep future-calm `L_grad` mask, `M6_huber` `2.0 bar` spike immunity, AR(1) pre-whitened `TwoLayerCUSUM` (`FAR/30d <= 0.50`, `TPR = 100%`), and `v2.2` Gate R-1/R-3 checks (`test_drift_boundary_debiasing_exact_linearity_and_t0_continuity`, `test_hist_flow_dropout_train_only_behavior`, `test_l_grad_per_timestep_future_calm_mask`, `test_m6_huber_ukf_outlier_immunity`, `test_ar1_prewhitened_cusum_low_far_and_high_tpr`, `test_release_gates_r1_r3_v2_2`) |
| [`test_v2_3_mass_skip_and_final_bench.py`](../../tests/kaggle/test_v2_3_mass_skip_and_final_bench.py) | `6` | `R-07`–`R-12`: Analytical Barotropic Mass-Balance Skip (`eta_drift in [0.92, 1.08]` at `48 h` & `168 h`) + `float32` `TorchPVTTable` autocast safety, `hist_flow_drop_prob=0.45` & `hist_dp_jitter_std=0.05` train-only behavior, `M6_iukf` convergence & CPU latency (`< 150 ms`), Dual-Timescale AR(1)-CUSUM + 24 h EWMA (`FAR/30d <= 0.40`, `TPR >= 98%`), `benchmark_viz.py` `fig01`–`fig06` / 5 `booktabs` `.tex` / `master_*` exports, and `v2.4.0` Gate R-1/R-3 checks (`test_barotropic_mass_skip_exact_eta_drift_and_parity`, `test_hist_dp_jitter_and_dropout_train_only`, `test_m6_iukf_convergence_and_latency`, `test_dual_timescale_cusum_low_far_and_temp_tpr`, `test_final_multi_arch_viz_and_latex_export_smoke`, `test_release_gates_r1_r3_v2_3`) |

---

## 4. Cross-Links

- Documentation Index: [`../INDEX.md`](../INDEX.md)
- Physics Engine Reference: [`../engine/README.md`](../engine/README.md)
- Data Generation Test Reference (`data_generation/tests/`): [`../data_generation/tests.md`](../data_generation/tests.md)
- ML Windowing & QA Reference: [`../ml_and_analysis/README.md`](../ml_and_analysis/README.md)
- Benchmarks & Assurance Scorecard: [`../benchmarks_and_assurance.md`](../benchmarks_and_assurance.md), [`../benchmarks/README.md`](../benchmarks/README.md)
- Visual EDA Studio Guide: [`../eda_studio_guide.md`](../eda_studio_guide.md)
- Kaggle GPU Training & MHE Guide (Active): [`../kaggle_training_guide.md`](../kaggle_training_guide.md)
- Colab GPU Training Guide (Archived / Superseded): [`archive/reports_legacy/colab_training_guide.md`](../../archive/reports_legacy/colab_training_guide.md)

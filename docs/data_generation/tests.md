---
id: REF-DG-TESTS
title: "data_generation/tests/ — Data Generation Automated Tests"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/benchmark
  - pipetwin/architecture
aliases:
  - "Data Generation Tests"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/tests/test_cli_and_configs.py"
  - "data_generation/tests/test_integration.py"
---

# `data_generation/tests/`

Verified against `data_generation/tests/*.py` (10 files, 2,698 lines, 43 test functions $\to$ **65 collected pytest items**) by running `./venv/bin/python -m pytest data_generation/tests/ -v` on 2026-11-30 (**65 passed in 29.44 s** total; the 43 new Phase-1 items in `test_cli_and_configs.py` + `test_phase1_pipeline.py` pass in **16.16 s**).

---

## 1. Overview & How to Run

`data_generation/tests/` contains the automated unit and real-engine integration test suite for the synthetic dataset generator (Phase 1 physics trajectory generation, CLI/config loading, and Phase 2 ML windowing/QA). Root-level physics engine, pipeline, and release-gate tests live separately in `tests/` (see [../testing/README.md](../testing/README.md)).

```bash
# Run all data_generation tests (Phase 1 + Phase 2, 65 items) from the repository root
./venv/bin/python -m pytest data_generation/tests/ -v

# Run only the new comprehensive Phase-1 test suite (43 items, ~16 s)
./venv/bin/python -m pytest \
  data_generation/tests/test_cli_and_configs.py \
  data_generation/tests/test_phase1_pipeline.py -v
```

> [!IMPORTANT]
> Always invoke `./venv/bin/python -m pytest` from the repository root (`PipeTwin-450/`) so relative paths to `configs/simulation_config.json`, `lookup_tables/*.npz`, and `data/elevation_profile.csv` resolve properly. All filesystem outputs in the test suite write exclusively to pytest `tmp_path`, and SHA-256 / mtime assertions verify that `configs/simulation_config.json` is never modified.

### Module Summary Table

| Test File | Lines | Test Functions | Collected Items | Subsystem Covered |
|---|---:|---:|---:|---|
| [`test_cli_and_configs.py`](../../data_generation/tests/test_cli_and_configs.py) | 492 | 9 | 13 | Phase-1 YAML `includes:` deep merge, basename path resolution, `validate_simulation_config`, CLI `--help`, `--dry-run`, and end-to-end `generate` + `validate` + `coverage` |
| [`test_phase1_pipeline.py`](../../data_generation/tests/test_phase1_pipeline.py) | 843 | 12 | 30 | Phase-1 `distributions`, all 7 `history` patterns, all 8 `events` families + 4-state FSM, real-engine 11-col & `2N+10`-col `runner`/`serialization`, 24-col `ManifestManager`, and `validate_result` |
| [`test_config.py`](../../data_generation/tests/test_config.py) | 14 | 1 | 1 | Baseline `load_simulation_config` + `validate_simulation_config` smoke check |
| [`test_sampling.py`](../../data_generation/tests/test_sampling.py) | 58 | 3 | 3 | Baseline `sample_operating_point`, `generate_lhs_operating_points`, and `generate_grid_sweep_operating_points` |
| [`test_history.py`](../../data_generation/tests/test_history.py) | 26 | 2 | 2 | Baseline `generate_history` (`stable`, `ramp`) |
| [`test_events.py`](../../data_generation/tests/test_events.py) | 54 | 2 | 2 | Baseline `generate_event` (`inlet_shutdown`, `combined_disturbance`) |
| [`test_validation.py`](../../data_generation/tests/test_validation.py) | 235 | 4 | 4 | Baseline `validate_result` (`finite_values`, `temperature_validity`, `state_continuity_pressure`, first-30-min `numeric_instability`) |
| [`test_integration.py`](../../data_generation/tests/test_integration.py) | 70 | 1 | 1 | Mocked `pt.run_pipeline_simulation` adapter smoke check |
| [`test_windows.py`](../../data_generation/tests/test_windows.py) | 29 | 1 | 1 | Phase-2 `ml_prep.windows.generate_windows` causal boundary check |
| [`test_ml_and_analysis.py`](../../data_generation/tests/test_ml_and_analysis.py) | 877 | 8 | 8 | Phase-2 `ml_prep` (`assign_splits`, `normalization`, `prepare_ml`, `windows`, `derived_labels`, `coverage`), `qa_analysis`, and `extract_stats` |
| **Total** | **2,698** | **43** | **65** | **56 Phase-1 items + 9 Phase-2 items** |

---

## 2. Comprehensive Phase-1 Suite (`test_cli_and_configs.py` & `test_phase1_pipeline.py`)

### 2.1 `test_cli_and_configs.py` (492 lines, 9 functions $\to$ 13 collected items)

- **Helpers (`lines 75-143`):**
  - `_sha256(path)` (`75-76`): Computes SHA-256 digest to assert `configs/simulation_config.json` immutability before and after config/CLI calls.
  - `_write_fast_cli_configs(tmp_path)` (`79-143`): Writes isolated modular YAML configs (`envelope.yaml`, `events.yaml`, `validation.yaml`, `windows.yaml`, `fast_simulation.yaml`) and a fast simulator JSON (`n_nodes=21`, `t_end=600.0 s`, `max_step=30.0 s`, with synthetic directory prefixes on `pvt_file` and `elevation_file`) strictly inside `tmp_path`.

| Test Function (`lines`) | Collected Items | What It Verifies |
|---|---:|---|
| `test_load_simulation_config_merges_includes_and_resolves_paths` (`151-204`) | 1 | Loads `data_generation/configs/simulation.yaml`, verifies `SimulatorSettings` resolves `pvt_file` to `<repo>/lookup_tables/` and `elevation_file` to `<repo>/data/`, verifies all 8 event weights and 7 history pattern weights sum to $1.0 \pm 10^{-4}$, checks `envelope.yaml` bounds (`outlet_trip_pressure_barg == 40.0`), `steady_hold`, `parameter_sweep`, and `validation.yaml` thresholds, and confirms `configs/simulation_config.json` SHA-256 is unchanged. |
| `test_yaml_includes_deep_merge_override_and_missing_include` (`207-234`) | 1 | Verifies `_load_yaml_with_includes` recursive merge order (later includes override earlier ones; root YAML overrides includes), `FileNotFoundError` on missing include files, and `deep_update` nested mapping merges. |
| `test_basename_resolution_strips_arbitrary_directory_prefixes` (`237-246`) | 1 | Confirms `load_simulation_config` strips arbitrary directory prefixes (`nested/custom_dir/...`, `/arbitrary/prefix/...`) via `os.path.basename()` and resolves real files in `lookup_tables/` and `data/`. |
| `test_load_ml_prep_config` (`249-258`) | 1 | Loads `data_generation/configs/ml_prep.yaml` into `MLPrepConfig` and checks `splitting` ratios sum to `1.0` and `windows` durations are positive. |
| `test_validate_simulation_config_accepts_valid_and_rejects_invalid` (`266-320`) | 1 | Confirms valid `SimulationConfig` passes and tests all 8 failure branches: bad history weight sum (`ValueError`), bad event weight sum (`ValueError`), `min > max` envelope bounds (`ValueError`), `nominal` outside `[min, max]` (`ValueError`), non-positive `history.duration_minutes` (`ValueError`), negative `events.ramp_minutes` (`ValueError`), missing `pvt_file` (`FileNotFoundError`), and missing `elevation_file` (`FileNotFoundError`). |
| `test_cli_help_for_all_subcommands` (`338-349`) | 5 | Parametrized across `["--help"]`, `["generate", "--help"]`, `["prepare-ml", "--help"]`, `["coverage", "--help"]`, and `["validate", "--help"]`; verifies `SystemExit(0)` and expected CLI flag help text. |
| `test_cli_no_subcommand_prints_help` (`352-358`) | 1 | Invokes `main()` with no subcommand and verifies usage output without error. |
| `test_cli_dry_run_and_sample_scenarios_reproducibility` (`361-400`) | 1 | Runs `generate --dry-run --n-scenarios 2 --seed 123` into `tmp_path`, verifies `metadata/generation_config.json` is written while `trajectories/` is not created, and confirms `_sample_scenarios` produces identical deterministic `Scenario` IDs/families/patterns for seed `123`. |
| `test_cli_generate_validate_and_coverage_end_to_end` (`403-492`) | 1 | Runs end-to-end `generate` (`--n-scenarios 1 --workers 1 --scenario-family no_event_control --overwrite`) in `tmp_path` using the 21-node `600 s` config; verifies 18 BC keys are stripped from `generation_config.json`, 24-col `manifest.parquet` (`ACCEPTED`) and 11-col `trajectories/S000000.parquet` are written, `validate --dataset` passes with `Missing parquet files: 0`, `coverage --dataset` writes `coverage.json` on an initialized empty dataset directory, and `configs/simulation_config.json` SHA-256 + mtime are untouched. |

---

### 2.2 `test_phase1_pipeline.py` (843 lines, 12 functions $\to$ 30 collected items)

- **Module-Scoped Fixtures (`lines 130-220`):**
  - `base_config()` (`131-132`): Loads `data_generation/configs/simulation.yaml` once per module.
  - `solved_short_scenario_and_config(base_config)` (`136-220`): Solves exact steady-state mass flow via `engine.steady_state.solve_steady_state` for a 21-node, `600 s` (`3 min` steady hold + gentle `inlet_reduction`) `Scenario` so real-engine simulations start in true equilibrium and complete in ~1.1 s each.

| Test Function (`lines`) | Collected Items | What It Verifies |
|---|---:|---|
| `test_sample_variable_and_near_boundary_modes` (`228-259`) | 1 | Tests `sample_variable` (constant `min == max` returns `nominal`; uniform draws span `[min, max]`) and `sample_near_boundary` (`boundary="min"` clips to bottom `density_factor`, `boundary="max"` clips to top `density_factor`, constant bounds return `nominal`, invalid boundary raises `ValueError`). |
| `test_steady_state_flow_intersection_and_disjoint_error` (`262-281`) | 1 | Verifies `_get_steady_state_flow_bounds` computes `[105.0, 119.0]` (`[20, 140] ∩ [105, 119]`), `sample_operating_point` is seed-deterministic inside the intersection, and disjoint inlet/outlet flow bounds raise `ValueError`. |
| `test_lhs_reproducibility_stratification_and_grid_sweep` (`284-325`) | 1 | Verifies `generate_lhs_operating_points` seed reproducibility, exact 1-sample-per-stratum Latin Hypercube stratification across all 7 dimensions (`p_inlet`, `p_outlet`, `T_inlet`, `T_outlet`, `roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`), `ValueError` on zero-width `ParameterSweepConfig()` bounds, and `generate_grid_sweep_operating_points` collapsing constant dimensions (`2^3 = 8` points). |
| `test_generate_history_all_patterns` (`334-372`) | 8 | Parametrized across all 7 `history.py` patterns (`stable`, `slow_drift`, `ramp`, `oscillation`, `multiple_disturbances`, `recovery_before_event`, `near_boundary`) plus `"fsm_continuous"`; verifies finite arrays, monotonic timestamps `[0, steady_hold, ..., steady_hold + dyn]`, mandatory initial flat hold (`values[0] == values[1] == baseline`), seamless end join (`values[-1] == baseline`), and envelope clipping. |
| `test_generate_history_zero_short_and_unknown_pattern` (`375-394`) | 1 | Verifies `dynamic_duration_hr == 0.0` returns a 2-point hold, `< 0.5 hr` falls back safely to `"stable"`, and unknown pattern names raise `ValueError`. |
| `test_generate_event_and_schedule_all_8_families` (`403-469`) | 8 | Parametrized across all 8 `events.py` families (`inlet_shutdown`, `inlet_reduction`, `inlet_recovery`, `outlet_withdrawal_change`, `combined_disturbance`, `maintenance_intervention`, `no_event_control`, `fsm_continuous`); verifies `generate_event`, `event_to_schedule` (`is_dual` schedules + `make_absolute_bc` interpolation for `inlet_shutdown`/`fsm_continuous`, 5-point recovery schedule for `maintenance_intervention`, flat schedule for `no_event_control`), monotonic timestamps, and finite values. |
| `test_outlet_withdrawal_high_vs_low_baseline_and_unknown_family` (`472-490`) | 1 | Verifies `outlet_withdrawal_change` forces demand reduction above envelope midpoint and demand increase below midpoint, and raises `ValueError` on unknown event families. |
| `test_fsm_4_states_and_metadata` (`502-536`) | 4 | Parametrized one-hot `state_probs` forcing all 4 stochastic FSM states in `_generate_fsm_flows` (`NOMINAL`, `SUSTAINED_DRAFT`, `VOLATILE_CYCLE` $\to$ `"VOLATILE_CYCLE_HALF"`, `TRIP`); verifies exact array length, envelope clipping, finite values, and `fsm_metadata["fsm_state_sequence"]` recording. |
| `test_fsm_multi_state_transitions_and_helpers` (`539-566`) | 1 | Tests `s_curve_ramp` and `_generate_operational_noise` (including zero-length edge cases) plus multi-state 36-hour FSM trajectories visiting multiple states. |
| `test_scenario_dict_roundtrip_and_make_absolute_bc` (`574-603`) | 1 | Verifies `Scenario.to_dict()` / `Scenario.from_dict()` roundtrip (ignoring legacy extra keys), `make_absolute_bc` empty fallback and exact logistic S-curve midpoint symmetry (`f(5400) == 75.0` for `100 -> 50` over `[3600, 7200]`), and `build_boundary_conditions` isothermal temperature callables. |
| `test_run_single_scenario_boundary_and_full_state_parquet_modes` (`606-677`) | 1 | Executes real `run_single_scenario` + `validate_result` + `save_trajectory` into `tmp_path` in **both** modes: (1) `save_full_state=False` producing an **11-column** Parquet file with `b"scenario"` JSON schema metadata roundtripped via `Scenario.from_dict`, and (2) `save_full_state=True` producing a **`2N + 10 = 52`-column** Parquet file (`11` base + `21` `P_node_*` + `20` `F_seg_*` for `N=21`), plus `save_metadata` and `parallel._worker_run`. |
| `test_manifest_manager_24_col_roundtrip_and_statistics` (`680-737`) | 1 | Verifies `compute_config_hash` key-order invariance and `ManifestManager` save/flush/reload roundtrip in `tmp_path` producing a **24-column** `manifest.parquet`, checking `is_completed` (`True` for `ACCEPTED`, `False` for `REJECTED`) and `get_statistics()`. |
| `test_validate_result_catches_physical_and_numerical_failures` (`740-843`) | 1 | Confirms `validate_result` accepts a clean trajectory (`all(checks.values())`) and rejects solver `FAILED` status, `NaN`/`Inf` (`finite_values`), negative pressure (`pressure_validity`, `min_delivery_pressure`), mass conservation error (`mass_conservation`), pressure/flow/temperature step discontinuities (`state_continuity_pressure`, `flow_continuity`, `temperature_continuity`), truncated duration (`full_duration`), $t=0$ BC mismatch (`boundary_consistency`), steady-hold drift (`steady_hold`), and out-of-bounds linepack (`linepack_bounds`). |

---

## 3. Original Baseline Unit & Mocked Tests

### 3.1 `test_config.py` (14 lines, 1 test)

| Test Function (`lines`) | Fixtures | What It Verifies |
|---|---|---|
| `test_config_load_and_validate` (`10-14`) | None | Loads `data_generation/configs/simulation.yaml` via `load_simulation_config`, asserts `isinstance(config, SimulationConfig)`, and runs `validate_simulation_config(config)`. |

### 3.2 `test_sampling.py` (58 lines, 1 fixture, 3 tests)

- **Fixture `envelope()` (`lines 12-16`):** Loads `simulation.yaml` and returns `config.envelope`.

| Test Function (`lines`) | Call Under Test | Assertions |
|---|---|---|
| `test_random_sampling` (`19-29`) | `sample_operating_point(default_rng(42), envelope)` | `mass_flow` and `p_inlet` lie within envelope `[min, max]`. |
| `test_lhs_sampling` (`32-45`) | `generate_lhs_operating_points(10, envelope, sweep_config)` | Returns 10 dicts with `p_inlet` inside `[min, max]` using explicit non-equal `ParameterSweepConfig` bounds. |
| `test_grid_sweep` (`48-58`) | `generate_grid_sweep_operating_points(envelope, points_per_dim=2)` | Returns $2^5 = 32$ points with `p_inlet` inside `[min, max]`. |

### 3.3 `test_history.py` (26 lines, 2 tests)

| Test Function (`lines`) | Pattern | Assertions |
|---|---|---|
| `test_generate_history_stable` (`7-18`) | `"stable"` | Equal list lengths; `times[0] == 0.0`, `times[1] == 0.5`, `times[-1] == 1.5`; `values[-1] == 30.0`. |
| `test_generate_history_ramp` (`21-26`) | `"ramp"` | Asserts `len(times) == 6` (`[0.0, 0.5]` spliced with 4 dynamic waypoints). |

### 3.4 `test_events.py` (54 lines, 2 tests)

| Test Function (`lines`) | Family & Params | Assertions |
|---|---|---|
| `test_generate_event_inlet_shutdown` (`7-29`) | `"inlet_shutdown"`, `{"target_value": 0.0}` | `event.event_type == "inlet_flow"` and `event.target_value == 0.0` (with synthetic `bounds.min == 0`). |
| `test_generate_event_combined_disturbance` (`32-54`) | `"combined_disturbance"`, `{"max_target_fraction": 0.85}` | `event.event_type == "combined"` and `event.target_value < 30.0`. |

### 3.5 `test_validation.py` (235 lines, 1 helper, 4 tests)

| Test Function (`lines`) | Synthetic `SimulationResult` | Assertions |
|---|---|---|
| `test_validation_finite` (`17-78`) | Clean constant arrays vs `inlet_pressure[0] = np.nan` | Clean `ACCEPTED`; `NaN` `REJECTED` with `not checks["finite_values"]`. |
| `test_validation_temperature_validity` (`81-120`) | `inlet_temperature = [10.0, 300.0]` | `REJECTED` and `not checks["temperature_validity"]`. |
| `test_validation_state_continuity` (`123-162`) | `50 bar/s` pressure jump | `REJECTED` and `not checks["state_continuity_pressure"]`. |
| `test_numeric_instability_first_30_min` (`165-234`) | Square-wave ringing in $t \le 1800\text{ s}$ vs $t > 1800\text{ s}$ | Ringing in first 30 min fails `checks["numeric_instability"]`; ringing after 30 min passes `checks["numeric_instability"]`. |

### 3.6 `test_integration.py` (70 lines, 1 fixture, 1 test)

- **`test_run_single_scenario_integration(dummy_config)` (`18-70`):** Patches `data_generation.simulation.runner.PipeTwin-450` with `MagicMock` and verifies `run_single_scenario` returns `status == "SUCCESS"` with length-120 boundary arrays. *(Note: legacy positional `Scenario(...)` arguments at lines 37–38 place `60` into `scenario_class` and `"train"` into `steady_hold_duration`, and line 61 mocks `pt.Pipeline` rather than `pt.PipelineConfig`; unmocked real-engine execution is now thoroughly covered in `test_phase1_pipeline.py:606-677`.)*

---

## 4. Phase-2 ML Prep & QA Tests in `data_generation/tests/`

- **`test_windows.py` (`29 lines`, 1 test):** `test_generate_windows` (`8-29`) verifies `ml_prep.windows.generate_windows` produces non-empty windows with strict causal partitioning (`history_df["time_s"].max() <= 0` and `target_df["time_s"].min() > 0`).
- **`test_ml_and_analysis.py` (`877 lines`, 8 tests):** End-to-end Phase-2 suite covering `assign_splits`, train-only `compute_normalization_stats`, `run_prepare_ml` (27-col `ml_manifest.parquet` + 22-col windows), causal resampling & $\Delta P$ grounding, regime classification & steady-state downsampling, `compute_derived_labels`, `compute_coverage_report`, `run_qa_analysis`, and `extract_stats.py`. See [../ml_and_analysis/README.md](../ml_and_analysis/README.md) and [../testing/README.md](../testing/README.md).

---

## 5. Cross-Links

- Phase-1 module references: [README.md](README.md), [cli.md](cli.md), [config.md](config.md), [distributions.md](distributions.md), [history.md](history.md), [events.md](events.md), [scenario.md](scenario.md), [runner.md](runner.md), [parallel.md](parallel.md), [validation.md](validation.md), [manifest.md](manifest.md), [serialization.md](serialization.md)
- Phase-2 ML prep & QA references: [../ml_and_analysis/README.md](../ml_and_analysis/README.md)
- Root engine & verification test suite (`tests/`): [../testing/README.md](../testing/README.md)

---
id: MOC-CODEBASE-INDEX
title: "PipeTwin-450 Verified Code-to-Doc Index"
type: moc
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/moc
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Codebase Index"
  - "Code-to-Doc Map"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/__init__.py"
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "kaggle/lib/pipetwin_train/data_loader.py"
  - "kaggle/lib/pipetwin_train/engine.py"
  - "kaggle/lib/pipetwin_train/hpo_runner.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "kaggle/lib/pipetwin_train/persistence.py"
  - "kaggle/lib/pipetwin_train/telemetry.py"
  - "kaggle/lib/pipetwin_train/benchmark_viz.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/"
  - "scripts/"
  - "tests/kaggle/"
---

# PipeTwin-450 Verified Code-to-Doc Index

**Author & Maintainer:** Phd. PE. S. E. ZARITA  
**Vault Navigation:** [Master Hub](00_MOC_PipeTwin_450.md) · [Theory & Methodology](01_MOC_Theory_and_Methodology.md) · [Documentation Index](INDEX.md) · [Specs Index](../specs/README.md)

Every file path, module line count, class, and function listed below has been directly verified against the repository AST on `pipetwin_train v2.4.0`.

---

## 1. `kaggle/lib/pipetwin_train/` (`v2.4.0`)

Package root: [`kaggle/lib/pipetwin_train/__init__.py`](../kaggle/lib/pipetwin_train/__init__.py) (`352` lines, `__version__ = "2.4.0"`), packaged for Kaggle via [`kaggle/lib/dataset-metadata.json`](../kaggle/lib/dataset-metadata.json) and [`kaggle/lib/README.txt`](../kaggle/lib/README.txt).

| Module | Lines | Key Classes & Functions (Verified) | Docs & Specs |
|---|---:|---|---|
| [`__init__.py`](../kaggle/lib/pipetwin_train/__init__.py) | `352` | `__version__ = "2.4.0"`; unified `__all__` exporting models, physics, data loader, training engine, HPO, MHE/CUSUM, calibration bench, persistence, telemetry, and `benchmark_viz`. | [`SPEC-PIPETWIN-V2.3-FINAL`](../specs/spec_pipetwin_v2_3_final.md) |
| [`data_loader.py`](../kaggle/lib/pipetwin_train/data_loader.py) | `1,542` | Classes: `PipelineNormalizer`, `StratifiedSubsetSampler`, `FileLocalShuffleSampler`, `ParquetShardDataset`, `InMemoryTensorDataset`. Functions: `fsl_float32_zerocopy`, `sha256_file`, `assert_projection_tree_ready`, `discover_projection_assets`, `select_stratified_subset_indices`, `clear_in_memory_dataset_cache`, `set_dataloader_epoch`, `make_dataloader`. | [Architecture & Methodology](architecture_and_methodology.md) |
| [`physics.py`](../kaggle/lib/pipetwin_train/physics.py) | `754` | Classes: `TorchPVTTable` (`lookup`, `compute_nodal_temperature`, `half_cell_volumes`, `compute_linepack_eos`), `DSTIReconstructor` (`forward`), `PhysicsInformedLoss` (`forward`). Functions: `verify_pvt_parity` (`run_pvt_parity_gate`), `warmup_alpha`, `compute_future_calm_mask`, `compute_eos_loss_relative_m0`, `double_backward_safe_context`. | [Theory MOC](01_MOC_Theory_and_Methodology.md) |
| [`models.py`](../kaggle/lib/pipetwin_train/models.py) | `1,158` | Classes: `FiLMModulator`, `BasePipelineSurrogate` (`can_cache_history_across_theta`, `decode_p_ends`, `forward_p_ends`, `encode_and_rollout`, `forward`, analytical `_compute_barotropic_skip`), `PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`. Functions: `normalize_arch_name`, `unwrap_model`, `maybe_compile_model`, `build_model`, `count_parameters`. | [Theory MOC](01_MOC_Theory_and_Methodology.md) |
| [`engine.py`](../kaggle/lib/pipetwin_train/engine.py) | `2,249` | Class: `WatchdogTimer` (`elapsed_hours`, `remaining_hours`, `should_stop`, `status`, `check_and_pause`). Functions: `seed_everything`, `detect_device_and_amp`, `make_amp_autocast`, `extract_loss_weights`, `compute_stratified_metrics`, `compute_hpo_objective`, `train_one_epoch`, `evaluate_split`, `load_stage_b_hparams`, `plot_stage_b_training_curves`, `fit_model`, `run_stage_b_training`. | [Kaggle Training Guide](kaggle_training_guide.md) |
| [`hpo_runner.py`](../kaggle/lib/pipetwin_train/hpo_runner.py) | `1,884` | Functions: `suggest_hparams`, `resolve_optuna_study_name`, `configure_sqlite_wal`, `create_optuna_journal_storage`, `run_optuna_hpo`, `run_hpo_kernel`. Locked config: [`configs/best_hparams_pi_gru.json`](../kaggle/lib/pipetwin_train/configs/best_hparams_pi_gru.json). | [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md) |
| [`mhe_eval.py`](../kaggle/lib/pipetwin_train/mhe_eval.py) | `2,465` | Classes: `TwoLayerCUSUM` (`reset`, `calibrate`, `update`, `monitor_sequence`), `OnlineMHEEvaluator` (`estimate`, `predict_with_theta`). Functions: `load_gate_c4_baselines`, `format_five_split_comparison_table`, `evaluate_all_five_splits`, `excitation_map_weights`, `inject_synthetic_sensor_fault`, `run_mhe_and_anomaly_benchmark`, `collect_prediction_records`, `export_predictions_eval_parquet`, `build_and_export_eval_scorecard`, `run_stage_b_kernel`. | [Theory MOC](01_MOC_Theory_and_Methodology.md) |
| [`persistence.py`](../kaggle/lib/pipetwin_train/persistence.py) | `1,017` | Class: `ArtifactMirror` (`tracked_files`, `restore`, `sync`). Functions: `normalize_arch`, `arch_to_slug`, `is_kaggle_env`, `get_secret`, `resolve_default_work_dir`, `resolve_runs_dir`, `tracked_artifact_names`, `clear_stale_training_state`, `save_checkpoint_atomic`, `save_json_atomic`, `copy_file_atomic`, `sync_from_kernel_inputs`, `restore_dual_layer`. | [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md) |
| [`telemetry.py`](../kaggle/lib/pipetwin_train/telemetry.py) | `849` | Classes: `TelemetryNotifier` (`send`, `wait_pending`, `send_session_start`, `send_stage_b_heartbeat`, `send_hpo_heartbeat`, `send_completed`, `send_watchdog_paused`, `send_error`), `StructuredRunLogger` (`log_event`, `write_run_manifest`, `write_sha256_manifest`). Functions: `display_arch_name`, `format_session_start`, `format_stage_b_heartbeat`, `format_hpo_heartbeat`, `format_terminal_event`, `describe_hardware`, `write_sha256_manifest`. | [`SPEC-PIPETWIN-V2.3-FINAL`](../specs/spec_pipetwin_v2_3_final.md) |
| [`benchmark_viz.py`](../kaggle/lib/pipetwin_train/benchmark_viz.py) | `2,453` | Publication figures (`fig01`–`fig06` PNG + PDF), 5 `booktabs` LaTeX tables, `master_leaderboard.csv`, `master_scorecard.json`, `master_predictions.parquet`, and JSONL telemetry. Key entrypoints: `generate_final_benchmark_artifacts`, `run_final_multi_arch_benchmark`. | [`SPEC-PIPETWIN-V2.3-FINAL`](../specs/spec_pipetwin_v2_3_final.md) |

### 1.1 `kaggle/lib/pipetwin_train/calibration_bench/`

| Module | Lines | Key Classes & Functions (Verified) | Docs & Specs |
|---|---:|---|---|
| [`__init__.py`](../kaggle/lib/pipetwin_train/calibration_bench/__init__.py) | `111` | Exports `BENCHMARK_SUITES`, `CALIBRATOR_REGISTRY`, `DEFAULT_METHOD_IDS`, `LEADERBOARD_COLUMNS`, all `M0`–`M7` + `M6_huber` + `M6_iukf` classes, and Phase A/B/C runner functions. | [`SPEC-CAL-BENCH-V1.0`](../specs/spec_calibration_bench_v1.md) |
| [`calibrators.py`](../kaggle/lib/pipetwin_train/calibration_bench/calibrators.py) | `2,350` | Classes: `CalibrationStepResult`, `BaseOnlineCalibrator`, `LBFGSBaselineCalibrator` (`M0`), `LBFGSUnconstrained48hCalibrator` (`M1`), `BatchedLMStaticCalibrator` (`M2`), `BatchedLMFisherCalibrator` (`M3`), `BatchedLMExtendedWindowCalibrator` (`M4`), `BatchedLMHuberCalibrator` (`M5`), `UKFSigmaPointCalibrator` (`M6`), `HuberUKFSigmaPointCalibrator` (`M6_huber`), `IteratedHuberUKFCalibrator` (`M6_iukf`), `HybridPhysicsWarmLMCalibrator` (`M7`). Functions: `compute_cm_and_diff`, `forward_p_ends_truncated`, `predict_calibrated_horizon`, `smooth_sigmoid_map_weights`, `clip_symmetric_eigenvalues`, `estimate_physics_warm_start`, `normalize_method_id`, `build_calibrator`. | [Progression Report](pipetwin_v4_1_progression_report.md) |
| [`diagnostics.py`](../kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py) | `1,834` | Functions: `load_split_scenarios`, `select_test_cal_80`, `load_benchmark_suites`, `run_d1_optimality_gap`, `run_d2_film_sensitivity_audit`, `inspect_physics_l_grad_mask`, `run_d3_steady_tail_forensics`, `run_d4_crlb_observability_floor`, `run_d5_cusum_audit`, `run_phase_a_diagnostics`. | [Calibration Bench v1 Report](calibration_bench_v1_report.md) |
| [`reporting.py`](../kaggle/lib/pipetwin_train/calibration_bench/reporting.py) | `204` | Functions: `export_leaderboard_csv`, `format_leaderboard_table`, `export_benchmark_artifacts`. | [`SPEC-CAL-BENCH-V1.0`](../specs/spec_calibration_bench_v1.md) |
| [`runner.py`](../kaggle/lib/pipetwin_train/calibration_bench/runner.py) | `1,910` | Functions: `discover_frozen_stage_b_artifacts`, `load_frozen_surrogate`, `load_weymouth_rmse_by_split`, `evaluate_oracle_suites`, `evaluate_calibrator_on_suite`, `evaluate_decision_gate`, `run_calibration_benchmark`. | [Remediation v2.2 Report](surrogate_calib_remediation_v2_2_report.md) |

---

## 2. `kaggle/kernels/` & `kaggle/datasets/`

Operational runbook: [`kaggle/README.md`](../kaggle/README.md).

| Kernel / Manifest Directory | Kaggle Slug / Purpose | Entry Script & Config |
|---|---|---|
| [`kaggle/kernels/hpo_pi_gru/`](../kaggle/kernels/hpo_pi_gru/run.py) | `pipetwin-v4-1-hpo-pi-gru` (Stage-A HPO, `GPU T4 x2`) | [`run.py`](../kaggle/kernels/hpo_pi_gru/run.py) · [`kernel-metadata.json`](../kaggle/kernels/hpo_pi_gru/kernel-metadata.json) |
| [`kaggle/kernels/hpo_pi_lstm/`](../kaggle/kernels/hpo_pi_lstm/run.py) | `pipetwin-v4-1-hpo-pi-lstm` (Stage-A HPO, `GPU T4 x2`) | [`run.py`](../kaggle/kernels/hpo_pi_lstm/run.py) · [`kernel-metadata.json`](../kaggle/kernels/hpo_pi_lstm/kernel-metadata.json) |
| [`kaggle/kernels/hpo_fno_film/`](../kaggle/kernels/hpo_fno_film/run.py) | `pipetwin-v4-1-hpo-fno-film` (Stage-A HPO, `GPU T4 x2`) | [`run.py`](../kaggle/kernels/hpo_fno_film/run.py) · [`kernel-metadata.json`](../kaggle/kernels/hpo_fno_film/kernel-metadata.json) |
| [`kaggle/kernels/hpo_transformer/`](../kaggle/kernels/hpo_transformer/run.py) | `pipetwin-v4-1-hpo-transformer` (Stage-A HPO, `GPU T4 x2`) | [`run.py`](../kaggle/kernels/hpo_transformer/run.py) · [`kernel-metadata.json`](../kaggle/kernels/hpo_transformer/kernel-metadata.json) |
| [`kaggle/kernels/train_pi_gru/`](../kaggle/kernels/train_pi_gru/run.py) | `pipetwin-v4-1-train-pi-gru` (Stage-B DDP + MHE) | [`run.py`](../kaggle/kernels/train_pi_gru/run.py) · [`best_hparams_pi_gru.json`](../kaggle/kernels/train_pi_gru/best_hparams_pi_gru.json) · [`kernel-metadata.json`](../kaggle/kernels/train_pi_gru/kernel-metadata.json) |
| [`kaggle/kernels/train_pi_lstm/`](../kaggle/kernels/train_pi_lstm/run.py) | `pipetwin-v4-1-train-pi-lstm` (Stage-B DDP + MHE) | [`run.py`](../kaggle/kernels/train_pi_lstm/run.py) · [`kernel-metadata.json`](../kaggle/kernels/train_pi_lstm/kernel-metadata.json) |
| [`kaggle/kernels/train_fno_film/`](../kaggle/kernels/train_fno_film/run.py) | `pipetwin-v4-1-train-fno-film` (Stage-B DDP + MHE) | [`run.py`](../kaggle/kernels/train_fno_film/run.py) · [`kernel-metadata.json`](../kaggle/kernels/train_fno_film/kernel-metadata.json) |
| [`kaggle/kernels/train_transformer/`](../kaggle/kernels/train_transformer/run.py) | `pipetwin-v4-1-train-transformer` (Stage-B DDP + MHE) | [`run.py`](../kaggle/kernels/train_transformer/run.py) · [`kernel-metadata.json`](../kaggle/kernels/train_transformer/kernel-metadata.json) |
| [`kaggle/kernels/bench_calibration_pi_gru/`](../kaggle/kernels/bench_calibration_pi_gru/script.py) | `pipetwin-v4-1-bench-calibration-pi-gru` (240-scen, 10-method arena) | [`script.py`](../kaggle/kernels/bench_calibration_pi_gru/script.py) · [`kernel-metadata.json`](../kaggle/kernels/bench_calibration_pi_gru/kernel-metadata.json) |
| [`kaggle/kernels/bench_final_multi_arch/`](../kaggle/kernels/bench_final_multi_arch/script.py) | `pipetwin-v4-1-bench-final-multi-arch` (Unified 4-arch suite) | [`script.py`](../kaggle/kernels/bench_final_multi_arch/script.py) · [`kernel-metadata.json`](../kaggle/kernels/bench_final_multi_arch/kernel-metadata.json) |
| [`kaggle/datasets/`](../kaggle/datasets/prod8k_scada_metadata.json) | Private Kaggle Dataset manifests (`prod8k_scada` / `prod8k_clean`) | [`prod8k_scada_metadata.json`](../kaggle/datasets/prod8k_scada_metadata.json) · [`prod8k_clean_metadata.json`](../kaggle/datasets/prod8k_clean_metadata.json) |

---

## 3. `scripts/` Operational & Verification Automation

| Script | Lines | Key Functions / CLI Purpose | Governing Spec |
|---|---:|---|---|
| [`run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) | `295` | 7-stage dyadic 8,192-scenario Phase-1 + dual Phase-2 + 12-gate audit + sealing + `dist_kaggle/` export. | [`SPEC-OPS-8K-V1.0`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md) |
| [`prod8k_ops.py`](../scripts/prod8k_ops.py) | `910` | `locate_locked_pvt_asset`, `emit_scaling_views`, `extract_gate_c4_rmse_table`, `emit_handoff_manifest`, `write_sha256sums`, `write_tree_sha256sums`, `export_kaggle_dataset`. | [`SPEC-OPS-8K-V1.0`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md) |
| [`push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) | `550` | Idempotent uploader for `dist_kaggle/`, `pipetwin-train-lib`, and all 10 kernels under `kaggle/kernels/` (temp-dir `<KAGGLE_USERNAME>` substitution & self-chaining). | [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md) |
| [`pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh) | `406` | Pulls Stage-B outputs into `data/projections_prod/eval_runs/<slug>/` and validates `predictions_eval.parquet` (`sml-predictions-eval-v4.1`). | [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md) |
| [`run_calibration_bench.py`](../scripts/run_calibration_bench.py) | `174` | Local CPU/GPU wrapper for `run_calibration_benchmark` (`--smoke`, `--methods`, `--max-scenarios`). | [`SPEC-CAL-BENCH-V1.0`](../specs/spec_calibration_bench_v1.md) |
| [`run_final_benchmark_suite.py`](../scripts/run_final_benchmark_suite.py) | `147` | Local CLI mirror for `run_final_multi_arch_benchmark` across all 4 Stage-B architectures. | [`SPEC-PIPETWIN-V2.3-FINAL`](../specs/spec_pipetwin_v2_3_final.md) |
| [`run_engine_benchmarks.py`](../scripts/run_engine_benchmarks.py) | `2,839` | 5-gate Engine V&V suite (`run_benchmark_1_grid_convergence` .. `run_benchmark_5_thermal_fidelity`) & figure generation. | [Benchmarks & Assurance](benchmarks_and_assurance.md) |
| [`verify_release.py`](../scripts/verify_release.py) | `1,587` | Release verification gates `run_gate_r1` (zero-leak), `run_gate_r2` (regression & linepack invariance), `run_gate_r3` (`<= 5 MiB`, notebooks, Markdown links), `run_gate_r4`. | [`SPEC-REL-V4.1`](../specs/spec_release_cleanup_anonymization_v1.md) |

---

## 4. `tests/kaggle/` Verification Matrix

Reference guide: [Testing Reference](testing/README.md).

| Test File | Lines | Verified Test Functions | Coverage |
|---|---:|---|---|
| [`test_kaggle_pipeline_smoke.py`](../tests/kaggle/test_kaggle_pipeline_smoke.py) | `1,490` | `test_metadata_manifests_valid`, `test_synthetic_projection_fallback_hermetic`, `test_lib_cpu_dry_run`, `test_watchdog_and_telemetry_mock` | `K-01`–`K-05` hermetic CPU smoke & telemetry |
| [`test_kaggle_v2_patches.py`](../tests/kaggle/test_kaggle_v2_patches.py) | `620` | `test_option_a_eos_loss_math_and_fp16_safety`, `test_dual_worker_journal_storage_zero_duplicate_trials`, `test_graceful_export_when_one_worker_fails`, `test_pi_gru_stage_b_trial06_option_a_dry_run`, `test_release_gates_r1_r3_hygiene` | `K-06`–`K-09` Option A EOS & JournalStorage HPO |
| [`test_ddp_hotfix_v2_1.py`](../tests/kaggle/test_ddp_hotfix_v2_1.py) | `743` | `test_ddp_uneven_batch_lockstep_termination`, `test_ddp_asymmetric_steady_mask_lgrad_no_desync`, `test_fresh_start_clears_stale_state_and_syncs_early_stop`, `test_release_gates_r1_r3_v2_1_hygiene` | `K-10`–`K-13` DDP lockstep & `fresh_start` |
| [`test_calibration_bench.py`](../tests/kaggle/test_calibration_bench.py) | `531` | `test_truncated_rollout_exact_prefix_parity`, `test_batched_lm_jacobian_and_step_sanity`, `test_fisher_arrival_cost_observability_gating`, `test_ukf_and_huber_calibrators_smoke`, `test_release_gate_r1_zero_leaks_and_manifests` | `C-01`–`C-05` calibration arena & 1-ULP FD parity |
| [`test_remediation_v2_2.py`](../tests/kaggle/test_remediation_v2_2.py) | `632` | `test_drift_boundary_debiasing_exact_linearity_and_t0_continuity`, `test_hist_flow_dropout_train_only_behavior`, `test_l_grad_per_timestep_future_calm_mask`, `test_m6_huber_ukf_outlier_immunity`, `test_ar1_prewhitened_cusum_low_far_and_high_tpr`, `test_release_gates_r1_r3_v2_2` | `R-01`–`R-06` `v2.2` remediation matrix |
| [`test_v2_3_mass_skip_and_final_bench.py`](../tests/kaggle/test_v2_3_mass_skip_and_final_bench.py) | `919` | `test_barotropic_mass_skip_exact_eta_drift_and_parity`, `test_hist_dp_jitter_and_dropout_train_only`, `test_m6_iukf_convergence_and_latency`, `test_dual_timescale_cusum_low_far_and_temp_tpr`, `test_final_multi_arch_viz_and_latex_export_smoke`, `test_release_gates_r1_r3_v2_3` | `R-07`–`R-12` `v2.3` mass skip, `M6_iukf`, EWMA-CUSUM & viz |

---

## 5. Core Upstream Subsystems

- **Physics Engine ([`engine/`](../engine/)):** [Engine Reference](engine/README.md) — `simulation.py`, `transient_kernels.py`, `steady_state.py`, `properties.py`, `friction.py`, `thermal_model.py`, `geo_kc_calibration.py`, `PVT_lookup*.py`.
- **Physics Pool & ML Factory ([`data_generation/`](../data_generation/)):** [Data Generation Reference](data_generation/README.md) · [ML & Analysis Reference](ml_and_analysis/README.md) — `cli.py`, `runner.py`, `sampling.py`, `modal.py`, `prepare_ml.py`, `baselines.py`, `qa_audit.py`.
- **Visual EDA & QA Studio ([`eda_studio/`](../eda_studio/)):** [EDA Studio Guide](eda_studio_guide.md) — `app.py`, `cli.py`, `io_layer.py`, `diagnostics.py`, `plots.py`, `pages_impl/*.py`.
- **Benchmarks & Repository Gates ([`benchmarks/`](../benchmarks/)):** [Benchmarks Overview](benchmarks/README.md) · [Repository Layout](repository/layout.md) · [`validate_repo.py`](../validate_repo.py).

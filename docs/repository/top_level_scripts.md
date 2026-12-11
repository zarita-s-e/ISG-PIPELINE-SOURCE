---
id: REF-REPO-TOP-LEVEL-SCRIPTS
title: "Top-Level Scripts, Validation Suite, Active scripts/ Utilities & Archived Runners"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/benchmark
aliases:
  - "Top-Level Scripts & Runners"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "validate_repo.py"
  - "pytest.ini"
  - "scripts/run_prod_8k_local.sh"
  - "scripts/prod8k_ops.py"
  - "scripts/push_kaggle_assets.sh"
  - "scripts/pull_kaggle_results.sh"
  - "scripts/run_calibration_bench.py"
  - "scripts/run_final_benchmark_suite.py"
  - "scripts/run_engine_benchmarks.py"
  - "scripts/verify_release.py"
---

# Top-Level Scripts, Validation Suite, Active `scripts/` Utilities & Archived Runners

This document provides a complete reference for repository-root validation utilities (`validate_repo.py`, `pytest.ini`), active operational and verification scripts under [`scripts/`](../../scripts/), the companion notebook under [`notebooks/`](../../notebooks/), and archived legacy runners under [`archive/`](../../archive/README.md).

---

## 1. `validate_repo.py` & `pytest.ini` — Non-Intrusive Validation & Test Configuration

### 1.1 `validate_repo.py`

- **Path:** [`validate_repo.py`](../../validate_repo.py)
- **Invocation:**
  ```bash
  ./venv/bin/python validate_repo.py [--skip-pytest] [--skip-e2e]
  ```
- **CLI Flags:**

  | Flag | Meaning |
  |---|---|
  | `--skip-pytest` | Skip executing the headless `pytest` unit/integration suite |
  | `--skip-e2e` | Skip the isolated `tempfile.TemporaryDirectory()` end-to-end simulation/ML/QA smoke test |

- **Validation Stages (`main`):**
  1. **`check_data_and_models()`:** Verifies required keys in [`configs/simulation_config.json`](../../configs/simulation_config.json), loads [`data/elevation_profile.csv`](../../data/elevation_profile.csv) (`x`, `z` schema), reads the anonymized SCADA dataset ([`data/scada_transient_317h.csv`](../../data/scada_transient_317h.csv)), deserializes [`data/temperature_shape_model.pkl`](../../data/temperature_shape_model.pkl) via `joblib.load` and evaluates at $s = 0.5$, and loads the 50×50 CoolProp `.npz` table (`P_grid`, `T_grid`, `rho_grid`, `drho_dp_grid`, `viscosity_grid`, `z_factor_grid`).
  2. **`check_structured_files_and_scripts()`:** Parses every `.json`, `.yaml`/`.yml`, and `.ipynb` file across the repository (excluding `venv/`, `.git/`, caches) and runs `bash -n` syntax checks on shell scripts.
  3. **`check_markdown_links()`:** Strips fenced/inline code blocks and verifies that every relative file link across [`README.md`](../../README.md), [`AGENTS.md`](../../AGENTS.md), and `docs/**/*.md` resolves on disk.
  4. **`run_pytest_suite()`:** Executes `./venv/bin/python -m pytest -q` with `MPLBACKEND=Agg`.
  5. **`run_e2e_smoke()`:** Inside an isolated `tempfile.TemporaryDirectory(prefix="pipetwin_validate_")`, runs:
     - Engine `solve_steady_state` (`fixed_mass_flow=False`) + a 600 s transient `run_pipeline_simulation` run, checking finite pressures, flows, and linepack.
     - 1-scenario Phase 1 generation (`_sample_scenarios` → `run_single_scenario` → `validate_result` → `save_trajectory` → `ManifestManager.flush`) → Phase 2 ML preparation (`run_prepare_ml`) → `qa_analysis.run_qa` (zero `P0` failures) → `extract_stats.compute_ml_stats`.
  6. **Config Immutability & Hygiene Check:** Snapshots SHA-256 digests of `configs/simulation_config.json` and `lookup_tables/geo_kc_calibration_result.html` plus root directory entries before running any checks and verifies identical hashes and zero leftover temp files afterward.

### 1.2 `pytest.ini`

- **Path:** [`pytest.ini`](../../pytest.ini)
- **Settings:**
  - `testpaths = tests data_generation/tests` — discovers both root engine/pipeline/EDA/benchmark/release-gate tests and Phase 1/Phase 2 data-generation tests from a single `pytest` invocation.
  - `norecursedirs = venv docs docs_legacy misc lookup_tables data .*` — prevents test collection from walking virtualenvs, archived scripts in `misc/`, or dataset folders.
  - `addopts = -p no:cacheprovider` — avoids writing `.pytest_cache/` directories during test runs.

---

## 2. Active Operational & Verification Utilities (`scripts/`)

All active v4.1 / `pipetwin_train v2.4.0` production, Kaggle orchestration, benchmarking, and release-gate workflows live under `scripts/` and are run from the repository root:

| Script | Role & Governing Spec | Key Subcommands / CLI Flags |
|---|---|---|
| [`scripts/run_prod_8k_local.sh`](../../scripts/run_prod_8k_local.sh) | 7-stage dyadic `8,192`-scenario Phase-1 + dual Phase-2 (`modal_scada`, `modal_clean`) + `--production` 12-gate audit + immutable sealing + `dist_kaggle/` export ([`SPEC-OPS-8K-V1.0`](../../specs/spec_prod_8k_pipeline_colab_eda_v1.md)) | `--preflight-only`, `--help` |
| [`scripts/prod8k_ops.py`](../../scripts/prod8k_ops.py) | Production 8k helper library & CLI ([`SPEC-OPS-8K-V1.0`](../../specs/spec_prod_8k_pipeline_colab_eda_v1.md)) | `emit-views`, `locate-pvt`, `export-kaggle-dataset`, `emit-manifest` |
| [`scripts/push_kaggle_assets.sh`](../../scripts/push_kaggle_assets.sh) | Idempotent Kaggle uploader for `dist_kaggle/`, `pipetwin-train-lib`, and all 10 `kaggle/kernels/` manifests using temp-dir `<KAGGLE_USERNAME>` substitution ([`SPEC-KAGGLE-TRAIN-V1.0`](../../specs/spec_kaggle_training_v1.md)) | `--user`, `--dry-run`, `--only-lib`, `--only-kernels`, `--only-datasets`, `--enable-self-chain`, `--include-clean`, `--kernel`, `--no-run`, `--accelerator` |
| [`scripts/pull_kaggle_results.sh`](../../scripts/pull_kaggle_results.sh) | Downloads completed Kaggle kernel outputs into `data/projections_prod/eval_runs/<slug>/` and validates the 10-column `predictions_eval.parquet` schema (`sml-predictions-eval-v4.1`) + `eval_scorecard.json` | `<kernel-slug>`, `--user`, `--dest`, `--dry-run`, `--verify-only` |
| [`scripts/run_calibration_bench.py`](../../scripts/run_calibration_bench.py) | Local CPU/GPU CLI wrapper for `run_calibration_benchmark` (`D-1`..`D-5` forensic diagnostics & `M0`–`M7`, `M6_huber`, `M6_iukf` calibration arena; [`SPEC-CAL-BENCH-V1.0`](../../specs/spec_calibration_bench_v1.md)) | `--projection-dir`, `--runs-dir`, `--checkpoint`, `--methods`, `--smoke`, `--max-scenarios`, `--require-gpu` |
| [`scripts/run_final_benchmark_suite.py`](../../scripts/run_final_benchmark_suite.py) | Local CLI mirror for `run_final_multi_arch_benchmark` across `pi_gru`, `pi_lstm`, `fno_film`, and `transformer`, exporting `master_leaderboard.csv`, `master_scorecard.json`, `master_predictions.parquet`, `fig01`–`fig06` (PNG/PDF), and `booktabs` LaTeX tables ([`SPEC-PIPETWIN-V2.3-FINAL`](../../specs/spec_pipetwin_v2_3_final.md)) | `--projection-dir`, `--input-root`, `--arch-dir`, `--output-dir`, `--smoke`, `--max-scenarios`, `--require-gpu` |
| [`scripts/run_engine_benchmarks.py`](../../scripts/run_engine_benchmarks.py) | Reproducible 5-gate Engine & Thermal V&V runner writing [`benchmarks/engine_vv_report.json`](../../benchmarks/engine_vv_report.json) and diagnostic figures ([Benchmarks & Assurance](../benchmarks_and_assurance.md)) | Run headlessly with `MPLBACKEND=Agg ./venv/bin/python scripts/run_engine_benchmarks.py` |
| [`scripts/verify_release.py`](../../scripts/verify_release.py) | Automated 4-gate release verifier: Gate R-1 zero-leak anonymization scanner (exit `2`), Gate R-2 core `pytest` + `validate_repo.py` + `26,777.2 t` linepack invariance, Gate R-3 `<= 5 MiB` cap / notebook AST / Markdown links / GUI exclusion, Gate R-4 git audit ([`SPEC-REL-V4.1`](../../specs/spec_release_cleanup_anonymization_v1.md)) | `--strict`, `--skip-tests`, `--check-git-history`, `--json-out` |

---

## 3. Active Companion Notebook (`notebooks/`)

- **[`notebooks/colab_gpu_train_benchmark_v4_1.ipynb`](../../notebooks/colab_gpu_train_benchmark_v4_1.ipynb):** Active companion Google Colab GPU solver scaling & surrogate benchmark notebook (validated by `scripts/verify_release.py` Gate R-3 `nbformat` v4 + AST checks). The legacy 12-cell Colab HPO notebook (`colab_gpu_train_hpo_v4_1.ipynb`) has been archived under `archive/legacy_notebooks/` and superseded by the modular 10-kernel Kaggle suite ([`kaggle/README.md`](../../kaggle/README.md)).

---

## 4. Archived Legacy Scripts & Notebooks (`archive/legacy_scripts/`, `archive/legacy_notebooks/`)

Pre-v4 root runners, Google Drive zip exporters, exploratory notebooks, and the superseded v4.1 Colab HPO notebook were moved out of the repository root into `archive/` (see the complete provenance table in [`archive/README.md`](../../archive/README.md)).

### 4.1 `archive/legacy_scripts/extract_stats.py` — Legacy Phase 2 ML Dataset Summary Utility

- **Path:** [`archive/legacy_scripts/extract_stats.py`](../../archive/legacy_scripts/extract_stats.py) (also see [`docs/ml_and_analysis/extract_stats.md`](../ml_and_analysis/extract_stats.md)).
- **Superseded By:** [`eda_studio/diagnostics.py`](../../eda_studio/diagnostics.py) and `data_generation/` QA diagnostics (retained for backward compatibility with legacy pipeline tests).
- **Invocation:**
  ```bash
  ./venv/bin/python archive/legacy_scripts/extract_stats.py [--ml-dir dataset_output_ml]
  ```
- **Public API:**
  - `compute_ml_stats(ml_dir: str | Path) -> Dict[str, Any]` — reads `<ml_dir>/ml_manifest.parquet` and `<ml_dir>/*/windows/*.parquet` via `pathlib.Path`, strips the `_windows.parquet` suffix to resolve `scenario_id` → `scenario_family`, and returns `manifest_families`, `total_windows`, `windows_by_family`, `windows_by_split`, `total_rows`, `rows_by_family`, `rows_by_split`, and `window_schema`.
  - `main(argv=None) -> int` — parses `--ml-dir` (default `"dataset_output_ml"`). Prints an informational message and exits `0` if `<ml_dir>/ml_manifest.parquet` is absent.

### 4.2 `archive/legacy_scripts/export_to_gdrive.py` — Legacy Dataset Archiver & Google Drive Exporter

- **Path:** [`archive/legacy_scripts/export_to_gdrive.py`](../../archive/legacy_scripts/export_to_gdrive.py) (96 lines).
- **Superseded By:** [`scripts/prod8k_ops.py`](../../scripts/prod8k_ops.py) (`export-kaggle-dataset` SHA-256 staging into `dist_kaggle/`) and [`scripts/push_kaggle_assets.sh`](../../scripts/push_kaggle_assets.sh).
- **Functions:** `create_dataset_zips(sim_dir, ml_dir, output_zip_dir)` (`PipeTwin_Dataset_Physics.zip` / `PipeTwin_Dataset_ML_Ready.zip` into gitignored `kaggle_zips/`) and `export_to_google_drive(gdrive_target_folder, zip_dir)` (mounted Drive → PyDrive2 → Rclone → local print fallback).

### 4.3 Archived Legacy Shell Execution Scripts (`archive/legacy_scripts/*.sh`)

| Archived Script | Original Role | Active Replacement |
|---|---|---|
| [`archive/legacy_scripts/run_pipeline.sh`](../../archive/legacy_scripts/run_pipeline.sh) | Pre-v4.1 local Phase-1 (`data_generation/configs/simulation.yaml`) + Phase-2 (`ml_prep.yaml`) bash wrapper | [`scripts/run_prod_8k_local.sh`](../../scripts/run_prod_8k_local.sh) & `configs/{dg,prepare}_v4_1_*.yaml` |
| [`archive/legacy_scripts/run_kaggle.sh`](../../archive/legacy_scripts/run_kaggle.sh) | Pre-v4.1 combined Kaggle/Colab Phase-1 + Phase-2 bash runner | [`scripts/push_kaggle_assets.sh`](../../scripts/push_kaggle_assets.sh) & [`kaggle/README.md`](../../kaggle/README.md) |
| [`archive/legacy_scripts/run_generation_full.sh`](../../archive/legacy_scripts/run_generation_full.sh) | Pre-v4.1 Phase-1 CLI flag reference template (`--dry-run`, `--resume`, `--overwrite`, etc.) | [`scripts/run_prod_8k_local.sh`](../../scripts/run_prod_8k_local.sh) & `python -m data_generation --help` |

### 4.4 Archived Legacy Notebooks (`archive/legacy_notebooks/` & `archive/legacy_scripts/`)

- **[`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../../archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb):** Superseded 12-cell Google Colab GPU training & Optuna HPO notebook (`SPEC-COLAB-TRAIN-HPO-V1.0`), regression-tested by [`tests/notebooks/test_colab_train_hpo_notebook.py`](../../tests/notebooks/test_colab_train_hpo_notebook.py) and replaced by [`kaggle/README.md`](../../kaggle/README.md).
- **[`archive/legacy_scripts/kaggle_notebook.ipynb`](../../archive/legacy_scripts/kaggle_notebook.ipynb):** Legacy 5-cell Colab/Kaggle launcher wrapping `run_kaggle.sh`.
- **[`archive/legacy_scripts/colab_solver_benchmark.ipynb`](../../archive/legacy_scripts/colab_solver_benchmark.ipynb), [`colab_scada_accuracy_benchmark.ipynb`](../../archive/legacy_scripts/colab_scada_accuracy_benchmark.ipynb), [`colab_sim_config_perf.ipynb`](../../archive/legacy_scripts/colab_sim_config_perf.ipynb):** Legacy Colab benchmark notebooks superseded by [`benchmarks/run_benchmarks.py`](../../benchmarks/run_benchmarks.py), [`benchmarks/scada_accuracy.py`](../../benchmarks/scada_accuracy.py), and [`benchmarks/run_sim_config_perf.py`](../../benchmarks/run_sim_config_perf.py).
- **[`archive/legacy_scripts/preprocessing_data.ipynb`](../../archive/legacy_scripts/preprocessing_data.ipynb):** Historical SCADA sorting/unit-conversion scratchpad superseded by [`data/scada_transient_317h.csv`](../../data/scada_transient_317h.csv).
- **[`archive/legacy_scripts/ss.ipynb`](../../archive/legacy_scripts/ss.ipynb):** Historical steady-state notebook documenting the 13-knot `scipy.interpolate.PchipInterpolator` provenance of [`data/temperature_shape_model.pkl`](../../data/temperature_shape_model.pkl) and `build_heos_mix_string`, later modularized into [`engine/steady_state.py`](../../engine/steady_state.py) and [`engine/PVT_lookup_multicomponent.py`](../../engine/PVT_lookup_multicomponent.py).

---
id: ARCHIVE-PROVENANCE-MANIFEST
title: "PipeTwin-450 Repository Archive & Provenance Manifest"
type: archive
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/superseded
up: "[[00_MOC_PipeTwin_450]]"
---

# PipeTwin-450 Repository Archive & Provenance Manifest

**Author:** Phd. PE. S. E. ZARITA

This directory preserves sanitized, non-production legacy runner scripts, superseded specifications/guides, implementation logs, and notebooks retained for historical reproducibility while keeping the repository root focused on the active **PipeTwin-450** v4.1 / `pipetwin_train` v2.4.0 codebase (`engine/`, `benchmarks/`, `data_generation/`, `eda_studio/`, `kaggle/`, `scripts/`, `configs/`, `docs/`, `specs/`).

For active usage, see the root [README.md](../README.md).

---

## 1. Provenance Manifest

Every tracked artifact under `archive/` is cataloged below with its original repository path, archival date, reason for archiving, and relative link to its active replacement.

| Archived File | Original Path | Archive Date | Reason for Archiving | Active Replacement |
|---|---|---|---|---|
| [spec_colab_training_hpo_v1.md](specs_superseded/spec_colab_training_hpo_v1.md) | `specs/spec_colab_training_hpo_v1.md` | 2026-12-11 | Superseded by modular Kaggle Dual-T4 training, HPO, DDP & MHE package (`SPEC-KAGGLE-TRAIN-V1.0`) | [`specs/spec_kaggle_training_v1.md`](../specs/spec_kaggle_training_v1.md) |
| [colab_training_guide.md](reports_legacy/colab_training_guide.md) | `docs/colab_training_guide.md` | 2026-12-11 | Superseded by unattended Kaggle GPU T4 x2 training & orchestration guide | [`docs/kaggle_training_guide.md`](../docs/kaggle_training_guide.md) |
| [calibration_bench_v1_implementation_logs.txt](reports_legacy/calibration_bench_v1_implementation_logs.txt) | `docs/calibration_bench_v1_implementation_logs.txt` | 2026-12-11 | Raw v2.4.0 calibration bench execution log consolidated into the formal benchmark report | [`docs/calibration_bench_v1_report.md`](../docs/calibration_bench_v1_report.md) |
| [colab_gpu_train_hpo_v4_1.ipynb](legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb) | `notebooks/colab_gpu_train_hpo_v4_1.ipynb` | 2026-12-05 | Legacy 12-cell self-contained Colab HPO notebook superseded by modular `pipetwin_train` & 8 Kaggle kernels | [`kaggle/README.md`](../kaggle/README.md) |
| [export_to_gdrive.py](legacy_scripts/export_to_gdrive.py) | `export_to_gdrive.py` | 2026-12-05 | Pre-v4.1 zip & Google Drive exporter superseded by tar-sharded production handoff ops | [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py) |
| [extract_stats.py](legacy_scripts/extract_stats.py) | `extract_stats.py` | 2026-12-05 | Legacy Phase-2 `ml_manifest.parquet` statistics script superseded by `data_generation` & `eda_studio` diagnostics | [`eda_studio/diagnostics.py`](../eda_studio/diagnostics.py) |
| [run_generation_full.sh](legacy_scripts/run_generation_full.sh) | `run_generation_full.sh` | 2026-12-05 | Pre-v4.1 Phase-1 CLI wrapper superseded by v4.1 configs and production local runner | [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) |
| [run_kaggle.sh](legacy_scripts/run_kaggle.sh) | `run_kaggle.sh` | 2026-12-05 | Pre-v4.1 Kaggle/Colab combined runner superseded by Kaggle dataset/kernel push & pull automation | [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) |
| [run_pipeline.sh](legacy_scripts/run_pipeline.sh) | `run_pipeline.sh` | 2026-12-05 | Pre-v4.1 local Phase-1 + Phase-2 bash wrapper superseded by v4.1 production pipeline script | [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) |
| [kaggle_notebook.ipynb](legacy_scripts/kaggle_notebook.ipynb) | `kaggle_notebook.ipynb` | 2026-12-05 | Pre-v4.1 Kaggle wrapper notebook superseded by modular Kaggle training & HPO kernels | [`kaggle/README.md`](../kaggle/README.md) |
| [colab_solver_benchmark.ipynb](legacy_scripts/colab_solver_benchmark.ipynb) | `colab_solver_benchmark.ipynb` | 2026-12-05 | Legacy Colab solver benchmark notebook superseded by unified benchmark runner | [`benchmarks/run_benchmarks.py`](../benchmarks/run_benchmarks.py) |
| [colab_scada_accuracy_benchmark.ipynb](legacy_scripts/colab_scada_accuracy_benchmark.ipynb) | `colab_scada_accuracy_benchmark.ipynb` | 2026-12-05 | Legacy Colab SCADA accuracy notebook superseded by standalone benchmark module | [`benchmarks/scada_accuracy.py`](../benchmarks/scada_accuracy.py) |
| [colab_sim_config_perf.ipynb](legacy_scripts/colab_sim_config_perf.ipynb) | `colab_sim_config_perf.ipynb` | 2026-12-05 | Legacy Colab GPU throughput notebook superseded by benchmark suite script | [`benchmarks/run_sim_config_perf.py`](../benchmarks/run_sim_config_perf.py) |
| [preprocessing_data.ipynb](legacy_scripts/preprocessing_data.ipynb) | `preprocessing_data.ipynb` | 2026-12-05 | Early SCADA sorting/unit-conversion scratchpad superseded by canonical anonymized dataset | [`data/scada_transient_317h.csv`](../data/scada_transient_317h.csv) |
| [ss.ipynb](legacy_scripts/ss.ipynb) | `ss.ipynb` | 2026-12-05 | Early steady-state profile & shape-model notebook superseded by steady-state solver module | [`engine/steady_state.py`](../engine/steady_state.py) |

---

## 2. Archived Superseded Specifications & Legacy Reports (`archive/specs_superseded/`, `archive/reports_legacy/`)

- **Superseded Specifications (`archive/specs_superseded/`):** [`spec_colab_training_hpo_v1.md`](specs_superseded/spec_colab_training_hpo_v1.md) (`SPEC-COLAB-TRAIN-HPO-V1.0`), retained for historical reference alongside [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md).
- **Legacy Guides & Consolidated Logs (`archive/reports_legacy/`):** [`colab_training_guide.md`](reports_legacy/colab_training_guide.md) (superseded by [`docs/kaggle_training_guide.md`](../docs/kaggle_training_guide.md)) and [`calibration_bench_v1_implementation_logs.txt`](reports_legacy/calibration_bench_v1_implementation_logs.txt) (summarized in [`docs/calibration_bench_v1_report.md`](../docs/calibration_bench_v1_report.md)).

---

## 3. Archived Legacy v4.1 Notebooks (`archive/legacy_notebooks/`)

| File | Category | Purpose & Status |
|---|---|---|
| [colab_gpu_train_hpo_v4_1.ipynb](legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb) | Legacy Colab HPO Notebook | Self-contained 12-cell Google Colab GPU training, Optuna HPO, Online MHE & Two-Layer CUSUM notebook (`SPEC-COLAB-TRAIN-HPO-V1.0`). Superseded by the modular Kaggle `GPU T4 x2` package (`kaggle/lib/pipetwin_train/`) and 8 queueable kernels (`kaggle/kernels/`, [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md)). Regression-tested by `tests/notebooks/test_colab_train_hpo_notebook.py`. |

---

## 4. Archived Legacy v3.x Scripts & Notebooks (`archive/legacy_scripts/`)

All tracked files below have been anonymized for public release (all outputs stripped from notebooks; embedded base64 payloads removed; zero station/enterprise identifiers or workstation paths).

| File | Category | Purpose & Status |
|---|---|---|
| [export_to_gdrive.py](legacy_scripts/export_to_gdrive.py) | Legacy Cloud Export | Pre-v4.1 zip & Google Drive / PyDrive2 / Rclone exporter for `dataset_output` and `dataset_output_ml`. Superseded by `scripts/prod8k_ops.py` tar-sharding workflow. |
| [extract_stats.py](legacy_scripts/extract_stats.py) | Legacy Dataset Stats | Computes Phase-2 `ml_manifest.parquet` scenario-family and sliding-window statistics (`compute_ml_stats`, CLI `main`). Retained for backward compatibility with legacy pipeline tests. |
| [run_generation_full.sh](legacy_scripts/run_generation_full.sh) | Legacy Shell Runner | Illustrative pre-v4.1 Phase-1 CLI invocation wrapper for `data_generation/configs/simulation.yaml`. Superseded by `configs/dg_v4_1_*.yaml` and `scripts/run_prod_8k_local.sh`. |
| [run_kaggle.sh](legacy_scripts/run_kaggle.sh) | Legacy Shell Runner | Pre-v4.1 Kaggle / Colab combined Phase-1 + Phase-2 bash runner. |
| [run_pipeline.sh](legacy_scripts/run_pipeline.sh) | Legacy Shell Runner | Pre-v4.1 local Phase-1 + Phase-2 bash wrapper. |
| [kaggle_notebook.ipynb](legacy_scripts/kaggle_notebook.ipynb) | Legacy Cloud Notebook | Pre-v4.1 Kaggle/Colab execution wrapper calling `run_kaggle.sh`. |
| [colab_solver_benchmark.ipynb](legacy_scripts/colab_solver_benchmark.ipynb) | Legacy Benchmark Notebook | Turnkey Colab GPU/CPU solver benchmark notebook (Experiments 1–5) exercising `benchmarks/`. Validated by `tests/test_benchmarks.py`. |
| [colab_scada_accuracy_benchmark.ipynb](legacy_scripts/colab_scada_accuracy_benchmark.ipynb) | Legacy Benchmark Notebook | Colab SCADA accuracy & UQ benchmark notebook against [scada_transient_317h.csv](../data/scada_transient_317h.csv) (embedded base64 bundle stripped; boots directly from repository). |
| [colab_sim_config_perf.ipynb](legacy_scripts/colab_sim_config_perf.ipynb) | Legacy Benchmark Notebook | Colab GPU throughput benchmark notebook for [simulation_config.json](../configs/simulation_config.json) (embedded base64 bundle stripped; boots directly from repository). |
| [preprocessing_data.ipynb](legacy_scripts/preprocessing_data.ipynb) | Exploratory Notebook | Early SCADA CSV sorting and flow-unit preprocessing scratchpad (outputs stripped). |
| [ss.ipynb](legacy_scripts/ss.ipynb) | Exploratory Notebook | Early steady-state profile visualization, HEOS CoolProp verification, and PCHIP shape-model fitting (`data/temperature_shape_model.pkl`) against [elevation_profile.csv](../data/elevation_profile.csv) (outputs stripped). |

---

## 5. Purged Non-Publishable Artifacts (Removed from Version Control)

To keep the repository lean (every tracked file strictly below 5 MiB) and free of proprietary or auto-generated artifacts, the following categories were removed from git tracking and added to [`.gitignore`](../.gitignore):

- **Proprietary branding & watermark images:** Corporate watermark PNGs removed.
- **Raw timestamped SCADA CSVs (`data/`):** Calendar-dated plant exports removed and replaced by the anonymized elapsed-hour benchmark file [scada_transient_317h.csv](../data/scada_transient_317h.csv) (`TIME_H` in `0.0..370.0 h`, raw numeric values preserved, LF endings).
- **Pre-generated Plotly HTML dumps (`lookup_tables/*.html`):** 33 HTML files (~152 MiB total) untracked and gitignored; the compact CoolProp lookup table [gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz](../lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz) remains tracked and regenerates plots on demand.
- **Legacy sample dataset runs (`data/fsm_test/`):** Obsolete pre-v4 schema Parquet run removed and gitignored alongside `data/*_run*/`, `data/validation_run_cfg/`, `data/physics_pool*/`, and `data/projections*/`.
- **Pre-modularization scratch files & survey drawings (`misc/`):** Destructive one-off refactoring scripts, obsolete monolithic prototypes, legacy HTML calibration dumps, and proprietary engineering alignment drawings/archives (`Elevation Survey/`) permanently removed.

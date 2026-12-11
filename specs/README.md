---
id: SPECS-INDEX
title: "PipeTwin-450 Engineering Specifications Index"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
aliases:
  - "Specifications Index"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "scripts/verify_release.py"
  - "kaggle/lib/pipetwin_train/__init__.py"
---

# PipeTwin-450 Engineering Specifications (`specs/`)

**Author:** Phd. PE. S. E. ZARITA  
**Release:** `v4.1.0` (`PipeTwin-450`) · `pipetwin_train v2.4.0`

This directory contains the active, code-verified engineering specifications governing **PipeTwin-450**'s Physics Pool factory, Visual EDA & QA Studio, 8k dyadic local production & Kaggle dataset handoff pipeline, modular Kaggle Dual-T4 GPU surrogate training / HPO / Online MHE framework, online calibration benchmark & remediation series, and public open-source release anonymization gates. Superseded specifications are preserved under [`archive/specs_superseded/`](../archive/README.md).

---

## 1. Active & Superseded Specification Matrix

| Spec ID | Specification File | Status | Scope | Governing Report / Guide | Primary Code & Tests |
|---|---|---|---|---|---|
| `SPEC-DG-V4.1` | [`spec_data_generation_v4_1.md`](spec_data_generation_v4_1.md) | **Active** | Decoupled Phase-1 Physics Pool (scrambled Sobol-2$^m$, 7-D hypercube $\Omega$, 3 OOD packs, GL-16 dual mass conservation), Phase-2 38-mode DST-I disposable projections, Virtual SCADA framing, and 12-gate `ISO/IEC 5259-2:2024` QA audit | [Data Generation Guide](../docs/data_generation_guide.md) · [Pilot-128 Benchmarks](../docs/dg_v4_1_benchmarks_and_logs.md) | `data_generation/`, `configs/dg_v4_1_*.yaml`, `configs/prepare_v4_1_*.yaml`, `tests/data_generation/` |
| `SPEC-EDA-V1.0` | [`spec_eda_qa_studio_v1.md`](spec_eda_qa_studio_v1.md) | **Active** | Local-first Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena workbench (`pipepool-studio`), zero-copy PyArrow row-group I/O, bounded caching, and Pydantic config validation | [EDA Studio Guide](../docs/eda_studio_guide.md) | `eda_studio/`, `tests/eda_studio/` |
| `SPEC-OPS-8K-V1.0` | [`spec_prod_8k_pipeline_colab_eda_v1.md`](spec_prod_8k_pipeline_colab_eda_v1.md) | **Active** | 7-stage dyadic 8,192-scenario local production runner, cumulative scaling views (`2k`/`4k`/`8k`), dual `modal_scada` / `modal_clean` compilation with bounded RSS backpressure, read-only sealing, SHA-256 `dist_kaggle/` dataset export, and EDA Studio arena integration | [Prod-8k Generation Report](../docs/prod_8k_generation_report.md) | `scripts/run_prod_8k_local.sh`, `scripts/prod8k_ops.py`, `configs/dg_v4_1_prod8k_*.yaml`, `tests/test_prod_8k_ops_spec.py` |
| `SPEC-KAGGLE-TRAIN-V1.0` | [`spec_kaggle_training_v1.md`](spec_kaggle_training_v1.md) | **Active** | Modular Kaggle `GPU T4 x2` surrogate training (`pipetwin-train-lib`), queueable HPO & Stage-B DDP kernels (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`), SQLite-WAL parallel Optuna, dual-layer persistence, `10.5 h` watchdog, webhook telemetry (`ntfy.sh`/Telegram), L-BFGS Online MHE, Two-Layer CUSUM, and `push`/`pull` CLI orchestration | [Kaggle Training Guide](../docs/kaggle_training_guide.md) | `kaggle/`, `scripts/push_kaggle_assets.sh`, `scripts/pull_kaggle_results.sh`, `tests/kaggle/` |
| `SPEC-CAL-BENCH-V1.0` | [`spec_calibration_bench_v1.md`](spec_calibration_bench_v1.md) | **Active** | Zero-retraining Phase A forensic error attribution (`D-1`..`D-5`), Phase B online calibration arena (`M0`..`M7` including Batched LM, Recursive Fisher, Huber IRLS, UKF, Physics-Warm Hybrid), and Phase C quantitative Project-Direction Decision Gate (`PATH_1`..`PATH_4`) | [Calibration Bench `v1.0` Report](../docs/calibration_bench_v1_report.md) | `kaggle/lib/pipetwin_train/calibration_bench/`, `kaggle/kernels/bench_calibration_pi_gru/`, `scripts/run_calibration_bench.py`, `tests/kaggle/test_calibration_bench.py` |
| `SPEC-SURROGATE-CALIB-V2.2` | [`spec_surrogate_calib_remediation_v2_2.md`](spec_surrogate_calib_remediation_v2_2.md) | **Active (`v2.3.0`)** | Surrogate physics-conditioning & online calibration remediation (`PATH_3` boundary de-biasing + `X_hist` flow dropout, `PATH_2` per-timestep future-calm `L_grad` mask, `M6_huber` UKF, AR(1)-prewhitened `TwoLayerCUSUM`, calibrated-origin & relative-linepack reporting) | [Remediation `v2.2` Report](../docs/surrogate_calib_remediation_v2_2_report.md) | `kaggle/lib/pipetwin_train/{models,physics,engine,mhe_eval}.py`, `kaggle/lib/pipetwin_train/calibration_bench/`, `tests/kaggle/test_remediation_v2_2.py` |
| `SPEC-PIPETWIN-V2.3-FINAL` | [`spec_pipetwin_v2_3_final.md`](spec_pipetwin_v2_3_final.md) | **Active (`v2.4.0`)** | Analytical cumulative barotropic mass-balance skip (`BasePipelineSurrogate`), roughness FiLM authority (`hist_flow_drop_prob=0.45`, `hist_dp_jitter_std=0.05`), Iterated Huber-UKF (`M6_iukf`), dual-timescale AR(1)-CUSUM + 24h EWMA, settled-origin gates, structured JSONL telemetry, and unified 4-architecture Kaggle benchmark & 300-DPI / LaTeX publication suite (`pipetwin-v4-1-bench-final-multi-arch`) | [Progression Report (`v1.0–v2.3`)](../docs/pipetwin_v4_1_progression_report.md) · [v2.4 Architecture](../docs/architecture_and_methodology.md) | `kaggle/lib/pipetwin_train/{models,engine,hpo_runner,telemetry,mhe_eval,benchmark_viz}.py`, `kaggle/lib/pipetwin_train/calibration_bench/`, `kaggle/kernels/bench_final_multi_arch/`, `scripts/run_final_benchmark_suite.py`, `tests/kaggle/test_v2_3_mass_skip_and_final_bench.py` |
| `SPEC-REL-V4.1` | [`spec_release_cleanup_anonymization_v1.md`](spec_release_cleanup_anonymization_v1.md) | **Active** | Public release repository hygiene, zero-leak station/enterprise anonymization preserving Algerian Sahara physical context and author attribution (`Phd. PE. S. E. ZARITA`), anonymized `data/scada_transient_317h.csv` & `data/elevation_profile.csv`, legacy archival, and automated R-1..R-4 verification gates | [Benchmarks & Assurance](../docs/benchmarks_and_assurance.md) · [Archive Manifest](../archive/README.md) | `scripts/verify_release.py`, `tests/test_release_gates.py`, `README.md`, `AGENTS.md`, `LICENSE`, `pyproject.toml`, `docs/` |
| `SPEC-COLAB-TRAIN-HPO-V1.0` | [`spec_colab_training_hpo_v1.md`](../archive/specs_superseded/spec_colab_training_hpo_v1.md) | **Superseded** | *Superseded by `SPEC-KAGGLE-TRAIN-V1.0`:* Legacy self-contained Google Colab GPU training & Optuna HPO notebook specification | [Legacy Colab Guide](../archive/reports_legacy/colab_training_guide.md) | `archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`, `notebooks/colab_gpu_train_benchmark_v4_1.ipynb`, `tests/notebooks/` |

---

## 2. Companion Documentation

- Master Obsidian Vault Hub: [`docs/00_MOC_PipeTwin_450.md`](../docs/00_MOC_PipeTwin_450.md)
- Public project landing page: [`README.md`](../README.md)
- Developer & coding agent orientation: [`AGENTS.md`](../AGENTS.md)
- Publishable guides & module reference index: [`docs/INDEX.md`](../docs/INDEX.md)
- Consolidated quantitative assurance scorecard: [`docs/benchmarks_and_assurance.md`](../docs/benchmarks_and_assurance.md)

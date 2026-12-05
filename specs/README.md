# PipeTwin-450 Engineering Specifications (`specs/`)

**Author:** Phd. PE. S. E. ZARITA  
**Release:** `v4.1.0` (`PipeTwin-450`)

This directory contains the active, code-verified `v4.1` engineering specifications governing **PipeTwin-450**'s Physics Pool factory, Visual EDA & QA Studio, 8k dyadic local production & Kaggle dataset handoff pipeline, modular Kaggle Dual-T4 GPU surrogate training / HPO / Online MHE framework, and public open-source release anonymization gates (plus the superseded legacy Colab HPO spec for historical traceability).

| Spec ID | File | Scope | Primary Code & Tests |
|---|---|---|---|
| `SPEC-DG-V4.1` | [`spec_data_generation_v4_1.md`](spec_data_generation_v4_1.md) | Decoupled Phase-1 Physics Pool (scrambled Sobol-2$^m$, 7-D hypercube $\Omega$, 3 OOD packs, GL-16 dual mass conservation), Phase-2 38-mode DST-I disposable projections, Virtual SCADA framing, and 12-gate `ISO/IEC 5259-2:2024` QA audit | `data_generation/`, `configs/dg_v4_1_*.yaml`, `configs/prepare_v4_1_*.yaml`, `tests/data_generation/` |
| `SPEC-EDA-V1.0` | [`spec_eda_qa_studio_v1.md`](spec_eda_qa_studio_v1.md) | Local-first Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena workbench (`pipepool-studio`), zero-copy PyArrow row-group I/O, bounded caching, and Pydantic config validation | `eda_studio/`, `tests/eda_studio/` |
| `SPEC-OPS-8K-V1.0` | [`spec_prod_8k_pipeline_colab_eda_v1.md`](spec_prod_8k_pipeline_colab_eda_v1.md) | 7-stage dyadic 8,192-scenario local production runner, cumulative scaling views (`2k`/`4k`/`8k`), dual `modal_scada` / `modal_clean` compilation with bounded RSS backpressure, read-only sealing, SHA-256 `dist_kaggle/` dataset export, and EDA Studio arena integration | `scripts/run_prod_8k_local.sh`, `scripts/prod8k_ops.py`, `configs/dg_v4_1_prod8k_*.yaml`, `tests/test_prod_8k_ops_spec.py` |
| `SPEC-KAGGLE-TRAIN-V1.0` | [`spec_kaggle_training_v1.md`](spec_kaggle_training_v1.md) | **Active:** Modular Kaggle `GPU T4 x2` surrogate training (`pipetwin-train-lib`), 8 queueable HPO & Stage-B DDP kernels (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`), SQLite-WAL parallel Optuna, dual-layer persistence, `10.5 h` watchdog, webhook telemetry (`ntfy.sh`/Telegram), L-BFGS Online MHE, Two-Layer CUSUM, and `push`/`pull` CLI orchestration | `kaggle/`, `scripts/push_kaggle_assets.sh`, `scripts/pull_kaggle_results.sh`, `tests/kaggle/` |
| `SPEC-COLAB-TRAIN-HPO-V1.0` | [`spec_colab_training_hpo_v1.md`](spec_colab_training_hpo_v1.md) | *Superseded by `SPEC-KAGGLE-TRAIN-V1.0`:* Legacy self-contained Google Colab GPU training & Optuna HPO notebook specification | `archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`, `notebooks/colab_gpu_train_benchmark_v4_1.ipynb`, `tests/notebooks/` |
| `SPEC-REL-V4.1` | [`spec_release_cleanup_anonymization_v1.md`](spec_release_cleanup_anonymization_v1.md) | Public release repository hygiene, zero-leak station/enterprise anonymization preserving Algerian Sahara physical context and author attribution (`Phd. PE. S. E. ZARITA`), anonymized `data/scada_transient_317h.csv` & `data/elevation_profile.csv`, legacy archival, and automated R-1..R-4 verification gates | `scripts/verify_release.py`, `tests/test_release_gates.py`, `README.md`, `AGENTS.md`, `LICENSE`, `pyproject.toml`, `docs/` |

---

## Companion Documentation

- Public project landing page: [`README.md`](../README.md)
- Developer & coding agent orientation: [`AGENTS.md`](../AGENTS.md)
- Publishable guides & module reference index: [`docs/INDEX.md`](../docs/INDEX.md)
- Consolidated quantitative assurance scorecard: [`docs/benchmarks_and_assurance.md`](../docs/benchmarks_and_assurance.md)

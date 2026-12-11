---
id: GUIDE-KAGGLE-TRAIN-V1.0
title: "Kaggle Dual-T4 GPU Surrogate Training, Parallel Optuna HPO & Online MHE Guide"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/training
  - pipetwin/architecture
  - pipetwin/calibration
  - pipetwin/fdi
aliases:
  - "Kaggle Training Guide"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/__init__.py"
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "kaggle/lib/pipetwin_train/engine.py"
  - "kaggle/lib/pipetwin_train/hpo_runner.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "kaggle/lib/pipetwin_train/benchmark_viz.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/"
  - "scripts/run_prod_8k_local.sh"
  - "scripts/push_kaggle_assets.sh"
  - "scripts/pull_kaggle_results.sh"
  - "scripts/run_calibration_bench.py"
  - "scripts/run_final_benchmark_suite.py"
---

# Kaggle Dual-T4 GPU Surrogate Training, Parallel Optuna HPO & Online MHE Guide

**Author:** Phd. PE. S. E. ZARITA  
**Package & Kernels:** [`kaggle/README.md`](../kaggle/README.md) · [`kaggle/lib/pipetwin_train/`](../kaggle/lib/pipetwin_train/__init__.py) (`v2.4.0`) · `kaggle/kernels/` (`10` queueable kernels)  
**Orchestration & Benchmark Scripts:** [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) · [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) · [`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh) · [`scripts/run_calibration_bench.py`](../scripts/run_calibration_bench.py) · [`scripts/run_final_benchmark_suite.py`](../scripts/run_final_benchmark_suite.py)  
**Companion Methodology & Reports:** [`docs/architecture_and_methodology.md`](architecture_and_methodology.md) · [`docs/pipetwin_v4_1_progression_report.md`](pipetwin_v4_1_progression_report.md)  
**Specifications:** [`specs/spec_pipetwin_v2_3_final.md`](../specs/spec_pipetwin_v2_3_final.md) · [`specs/spec_kaggle_training_v1.md`](../specs/spec_kaggle_training_v1.md) · [`specs/spec_calibration_bench_v1.md`](../specs/spec_calibration_bench_v1.md) · [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md)

---

## 1. Modular Kaggle `GPU T4 x2` Architecture (`pipetwin_train v2.4.0`)

**PipeTwin-450** replaces interactive single-GPU Google Colab sessions (legacy notebook archived at [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb)) with an unattended, queueable **Kaggle `GPU T4 x2`** pipeline built around three pillars:

1. **Direct Local-SSD Private Datasets (Zero Drive FUSE or `.tar` Extraction):** Audited Prod-8k Phase-2 projections are exported once into `dist_kaggle/prod8k_scada/` (and optionally `dist_kaggle/prod8k_clean/`) and mounted directly as private Kaggle Datasets under `/kaggle/input/pipetwin-v4-1-prod8k-scada/`.
2. **Single-Source Shared Python Package (`pipetwin-train-lib v2.4.0`):** Located in [`kaggle/lib/pipetwin_train/`](../kaggle/lib/pipetwin_train/__init__.py), providing:
   - PyTorch Parquet shard loaders & train-only normalizer ([`data_loader.py`](../kaggle/lib/pipetwin_train/data_loader.py)),
   - Strict-`float32` GERG-2008 `TorchPVTTable`, frozen 38-mode `DSTIReconstructor`, Option A `relative_m0` EOS loss (`eos_rel_tol=0.02`), and per-timestep future-calm `L_grad` (`l_grad_flow_tol_kg_s=0.25`) ([`physics.py`](../kaggle/lib/pipetwin_train/physics.py)),
   - Four $\theta$-conditioned surrogate architectures (`PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`) under [`BasePipelineSurrogate`](../kaggle/lib/pipetwin_train/models.py) with **Analytical Barotropic Mass-Balance Skip** (`barotropic_mass_skip=True`), **Boundary De-Biasing** (`drift_debias_boundary=True`), and training-only lookback regularization (`hist_flow_drop_prob=0.45`, `hist_dp_jitter_std=0.05`),
   - Dual-layer checkpoint persistence (`persistence.py`), zero-SDK webhook + JSONL telemetry (`telemetry.py`), FP16 Dual-T4 DDP training engine + `10.5 h` watchdog (`engine.py`),
   - Parallel `JournalStorage` Optuna HPO (`hpo_runner.py`),
   - Online MHE & Dual-Timescale AR(1)-CUSUM + `24 h` EWMA FDI (`mhe_eval.py`, default calibrator `M6_iukf`),
   - 10-method Online Calibration Arena & `D-1`..`D-5` forensic diagnostics ([`calibration_bench/`](../kaggle/lib/pipetwin_train/calibration_bench/__init__.py)), and
   - Multi-architecture benchmarking, 300-DPI PNG/PDF plots, `booktabs` LaTeX tables, and SHA-256 export ([`benchmark_viz.py`](../kaggle/lib/pipetwin_train/benchmark_viz.py)).
3. **10 Thin Queueable Kernels (`kaggle/kernels/`):** Four Stage-A parallel Optuna HPO kernels (`hpo_*`), four Stage-B Dual-T4 DDP training + 5-split MHE/FDI kernels (`train_*`), one 240-scenario calibration arena kernel (`bench_calibration_pi_gru`), and one unified multi-architecture publication kernel (`bench_final_multi_arch`).

---

## 2. End-to-End Local-to-Kaggle Workflow

### Step 1 — Generate, Audit, Seal & Export Prod-8k Datasets Locally

Run the 7-stage local production runner ([`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh)):

```bash
./scripts/run_prod_8k_local.sh --preflight-only
./scripts/run_prod_8k_local.sh
```

Stage 7 calls [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py) `export-kaggle-dataset` to populate `dist_kaggle/prod8k_scada/` and `dist_kaggle/prod8k_clean/` with:
- `pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_{scada,clean}/` (`shards/`, `normalization.json`, `modal_basis.npz`, `prepare_card.json`, `qa_report.json`)
- `gerg2008_pvt_50x50_<sha8>.npz` (locked GERG-2008 bilinear PVT lookup table)
- `prod8k_handoff_manifest.json` & `sha256sums.txt` (verified via `sha256sum -c`)
- `dataset-metadata.json` (private Kaggle Dataset manifest)

### Step 2 — Push Datasets, Library & 10 Kernels to Kaggle

Configure Kaggle CLI authentication (`~/.kaggle/kaggle.json`) and push assets idempotently with [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh):

```bash
# Preview staged manifests without network calls
bash scripts/push_kaggle_assets.sh --user <kaggle_username> --dry-run

# Push prod8k_scada dataset, pipetwin-train-lib v2.4.0, and all 10 kernels
bash scripts/push_kaggle_assets.sh --user <kaggle_username>

# Subsequent library-only update or v2+ self-chained resume push
bash scripts/push_kaggle_assets.sh --user <kaggle_username> --only-lib
bash scripts/push_kaggle_assets.sh --user <kaggle_username> --only-kernels --enable-self-chain
```

Select **`GPU T4 x2`** in the Kaggle kernel accelerator settings for training/HPO kernels (and `GPU T4` or `GPU T4 x2` for benchmark kernels) and attach optional Kaggle Secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`, optional `HF_TOKEN`/`HF_REPO_ID`, `NTFY_TOPIC_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) — see [`kaggle/README.md`](../kaggle/README.md) for the full secrets and queue runbook.

### Step 3 — 10-Kernel Pipeline (`Stage-A HPO` → `Stage-B DDP` → `Calibration & Multi-Arch Suites`)

| Role | Kernel Directory | Kaggle Kernel Slug | Entry |
|---|---|---|---|
| Stage-A HPO (`pi_gru`) | `kaggle/kernels/hpo_pi_gru/` | `pipetwin-v4-1-hpo-pi-gru` | [`run.py`](../kaggle/kernels/hpo_pi_gru/run.py) |
| Stage-A HPO (`pi_lstm`) | `kaggle/kernels/hpo_pi_lstm/` | `pipetwin-v4-1-hpo-pi-lstm` | [`run.py`](../kaggle/kernels/hpo_pi_lstm/run.py) |
| Stage-A HPO (`fno_film`) | `kaggle/kernels/hpo_fno_film/` | `pipetwin-v4-1-hpo-fno-film` | [`run.py`](../kaggle/kernels/hpo_fno_film/run.py) |
| Stage-A HPO (`transformer`) | `kaggle/kernels/hpo_transformer/` | `pipetwin-v4-1-hpo-transformer` | [`run.py`](../kaggle/kernels/hpo_transformer/run.py) |
| Stage-B Train + MHE (`pi_gru`) | `kaggle/kernels/train_pi_gru/` | `pipetwin-v4-1-train-pi-gru` | [`run.py`](../kaggle/kernels/train_pi_gru/run.py) |
| Stage-B Train + MHE (`pi_lstm`) | `kaggle/kernels/train_pi_lstm/` | `pipetwin-v4-1-train-pi-lstm` | [`run.py`](../kaggle/kernels/train_pi_lstm/run.py) |
| Stage-B Train + MHE (`fno_film`) | `kaggle/kernels/train_fno_film/` | `pipetwin-v4-1-train-fno-film` | [`run.py`](../kaggle/kernels/train_fno_film/run.py) |
| Stage-B Train + MHE (`transformer`) | `kaggle/kernels/train_transformer/` | `pipetwin-v4-1-train-transformer` | [`run.py`](../kaggle/kernels/train_transformer/run.py) |
| 240-Scenario Calibration Arena | `kaggle/kernels/bench_calibration_pi_gru/` | `pipetwin-v4-1-bench-calibration-pi-gru` | [`script.py`](../kaggle/kernels/bench_calibration_pi_gru/script.py) |
| 4-Arch Final Benchmark & Export | `kaggle/kernels/bench_final_multi_arch/` | `pipetwin-v4-1-bench-final-multi-arch` | [`script.py`](../kaggle/kernels/bench_final_multi_arch/script.py) |

- **Stage A (Parallel `JournalStorage` Optuna HPO):** Spawns two parallel Optuna workers pinned to `cuda:0` and `cuda:1` sharing an append-only `JournalStorage` (`JournalFileBackend` at `optuna_<arch>.log`, with pure-`sqlite3` WAL fallback `optuna_<arch>.db` only when `optuna` is absent), training on a deterministic class-stratified `50%` subset (`val` = `100%`) across `12` trials (`2` seeded defaults + `10` TPE), `18` max epochs, `HyperbandPruner(min_resource=6, max_resource=18, reduction_factor=3)`, and accelerated warmup (`e_start=3, e_ramp=5`), exporting `best_hparams.json`.
- **Stage B (Full DDP Training, `M6_iukf` MHE & Dual-Timescale FDI):** Runs PyTorch `DistributedDataParallel` (`nccl`) across `2x T4` (`batch_size=256/GPU` = `512` effective) with FP16 AMP (`GradScaler`) on `100%` of training windows for up to `80` epochs (`patience=12`, standard `e_start=5, e_ramp=10` warmup; [`train_pi_gru/best_hparams_pi_gru.json`](../kaggle/kernels/train_pi_gru/best_hparams_pi_gru.json) locks `fresh_start=True` with `warmup_e_start=3, warmup_e_ramp=5`), keeping `TorchPVTTable`, `DSTIReconstructor`, `PhysicsInformedLoss`, `_compute_barotropic_skip`, and online calibration strictly in `float32`. Stage-B automatically evaluates all 5 splits (`val`, `test`, `ood_v4_0_amplitude`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot`) and runs frozen-surrogate `M6_iukf` MHE (`PIPETWIN_MHE_CALIBRATOR="M6_iukf"`, `M5` fallback) + Dual-Timescale AR(1)-CUSUM (`h=6.75`) + `24 h` EWMA (`ewma_lambda=0.08`) fault isolation.
- **Stage C1 (`bench_calibration_pi_gru` / [`scripts/run_calibration_bench.py`](../scripts/run_calibration_bench.py)):** Zero-retraining Phase A forensic diagnostics (`D-1`..`D-5`), Phase B `10`-method (`M0`–`M7`, `M6_huber`, `M6_iukf`) × `3`-suite (`test_cal_80`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot` = `240` scenarios, `1,440` windows/method) arena, and Phase C Go-To-Wave-2 decision gate.
- **Stage C2 (`bench_final_multi_arch` / [`scripts/run_final_benchmark_suite.py`](../scripts/run_final_benchmark_suite.py)):** Mounts all four Stage-B outputs and runs [`benchmark_viz.py`](../kaggle/lib/pipetwin_train/benchmark_viz.py) across 6 pillars to export `master_leaderboard.csv`, `master_scorecard.json`, `master_predictions.parquet`, `figures_300dpi/fig01..fig06.{png,pdf}`, `latex_tables/tab_*.tex`, and `structured_logs/{events.jsonl,run_manifest.json,sha256_manifest.txt}`.
- **Dual-Layer Persistence & `10.5 h` Watchdog:** Automatically restores newer checkpoints from `/kaggle/input/<slug>/` (Layer 1) and private Kaggle Dataset / Hugging Face Hub mirror (Layer 2). At `10.5 h` elapsed wall time, `WatchdogTimer` flushes checkpoints, syncs `ArtifactMirror`, dispatches a `WATCHDOG_PAUSED` webhook alert, and exits cleanly with status `0` so Kaggle commits `/kaggle/working/`.
- **Asynchronous Telemetry:** Sends compact Session Start, Progress Heartbeat (every trial in Stage-A; every `5` epochs in Stage-B), and Terminal Event (`COMPLETED`, `WATCHDOG_PAUSED`, `ERROR`) notifications via `ntfy.sh` and/or Telegram using stdlib `urllib.request`, alongside machine-parseable `structured_logs/events.jsonl`.

---

## 3. Verified `v2.3` Benchmarks (`PI-GRU v2.3` on Kaggle `GPU T4 x2`)

Full tables, CRLB curves, and horizon-by-horizon proofs live in [`docs/pipetwin_v4_1_progression_report.md`](pipetwin_v4_1_progression_report.md):

- **Stage-B Forward Physics (`best_epoch = 78`, `best_j_hpo = 0.1062`):**
  - `test` (`7,344` windows): overall **`0.0244 bar`** (`steady_state = 0.0236 bar`, linepack RMSE **`55.3 t`** / `0.290%`), beating `causal_steady_weymouth` (`1.3538 bar`) by **`55.5×`** (`test_cal_80` settled oracle **`0.0233 bar`**).
  - Unseen OOD: `ood_v4_0_amplitude = 0.0258 bar`, `ood_v4_0_corner_mhe = 0.0637 bar`, `ood_v4_0_functional_zeroshot = 0.0628 bar`.
- **Phase A `D-2` Conservation & Authority (`passed = True`):** $\eta_{\text{drift}} = \mathbf{0.994}$ at both `48 h` (`0.9938`) and `168 h` (`0.9937`), $\eta_\alpha = \mathbf{0.759}$ (`100%` sign), calm-step $k_c$ leakage = **`0.00211`**.
- **Phase B `M6_iukf` Online Calibration (`240` Scenarios on Tesla T4):** `warm_p50 = 12.9 ms` (`100%` convergence), `test_cal_80` settled `RMSE_settled = 0.0780 bar`, `aMAE = 0.0441`, `kMAE = 0.0071`, `dMAE = 0.0602 kg/s`.
- **Phase A/B `D-5` Dual-Timescale FDI (`AR(1)-CUSUM h=6.75 + 24 h EWMA`):** `FAR/30d = 0.19` (`1.25%` clean freeze rate), fault TPR = **`100.0%` (`step_meter_bias`) / `96.25%` (`stuck_pressure`) / `98.75%` (`stuck_temperature`)**.

---

## 4. Pull Results & Inspect in Local EDA Studio Tab 5

Download any completed Stage-B or benchmark kernel output directly into `data/projections_prod/eval_runs/<slug>/` and validate its 10-column PyArrow schema (`predictions_eval.parquet`) and `eval_scorecard.json`:

```bash
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --user <kaggle_username>
```

You can also run the calibration arena or multi-architecture publication suite locally against downloaded runs:

```bash
./venv/bin/python scripts/run_calibration_bench.py \
    --runs-dir data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-gru \
    --output-dir runs/calibration_bench_smoke --smoke

./venv/bin/python scripts/run_final_benchmark_suite.py \
    --input-root data/projections_prod/eval_runs \
    --output-dir runs/final_benchmark --smoke
```

Then launch [`eda_studio/`](../eda_studio/cli.py) (see [`docs/eda_studio_guide.md`](eda_studio_guide.md)):

```bash
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool_prod \
    --projections-dir data/projections_prod \
    --default-view pool-v4.1-prod-8k
```

Open View 4 → **Causal baseline arena & GPU surrogate predictions**: downloaded `eval_runs/<slug>/predictions_eval.parquet` (or `master_predictions.parquet`) and sibling `eval_scorecard.json` files are auto-discovered and selectable immediately for split-by-regime comparisons against Gate C.4 causal baselines (`persistence`, `damped_linear_extrap`, `causal_steady_weymouth`), `M6_iukf` parameter recovery MAE, and live 168 h forecast overlays.

---

## 5. Offline CPU Verification Suite (`30` Tests Across `6` Modules)

Run the complete hermetic Kaggle verification suite locally on CPU before pushing `pipetwin-train-lib`:

```bash
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/kaggle/ -v
```

This runs all **`30` tests across `6` modules** (`test_calibration_bench.py`, `test_ddp_hotfix_v2_1.py`, `test_kaggle_pipeline_smoke.py`, `test_kaggle_v2_patches.py`, `test_remediation_v2_2.py`, and `test_v2_3_mass_skip_and_final_bench.py`), covering `K-01`–`K-13`, `C-01`–`C-05`, and `R-01`–`R-12`.

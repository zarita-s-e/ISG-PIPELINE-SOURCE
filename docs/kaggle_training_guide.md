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
aliases:
  - "Kaggle Training Guide"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/engine.py"
  - "kaggle/lib/pipetwin_train/hpo_runner.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "scripts/run_prod_8k_local.sh"
  - "scripts/push_kaggle_assets.sh"
  - "scripts/pull_kaggle_results.sh"
---

# Kaggle Dual-T4 GPU Surrogate Training, Parallel Optuna HPO & Online MHE Guide

**Author:** Phd. PE. S. E. ZARITA  
**Package & Kernels:** [`kaggle/README.md`](../kaggle/README.md) · `kaggle/lib/pipetwin_train/` · `kaggle/kernels/`  
**Orchestration Scripts:** [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) · [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) · [`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh)  
**Specifications:** [`specs/spec_kaggle_training_v1.md`](../specs/spec_kaggle_training_v1.md) · [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md)

---

## 1. Modular Kaggle `GPU T4 x2` Architecture

**PipeTwin-450** replaces interactive single-GPU Google Colab sessions (legacy notebook archived at [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb)) with an unattended, queueable **Kaggle `GPU T4 x2`** pipeline built around three pillars:

1. **Direct Local-SSD Private Datasets (Zero Drive FUSE or `.tar` Extraction):** Audited Prod-8k Phase-2 projections are exported once into `dist_kaggle/prod8k_scada/` (and optionally `dist_kaggle/prod8k_clean/`) and mounted directly as private Kaggle Datasets under `/kaggle/input/pipetwin-v4-1-prod8k-scada/`.
2. **Single-Source Shared Python Package (`pipetwin-train-lib`):** All PyTorch data loaders (`data_loader.py`), strict-`float32` GERG-2008 PVT & frozen 38-mode DST-I physics (`physics.py`), four $\theta$-conditioned surrogate architectures (`models.py`), dual-layer checkpoint persistence (`persistence.py`), zero-SDK webhook telemetry (`telemetry.py`), FP16 Dual-T4 DDP training engine + `10.5 h` watchdog (`engine.py`), parallel SQLite-WAL Optuna HPO (`hpo_runner.py`), and frozen-surrogate L-BFGS MHE + Two-Layer CUSUM evaluation (`mhe_eval.py`) live in `kaggle/lib/pipetwin_train/`.
3. **8 Thin Queueable Kernels (`kaggle/kernels/`):** Four Stage-A parallel Optuna HPO kernels (`pipetwin-v4-1-hpo-<arch>`) and four Stage-B Dual-T4 DDP training + 5-split MHE evaluation kernels (`pipetwin-v4-1-train-<arch>`).

---

## 2. End-to-End Local-to-Kaggle Workflow

### Step 1 — Generate, Audit, Seal & Export Prod-8k Datasets Locally

Run the 7-stage local production runner ([`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh)):

```bash
./scripts/run_prod_8k_local.sh --preflight-only
./scripts/run_prod_8k_local.sh
```

Stage 7 calls `scripts/prod8k_ops.py export-kaggle-dataset` to populate `dist_kaggle/prod8k_scada/` and `dist_kaggle/prod8k_clean/` with:
- `pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_{scada,clean}/` (`shards/`, `normalization.json`, `modal_basis.npz`, `prepare_card.json`, `qa_report.json`)
- `gerg2008_pvt_50x50_<sha8>.npz` (locked GERG-2008 bilinear PVT lookup table)
- `prod8k_handoff_manifest.json` & `sha256sums.txt` (verified via `sha256sum -c`)
- `dataset-metadata.json` (private Kaggle Dataset manifest)

### Step 2 — Push Datasets, Library & 8 Kernels to Kaggle

Configure Kaggle CLI authentication (`~/.kaggle/kaggle.json`) and push assets idempotently with [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh):

```bash
# Preview staged manifests without network calls
bash scripts/push_kaggle_assets.sh --user <kaggle_username> --dry-run

# Push prod8k_scada dataset, pipetwin-train-lib package, and all 8 kernels
bash scripts/push_kaggle_assets.sh --user <kaggle_username>

# Subsequent library-only update or v2+ self-chained resume push
bash scripts/push_kaggle_assets.sh --user <kaggle_username> --only-lib
bash scripts/push_kaggle_assets.sh --user <kaggle_username> --only-kernels --enable-self-chain
```

Select **`GPU T4 x2`** in the Kaggle kernel accelerator settings and attach optional Kaggle Secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`, optional `HF_TOKEN`/`HF_REPO_ID`, `NTFY_TOPIC_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) — see [`kaggle/README.md`](../kaggle/README.md) for the full secrets and queue runbook.

### Step 3 — Stage-A Parallel Optuna HPO & Stage-B Dual-T4 DDP Training

| Architecture | Stage-A HPO Kernel Slug | Stage-B Train + MHE Kernel Slug |
|---|---|---|
| `pi_gru` (`PIGRU`) | `pipetwin-v4-1-hpo-pi-gru` | `pipetwin-v4-1-train-pi-gru` |
| `pi_lstm` (`PILSTM`) | `pipetwin-v4-1-hpo-pi-lstm` | `pipetwin-v4-1-train-pi-lstm` |
| `fno_film` (`FNOFiLM`) | `pipetwin-v4-1-hpo-fno-film` | `pipetwin-v4-1-train-fno-film` |
| `transformer` (`PipelineTransformer`) | `pipetwin-v4-1-hpo-transformer` | `pipetwin-v4-1-train-transformer` |

- **Stage A (Parallel Optuna HPO):** Spawns two parallel Optuna workers pinned to `cuda:0` and `cuda:1` sharing a SQLite WAL database (`optuna_<arch>.db`), training on a deterministic class-stratified `50%` subset (`val` = `100%`) across `12` trials (`2` seeded defaults + `10` TPE), `18` max epochs, `HyperbandPruner(min_resource=4, max_resource=18, reduction_factor=3)`, and accelerated warmup (`e_start=3, e_ramp=5`), exporting `best_hparams.json`.
- **Stage B (Full Training & 5-Split MHE Evaluation):** Runs PyTorch `DistributedDataParallel` (`nccl`) across `2x T4` (`batch_size=256/GPU` = `512` effective) with FP16 AMP (`GradScaler`) on `100%` of training windows for up to `80` epochs (`patience=12`, standard `e_start=5, e_ramp=10` warmup), keeping `TorchPVTTable`, `DSTIReconstructor`, `PhysicsInformedLoss`, and frozen-surrogate L-BFGS `OnlineMHEEvaluator` strictly in `float32`.
- **Dual-Layer Persistence & `10.5 h` Watchdog:** Automatically restores newer checkpoints from `/kaggle/input/<slug>/` (Layer 1) and private Kaggle Dataset / Hugging Face Hub mirror (Layer 2). At `10.5 h` elapsed wall time, `WatchdogTimer` flushes checkpoints, syncs `ArtifactMirror`, dispatches a `WATCHDOG_PAUSED` webhook alert, and exits cleanly with status `0` so Kaggle commits `/kaggle/working/`.
- **Asynchronous Telemetry:** Sends compact Session Start, Progress Heartbeat (every trial in Stage-A; every `5` epochs in Stage-B), and Terminal Event (`COMPLETED`, `WATCHDOG_PAUSED`, `ERROR`) notifications via `ntfy.sh` and/or Telegram using stdlib `urllib.request`.

---

## 3. Pull Results & Inspect in Local EDA Studio Tab 5

Download any completed Stage-B kernel output directly into `data/projections_prod/eval_runs/<slug>/` and validate its 10-column PyArrow schema (`predictions_eval.parquet`) and `eval_scorecard.json`:

```bash
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --user <kaggle_username>
```

Then launch [`eda_studio/`](../eda_studio/) (see [`docs/eda_studio_guide.md`](eda_studio_guide.md)):

```bash
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool_prod \
    --projections-dir data/projections_prod \
    --default-view pool-v4.1-prod-8k
```

Open View 4 → **Causal baseline arena & GPU surrogate predictions**: downloaded `eval_runs/<slug>/predictions_eval.parquet` and sibling `eval_scorecard.json` files are auto-discovered and selectable immediately for split-by-regime comparisons against Gate C.4 causal baselines (`persistence`, `damped_linear_extrap`, `causal_steady_weymouth`), MHE parameter recovery MAE, and live 168 h forecast overlays.

---

## 4. Offline CPU Smoke Verification

Run the hermetic `K-01`..`K-03` Kaggle verification suite locally on CPU:

```bash
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/kaggle/test_kaggle_pipeline_smoke.py -v
```

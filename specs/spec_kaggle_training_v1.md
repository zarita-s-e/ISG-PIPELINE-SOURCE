---
id: SPEC-KAGGLE-TRAIN-V1.0
title: "SPEC-KAGGLE-TRAIN-V1.0: Kaggle Dual-T4 GPU Surrogate Training, Parallel Optuna HPO & Remote Orchestration"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/training
  - pipetwin/architecture
aliases:
  - "SPEC-KAGGLE-TRAIN-V1.0"
  - "Kaggle Training Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/engine.py"
  - "kaggle/lib/pipetwin_train/hpo_runner.py"
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "tests/kaggle/test_kaggle_pipeline_smoke.py"
---

# `SPEC-KAGGLE-TRAIN-V1.0`: Kaggle Dual-T4 GPU Surrogate Training, Parallel Optuna HPO & Remote Orchestration

**Document ID:** `SPEC-KAGGLE-TRAIN-V1.0`  
**Status:** Active *(supersedes [`SPEC-COLAB-TRAIN-HPO-V1.0`](../archive/specs_superseded/spec_colab_training_hpo_v1.md) / `SPEC-COLAB-BUDGET-V1.0` for production GPU training & HPO)*  
**Author:** Phd. PE. S. E. ZARITA  
**Shared Library:** `kaggle/lib/pipetwin_train/` ([`kaggle/README.md`](../kaggle/README.md))  
**Orchestration Scripts:** [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh), [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py), [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh), [`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh)  
**Verification Suite:** `tests/kaggle/test_kaggle_pipeline_smoke.py`

---

## 1. Objective & Architectural Shift

`SPEC-KAGGLE-TRAIN-V1.0` replaces interactive single-GPU Google Colab notebooks with a modular, unattended, queueable **Kaggle `GPU T4 x2`** training, hyperparameter optimization (HPO), and frozen-surrogate Moving Horizon Estimation (MHE) pipeline operating on verified **PipeTwin-450** Phase-2 Prod-8k datasets (`pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada` and optional `modal_clean`):

- **Zero Google Drive FUSE or `.tar` Extraction Bottlenecks:** Phase-2 datasets are staged once as private Kaggle Datasets (`<KAGGLE_USERNAME>/pipetwin-v4-1-prod8k-scada` and optional `pipetwin-v4-1-prod8k-clean`) and mounted directly on Kaggle's local read-only NVMe SSD under `/kaggle/input/`.
- **Single-Source Shared Python Library (`pipetwin-train-lib`):** All PyTorch data loaders, GERG-2008 PVT physics, frozen DST-I reconstruction, four $\theta$-conditioned surrogate architectures, dual-layer persistence, webhook telemetry, FP16 DDP engine, parallel SQLite-WAL Optuna HPO, and L-BFGS MHE evaluation live in `kaggle/lib/pipetwin_train/`, pushed as private dataset `<KAGGLE_USERNAME>/pipetwin-train-lib`.
- **8 Thin Queueable Kernels (`kaggle/kernels/`):** Four Stage-A HPO kernels (`pipetwin-v4-1-hpo-<arch>`) and four Stage-B full-data training + 5-split MHE evaluation kernels (`pipetwin-v4-1-train-<arch>`) enable fire-and-forget execution within Kaggle's `12 h` session cap and `30 h/week` GPU quota.
- **Strict Anonymization & Determinism:** All manifests, kernel scripts, library modules, and exported evaluation tables comply with Gate R-1 zero-leak rules (`scripts/verify_release.py`) and preserve strict `float32` physical invariance inside PVT, DST-I, physics losses, and MHE optimization.

---

## 2. Shared Library Package (`kaggle/lib/pipetwin_train/`)

Mounted at `/kaggle/input/pipetwin-train-lib` inside every Kaggle kernel (`sys.path.insert(0, "/kaggle/input/pipetwin-train-lib")`):

| Module | Responsibilities & Key Public API |
|---|---|
| `data_loader.py` | Projection asset discovery (`discover_projection_assets`, `assert_projection_tree_ready`), `PipelineNormalizer` (SHA-256 verified Welford bijection), deterministic class-stratified subset sampling (`select_stratified_subset_indices`, `StratifiedSubsetSampler`), streaming `ParquetShardDataset` (with DDP rank sharding & rank equalization), `InMemoryTensorDataset`, `FileLocalShuffleSampler`, `make_dataloader`, `set_dataloader_epoch`. |
| `physics.py` | Differentiable strict-`float32` `TorchPVTTable` (`m0_eos` parity `< 1e-4` verified via `verify_pvt_parity` / `run_pvt_parity_gate`), frozen orthonormal `DSTIReconstructor` (38 interior modes $\to$ 40 nodes, $\|\Psi^\mathsf{T}\Psi - I\|_\infty < 10^{-12}$), `warmup_alpha`, `_double_backward_safe_context`, and 5-term `PhysicsInformedLoss` (`L_data`, `L_mass`, `L_eos`, `L_modal`, subsampled `L_grad` every `4` steps on at most `32` steady windows per batch, scaled by `4.0`, auto-unwrapping DDP `.module` and `torch.compile` `._orig_mod`). |
| `models.py` | `FiLMModulator`, `BasePipelineSurrogate`, `PIGRU` (fused cuDNN `nn.GRU`), `PILSTM` (fused cuDNN `nn.LSTM`), `FNOFiLM` (1-D spectral Fourier Neural Operator), `PipelineTransformer` (causal temporal self-attention), `MODEL_REGISTRY`, `DEFAULT_HPARAMS` (`batch_size=256` per GPU), `normalize_arch_name`, `build_model`, `unwrap_model`, `maybe_compile_model`, `count_parameters`. Compatible with FP16 AMP and `DistributedDataParallel`. |
| `persistence.py` | **Dual-Layer Persistence:** Layer 1 scans `/kaggle/input/<slug>/` (`kernel_sources` self-chaining & upstream `hpo-<arch>` outputs) and restores newer `optuna_<arch>.db`, `best_hparams.json`, `checkpoint_last.pt`, `checkpoint_best.pt`, `metrics_history.json` into `<work_dir>/runs/`. Layer 2 (`ArtifactMirror`) mirrors artifacts to a private Kaggle Dataset (`<KAGGLE_USERNAME>/pipetwin-v4-1-artifacts-<arch-slug>`) and/or optional private Hugging Face Hub repo (`HF_TOKEN` + `HF_REPO_ID`), degrading gracefully to no-op offline. |
| `telemetry.py` | Failure-isolated, zero-SDK stdlib (`urllib.request`) webhook alerts via `ntfy.sh` (`NTFY_TOPIC_URL`) and/or Telegram Bot API (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`) sourced from `kaggle_secrets.UserSecretsClient()` with env-var fallback and stdout-only degradation when secrets are absent. Emits Session Start, Progress Heartbeats (every Stage-A trial; every `5` Stage-B epochs, e.g. `[PI-GRU Stage-B | ep 020/080] val=0.124 bar (heavy=0.148) | lp=138.4 t | J=0.312 | 58s/ep`), and Terminal Events (`COMPLETED`, `WATCHDOG_PAUSED`, `ERROR`). |
| `engine.py` | `WatchdogTimer(max_hours=10.5)` checking elapsed wall time before every trial and epoch (flushing checkpoints, syncing `ArtifactMirror`, emitting `WATCHDOG_PAUSED`, exiting cleanly with `sys.exit(0)` so Kaggle commits `/kaggle/working/`). FP16 AMP (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`) on CUDA / clean `float32` on CPU; `DistributedDataParallel` (`nccl` via `torch.multiprocessing.spawn`) across `2x T4` (`batch_size=256/GPU` = `512` effective) plus seamless single-GPU/CPU fallback; Stage-B runner (`100%` train, `80` epochs, `patience=12`, `e_start=5, e_ramp=10`, atomic every-epoch `checkpoint_last.pt` & `checkpoint_best.pt`, mirror + telemetry every `5` epochs). |
| `hpo_runner.py` | Dual-GPU parallel Optuna Stage-A orchestrator (`run_hpo_kernel(arch, **kwargs)`). Configures SQLite WAL (`sqlite:///<work_dir>/runs/optuna_<arch>.db?timeout=60`, `PRAGMA journal_mode=WAL;`), spawns 2 parallel workers pinned to `cuda:0` and `cuda:1` when `device_count >= 2` (or single-process on 1 GPU / CPU), runs `50%` class-stratified train subset (`val` = `100%`), `12` trials (`2` seeded defaults + `10` TPE), `18` max epochs, `HyperbandPruner(min_resource=4, max_resource=18, reduction_factor=3)`, accelerated physics warmup (`e_start=3, e_ramp=5`), `10.5 h` watchdog guard, per-trial mirror & telemetry sync, and `best_hparams.json` export. Lazy-imports `optuna` with a pure-`sqlite3` WAL fallback for offline CPU smoke tests. |
| `mhe_eval.py` | Stage-B end-to-end kernel entry point (`run_stage_b_kernel(arch, **kwargs)`), 5-split evaluation (`val`, `test`, `ood_v4_0_amplitude`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot`) vs. Gate C.4 `causal_steady_weymouth`, strict `float32` frozen-surrogate L-BFGS `OnlineMHEEvaluator` with rational excitation gating, `TwoLayerCUSUM` sensor-fault isolation, `eval_scorecard.json`, and `predictions_eval.parquet` export (`sml-predictions-eval-v4.1` schema). |

---

## 3. Private Kaggle Datasets & 8 Queueable Kernels

### 3.1 Private Kaggle Datasets

| Directory / Staging Path | Kaggle Dataset Slug | Contents |
|---|---|---|
| `dist_kaggle/prod8k_scada/` *(gitignored)* | `<KAGGLE_USERNAME>/pipetwin-v4-1-prod8k-scada` | `pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada/` (`shards/`, `normalization.json`, `modal_basis.npz`, `prepare_card.json`, `qa_report.json`), `gerg2008_pvt_50x50_<sha8>.npz`, `prod8k_handoff_manifest.json`, `sha256sums.txt`, `dataset-metadata.json` (template: `kaggle/datasets/prod8k_scada_metadata.json`). |
| `dist_kaggle/prod8k_clean/` *(gitignored, optional)* | `<KAGGLE_USERNAME>/pipetwin-v4-1-prod8k-clean` | Clean oracle ablation projection `pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_clean/` + PVT + manifest + checksums + `dataset-metadata.json` (template: `kaggle/datasets/prod8k_clean_metadata.json`). |
| `kaggle/lib/` *(tracked)* | `<KAGGLE_USERNAME>/pipetwin-train-lib` | `pipetwin_train/` package + `dataset-metadata.json`. |
| Runtime mirror *(created on Kaggle)* | `<KAGGLE_USERNAME>/pipetwin-v4-1-artifacts-<arch-slug>` | Layer-2 mirrored checkpoints, `optuna_<arch>.db`, `best_hparams.json`, `metrics_history.json`, `eval_scorecard.json`, `predictions_eval.parquet`. |

### 3.2 Eight Thin Queueable Kernels (`kaggle/kernels/`)

All eight `kernel-metadata.json` manifests set `"enable_gpu": true`, `"enable_internet": true`, `"is_private": true`, `"kernel_type": "script"`, `"language": "python"`, and mount both `<KAGGLE_USERNAME>/pipetwin-v4-1-prod8k-scada` and `<KAGGLE_USERNAME>/pipetwin-train-lib` in `"dataset_sources"`:

| Stage | Directory | Kernel Slug | Entry Function | Upstream `kernel_sources` |
|---|---|---|---|---|
| **Stage A (HPO)** | `kaggle/kernels/hpo_pi_gru/` | `pipetwin-v4-1-hpo-pi-gru` | `run_hpo_kernel(arch="pi_gru")` | Optional self-chain (v2+) |
| **Stage A (HPO)** | `kaggle/kernels/hpo_pi_lstm/` | `pipetwin-v4-1-hpo-pi-lstm` | `run_hpo_kernel(arch="pi_lstm")` | Optional self-chain (v2+) |
| **Stage A (HPO)** | `kaggle/kernels/hpo_fno_film/` | `pipetwin-v4-1-hpo-fno-film` | `run_hpo_kernel(arch="fno_film")` | Optional self-chain (v2+) |
| **Stage A (HPO)** | `kaggle/kernels/hpo_transformer/` | `pipetwin-v4-1-hpo-transformer` | `run_hpo_kernel(arch="transformer")` | Optional self-chain (v2+) |
| **Stage B (Train + MHE)** | `kaggle/kernels/train_pi_gru/` | `pipetwin-v4-1-train-pi-gru` | `run_stage_b_kernel(arch="pi_gru")` | `pipetwin-v4-1-hpo-pi-gru` (+ self-chain v2+) |
| **Stage B (Train + MHE)** | `kaggle/kernels/train_pi_lstm/` | `pipetwin-v4-1-train-pi-lstm` | `run_stage_b_kernel(arch="pi_lstm")` | `pipetwin-v4-1-hpo-pi-lstm` (+ self-chain v2+) |
| **Stage B (Train + MHE)** | `kaggle/kernels/train_fno_film/` | `pipetwin-v4-1-train-fno-film` | `run_stage_b_kernel(arch="fno_film")` | `pipetwin-v4-1-hpo-fno-film` (+ self-chain v2+) |
| **Stage B (Train + MHE)** | `kaggle/kernels/train_transformer/` | `pipetwin-v4-1-train-transformer` | `run_stage_b_kernel(arch="transformer")` | `pipetwin-v4-1-hpo-transformer` (+ self-chain v2+) |

---

## 4. Environment Overrides & Kaggle Secrets

| Variable / Secret | Default | Scope & Purpose |
|---|---|---|
| `PIPETWIN_DATA_DIR` / `PIPETWIN_INPUT_ROOT` | `/kaggle/input` | Root directory for mounted projection datasets and upstream kernel outputs. |
| `PIPETWIN_WORK_DIR` | `/kaggle/working` | Writable working directory; artifacts flush under `<work_dir>/runs/`. |
| `PIPETWIN_PROJECTION_TAG` | `proj_1h_lh13_lf168_modal_scada` | Switch to `proj_1h_lh13_lf168_modal_clean` for clean oracle ablation runs. |
| `PIPETWIN_MAX_SESSION_HOURS` | `10.5` | Hard wall-clock `WatchdogTimer` pause threshold (inside Kaggle's 12 h cap). |
| `PIPETWIN_N_TRIALS` | `12` | Total Stage-A Optuna trials (`2` seeded defaults + TPE). |
| `PIPETWIN_STAGE_B_EPOCHS` | `80` | Max Stage-B full-data training epochs (`patience=12`). |
| `PIPETWIN_BATCH_SIZE` | `256` | Per-GPU batch size (`512` effective under `2x T4` DDP). |
| `PIPETWIN_RUN_MHE` | `1` | Enables (`1`) or skips (`0`) frozen-surrogate L-BFGS MHE & Two-Layer CUSUM evaluation. |
| `PIPETWIN_ALLOW_CPU_FALLBACK` | `0` (`1` in CI) | Permits offline CPU execution during unit/smoke tests. |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | *(Kaggle Secret)* | Enables Layer-2 `ArtifactMirror` sync to private Kaggle Dataset. |
| `HF_TOKEN`, `HF_REPO_ID` | *(Optional Secret)* | Enables Layer-2 `ArtifactMirror` sync to a private Hugging Face Hub repository. |
| `NTFY_TOPIC_URL` | *(Optional Secret)* | Zero-SDK `ntfy.sh` push notification endpoint. |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | *(Optional Secret)* | Optional Telegram Bot API notification credentials. |

---

## 5. Local-to-Kaggle Orchestration Scripts

1. **Stage Verified Kaggle Datasets Locally ([`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) & [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py)):**
   Stage 7 calls `prod8k_ops.py export-kaggle-dataset` into `dist_kaggle/prod8k_scada/` and `dist_kaggle/prod8k_clean/`, bundling each audited projection tree, locked `gerg2008_pvt_50x50_<sha8>.npz`, `prod8k_handoff_manifest.json`, `sha256sums.txt`, and `dataset-metadata.json`, then runs `sha256sum -c sha256sums.txt`.
2. **Push Datasets, Library & Kernels ([`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh)):**
   Idempotently pushes `dist_kaggle/prod8k_scada`, `kaggle/lib`, and the 8 kernels under `kaggle/kernels/` using temporary staged JSON substitution of `<KAGGLE_USERNAME>` so git-tracked metadata stays clean. Supports `--user`, `--dry-run`, `--only-lib`, `--only-kernels`, `--enable-self-chain` (v2+ resume), and `--include-clean`.
3. **Pull & Validate Outputs ([`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh)):**
   Executes `kaggle kernels output <user>/<slug> -p data/projections_prod/eval_runs/<slug>/` (with `--dry-run` and `--verify-only` modes) and validates `predictions_eval.parquet` against the mandatory 10-column PyArrow contract (`scenario_id`, `t0_s`, `split`, `window_class`, `model_name`, `P_ends_pred`, `linepack_pred_kg`, `alpha_eps_hat`, `k_c_hat`, `eps_drift_hat`) while summarizing `eval_scorecard.json`.

---

## 6. Local EDA Studio Tab 5 Integration (`eda_studio/`)

[`eda_studio/io_layer.py`](../eda_studio/io_layer.py) (`discover_eval_runs`, `load_eval_predictions_table`, `load_eval_scorecard_json`) and [`eda_studio/pages_impl/baseline_arena.py`](../eda_studio/pages_impl/baseline_arena.py) automatically discover downloaded Kaggle runs under `<projections_dir>/eval_runs/<slug>/predictions_eval.parquet` (as well as `<slug>/runs/predictions_eval.parquet` and sibling `eval_scorecard.json`) with zero manual renaming. Opening View 4 → **Causal baseline arena & GPU surrogate predictions** overlays every downloaded neural surrogate (`pi_gru`, `pi_lstm`, `fno_film`, `transformer`) against Gate C.4 causal baselines (`persistence`, `damped_linear_extrap`, `causal_steady_weymouth`) across all 5 evaluation splits and window regimes, plus MHE parameter recovery MAE and live 168 h trajectory plots.

---

## 7. Verification Matrix (`K-01` – `K-04`)

| Gate | Test / Command | Acceptance Criteria |
|---|---|---|
| **K-01** | `tests/kaggle/test_kaggle_pipeline_smoke.py::test_metadata_manifests_valid` | Valid JSON on all 8 `kernel-metadata.json` + 3 `dataset-metadata.json`; `"enable_gpu": true`; both `pipetwin-v4-1-prod8k-scada` and `pipetwin-train-lib` referenced; Stage-B `kernel_sources` links upstream `hpo-*`; all entry scripts parse via `ast.parse`; zero Gate R-1 forbidden tokens. |
| **K-02** | `tests/kaggle/test_kaggle_pipeline_smoke.py::test_lib_cpu_dry_run` | Hermetic offline CPU dry run on Pilot-128 (or synthetic fallback): 2-step Stage-A HPO with SQLite WAL + 2-step Stage-B + 2-iter L-BFGS MHE; all 4 architectures (`pi_gru`, `pi_lstm`, `fno_film`, `transformer`) forward/backward finite; `TorchPVTTable` `m0_eos` parity `< 1e-4`; 5-term `PhysicsInformedLoss` finite; exact 10-column `predictions_eval.parquet` schema. |
| **K-03** | `tests/kaggle/test_kaggle_pipeline_smoke.py::test_watchdog_and_telemetry_mock` | `10.5 h` watchdog triggers clean `SystemExit(0)` + `ArtifactMirror.sync()` + `WATCHDOG_PAUSED` webhook; `ntfy.sh` & Telegram payload formatters verified via mocked HTTP; graceful no-op when Kaggle Secrets are absent; Layer-1 & Layer-2 persistence verified. |
| **K-04** | `./venv/bin/python scripts/verify_release.py --strict` | Gate R-1 zero-leak pass, Gate R-2 full regression + `26,777.2 ± 0.5 t` linepack invariance, Gate R-3 `< 5 MiB` tracked files, legacy Colab HPO notebook archived to `archive/legacy_notebooks/`, 100% Markdown relative link resolution, `bash -n` clean on all orchestration scripts. |

---

## Companion Documentation

- Operational Runbook & Kaggle Secrets Guide: [`kaggle/README.md`](../kaggle/README.md)
- Publishable Kaggle Training Guide: [`docs/kaggle_training_guide.md`](../docs/kaggle_training_guide.md)
- Superseded Legacy Colab Spec: [`archive/specs_superseded/spec_colab_training_hpo_v1.md`](../archive/specs_superseded/spec_colab_training_hpo_v1.md)
- Production 8k Pipeline Spec: [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](spec_prod_8k_pipeline_colab_eda_v1.md)

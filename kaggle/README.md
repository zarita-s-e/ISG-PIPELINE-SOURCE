# PipeTwin-450 Kaggle GPU Training, HPO & Remote Orchestration

> **Specification:** `SPEC-KAGGLE-TRAIN-V1.0`  
> **Domain:** 450 km Saharan 48-inch Natural-Gas Transmission Trunkline (`pool-v4.1-prod-8k`)  
> **Accelerator Target:** Kaggle `GPU T4 x2` (2x 16 GB Tesla T4, 12 h hard session cap, `10.5 h` clean watchdog)

This directory contains the private Kaggle Dataset manifests, modular `pipetwin_train` library metadata, and 8 thin queueable Python script kernels (4 Stage-A parallel Optuna HPO kernels + 4 Stage-B Dual-T4 DDP training & frozen-surrogate MHE evaluation kernels).

---

## 1. Directory Layout

```text
kaggle/
├── README.md                                # This operational runbook
├── datasets/
│   ├── prod8k_scada_metadata.json           # Private dataset: pipetwin-v4-1-prod8k-scada
│   └── prod8k_clean_metadata.json           # Optional oracle ablation: pipetwin-v4-1-prod8k-clean
├── lib/
│   ├── dataset-metadata.json                # Private code dataset: pipetwin-train-lib
│   └── pipetwin_train/                      # Modular PyTorch, physics, DDP, HPO, MHE & telemetry library
└── kernels/
    ├── hpo_pi_gru/                          # pipetwin-v4-1-hpo-pi-gru
    ├── hpo_pi_lstm/                         # pipetwin-v4-1-hpo-pi-lstm
    ├── hpo_fno_film/                        # pipetwin-v4-1-hpo-fno-film
    ├── hpo_transformer/                     # pipetwin-v4-1-hpo-transformer
    ├── train_pi_gru/                        # pipetwin-v4-1-train-pi-gru
    ├── train_pi_lstm/                       # pipetwin-v4-1-train-pi-lstm
    ├── train_fno_film/                      # pipetwin-v4-1-train-fno-film
    └── train_transformer/                   # pipetwin-v4-1-train-transformer
```

Related local automation scripts (run from repository root):

- [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) — Full local 8k production pipeline & `dist_kaggle/` export.
- [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py) — View emitter, locked PVT locator, and `export-kaggle-dataset` staging helper.
- [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) — Idempotent uploader for datasets, `pipetwin-train-lib`, and all 8 kernels (with clean temp-dir username substitution & v2+ self-chaining).
- [`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh) — Downloads completed kernel outputs into `data/projections_prod/eval_runs/<slug>/` and validates `predictions_eval.parquet` with PyArrow.

---

## 2. Kaggle CLI Setup (One-Time)

1. Install the official Kaggle CLI in your active virtual environment:

   ```bash
   ./venv/bin/pip install kaggle
   ```

2. Generate an API token in Kaggle (**Settings -> API -> Create New Token**), place the downloaded `kaggle.json` in `~/.kaggle/kaggle.json`, and lock down permissions:

   ```bash
   mkdir -p ~/.kaggle
   mv kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

3. Verify authentication:

   ```bash
   kaggle datasets list -m
   ```

> **Username Placeholder Convention:** All tracked manifests under `kaggle/` intentionally use `<KAGGLE_USERNAME>` as the owner prefix so personal account names are never committed to Git. [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) rewrites `<KAGGLE_USERNAME>` inside a temporary staging directory and leaves your working tree clean.

---

## 3. Stage Local Production Datasets (`dist_kaggle/`)

If running the full 8k pipeline from scratch, execute:

```bash
./scripts/run_prod_8k_local.sh
```

If `data/physics_pool_prod/` and `data/projections_prod/` are already generated, audited (`12/12 PASS`), and sealed, stage `dist_kaggle/` directly without re-running Phase 1/2:

```bash
./venv/bin/python scripts/prod8k_ops.py export-kaggle-dataset \
    --physics-pool-dir data/physics_pool_prod \
    --projections-dir data/projections_prod \
    --dist-kaggle-dir dist_kaggle
```

This creates two self-contained private Kaggle Dataset directories (gitignored under `dist_kaggle/`):

- `dist_kaggle/prod8k_scada/`:
  - `pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada/` (`shards/`, `normalization.json`, `modal_basis.npz`, `prepare_card.json`, `qa_report.json`)
  - `gerg2008_pvt_50x50_<sha8>.npz`
  - `prod8k_handoff_manifest.json`
  - `sha256sums.txt` (verified via `sha256sum -c`)
  - `dataset-metadata.json` (copied from [`datasets/prod8k_scada_metadata.json`](datasets/prod8k_scada_metadata.json))
- `dist_kaggle/prod8k_clean/`:
  - Same structure for the zero-noise / zero-drift / zero-deadband clean oracle ablation (`datasets/prod8k_clean_metadata.json`).

---

## 4. Push Assets to Kaggle (`scripts/push_kaggle_assets.sh`)

Always preview with `--dry-run` first:

```bash
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username> --dry-run
```

Initial v1 push (uploads `pipetwin-v4-1-prod8k-scada`, `pipetwin-train-lib`, and all 8 kernels in dependency order):

```bash
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username>
```

Common flags:

| Flag | Purpose |
|---|---|
| `--user <name>` | Kaggle username (falls back to `KAGGLE_USERNAME` or `~/.kaggle/kaggle.json`). |
| `--dry-run` | Validate manifests and print planned `kaggle` CLI commands without uploading. |
| `--only-lib` | Push/update only `kaggle/lib` (`pipetwin-train-lib`). |
| `--only-kernels` | Push/update only the 8 kernels under `kaggle/kernels/`. |
| `--include-clean` | Also push `dist_kaggle/prod8k_clean` (`pipetwin-v4-1-prod8k-clean`). |
| `--enable-self-chain` | Append each kernel's own slug to `kernel_sources` in temp staging (for v2+ resume runs; never dirties Git). |
| `--kernel <dir_or_slug>` | Restrict kernel push to a single kernel (repeatable, e.g. `--kernel hpo_pi_gru`). |
| `-m, --message <text>` | Custom dataset version note when updating an existing dataset. |

> **Important:** Wait until Kaggle finishes ingesting `pipetwin-v4-1-prod8k-scada` and `pipetwin-train-lib` (usually 1–2 minutes after initial upload) before pushing kernels for the first time if Kaggle reports dataset-not-ready errors, or re-run with `--only-kernels`.

---

## 5. Kaggle Secrets & `GPU T4 x2` Accelerator Setup

### 5.1 Kaggle Secrets (`Add-ons -> Secrets`)

All secrets are read via `kaggle_secrets.UserSecretsClient()` with environment-variable fallbacks. Every secret is optional — missing credentials degrade cleanly to stdout-only logging and Layer-1 local output persistence without aborting training.

| Secret Name | Required For | Behavior |
|---|---|---|
| `KAGGLE_USERNAME` | Layer-2 `ArtifactMirror` | Authenticates Kaggle API inside the kernel to mirror artifacts to `<user>/pipetwin-v4-1-artifacts-<arch-slug>`. |
| `KAGGLE_KEY` | Layer-2 `ArtifactMirror` | Companion Kaggle API key for private artifact dataset syncing. |
| `HF_TOKEN` | Optional HF Mirror | Private Hugging Face Hub write token for off-Kaggle checkpoint redundancy. |
| `HF_REPO_ID` | Optional HF Mirror | Target Hugging Face dataset/model repo ID (e.g. `<hf-user>/pipetwin-v4-1-artifacts`). |
| `NTFY_TOPIC_URL` | Push Telemetry (`ntfy.sh`) | Full topic URL (e.g. `https://ntfy.sh/<private-topic>`); uses stdlib `urllib.request` with zero extra packages. |
| `TELEGRAM_BOT_TOKEN` | Push Telemetry (Telegram) | Telegram Bot API token for session start, heartbeat, and terminal alerts. |
| `TELEGRAM_CHAT_ID` | Push Telemetry (Telegram) | Target Telegram chat/channel ID paired with `TELEGRAM_BOT_TOKEN`. |

Attach the desired secrets to each kernel in the Kaggle Notebook/Script editor (**Add-ons -> Secrets -> toggle On**) once per kernel.

### 5.2 Selecting `GPU T4 x2` Accelerator

All 8 `kernel-metadata.json` manifests enable GPU (`"enable_gpu": true`) and outbound internet (`"enable_internet": true` for webhook telemetry and Layer-2 mirroring). Because Kaggle's CLI does not expose a dedicated `T4 x2` vs `P100` enum in `kernel-metadata.json`:

1. Open each pushed kernel in the Kaggle Web UI.
2. In the right-hand **Session options** panel, set:
   - **Accelerator:** `GPU T4 x2` (2x 16 GB Tesla T4)
   - **Internet:** `On`
3. Click **Save Version -> Save & Run All (Commit)** to enqueue the background run.

How `pipetwin_train` utilizes `GPU T4 x2` automatically:

- **Stage-A HPO (`hpo_*`):** Detects `torch.cuda.device_count() >= 2` and spawns two parallel Optuna worker processes pinned to `cuda:0` and `cuda:1`, sharing `/kaggle/working/runs/optuna_<arch>.db` in SQLite WAL mode (`PRAGMA journal_mode=WAL; timeout=60`).
- **Stage-B Training (`train_*`):** Launches 2-rank PyTorch `DistributedDataParallel` (`nccl`) with `batch_size=256` per GPU (`512` effective) and FP16 AMP (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`), while keeping `TorchPVTTable`, `DSTIReconstructor`, `PhysicsInformedLoss`, and frozen-surrogate L-BFGS MHE strictly in `float32`.

### 5.3 Optional Environment Overrides

Each kernel's thin `run.py` delegates directly to `pipetwin_train.run_hpo_kernel` or `pipetwin_train.run_stage_b_kernel` and honors these environment variables:

- `PIPETWIN_PROJECTION_TAG` (default: `proj_1h_lh13_lf168_modal_scada`; switch to `proj_1h_lh13_lf168_modal_clean` for oracle ablation)
- `PIPETWIN_MAX_SESSION_HOURS` (default: `10.5`)
- `PIPETWIN_N_TRIALS` (default: `12` for Stage-A HPO)
- `PIPETWIN_STAGE_B_EPOCHS` (default: `80` for Stage-B)
- `PIPETWIN_BATCH_SIZE` (default: `256` per GPU)
- `PIPETWIN_RUN_MHE` (default: `1`; set `0` to skip L-BFGS MHE evaluation)
- `PIPETWIN_DATA_DIR`, `PIPETWIN_WORK_DIR`, `PIPETWIN_INPUT_ROOT`, `PIPETWIN_LIB_DIR`, `PIPETWIN_ALLOW_CPU_FALLBACK`

---

## 6. Eight-Kernel Queue Runbook

| Stage | Directory | Kaggle Kernel Slug | Arch | Upstream `kernel_sources` | Primary Outputs (`/kaggle/working/runs/`) |
|---|---|---|---|---|---|
| Stage A | [`kernels/hpo_pi_gru/`](kernels/hpo_pi_gru/kernel-metadata.json) | `pipetwin-v4-1-hpo-pi-gru` | `pi_gru` | *(none on v1)* | `optuna_pi_gru.db`, `best_hparams.json` |
| Stage A | [`kernels/hpo_pi_lstm/`](kernels/hpo_pi_lstm/kernel-metadata.json) | `pipetwin-v4-1-hpo-pi-lstm` | `pi_lstm` | *(none on v1)* | `optuna_pi_lstm.db`, `best_hparams.json` |
| Stage A | [`kernels/hpo_fno_film/`](kernels/hpo_fno_film/kernel-metadata.json) | `pipetwin-v4-1-hpo-fno-film` | `fno_film` | *(none on v1)* | `optuna_fno_film.db`, `best_hparams.json` |
| Stage A | [`kernels/hpo_transformer/`](kernels/hpo_transformer/kernel-metadata.json) | `pipetwin-v4-1-hpo-transformer` | `transformer` | *(none on v1)* | `optuna_transformer.db`, `best_hparams.json` |
| Stage B | [`kernels/train_pi_gru/`](kernels/train_pi_gru/kernel-metadata.json) | `pipetwin-v4-1-train-pi-gru` | `pi_gru` | `pipetwin-v4-1-hpo-pi-gru` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Stage B | [`kernels/train_pi_lstm/`](kernels/train_pi_lstm/kernel-metadata.json) | `pipetwin-v4-1-train-pi-lstm` | `pi_lstm` | `pipetwin-v4-1-hpo-pi-lstm` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Stage B | [`kernels/train_fno_film/`](kernels/train_fno_film/kernel-metadata.json) | `pipetwin-v4-1-train-fno-film` | `fno_film` | `pipetwin-v4-1-hpo-fno-film` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Stage B | [`kernels/train_transformer/`](kernels/train_transformer/kernel-metadata.json) | `pipetwin-v4-1-train-transformer` | `transformer` | `pipetwin-v4-1-hpo-transformer` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |

### Recommended Queue Order

1. **Wave 1 (Stage-A HPO):** Run `pipetwin-v4-1-hpo-pi-gru`, `pipetwin-v4-1-hpo-pi-lstm`, `pipetwin-v4-1-hpo-fno-film`, and `pipetwin-v4-1-hpo-transformer` (respecting Kaggle's concurrent GPU session limit; queue 2 at a time on free accounts).
2. **Verify `best_hparams.json`:** Wait for the `COMPLETED` webhook notification (or check `kaggle kernels status <user>/<slug>`).
3. **Wave 2 (Stage-B Training + 5-Split & MHE Evaluation):** Run `pipetwin-v4-1-train-pi-gru`, `pipetwin-v4-1-train-pi-lstm`, `pipetwin-v4-1-train-fno-film`, and `pipetwin-v4-1-train-transformer`. Each kernel automatically reads `best_hparams.json` from its attached upstream HPO kernel output.

---

## 7. Watchdog Pause & Self-Chaining (v2+ Resumption)

Every kernel enforces a `10.5 h` wall-clock watchdog (`PIPETWIN_MAX_SESSION_HOURS=10.5`) checked before every Optuna trial and every Stage-B epoch:

- When `elapsed_h >= 10.5`, the runtime flushes `checkpoint_last.pt` / `optuna_<arch>.db` / `metrics_history.json`, calls `ArtifactMirror.sync()`, emits a `WATCHDOG_PAUSED` webhook alert, and exits cleanly with exit code `0` so Kaggle commits `/kaggle/working/` outputs cleanly (preventing a `12 h` hard-kill loss).

### Enabling Self-Chaining for v2+ Runs

Kaggle forbids referencing a kernel's own slug in `kernel_sources` during initial v1 creation (before v1 exists). After v1 finishes or pauses at `10.5 h`, re-push with `--enable-self-chain`:

```bash
# Re-push a single paused kernel with self-chaining enabled (v2+)
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username> \
    --only-kernels --kernel train_transformer --enable-self-chain

# Or enable self-chaining across all 8 kernels after v1 exists
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username> \
    --only-kernels --enable-self-chain
```

`--enable-self-chain` appends `<user>/<own-slug>` to `kernel_sources` only inside the temporary staging copy, keeping tracked `kaggle/kernels/*/kernel-metadata.json` files clean in Git. On startup, Layer-1 persistence scans `/kaggle/input/<own-slug>/` and Layer-2 `ArtifactMirror.restore()` pulls the newest snapshot, automatically resuming from the last completed trial or epoch.

---

## 8. Pull Results & Inspect in Local EDA Studio

After each Stage-B kernel reports `COMPLETED`, pull and validate its outputs locally:

```bash
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --user <your_kaggle_username>
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-lstm --user <your_kaggle_username>
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-fno-film --user <your_kaggle_username>
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-transformer --user <your_kaggle_username>
```

[`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh):

1. Downloads kernel outputs into `data/projections_prod/eval_runs/<slug>/` via `kaggle kernels output`.
2. Normalizes `runs/predictions_eval.parquet` (and `runs/eval_scorecard.json`) into the destination directory without duplicates.
3. Validates `predictions_eval.parquet` with `./venv/bin/python` + PyArrow for all 10 required schema columns:
   `scenario_id`, `t0_s`, `split`, `window_class`, `model_name`, `P_ends_pred`, `linepack_pred_kg`, `alpha_eps_hat`, `k_c_hat`, `eps_drift_hat`.
4. Prints a compact summary from `eval_scorecard.json` (if present).

Launch local EDA Studio to compare all pulled neural surrogates against Gate C.4 causal baselines (`persistence`, `causal_steady_weymouth`, `damped_linear_extrap`) in **Tab 5 (Causal Baseline Arena)**:

```bash
PIPETWIN_POOL_DIR=data/physics_pool_prod \
PIPETWIN_PROJ_DIR=data/projections_prod \
PIPETWIN_DEFAULT_VIEW=pool-v4.1-prod-8k \
./venv/bin/python -m eda_studio
```

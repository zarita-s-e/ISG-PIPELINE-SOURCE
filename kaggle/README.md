# PipeTwin-450 Kaggle GPU Training, HPO, Calibration Arena & Multi-Arch Benchmarking

> **Library Release:** `pipetwin_train v2.4.0` ([`lib/pipetwin_train/__init__.py`](lib/pipetwin_train/__init__.py))  
> **Specifications:** [`SPEC-PIPETWIN-V2.3-FINAL`](../specs/spec_pipetwin_v2_3_final.md) · [`SPEC-CAL-BENCH-V1.0`](../specs/spec_calibration_bench_v1.md) · [`SPEC-KAGGLE-TRAIN-V1.0`](../specs/spec_kaggle_training_v1.md)  
> **Reports & Guides:** [`docs/kaggle_training_guide.md`](../docs/kaggle_training_guide.md) · [`docs/pipetwin_v4_1_progression_report.md`](../docs/pipetwin_v4_1_progression_report.md) · [`docs/architecture_and_methodology.md`](../docs/architecture_and_methodology.md)  
> **Domain:** 450 km Saharan 48-inch Natural-Gas Transmission Trunkline (`pool-v4.1-prod-8k`)  
> **Accelerator Target:** Kaggle `GPU T4 x2` (2x 16 GB Tesla T4, 12 h hard session cap, `10.5 h` clean watchdog)

This directory contains the private Kaggle Dataset manifests, modular `pipetwin_train v2.4.0` library, and **10 thin queueable Python script kernels** (`4` Stage-A parallel `JournalStorage` Optuna HPO kernels, `4` Stage-B Dual-T4 DDP training & `M6_iukf` MHE + Dual-Timescale FDI kernels, `1` 240-scenario 10-method calibration arena kernel, and `1` unified 4-architecture publication benchmark kernel).

---

## 1. Directory Layout

```text
kaggle/
├── README.md                                       # This operational runbook
├── datasets/
│   ├── prod8k_scada_metadata.json                  # Private dataset: pipetwin-v4-1-prod8k-scada
│   └── prod8k_clean_metadata.json                  # Optional oracle ablation: pipetwin-v4-1-prod8k-clean
├── lib/
│   ├── dataset-metadata.json                       # Private code dataset: pipetwin-train-lib (v2.4.0)
│   ├── README.txt                                  # Kaggle dataset upload summary
│   └── pipetwin_train/                             # Modular v2.4.0 PyTorch, physics, DDP, HPO, MHE & bench library
│       ├── __init__.py                             # Public package exports (__version__ = "2.4.0")
│       ├── data_loader.py                          # Parquet shard DataLoader & PipelineNormalizer
│       ├── physics.py                              # TorchPVTTable, DSTIReconstructor, Option A EOS & future-calm L_grad
│       ├── models.py                               # BasePipelineSurrogate (Barotropic Skip, drop=0.45, dP_jitter=0.05) + 4 archs
│       ├── engine.py                               # FP16 Dual-T4 DDP trainer & 10.5 h WatchdogTimer
│       ├── hpo_runner.py                           # Parallel JournalStorage Optuna Stage-A HPO (SQLite WAL fallback)
│       ├── mhe_eval.py                             # 5-split eval, M6_iukf MHE, Dual-Timescale AR(1)-CUSUM + 24h EWMA FDI
│       ├── persistence.py                          # Dual-layer checkpoint restore & ArtifactMirror
│       ├── telemetry.py                            # ntfy.sh / Telegram webhooks, events.jsonl, sha256_manifest.txt
│       ├── benchmark_viz.py                        # 6-pillar cross-arch benchmark, 300-DPI PNG/PDF plots & LaTeX tables
│       ├── configs/best_hparams_pi_gru.json        # Locked PI-GRU v2.3 hyperparameters
│       └── calibration_bench/                      # D-1..D-5 diagnostics & M0..M7, M6_huber, M6_iukf arena
└── kernels/
    ├── hpo_pi_gru/                                 # pipetwin-v4-1-hpo-pi-gru
    ├── hpo_pi_lstm/                                # pipetwin-v4-1-hpo-pi-lstm
    ├── hpo_fno_film/                               # pipetwin-v4-1-hpo-fno-film
    ├── hpo_transformer/                            # pipetwin-v4-1-hpo-transformer
    ├── train_pi_gru/                               # pipetwin-v4-1-train-pi-gru (incl. locked best_hparams_pi_gru.json)
    ├── train_pi_lstm/                              # pipetwin-v4-1-train-pi-lstm
    ├── train_fno_film/                             # pipetwin-v4-1-train-fno-film
    ├── train_transformer/                          # pipetwin-v4-1-train-transformer
    ├── bench_calibration_pi_gru/                   # pipetwin-v4-1-bench-calibration-pi-gru (240 scen x 10 methods)
    └── bench_final_multi_arch/                     # pipetwin-v4-1-bench-final-multi-arch (4-arch suite + LaTeX/PNG/PDF)
```

Related local automation & verification scripts (run from repository root):

- [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) — Full local 8k production pipeline & `dist_kaggle/` export.
- [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py) — View emitter, locked PVT locator, and `export-kaggle-dataset` staging helper.
- [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh) — Idempotent uploader for datasets, `pipetwin-train-lib`, and all 10 kernels (with clean temp-dir username substitution & v2+ self-chaining).
- [`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh) — Downloads completed kernel outputs into `data/projections_prod/eval_runs/<slug>/` and validates `predictions_eval.parquet` with PyArrow.
- [`scripts/run_calibration_bench.py`](../scripts/run_calibration_bench.py) — Local CPU/GPU CLI wrapper for `calibration_bench/` (`D-1`..`D-5` + `M0`–`M7`, `M6_huber`, `M6_iukf`).
- [`scripts/run_final_benchmark_suite.py`](../scripts/run_final_benchmark_suite.py) — Local CLI mirror for `benchmark_viz.py` across all 4 frozen Stage-B architectures.

---

## 2. `pipetwin_train v2.4.0` Architecture & Verified `v2.3` Baseline

All four surrogate architectures (`PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`) inherit [`BasePipelineSurrogate`](lib/pipetwin_train/models.py) and embed:

- **Exact Analytical Cumulative Barotropic Mass-Balance Skip (`barotropic_mass_skip=True`):** Computes cumulative mass integral $\Delta M_{\text{cum}}(\tau)$ and central-difference `TorchPVTTable` compressibility $\overline{\partial\rho/\partial P}(\tau)$ strictly in `float32` outside AMP autocast, eliminating the `~24 h` recurrent leaky-integrator ceiling ($\eta_{\text{drift}} = \mathbf{0.994}$ across both `48 h` and `168 h`).
- **Boundary De-Biasing & Regularization (`drift_debias_boundary=True`):** Subtracts physical $\varepsilon_{\text{drift}}$ from `X_hist[..., 1]` and `U_fut[..., 0]`, zeroes FiLM drift slot `2`, and applies training-only `hist_flow_drop_prob=0.45` and `hist_dp_jitter_std=0.05`.
- **Physics-Informed Loss ([`physics.py`](lib/pipetwin_train/physics.py)):** Option A `relative_m0` EOS loss (`eos_rel_tol=0.02`) and per-timestep future-calm `L_grad` (`l_grad_flow_tol_kg_s=0.25`).
- **Default Production MHE & Dual-Timescale FDI ([`mhe_eval.py`](lib/pipetwin_train/mhe_eval.py), [`calibration_bench/`](lib/pipetwin_train/calibration_bench/__init__.py)):** `M6_iukf` (`IteratedHuberUKFCalibrator`, **`12.9 ms`** `warm_p50` on Tesla T4, `100%` convergence) paired with AR(1)-prewhitened `TwoLayerCUSUM` (`k_slack=0.75, h=6.75`) + `24 h` EWMA (`ewma_lambda=0.08, ewma_quantile=0.999`).

**Verified `PI-GRU v2.3` Scorecard (`pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada`):**
- `best_j_hpo = 0.1062` (`epoch 78`), `test` overall oracle RMSE = **`0.0244 bar`** (`steady_state = 0.0236 bar`, linepack RMSE = **`55.3 t`**, `test_cal_80` settled oracle = **`0.0233 bar`**).
- Unseen OOD oracle RMSE: `ood_v4_0_amplitude = 0.0258 bar`, `ood_v4_0_corner_mhe = 0.0637 bar`, `ood_v4_0_functional_zeroshot = 0.0628 bar`.
- `D-2` `passed = True`: $\eta_{\text{drift}} = 0.994$ (`48 h` & `168 h`), $\eta_\alpha = 0.759$, calm-step $k_c$ leakage = `0.00211`.
- `M6_iukf` (`test_cal_80`, `t0 >= 60 h`): `RMSE_settled = 0.0780 bar`, `aMAE = 0.0441`, `kMAE = 0.0071`, `dMAE = 0.0602 kg/s`.
- Dual-Timescale FDI (`D-5`): `FAR/30d = 0.19` (`1.25%` clean freeze), TPR = `100.0% / 96.25% / 98.75%` (`step_meter_bias / stuck_pressure / stuck_temperature`).

---

## 3. Kaggle CLI Setup (One-Time)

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

## 4. Stage Local Production Datasets (`dist_kaggle/`)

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
  - Same structure for the zero-noise / zero-drift / zero-deadband clean oracle ablation ([`datasets/prod8k_clean_metadata.json`](datasets/prod8k_clean_metadata.json)).

---

## 5. Push Assets to Kaggle (`scripts/push_kaggle_assets.sh`)

Always preview with `--dry-run` first:

```bash
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username> --dry-run
```

Initial v1 push (uploads `pipetwin-v4-1-prod8k-scada`, `pipetwin-train-lib`, and all 10 kernels in dependency order):

```bash
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username>
```

Common flags:

| Flag | Purpose |
|---|---|
| `--user <name>` | Kaggle username (falls back to `KAGGLE_USERNAME` or `~/.kaggle/kaggle.json`). |
| `--dry-run` | Validate manifests and print planned `kaggle` CLI commands without uploading. |
| `--only-lib` | Push/update only `kaggle/lib` (`pipetwin-train-lib`). |
| `--only-kernels` | Push/update only the 10 kernels under `kaggle/kernels/`. |
| `--include-clean` | Also push `dist_kaggle/prod8k_clean` (`pipetwin-v4-1-prod8k-clean`). |
| `--enable-self-chain` | Append each kernel's own slug to `kernel_sources` in temp staging (for v2+ resume runs; never dirties Git). |
| `--kernel <dir_or_slug>` | Restrict kernel push to a single kernel (repeatable, e.g. `--kernel hpo_pi_gru`). |
| `--no-run` | Pass `--no-run` (Quick Save) to `kaggle kernels push` without starting an immediate GPU run. |
| `--accelerator <acc>` | Pass `--accelerator <acc>` (e.g. `NvidiaTeslaT4`) to `kaggle kernels push`. |
| `-m, --message <text>` | Custom dataset version note when updating an existing dataset. |

> **Important:** Wait until Kaggle finishes ingesting `pipetwin-v4-1-prod8k-scada` and `pipetwin-train-lib` (usually 1–2 minutes after initial upload) before pushing kernels for the first time if Kaggle reports dataset-not-ready errors, or re-run with `--only-kernels`.

---

## 6. Kaggle Secrets & `GPU T4 x2` Accelerator Setup

### 6.1 Kaggle Secrets (`Add-ons -> Secrets`)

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

### 6.2 Selecting `GPU T4 x2` Accelerator

All 10 `kernel-metadata.json` manifests enable GPU (`"enable_gpu": true`) and outbound internet (`"enable_internet": true` for webhook telemetry and Layer-2 mirroring). Because Kaggle's CLI does not expose a dedicated `T4 x2` vs `P100` enum in `kernel-metadata.json` (use `--accelerator` in `push_kaggle_assets.sh` or set in UI):

1. Open each pushed kernel in the Kaggle Web UI.
2. In the right-hand **Session options** panel, set:
   - **Accelerator:** `GPU T4 x2` (2x 16 GB Tesla T4) for `hpo_*` / `train_*` (or `GPU T4` for `bench_*`)
   - **Internet:** `On`
3. Click **Save Version -> Save & Run All (Commit)** to enqueue the background run.

How `pipetwin_train` utilizes `GPU T4 x2` automatically:

- **Stage-A HPO (`hpo_*`):** Detects `torch.cuda.device_count() >= 2` and spawns two parallel Optuna worker processes pinned to `cuda:0` and `cuda:1`, sharing `/kaggle/working/runs/optuna_<arch>.log` via Optuna `JournalStorage` (`JournalFileBackend`), falling back to pure-`sqlite3` WAL (`optuna_<arch>.db`) only when `optuna` is unavailable.
- **Stage-B Training (`train_*`):** Launches 2-rank PyTorch `DistributedDataParallel` (`nccl`) with `batch_size=256` per GPU (`512` effective) and FP16 AMP (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`), while keeping `TorchPVTTable`, `DSTIReconstructor`, `PhysicsInformedLoss`, `_compute_barotropic_skip`, and `M6_iukf` MHE strictly in `float32`.

### 6.3 Optional Environment Overrides

Each training/HPO kernel's thin `run.py` delegates to `pipetwin_train.run_hpo_kernel` or `pipetwin_train.run_stage_b_kernel`, while benchmark kernels' `script.py` invoke `run_calibration_benchmark` or `run_final_multi_arch_benchmark`:

- `PIPETWIN_PROJECTION_TAG` (default: `proj_1h_lh13_lf168_modal_scada`; switch to `proj_1h_lh13_lf168_modal_clean` for oracle ablation)
- `PIPETWIN_MAX_SESSION_HOURS` (default: `10.5`)
- `PIPETWIN_N_TRIALS` (default: `12` for Stage-A HPO)
- `PIPETWIN_STAGE_B_EPOCHS` (default: `80` for Stage-B)
- `PIPETWIN_BATCH_SIZE` (default: `256` per GPU)
- `PIPETWIN_RUN_MHE` (default: `1`), `PIPETWIN_MHE_CALIBRATOR` (default: `M6_iukf`), `PIPETWIN_FRESH_START`
- `PIPETWIN_BENCH_SMOKE` (default: `0`), `PIPETWIN_BENCH_METHODS` (default: all `10` methods `M0`–`M7`, `M6_huber`, `M6_iukf`)
- `PIPETWIN_DATA_DIR`, `PIPETWIN_WORK_DIR`, `PIPETWIN_INPUT_ROOT`, `PIPETWIN_LIB_DIR`, `PIPETWIN_ALLOW_CPU_FALLBACK`

---

## 7. Ten-Kernel Queue Runbook

| Wave / Stage | Directory & Metadata | Kaggle Kernel Slug | Arch / Scope | Upstream `kernel_sources` | Primary Outputs (`/kaggle/working/runs/`) |
|---|---|---|---|---|---|
| Stage A | [`kernels/hpo_pi_gru/`](kernels/hpo_pi_gru/kernel-metadata.json) | `pipetwin-v4-1-hpo-pi-gru` | `pi_gru` | *(none on v1)* | `optuna_pi_gru.log`, `best_hparams.json` |
| Stage A | [`kernels/hpo_pi_lstm/`](kernels/hpo_pi_lstm/kernel-metadata.json) | `pipetwin-v4-1-hpo-pi-lstm` | `pi_lstm` | *(none on v1)* | `optuna_pi_lstm.log`, `best_hparams.json` |
| Stage A | [`kernels/hpo_fno_film/`](kernels/hpo_fno_film/kernel-metadata.json) | `pipetwin-v4-1-hpo-fno-film` | `fno_film` | *(none on v1)* | `optuna_fno_film.log`, `best_hparams.json` |
| Stage A | [`kernels/hpo_transformer/`](kernels/hpo_transformer/kernel-metadata.json) | `pipetwin-v4-1-hpo-transformer` | `transformer` | *(none on v1)* | `optuna_transformer.log`, `best_hparams.json` |
| Stage B | [`kernels/train_pi_gru/`](kernels/train_pi_gru/kernel-metadata.json) | `pipetwin-v4-1-train-pi-gru` | `pi_gru` | `pipetwin-v4-1-hpo-pi-gru` *(or locked [`best_hparams_pi_gru.json`](kernels/train_pi_gru/best_hparams_pi_gru.json))* | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Stage B | [`kernels/train_pi_lstm/`](kernels/train_pi_lstm/kernel-metadata.json) | `pipetwin-v4-1-train-pi-lstm` | `pi_lstm` | `pipetwin-v4-1-hpo-pi-lstm` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Stage B | [`kernels/train_fno_film/`](kernels/train_fno_film/kernel-metadata.json) | `pipetwin-v4-1-train-fno-film` | `fno_film` | `pipetwin-v4-1-hpo-fno-film` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Stage B | [`kernels/train_transformer/`](kernels/train_transformer/kernel-metadata.json) | `pipetwin-v4-1-train-transformer` | `transformer` | `pipetwin-v4-1-hpo-transformer` | `checkpoint_{best,last}.pt`, `eval_scorecard.json`, `predictions_eval.parquet` |
| Bench Arena | [`kernels/bench_calibration_pi_gru/`](kernels/bench_calibration_pi_gru/kernel-metadata.json) | `pipetwin-v4-1-bench-calibration-pi-gru` | `pi_gru` (`240` scen × `10` methods) | `pipetwin-v4-1-train-pi-gru` | `calibration_leaderboard.csv`, `calibration_decision_report.json`, `calibration_predictions.parquet` |
| Final Suite | [`kernels/bench_final_multi_arch/`](kernels/bench_final_multi_arch/kernel-metadata.json) | `pipetwin-v4-1-bench-final-multi-arch` | All 4 Stage-B archs | All 4 `train_*` kernels | `final_benchmark/{master_leaderboard.csv,master_scorecard.json,master_predictions.parquet,figures_300dpi/,latex_tables/,structured_logs/}` |

### Recommended Queue Order

1. **Wave 1 (PI-GRU `v2.3` Validation & Calibration Gate):** Run `pipetwin-v4-1-train-pi-gru` (using locked `best_hparams_pi_gru.json`) followed by `pipetwin-v4-1-bench-calibration-pi-gru` to confirm `D-1`..`D-5` and `M6_iukf` across all `240` scenarios.
2. **Wave 2 (Multi-Architecture HPO & Stage-B Training):** Run `hpo_{pi_lstm,fno_film,transformer}` (respecting Kaggle's concurrent GPU session limit; queue 2 at a time on free accounts), verify `best_hparams.json` via the `COMPLETED` webhook, then run `train_{pi_lstm,fno_film,transformer}`.
3. **Wave 3 (Unified Multi-Architecture Benchmark & Publication Bundle):** Run `pipetwin-v4-1-bench-final-multi-arch` to export unified 6-pillar metrics, 300-DPI PNG/PDF figures (`fig01`–`fig06`), 5 `booktabs` LaTeX tables, `master_predictions.parquet`, and SHA-256 `structured_logs/`.

---

## 8. Watchdog Pause & Self-Chaining (v2+ Resumption)

Every kernel enforces a `10.5 h` wall-clock watchdog (`PIPETWIN_MAX_SESSION_HOURS=10.5`) checked before every Optuna trial and every Stage-B epoch:

- When `elapsed_h >= 10.5`, the runtime flushes `checkpoint_last.pt` / `optuna_<arch>.log` / `metrics_history.json`, calls `ArtifactMirror.sync()`, emits a `WATCHDOG_PAUSED` webhook alert, and exits cleanly with exit code `0` so Kaggle commits `/kaggle/working/` outputs cleanly (preventing a `12 h` hard-kill loss).

### Enabling Self-Chaining for v2+ Runs

Kaggle forbids referencing a kernel's own slug in `kernel_sources` during initial v1 creation (before v1 exists). After v1 finishes or pauses at `10.5 h`, re-push with `--enable-self-chain`:

```bash
# Re-push a single paused kernel with self-chaining enabled (v2+)
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username> \
    --only-kernels --kernel train_transformer --enable-self-chain

# Or enable self-chaining across all 10 kernels after v1 exists
bash scripts/push_kaggle_assets.sh --user <your_kaggle_username> \
    --only-kernels --enable-self-chain
```

`--enable-self-chain` appends `<user>/<own-slug>` to `kernel_sources` only inside the temporary staging copy, keeping tracked `kaggle/kernels/*/kernel-metadata.json` files clean in Git. On startup, Layer-1 persistence scans `/kaggle/input/<own-slug>/` and Layer-2 `ArtifactMirror.restore()` pulls the newest snapshot, automatically resuming from the last completed trial or epoch.

---

## 9. Pull Results, Run Tests & Inspect in Local EDA Studio

After each Stage-B or benchmark kernel reports `COMPLETED`, pull and validate its outputs locally:

```bash
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --user <your_kaggle_username>
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-lstm --user <your_kaggle_username>
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-fno-film --user <your_kaggle_username>
bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-transformer --user <your_kaggle_username>
```

[`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh) downloads kernel outputs into `data/projections_prod/eval_runs/<slug>/`, normalizes `runs/predictions_eval.parquet` and `runs/eval_scorecard.json`, and validates all 10 required `sml-predictions-eval-v4.1` PyArrow columns (`scenario_id`, `t0_s`, `split`, `window_class`, `model_name`, `P_ends_pred`, `linepack_pred_kg`, `alpha_eps_hat`, `k_c_hat`, `eps_drift_hat`).

Launch local EDA Studio (`eda_studio/cli.py`) to compare all pulled neural surrogates against Gate C.4 causal baselines (`persistence`, `causal_steady_weymouth`, `damped_linear_extrap`) in **Tab 5 (Causal Baseline Arena)**:

```bash
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool_prod \
    --projections-dir data/projections_prod \
    --default-view pool-v4.1-prod-8k
```

Verify the full Kaggle regression & benchmark test suite locally (`30` tests across `6` modules in `tests/kaggle/`):

```bash
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/kaggle/ -v
```

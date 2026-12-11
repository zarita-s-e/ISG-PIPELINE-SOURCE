---
id: DOC-COLAB-TRAINING-GUIDE
title: "Google Colab GPU Surrogate Training, Optuna HPO & Online MHE Guide (Superseded)"
type: archive
status: archived
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/superseded
up: "[[00_MOC_PipeTwin_450]]"
---

# Google Colab GPU Surrogate Training, Optuna HPO & Online MHE Guide *(Superseded)*

> [!NOTE]
> **Superseded by [`docs/kaggle_training_guide.md`](../../docs/kaggle_training_guide.md) (`SPEC-KAGGLE-TRAIN-V1.0`):** Active GPU surrogate training, parallel Optuna HPO, Dual-T4 DDP, dual-layer persistence, and remote CLI orchestration now live under [`kaggle/README.md`](../../kaggle/README.md). The legacy 12-cell Colab HPO notebook has been archived at [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb).

**Author:** Phd. PE. S. E. ZARITA  
**Archived HPO Notebook:** [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb)  
**Companion Benchmark Notebook:** [`notebooks/colab_gpu_train_benchmark_v4_1.ipynb`](../../notebooks/colab_gpu_train_benchmark_v4_1.ipynb)  
**Active Replacement Guide:** [`docs/kaggle_training_guide.md`](../../docs/kaggle_training_guide.md)  
**Specifications:** [`specs/spec_kaggle_training_v1.md`](../../specs/spec_kaggle_training_v1.md) · [`archive/specs_superseded/spec_colab_training_hpo_v1.md`](../specs_superseded/spec_colab_training_hpo_v1.md) · [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](../../specs/spec_prod_8k_pipeline_colab_eda_v1.md)

---

## 1. Self-Contained Colab Architecture

Both v4.1 Colab GPU notebooks are designed for **zero-friction, disconnect-resilient GPU training** on Google Colab (L4, A100, or T4):

- **Self-Contained HPO Notebook (`colab_gpu_train_hpo_v4_1.ipynb`, 12 cells):** Zero `git clone` or local repository imports required; embeds `auto_hardware_profile()`, `InMemoryTensorDataset` & `ParquetShardDataset`, `PipelineNormalizer`, differentiable `TorchPVTTable`, frozen `DSTIReconstructor`, 5-term subsampled-`L_grad` `PhysicsInformedLoss`, all 4 $\theta$-conditioned surrogate architectures, resumable multi-fidelity Optuna SQLite HPO, wall-clock `BUDGET_CONFIG` watchdog, frozen-surrogate L-BFGS Online MHE, and Two-Layer CUSUM fault isolation directly inside the notebook.
- **Adaptive Local NVMe Staging & In-RAM Preloading (Zero Drive FUSE Streaming):** Uncompressed `.tar` handoff bundles are copied from Google Drive (`/content/drive/MyDrive/pipetwin_v4_1/`), verified cryptographically with `sha256sum -c sha256sums.txt`, and extracted onto fast local Colab NVMe (`/content/pipetwin_data/`). On High-RAM `L4`/`A100` runtimes (`avail RAM > 16 GiB`), Cell 4 preloads `train` (`~3.4 GiB`) and `val` (`~0.4 GiB`) once into contiguous pinned CPU tensors (`0 ms` Parquet decompression overhead per epoch); on `T4`, streaming `ParquetShardDataset` (`num_workers=2`, `prefetch_factor=4`, `persistent_workers=True`) keeps RAM bounded.
- **Disconnect Resilience & Compute-Budget Watchdog (`SPEC-COLAB-BUDGET-V1.0`):** Optuna SQLite studies (`optuna_<arch>.db`, using the `v1_budget` study suffix when `HPO_TRAIN_FRACTION < 1.0`), every-epoch `checkpoint_last.pt` / `checkpoint_best.pt`, training histories, and `predictions_eval.parquet` flush atomically to Google Drive (`MyDrive/pipetwin_v4_1/runs/`). `BUDGET_CONFIG` enforces `MAX_SESSION_HOURS = 4.0`, `SAFETY_MARGIN_HOURS = 0.5`, and `MAX_EPOCH_SECONDS_WARN = 150.0` so HPO and Stage-B pause cleanly with resume instructions before Colab timeout.

---

## 2. Step-by-Step Workflow

### Step 1 — Export Verified Handoff Bundles Locally

Running [`scripts/run_prod_8k_local.sh`](../../scripts/run_prod_8k_local.sh) produces `dist_colab/` (~`1.07 GiB` total):
- `pipetwin_v4_1_prod8k_modal_scada.tar` (`~548 MiB`, `79,261` Virtual SCADA windows across 6 splits)
- `pipetwin_v4_1_prod8k_modal_clean.tar` (`~545 MiB`, `79,261` Clean Oracle ablation windows)
- `gerg2008_pvt_50x50_<sha8>.npz` (`72.8 KiB`, content-addressed GERG-2008 PVT table)
- `prod8k_handoff_manifest.json` & `sha256sums.txt`

Upload the `dist_colab/` contents to `MyDrive/pipetwin_v4_1/` in Google Drive.

### Step 2 — Configure Cell 1 & Run Bootstrap (Cells 1–4)

In the archived [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb), configure `CONFIG` (or set `PIPETWIN_*` environment variables for headless/automated execution):

| Config / Env Var | Default | Description |
|---|---|---|
| `PIPETWIN_ACTIVE_ARCH` | `pi_gru` | Surrogate architecture: `pi_gru`, `pi_lstm`, `fno_film`, `transformer` |
| `PIPETWIN_PROJECTION_TAG` | `proj_1h_lh13_lf168_modal_scada` | Switch to `proj_1h_lh13_lf168_modal_clean` for clean oracle ablation |
| `PIPETWIN_N_TRIALS` | `12` | Number of Optuna trials (`2` seeded defaults + `10` TPE, resumable from Drive SQLite DB) |
| `PIPETWIN_HPO_TRAIN_FRACTION` | `0.50` | Deterministic stratified training subset fraction for Stage-A HPO (`val` always `100%`) |
| `PIPETWIN_HPO_MAX_EPOCHS` | `18` | Max epochs per Optuna HPO trial (`Hyperband(min=4, max=18, rf=3)`, `e_start=3, e_ramp=5`) |
| `PIPETWIN_STAGE_B_EPOCHS` | `80` | Full `100%`-data Stage-B training epochs (`patience=12`, every-epoch `checkpoint_last.pt`) |
| `PIPETWIN_MAX_SESSION_HOURS` | `4.0` | Hard wall-clock session watchdog limit (`SAFETY_MARGIN_HOURS=0.5`, warn if epoch `> 150s`) |

Cell 1 automatically selects the optimal hardware profile (`T4`: `batch_size=256`, `float16 + GradScaler`, NVMe stream; `L4`/`A100`: `batch_size=512`, `bfloat16`, TF32, `torch.compile(mode="reduce-overhead")`, in-RAM preloading when available RAM `> 16 GiB`). Cell 4 executes the pre-training **Gate D GPU Parity Check**, verifying `TorchPVTTable` `m0_eos` relative error `< 1e-4`.

---

## 3. Surrogate Model Registry & Physics-Informed Loss

### 3.1 Unified $\theta$-Conditioned Surrogate Contract

Every model in `MODEL_REGISTRY` accepts strictly causal inputs `(X_hist, P_0_ends, U_fut, theta)` — where $\theta = [\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}}]$ modulates hidden representations via **FiLM (Feature-wise Linear Modulation)** (`FiLMModulator`) — and predicts endpoint pressures `P_ends_fut` `(B, 168, 2)`, 38 DST-I interior modal coefficients `mode_psi` `(B, 168, 38)`, and 39 segment flow deviations `delta_F_seg` `(B, 168, 39)`:

| Registry Key | Class | Inductive Bias | Key HPO Search-Space Hyperparameters (`SPEC-COLAB-BUDGET-V1.0`) |
|---|---|---|---|
| `pi_gru` | `PIGRU` | Fused cuDNN GRU + FiLM $\theta$-conditioning | `hidden_dim ∈ {128,192,256}`, `num_layers ∈ {2,3}`, `dropout ∈ [0,0.15]`, `lr ∈ [5e-4,3e-3]` |
| `pi_lstm` | `PILSTM` | Fused cuDNN LSTM + FiLM $\theta$-conditioning | `hidden_dim ∈ {128,192,256}`, `num_layers ∈ {2,3}`, `dropout ∈ [0,0.15]`, `lr ∈ [5e-4,3e-3]` |
| `fno_film` | `FNOFiLM` | 1-D Spectral Fourier Neural Operator (`_SpectralConv1d`) + FiLM | `width ∈ {64,96,128,192}`, `num_layers ∈ {3,4}`, `fourier_modes ∈ {16,24,32}` |
| `transformer` | `PipelineTransformer` | Causal temporal self-attention + sinusoidal PE + FiLM | `d_model ∈ {128,192,256}`, `num_layers ∈ {3,4}`, `n_heads ∈ {4,8}` |

### 3.2 Frozen `DSTIReconstructor` & 5-Term `PhysicsInformedLoss`

Predictions pass through the frozen analytical `float32` `DSTIReconstructor` to recover all 40 nodal pressures $P_{0..39}(t)$, then enter the 5-term warmup-scheduled `PhysicsInformedLoss` (Optuna tunes `w2, w3 ∈ [0.05, 0.50]` with fixed `w1 = 1.0`, `w4 = 1.0`, `w5 = 0.10`, `weight_decay = 1e-4`, and hardware-locked `batch_size`):
1. **Endpoint, Flow & Linepack Supervision ($L_{\text{data}}$, `w1 = 1.0`):** Huber ($\delta = 0.5\text{ bar}$) on `P_ends_fut` & `mode_dP_bar` + normalized MSE on `delta_F_seg` & `linepack_kg`.
2. **Parseval Modal Energy ($L_{\text{modal}}$, `w4 = 1.0`):** Physical-unit $\text{bar}^2$ MSE across all 38 orthonormal DST-I modes.
3. **Barotropic Continuity ($L_{\text{mass}}$, `w2 ∈ [0.05, 0.50]`):** Drift-corrected finite-volume linepack rate vs. net boundary mass flow.
4. **GERG-2008 EOS Linepack ($L_{\text{eos}}$, `w3 ∈ [0.05, 0.50]`):** Differentiable `TorchPVTTable` half-cell linepack relative MSE vs. ground-truth `linepack_kg`.
5. **Steady-State Branch Decoupling ($L_{\text{grad}}$, `w5 = 0.10`):** Enforces $\partial P_{\text{ends,steady}}/\partial k_c \to 0$ on steady windows ($a(\tau) \le 10^{-12}\text{ bar}^2/\text{s}^2$) inside `_double_backward_safe_context` (AMP, cuDNN RNN, and Flash SDPA disabled, `torch.compile` unwrapped). Evaluated every `GRAD_EVERY_N_STEPS = 4` steps on at most `MAX_GRAD_SAMPLES = 32` steady windows per batch, scaled by `4.0` to preserve unbiased gradient magnitude.

---

## 4. Frozen-Surrogate Online MHE & Two-Layer CUSUM

Cell 11 benchmarks online operational adaptation using the frozen trained surrogate:

- **Excitation-Gated MAP Regularization (`excitation_map_weights`):** Computes $\lambda_{k_c}(a(\tau)) = \lambda_{k_c,\text{base}} + (\lambda_{k_c,\text{steady}} - \lambda_{k_c,\text{base}}) / (1 + a(\tau)/a_{\text{ref}})$, tightly anchoring $k_c$ during quiescent operation ($a(\tau) \le 10^{-12}$) while releasing it smoothly to L-BFGS updates during dynamic linepack transients.
- **Two-Layer CUSUM Fault Isolation (`TwoLayerCUSUM`):** Monitors common-mode ($r_{\text{cm}}$) and differential ($r_{\text{diff}}$) pressure innovations to distinguish true hydraulic drift from single-station sensor faults, triggering MHE freeze-and-shadow isolation cleanly.

---

## 5. Returning Predictions to Local EDA Studio

Cell 12 exports `predictions_eval.parquet` (all `16,176` held-out windows across `val`, `test`, and the 3 OOD packs) plus a compact JSON scorecard. Copy `predictions_eval.parquet` into your local projection folder and open View 4 → **Baseline Arena** in [`eda_studio/`](../../eda_studio/) (see [`docs/eda_studio_guide.md`](../../docs/eda_studio_guide.md)) to compare every trained model directly against Gate C.4 causal baselines.

For automated notebook validation tests (`nbformat` + `ast.parse` + CPU smoke test), run:

```bash
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/notebooks/ -v
```

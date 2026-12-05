# Google Colab GPU Surrogate Training, Optuna HPO & Online MHE Guide

**Author:** Phd. PE. S. E. ZARITA  
**Notebooks:** [`notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../notebooks/colab_gpu_train_hpo_v4_1.ipynb) · [`notebooks/colab_gpu_train_benchmark_v4_1.ipynb`](../notebooks/colab_gpu_train_benchmark_v4_1.ipynb)  
**Specifications:** [`specs/spec_colab_training_hpo_v1.md`](../specs/spec_colab_training_hpo_v1.md) · [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md)

---

## 1. Self-Contained Colab Architecture

Both v4.1 Colab GPU notebooks are designed for **zero-friction, disconnect-resilient GPU training** on Google Colab (L4, A100, or T4):

- **Self-Contained HPO Notebook (`colab_gpu_train_hpo_v4_1.ipynb`, 12 cells):** Zero `git clone` or local repository imports required; embeds `ParquetShardDataset`, `PipelineNormalizer`, differentiable `TorchPVTTable`, frozen `DSTIReconstructor`, 5-term `PhysicsInformedLoss`, all 4 $\theta$-conditioned surrogate architectures, resumable Optuna SQLite HPO, frozen-surrogate L-BFGS Online MHE, and Two-Layer CUSUM fault isolation directly inside the notebook.
- **Local NVMe Staging (Zero Drive FUSE Streaming):** Uncompressed `.tar` handoff bundles are copied from Google Drive (`/content/drive/MyDrive/pipetwin_v4_1/`), verified cryptographically with `sha256sum -c sha256sums.txt`, and extracted onto fast local Colab NVMe (`/content/pipetwin_data/`).
- **Disconnect Resilience:** Optuna SQLite studies (`pipetwin_v4_1_{arch}_{proj_tag}`), best checkpoints, training histories, and `predictions_eval.parquet` flush atomically to Google Drive (`MyDrive/pipetwin_v4_1/runs/`).

---

## 2. Step-by-Step Workflow

### Step 1 — Export Verified Handoff Bundles Locally

Running [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) produces `dist_colab/` (~`1.07 GiB` total):
- `pipetwin_v4_1_prod8k_modal_scada.tar` (`~548 MiB`, `79,261` Virtual SCADA windows across 6 splits)
- `pipetwin_v4_1_prod8k_modal_clean.tar` (`~545 MiB`, `79,261` Clean Oracle ablation windows)
- `gerg2008_pvt_50x50_<sha8>.npz` (`72.8 KiB`, content-addressed GERG-2008 PVT table)
- `prod8k_handoff_manifest.json` & `sha256sums.txt`

Upload the `dist_colab/` contents to `MyDrive/pipetwin_v4_1/` in Google Drive.

### Step 2 — Configure Cell 1 & Run Bootstrap (Cells 1–4)

In [`notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../notebooks/colab_gpu_train_hpo_v4_1.ipynb), configure `CONFIG` (or set `PIPETWIN_*` environment variables for headless/automated execution):

| Config / Env Var | Default | Description |
|---|---|---|
| `PIPETWIN_ACTIVE_ARCH` | `pi_gru` | Surrogate architecture: `pi_gru`, `pi_lstm`, `fno_film`, `transformer` |
| `PIPETWIN_PROJECTION_TAG` | `proj_1h_lh13_lf168_modal_scada` | Switch to `proj_1h_lh13_lf168_modal_clean` for clean oracle ablation |
| `PIPETWIN_N_TRIALS` | `24` | Number of Optuna TPE trials (resumable from Drive SQLite DB) |
| `PIPETWIN_STAGE_A_EPOCHS` | `15` | Epochs per Optuna HPO trial (with Hyperband/Median pruning) |
| `PIPETWIN_STAGE_B_EPOCHS` | `60` | Full training epochs for the winning HPO configuration |

Cell 4 executes the pre-training **Gate D GPU Parity Check**, verifying `TorchPVTTable` `m0_eos` relative error `< 1e-4` and confirming mixed-precision (`bfloat16` on L4/A100, `float16` + `GradScaler` on T4) readiness.

---

## 3. Surrogate Model Registry & Physics-Informed Loss

### 3.1 Unified $\theta$-Conditioned Surrogate Contract

Every model in `MODEL_REGISTRY` accepts strictly causal inputs `(X_hist, P_0_ends, U_fut, theta)` — where $\theta = [\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}}]$ modulates hidden representations via **FiLM (Feature-wise Linear Modulation)** (`FiLMModulator`) — and predicts endpoint pressures `P_ends_fut` `(B, 168, 2)`, 38 DST-I interior modal coefficients `mode_psi` `(B, 168, 38)`, and 39 segment flow deviations `delta_F_seg` `(B, 168, 39)`:

| Registry Key | Class | Inductive Bias | Key Search-Space Hyperparameters |
|---|---|---|---|
| `pi_gru` | `PIGRU` | Recurrent temporal dynamics + FiLM $\theta$-conditioning | `hidden_dim ∈ {128,192,256,384}`, `num_layers ∈ {2,3,4}`, `dropout` |
| `pi_lstm` | `PILSTM` | Gated cell-memory recurrence + FiLM $\theta$-conditioning | `hidden_dim ∈ {128,192,256,384}`, `num_layers ∈ {2,3,4}`, `dropout` |
| `fno_film` | `FNOFiLM` | 1-D Spectral Fourier Neural Operator (`_SpectralConv1d`) + FiLM | `width ∈ {64,96,128,192}`, `num_layers ∈ {3,4,6}`, `fourier_modes ∈ {16,24,32,48}` |
| `transformer` | `PipelineTransformer` | Causal temporal self-attention + sinusoidal PE + FiLM | `d_model ∈ {128,192,256}`, `num_layers ∈ {3,4,6}`, `n_heads` |

### 3.2 Frozen `DSTIReconstructor` & 5-Term `PhysicsInformedLoss`

Predictions pass through the frozen analytical `float32` `DSTIReconstructor` to recover all 40 nodal pressures $P_{0..39}(t)$, then enter the 5-term warmup-scheduled `PhysicsInformedLoss` (`w2, w3, w4, w5` jointly tuned by Optuna):
1. **Endpoint & Modal Supervision ($L_1$):** Normalized Huber/MSE loss on `P_ends_fut`, `mode_psi_00..37`, and `delta_F_seg_00..38`.
2. **Global Linepack Conservation ($L_2$, weight `w2`):** Differentiable `TorchPVTTable` half-cell linepack vs. net boundary mass flow integral.
3. **Origin Continuity ($L_3$, weight `w3`):** Smooth $t_0 \to t_1$ continuity anchored to `P_0_ends`.
4. **Steady-State Branch Decoupling ($L_4$, weight `w4`):** Enforces $\partial P_{\text{steady}}/\partial k_c \to 0$ on steady windows ($a(\tau) \le 10^{-12}\text{ bar}^2/\text{s}^2$) inside a double-backward-safe context (AMP, cuDNN RNN, and Flash SDPA disabled cleanly during `create_graph=True`).
5. **Spatial Pressure-Gradient Smoothness / Monotonicity ($L_5$, weight `w5`):** Regularizes unphysical spatial ringing along the 40-node axial profile.

---

## 4. Frozen-Surrogate Online MHE & Two-Layer CUSUM

Cell 11 benchmarks online operational adaptation using the frozen trained surrogate:

- **Excitation-Gated MAP Regularization (`excitation_map_weights`):** Computes $\lambda_{k_c}(a(\tau)) = \lambda_{k_c,\text{base}} + (\lambda_{k_c,\text{steady}} - \lambda_{k_c,\text{base}}) / (1 + a(\tau)/a_{\text{ref}})$, tightly anchoring $k_c$ during quiescent operation ($a(\tau) \le 10^{-12}$) while releasing it smoothly to L-BFGS updates during dynamic linepack transients.
- **Two-Layer CUSUM Fault Isolation (`TwoLayerCUSUM`):** Monitors common-mode ($r_{\text{cm}}$) and differential ($r_{\text{diff}}$) pressure innovations to distinguish true hydraulic drift from single-station sensor faults, triggering MHE freeze-and-shadow isolation cleanly.

---

## 5. Returning Predictions to Local EDA Studio

Cell 12 exports `predictions_eval.parquet` (all `16,176` held-out windows across `val`, `test`, and the 3 OOD packs) plus a compact JSON scorecard. Copy `predictions_eval.parquet` into your local projection folder and open View 4 → **Baseline Arena** in [`eda_studio/`](../eda_studio/) (see [`docs/eda_studio_guide.md`](eda_studio_guide.md)) to compare every trained model directly against Gate C.4 causal baselines.

For automated notebook validation tests (`nbformat` + `ast.parse` + CPU smoke test), run:

```bash
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/notebooks/ -v
```

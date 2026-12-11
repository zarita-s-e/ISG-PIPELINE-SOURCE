---
id: SPEC-COLAB-TRAIN-HPO-V1.0
title: "SPEC-COLAB-TRAIN-HPO-V1.0: Self-Contained Colab GPU Surrogate Training, Optuna HPO & Online MHE (Superseded)"
type: archive
status: archived
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/superseded
up: "[[00_MOC_PipeTwin_450]]"
---

# `SPEC-COLAB-TRAIN-HPO-V1.0`: Self-Contained Colab GPU Surrogate Training, Optuna HPO & Online MHE *(Superseded)*

> [!NOTE]
> **Superseded by [`SPEC-KAGGLE-TRAIN-V1.0`](../../specs/spec_kaggle_training_v1.md):** Production GPU training, parallel Optuna HPO, FP16 Dual-T4 DDP, dual-layer persistence, and webhook telemetry have migrated to the modular Kaggle package (`kaggle/lib/pipetwin_train/`) and 8 queueable kernels (`kaggle/kernels/`). The legacy 12-cell Colab HPO notebook is archived at [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb).

**Document ID:** `SPEC-COLAB-TRAIN-HPO-V1.0` *(amended by `SPEC-COLAB-BUDGET-V1.0`; superseded by `SPEC-KAGGLE-TRAIN-V1.0`)*  
**Status:** Superseded / Archived  
**Author:** Phd. PE. S. E. ZARITA  
**Archived Primary Notebook:** [`archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb)  
**Companion Benchmark Notebook:** [`notebooks/colab_gpu_train_benchmark_v4_1.ipynb`](../../notebooks/colab_gpu_train_benchmark_v4_1.ipynb)  
**Replacement Specification:** [`specs/spec_kaggle_training_v1.md`](../../specs/spec_kaggle_training_v1.md)

---

## 1. Objective & Self-Contained Mandate

`SPEC-COLAB-TRAIN-HPO-V1.0` (as amended by `SPEC-COLAB-BUDGET-V1.0`) specifies a self-contained, compute-budget-optimized Google Colab GPU training, hyperparameter optimization (HPO), and frozen-surrogate Moving Horizon Estimation (MHE) benchmark suite operating on verified **PipeTwin-450** Phase-2 handoff bundles (`pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada` and `modal_clean`):

- **Zero External Code Imports:** Every PyTorch dataset/sampler (`InMemoryTensorDataset` & `ParquetShardDataset`), normalizer, differentiable `TorchPVTTable`, frozen `DSTIReconstructor`, 5-term `PhysicsInformedLoss`, 4-architecture `MODEL_REGISTRY`, resumable Optuna SQLite runner, wall-clock `BUDGET_CONFIG` watchdog, L-BFGS `OnlineMHEEvaluator`, and `TwoLayerCUSUM` detector lives directly inside the 12-cell notebook.
- **Auto-Hardware Profile & Local NVMe / In-RAM Preloading:** Extracts Drive-backed `.tar` bundles to `/content/pipetwin_data/` after cryptographic `sha256sum -c` verification (zero Drive FUSE I/O during training). `auto_hardware_profile()` locks optimal hardware settings: `L4`/`A100` High-RAM (`> 16 GiB` avail RAM) use `batch_size=512`, `bfloat16`, TF32 matmuls, `torch.compile(mode="reduce-overhead")`, and `InMemoryTensorDataset` (`num_workers=0`); `T4` uses `batch_size=256`, `float16 + GradScaler`, and streaming `ParquetShardDataset` (`num_workers=2`, `prefetch_factor=4`, `persistent_workers=True`).
- **Disconnect Resilience & Budget Watchdog:** Atomic every-epoch `checkpoint_last.pt` / `checkpoint_best.pt`, Optuna SQLite study databases (`optuna_<arch>.db` with `v1_budget` study suffix when `HPO_TRAIN_FRACTION < 1.0`), metrics histories, and `predictions_eval.parquet` flush to `/content/drive/MyDrive/pipetwin_v4_1/runs/`. `BUDGET_CONFIG` enforces `MAX_SESSION_HOURS=4.0`, `SAFETY_MARGIN_HOURS=0.5`, and `MAX_EPOCH_SECONDS_WARN=150.0` with graceful halt-and-resume banners.
- **Environment Overrides:** Supports `PIPETWIN_*` environment variables (`PIPETWIN_ACTIVE_ARCH`, `PIPETWIN_PROJECTION_TAG`, `PIPETWIN_N_TRIALS`, `PIPETWIN_HPO_TRAIN_FRACTION`, `PIPETWIN_MAX_SESSION_HOURS`, etc.) for automated testing and multi-architecture sweeps.

---

## 2. Unified $\theta$-Conditioned Surrogate Contract (§3)

All architectures subclass `BasePipelineSurrogate` and accept strictly causal inputs:
- `X_hist`: `(B, 13, 6)` normalized `[-12 h, 0 h]` SCADA lookback (`P_in, m_in_obs, T_in, P_out, m_out, T_out`)
- `P_0_ends`: `(B, 2)` physical `bar` origin endpoint pressures
- `U_fut`: `(B, 168, 4)` normalized `[+1 h, +168 h]` scheduled boundary controls
- `theta`: `(B, 3)` normalized physical parameters `[\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}}]` injected via `FiLMModulator` layers (`(1 + d_gamma) * h + beta`)

Outputs:
- `P_ends_fut`: `(B, 168, 2)` physical `bar` endpoint forecasts
- `mode_psi`: `(B, 168, 38)` interior DST-I modal coefficients reconstructed to all `40` nodes via frozen `DSTIReconstructor`
- `delta_F_seg`: `(B, 168, 39)` compressible segment flow deviations

### Supported Architectures (`MODEL_REGISTRY`)
1. `pi_gru` (`PIGRU`): Multi-layer GRU with FiLM $\theta$-modulation.
2. `pi_lstm` (`PILSTM`): Multi-layer LSTM with FiLM $\theta$-modulation.
3. `fno_film` (`FNOFiLM`): 1-D Spectral Fourier Neural Operator (`_SpectralConv1d`) with FiLM $\theta$-modulation.
4. `transformer` (`PipelineTransformer`): Sinusoidal positional encoding + causal self-attention layers with FiLM $\theta$-modulation.

---

## 3. Differentiable Physics Loss & Double-Backward Safety

`PhysicsInformedLoss` combines supervised endpoint/flow/linepack errors ($L_{\text{data}}$, weight `w1 = 1.0`) and physical-unit `bar^2` 38-mode DST-I Parseval energy ($L_{\text{modal}}$, weight `w4 = 1.0`) with three warmup-weighted physics terms (`w2, w3, w5`):
- **$L_{\text{mass}}$ (`w2`, Barotropic Continuity):** Drift-corrected finite-volume linepack rate vs. net boundary mass flow.
- **$L_{\text{eos}}$ (`w3`, GERG-2008 EOS Linepack):** Differentiable `TorchPVTTable` half-cell linepack relative MSE vs. ground-truth `linepack_kg`.
- **$L_{\text{grad}}$ (`w5`, Steady-State Branch Decoupling):** Penalizes $\|\partial P_{\text{ends,steady}}/\partial k_c\|_2^2$ on steady windows ($a(\tau) \le 10^{-12}\text{ bar}^2/\text{s}^2$) via Hutchinson Rademacher probes inside `_double_backward_safe_context` (disabling AMP, cuDNN RNN kernels, and Flash/MemEff SDPA, and unwrapping `torch.compile` `_orig_mod` so `create_graph=True` succeeds reliably on CPU and CUDA). Per `SPEC-COLAB-BUDGET-V1.0 §2.3`, `L_grad` is evaluated every `GRAD_EVERY_N_STEPS = 4` optimizer steps (`step_idx % 4 == 0`) on at most `MAX_GRAD_SAMPLES = 32` steady windows per batch, scaled by `4.0` to preserve unbiased expected gradient magnitude while cutting autograd overhead by `~75%`.

---

## 4. Two-Stage Multi-Fidelity Optuna HPO & Online MHE / CUSUM Benchmark (§5–§6 & `SPEC-COLAB-BUDGET-V1.0`)

- **Stage A (Multi-Fidelity Resumable Optuna SQLite HPO):** Trains on a deterministic class-stratified `50%` training subset (`31.5k` windows; `val` remains `100%`) across `N_TRIALS = 12` (`2` seeded default configurations + `10` multivariate TPE trials) with `HyperbandPruner(min_resource=4, max_resource=18, reduction_factor=3)` and accelerated HPO physics warmup (`e_start=3, e_ramp=5`). Locks `batch_size` to the hardware profile (`256` on `T4`, `512` on `L4`/`A100`) and fixes `weight_decay = 1e-4`, `w4 = 1.0`, `w5 = 0.10`, focusing all `12` trials on high-signal parameters (`hidden_dim ∈ {128, 192, 256}`, `num_layers ∈ {2, 3}` for recurrent models; `dropout ∈ [0.0, 0.15]`, `learning_rate ∈ [5e-4, 3e-3]`, `w2 ∈ [0.05, 0.50]`, `w3 ∈ [0.05, 0.50]`). Preserves `optuna_<arch>.db` using a `v1_budget` study suffix when `HPO_TRAIN_FRACTION < 1.0` and enforces the `MAX_SESSION_HOURS` watchdog callback before each new trial.
- **Stage B (Full `100%` Data Training & 5-Split Evaluation):** Retrains winning hyperparameters on `100%` (`63.1k`) windows for `80` epochs (`patience = 12`, standard `e_start = 5, e_ramp = 10` warmup) with every-epoch atomic `checkpoint_last.pt` auto-resume and between-epoch watchdog checks, then evaluates across `val`, `test`, `ood_v4_0_amplitude`, `ood_v4_0_corner_mhe`, and `ood_v4_0_functional_zeroshot`, stratified by `window_class`, exporting `predictions_eval.parquet`.
- **Excitation-Gated Online MHE (`OnlineMHEEvaluator`):** Optimizes $\theta$ online via L-BFGS on the frozen surrogate using rational excitation gating $\lambda_{k_c}(a(\tau)) = \lambda_{k_c,\text{base}} + (\lambda_{k_c,\text{steady}} - \lambda_{k_c,\text{base}}) / (1 + a(\tau)/a_{\text{ref}})$ to preserve steady-state identifiability.
- **Two-Layer CUSUM (`TwoLayerCUSUM`):** Monitors common-mode ($r_{\text{cm}}$) and differential ($r_{\text{diff}}$) pressure innovations to trigger MHE freeze-and-shadow sensor fault isolation.

---

## 5. Verification

- Notebook structural, AST, and CPU smoke tests: `tests/notebooks/`.
- Companion guide: [`archive/reports_legacy/colab_training_guide.md`](../reports_legacy/colab_training_guide.md).

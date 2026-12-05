# `SPEC-COLAB-TRAIN-HPO-V1.0`: Self-Contained Colab GPU Surrogate Training, Optuna HPO & Online MHE

**Document ID:** `SPEC-COLAB-TRAIN-HPO-V1.0`  
**Status:** Active / Verified  
**Author:** Phd. PE. S. E. ZARITA  
**Primary Notebook:** [`notebooks/colab_gpu_train_hpo_v4_1.ipynb`](../notebooks/colab_gpu_train_hpo_v4_1.ipynb)  
**Companion Notebook:** [`notebooks/colab_gpu_train_benchmark_v4_1.ipynb`](../notebooks/colab_gpu_train_benchmark_v4_1.ipynb)

---

## 1. Objective & Self-Contained Mandate

`SPEC-COLAB-TRAIN-HPO-V1.0` specifies a self-contained Google Colab GPU training, hyperparameter optimization (HPO), and frozen-surrogate Moving Horizon Estimation (MHE) benchmark suite operating on verified **PipeTwin-450** Phase-2 handoff bundles (`pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada` and `modal_clean`):

- **Zero External Code Imports:** Every PyTorch dataset/sampler, normalizer, differentiable `TorchPVTTable`, frozen `DSTIReconstructor`, 5-term `PhysicsInformedLoss`, 4-architecture `MODEL_REGISTRY`, resumable Optuna SQLite runner, L-BFGS `OnlineMHEEvaluator`, and `TwoLayerCUSUM` detector lives directly inside the 12-cell notebook.
- **Local NVMe Staging:** Extracts Drive-backed `.tar` bundles to `/content/pipetwin_data/` after cryptographic `sha256sum -c` verification — zero Drive FUSE I/O during training.
- **Disconnect Resilience:** Atomic checkpoints, Optuna SQLite study databases (`pipetwin_v4_1_{arch}_{proj_tag}`), metrics histories, and `predictions_eval.parquet` flush to `/content/drive/MyDrive/pipetwin_v4_1/runs/`.
- **Environment Overrides:** Supports `PIPETWIN_*` environment variables (`PIPETWIN_ACTIVE_ARCH`, `PIPETWIN_PROJECTION_TAG`, `PIPETWIN_N_TRIALS`, etc.) for automated testing and multi-architecture sweeps.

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

`PhysicsInformedLoss` combines supervised endpoint/modal/flow errors ($L_1$) with four warmup-weighted physics terms (`w2..w5`):
- **$L_2$ (Global Linepack Conservation):** Half-cell linepack evaluated through differentiable `TorchPVTTable` vs. integrated net boundary mass flow.
- **$L_3$ (Origin Continuity):** $t_0 \to t_1$ pressure jump consistency anchored on `P_0_ends`.
- **$L_4$ (Steady-State Branch Decoupling):** Penalizes $\|\partial P_{\text{steady}}/\partial k_c\|$ on steady windows ($a(\tau) \le 10^{-12}\text{ bar}^2/\text{s}^2$) inside `_double_backward_safe_context` (disabling AMP, cuDNN RNN kernels, and Flash/MemEff SDPA so `create_graph=True` succeeds reliably on both CPU and CUDA).
- **$L_5$ (Spatial Smoothness):** Regularizes axial spatial ringing across the 40 reconstructed pressure nodes.

---

## 4. Two-Stage Optuna HPO & Online MHE / CUSUM Benchmark (§5–§6)

- **Stage A (Resumable Optuna SQLite HPO):** Tunes architecture width/depth/dropout, learning rate, weight decay, batch size, and physics weights (`w2 ∈ [0.05, 1.0]`, `w3 ∈ [0.05, 1.0]`, `w4 ∈ [0.20, 2.0]`, `w5 ∈ [0.00, 0.5]`) across `N_TRIALS` (default `24`).
- **Stage B (Full Training & 5-Split Evaluation):** Retrains winning hyperparameters and evaluates across `val`, `test`, `ood_v4_0_amplitude`, `ood_v4_0_corner_mhe`, and `ood_v4_0_functional_zeroshot`, stratified by `window_class`, exporting `predictions_eval.parquet`.
- **Excitation-Gated Online MHE (`OnlineMHEEvaluator`):** Optimizes $\theta$ online via L-BFGS on the frozen surrogate using rational excitation gating $\lambda_{k_c}(a(\tau)) = \lambda_{k_c,\text{base}} + (\lambda_{k_c,\text{steady}} - \lambda_{k_c,\text{base}}) / (1 + a(\tau)/a_{\text{ref}})$ to preserve steady-state identifiability.
- **Two-Layer CUSUM (`TwoLayerCUSUM`):** Monitors common-mode ($r_{\text{cm}}$) and differential ($r_{\text{diff}}$) pressure innovations to trigger MHE freeze-and-shadow sensor fault isolation.

---

## 5. Verification

- Notebook structural, AST, and CPU smoke tests: `tests/notebooks/`.
- Companion guide: [`docs/colab_training_guide.md`](../docs/colab_training_guide.md).

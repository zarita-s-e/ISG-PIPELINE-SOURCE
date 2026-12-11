---
id: ARCH-PIPETWIN-V2.4
title: "PipeTwin-450 v2.4.0 Surrogate, Calibration & FDI Architecture and Methodology"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/theory
  - pipetwin/training
  - pipetwin/calibration
  - pipetwin/fdi
aliases:
  - "v2.4.0 Architecture & Methodology"
  - "ARCH-PIPETWIN-V2.4"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "kaggle/lib/pipetwin_train/engine.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/calibrators.py"
  - "kaggle/lib/pipetwin_train/benchmark_viz.py"
---

# PipeTwin-450 `v2.4.0` Surrogate, Calibration & FDI Architecture and Methodology

* **Document ID:** `ARCH-PIPETWIN-V2.4`
* **Library Release:** `pipetwin_train v2.4.0` ([`kaggle/lib/pipetwin_train/__init__.py`](../kaggle/lib/pipetwin_train/__init__.py))
* **Governing Specifications:** [`specs/spec_pipetwin_v2_3_final.md`](../specs/spec_pipetwin_v2_3_final.md) · [`specs/spec_kaggle_training_v1.md`](../specs/spec_kaggle_training_v1.md)
* **Physical Engine Companion:** [`docs/architecture.md`](architecture.md) · [`docs/01_MOC_Theory_and_Methodology.md`](01_MOC_Theory_and_Methodology.md) · [`docs/02_MOC_Codebase_Index.md`](02_MOC_Codebase_Index.md)
* **Author & Maintainer:** Phd. PE. S. E. ZARITA

---

## 1. End-to-End `v2.4.0` Digital-Twin Pipeline

`pipetwin_train v2.4.0` couples a **causal multi-architecture physics-informed surrogate** ([`models.py`](../kaggle/lib/pipetwin_train/models.py), [`physics.py`](../kaggle/lib/pipetwin_train/physics.py)) with an **exact cumulative barotropic mass-balance skip**, an **Iterated Huber Unscented Kalman Filter (`M6_iukf`)** ([`calibrators.py`](../kaggle/lib/pipetwin_train/calibration_bench/calibrators.py)), and a **Dual-Timescale AR(1)-CUSUM + `24 h` EWMA FDI supervisor** ([`mhe_eval.py`](../kaggle/lib/pipetwin_train/mhe_eval.py)).

```mermaid
flowchart LR
    subgraph Inputs["Observed & Scheduled Inputs"]
        XH["X_hist (B, 13, 6)\n[P_in, m_in_obs, T_in,\nP_out, m_out, T_out]"]
        P0["P_0_ends (B, 2) bar"]
        UF["U_fut (B, W, 4)\n[m_in_sched, T_in,\nm_out_sched, T_out]"]
        TH["theta (B, 3)\n[alpha_eps, k_c, eps_drift]"]
    end

    subgraph Cond["Boundary De-Biasing & Regularization (models.py)"]
        DB["Fix 1: _debias_x_hist & _debias_u_fut\nm_in_corr = m_in_obs - eps_drift"]
        FM["Fix 1: _mask_theta_for_film\nzeroes slot 2 -> (alpha_eps, k_c)"]
        REG["Train-Only Regularization\n_apply_hist_flow_dropout (p=0.45)\n_apply_hist_dp_jitter (std=0.05)"]
    end

    subgraph Backbones["4 Enc-Dec + FiLM Backbones"]
        BB["PIGRU | PILSTM | FNOFiLM | PipelineTransformer\n+ _get_lead_features (tau/L_F, sin, cos)"]
    end

    subgraph Skip["Exact float32 Physics & Decoding"]
        BS["_compute_barotropic_skip\ndM_cum -> TorchPVTTable drho/dP -> dP_baro"]
        DEC["decode_p_ends / _decode_outputs\nP_ends = P_0_ends + dP_baro + dP_net\n+ DSTIReconstructor (38 modes -> 40 nodes)"]
    end

    subgraph Online["Online MHE & FDI (mhe_eval.py / calibrators.py)"]
        IUKF["M6_iukf (IteratedHuberUKFCalibrator)\nHaaland warm start + 7 sigma pts + Woodbury"]
        FDI["TwoLayerCUSUM\nAR(1) CUSUM (h=6.75) + 24h EWMA -> freeze_mhe"]
    end

    XH --> DB --> REG --> BB
    P0 --> BB & BS & DEC
    UF --> DB & BB & BS
    TH --> DB & FM & BS
    FM --> BB & DEC
    BB --> DEC
    BS --> DEC
    DEC -->|"W=48h predictions"| IUKF
    IUKF -->|"r_cm, r_diff"| FDI
    FDI -. "freeze_mhe" .-> IUKF
```

---

## 2. Unified Surrogate Contract & Four Backbone Architectures (`models.py`)

### 2.1 `BasePipelineSurrogate` Tensor Contract

Defined in [`BasePipelineSurrogate`](../kaggle/lib/pipetwin_train/models.py#L77-L484), all four surrogate architectures share identical tensor inputs and strictly `float32` (AMP-disabled) physical outputs:

| Tensor | Shape | Units / Domain | Role |
|---|---|---|---|
| `X_hist` | `(B, 13, 6)` | Normalized (`L_H = 13`, `12 h` lookback) | Historical `[P_in, m_in_obs, T_in, P_out, m_out, T_out]` |
| `P_0_ends` | `(B, 2)` | `bar` (abs) | Origin pressures `[P_0(t0), P_39(t0)]` |
| `U_fut` | `(B, W, 4)` | Normalized (`W <= 168`) | Future scheduled `[m_in, T_in, m_out, T_out]` |
| `theta` | `(B, 3)` | Normalized over $\Omega$ | Physical parameters `[\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}}]` |
| `P_ends_fut` *(out)* | `(B, W, 2)` | `bar` (abs, `float32`) | Predicted `[P_in, P_out]` |
| `mode_dP_bar` *(out)* | `(B, W, 1)` | `bar` (`float32`) | End-to-end drop `P_in - P_out` |
| `mode_psi` *(out)* | `(B, W, 38)` | `bar` (`float32`) | 38 orthonormal DST-I interior modal coefficients |
| `delta_F_seg` *(out)* | `(B, W, 39)` | `kg/s` (`float32`) | Segment flow deviations around chord |
| `linepack_kg` *(out)* | `(B, W, 1)` | `kg` (`float32`) | Total pipeline inventory prediction |
| `P_nodes_fut` *(out)* | `(B, W, 40)` | `bar` (`float32`) | Full 40-node axial pressure profile via `DSTIReconstructor` |

Key invariants enforced in `BasePipelineSurrogate`:
* **Prefix-Exact Truncated Rollouts (`forward_p_ends`, `decode_p_ends`):** `_get_lead_features` slices precomputed `_lead_base[:, :seq_len, :]` (`tau / forecast_len`, $\sin(2\pi\tau/24)$, $\cos(2\pi\tau/24)$) so `48`-step MHE rollouts match the first `48` steps of the `168`-step rollout to `0.0` bit-exact difference.
* **`float64` Anti-Cancellation Residual Return (`return_delta=True`):** `decode_p_ends(..., return_delta=True)` returns $\Delta P_{\text{baro}}(\tau)\mathbf{1}_2 + \delta\hat{P}_{\text{net}}(\tau)$ in `float32` so finite-difference Jacobians add `P_0_ends ≈ 62 bar` in `float64`, eliminating `float32` mantissa cancellation.

### 2.2 FiLM Conditioning & Four Registered Architectures (`MODEL_REGISTRY`)

[`FiLMModulator`](../kaggle/lib/pipetwin_train/models.py#L46-L75) applies near-identity affine modulation $\operatorname{FiLM}(h, \theta) = (1 + \Delta\gamma(\theta)) \odot h + \beta(\theta)$ (final linear layer initialized with $\mathcal{N}(0, 0.05^2)$ weights and zero bias). All four backbones in `MODEL_REGISTRY` receive masked `th_film = _mask_theta_for_film(theta)` and `[u_corr, norm(P_0_ends), lead, th_film]` (`12` channels):

1. **`PIGRU` (`"pi_gru"`, default `hidden_dim=256, num_layers=2`):** Fused cuDNN `nn.GRU` encoder over `X_hist` $\to$ per-layer `h0_films` $\to$ `dec_in_proj` + `dec_in_film` $\to$ single fused cuDNN `nn.GRU` decoder over `W` steps (zero Python time loops).
2. **`PILSTM` (`"pi_lstm"`, default `hidden_dim=256, num_layers=2`):** Fused cuDNN `nn.LSTM` encoder-decoder with independent `h0_films` and `c0_films` per layer.
3. **`FNOFiLM` (`"fno_film"`, default `width=128, num_layers=4, fourier_modes=24`):** 1-D convolutional history encoder (`hist_conv` + `hist_proj`) concatenated into a `12 + width` lifting projection, followed by `num_layers` blocks combining `_SpectralConv1d` (strict `float32` out-of-place `rfft`/`irfft`), `Conv1d(1×1)`, `LayerNorm`, and `FiLMModulator`.
4. **`PipelineTransformer` (`"transformer"`, default `d_model=192, num_layers=3, n_heads=4`):** `_SinusoidalPositionalEncoding` on lookback and forecast sequences, `theta_tok` prepended to `13` history tokens in `TransformerEncoder` (`14` memory tokens), and upper-triangular `_causal_mask` inside `TransformerDecoder` with `fut_film`.

---

## 3. Physics Conditioning, Boundary De-Biasing & Analytical Barotropic Skip

### 3.1 Boundary De-Biasing & Train-Only Lookback Regularization

* **Boundary De-Biasing (`_debias_x_hist`, `_debias_u_fut`, `_mask_theta_for_film`):** Converts normalized `theta[..., 2]` into physical $\varepsilon_{\text{drift}}$ (`[kg/s]`) strictly outside AMP autocast and subtracts $\varepsilon_{\text{drift}} / \sigma$ from `X_hist[..., 1]` (`m_in_obs`) and `U_fut[..., 0]` (`m_in_sched_fut`), while zeroing `theta[..., 2]` before all FiLM layers (`th_film`). Because `X_hist` now depends on $\hat{\varepsilon}_{\text{drift}}$, `can_cache_history_across_theta` evaluates to `False` whenever `drift_debias_boundary=True`.
* **Roughness Authority Augmentation (`_apply_hist_flow_dropout`, `_apply_hist_dp_jitter`):** Active strictly when `self.training == True` (exact no-op in `.eval()`):
  * `hist_flow_drop_prob = 0.45`: per-sample binary masking of `X_hist` flow channels `(1, 4)` to `0.0`.
  * `hist_dp_jitter_std = 0.05`: symmetric relative perturbation $\xi \sim \operatorname{clip}(\mathcal{N}(0, 0.05^2), -0.25, 0.25)$ applied to `X_hist` differential pressure `(0, 3)` while leaving `P_0_ends` exact.

### 3.2 Analytical Barotropic Mass-Balance Skip (`_compute_barotropic_skip`)

To eliminate the `~24 h` recurrent leaky-integrator ceiling structurally across all four architectures, [`_compute_barotropic_skip`](../kaggle/lib/pipetwin_train/models.py#L316-L370) executes strictly in `float32` (AMP disabled):

1. **Cumulative Mass Deficit (Mean-Offset Subtracted for Mantissa Precision):**
   $$\Delta \dot{m}_{\text{net}}(\tau) = \dot{m}_{\text{in,corr}}(\tau) - \dot{m}_{\text{out}}(\tau), \qquad \Delta M_{\text{cum}}(\tau) = \sum_{s=1}^{\tau} \Delta \dot{m}_{\text{net}}(s)\,\Delta t \quad (\Delta t = 3600\text{ s})$$
2. **Real-Gas Compressibility from Frozen `TorchPVTTable`:**
   Using $P_{0,\text{mean}} = \tfrac{1}{2}(P_{0,\text{in}} + P_{0,\text{out}})$ (`[bar]`) and PCHIP mean trunkline temperature $T_{\text{mean}}(\tau) = T_{\text{in}}(\tau) + \bar{f}_{\text{PCHIP}}(T_{\text{out}}(\tau) - T_{\text{in}}(\tau))$, central finite differencing ($\delta_P = 0.25\text{ bar}$) on `TorchPVTTable.lookup` gives $\overline{\partial\rho/\partial P}_{\text{bar}}(\tau) = \max\!\big((\rho(P_{0,\text{mean}}+0.25) - \rho(P_{0,\text{mean}}-0.25))/0.50,\; 10^{-3}\big)\;[\text{kg}/(\text{m}^3\cdot\text{bar})]$.
3. **Barotropic Pressure Anchor Skip:**
   $$\Delta P_{\text{baro}}(\tau) = \frac{\Delta M_{\text{cum}}(\tau)}{k_c\,V_0\,\overline{\partial\rho/\partial P}_{\text{bar}}(\tau)}, \qquad \hat{P}_{\text{ends}}(\tau) = P_{0,\text{ends}} + \Delta P_{\text{baro}}(\tau)\,\mathbf{1}_2 + \delta\hat{P}_{\text{net}}(\tau)$$
   where $V_0 = 525{,}453.55\text{ m}^3$ is the exact half-cell trunkline volume. Raw $\Delta M_{\text{cum}}$ is **never** fed into the neural decoder (preventing learned anti-cancellation on balanced training data), locking $\eta_{\text{drift}} = 0.994$ across `1..168 h`.

---

## 4. Differentiable Physics Layer, 5-Term Loss & DDP Training (`physics.py`, `engine.py`)

* **`DSTIReconstructor` ([`physics.py`](../kaggle/lib/pipetwin_train/physics.py#L313-L380)):** Reconstructs all `40` nodal pressures strictly in `float32` from endpoint pressures `P_ends` and `38` orthonormal DST-I modal coefficients `mode_psi` around the linear chord $(1 - s_i)P_0 + s_i P_{39}$.
* **`TorchPVTTable` ([`physics.py`](../kaggle/lib/pipetwin_train/physics.py#L66-L212)):** Loads the locked `50×50` GERG-2008 table, performs bilinear interpolation `_interp2d` in `float32`, evaluates PCHIP nodal temperatures via `PCHIP_F_SHAPE_40`, computes half-cell volumes `half_cell_volumes(k_c)` and EOS inventory `compute_linepack_eos`, and enforces `< 1e-4` startup parity via `verify_pvt_parity`.
* **5-Term `PhysicsInformedLoss` ([`physics.py`](../kaggle/lib/pipetwin_train/physics.py#L465-L735)):**
  $$\mathcal{L}_{\text{total}} = w_1 \mathcal{L}_{\text{data}} + \alpha_{\text{warm}}(e)\,\bigl(w_2 \mathcal{L}_{\text{mass}} + w_3 \mathcal{L}_{\text{eos}} + w_5 \mathcal{L}_{\text{grad}}\bigr) + w_4 \mathcal{L}_{\text{modal}}$$
  * $\mathcal{L}_{\text{data}}$: Huber ($\delta = 0.5\text{ bar}$) on `P_ends_fut` and `mode_dP_bar` + normalized MSE on `delta_F_seg` and `0.25 * linepack_kg`.
  * $\mathcal{L}_{\text{modal}}$: Parseval `bar^2` MSE across all `38` orthonormal DST-I interior modes.
  * $\mathcal{L}_{\text{eos}}$ (`compute_eos_loss_relative_m0`, Option A): dimensionless relative-$M_0$ EOS linepack MSE scaled by `max(0.02 * |m0_eos|, 1e5 kg)`.
  * $\mathcal{L}_{\text{mass}}$: half-cell barotropic FVM step continuity $(V_i(k_c)\,(\partial\rho/\partial P)_i\,\Delta P_i / \Delta t - (\dot{m}_{\text{in,corr}} - \dot{m}_{\text{out}})) / 25\text{ kg/s}$.
  * $\mathcal{L}_{\text{grad}}$: Hutchinson Rademacher $k_c$-decoupling penalty (`grad_every_n_steps = 4`, `max_grad_samples = 32`, `_double_backward_safe_context`) masked strictly over causal future-calm timesteps $M_{\text{calm}}(b, \tau)$ from `compute_future_calm_mask` (anchored to the MVUE lookback steady flow mean `X_hist[..., 1].mean(dim=1)` with `flow_tol_kg_s = 0.25 kg/s`).
* **Training & HPO Runtime ([`engine.py`](../kaggle/lib/pipetwin_train/engine.py)):** Dual-T4 `DistributedDataParallel` (`nccl`, `batch_size = 256 / GPU`), FP16 AMP + `GradScaler` (with physics/skip/PVT forced to `float32`), composite objective `compute_hpo_objective` ($0.50\,\text{RMSE}_{\text{val}} + 0.35\,\text{RMSE}_{\text{val,heavy}} + 0.15\,\text{RMSE}_{\text{val}}(M_{\text{EOS}})/10^5$), and `WatchdogTimer(max_hours=10.5)`.

---

## 5. Online Calibration Arena (`M0`–`M7`, `M6_iukf`) (`calibrators.py`, `mhe_eval.py`)

All `10` online calibrators in `CALIBRATOR_REGISTRY` ([`calibrators.py`](../kaggle/lib/pipetwin_train/calibration_bench/calibrators.py#L2264-L2288)) share the strict `float32` `BaseOnlineCalibrator` contract over common-mode $y_{\text{cm}} = \tfrac{1}{2}(P_{\text{in}} + P_{\text{out}})$ and differential $y_{\text{diff}} = P_{\text{in}} - P_{\text{out}}$ channels:
* **`M0` (`LBFGSBaselineCalibrator`) / `M1` (`LBFGSUnconstrained48hCalibrator`):** Autograd `L-BFGS` (`strong_wolfe`); `M0` runs full `168 h` (`cudnn.flags(enabled=False)`), while `M1` slices `W = 48 h`.
* **`M2`–`M5`, `M7` (Batched `torch.no_grad()` Levenberg–Marquardt Family):** `M2` (`BatchedLMStaticCalibrator`), `M3` (`BatchedLMFisherCalibrator`, recursive Fisher arrival cost $\gamma = 0.90$), `M4` (`BatchedLMExtendedWindowCalibrator`, `W = 72 h` / `96 h`), `M5` (`BatchedLMHuberCalibrator`, Huber IRLS $\delta = 0.20\text{ bar}$), `M7` (`HybridPhysicsWarmLMCalibrator`, `estimate_physics_warm_start` + 8-point Sobol cold screening + `M5`).

### `M6_iukf` (`IteratedHuberUKFCalibrator`) — Default Production Calibrator

Implemented in [`IteratedHuberUKFCalibrator`](../kaggle/lib/pipetwin_train/calibration_bench/calibrators.py#L1815-L2157) and wired as default in [`run_mhe_and_anomaly_benchmark`](../kaggle/lib/pipetwin_train/mhe_eval.py#L1193-L1352) (with `M5` fallback):
1. **Cold-Start Haaland/EOS Warm Start (`estimate_physics_warm_start`):** At $t_0 = 24\text{ h}$, estimates $\hat{\varepsilon}_{\text{drift},0}$ from GERG-2008 EOS inventory change and $\hat{\alpha}_{\varepsilon,0}$ via 24-step monotone Haaland friction inversion after subtracting hydrostatic elevation drop (`289 m`).
2. **Prior-Preserving Covariance Forgetting:** Warm starts blend posterior precision with nominal prior precision ($\beta_{\text{forget}} = 0.90$): $P_{\text{pred}} = (\beta_{\text{forget}} P_{k-1}^{-1} + (1 - \beta_{\text{forget}}) P_0^{-1})^{-1} + Q$.
3. **Iterated Clipped-Sigma-Point Statistical Linearization (`n_cold_iters = 3`, `n_ukf_iters = 2`):** Evaluates `2P + 1 = 7` sigma points in one batched `float32` pass (`forward_p_ends(..., return_delta=True)`, adding `P_0_ends` in `float64`), regresses the local Jacobian $H = (P_{xx}^{-1} P_{xy})^\top$, and estimates $O(W)$ diagonal linearization residual variance $\sigma_{\text{lin}}^2$.
4. **Huber Measurement Inflation & Rank-3 Woodbury Update:** Inflates diagonal variance $R_{\text{eff}} = R / \min(1, \delta_{\text{huber}} / |v_i|)$ ($\delta_{\text{huber}} = 2.5$, $\sigma_{\text{cm}} = 0.06\text{ bar}$, $\sigma_{\text{diff}} = 0.08\text{ bar}$), then solves the exact `3×3` Information-Form normal equations $(P_{\text{pred}}^{-1} + H^\top D^{-1} H)\,\Delta\theta = H^\top D^{-1} \tilde{r}_0$ with cost-monotone damping (`damping_alpha = 0.5`).

---

## 6. Dual-Timescale AR(1)-CUSUM + `24 h` EWMA FDI (`TwoLayerCUSUM`)

Implemented in [`TwoLayerCUSUM`](../kaggle/lib/pipetwin_train/mhe_eval.py#L377-L808), the FDI supervisor monitors online calibration innovations $(r_{\text{cm}}, r_{\text{diff}})$ across two complementary timescales after causal Empirical-Bayes static-offset centering (`baseline_warmup_steps = 8`, `baseline_eb_boost = 1.75`):

1. **Fast Channel — Stationary AR(1)-Prewhitened Two-Sided CUSUM:**
   $$\tilde{e}_t = \begin{cases}\sqrt{1 - \hat{\rho}^2}\,e_0, & t = 0 \\ e_t - \hat{\rho}\,e_{t-1}, & t \ge 1\end{cases}, \qquad z_t = \operatorname{clip}\!\left(\frac{\tilde{e}_t}{\hat{\sigma}_w}, -5, 5\right)$$
   with `k_slack = 0.75` and `h_cm = h_diff = 6.75`, catching step meter biases and stuck pressure transmitters within `2–5 h`.
2. **Slow Channel — `24 h` EWMA Drift Monitor:**
   $$Z_t = \lambda_{\text{ewma}} e_t + (1 - \lambda_{\text{ewma}}) Z_{t-1}, \qquad |Z_t| > \max\!\bigl(1.15\,q_{0.999},\; 3.35\,\sigma_Z,\; \text{floor}\bigr)$$
   with `ewma_lambda = 0.08`, `ewma_floor_cm = 0.085 bar`, `ewma_floor_diff = 0.10 bar`, restoring `stuck_temperature` sensitivity (`98.75%` TPR) while preserving `0.19 FAR / 30 days`.
3. **Freeze Isolation:** When `cm_alarm or diff_alarm` triggers, `freeze_mhe = True` locks $(\hat{\alpha}_\varepsilon, \hat{k}_c, \hat{\varepsilon}_{\text{drift}})$ at the last healthy posterior to prevent `4×–13×` fault-induced parameter corruption.

---

## 7. Multi-Architecture Benchmarking & Export Suite (`benchmark_viz.py`)

[`benchmark_viz.py`](../kaggle/lib/pipetwin_train/benchmark_viz.py) (`generate_final_benchmark_artifacts`, `run_final_multi_arch_benchmark`) aggregates all four architectures (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`) across 6 benchmarking pillars into `master_leaderboard.csv` (`49` columns), `master_scorecard.json`, `master_predictions.parquet`, `6` 300-DPI PNG+PDF figures (`fig01`–`fig06`), `5` `booktabs` `.tex` tables (`latex_tables/`), and SHA-256-verified `structured_logs/`.

For complete `v1.0 → v2.3` empirical results, see [`docs/pipetwin_v4_1_progression_report.md`](pipetwin_v4_1_progression_report.md).

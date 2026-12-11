---
id: SPEC-SURROGATE-CALIB-V2.2
title: "SPEC-SURROGATE-CALIB-V2.2: Surrogate Physics-Conditioning & Online Calibration Remediation"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/calibration
  - pipetwin/fdi
  - pipetwin/training
aliases:
  - "SPEC-SURROGATE-CALIB-V2.2"
  - "Surrogate Calibration Remediation Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "kaggle/lib/pipetwin_train/engine.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "tests/kaggle/test_remediation_v2_2.py"
---

# PipeTwin-450 Specification: Surrogate Physics-Conditioning & Online Calibration Remediation (`v2.2` / `pipetwin_train v2.3.0`)

* **Document ID:** `SPEC-SURROGATE-CALIB-V2.2` *(remediates `PATH_3` + `PATH_2` + `D-5` findings from `RPT-CAL-BENCH-V1.0`)*
* **Author & Maintainer:** Phd. PE. S. E. ZARITA
* **Upstream Dependencies:** [`SPEC-CAL-BENCH-V1.0`](spec_calibration_bench_v1.md), `RPT-CAL-BENCH-V1.0`, `SPEC-KAGGLE-DDP-V2.1`, [`SPEC-DG-V4.1`](spec_data_generation_v4_1.md) (`pool-v4.1-prod-8k`), [`SPEC-REL-V4.1`](spec_release_cleanup_anonymization_v1.md) (anonymized `PipeTwin-450` / `Inlet`--`Outlet` lexicon)
* **Target Library Release:** `pipetwin_train v2.3.0` (`kaggle/lib/pipetwin_train/`)
* **Target Artifacts:**
  * Core library updates: `models.py`, `physics.py`, `engine.py`, `mhe_eval.py`, `calibration_bench/{calibrators.py,diagnostics.py,runner.py,reporting.py}`
  * Verification suite: `tests/kaggle/test_remediation_v2_2.py`
  * Before/After Ablation: `PI-GRU` Stage-B (`v2.1` vs. `v2.2`) + full $240$-scenario `bench_calibration_pi_gru`
* **Status:** Execution-Ready Pre-Wave-2 Remediation Specification

---

## 1. Forensic Mandate & Remediation Scope

Executing `SPEC-CAL-BENCH-V1.0` on the frozen `v2.1` Stage-B `PI-GRU` (`0` retraining GPU hours) definitively attributed the online calibration gap to **two surrogate physics-conditioning defects** and **two online-estimation/reporting gaps**:

| Defect ID | Empirical Evidence (`RPT-CAL-BENCH-V1.0`) | Root Cause | `v2.2` Remediation Target |
|---|---|---|---|
| **`PATH_3a`** | `D-2`: $\eta_{\text{drift}} = 0.4459$ ($55.4\%$ attenuation) | Raw biased $\dot{m}_{\text{in,obs}}$ fed into `X_hist` and `U_fut`; history encoder shortcuts drift instead of obeying FiLM | **Fix 1:** Explicit boundary de-biasing $\dot{m}_{\text{in,corr}} = \dot{m}_{\text{in,obs}} - \varepsilon_{\text{drift}}$ in `models.py`; remove $\varepsilon_{\text{drift}}$ from FiLM ($\eta_{\text{drift}} \ge 0.90$) |
| **`PATH_3b`** | `D-2`: $\eta_\alpha = 0.6983$ ($30.2\%$ attenuation) | History encoder infers wall roughness $\alpha_\varepsilon$ directly from `X_hist` $(\Delta P, \dot{m})$ pairs | **Fix 2:** Training-time `X_hist` flow-channel decorrelation / dropout ($p = 0.30$) forcing FiLM $\alpha_\varepsilon$ authority ($\eta_\alpha \ge 0.85$) |
| **`PATH_2`** | `D-3`: `steady_state` = $89.2\%$ of `test` MSE; $r(\text{RMSE}, |k_c - 1| A_{\text{fut}}) = 0.846$ | `physics.py` `L_grad` masks all $168$ future steps whenever lookback $a(\tau_0) \le 10^{-12}$, forbidding $k_c$ response on future transients | **Fix 3:** Per-timestep causal future-calm mask $M_{\text{calm}}(b, \tau)$ in `physics.py` (`test` `steady_state` RMSE $< 0.10\text{ bar}$) |
| **`M6` / `D-5`** | `M6` UKF hit `48--62 ms` CPU (`30x` speedup) but `corner_mhe` `aMAE = 0.245` vs. `M5` Huber `0.087`; `D-5` `FAR/30d = 7.5--9.0` ($\rho_1 = 0.92$) | Gaussian UKF lacks outlier downweighting; CUSUM assumes white noise on AR(1) residuals | **Fix 4:** Huber-inflated `M6_huber` UKF + AR(1)-prewhitened `TwoLayerCUSUM` (`FAR/30d < 0.5`, `TPR = 100%`) |
| **Reporting** | Cold origin $k = 0$ ($t_0 = 12\text{ h}$) masks calibrator gains in pooled `RMSE`; static $k_c$ offset inflates `LP(t)` | Pooled `RMSE` includes $1/6$ uncalibrated cold-start windows; `LP(t)` mixes absolute volume with mass-balance swing | **Fix 5:** Add `RMSE_cal` ($t_0 \ge 24\text{ h}$) and `LP_delta_rmse_t` ($\Delta M(\tau) = M(\tau) - M(0)$) to leaderboard & Phase C gates |

---

## 2. Workstream 1: Surrogate Physics & Conditioning Fixes (`models.py`, `physics.py`, `engine.py`)

### 2.1 Fix 1 --- Physical Boundary De-Biasing for $\varepsilon_{\text{drift}}$ (`models.py`)

Inlet flowmeter drift $\varepsilon_{\text{drift}}$ ($\text{kg/s}$) is an additive sensor offset on the inlet mass-flow boundary, **not** an intrinsic PDE coefficient. Instead of asking FiLM modulation layers to learn input subtraction:

1. **Boundary Subtraction in `BasePipelineSurrogate.forward()` (and `forward_p_ends()` / `encode_history()`):**
   * Convert the normalized `m_in_obs` channel in `X_hist` (channel index `1`) and `m_in_sched_fut` in `U_fut` (channel index `0`) to physical $\text{kg/s}$ using registered `float32` normalizer buffers $(\mu_{\text{in}}, \sigma_{\text{in}})$, subtract $\varepsilon_{\text{drift}}$ (converted to physical $\text{kg/s}$), and re-normalize:
     $$\tilde{m}_{\text{in,corr}} = \tilde{m}_{\text{in,obs}} - \frac{\varepsilon_{\text{drift}}}{\sigma_{m_{\text{in}}}}$$
   * Because subtraction is linear in normalized space, this requires only a single differentiable broadcast subtraction with **zero** numerical overhead and guarantees exact $t = 0$ boundary continuity between `X_hist` and `U_fut`.
2. **FiLM Conditioning Vector Masking:**
   * Zero out (or slice out) the $\varepsilon_{\text{drift}}$ coordinate before feeding $\theta$ into the FiLM MLP, so FiLM modulates latent features strictly from intrinsic hydraulic parameters $(\alpha_\varepsilon, k_c)$ and static pipeline metadata.
   * Keep the external `forward(X_hist, P_0_ends, U_fut, theta)` signature 100% backward-compatible across all four architectures (`PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`).
3. **Expected Impact:** Because $\mathcal{L}_{\text{mass}}$ and $\mathcal{L}_{\text{eos}}^{\text{rel}}$ enforce real-gas mass conservation to $\approx 80\text{ t}$, differentiating through $\tilde{m}_{\text{in,obs}} - \varepsilon_{\text{drift}} / \sigma_{m_{\text{in}}}$ restores $\eta_{\text{drift}}$ from $0.446 \to \mathbf{0.90\text{--}1.00}$ by construction.

---

### 2.2 Fix 2 --- History-Encoder Decorrelation for Roughness Authority (`models.py`, `engine.py`)

Because $\alpha_\varepsilon$ scales frictional pressure drop inside the momentum PDE, the history encoder can still partially infer $\alpha_\varepsilon$ from `X_hist`'s observed $(\Delta P, \dot{m}_{\text{in}}, \dot{m}_{\text{out}})$ trajectory. To force FiLM $\alpha_\varepsilon$ to carry full hydraulic authority without degrading forecast accuracy:

* **Training-Only `X_hist` Flow-Channel Dropout (`hist_flow_drop_prob = 0.30`):**
  * During `model.train()` only (strictly disabled during `model.eval()`, validation, and MHE), independently mask the two mass-flow channels in `X_hist` (`m_in_obs`, `m_out`) to `0.0` (the normalized mean) on $30\%$ of samples in each minibatch, while keeping terminal pressures (`P_in`, `P_out`), temperatures (`T_in`, `T_out`), and all future boundary schedules `U_fut` intact.
  * When `X_hist` flow channels are masked, the history encoder still knows the exact initial pressure state and thermal profile, but **cannot** compute $\Delta P / \dot{m}^2$ from `X_hist` alone---forcing the decoder to read wall roughness $\alpha_\varepsilon$ through FiLM.
* **Configurable Hyperparameter:** Expose `hist_flow_drop_prob: float = 0.30` in `best_hparams_*.json` and model metadata so the ablation is fully tracked.
* **Target Gate (`D-2`):** $\eta_\alpha \ge 0.85$ (up from $0.698$), $\eta_{\text{drift}} \ge 0.90$ (up from $0.446$).

---

### 2.3 Fix 3 --- Per-Timestep Causal Future-Calm Mask for `L_grad` (`physics.py`)

Replace the window-level lookback-only `L_grad` mask (`physics.py:581--658`) that zeroed $\partial \hat{P}_{1:168} / \partial k_c$ across all $168$ future timesteps whenever $a(\tau_0) \le 10^{-12}$:

1. **Per-Timestep Causal Calm Mask $M_{\text{calm}}(b, \tau) \in \{0, 1\}$:**
   Using physical de-biased boundary flows $(\dot{m}_{\text{in,corr}}, \dot{m}_{\text{out}})$ over $\tau \in \{0, \dots, 167\}$ (anchored to the calm lookback steady flow estimate from `X_hist`):
   $$d_{\text{in}}(b, \tau) = \max_{0 \le s \le \tau} \left|\dot{m}_{\text{in,corr}}^{(b)}(s) - \dot{m}_{\text{in,corr}}^{(b)}(0)\right|, \qquad d_{\text{out}}(b, \tau) = \max_{0 \le s \le \tau} \left|\dot{m}_{\text{out}}^{(b)}(s) - \dot{m}_{\text{out}}^{(b)}(0)\right|$$
   $$M_{\text{calm}}(b, \tau) = \mathbb{I}\!\left[a(\tau_0)^{(b)} \le 10^{-12}\right] \cdot \mathbb{I}\!\left[d_{\text{in}}(b, \tau) < \delta_m \;\land\; d_{\text{out}}(b, \tau) < \delta_m\right], \qquad \delta_m = 0.25\text{ kg/s}$$
2. **Masked Gradient Penalty Reduction:**
   Evaluate `torch.autograd.grad` for $\partial \hat{P}_{\text{ends}}(b, \tau) / \partial k_c$ only on the subset of batch elements where $\sum_{\tau=0}^{167} M_{\text{calm}}(b, \tau) \ge 1$ (capped at `MAX_GRAD_SAMPLES = 32` every `grad_every_n_steps = 4` steps), and reduce strictly over calm timesteps:
   $$\mathcal{L}_{\text{grad}} = \frac{\sum_{b, \tau} M_{\text{calm}}(b, \tau)\,\left\|\frac{\partial \hat{P}_{\text{ends}}(b, \tau)}{\partial k_c}\right\|_2^2}{\max\!\left(\sum_{b, \tau} M_{\text{calm}}(b, \tau),\; 1\right)}$$
3. **Fallback & Metadata:**
   * If a rank's minibatch has $\sum_{b,\tau} M_{\text{calm}}(b, \tau) == 0$, return `torch.zeros((), device=device, dtype=torch.float32)` without touching `ddp_model` (preserving `SPEC-KAGGLE-DDP-V2.1` Lockstep safety).
   * Persist `"l_grad_mask_mode": "per_timestep_future_calm"` and `"l_grad_flow_tol_kg_s": 0.25` in checkpoint and HPO metadata.
4. **Expected Impact:** Eliminates the $r = 0.846$ `steady_state` error explosion between `h012` and `h072`, cutting `test` `steady_state` RMSE from $0.2793\text{ bar} \to \le 0.10\text{ bar}$ and overall `test` RMSE from $0.1540\text{ bar} \to \le 0.085\text{ bar}$, while preserving `D-2` steady-to-dynamic $k_c$ leakage $< 0.05$.

---

## 3. Workstream 2: Online Calibrator, AR(1) CUSUM & Benchmark Reporting Upgrades

### 3.1 Fix 4a --- Huber-Inflated Sigma-Point UKF (`M6_huber` in `calibrators.py` & `mhe_eval.py`)

Combine `M6`'s single-pass `~50 ms` CPU (`< 10 ms` T4 GPU) speed and `100%` convergence with `M5`'s $2.3\times$ outlier immunity on extreme OOD corners:

* During the UKF measurement update, compute the predicted innovation vector $v = y_{\text{obs}} - \hat{y}_{\text{pred}} \in \mathbb{R}^{2W}$ normalized by channel scales $(\sigma_{\text{cm}}, \sigma_{\text{diff}})$.
* Apply element-wise Huber weights $w_i = \min\!\left(1.0,\; \delta_{\text{huber}} / \max(|v_i|, 10^{-8})\right)$ with $\delta_{\text{huber}} = 2.0$ (corresponding to $2\sigma$), and inflate the diagonal measurement covariance $R_{\text{eff},ii} = R_{ii} / w_i$ before computing the Kalman gain $K = P_{\theta y} (P_{yy} + R_{\text{eff}})^{-1}$.
* Register `M6_huber` (`ukf_huber_sigma_point`) in the Phase B arena alongside `M0`--`M7` and promote it (with `M5` Huber Recursive LM as fallback) as the default production calibrator in `mhe_eval.py`.

### 3.2 Fix 4b --- AR(1)-Prewhitened `TwoLayerCUSUM` (`mhe_eval.py`, `diagnostics.py`)

`D-4` and `D-5` proved that raw hourly innovations have strong lag-1 autocorrelation ($\rho_1 \in [0.84, 0.92]$, inflating variance by $3.4\times\text{--}4.9\times$), causing `FAR / 30 days = 7.5--9.0` under i.i.d. thresholds. Upgrade `TwoLayerCUSUM`:

1. **Validation-Calibrated AR(1) Pre-Whitening:**
   * Estimate lag-1 autocorrelation $\hat{\rho}_{\text{cm}}, \hat{\rho}_{\text{diff}} \in [0.0, 0.95]$ and whitened innovation standard deviations $\hat{\sigma}_{\tilde{e},\text{cm}}, \hat{\sigma}_{\tilde{e},\text{diff}}$ on clean `val` residuals.
   * At runtime, transform raw residuals $e_t$ into whitened innovations $\tilde{e}_0 = \sqrt{1 - \hat{\rho}^2}\,e_0$, $\tilde{e}_t = e_t - \hat{\rho}\,e_{t-1}$ (for $t \ge 1$) before updating the upper/lower CUSUM statistics $S_t^+, S_t^-$ with allowance $k = 0.75\,\hat{\sigma}_{\tilde{e}}$ and decision threshold $h = 6.0\,\hat{\sigma}_{\tilde{e}}$.
2. **Acceptance Gate (`D-5`):** Nominal `FAR / 30 days` $\le 0.50$ (`frozen_frac <= 10%` on clean `test_cal_80`) while maintaining `100%` TPR across `step_meter_bias`, `stuck_pressure`, and `stuck_temperature`.

### 3.3 Fix 5 --- Calibrated-Origin & Relative-Linepack Reporting (`runner.py`, `reporting.py`)

Add four columns (`rmse_cal_bar`, `deg_cal`, `deg_all`, `lp_delta_cal_rmse_t`) to `calibration_leaderboard.csv` and Phase C evaluation so uncalibrated cold-start windows ($t_0 = 12\text{ h}$) do not obscure true online calibration performance:

* **`rmse_cal_bar` & `deg_cal`:** $168\text{ h}$ pressure RMSE and $\rho_{\text{deg}} = \text{RMSE}_{\text{cal}} / \text{RMSE}_{\text{Oracle,cal}}$ computed strictly over **calibrated origins** ($t_0 \ge 24\text{ h}$, origins $k = 1\dots 5$). Retain pooled `rmse_bar` and `deg_all` for full auditability.
* **`lp_delta_cal_rmse_t`:** Linepack *swing* RMSE on $\Delta M(\tau) = M(\tau) - M(0)$ over calibrated origins, isolating dynamic mass-balance fidelity from static $k_c$ volume offset.
* **Phase C `PATH_1` Gate Update:** Evaluate $\rho_{\text{deg}} \le 1.30$ and OOD RMSE gates on `rmse_cal_bar` (calibrated origins) while keeping pooled `rmse_bar` logged in the summary table.

---

## 4. Pre-Push Verification Matrix (`tests/kaggle/test_remediation_v2_2.py`)

All six automated checks MUST pass locally (`pytest tests/kaggle/test_remediation_v2_2.py -v`) before publishing `pipetwin-train-lib v2.3.0`:

| Test ID | Target Test | Verification Criterion |
|---|---|---|
| **R-01** | `test_drift_boundary_debiasing_exact_linearity_and_t0_continuity` | Verifies subtracting $\varepsilon_{\text{drift}}$ from `X_hist` and `U_fut` in `models.py` produces identical outputs to shifting physical `m_in_obs` externally (`max_abs_diff < 1e-6`), confirms zero gradient flows through the masked FiLM drift slot, and verifies non-zero barotropic gradient through `m_in_corr` across all 4 architectures (`PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`). |
| **R-02** | `test_hist_flow_dropout_train_only_behavior` | Asserts `hist_flow_drop_prob = 0.30` masks `X_hist` flow channels only in `model.train()` mode and is strictly a no-op in `model.eval()` mode (`0.0` diff across repeated eval calls). |
| **R-03** | `test_l_grad_per_timestep_future_calm_mask` | Constructs a synthetic batch with (a) fully calm lookback + fully calm future ($M_{\text{calm}} = 1$ everywhere), (b) calm lookback + future ramp at $\tau = 24\text{ h}$ ($M_{\text{calm}} = 1$ for $\tau < 24$, $0$ for $\tau \ge 24$), and (c) active lookback ($M_{\text{calm}} = 0$ everywhere). Asserts exact mask indices, finite `L_grad`, and zero DDP desync when a rank has all-zero $M_{\text{calm}}$. |
| **R-04** | `test_m6_huber_ukf_outlier_immunity` | Injects a `2.0 bar` steady-state bias spike into $20\%$ of a `48 h` calibration window; asserts `M6_huber` produces strictly lower parameter error than standard Gaussian `M6` with `100%` convergence and `< 100 ms` CPU latency. |
| **R-05** | `test_ar1_prewhitened_cusum_low_far_and_high_tpr` | Runs `TwoLayerCUSUM` on synthetic AR(1) ($\rho_1 = 0.90$) clean residuals + step-bias fault; asserts `FAR / 30 days <= 0.50` on clean series and `TPR = 100%` on injected fault. |
| **R-06** | `scripts/verify_release.py --strict` | Stage `specs/spec_calibration_bench_v1.md` and `specs/spec_surrogate_calib_remediation_v2_2.md` in git; assert Gate R-1 (`0` leaks) and Gate R-3 (`0` broken links) both **PASS**. |

---

## 5. Execution Sequence & Go-To-Wave-2 Gate

1. **Implement & Verify `pipetwin_train v2.3.0` Locally:** Apply Fixes 1--5, run `pytest tests/kaggle/ -v` (`24/24` tests passing) and `verify_release.py --strict`, and push `pipetwin-train-lib v2.3.0` to Kaggle.
2. **Retrain `PI-GRU` Stage-B (`~1.47 h`, Kaggle `2x Tesla T4` DDP, `fresh_start=True`):** Uses the locked `Trial 06` hyperparameters (`192 x 2`, `dropout = 0.01`, `lr = 2.1e-3`, `w2 = 0.44`, `w3 = 0.08`, `hist_flow_drop_prob = 0.30`, `l_grad_mask_mode = "per_timestep_future_calm"`). No HPO rerun required.
3. **Run Full $240$-Scenario `bench_calibration_pi_gru` (`< 25 min`, Kaggle `1x Tesla T4`):** Evaluates the remediated `PI-GRU v2.2` checkpoint across `test_cal_80`, `ood_v4_0_corner_mhe`, and `ood_v4_0_functional_zeroshot`, producing the **Before (`v2.1`) vs. After (`v2.2`)** manuscript ablation table.
4. **Go-To-Wave-2 Acceptance Gate:** Launch Wave 2 (`PI-LSTM`, `FNO-FiLM`, `PipelineTransformer` HPO + Stage-B) immediately once `PI-GRU v2.2` clears:
   * `D-2`: $\eta_{\text{drift}} \ge 0.90$, $\eta_\alpha \ge 0.85$, steady $k_c$ leakage $< 0.05$,
   * `D-3`: `test` `steady_state` RMSE $\le 0.12\text{ bar}$ (overall `test` RMSE $\le 0.095\text{ bar}$),
   * `D-5`: Nominal `FAR / 30 days <= 0.50`, `100%` fault TPR,
   * Phase B (`M6_huber` / `M5`): `test_cal_80` `deg_cal <= 1.35`, `alpha_mae <= 0.045`, `drift_mae <= 0.30 kg/s`, `warm_p50 <= 50 ms` on T4.

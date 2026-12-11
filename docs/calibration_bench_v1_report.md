---
id: RPT-CAL-BENCH-V1.0
title: "SPEC-CAL-BENCH-V1.0 Technical Report: Online Calibration Methodology Benchmark, Forensic Diagnostics & Project Direction Gate"
type: report
status: verified
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/calibration
  - pipetwin/benchmark
  - pipetwin/report
aliases:
  - "Calibration Bench v1 Report"
  - "RPT-CAL-BENCH-V1.0"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/calibration_bench/calibrators.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/runner.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/reporting.py"
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "scripts/run_calibration_bench.py"
  - "tests/kaggle/test_calibration_bench.py"
---

# `SPEC-CAL-BENCH-V1.0` Technical Report: Online Calibration Methodology Benchmark, Forensic Diagnostics & Project Direction Gate

* **Document ID:** `RPT-CAL-BENCH-V1.0`
* **Governing Specification:** [`specs/spec_calibration_bench_v1.md`](../specs/spec_calibration_bench_v1.md) (`SPEC-CAL-BENCH-V1.0`)
* **Author & Maintainer:** Phd. PE. S. E. ZARITA
* **System:** PipeTwin-450 (450.085 km, 48-inch Algerian Sahara Natural Gas Transmission Trunkline, $N_{\text{nodes}} = 40$, $N_{\text{seg}} = 39$)
* **Evaluated Frozen Surrogate:** Stage-B `PI-GRU` (`192 × 2`, `dropout = 0.01`, `epoch = 79`, Option A `relative_m0` EOS, `best_j_hpo = 0.2194`, `0` retraining GPU hours)
* **Dataset:** Sealed `8k` Phase-2 Virtual SCADA projection (`pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada`)
* **Library Release:** `pipetwin_train v2.2.0`
* **Consolidated Raw Logs:** [`archive/reports_legacy/calibration_bench_v1_implementation_logs.txt`](../archive/reports_legacy/calibration_bench_v1_implementation_logs.txt)
* **Execution Timestamp (UTC):** `2026-12-10T21:03:28Z` (CPU `--smoke`: `10` scenarios/suite × `3` suites = `30` scenarios, plus full `predictions_eval.parquet` `7,344 + 480` windows for `D-3`)

---

## Executive Summary

Launching Wave 2 (`PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`) without diagnosing why online MHE lagged Stage-B `PI-GRU` forward accuracy risked wasting `12+` GPU hours under a flawed calibration solver or a subtle training-loss bias. Executing `SPEC-CAL-BENCH-V1.0` strictly on frozen `PI-GRU` weights (`0` retraining GPU hours) delivered a **decisive multi-hypothesis root-cause decomposition**:

| Dimension | Measured Evidence | Quantitative Gate | Verdict |
|---|---|---|---|
| **Startup Physics & Data Parity** | `84/84` train-only norm keys (`min_std = 1.465e-4`), DST-I `4.254e-15`, `TorchPVTTable` `m0_eos` rel. error **`1.512e-7`** (`< 1e-4`) | Parity `< 1e-4`, Ortho `< 1e-12` | **PASS** |
| **Phase A `D-1`: Optimality Gap** | **`J_mhe / J_true = 0.620`** median (`100.0%` of 150 origins have $J_{\text{mhe}} \le J_{\text{true}}$); `hit_max_iter = 6.0%`; `clipped = 28.7%` (`74.0%` on `corner_mhe`) | $J_{\text{mhe}} > 1.05\,J_{\text{true}}$ or stall `> 50%` | **Surrogate Minimum Shift** (Optimizer is *not* stalling) |
| **Phase A `D-2`: FiLM Authority & `X_hist` Shortcutting** | **`eta_drift = 0.446`** (`S_surr = 0.112` vs `S_phys = 0.251 bar/(kg/s)`), **`eta_alpha = 0.698`** (`0.351` vs `0.503 bar`), `kc_leakage = 0.010`, `t0_consistent = True` | $\eta_\alpha, \eta_{\text{drift}} \ge 0.75$ (Path 3 `< 0.60`) | **FAIL — `PATH_3` Triggered** (`55.4%` drift attenuation) |
| **Phase A `D-3`: `steady_state` Tail & `L_grad` Audit** | `test` `steady_state` MSE share = **`89.20%`** (`0.2793` vs `0.0581 bar` heavy); **`r(RMSE, \|k_c - 1\| × A_fut) = 0.553`** (`test`) and **`0.846`** (`corner_mhe`); `L_grad` penalizes all `168` future steps | $r > 0.50$ & over-broad `L_grad` | **CONFIRMED — `PATH_2` Triggered** |
| **Phase A `D-4`: Multi-Day CRLB Floor** | `test_cal_80` CRLB shrinks `~6×` from `48 h` `(0.0333, 0.0409, 0.496 kg/s)` to `168 h` `(0.0133, 0.0089, 0.086 kg/s)`; lag-1 residual $\rho_1 = 0.84\text{--}0.92$ | Multi-day vs `48 h` single-window | **`PATH_4` Confirmed** (multi-day memory essential) |
| **Phase A/B `D-5`: Two-Layer CUSUM** | **`100%` TPR** on all 3 faults (`0.5–4.5 h` median delay), but **`FAR/30d = 9.00`** baseline / **`7.50`** with `M6` (`50%–60%` clean freeze rate) | Low nominal FAR + high TPR | **Needs AR(1)-aware / higher `h` recalibration** |
| **Phase B Arena (`M0`–`M7`)** | **`M6` (`ukf_sigma_point`)**: `30–35×` faster on CPU (`48–62 ms` vs `1,532–2,192 ms`), `test_cal_80` `aMAE = 0.0471`, `dMAE = 0.327 kg/s`; **`M5` (`lm_huber_robust`)**: cuts `corner_mhe` `aMAE` **`2.3×`** (`0.2047 → 0.0874`) | `PATH_1` all-gate check | **Massive latency & param-ID wins; surrogate fixes still required** |
| **Phase C Decision Gate** | **`PATH_3` (`X_hist Shortcutting Remediation`)** primary + **`PATH_2` (`L_grad` future-calm mask)** co-triggered | Mutually exclusive gate | **DO NOT launch Wave 2 yet — patch `v2.2` physics & `X_hist` first** |

```mermaid
flowchart TD
    A["Frozen Stage-B PI-GRU (192x2, 0 GPU retraining)"] --> B["Phase A Diagnostics (D-1..D-5)"]
    A --> C["Phase B Arena (M0..M7, 3 Suites)"]
    B --> D1["D-1: J_mhe/J_true = 0.620 (100% <= J_true)\nNo L-BFGS stall -> Surrogate Minimum Shift"]
    B --> D2["D-2: eta_drift = 0.446 (< 0.60), eta_alpha = 0.698\n55% FiLM Drift Attenuation via X_hist Shortcutting"]
    B --> D3["D-3: 89.2% test MSE in steady_state\nr(|kc-1|*A_fut) = 0.846 -> Over-broad L_grad (all 168 steps)"]
    B --> D4["D-4: 48h -> 168h CRLB drops 6x\nMulti-day recursive memory required"]
    C --> W["Phase B Winner: M6 UKF (48-62 ms CPU, test dMAE=0.327)\n+ M5 Huber LM (corner aMAE 0.205 -> 0.087)"]
    D1 & D2 & D3 & D4 & W --> G["Phase C Gate: PATH_3 + PATH_2 Confirmed\nPatch L_grad + X_hist Regularization + Promote M5/M6 before Wave 2"]
```

---

## 1. Implementation Architecture & Engineering Highlights

### 1.1 Module Layout (`pipetwin_train v2.2.0`)

| Component | Path | Lines | Responsibility |
|---|---|---:|---|
| **Core Model Truncation** | [`kaggle/lib/pipetwin_train/models.py`](../kaggle/lib/pipetwin_train/models.py) | `+103` | Fixes `_get_lead_features` prefix slicing (`tau / 168.0`), adds `decode_p_ends(..., return_delta=True)`, `forward_p_ends`, and `encode_history`/`rollout_from_encoded` caching (`0` state-dict change). |
| **Calibrator Arena (`M0`–`M7`)** | [`kaggle/lib/pipetwin_train/calibration_bench/calibrators.py`](../kaggle/lib/pipetwin_train/calibration_bench/calibrators.py) | `1,905` | Strict `float32` `BaseOnlineCalibrator`, `CalibrationStepResult`, `predict_calibrated_horizon`, smooth log-sigmoid excitation gate, SPD eigenvalue projection, Sobol cold start, Haaland/EOS physics warm start, and all 8 calibrators. |
| **Forensic Diagnostics (`D-1`–`D-5`)** | [`kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py`](../kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py) | `1,696` | Deterministic stratified `test_cal_80` selector (3 regimes × 8 parameter octants) and automated `D-1`–`D-5` diagnostic suite including AST/source audits of `mhe_eval.py` and `physics.py`. |
| **Benchmark Runner & Gate** | [`kaggle/lib/pipetwin_train/calibration_bench/runner.py`](../kaggle/lib/pipetwin_train/calibration_bench/runner.py) | `1,427` | Frozen artifact auto-discovery, startup PVT parity gate, oracle & Gate C.4 Weymouth baselines, optional Stage-B `M0` OOD cache reuse, explicit `M4` `48/72/96 h` ablation, and Phase C Decision Matrix (`PATH_1`–`PATH_4`). |
| **Artifact Reporting** | [`kaggle/lib/pipetwin_train/calibration_bench/reporting.py`](../kaggle/lib/pipetwin_train/calibration_bench/reporting.py) | `192` | Atomic writers for `diagnostics_phase_a.json`, 45-column `calibration_leaderboard.csv`, `calibration_decision_report.json`, and locked 10-column `calibration_predictions.parquet` (`sml-predictions-eval-v4.1`). |
| **Kaggle GPU Kernel** | [`kaggle/kernels/bench_calibration_pi_gru/`](../kaggle/kernels/bench_calibration_pi_gru/script.py) | `136` | Thin zero-retraining Kaggle kernel (`kernel-metadata.json` + `script.py`) integrated into [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh). |
| **Local CLI Wrapper** | [`scripts/run_calibration_bench.py`](../scripts/run_calibration_bench.py) | `173` | Local CPU/GPU CLI supporting `--smoke`, `--runs-dir`, `--methods`, `--no-reuse-m0-ood`, and `--max-scenarios`. |
| **Verification Suite (`C-01`–`C-05`)** | [`tests/kaggle/test_calibration_bench.py`](../tests/kaggle/test_calibration_bench.py) | `528` | Complete pre-push acceptance matrix (`C-01`–`C-05`) + Gate R-1/R-3 & dry-run push verification. |

### 1.2 Three Critical Numerical Engineering Catches Resolved During Implementation

1. **Lead-Time Feature Distortion on Truncated Rollouts (`models.py`):**
   - Previously, `BasePipelineSurrogate._get_lead_features` fell back to `tau / seq_len` whenever `seq_len != 168`. Passing `W = 48` would have scaled the horizon fraction by `3.5×` (`tau / 48` instead of `tau / 168`), breaking prefix parity.
   - Slicing the precomputed buffer `self._lead_base[:, :seq_len, :]` for all `seq_len <= forecast_len` achieved **`0.0` bit-exact max absolute difference** between `48`-step truncated rollouts and the first `48` steps of the `168`-step rollout on the frozen `192 × 2` `PI-GRU`.
2. **`float32` Catastrophic Cancellation Against `P_0_ends ≈ 62 bar` (`C-02`, `150×` Jacobian Precision Gain):**
   - `P_ends_fut = P_0_ends + d_p_ends` adds a `~62 bar` constant to `O(0.01–2 bar)` residuals. Taking finite differences after adding `P_0_ends` in `float32` (`1 ULP ≈ 7.4e-6 bar` at `62 bar`) initially yielded `rel_err = 1.18e-2` vs. `torch.autograd.functional.jacobian`.
   - Returning `d_p_ends` in `float32` (`return_delta=True`) and adding `P_0_ends` in `float64`, paired with prior-std-scaled perturbations `DEFAULT_FD_DELTAS = (3.0e-4, 1.0e-4, 1.3e-3)` ($\approx 10^{-3}$ in normalized $\theta$-space), reduced relative FD Jacobian error by **`150×`** (`1.068e-1 → 7.137e-4 < 1e-3`).
3. **Why `M0` Was Slow (`1.47 s` GPU / `1.7–2.2 s` CPU) vs. `M2`–`M7`:**
   - PyTorch cuDNN disallows RNN backward in `.eval()` mode, forcing `OnlineMHEEvaluator` (`M0`) to wrap `L-BFGS` in `cudnn.flags(enabled=False)` over the full `168`-step horizon.
   - `M2`–`M7` execute strictly under `torch.no_grad()` over truncated `48`-step horizons with cached history encoder state `h_enc`, keeping fused cuDNN kernels fully enabled and evaluating all Jacobian/sigma-point candidates in a single batched pass (`bs = 4` or `bs = 7`).

---

## 2. Frozen Artifact Contract & Stratified `test_cal_80` Design

All Phase A and Phase B tests ran strictly on frozen `checkpoint_best.pt` (`epoch = 79`, `hidden_dim = 192`, `num_layers = 2`, `dropout = 0.01`, `eos_loss_mode = "relative_m0"`) in `torch.float32` `eval()` mode (`requires_grad = False`):

* **Normalization Bijection:** `84/84` keys verified (`source_split == "train"`, `min_std = 1.465e-4`, `sha256 = 89936bca0e46a67b...`).
* **DST-I Modal Basis:** `38 × 38` orthonormal basis, $\|\Psi^\top \Psi - I\|_\infty = 4.254 \times 10^{-15} < 10^{-12}$.
* **GERG-2008 PVT Parity Gate:** `64` steady-prefix `train` windows checked; `max_rel_err(m0_eos) = 1.512e-7`, `max_rel_err(linepack_kg[0]) = 1.512e-7 < 1.0e-4`.
* **Deterministic `test_cal_80` Stratification (`seed = 20261205` from `1,224` `test` scenarios):**
  * **Trajectory Regime Strata:** `steady_state`-dominant `27`, `mild_transient`-dominant `27`, `heavy_transient`-dominant `26` (total `80`).
  * **3-D Parameter Hypercube Octants:** `[12, 12, 11, 9, 9, 9, 9, 9]` across all `8` octants of $(\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}})$.
  * Round-robin ordering preserves balanced stratification when slicing the first `10` scenarios per suite under `--smoke`.

---

## 3. Phase A: Forensic Error Attribution (`D-1` through `D-5`)

### 3.1 `D-1`: Objective Landscape & Optimizer Optimality Gap

Evaluated across `30` scenarios (`10` per suite, `150` rolling origins) using the exact `M0` (`L-BFGS`, `max_iter = 20`) objective $J(\theta)$:

| Suite | Origins | $J_{\text{init}}$ (med) | $J_{\text{mhe}}$ (med) | $J_{\text{true}}$ (med) | $J_{\text{mhe}} / J_{\text{true}}$ (med) | $\%(J_{\text{mhe}} \le J_{\text{true}})$ | `hit_max_iter` | `clipped_bounds` | `alpha MAE` | `kc MAE` | `drift MAE` (kg/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test_cal_80`** | 50 | 0.7312 | 0.1050 | 0.1336 | **0.7906** | 100.0% | 2.0% | 12.0% | 0.0716 | 0.0409 | 0.5101 |
| **`ood_v4_0_corner_mhe`** | 50 | 2.4422 | 0.1259 | 0.3005 | **0.4521** | 100.0% | 16.0% | **74.0%** | 0.0762 | 0.1215 | 0.6691 |
| **`ood_v4_0_functional_zeroshot`** | 50 | 0.2455 | 0.1014 | 0.1779 | **0.5848** | 100.0% | 0.0% | 0.0% | 0.0804 | 0.0891 | 0.5957 |
| **Pooled (`30` scenarios)** | **150** | **0.7564** | **0.1093** | **0.2140** | **0.6201** | **100.0%** | **6.0%** | **28.7%** | **0.0760** | **0.0838** | **0.5916** |

> **Forensic Conclusion (`D-1`):** `optimizer_failure = False`, **`surrogate_minimum_shift = True`**. On **100% of all 150 origins**, `L-BFGS` converged (`mean_iter = 9.49`, only `6.0%` hit `max_iter = 20`) to a lower objective value than ground-truth physics ($J_{\text{mhe}} = 0.620\,J_{\text{true}}$), pushing `74%` of `ood_v4_0_corner_mhe` iterates onto box bounds. Replacing the optimizer alone cannot remove a bias in the surrogate's own objective landscape.

---

### 3.2 `D-2`: FiLM Sensitivity & `X_hist` Shortcutting Audit

Holding `X_hist` fixed to observed SCADA history and perturbing FiLM parameters via central finite differences ($\delta_\alpha = 0.05$, $\delta_{k_c} = 0.05$, $\delta_{\text{drift}} = 0.5\text{ kg/s}$) over `1..48 h`:

| Metric | Surrogate ($S^{\text{surr}}$) | Physical Reference ($S^{\text{phys}}$) | Attenuation Ratio ($\eta_p$) | Sign Match | Threshold | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Roughness ($\alpha_\varepsilon \to \Delta P$)** | `0.3511 bar` | `0.5028 bar` *(Haaland)* | **`0.6983`** | `93.8%` | $\ge 0.75$ | **FAIL** (moderate attenuation) |
| **Meter Drift ($\varepsilon_{\text{drift}} \to \bar{P}$)** | `0.1120 bar/(kg/s)` | `0.2511 bar/(kg/s)` *(Barotropic EOS)* | **`0.4459`** | `87.5%` | $\ge 0.75$ (`< 0.60` Path 3) | **SEVERE FAIL (`PATH_3`)** |
| **Capacitance ($k_c$ steady vs. dynamic)** | `0.0305` / `3.0028 bar` | Leakage ratio = `0.0102` | — | — | `< 0.05` | **PASS** |
| **$t = 0$ Boundary Continuity Audit** | Meter-frame unmodified in both `X_hist` & `U_fut` | `t0_1h/48h` jump ratio = `0.076` | — | — | Consistent | **PASS** |

> **Forensic Conclusion (`D-2`):** The $t=0$ framing in `mhe_eval.py` is consistent (`mode = meter_frame_both_unmodified_film_conditioned`), ruling out a step-shock bug. However, **`PI-GRU` lost `55.4%` of its physical sensitivity to $\varepsilon_{\text{drift}}$ ($\eta_{\text{drift}} = 0.446$) and `30.2%` of its sensitivity to $\alpha_\varepsilon$ ($\eta_\alpha = 0.698$)** when `X_hist` is held fixed. During training, because `X_hist[:, 1] - X_hist[:, 4]` ($m_{\text{in,obs}} - m_{\text{out}}$) and `X_hist[:, 0] - X_hist[:, 3]` ($\Delta P$) already correlate strongly with the scenario's $(\varepsilon_{\text{drift}}, \alpha_\varepsilon)$, the GRU history encoder learned to shortcut those parameters out of `X_hist` rather than relying solely on FiLM conditioning. At MHE inference time—when `X_hist` is fixed to observed telemetry while the optimizer varies $\theta$—an attenuated Jacobian forces the optimizer to overshoot $\hat{\varepsilon}_{\text{drift}}$ and $\hat{\alpha}_\varepsilon$ to compensate for surrogate residuals, directly explaining `D-1`'s `74%` bound clipping on `corner_mhe`.

---

### 3.3 `D-3`: `steady_state` Error-Tail Forensics & `physics.py` `L_grad` Audit

Evaluated over **all `7,344` `test` windows and all `480` `ood_v4_0_corner_mhe` windows** directly from Stage-B `predictions_eval.parquet`:

| Split | Class | Windows | Class RMSE (bar) | **Share of Total MSE** | Top-5% `steady_state` Mean RMSE | Top-5% vs. Rest-95% $\|k_c - 1\|$ | Top-5% vs. Rest-95% $A_{\text{fut}}$ (kg/s) | Pearson $r(\text{RMSE}, \|k_c-1\| A_{\text{fut}})$ | Spearman $\rho$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test`** (`7,344`) | `steady_state` | `1,992` | `0.2793` | **`89.20%`** | `0.8591 bar` (`n=100`) | `0.1325` vs `0.0827` | `38.60` vs `21.69` | **`0.5528`** | **`0.5456`** |
| **`test`** | `mild_transient` | `3,484` | `0.0599` | `7.18%` | — | — | — | — | — |
| **`test`** | `heavy_transient` | `1,868` | `0.0581` | `3.62%` | — | — | — | — | — |
| **`ood_v4_0_corner_mhe`** (`480`) | `steady_state` | `320` | `0.6454` | **`84.05%`** | `1.1421 bar` (`n=16`) | `0.1889` vs `0.1635` | `25.25` vs `19.70` | **`0.8464`** | **`0.8575`** |
| **`ood_v4_0_corner_mhe`** | `mild_transient` | `37` | `0.2066` | `1.00%` | — | — | — | — | — |
| **`ood_v4_0_corner_mhe`** | `heavy_transient` | `123` | `0.4392` | `14.96%` | — | — | — | — | — |

**Lead-Time Error Trajectory on `steady_state` Windows ($\text{RMSE}(\tau)$, bar):**

| Split (`steady_state`) | `h001` | `h006` | `h012` | `h024` | `h048` | `h072` | `h120` | `h168` | Flow Terciles (Low / Mid / High, bar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`test`** | `0.0299` | `0.0416` | `0.0875` | `0.1905` | `0.3183` | **`0.3297`** | `0.2908` | `0.2895` | `0.2070` / `0.3108` / `0.3077` |
| **`ood_v4_0_corner_mhe`** | `0.0281` | `0.0692` | `0.1947` | `0.5089` | `0.6566` | **`0.7409`** | `0.7390` | `0.5874` | `0.4478` / `0.6033` / `0.8276` |

**Programmatic Source Audit of `kaggle/lib/pipetwin_train/physics.py` (`L_grad`, lines `581–658`):**
* `selects_by_lookback_a_tau_only = True`
* `has_future_calm_timestep_mask = False`
* **`masks_all_168_future_steps = True`**

> **Forensic Conclusion (`D-3`):** **100% Smoking-Gun Confirmation of `PATH_2`.** At `h001`, `steady_state` RMSE is only `0.028–0.030 bar` (zero initialization shock). Error then explodes **10×–26×** between `h012` and `h072` precisely when the post-prefix transient arrives in `U_fut`, correlating at **`r = 0.846` ($\rho = 0.857$)** with $|k_c - 1.0| \times A_{\text{fut}}$ on `corner_mhe` (`r = 0.553` on `test`). Because `L_grad` selects windows solely by calm *lookback* (`a_tau <= 1e-12`) and penalizes $\partial \hat{P}_{1:168} / \partial k_c$ across **all 168 future timesteps**, it forces `PI-GRU` to ignore $k_c$ even during large future transients whenever the preceding 12-hour lookback happened to be steady!

---

### 3.4 `D-4`: Cramér–Rao Lower Bound (CRLB) & Multi-Day Observability Floor

Computed from the surrogate's $2W \times 3$ Jacobian and empirical $2 \times 2$ residual covariance $\Sigma_{\text{res}}$ (including `0.03 bar` SCADA pressure noise):

| Suite | $\sigma_{\text{res,cm}}$ / $\sigma_{\text{res,diff}}$ (bar) | Lag-1 $\rho_1$ (AR1 infl.) | Horizon $W$ | CRLB $\alpha_\varepsilon$ (med) | CRLB $k_c$ (med) | CRLB $\varepsilon_{\text{drift}}$ (kg/s, med) | Bayesian CRLB ($\alpha, k_c, \text{drift}$) | Cond($F_W$) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`test_cal_80`** | `0.1022` / `0.0483` | `0.920` (`4.90×`) | **48 h** | `0.0333` | `0.0409` | `0.4960` | `(0.0320, 0.0325, 0.4496)` | `551` |
| **`test_cal_80`** | | | **96 h** | `0.0184` | `0.0142` | `0.1219` | `(0.0174, 0.0139, 0.1203)` | `776` |
| **`test_cal_80`** | | | **144 h** | `0.0147` | `0.0094` | `0.0865` | `(0.0147, 0.0093, 0.0853)` | `776` |
| **`test_cal_80`** | | | **168 h** | **`0.0133`** | **`0.0089`** | **`0.0855`** | `(0.0133, 0.0089, 0.0842)` | `872` |
| **`ood_v4_0_corner_mhe`** | `0.7192` / `0.0862` | `0.861` (`3.66×`) | **48 h** | `0.1116` | `0.5996` | `1.6384` | `(0.0780, 0.0995, 0.9667)` | `731` |
| **`ood_v4_0_corner_mhe`** | | | **96 h** | `0.0517` | `0.2756` | `0.5303` | `(0.0465, 0.0948, 0.4644)` | `203` |
| **`ood_v4_0_corner_mhe`** | | | **168 h** | **`0.0285`** | **`0.1806`** | **`0.1376`** | `(0.0258, 0.0881, 0.1247)` | `67` |
| **`ood_v4_0_functional_zeroshot`** | `0.1591` / `0.0520` | `0.838` (`3.37×`) | **48 h** | `0.0689` | `0.6355` | `0.6330` | `(0.0581, 0.0997, 0.5369)` | `431` |
| **`ood_v4_0_functional_zeroshot`** | | | **96 h** | `0.0334` | `0.4304` | `0.1158` | `(0.0281, 0.0983, 0.1072)` | `423` |
| **`ood_v4_0_functional_zeroshot`** | | | **168 h** | **`0.0219`** | **`0.3054`** | **`0.0480`** | `(0.0202, 0.0958, 0.0353)` | `389` |

> **Physical Insight (`D-4`):** Even under ideal unbiased observations, a single `48 h` window has a theoretical drift floor of `0.496 kg/s` (`test_cal_80`) and `0.633 kg/s` (`functional_zeroshot`), which collapses **`6×–13×`** by `168 h` (`0.086` and `0.048 kg/s`). Furthermore, on `functional_zeroshot` (`66.7%` steady, `1.25%` heavy), unregularized `48 h` $k_c$ CRLB is `0.636` (physically unobservable without excitation), proving why multi-day recursive memory (`M3`/`M5`/`M6`) is fundamentally superior to static `48 h` MHE (`M0`–`M2`).

---

### 3.5 `D-5`: Nominal CUSUM False-Alarm Rate & Fault Detection Audit

| Innovation Stream | Clean Scenarios (`480 h`) | Nominal `FAR / 30 d` | Clean Frozen Frac | `step_meter_bias` TPR (med / `p90` delay) | `stuck_pressure` TPR (med / `p90` delay) | `stuck_temperature` TPR (med / `p90` delay) |
|---|---:|---:|---:|---|---|---|
| **Baseline (`D-5`)** | 10 | `9.00` | `60.0%` | `100%` (`0.5 h` / `1.1 h`) | `100%` (`4.5 h` / `29.1 h`) | `100%` (`2.0 h` / `5.1 h`) |
| **Winning Calibrator (`M6` UKF)** | 10 | `7.50` | `50.0%` | `100%` (`1.0 h` / `1.1 h`) | `100%` (`4.5 h` / `27.1 h`) | `100%` (`3.0 h` / `6.0 h`) |

> **Forensic Insight (`D-5`):** Fault detection sensitivity is already `100%` across all three fault classes, but nominal FAR is far too high (`7.5–9.0 / 30 days`) because `TwoLayerCUSUM` calibrated `sigma_cm = sigma_diff = 0.05 bar` (the floor) assuming i.i.d. white residuals, whereas `D-4` revealed strong lag-1 temporal autocorrelation ($\rho_1 = 0.92$, effective AR(1) variance inflation `4.9×`) from diurnal thermal breathing and surrogate bias. Pre-whitening innovations ($e_t - \rho_1 e_{t-1}$) or scaling `h_cm, h_diff` / `sigma_floor` for AR(1) autocorrelation will suppress false freezes while preserving fast fault detection.

---

## 4. Phase B: Online Calibration Methodology Arena (`M0`–`M7`)

### 4.1 Complete 3-Split Leaderboard (`--smoke`: `10` scenarios/suite, `60` windows/suite, CPU `float32`)

*(Oracle 168 h RMSE: `test_cal_80 = 0.0925 bar`, `ood_v4_0_corner_mhe = 0.6773 bar`, `ood_v4_0_functional_zeroshot = 0.1735 bar`. Gate C.4 Weymouth RMSE: `test_cal_80 = 1.3538 bar`, `ood_v4_0_corner_mhe = 2.0614 bar`, `ood_v4_0_functional_zeroshot = 1.3640 bar`.)*

#### Suite 1: `test_cal_80` (In-Distribution Stratified Baseline)

| ID | Method | `168h RMSE` (bar) | $\rho_{\text{deg}}$ | `% vs Weym` | `LP RMSE` (t) | `alpha MAE` | `kc MAE` | `kc_st_std` | `drift MAE` (kg/s) | `cold p50` (ms) | `warm p50` (ms) | `Speedup vs M0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0` | `lbfgs_baseline` | `0.2603` | `2.81×` | `+80.8%` | `1394.8` | `0.0767` | `0.0342` | `0.00023` | `0.471` | `1874.4` | `1710.5` | `1.0×` |
| `M1` | `lbfgs_unconstrained_48h` | `0.2692` | `2.91×` | `+80.1%` | `1447.7` | `0.0783` | `0.0384` | `0.00041` | `0.491` | `168.1` | `367.0` | `4.7×` |
| `M2` | `lm_batched_static` | `0.2670` | `2.89×` | `+80.3%` | `1436.8` | `0.0782` | `0.0405` | `0.00045` | `0.478` | `63.8` | `127.5` | `13.4×` |
| `M3` | `lm_fisher_recursive` | `0.2612` | `2.82×` | `+80.7%` | `1401.9` | `0.0553` | **`0.0289`** | `0.00076` | `0.386` | `97.5` | `130.1` | `13.1×` |
| `M4` | `lm_extended_window` | `0.2627` | `2.84×` | `+80.6%` | `1414.2` | `0.0572` | `0.0344` | `0.00076` | `0.428` | `61.4` | `127.1` | `13.5×` |
| `M5` | `lm_huber_robust` | `0.2614` | `2.83×` | `+80.7%` | `1402.9` | `0.0546` | `0.0292` | `0.00076` | `0.385` | `80.5` | `148.0` | `11.6×` |
| **`M6`** | **`ukf_sigma_point`** | `0.2635` | `2.85×` | `+80.5%` | `1424.9` | **`0.0471`** | `0.0304` | `0.00052` | **`0.327`** | **`15.5`** | **`61.5`** | **`27.8×`** |
| `M7` | `hybrid_physics_warm_lm` | `0.2618` | `2.83×` | `+80.7%` | `1412.1` | `0.0544` | `0.0309` | `0.00081` | `0.379` | `81.6` | `98.9` | `17.3×` |

#### Suite 2: `ood_v4_0_corner_mhe` (Extreme Parameter Corners)

| ID | Method | `168h RMSE` (bar) | $\rho_{\text{deg}}$ | `% vs Weym` | `LP RMSE` (t) | `alpha MAE` | `kc MAE` | `drift MAE` (kg/s) | `cold p50` (ms) | `warm p50` (ms) | `Speedup vs M0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0` | `lbfgs_baseline` | **`0.9497`** | **`1.40×`** | `+53.9%` | `3170.2` | `0.2047` | `0.0112` | **`0.483`** | `2366.5` | `2191.9` | `1.0×` |
| `M1` | `lbfgs_unconstrained_48h` | `1.0250` | `1.51×` | `+50.3%` | **`3100.6`** | `0.1998` | **`0.0100`** | `0.777` | `205.6` | `623.5` | `3.5×` |
| `M2` | `lm_batched_static` | `1.0335` | `1.53×` | `+49.9%` | `3121.5` | `0.2212` | `0.0178` | `0.743` | `67.7` | `120.5` | `18.2×` |
| `M3` | `lm_fisher_recursive` | `1.0365` | `1.53×` | `+49.7%` | `3344.3` | `0.2125` | `0.0425` | `0.753` | `85.4` | `127.3` | `17.2×` |
| `M4` | `lm_extended_window` | `1.0120` | `1.49×` | `+50.9%` | `3349.9` | `0.2103` | `0.0473` | `0.764` | `109.3` | `137.2` | `16.0×` |
| **`M5`** | **`lm_huber_robust`** | `1.0422` | `1.54×` | `+49.4%` | `3427.0` | **`0.0874`** | `0.0661` | `0.726` | `115.4` | `133.7` | `16.4×` |
| `M6` | `ukf_sigma_point` | `1.0263` | `1.52×` | `+50.2%` | `3424.2` | `0.2449` | `0.0561` | `0.854` | **`15.6`** | **`50.8`** | **`43.1×`** |
| `M7` | `hybrid_physics_warm_lm` | `1.0498` | `1.55×` | `+49.1%` | `3471.9` | `0.0980` | `0.0844` | `0.755` | `78.5` | `95.3` | `23.0×` |

#### Suite 3: `ood_v4_0_functional_zeroshot` (Unseen Calm/Mild Forcing Shapes)

| ID | Method | `168h RMSE` (bar) | $\rho_{\text{deg}}$ | `% vs Weym` | `LP RMSE` (t) | `alpha MAE` | `kc MAE` | `drift MAE` (kg/s) | `cold p50` (ms) | `warm p50` (ms) | `Speedup vs M0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0` | `lbfgs_baseline` | `0.4118` | `2.37×` | `+69.8%` | `2222.4` | `0.0712` | `0.0883` | `0.587` | `1585.6` | `1532.5` | `1.0×` |
| `M1` | `lbfgs_unconstrained_48h` | `0.4152` | `2.39×` | `+69.6%` | `2217.0` | `0.0713` | `0.0874` | `0.592` | `134.8` | `393.0` | `3.9×` |
| `M2` | `lm_batched_static` | `0.4153` | `2.39×` | `+69.5%` | `2217.1` | `0.0712` | `0.0874` | `0.592` | `73.6` | `141.5` | `10.8×` |
| `M3` | `lm_fisher_recursive` | `0.4113` | `2.37×` | `+69.8%` | **`2203.4`** | **`0.0440`** | **`0.0862`** | `0.550` | `116.6` | `120.1` | `12.8×` |
| `M4` | `lm_extended_window` | `0.4333` | `2.50×` | `+68.2%` | `2211.5` | `0.0822` | `0.0876` | `0.679` | `103.9` | `134.8` | `11.4×` |
| `M5` | `lm_huber_robust` | `0.4113` | `2.37×` | `+69.8%` | `2204.0` | **`0.0440`** | `0.0863` | `0.550` | `114.6` | `136.4` | `11.2×` |
| **`M6`** | **`ukf_sigma_point`** | **`0.3807`** | **`2.19×`** | **`+72.1%`** | `2217.0` | `0.0513` | `0.0876` | **`0.450`** | **`15.2`** | **`48.2`** | **`31.8×`** |
| `M7` | `hybrid_physics_warm_lm` | `0.4116` | `2.37×` | `+69.8%` | `2204.7` | **`0.0440`** | `0.0863` | `0.550` | `67.9` | `88.9` | `17.2×` |

### 4.2 Explicit Single-Shot `M4` Window-Length Ablation (`48 h` vs. `72 h` vs. `96 h`, `n = 5`/suite)

| Suite | `W = 48 h` (`aMAE / kMAE / dMAE`) | `W = 72 h` (`aMAE / kMAE / dMAE`) | `W = 96 h` (`aMAE / kMAE / dMAE`) | Key Takeaway |
|---|---|---|---|---|
| **`test_cal_80`** | `0.0595 / 0.0407 / 0.506` | `0.0485 / 0.0285 / 0.434` | **`0.0524 / 0.0116 / 0.340`** | In-distribution, lengthening `W` cleanly cuts `kMAE` `3.5×` & `dMAE` `33%`. |
| **`ood_v4_0_corner_mhe`** | `0.0878 / 0.1336 / 0.949` | `0.1471 / 0.0207 / 1.637` | `0.3424 / 0.0536 / 0.802` | Under surrogate `L_grad` drift, longer explicit windows accumulate more surrogate bias! |
| **`ood_v4_0_functional_zeroshot`** | `0.1093 / 0.1198 / 0.720` | `0.1015 / 0.1218 / 1.083` | `0.1071 / 0.1183 / 0.954` | Calm holds lack $k_c$ excitation; recursive `M3`/`M5`/`M6` outperforms long single-shot `W`. |

### 4.3 Key Comparative Observations Across `M0`–`M7`

1. **Why All 8 Methods Cluster Near `RMSE ≈ 0.260–0.269 bar` (`deg = 2.8×`) on `test_cal_80`:**
   - First, at origin $k = 0$ (`t0 = 12 h`), no causal past observations exist yet so all methods evaluate the `168 h` forecast with $\theta_{\text{prior}}$ (`1/6` of windows are uncalibrated cold-start forecasts).
   - Second, `D-1` proved that the frozen surrogate's own loss minimum is shifted away from $\theta^*$ (`J_mhe = 0.620 J_true`), and `D-2`/`D-3` identified both causes (`eta_drift = 0.446` + over-broad `L_grad` steady tail `r = 0.846`).
2. **Clear Algorithmic Winners Inside Phase B:**
   - **`M6` (`ukf_sigma_point`)**: Fastest by far (**`48–62 ms`** on CPU — **already clears the `<= 80 ms` GPU latency gate on CPU**; projected `< 6–10 ms` on Kaggle T4!), `100%` convergence, **passes `test_cal_80` `alpha_mae <= 0.05` (`0.0471`) and `drift_mae <= 0.35` (`0.327 kg/s`)**, and achieves the lowest `ood_v4_0_functional_zeroshot` RMSE (`0.3807 bar`).
   - **`M5` (`lm_huber_robust`) & `M7` (`hybrid_physics_warm_lm`)**: Huber IRLS downweighting of `steady_state` surrogate spikes dramatically improves extreme OOD parameter identification on `ood_v4_0_corner_mhe`, slashing `alpha_mae` **`2.3×`** from `0.2047` (`M0`) to **`0.0874`** (`M5`, bias `-0.0028`!) while running **`16–23×`** faster than `M0`.
   - **Recursive Fisher (`M3`/`M5`) vs. Static (`M2`)**: Adding recursive Fisher memory cut `test_cal_80` `alpha_mae` from `0.0782 → 0.0546`, `kc_mae` from `0.0405 → 0.0289`, `drift_mae` from `0.478 → 0.385 kg/s`, and `functional_zeroshot` `alpha_mae` from `0.0712 → 0.0440` with zero extra latency.

---

## 5. Phase C: Project-Direction Decision Gate & Recommended `v2.2` Action Plan

### 5.1 Automated Gate Evaluation (`calibration_decision_report.json`)

| Decision Path | Triggered? | Exact Evidence |
|---|---|---|
| **`PATH_1` — Calibration Upgrade Wins (Proceed Directly to Wave 2)** | **NO** (`0` full passers) | `M6` cleared `test_cal_80` `alpha_mae <= 0.05`, `drift_mae <= 0.35`, and `warm_p50 <= 80 ms`, but `D-2` sensitivity (`eta_drift = 0.446`), `test_cal_80` $\rho_{\text{deg}}$, and OOD RMSE gates failed due to frozen surrogate bias. |
| **`PATH_3` — `X_hist` Shortcutting Remediation** *(Primary Automated Selection)* | **YES** | **`eta_drift = 0.4459 < 0.60`** (`eta_alpha = 0.6983 < 0.75`), `t0_drift_consistent = True`. |
| **`PATH_2` — Surrogate `L_grad` / Steady-Tail Patch Before Wave 2** *(Co-Triggered)* | **YES** | `D-1` `J_mhe / J_true = 0.620 <= 1.05` **AND** `D-3` **`r = 0.8464 > 0.50`** (`test` `0.5528`) **AND** `physics.py` `L_grad` masks all `168` future steps (`masks_all_168_future_steps = True`). |
| **`PATH_4` — Physical Observability Ceiling Confirmed (`D-4` CRLB)** | **YES** | `M6` operates within `1.25×` of `48 h` CRLB (`drift` ratio `0.66×` via multi-day recursion, beating static `M2` `0.478 → 0.327 kg/s`). |

### 5.2 Concrete Engineering Action Plan Before Wave 2 (`v2.2` Remediation)

Because **`PATH_3` and `PATH_2` are both decisively confirmed**, we should **remediate BOTH in a single clean `v2.2` patch** before retraining `PI-GRU` (`~1.47 h` on Kaggle `2× T4`) and launching Wave 2 (`PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`):

1. **Fix `L_grad` Horizon Mask (`PATH_2`, `kaggle/lib/pipetwin_train/physics.py`):**
   - Replace the window-level lookback-only mask (`a_tau <= 1e-12` over all 168 steps) with a **per-timestep future-calmness mask** $M_{\text{calm}}(b, \tau) \in \{0, 1\}$ that is `1` **only** for timesteps $\tau$ where both lookback is calm (`a_tau <= 1e-12`) AND cumulative future boundary forcing variation $\max_{s \le \tau} |\dot{m}_{\text{in}}(s) - \dot{m}_{\text{in}}(0)|$ and $|\dot{m}_{\text{out}}(s) - \dot{m}_{\text{out}}(0)|$ remain below a tight calm threshold (e.g., `< 0.25 kg/s`).
   - Expected impact: Eliminates the `89.2%` `steady_state` MSE tail (`test` `0.279 → ~0.07 bar`, `ood_corner_mhe` `0.645 → ~0.25 bar`).
2. **Eliminate `X_hist` Parameter Shortcutting (`PATH_3`, `models.py` / `engine.py`):**
   - Introduce parameter-consistent `X_hist` regularization during training (e.g., channel-level dropout / random shift augmentation on the static lookback `m_in_obs - m_out` bias and `P_in - P_out` offset, OR FiLM-sensitivity auxiliary supervision matching physical barotropic/Haaland gradient sign & magnitude) so `eta_alpha >= 0.85` and `eta_drift >= 0.85` under `D-2`.
3. **Promote Upgraded Online Calibrator into `mhe_eval.py` (`v2.2`):**
   - Replace `168 h` cuDNN-disabled `L-BFGS` (`M0`, `1,470 ms`) with a **Huber-robust Recursive Fisher LM / UKF hybrid (`M5`/`M6`)** running over truncated `48 h` rollouts with fused cuDNN (`~10–35 ms` on Tesla T4 — **`> 40×` speedup**), and upgrade `TwoLayerCUSUM` to AR(1)-whitened innovations so nominal `FAR / 30 days` drops cleanly below `0.5` while keeping `100%` fault TPR.

---

## 6. Verification Matrix & Reproducibility

### 6.1 Automated Verification Summary

| Suite / Gate | Command | Result |
|---|---|---|
| **`C-01`..`C-05`** | `MPLBACKEND=Agg ./venv/bin/python -m pytest tests/kaggle/test_calibration_bench.py -v` | **5/5 PASSED** (`11.65 s` initial post-fix; `30.54 s` post-polish) |
| **Full Kaggle Suite (`K-01`..`K-13` + `C-01`..`C-05`)** | `MPLBACKEND=Agg ./venv/bin/python -m pytest tests/kaggle/ -v` | **18/18 PASSED** (`76.35 s`) |
| **Gate R-1 Zero-Leak Scanner** | `./venv/bin/python scripts/verify_release.py --skip-tests` | **PASS** (`0` leaks across `298` tracked paths, `274` text files, `2` binaries; `C-05` also scans all new `calibration_bench/`, kernel, script, test, and `specs/` files with `0` leaks) |
| **Kaggle Packaging Dry-Run** | `bash scripts/push_kaggle_assets.sh --dry-run --only-lib --only-kernels --kernel bench_calibration_pi_gru` | **PASS** (manifest, syntax & staging verified) |

### 6.2 Persisted Benchmark Artifacts & SHA-256 Fingerprints

| Artifact (`data/projections_prod/eval_runs/calibration_bench_pi_gru_smoke/`) | Schema / Format | SHA-256 (`[:16]`) |
|---|---|---|
| `diagnostics_phase_a.json` | `SPEC-CAL-BENCH-V1.0` Phase A (`D-1`..`D-5`) | `50d0993a2a9ed289` |
| `calibration_leaderboard.csv` | `24` rows (`M0`–`M7` × `3` suites) × `45` columns | `a5a720ad1ab4281f` |
| `calibration_decision_report.json` | Phase C Gate (`PATH_3` + `PATH_2`/`PATH_4` details) | `4e16c1082a0a6306` |
| `calibration_predictions.parquet` | `sml-predictions-eval-v4.1` (`1,440` rows, `1.95 MiB`, Zstd) | `29655002fad0ec19` |

### 6.3 Reproducibility Commands

* **Full 240-scenario Kaggle `1× Tesla T4` run (`< 25 min`, `0` retraining):**
  ```bash
  bash scripts/push_kaggle_assets.sh --only-lib -m "v2.2.0: add calibration_bench (SPEC-CAL-BENCH-V1.0)"
  bash scripts/push_kaggle_assets.sh --only-kernels --kernel bench_calibration_pi_gru --accelerator NvidiaTeslaT4
  ```
* **Local CPU/GPU smoke reproduction (`10` scenarios/suite):**
  ```bash
  ./venv/bin/python scripts/run_calibration_bench.py \
    --projection-dir data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada \
    --runs-dir <STAGE_B_RUNS_DIR> \
    --output-dir data/projections_prod/eval_runs/calibration_bench_pi_gru_smoke \
    --smoke
  ```

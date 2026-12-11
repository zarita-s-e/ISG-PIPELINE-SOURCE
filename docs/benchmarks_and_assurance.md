---
id: RPT-BENCHMARKS-ASSURANCE
title: "Verification, Validation & Assurance Benchmarks"
type: report
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/report
  - pipetwin/benchmark
  - pipetwin/theory
  - pipetwin/calibration
  - pipetwin/fdi
aliases:
  - "Benchmarks & Assurance"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "benchmarks/engine_vv_report.json"
  - "scripts/run_engine_benchmarks.py"
  - "benchmarks/scada_accuracy.py"
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/runner.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
---

# Verification, Validation & Assurance Benchmarks

**Author:** Phd. PE. S. E. ZARITA  
**Standards Alignment:** `DNV-RP-A204`, `DNV-RP-0497`, `DNV-RP-0513`, `DNV-RP-0665`, `ISO/IEC 5259-2:2024`, `ASME V&V 20-2009`  
**Primary Telemetry Sources:** [`benchmarks/engine_vv_report.json`](../benchmarks/engine_vv_report.json), [`docs/dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md), [`docs/prod_8k_generation_report.md`](prod_8k_generation_report.md), [`docs/pipetwin_v4_1_progression_report.md`](pipetwin_v4_1_progression_report.md)

---

## 1. Upstream Engine v4.0 V&V Suite (5/5 Gates PASS)

The locked physics kernel in [`engine/`](../engine/) is audited across five independent numerical and empirical field benchmarks (`scripts/run_engine_benchmarks.py`, total runtime `244.73 s`, `overall_gates_passed = true`).

### 1.1 Benchmarks B1 & B2 — Spatial Grid Convergence & Stiff ODE Scaling

![Grid Convergence and Solver Scaling](figures/fig01_grid_convergence_and_solver_scaling.png)

| $N_{\text{nodes}}$ | Half-Cell Vol. Err | Half-Cell $M_0$ (t) | Half-Cell Outlet RMSE vs. $N=320$ (bar) | Legacy Outlet RMSE (bar) | `RK45` 240 h (s) | Sparse `BDF` 240 h (s) | `BDF` Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `20` | `0.0000%` | `26,780.09` | `0.003799` | `0.922931` | — | — | — |
| `40` | `0.0000%` | **`26,777.15`** | **`0.000791`** | `0.460886` | `4.420` | **`0.253`** | **`17.49×`** |
| `80` | `0.0000%` | `26,776.83` | `0.001382` | `0.230493` | `14.932` | `0.285` | `52.49×` |
| `160` | `0.0000%` | `26,776.73` | `0.000794` | `0.115223` | `47.336` | `0.375` | `126.33×` |
| `320` | `0.0000%` | `26,776.68` | `0.000000` | `0.057401` | `138.819` | **`0.675`** | **`205.64×`** |

### 1.2 Benchmarks B3 & B4 — GERG-2008 PVT Resolution & 371 h Field SCADA Hindcast

![PVT Resolution and 371h Field SCADA Hindcast Ablation](figures/fig02_pvt_and_scada_317h_ablation.png)

* **B3 PVT Tabulation (`5,000` random CoolProp HEOS probes on `[35, 75] bar × [285, 330] K`):** The shipped `50×50` grid (`72.8 KiB`, `0` NaNs) achieves $\rho$ $p_{99} = 0.00851\%$, $\partial\rho/\partial P$ $p_{99} = 0.00986\%$ (`25×` tighter than the `0.25%` gate), $Z$ $p_{99} = 0.00205\%$, and $\mu$ $p_{99} = 0.01079\%$ at `44.35 ns/node`.
* **B4 371 h Field SCADA Ablation Ladder ([`data/scada_transient_317h.csv`](../data/scada_transient_317h.csv)):**

| Ablation Stage | Inlet RMSE (bar) | Inlet $R^2$ | Outlet RMSE (bar) | Outlet $R^2$ | Max Linepack Discrep. (%) |
|---|---:|---:|---:|---:|---:|
| `1_uncalibrated_raw` | `3.4229` | `0.1023` | `3.5438` | `0.1082` | `0.0028%` |
| `2a_geo_ols_calibrated_const_T` | `0.6176` | `0.9708` | `0.5831` | `0.9759` | `0.0012%` |
| `2_calibrated_const_T` | `0.1177` | `0.9989` | `0.0979` | `0.9993` | `0.0018%` |
| `3a_calibrated_oracle_T_pchip_instant` | `0.1147` | `0.9990` | `0.0997` | `0.9993` | `2.1918%` |
| `3b_calibrated_oracle_T_pchip_damped_buried` | **`0.1140`** | **`0.9990`** | **`0.1002`** | **`0.9993`** | `1.8967%` |

* **Rolling 168 h Causal Kalman vs. Oracle Thermal Driver (`13` windows):** Mean Oracle Outlet RMSE = `0.08855 bar`, Mean Causal Kalman Outlet RMSE = **`0.08707 bar`**, mean $|\Delta\text{RMSE}| = \mathbf{0.00577\text{ bar}}$ (gate `< 0.08 bar`).
* **Phase-1 Endpoint Capacitance Policy Lock (`policy="inlet"`):** $k_c^{\text{engine}} = 0.921482$, $\varepsilon_{\text{drift}} = 1.605457\text{ kg/s}$, mean station RMSE = `0.102306 bar` (verified parity against legacy `policy="split"` $k_c^{\text{engine}} = 0.921740$, RMSE `0.107864 bar`).

### 1.3 Benchmark B5 — Saharan Two-Scale Thermal Fidelity & Prod-8k Throughput

![Saharan Two-Scale Thermal Fidelity and Prod-8k Throughput](figures/fig03_thermal_fidelity_and_prod8k_throughput.png)

* **200-Member Saharan Thermal Ensemble:** Reproduces empirical SCADA Inlet/Outlet $\sigma_T$ (`2.68 / 1.23 K` vs. `2.96 / 1.31 K`), median daily spread (`7.17 / 3.39 K` vs. `7.43 / 3.58 K`), $p_{95}$ hourly slew (`2.72 / 0.97 K/h` vs. `2.83 / 0.96 K/h`), and lag-0 Inlet–Outlet cross-correlation (`0.624` vs. `0.610`). Out-of-sample Days 10–15 mean 90% PI coverage = **`93.44%`** (gate `[82%, 98%]`).
* **Prod-8k (`pool-v4.1-prod-8k`) 4-Pinned-Core Throughput:** `8,191 / 8,192` (`99.99%`) main Sobol scenarios + `240 / 240` (`100.0%`) OOD scenarios generated in `1,285.06 s` main PDE wall (**`10.48 pipe-yr/min`**, `0.1569 s/scenario` effective, `0.5643 s` per-worker median across `3,639` `BDF` and `4,792` `Radau` runs).

---

## 2. Physics Pool Conservation & MHE Identifiability (Prod-8k)

![Prod-8k Dual Integral Mass Conservation and MHE Gramian Conditioning](figures/fig04_prod8k_mass_closure_and_mhe.png)

* **Gate B.2 Dual Integral Mass Conservation (`8,431` trajectories × `961` knots = `8.10M` state rows):**
  * Barotropic continuity closure $\varepsilon_{\text{baro}}$: median **`1.290e-7`** (`0.000013%`), max **`8.278e-6`** (`0.000828%`, `60×` tighter than the `0.05%` hard-fail ceiling).
  * Diurnal Saharan thermal breathing $\varepsilon_{\text{breath}}$: median **`1.278%`**, max **`2.408%`** (bounded below `2.50%` hard-fail across all `8,431` accepted runs; the sole rejection out of `8,192` candidates was a clean `BREATHING_BOUNDS` cold-tail rejection at `2.71%`).
* **Gate B.4 Excitation & 16-Scenario MHE Sensitivity Audit:**
  * Window excitation balance (`77,821` main windows): `26.03%` steady anchors ($\ge 10\%$), `61.12%` active transient windows ($\ge 50\%$).
  * Structural steady-prefix decoupling (16/16): $\max\|\partial P/\partial k_c\|_\infty = \mathbf{0.0\text{ bar}}$, $\min\|\partial P/\partial\alpha_\varepsilon\|_2 = \mathbf{2.48\text{ bar}}$ (`> 0.50 bar`).
  * Active-knot range-scaled Gramian condition number $\kappa_2(\tilde{J}^\mathsf{T}\tilde{J})$: pooled **`5.63`**, median **`13.00`**, max **`51.33`** (`9.7×` below the `500.0` ceiling).

---

## 3. Strictly Causal Baselines & Complete 12/12 `ISO/IEC 5259-2:2024` Scorecard

![Causal Baselines SCADA vs Clean Oracle and 12-Gate Safety Margins](figures/fig05_causal_baselines_and_sla_margins.png)

### 3.1 Gate C.4 — Virtual SCADA vs. Clean Oracle Headroom (`16,176` Eval Windows)

| Eval Split ($N_{\text{win}}$) | `persistence` (bar) | `damped_linear_extrap` (bar) | `causal_steady_weymouth` SCADA (bar) | `causal_steady_weymouth` Clean (bar) | Drift + SCADA Error Floor |
|---|---:|---:|---:|---:|---:|
| `val` (`7,392`) | `2.7670` | `2.7314` | **`1.3367`** | **`0.5153`** | `+0.821 bar` (`-61.4%` clean) |
| `test` (`7,344`) | `2.7050` | `2.6823` | **`1.3538`** | **`0.5044`** | `+0.849 bar` (`-62.7%` clean) |
| `ood_v4_0_amplitude` (`480`) | `1.1685` | `1.3633` | **`1.3235`** | **`0.4175`** | `+0.906 bar` (`-68.5%` clean) |
| `ood_v4_0_corner_mhe` (`480`) | `3.7364` | `4.2221` | **`2.0613`** | **`0.7727`** | `+1.289 bar` (`-62.5%` clean) |
| `ood_v4_0_functional_zeroshot` (`480`) | `0.3740` | `0.4905` | **`1.3640`** | **`0.3770`** | `+0.987 bar` (`-72.4%` clean) |

### 3.2 Complete 12/12 `ISO/IEC 5259-2:2024` Production Gate Summary

| Metric ID | ISO 5259-2 Characteristic | Pilot-128 (`modal_scada`) | Prod-8k (`modal_scada`) | Prod-8k (`modal_clean`) | Gate Threshold | Status |
|---|---|---|---|---|---|---|
| `QM-A0-LINEAGE` | Traceability | `4/4` assets verified | `4/4` assets, clean git | `4/4` assets, clean git | `4` assets, clean git (prod) | **PASS** |
| `QM-A1-OVERALL-ACC` | Completeness | `100.0%` (`25/25` cells) | `99.99%` (`min_cell 99.70%`) | *shared Phase 1* | `>= 92%` / `>= 80%` | **PASS** |
| `QM-B1-STATE-BOUNDS` | Accuracy | `dP/dt 5.99e-4`, `dF/dt 0.042` | `dP/dt 8.84e-4`, `dF/dt 0.051` | *shared Phase 1* | `<= 0.05` / `<= 2.0` | **PASS** |
| `QM-B2-MASS-CLOSURE` | Consistency | `baro 4.87e-6`, `breath 1.88%` | `baro 8.28e-6`, `breath 2.41%` | *shared Phase 1* | `< 5e-4` / `< 2.50%` | **PASS** |
| `QM-B3-ANTI-DEGEN-ODD` | Representativeness | `min_dm 6.50`, `4/4` ODD | `min_dm 6.50`, `4/4` ODD | *shared Phase 1* | `>= 1.0`, `[q05, q95]` | **PASS** |
| `QM-B4-MHE-IDENTIFIABILITY` | Identifiability | `dP/dkc=0.0`, $\kappa_2=4.43$ | `dP/dkc=0.0`, $\kappa_2=5.63$ | *shared Phase 1* | `dP/dkc<1e-5`, $\kappa_2<500$ | **PASS** |
| `QM-C1-CAUSALITY` | Credibility | `diff=0.0`, `6/6` disjoint | `diff=0.0`, `6/6` disjoint | `diff=0.0`, `6/6` disjoint | Exact `0.0`, disjoint | **PASS** |
| `QM-C2-OBSERVABILITY` | Compliance | `['X_hist','P_0_ends','U_fut']` | `['X_hist','P_0_ends','U_fut']` | `['X_hist','P_0_ends','U_fut']` | Strict allowlist + guard | **PASS** |
| `QM-C3-NORMALIZATION` | Consistency | `train`, `84/84`, `min_std 1.45e-4` | `train`, `84/84`, `min_std 1.46e-4` | `train`, `84/84`, `min_std 1.46e-4` | `train`, `> 1e-6`, exact | **PASS** |
| `QM-C4-BASELINES` | Accuracy | All finite (`11.8 s`) | All finite (`703.2 s`) | All finite (`361.4 s`) | All finite | **PASS** |
| `QM-D1-STEADY-AUTOGRAD` | Consistency | `m0_err 7.45e-8`, `grad_kc=0.0` | `m0_err 9.87e-8`, `grad_kc=0.0` | `m0_err 9.87e-8`, `grad_kc=0.0` | `< 1e-4`, `<= 1e-12` | **PASS** |
| `QM-D2-DATALOADER` | Efficiency | `4,159.7 win/s` | **`6,512.3 win/s`** | **`5,679.5 win/s`** | `>= 2,000` (target `3,000`) | **PASS** |

---

## 4. Neural Surrogate (`v2.1 → v2.2 → v2.3`), `M6_iukf` Calibration Arena & FDI Scorecard

Evaluated on the sealed `pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada` Virtual SCADA benchmark (`pipetwin_train v2.4.0`, `PI-GRU` `192 × 2` trained on Kaggle `2× Tesla T4` DDP, `80` epochs), progression across `v2.1 → v2.2 → v2.3` resolves steady-state gradient interference (`PATH_2`), recurrent leaky-integrator drift saturation (`tau_eff ~ 24 h`), online calibration latency, and autocorrelated false alarms.

### 4.1 Surrogate Progression (`v2.1 → v2.2 → v2.3` on `PI-GRU`)

| Dimension / Metric | `v2.1` ([`RPT-CAL-BENCH-V1.0`](calibration_bench_v1_report.md)) | `v2.2` ([`RPT-SURROGATE-CALIB-V2.2`](surrogate_calib_remediation_v2_2_report.md)) | `v2.3` ([`RPT-PIPETWIN-V2.3-BENCH`](pipetwin_v4_1_progression_report.md)) | Net Gain (`v2.1 → v2.3`) |
|---|---|---|---|---|
| **EOS & `L_grad` Regime** | `relative_m0` + lookback `a_tau` | `relative_m0` + `per_timestep_future_calm` | `relative_m0` + `per_timestep_future_calm` | Eliminated `PATH_2` |
| **Drift Conditioning** | FiLM slot `2` only (`X_hist` raw) | Boundary de-bias + flow drop `0.30` | **Analytical Barotropic Skip** + drop `0.45` + `dP` jitter `0.05` | Exact mass conservation |
| **Stage-B `best_j_hpo`** | `0.2194` (`ep 79`) | `0.1253` (`ep 78`) | **`0.1062`** (`ep 78`) | **`−51.6%`** |
| **`test` Overall Oracle RMSE** (`7,344` win) | `0.1040 bar` | `0.0326 bar` | **`0.0244 bar`** *(beats Weymouth `1.3538 bar` by `55.5×`)* | **`4.3×` lower** |
| **`test` `steady_state` Oracle RMSE** (`1,992` win) | `0.2793 bar` (`89.2%` MSE) | `0.0288 bar` (`21.3%` MSE) | **`0.0236 bar`** (`25.2%` MSE) | **`11.8×` lower** |
| **`test` Linepack EOS RMSE** | `138.0 t` | `56.6 t` (`0.299%`) | **`55.3 t`** (`0.290%`) | **`2.5×` lower** |
| **`ood_v4_0_amplitude` Oracle RMSE** (`480` win) | — | `0.1041 bar` | **`0.0258 bar`** | **`4.0×` lower** |
| **`ood_v4_0_corner_mhe` Oracle RMSE** (`480` win) | `0.6773 bar` *(smoke)* | `0.2935 bar` | **`0.0637 bar`** | **`10.6×` lower** |
| **`ood_v4_0_functional_zeroshot` Oracle RMSE** (`480` win) | `0.1735 bar` *(smoke)* | `0.1792 bar` | **`0.0628 bar`** | **`2.8×` lower** |
| **`D-2` $\eta_\alpha$ (`48 h`)** | `0.698` (`93.8%` sign) | **`0.795`** (`100%` sign) | `0.759` (**`100%` sign**, `D-2 passed=True`) | Clears Phase C (`>= 0.75`) |
| **`D-2` $\eta_{\text{drift}}$ (`48 h` / `168 h`)** | `0.446` / `~0.28` | `0.503` / `0.197` | **`0.994` / `0.994`** (`0.9938 / 0.9937`) | **Exact barotropic conservation** |
| **`D-2` Calm-Step $k_c$ Leakage** | `0.0102` | `0.00289` | **`0.00211`** | **`4.8×` tighter** |
| **`D-4` `test_cal_80` `48 h` CRLB** ($\alpha / k_c / \varepsilon_{\text{drift}}$) | `0.033 / 0.041 / 0.496` | `0.032 / 0.0087 / 0.197` | **`0.0263 / 0.0052 / 0.0240`** | **`20.7×` tighter drift CRLB** |

### 4.2 `M6_iukf` Online Calibration Arena (`240` Scenarios × `10` Methods on Tesla T4)

Executed across `3` suites × `80` scenarios = **`240` scenarios** (`6` rolling origins `t0 ∈ {12, 24, 36, 48, 60, 72} h`, `1,440` windows/method) comparing `10` calibrators (`M0`–`M7`, `M6_huber`, `M6_iukf`) strictly in `float32` `eval()` mode (`calibration_bench_pi_gru_v2-3-r2`):

| Suite (`80` Scenarios, `480` Windows) | Oracle Settled RMSE | Method | `RMSE_all` (bar) | `RMSE_cal` (bar) | `RMSE_settled` (bar) | `alpha MAE` | `kc MAE` | `drift MAE` (kg/s) | `warm p50` (ms) | `Conv %` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test_cal_80`** *(In-Dist)* | `0.0233 bar` | `M0` (`L-BFGS`) | `0.5944` | `0.4341` | `0.1117` | `0.0495` | `0.0124` | `0.0936` | `1,258.3` | `98.0%` |
| | | `M6_huber` (`UKF`) | `0.5990` | `0.4416` | `0.0975` | `0.0583` | `0.0114` | `0.0669` | `6.55` | **`100.0%`** |
| | | **`M6_iukf`** (`IUKF`) | **`0.5797`** | **`0.4096`** | **`0.0780`** | **`0.0441`** | **`0.0071`** | **`0.0602`** | **`12.89`** | **`100.0%`** |
| **`ood_v4_0_corner_mhe`** *(Extreme)* | `0.0694 bar` | `M0` (`L-BFGS`) | `0.8796` | `0.4510` | `0.1386` | `0.0588` | `0.0099` | `0.0775` | `1,674.7` | `84.5%` |
| | | **`M6_iukf`** (`IUKF`) | **`0.8728`** | **`0.4349`** | **`0.1115`** | `0.0692` | **`0.0050`** | **`0.0507`** | **`12.95`** | **`100.0%`** |
| **`ood_v4_0_functional_zeroshot`** *(Calm)* | `0.0679 bar` | `M0` (`L-BFGS`) | `0.4848` | `0.1679` | `0.0985` | `0.0942` | `0.0741` | `0.0691` | `1,358.7` | `97.2%` |
| | | **`M6_iukf`** (`IUKF`) | **`0.4816`** | **`0.1565`** | **`0.0946`** | **`0.0688`** | **`0.0615`** | **`0.0556`** | **`12.96`** | **`100.0%`** |

`M6_iukf` runs **`98×–129×` faster than `M0` (`L-BFGS`)** on Tesla T4 (`12.89–12.96 ms` `warm_p50`) at `100.0%` convergence, cutting `test_cal_80` drift error (`0.0602 kg/s`) directly into the theoretical `D-4` `48 h` CRLB band (`0.0240 kg/s` i.i.d. / `0.0981 kg/s` AR(1)-adjusted).

### 4.3 Dual-Timescale AR(1)-CUSUM + `24 h` EWMA FDI Scorecard (`80` Scenarios, `3,840 h`)

Calibrated on `40` clean `val` scenarios (`k_slack = 0.75`, `h_cm = h_diff = 6.75`, `ewma_lambda = 0.08`, `ewma_quantile = 0.999`, `ewma_thresh_cm = 0.085 bar`, `ewma_thresh_diff = 0.100 bar`), the `v2.3` dual-timescale detector eliminates `v2.1`'s autocorrelated false alarms while restoring `stuck_temperature` sensitivity lost in `v2.2`:

| Release / Detector | Clean Freeze Frac | Nominal `FAR / 30 d` | `step_meter_bias` TPR (`med / p90`) | `stuck_pressure` TPR (`med / p90`) | `stuck_temperature` TPR (`med / p90`) |
|---|---:|---:|---|---|---|
| **`v2.1` (`M6`, unwhitened `TwoLayerCUSUM`)** | `50.0%` | `7.50` | `100.0%` (`1.0 / 1.1 h`) | `100.0%` (`4.5 / 27.1 h`) | `100.0%` (`3.0 / 6.0 h`) |
| **`v2.2` (`M6_huber`, AR(1) `h=6.0`, no EWMA)** | `5.0%` | `0.75` | `100.0%` (`2.0 / 3.0 h`) | `96.25%` (`5.0 / 30.0 h`) | `83.75%` (`10.0 / 24.4 h`) |
| **`v2.3` (`M0` residuals, AR(1) `h=6.75` + `24 h` EWMA)** | **`1.25%`** (`1/80`) | **`0.19`** (`0.1875`) | **`100.0%`** (`2.0 / 3.0 h`) | **`96.25%`** (`5.0 / 30.0 h`) | **`98.75%`** (`12.0 / 24.2 h`) |
| **`v2.3` (`M6_iukf` residuals, AR(1) `h=6.75` + `24 h` EWMA)** | `3.75%` (`3/80`) | `0.56` (`0.5625`) | `100.0%` (`2.0 / 3.0 h`) | `97.50%` (`5.0 / 30.0 h`) | `97.50%` (`12.0 / 23.0 h`) |

---

## 5. Detailed Companion Reports

- Full `v1.0 → v2.1 → v2.2 → v2.3` progression, 240-scenario `M6_iukf` tables, CRLB & FDI analysis: [`docs/pipetwin_v4_1_progression_report.md`](pipetwin_v4_1_progression_report.md)
- Frozen-surrogate `D-1`..`D-5` & 8-method calibration bench baseline (`v2.1`): [`docs/calibration_bench_v1_report.md`](calibration_bench_v1_report.md)
- `v2.2` boundary de-biasing & future-calm `L_grad` remediation report: [`docs/surrogate_calib_remediation_v2_2_report.md`](surrogate_calib_remediation_v2_2_report.md)
- Thematic literature review (`49` BibTeX references) & SOTA positioning: [`docs/literature_review_and_positioning.md`](literature_review_and_positioning.md)
- Full Pilot-128 tables & execution logs: [`docs/dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md) · [`docs/latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf`](latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf)
- Full Prod-8k campaign report: [`docs/prod_8k_generation_report.md`](prod_8k_generation_report.md)
- Upstream Engine v4.0 V&V audit report: [`docs/latex/v4_vv_audit_report/v4_vv_audit_report.pdf`](latex/v4_vv_audit_report/v4_vv_audit_report.pdf)
- CPU/GPU solver scaling & FP32 analysis: [`docs/benchmarks/solver_cost_and_margins.md`](benchmarks/solver_cost_and_margins.md)

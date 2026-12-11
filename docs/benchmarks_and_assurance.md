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
aliases:
  - "Benchmarks & Assurance"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "benchmarks/engine_vv_report.json"
  - "scripts/run_engine_benchmarks.py"
  - "benchmarks/scada_accuracy.py"
---

# Verification, Validation & Assurance Benchmarks

**Author:** Phd. PE. S. E. ZARITA  
**Standards Alignment:** `DNV-RP-A204`, `DNV-RP-0497`, `DNV-RP-0513`, `DNV-RP-0665`, `ISO/IEC 5259-2:2024`, `ASME V&V 20-2009`  
**Primary Telemetry Sources:** [`benchmarks/engine_vv_report.json`](../benchmarks/engine_vv_report.json), [`docs/dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md), [`docs/prod_8k_generation_report.md`](prod_8k_generation_report.md)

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

## 4. Detailed Companion Reports

- Full Pilot-128 tables & execution logs: [`docs/dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md) · [`docs/latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf`](latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf)
- Full Prod-8k campaign report: [`docs/prod_8k_generation_report.md`](prod_8k_generation_report.md)
- Upstream Engine v4.0 V&V audit report: [`docs/latex/v4_vv_audit_report/v4_vv_audit_report.pdf`](latex/v4_vv_audit_report/v4_vv_audit_report.pdf)
- CPU/GPU solver scaling & FP32 analysis: [`docs/benchmarks/solver_cost_and_margins.md`](benchmarks/solver_cost_and_margins.md)

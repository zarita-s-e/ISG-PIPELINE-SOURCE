---
id: SPEC-DG-V4.1
title: "SPEC-DG-V4.1: Physics Pool & Disposable ML Projection Factory"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "SPEC-DG-V4.1"
  - "Data Generation Spec v4.1"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/cli.py"
  - "data_generation/runner.py"
  - "data_generation/prepare_ml.py"
  - "data_generation/qa_audit.py"
  - "data_generation/modal.py"
---

# `SPEC-DG-V4.1`: Physics Pool & Disposable ML Projection Factory

**Document ID:** `SPEC-DG-V4.1`  
**Status:** Active / Verified (`12/12` `ISO/IEC 5259-2:2024` gates passing on Pilot-128 & Prod-8k)  
**Author:** Phd. PE. S. E. ZARITA  
**Assurance Frameworks:** `DNV-RP-A204`, `DNV-RP-0497`, `DNV-RP-0513`, `DNV-RP-0665`, `ISO/IEC 5259-2:2024`, `ASME V&V 20-2009`

---

## 1. Objective & Architectural Mandate

`SPEC-DG-V4.1` specifies a deterministic, cryptographically traceable two-phase synthetic data factory built on the locked **PipeTwin-450** v4.0 physics kernel (`450.085 km`, `48-inch` Algerian Sahara natural gas trunkline, $N_{\text{nodes}}=40$, $N_{\text{seg}}=39$, half-cell endpoint volumes, GERG-2008 `50×50` bilinear PVT table):

1. **Phase 1 — Immutable Physics Pool (`data/physics_pool*/`):** Generates clean, sensor-noise-free `float64` PDE trajectories (`240 h` horizon, `961` knots @ `900 s`) across dyadic scrambled Sobol-2$^m$ campaigns and three dedicated OOD packs.
2. **Phase 2 — Disposable ML Projections (`data/projections*/`):** Compiles `float32` training/evaluation window shards (`1 h` telescoping cadence, $L_H=13, L_F=168$), 38-mode DST-I interior modal coefficients, Virtual SCADA (or Clean Oracle) observation frames, and train-only Welford normalization statistics with **zero PDE re-runs**.
3. **Phase 3 — Automated 12-Gate QA Audit:** Enforces hard acceptance gates across Pillars A (Lineage & Acceptance), B (Physics & MHE Identifiability), C (Causality, Observability & Causal Baselines), and Gate D (PyTorch `TorchPVTTable` parity, steady-branch autograd, and 4-worker `DataLoader` throughput).

---

## 2. Quantitative SLA Scorecard (§1.2)

| Metric | Target | Hard-Fail Threshold | Verified Pilot-128 | Verified Prod-8k |
|---|---|---|---|---|
| Rollout / Total Horizon | `168 h` / `240 h` | `< 240.0 h` | `168 h` / `240.0 h` | `168 h` / `240.0 h` |
| Main Acceptance Rate | `>= 92.0%` (`min_cell >= 80%`) | `< 92.0%` | `128/128` (`100.0%`) | `8,191/8,192` (`99.99%`) |
| 1-Core 240 h PDE Mean Wall | `<= 0.28 s` med | `> 0.55 s` mean | `0.491 s` mean (ULV laptop) | `0.564 s` med (4 pinned cores, `10.48 pipe-yr/min`) |
| Barotropic Mass Closure ($\varepsilon_{\text{baro}}$) | Med `< 0.008%` (`8e-5`) | Max `>= 0.05%` (`5e-4`) | Med `1.17e-7`, Max `4.87e-6` | Med `1.29e-7`, Max `8.28e-6` |
| Diurnal Breathing ($\varepsilon_{\text{breath}}$) | `1.90%–2.20%` max | Max `>= 2.50%` | Med `1.32%`, Max `1.88%` | Med `1.28%`, Max `2.41%` |
| 38-Mode DST-I `float64` Recon | `< 1e-12 bar` | `> 1e-10 bar` | `7.11e-15 bar` (`\|\Psi^\mathsf{T}\Psi-I\|_\infty=2.79e-15`) | Identical analytical basis |
| Phase-2 Compile Speed (`0` PDE reruns) | `<= 8.0 s / 1k` | `> 30.0 s / 1k` | `17.06 s / 1k` (`2.70 s`) | `11.31 s / 1k` (`95.4 s` SCADA) |
| Gate D `DataLoader` Throughput (4 workers) | `>= 3,000 win/s` | `< 2,000 win/s` | `4,159.7 win/s` | `6,512.3 win/s` (`modal_scada`) |

---

## 3. Phase-1 Physics Pool Specification

### 3.1 Locked Engine Contract & Pre-Flight B4 Reference
- Half-cell endpoint control volumes ($M_0 = 26{,}777.152\text{ t}$ nominal, `0.0000%` geometric volume error).
- `capacitance_policy = "inlet"` locked and cross-checked pre-flight against [`data/scada_transient_317h.csv`](../data/scada_transient_317h.csv) ($k_c^{\text{engine}} = 0.921482$, $\varepsilon_{\text{drift}} = 1.605457\text{ kg/s}$, mean station RMSE `0.1023 bar`).
- Content-addressed `assets_lock/` pins SHA-256 digests of `gerg2008_pvt_50x50_<sha8>.npz`, `temperature_shape_model_<sha8>.pkl`, `elevation_profile_<sha8>.csv`, and `engine_vv_report_<sha8>.json`.

### 3.2 7-D Scrambled Sobol-2$^m$ Hypercube $\Omega$ & Strata
- **Dimensions:** $\alpha_\varepsilon \in [0.60, 1.60]$, $k_c \in [0.80, 1.15]$, $\varepsilon_{\text{drift}} \in [-1.50, +3.00]\text{ kg/s}$, $P_{\text{anchor}} \in [48.0, 72.0]\text{ bar}$ (pinned at pipeline inlet node 0), $\dot{m}_{\text{ss}} \in [45.0, \min(135.0, \dot{m}_{\max})]\text{ kg/s}$ (subject to $P_{39}^{\text{steady}}(0) \ge 38.0\text{ bar}$), $\Delta T_{\text{season}} \in [-8.0, +8.0]\text{ K}$, $\alpha_{T,\text{diurnal}} \in [0.70, 1.30]$.
- **Event Families (6 balanced):** `compressor_trip_recovery`, `diurnal_demand_swing`, `maintenance_intervention`, `packing_unpacking`, `ramp_transition`, `step_change`.
- **Steady-Prefix Anchor Mandate:** `is_steady_prefix = True` for $\ge 35\%$ of every split (`train` 70%, `val` 15%, `test` 15%), guaranteeing exact numerical stillness ($\max|dP/dt| = \max|dF/dt| = \max|dT/dt| = 0.0$) on $t \in [0, 48\text{ h}]$.
- **OOD Packs (3):** `ood_v4_0_amplitude`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot`.
- **Deterministic Stiff Solver Routing (`ode_method="auto"`):** Routes `ood_v4_0_corner_mhe`, $\dot{m}_{\text{ss}} < 78\text{ kg/s}$, and $\dot{m}_{\text{ss}}\alpha_\varepsilon < 95\text{ kg/s}$ to L-stable `Radau`, all others to sparse-Jacobian `BDF` (`rtol=1e-6, atol=1e-8`).
- **Storage Format (`sml-pool-traj-v4`):** `float64` PyArrow Parquet, Zstd + `BYTE_STREAM_SPLIT`, `row_group_size = 961` (exact 1 scenario per row group for O(1) random access).

---

## 4. Phase-2 Disposable ML Projection Specification

- **Telescoping Coarsening:** Exact 4-step averaging from `900 s` to `3600 s` (`1 h`) cadence.
- **Window Geometry:** Causal lookback $L_H = 13$ knots ($[-12\text{ h}, 0\text{ h}]$), forecast horizon $L_F = 168$ knots ($[+1\text{ h}, +168\text{ h}]$), `stride_train = 6 h`, `stride_eval = 12 h`.
- **38-Mode Analytical DST-I Basis (`data_generation/modal.py`):** Full-rank interior modes `mode_psi_00..37` (zero-padded FIX-06 column names) representing deviations from the linear endpoint pressure chord $P_{\text{chord}, i}(t) = (1 - s_i)P_0(t) + s_i P_{39}(t)$.
- **Trajectory-First Virtual SCADA (`data_generation/observation.py`):**
  1. Applies systematic inlet meter drift (`apply_inlet_drift`, `u_fut_meter_frame`) to observed inlet mass flow.
  2. Injects additive white Gaussian sensor noise ($\sigma_P=0.03\text{ bar}$, $\sigma_m=0.25\text{ kg/s}$, $\sigma_T=0.08\text{ K}$) strictly onto historical `X_hist` (zero noise on scheduled `U_fut`).
  3. Applies hysteretic outlet temperature deadband (`enable_outlet_T_deadband`, `outlet_T_deadband_K = 0.43 K`) via `apply_outlet_temperature_deadband` in trajectory-first order so overlapping windows remain observation-consistent.
- **Train-Only Welford Normalization:** Exact `84/84` channel bijection accumulated exclusively on `source_split = "train"`, asserting global min std $> 10^{-6}$.

---

## 5. Twelve Hard `ISO/IEC 5259-2:2024` QA Gates (`data_generation/qa_audit.py`)

`python -m data_generation audit` exits `0` on `12/12` pass and `2` on any gate failure:

1. **`QM-A0-LINEAGE` (Traceability):** Verifies all `4` `assets_lock/` SHA-256 hashes and (under `--production`) clean git status.
2. **`QM-A1-OVERALL-ACC` (Completeness):** Overall acceptance $\ge 92\%$, min `5×5` $(\alpha_\varepsilon, P_{\text{anchor}})$ quintile cell $\ge 80\%$, complete rejection ledger schema.
3. **`QM-B1-STATE-BOUNDS` (Accuracy):** All nodal pressures $\in [10, 100]\text{ bar}$, flows $\in [-100, 200]\text{ kg/s}$, $|dP/dt| \le 0.05\text{ bar/s}$, $|dF/dt| \le 2.0\text{ kg/s}^2$, `0` NaN/Inf.
4. **`QM-B2-MASS-CLOSURE` (Consistency):** Dual GL-16 integral closure: $\max\varepsilon_{\text{baro}} < 5\times 10^{-4}$ and $\max\varepsilon_{\text{breath}} < 2.5\times 10^{-2}$.
5. **`QM-B3-ANTI-DEGEN-ODD` (Representativeness):** Post-prefix flow excursion $\ge 1.0\text{ kg/s}$, exact steady-prefix stillness, and nominal field operating targets inside training `[q05, q95]` ODD interior.
6. **`QM-B4-MHE-IDENTIFIABILITY` (Identifiability):** Window excitation balance ($\ge 10\%$ steady $a(\tau)\le 10^{-12}$, $\ge 50\%$ active $a(\tau)\ge 10^{-9}$) + 16-scenario central-FD MHE sensitivity check ($\max|\partial P/\partial k_c|_\infty < 10^{-5}\text{ bar}$ on steady prefix, $\min\|\partial P/\partial\alpha_\varepsilon\|_2 > 0.50\text{ bar}$, pooled active Gramian $\kappa_2(\tilde{J}^\mathsf{T}\tilde{J}) \le 500$).
7. **`QM-C1-CAUSALITY` (Credibility):** Pairwise disjoint `scenario_id`/`seed_hex` across all 6 splits, strict $t_{\text{hist}} \le t_0 < t_{\text{fut}}$, `P_0_ends` consistency = `0.0`, synthetic future perturbation proof (`max_abs_diff_X_hist == 0.0`).
8. **`QM-C2-OBSERVABILITY` (Compliance):** Model input allowlist strictly `['X_hist', 'P_0_ends', 'U_fut']` + negative `ObservabilityLeakageError` guard on latent states.
9. **`QM-C3-NORMALIZATION` (Consistency):** Exact `84/84` channel bijection, `source_split == "train"`, global min std $> 10^{-6}$.
10. **`QM-C4-BASELINES` (Accuracy):** Strictly causal `persistence`, `damped_linear_extrap`, and `causal_steady_weymouth` scorecards finite across all 5 eval splits and 3 window classes.
11. **`QM-D1-STEADY-AUTOGRAD` (Consistency):** Differentiable `TorchPVTTable` `m0_eos` rel err $< 10^{-4}$ and structural autograd $\|\partial P_{\text{steady}}/\partial k_c\|_\infty \le 10^{-12}$.
12. **`QM-D2-DATALOADER` (Efficiency):** 4-worker PyTorch `DataLoader` sustained throughput $\ge 2{,}000\text{ win/s}$ (target $\ge 3{,}000\text{ win/s}$).

---

## 6. Verification & Acceptance Tests

- Automated unit & integration tests: `tests/data_generation/` (`47` tests covering T-01..T-14).
- Companion guide: [`docs/data_generation_guide.md`](../docs/data_generation_guide.md).
- Full verified metrics: [`docs/dg_v4_1_benchmarks_and_logs.md`](../docs/dg_v4_1_benchmarks_and_logs.md) and [`docs/prod_8k_generation_report.md`](../docs/prod_8k_generation_report.md).

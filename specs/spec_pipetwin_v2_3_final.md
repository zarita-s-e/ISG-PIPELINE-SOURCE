---
id: SPEC-PIPETWIN-V2.3-FINAL
title: "SPEC-PIPETWIN-V2.3-FINAL: Analytical Barotropic Mass-Skip, Final Kaggle Notebooks & Extensive Multi-Architecture Benchmark Suite"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/training
  - pipetwin/calibration
  - pipetwin/fdi
  - pipetwin/benchmark
aliases:
  - "SPEC-PIPETWIN-V2.3-FINAL"
  - "PipeTwin v2.3 Final Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "kaggle/lib/pipetwin_train/benchmark_viz.py"
  - "scripts/run_final_benchmark_suite.py"
  - "tests/kaggle/test_v2_3_mass_skip_and_final_bench.py"
---

# PipeTwin-450 Specification: `v2.3` Analytical Barotropic Mass-Skip, Final Kaggle Notebooks & Extensive Multi-Architecture Benchmark Suite

* **Document ID:** `SPEC-PIPETWIN-V2.3-FINAL` *(supersedes `SPEC-SURROGATE-CALIB-V2.2` and locks the unified `pipetwin_train v2.4.0` contract for Wave 2 & manuscript publication)*
* **Upstream Dependencies:** `RPT-SURROGATE-CALIB-V2.2`, `SPEC-CAL-BENCH-V1.0`, `SPEC-KAGGLE-DDP-V2.1`, `SPEC-DG-V4.1` (`pool-v4.1-prod-8k`), `SPEC-REL-V4.1` (anonymized `PipeTwin-450` / `Inlet`--`Outlet` lexicon)
* **Target Library Release:** `pipetwin_train v2.4.0` (`kaggle/lib/pipetwin_train/`)
* **Target Deliverables:**
  * Unified `v2.4.0` library (`models.py`, `physics.py`, `mhe_eval.py`, `calibration_bench/`, `benchmark_viz.py`)
  * Final Kaggle notebook fleet (`train_pi_gru`, `hpo_*` & `train_*` for `pi_lstm`, `fno_film`, `transformer`, `bench_calibration_pi_gru`, and `bench_final_multi_arch`)
  * Extensive benchmark data bundle (`master_leaderboard.csv`, `master_scorecard.json`, `master_predictions.parquet`, `latex_tables/`, `figures_300dpi/`, `structured_logs/`)
  * Verification suite: `tests/kaggle/test_v2_3_mass_skip_and_final_bench.py` (`R-07`--`R-12`)
* **Status:** Execution-Ready Final Progression Specification

---

## 1. Strategic Objective

`RPT-SURROGATE-CALIB-V2.2` proved that `PI-GRU v2.2` reached the $0.030\text{ bar}$ Virtual SCADA noise floor on `test` (`0.0326 bar` overall, `0.0288 bar` `steady_state`, `56.6 t` linepack) and accelerated online calibration by `351x--424x` (`3.14 ms` `M6_huber`), while isolating the final remaining bottleneck: a **recurrent leaky-integrator ceiling ($\tau_{\text{eff}} \approx 24\text{ h}$)** that saturates DC flowmeter-drift sensitivity ($\eta_{\text{drift}} = 0.5032$) on operationally balanced trajectories.

This specification locks the final progression in three stages:
1. **Stage 1 (`pipetwin_train v2.4.0`):** Embed an exact analytical cumulative barotropic mass-balance skip across all four surrogate architectures (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`), upgrade `M6_huber` to an Iterated Huber-UKF (`M6_iukf`), and upgrade `TwoLayerCUSUM` to dual-timescale AR(1) + slow EWMA detection.
2. **Stage 2 (Final Kaggle Notebook Fleet):** Verify `PATH_1` on `PI-GRU v2.3` (`~1.8 h` total), then execute Wave 2 HPO + Stage-B training across `PI-LSTM`, `FNO-FiLM`, and `PipelineTransformer` under the identical `v2.4.0` contract.
3. **Stage 3 (Extensive Benchmarking, Logs, Visualizations & Data Export):** Run a unified cross-architecture evaluation & publication-artifact kernel (`pipetwin-v4-1-bench-final-multi-arch`) that aggregates all 4 models, 5 splits, 3 operational regimes, online calibration trajectories, FDI curves, hardware latency/VRAM profiles, structured JSONL logs, 300-DPI figures, and LaTeX tables.

---

## 2. Workstream 1: `pipetwin_train v2.4.0` Core Upgrades

### 2.1 Upgrade 1 --- Exact Analytical Cumulative Barotropic Mass-Balance Skip (`models.py`)
Applied uniformly inside `BasePipelineSurrogate` so `PIGRU`, `PILSTM`, `FNOFiLM`, and `PipelineTransformer` inherit exact long-horizon mass conservation by construction:

1. **Exact `float32` Cumulative Mass Integral (Strictly Outside AMP Autocast):**
   Using de-biased physical inlet flow $\dot{m}_{\text{in,corr}}(\tau) = \dot{m}_{\text{in,obs}}(\tau) - \varepsilon_{\text{drift}}$ and outlet flow $\dot{m}_{\text{out}}(\tau)$ over $\tau \in \{1, \dots, W\}$ ($\Delta t = 3600\text{ s}$):
   $$\Delta M_{\text{cum}}(\tau) = \sum_{s=1}^{\tau} \Big(\dot{m}_{\text{in,corr}}(s) - \dot{m}_{\text{out}}(s)\Big)\,\Delta t$$
2. **Real-Gas Barotropic Compressibility from `TorchPVTTable`:**
   Evaluate local compressibility $\overline{\partial \rho / \partial P}(\tau)$ via central finite difference ($\delta_P = 0.25\text{ bar}$) on the frozen `TorchPVTTable` at $(P_{0,\text{mean}}, T_{\text{mean}}(\tau))$ in `float32`, yielding the exact barotropic pressure anchor:
   $$\Delta P_{\text{baro}}(\tau) = \frac{\Delta M_{\text{cum}}(\tau)}{k_c\,V_0\,\overline{\partial \rho / \partial P}(\tau)}$$
   where $V_0 = 525{,}454\text{ m}^3$ is the nominal trunkline volume.
3. **Additive Output Skip & Anti-Cancellation Guard:**
   $$\hat{P}_{\text{ends}}(\tau) = P_{0,\text{ends}} + \Delta P_{\text{baro}}(\tau)\,\mathbf{1}_2 + \delta\hat{P}_{\text{net}}(\tau)$$
   * **Anti-Cancellation Rule:** Do **not** feed raw unbounded $\Delta M_{\text{cum}}(\tau)$ into the neural decoder (which allows the network to learn a negative compensating correlation on balanced data). Feed only the physically bounded pressure-level context $\operatorname{norm}(P_{0,\text{mean}} + \Delta P_{\text{baro}}(\tau))$ if needed for density-dependent friction.
   * **Truncated Rollout Parity:** Preserve `0.0` bit-exact prefix parity between $W = 48$ and $W = 168$ rollouts (`C-01`), and keep `return_delta=True` returning $\Delta P_{\text{baro}}(\tau)\mathbf{1}_2 + \delta\hat{P}_{\text{net}}(\tau)$ in `float32` so `P_0_ends` addition remains in `float64` inside finite-difference Jacobians.
   * **Target Gate (`D-2`):** $\eta_{\text{drift}} \in [0.92, 1.08]$ across both `48 h` and `168 h` horizons, while `L_grad` applied to full $\hat{P}_{\text{ends}}$ keeps calm-step $k_c$ leakage $< 0.05$.

### 2.2 Upgrade 2 --- Roughness FiLM Authority (`models.py`, `engine.py`)
* Raise training-only `hist_flow_drop_prob` from `0.30` to **`0.45`**.
* Add optional lightweight training-only differential-pressure jitter (`hist_dp_jitter_std = 0.05` relative scale on `X_hist` $P_{\text{in}} - P_{\text{out}}$ while leaving $P_{0,\text{ends}}$ untouched) to lift `D-2` $\eta_\alpha$ from `0.7946` to **$\ge 0.85$**.

### 2.3 Upgrade 3 --- Iterated Huber-UKF (`M6_iukf` in `calibrators.py` & `mhe_eval.py`)
* Extend `HuberUKFSigmaPointCalibrator` with `n_ukf_iters = 3` (re-centering sigma points around the updated posterior mean with Huber-inflated $R_{\text{eff}}$ and damping step check) plus `0.1 ms` analytical Haaland $\hat{\alpha}_\varepsilon$ warm-start on the first observation origin ($t_0 = 24\text{ h}$).
* **Target Performance:** Warm-start `p50` latency **`~6--10 ms`** on Tesla T4 ($5\times$ below the $50\text{ ms}$ cap), `100%` convergence, `test_cal_80` `alpha_mae <= 0.042`, `drift_mae <= 0.18 kg/s`, and `ood_corner_mhe` `alpha_mae <= 0.060`.
* Register `M6_iukf` as the default production calibrator in `mhe_eval.py` (`M5` Huber Recursive LM as secondary benchmark).

### 2.4 Upgrade 4 --- Dual-Timescale AR(1)-CUSUM & Settled-Origin Gates (`mhe_eval.py`, `runner.py`)
* **Fast Channel:** Keep AR(1)-prewhitened `TwoLayerCUSUM`, raising `h_cm = h_diff` from `6.0` to **`6.75`** (`FAR / 30 days <= 0.40`).
* **Slow Drift Channel:** Add a $24\text{ h}$ EWMA residual monitor ($\lambda_{\text{ewma}} = 0.08$, threshold calibrated at the $99.9\text{th}$ percentile of clean `val` windows) to restore `stuck_temperature` TPR from `83.8%` to **$\ge 98\%$** without increasing nominal FAR.
* **Settled-Origin Gates:** Add `rmse_settled_bar` and `deg_settled` ($t_0 \ge 60\text{ h}$, after the first complete $48\text{ h}$ calibration window) to `calibration_leaderboard.csv` and Phase C `PATH_1` evaluation alongside `rmse_cal_bar` ($t_0 \ge 24\text{ h}$).

---

## 3. Workstream 2: Final Kaggle Notebook Fleet & Execution Plan

All Kaggle notebooks mount `pipetwin-v4-1-prod8k-scada` and `pipetwin-train-lib` (`v2.4.0`), write deterministic artifacts to `/kaggle/working/runs/`, and emit structured telemetry heartbeats.

| Wave | Kaggle Notebook Slug | Accelerator | Purpose & Key Outputs | Est. Wall Time |
|---|---|---|---|---:|
| **Wave 1a** | `pipetwin-v4-1-train-pi-gru` | `GPU T4 x2` | Fresh `80`-epoch `PI-GRU v2.3` DDP Stage-B + 5-split + `M6_iukf` + Dual-CUSUM | `~1.25 h` |
| **Wave 1b** | `pipetwin-v4-1-bench-calibration-pi-gru` | `GPU T4` | Full $240$-scenario, $10$-method (`M0`--`M7`, `M6_huber`, `M6_iukf`) arena + `D-1`--`D-5` gate | `~0.65 h` |
| **Wave 2a** | `pipetwin-v4-1-hpo-pi-lstm`<br>`pipetwin-v4-1-hpo-fno-film`<br>`pipetwin-v4-1-hpo-transformer` | `GPU T4 x2` | `JournalStorage` dual-GPU Stage-A HPO ($12$ trials, Option A EOS + `v2.3` mass skip) | `~1.2 h`<br>`~0.9 h`<br>`~1.0 h` |
| **Wave 2b** | `pipetwin-v4-1-train-pi-lstm`<br>`pipetwin-v4-1-train-fno-film`<br>`pipetwin-v4-1-train-transformer` | `GPU T4 x2` | Full $100\%$-data `80`-epoch DDP Stage-B + 5-split + `M6_iukf` + Dual-CUSUM | `~1.4 h`<br>`~1.0 h`<br>`~1.1 h` |
| **Wave 3** | `pipetwin-v4-1-bench-final-multi-arch` *(NEW)* | `GPU T4` | Mounts all 4 Stage-B outputs; runs unified cross-arch benchmarking, hardware profiling, 300-DPI figures, LaTeX tables & master Parquet export | `~0.50 h` |

* **Total Remaining GPU Budget:** $\approx 9.0\text{ h}$ across all 9 kernels (well inside a single week's `30--60 h` Kaggle GPU quota).
* **Go-To-Wave-2 Gate (after Wave 1b):** Wave 2 launches automatically once `PI-GRU v2.3` clears:
  * `D-2`: $\eta_{\text{drift}} \in [0.90, 1.10]$, $\eta_\alpha \ge 0.85$, calm-step $k_c$ leakage $< 0.05$,
  * `D-3`: `test` overall RMSE $\le 0.045\text{ bar}$, `steady_state` RMSE $\le 0.045\text{ bar}$,
  * `D-5`: Nominal `FAR / 30 days <= 0.45`, all 3 fault TPRs $\ge 96\%$,
  * Phase B (`M6_iukf`): `test_cal_80` `rmse_settled_bar <= 0.055 bar`, `alpha_mae <= 0.045`, `drift_mae <= 0.20 kg/s`, `warm_p50 <= 15 ms` on T4.

---

## 4. Workstream 3: Extensive Benchmarking, Logs, Visualizations & Data Contract

Implemented in `kaggle/lib/pipetwin_train/benchmark_viz.py` and executed by `kaggle/kernels/bench_final_multi_arch/script.py` (with local CLI mirror `scripts/run_final_benchmark_suite.py`).

### 4.1 Extensive Benchmarking Matrix (6 Pillars)
1. **Pillar 1 --- Forward Physics Accuracy (4 Architectures $\times$ 5 Splits $\times$ 3 Regimes):** Overall/MAE/`p95`/`p99` pressure RMSE ($\text{bar}$), 38-mode interior axial profile RMSE ($\text{bar}$), EOS linepack RMSE ($\text{t}$ and $\%$), mass-continuity residual, and exact `% improvement` vs. `persistence`, `damped_linear_extrap`, and `causal_steady_weymouth`.
2. **Pillar 2 --- Horizon Lead-Time & Spatial Error Profiles:** Per-hour $\text{RMSE}(\tau)$ for $\tau \in \{1, 6, 12, 24, 48, 72, 120, 168\}\text{ h}$ and per-node axial error across all $40$ pipeline nodes ($0 \to 450.085\text{ km}$).
3. **Pillar 3 --- Physics Conditioning & Identifiability (`D-1`--`D-4`):** Side-by-side $\eta_\alpha$, $\eta_{\text{drift}}$ (at `48 h` and `168 h`), calm-step $k_c$ leakage, $J_{\text{mhe}}/J_{\text{true}}$, and CRLB efficiency ratios (`MAE / CRLB`) across all 4 architectures.
4. **Pillar 4 --- Online Calibration Arena & Settling Dynamics:** Head-to-head comparison of `M0` (`L-BFGS`), `M5` (`Huber-LM`), `M6_huber`, and `M6_iukf` across all 4 architectures on `test_cal_80`, `ood_v4_0_corner_mhe`, and `ood_v4_0_functional_zeroshot`, including origin-by-origin settling curves ($t_0 = 12, 24, 36, 48, 60, 72\text{ h}$).
5. **Pillar 5 --- Fault Detection & Isolation (FDI):** Nominal `FAR / 30 days`, clean freeze rate, fault TPR, median/`p90` detection delay ($\text{h}$), and frozen vs. unfrozen parameter-protection factor across `step_meter_bias`, `stuck_pressure`, and `stuck_temperature`.
6. **Pillar 6 --- Computational & Deployment Footprint:** Parameter count, checkpoint size ($\text{MiB}$), peak GPU VRAM ($\text{MiB}$), single-scenario `168 h` inference latency (`p50`/`p95`, $\text{ms}$), and `M6_iukf` online calibration latency (`p50`/`p95`, $\text{ms}$) on Tesla T4.

### 4.2 Structured Logging Contract (`structured_logs/`)
Every Kaggle kernel writes machine-parseable logs alongside stdout:
* `events.jsonl`: Line-delimited JSON records (`timestamp_utc`, `kernel`, `arch`, `stage`, `epoch`/`origin`, `metrics`, `gpu_mem_mb`, `wall_s`).
* `run_manifest.json`: Git commit SHA, `pipetwin_train.__version__`, dataset SHA-256 digests, PyTorch/CUDA/GPU specs, and exact hyperparameter dictionary.
* `sha256_manifest.txt`: Cryptographic digest of every exported artifact for strict manuscript reproducibility.

### 4.3 Publication-Grade Visualization Suite (`figures_300dpi/`, PNG + PDF)
Generated automatically with unified typography, colorblind-safe Okabe--Ito palette, and anonymized `PipeTwin-450` / `Inlet`--`Outlet` labels:
* **`fig01_training_convergence.pdf/.png`:** $2 \times 2$ panel of Stage-B `J_HPO`, `val_rmse`, `linepack_t`, and physics loss shares across all 4 architectures.
* **`fig02_five_split_radar_and_bars.pdf/.png`:** Grouped bar comparison of all 4 surrogates vs. causal baselines across all 5 splits and 3 regimes.
* **`fig03_horizon_and_axial_error.pdf/.png`:** Lead-time error $\text{RMSE}(\tau)$ ($1\dots 168\text{ h}$) and $450\text{ km}$ axial pressure-profile reconstruction error on representative heavy-transient and steady-state windows.
* **`fig04_ablation_v2_1_to_v2_3.pdf/.png`:** Controlled `PI-GRU` ablation (`v2.1` $\to$ `v2.2` $\to$ `v2.3`) showing `steady_state` collapse, leaky-integrator elimination ($\partial\bar{P}/\partial\varepsilon_{\text{drift}}$ vs. exact barotropic physics across $1\dots 168\text{ h}$), and `351x` latency speedup.
* **`fig05_mhe_settling_and_crlb.pdf/.png`:** Origin-by-origin ($t_0 = 12\dots 72\text{ h}$) parameter recovery ($\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}}$) vs. `D-4` CRLB floor and Pareto frontier (`RMSE_settled` vs. `warm_p50 ms`).
* **`fig06_cusum_fdi_isolation.pdf/.png`:** Dual-timescale AR(1)-CUSUM + EWMA alarm trajectories and frozen vs. unfrozen parameter-drift isolation across all 3 injected faults.

### 4.4 Standardized Data & LaTeX Export Bundle (`runs/final_benchmark/`)
* `master_leaderboard.csv` & `master_scorecard.json`: Complete 6-pillar quantitative tables across all 4 architectures.
* `master_predictions.parquet` (`sml-predictions-eval-v4.1`, Zstd): Unified held-out & calibrated predictions directly loadable by `eda_studio/` Tab 5 (Causal Baseline Arena).
* `latex_tables/`: Ready-to-`\input{}` `booktabs` `.tex` tables (`tab_forward_5split.tex`, `tab_ablation_v2_1_v2_3.tex`, `tab_calibration_arena.tex`, `tab_fdi_cusum.tex`, `tab_compute_footprint.tex`).

---

## 5. Pre-Push Verification Matrix (`tests/kaggle/test_v2_3_mass_skip_and_final_bench.py`)

All six automated checks MUST pass locally (`pytest tests/kaggle/ -v`, `30/30` tests) before publishing `pipetwin-train-lib v2.4.0`:

| Test ID | Target Test | Verification Criterion |
|---|---|---|
| **R-07** | `test_barotropic_mass_skip_exact_eta_drift_and_parity` | Verifies across all 4 architectures (`PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`) that $\eta_{\text{drift}} \in [0.92, 1.08]$ at both `48 h` and `168 h`, `48`-step truncated rollout matches `168`-step prefix to `< 1e-6`, and `TorchPVTTable` compressibility runs strictly in `float32` under `FP16` autocast. |
| **R-08** | `test_hist_dp_jitter_and_dropout_train_only` | Asserts `hist_flow_drop_prob = 0.45` and `hist_dp_jitter_std = 0.05` are active in `.train()` and strictly no-op in `.eval()` (`0.0` diff). |
| **R-09** | `test_m6_iukf_convergence_and_latency` | Runs `M6_iukf` (`3` iterations + Haaland warm start) on synthetic corner windows; asserts strictly lower `alpha_mae` than 1-pass `M6_huber`, `100%` convergence, and `< 150 ms` CPU latency. |
| **R-10** | `test_dual_timescale_cusum_low_far_and_temp_tpr` | Runs AR(1)-CUSUM (`h = 6.75`) + `24 h` EWMA on synthetic AR(1) ($\rho_1 = 0.90$) clean data + slow `0.01 bar/h` temperature drift; asserts `FAR / 30 days <= 0.40` and `TPR >= 98%`. |
| **R-11** | `test_final_multi_arch_viz_and_latex_export_smoke` | Runs `benchmark_viz.py` on mock 4-arch artifacts; verifies all 6 `fig01`--`fig06` files (`.png` + `.pdf`), all 5 `latex_tables/*.tex` files, `events.jsonl`, and `sha256_manifest.txt` are written cleanly. |
| **R-12** | `scripts/verify_release.py --strict` | Passes Gate R-1 (`0` anonymization leaks) and Gate R-3 (`0` broken Markdown links, clean repo hygiene). |

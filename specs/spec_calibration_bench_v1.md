---
id: SPEC-CAL-BENCH-V1.0
title: "SPEC-CAL-BENCH-V1.0: Online Calibration Methodology Testing, Forensic Diagnostics & Project Direction Gate"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/calibration
  - pipetwin/benchmark
aliases:
  - "SPEC-CAL-BENCH-V1.0"
  - "Calibration Benchmark Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "kaggle/lib/pipetwin_train/calibration_bench/calibrators.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/runner.py"
  - "scripts/run_calibration_bench.py"
  - "tests/kaggle/test_calibration_bench.py"
---

# PipeTwin-450 Specification: Online Calibration Methodology Testing, Forensic Diagnostics & Project Direction Gate (v1.0)

* **Document ID:** `SPEC-CAL-BENCH-V1.0`
* **Upstream Verified Artifacts:**
  * Sealed `8k` Dataset (`SPEC-DG-V4.1`): `pipetwin-v4-1-prod8k-scada` (`test`, `ood_v4_0_amplitude`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot`, `normalization.json`, `modal_basis.npz`, `gerg2008_pvt_50x50_*.npz`)
  * Frozen Stage-B Surrogate (`SPEC-KAGGLE-DDP-V2.1`): `PI-GRU` (`192 x 2`, Option A `relative_m0` EOS) `checkpoint_best.pt`, `predictions_eval.parquet`, and `eval_scorecard.json`
* **Trigger Finding:** Stage-B `PI-GRU` achieved strong forward accuracy (`test = 0.1540 bar`, `heavy_transient = 0.0581 bar`, `lp = 80.3 t`), but initial `L-BFGS` online MHE underperformed on accuracy and latency (`ood_v4_0_corner_mhe = 0.9689 bar`, `ood_v4_0_functional_zeroshot = 0.3845 bar`, `alpha_mae = 0.114--0.145`, `drift_mae = 0.635--0.829 kg/s`, `warm = 1.14--1.47 s`), while `steady_state` windows accounted for $89.2\%$ of total `test` MSE.
* **Target Deliverables:**
  * Modular benchmark harness: `kaggle/lib/pipetwin_train/calibration_bench/`
  * Zero-retraining Kaggle/local runner: `kaggle/kernels/bench_calibration_pi_gru/` & `scripts/run_calibration_bench.py`
  * Decision artifacts: `diagnostics_phase_a.json`, `calibration_leaderboard.csv`, `calibration_decision_report.json`, `calibration_predictions.parquet`
* **Status:** Execution-Ready Testing & Decision-Gate Specification

---

## 1. Strategic Mandate: Diagnose Before Retraining or Scaling Wave 2

Launching Wave 2 (`PI-LSTM`, `FNO-FiLM`, `Transformer`) before understanding why online calibration lags forward accuracy risks wasting $12+$ GPU hours training all four models under a flawed MHE solver or a subtle surrogate bias. This testing phase operates strictly on **frozen `PI-GRU` weights (`0` retraining GPU hours)** and executes in two sequential stages:

1. **Phase A --- Forensic Error Attribution (5 Quantitative Tests, `D-1` to `D-5`):** Decomposes the MHE gap into four mutually exclusive root causes: (i) optimizer stalling / bound-clamping corruption, (ii) surrogate `steady_state` bias (`L_grad` horizon masking), (iii) `X_hist` shortcutting attenuating FiLM parameter Jacobians $\partial \hat{Y} / \partial \theta$, and (iv) fundamental Cram\'er--Rao physical observability limits under diurnal thermal breathing.
2. **Phase B --- Online Calibration Methodology Arena (`M0` through `M7`):** Benchmarks eight distinct online estimation algorithms---covering reparameterized `L-BFGS`, batched Levenberg--Marquardt (Gauss--Newton), recursive Fisher Information arrival costs, multi-horizon windows, robust Huber/IRLS weighting, derivative-free Unscented Kalman Filtering (UKF), and physics-warm-started hybrid calibration---across identical scenarios, priors, and hardware timers.
3. **Phase C --- Quantitative Project-Direction Gate:** Evaluates Phase A and Phase B outputs against hard numerical thresholds to select one exact engineering path (Proceed to Wave 2 with upgraded calibrator, patch `physics.py` `L_grad` mask, address `X_hist` shortcutting, or document the physical CRLB).

---

## 2. Frozen Artifact & Evaluation Split Contract

### 2.1 Immutable Inputs (Zero Retraining)
Every test in Phase A and Phase B loads strictly:
* `checkpoint_best.pt` (`PI-GRU` `192 x 2`, verified `eval()` mode, frozen parameters $\phi^*$),
* `normalization.json` ($84$ keys, `source_split == "train"`), `modal_basis.npz` ($38 \times 38$ DST-I), and `gerg2008_pvt_50x50_*.npz` (assert `TorchPVTTable` `m0_eos` parity $< 10^{-4}$ at startup),
* Existing `predictions_eval.parquet` ($17{,}136$ rows) for immediate Phase A residual forensics,
* Held-out Parquet shards across **three mandatory calibration benchmark suites**:

| Benchmark Suite | Scenario Count | Purpose in Testing Phase |
|---|---:|---|
| **`test_cal_80`** *(NEW --- deterministic stratified sample of `test`)* | $80$ | **Missing baseline:** isolates pure in-distribution calibration accuracy without OOD extrapolation bias (stratified evenly across `steady_state`, `mild_transient`, and `heavy_transient` trajectories and across the $(\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}})$ hypercube). |
| **`ood_v4_0_corner_mhe`** *(full split)* | $80$ | Extreme parameter-corner stress test ($25.6\%$ heavy transient); benchmarks robustness against large initial prior offsets and forward extrapolation error. |
| **`ood_v4_0_functional_zeroshot`** *(full split)* | $80$ | Unseen forcing shapes under mostly calm/mild operation ($66.7\%$ steady, $32.1\%$ mild, $1.25\%$ heavy); tests excitation gating, $k_c$ observability on mild transients, and drift separation under diurnal breathing. |

* **Fast Development Subset (`--smoke`):** Supports running the first $10$ scenarios per suite locally on CPU or Kaggle T4 in $< 90\text{ s}$ for rapid iteration before launching the full $240$-scenario benchmark ($\approx 12\text{--}20\text{ min}$ on `1x Tesla T4`).

---

## 3. Phase A: Forensic Attribution Diagnostics (`D-1` through `D-5`)

All five diagnostics execute automatically before Phase B and write structured results to `diagnostics_phase_a.json`.

### `D-1`: Objective Landscape & Optimizer Optimality Gap
On $30$ sampled scenarios ($10$ each from `test_cal_80`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot`), evaluate the exact MHE objective $J(\theta)$ at three points using the existing `M0` (`L-BFGS`) formulation:
1. $J_{\text{init}} = J(\theta_{\text{prior}})$ (uncalibrated nominal prior),
2. $J_{\text{mhe}} = J(\hat{\theta}_{\text{M0}})$ (returned by current `L-BFGS`),
3. $J_{\text{true}} = J(\theta^*)$ (evaluated at ground-truth physical parameters).

Also log per-origin `lbfgs_n_iter`, `lbfgs_n_feval`, fraction of calls hitting `max_iter = 20`, and fraction of iterates clipped at box bounds.
* **Diagnostic Attribution Rule:**
  * If $J_{\text{mhe}} > 1.05\,J_{\text{true}}$ or `hit_max_iter_frac > 0.50` $\implies$ **Optimizer Failure** (solver is stalling before reaching the surrogate's own optimum).
  * If $J_{\text{mhe}} \le J_{\text{true}}$ while $\|\hat{\theta}_{\text{M0}} - \theta^*\|$ remains large $\implies$ **Surrogate Minimum Shift** (forward model bias or `X_hist` shortcutting has moved the objective minimum away from true physics).

### `D-2`: FiLM Sensitivity & `X_hist` Shortcutting Audit
On $64$ stratified `test` windows (split $50/50$ between `steady_state` and `heavy_transient`), hold `X_hist` fixed to observed SCADA history and perturb FiLM parameters $\theta = (\alpha_\varepsilon, k_c, \varepsilon_{\text{drift}})$ via central finite differences ($\delta_{\alpha} = 0.05$, $\delta_{k_c} = 0.05$, $\delta_{\text{drift}} = 0.5\text{ kg/s}$):
1. Compute the frozen surrogate's empirical Jacobian norms:
   $$S_{\alpha}^{\text{surr}} = \left\|\frac{\partial \Delta \hat{P}_{1:48}}{\partial \alpha_\varepsilon}\right\|_{\text{RMS}}, \qquad S_{\text{drift}}^{\text{surr}} = \left\|\frac{\partial \bar{\hat{P}}_{1:48}}{\partial \varepsilon_{\text{drift}}}\right\|_{\text{RMS}}, \qquad S_{k_c,\text{dyn}}^{\text{surr}} = \left\|\frac{\partial \hat{P}_{1:48}}{\partial k_c}\right\|_{\text{RMS,heavy}}$$
2. Compare against analytical / finite-volume reference sensitivities $S_p^{\text{phys}}$ (Darcy--Weisbach $\Delta P \propto \alpha_\varepsilon \dot{m}^2$, barotropic inventory ramp $\Delta \bar{P}(\tau) \approx \frac{\varepsilon_{\text{drift}}\,\tau}{V_{\text{eff}}\,(\partial \rho/\partial P)_T}$, and `steady_state` leakage ratio $S_{k_c,\text{steady}}^{\text{surr}} / S_{k_c,\text{dyn}}^{\text{surr}}$) to compute the **Sensitivity Attenuation Ratio**:
   $$\eta_p = \frac{S_p^{\text{surr}}}{S_p^{\text{phys}}}, \qquad p \in \{\alpha_\varepsilon, \varepsilon_{\text{drift}}\}$$
3. **Boundary Continuity Check at $t = 0$:** Verify whether `mhe_eval.py` applies $-\hat{\varepsilon}_{\text{drift}}$ consistently to **both** `X_hist` (`m_in_obs`) and `U_fut` (`m_in_sched_fut`), or only to `U_fut` (creating an artificial step shock at $t = 0$).
* **Pass Criterion:** $\eta_\alpha \ge 0.75$, $\eta_{\text{drift}} \ge 0.75$, steady-to-dynamic $k_c$ leakage $< 0.05$, and consistent $t = 0$ drift application.

### `D-3`: `steady_state` Error-Tail Forensics ($89.2\%$ of `test` MSE)
Operate directly on `predictions_eval.parquet` (`test` and `ood_v4_0_corner_mhe`) joined with scenario metadata:
1. Isolate the top $5\%$ worst `steady_state` windows by pressure RMSE and compute error stratification across:
   * Off-nominal capacitance $|k_c - 1.0|$ vs. future transient amplitude $A_{\text{fut}} = \max_{\tau \in [1, 168]} |\dot{m}_{\text{in}}(\tau) - \dot{m}_{\text{in}}(0)|$ (directly tests whether `L_grad` in `physics.py` penalized $\partial \hat{P}_{1:168}/\partial k_c$ across *future transients* that followed a calm lookback),
   * Mean throughput $\bar{\dot{m}}$ (low-flow vs. high-flow corner sensitivity),
   * Forecast lead-time error curve $\text{RMSE}(\tau)$ for $\tau \in [1, 168]\text{ h}$ (separates $t = 0$ initialization shock from late-horizon drift).
2. Inspect `physics.py` `L_grad` implementation programmatically (recording whether `L_grad` masks across all $168$ future steps or only truly steady future steps).

### `D-4`: Cram\'er--Rao Lower Bound (CRLB) & Multi-Day Observability Floor
Using the surrogate's $96 \times 3$ Jacobian $J_t$ (over `48 h` $\bar{P}$ and $\Delta P$ channels) and empirical residual covariance $\Sigma_{\text{res}}$ (combining $0.03\text{ bar}$ pressure noise, surrogate residual floor, and diurnal thermal breathing variance), compute the Fisher Information Matrix and theoretical lower bound on parameter estimation error:
$$F_t = J_t^\top \Sigma_{\text{res}}^{-1} J_t, \qquad \text{CRLB}_p(W) = \sqrt{\left[\left(\sum_{k \in W} F_k\right)^{-1}\right]_{pp}}$$
Evaluate $\text{CRLB}_p$ for single-window $W = 48\text{ h}$ versus accumulated multi-day windows $W \in \{96\text{ h}, 144\text{ h}, 168\text{ h}\}$ across `test_cal_80`, `ood_v4_0_corner_mhe`, and `ood_v4_0_functional_zeroshot`. This establishes the physical speed limit so no calibration method is penalized for an unobservable regime.

### `D-5`: Nominal CUSUM False-Alarm Rate (FAR) & Fault-Detection Audit
Run the existing two-channel CUSUM + MHE-freeze detector on all $80$ clean nominal `test_cal_80` scenarios (zero injected faults) alongside the three fault-injection benchmarks (`step_meter_bias`, `stuck_pressure`, `stuck_temperature`), reporting:
* Nominal False Alarm Rate (`FAR` per $30$ operating days and fraction of clean scenarios falsely frozen),
* Detection delay ($\text{h}$, median and $p_{90}$) and True Positive Rate (`TPR`) per fault type.

---

## 4. Phase B: Online Calibration Methodology Arena (`M0`--`M7`)

### 4.1 Unified Calibrator Interface (`BaseOnlineCalibrator`)
Every candidate methodology subclasses a single strict interface so wall-clock timings, rolling-origin schedules, and forecast evaluations are 100% comparable:

~~~python
class BaseOnlineCalibrator(ABC):
    name: str
    def reset(self, theta_prior: np.ndarray, cov_prior: np.ndarray) -> None: ...
    def update(
        self,
        X_hist: torch.Tensor,      # (1, 13, 6) physical/normalized lookback
        P_0_ends: torch.Tensor,    # (1, 2) physical bar at window start
        U_win: torch.Tensor,       # (1, W, 4) boundary forcing over calibration window W
        P_obs_win: torch.Tensor,   # (1, W, 2) observed [P_in, P_out] over window W
        a_tau: float,              # lookback excitation energy (bar^2/s^2)
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        # Returns: theta_hat (3,), theta_cov (3, 3), cost_init, cost_final,
        # n_iter, n_feval, wall_ms, converged (bool)
        ...
~~~

All methods evaluate the frozen `PI-GRU` strictly in `torch.float32` (no FP16 rounding inside optimization) and roll out the calibrated `168 h` forecast using the identical `predict_calibrated_horizon(model, theta_hat)` function.

### 4.2 Benchmarked Calibration Methodologies (8 Candidates)

| ID | Methodology Name | Optimizer / Estimator Core | Horizon $W$ & Rollout | Arrival Cost / Prior Memory | Target Bottleneck Addressed |
|---|---|---|---|---|---|
| **`M0`** | `lbfgs_baseline` | Current PyTorch `L-BFGS` (`max_iter=20`, box clamp) | $48\text{ h}$ (unrolls full $168\text{ h}$) | Static diagonal + $a(\tau)$ step gate | Exact reproduction anchor for Version 6 baseline |
| **`M1`** | `lbfgs_unconstrained_48h` | PyTorch `L-BFGS` over unconstrained logit variables $\theta = \theta_{\min} + (\theta_{\max}-\theta_{\min})\sigma(z)$ | $48\text{ h}$ truncated rollout | Static diagonal + smooth sigmoid $a(\tau)$ gate | Tests if box-clamping curvature corruption & $168\text{ h}$ rollout caused `M0`'s stall |
| **`M2`** | `lm_batched_static` | **Batched Levenberg--Marquardt (Gauss--Newton):** 1 batched `torch.no_grad()` forward (`bs=4`, forward FD or `bs=7` central FD) builds exact $2W \times 3$ Jacobian $J$; closed-form $3 \times 3$ damped solve + projected bounds + 8-point batched Sobol cold start | $48\text{ h}$ truncated rollout | Static diagonal + smooth $a(\tau)$ gate | Eliminates `L-BFGS` line-search stalls & cuts latency from $\approx 1.4\text{ s} \to 25\text{--}60\text{ ms}$ |
| **`M3`** | `lm_fisher_recursive` *(Primary Contender)* | Identical batched Levenberg--Marquardt core (`M2`) | $48\text{ h}$ truncated rollout | **Recursive $3 \times 3$ Fisher Information Matrix:** $W_{p,t} = \gamma W_{p,t-1} + J_{t-1}^\top \Sigma^{-1} J_{t-1}$ ($\gamma \in \{0.85, 0.90, 0.95\}$) | Averages out diurnal thermal breathing over multi-day drift while automatically locking $k_c$ on zero-curvature steady holds and harvesting mild-transient curvature |
| **`M4`** | `lm_extended_window` | Batched Levenberg--Marquardt (`M2`/`M3`) | Sweep $W \in \{72\text{ h}, 96\text{ h}\}$ | Recursive Fisher ($\gamma = 0.90$) | Quantifies whether longer explicit MHE windows improve secular $\varepsilon_{\text{drift}}$ recovery beyond recursive arrival costs |
| **`M5`** | `lm_huber_robust` | **Huber / IRLS Robust Batched LM:** iteratively reweights $(\bar{P}, \Delta P)$ residuals with Huber threshold $\delta_{\text{cm}}, \delta_{\text{diff}} \in \{0.15, 0.25\}\text{ bar}$ | $48\text{ h}$ truncated rollout | Recursive Fisher Information (`M3`) | Prevents isolated `steady_state` surrogate spikes or deadband glitches from biasing $\hat{\theta}$ |
| **`M6`** | `ukf_sigma_point` | **Unscented Kalman Filter (UKF):** evaluates all $2P + 1 = 7$ sigma points in **one single `batch_size = 7` GPU forward pass** per update step (`~4--6 ms/update`) with additive process noise $Q$ and measurement covariance $R$ | $48\text{ h}$ (or $12\text{ h}$/$24\text{ h}$ mini-batch observation) | Full Gaussian posterior covariance $P_t \in \mathbb{R}^{3 \times 3}$ | Derivative-free recursive Bayesian alternative; tests resilience to non-smooth surrogate landscapes and ultra-low latency |
| **`M7`** | `hybrid_physics_warm_lm` | **Physics-Guided Warm Start + `M5`:** estimates initial $\hat{\alpha}_\varepsilon^{(0)}$ via analytical steady Weymouth ratio and $\hat{\varepsilon}_{\text{drift}}^{(0)}$ via `TorchPVTTable` EOS mass-balance residual before running $3\text{--}5$ steps of Robust Fisher LM | $48\text{ h}$ truncated rollout | Recursive Fisher Information (`M3`) | Eliminates corner local minima on `ood_v4_0_corner_mhe` and provides a physics-anchored fallback |

### 4.3 Batched Levenberg--Marquardt Mathematical Contract (`M2`--`M5`, `M7`)
At iteration $k$ of a rolling update, pack $4$ parameter candidates $[\theta_k,\; \theta_k + \delta_1 e_1,\; \theta_k + \delta_2 e_2,\; \theta_k + \delta_3 e_3]$ into a single tensor `(4, 3)` and execute **one** `torch.no_grad()` forward pass of `PI-GRU` truncated to $W$ decoder steps:
1. Form weighted residual vector $r(\theta_k) \in \mathbb{R}^{2W}$ combining common-mode $\bar{P} = \frac{1}{2}(P_{\text{in}} + P_{\text{out}})$ and differential $\Delta P = P_{\text{in}} - P_{\text{out}}$ channels:
   $$r_{\text{cm}}(\tau) = \frac{\hat{\bar{P}}(\tau;\theta_k) - \bar{P}_{\text{obs}}(\tau)}{\sigma_{\text{cm}}}, \qquad r_{\text{diff}}(\tau) = \frac{\Delta\hat{P}(\tau;\theta_k) - \Delta P_{\text{obs}}(\tau)}{\sigma_{\text{diff}}}$$
2. Compute finite-difference Jacobian columns $J_{:,j} = (r(\theta_k + \delta_j e_j) - r(\theta_k)) / \delta_j$ for $j \in \{1, 2, 3\}$.
3. Solve the $3 \times 3$ damped Gauss--Newton system with arrival cost $(W_{p,t}, \theta_{\text{prior}})$ and IRLS weights $\Omega_k$ ($\Omega_k = I$ for `M2`/`M3`, Huber diagonal for `M5`):
   $$\Big(J^\top \Omega_k J + W_{p,t} + \lambda_k \operatorname{diag}(J^\top \Omega_k J + W_{p,t} + 10^{-6} I)\Big)\,\Delta\theta_k = -\Big(J^\top \Omega_k r + W_{p,t}(\theta_k - \theta_{\text{prior}})\Big)$$
4. Project $\theta_{\text{cand}} = \operatorname{clip}(\theta_k + \Delta\theta_k, \theta_{\min}, \theta_{\max})$, evaluate gain ratio $\rho_k$, accept and shrink $\lambda$ if $\rho_k > 0$ (else reject and grow $\lambda$), and terminate cleanly once $\|\Delta\theta_k\|_\infty < 10^{-4}$ or $k = 10$.
5. **Fisher Information Propagation (`M3`--`M5`):** Upon convergence, update the arrival precision with bounded eigenvalues (preventing prior lock-up so real slow fouling/drift remains trackable):
   $$W_{p,t+1} = \operatorname{clip\_eig}\!\Big(\gamma\,W_{p,t} + J_{\text{final}}^\top \Omega_{\text{final}} J_{\text{final}},\; \lambda_{\min}^{\text{info}},\; \lambda_{\max}^{\text{info}}\Big)$$

---

## 5. Standardized Quantitative Scorecard

Every method `M0`--`M7` is scored across all three splits (`test_cal_80`, `ood_v4_0_corner_mhe`, `ood_v4_0_functional_zeroshot`) and written to `calibration_leaderboard.csv`:

| Metric Group | Exact Quantitative Indicators Logged |
|---|---|
| **Parameter Identification** | `alpha_mae`, `alpha_rmse`, `alpha_bias`; `kc_mae`, `kc_rmse`, `kc_steady_drift_std` (measures spurious $k_c$ movement on calm holds); `drift_mae` ($\text{kg/s}$), `drift_rmse` ($\text{kg/s}$); efficiency ratio vs. CRLB (`mae / CRLB`). |
| **Convergence Dynamics** | Settling time $t_{95}$ (hours to enter $5\%$ of final error) on cold start; parameter smoothness $\text{mean}(|\hat{\theta}_t - \hat{\theta}_{t-1}|)$. |
| **Calibrated $168\text{ h}$ Forecast** | Blind MHE `RMSE`, `MAE`, `p95` ($\text{bar}$), EOS linepack `lp_rmse` ($\text{t}$), per-regime breakdown (`steady_state`, `mild_transient`, `heavy_transient`), `% improvement vs. Weymouth`, and **Oracle-to-MHE Degradation Ratio** $\rho_{\text{deg}} = \text{RMSE}_{\text{MHE}} / \text{RMSE}_{\text{Oracle}}$. |
| **Computational Efficiency** | Cold-start and warm-start latency (`p50` and `p95`, $\text{ms/origin}$), mean iterations/update, mean GPU forward passes/update, convergence rate (`%`). |
| **Anomaly Resilience (`D-5`)** | Nominal `FAR / 30 days`, fault `TPR`, and detection delay ($\text{h}$) when paired with the winning calibrator's innovation stream. |

---

## 6. Quantitative Project-Direction Decision Matrix (Go / Pivot / Retrain)

`scripts/run_calibration_bench.py` MUST automatically evaluate the Phase A + Phase B outputs against four mutually exclusive decision rules and write a clear recommendation to `calibration_decision_report.json`:

| Decision Path | Trigger Condition (Quantitative Gate) | Mandatory Engineering Action |
|---|---|---|
| **PATH 1 --- Calibration Upgrade Wins (Proceed Directly to Wave 2)** | `D-2` passes ($\eta_\alpha, \eta_{\text{drift}} \ge 0.75$) **AND** best method (`M2`--`M7`) achieves:<br>&bull; `test_cal_80`: $\rho_{\text{deg}} \le 1.25$, `alpha_mae` $\le 0.05$, `drift_mae` $\le 0.35\text{ kg/s}$<br>&bull; `ood_functional_zeroshot`: `168 h RMSE` $\le 0.28\text{ bar}$, `kc_mae` $\le 0.05$<br>&bull; `ood_corner_mhe`: `168 h RMSE` $\le 0.72\text{ bar}$, `alpha_mae` $\le 0.08$<br>&bull; Warm-start latency $\le 80\text{ ms/origin}$ (`p50`) | **Zero retraining needed for `PI-GRU`.** Promote the winning calibrator into `pipetwin_train/mhe_eval.py` (`v2.2`), re-run only the `~3 min` eval/export stage on `PI-GRU`, and immediately queue **Wave 2 (`PI-LSTM`, `FNO-FiLM`, `Transformer`)** under the unified v2.2 calibrator. |
| **PATH 2 --- Surrogate `L_grad` / Steady-Tail Patch Before Wave 2** | `D-1` shows $J(\theta_{\text{mhe}}) \le J(\theta_{\text{true}})$ **AND** `D-3` confirms `steady_state` tail ($0.279\text{ bar}$ `test` / $0.645\text{ bar}$ `corner`) correlates strongly ($r > 0.50$) with $|k_c - 1.0| \times A_{\text{fut}}$ due to over-broad `L_grad` masking across all $168$ future steps | Fix `physics.py` so `L_grad` masks strictly truly steady future timesteps (where both lookback and future forcing stay calm), adopt the winning Phase B calibrator in `mhe_eval.py`, retrain `PI-GRU` (`1.47 h`) and launch Wave 2 under unified `v2.2` physics. |
| **PATH 3 --- `X_hist` Shortcutting Remediation** | `D-2` shows severe FiLM sensitivity attenuation ($\eta_\alpha < 0.60$ or $\eta_{\text{drift}} < 0.60$) when `X_hist` is held fixed, OR `t=0` drift mismatch is detected | Fix $t = 0$ drift consistency in `X_hist` first (zero-retrain check); if $\eta_p$ stays $< 0.60$, introduce parameter-consistent `X_hist` regularization / masked-$\Delta P$ history training before running Wave 2 so FiLM carries full physical authority. |
| **PATH 4 --- Physical Observability Ceiling Confirmed (`D-4` CRLB)** | Best Phase B method operates within $\le 1.25\times$ of `D-4` single-window `48 h` CRLB and only multi-day accumulation (`M3`/`M4`/`M6`) surpasses single-window bounds | Keep surrogate training frozen, adopt the multi-day recursive estimator (`M3`/`M6`), report the theoretical CRLB curve alongside MHE results as a key physical insight in the manuscript, and optionally compile a `15 min` (`900 s`, `0` PDE re-runs) Phase-2 projection to sharpen transient $k_c$ and fault-onset identifiability. |

---

## 7. Implementation Layout, Execution Budget & Verification

### 7.1 Target Files
~~~text
kaggle/
├── lib/pipetwin_train/
│   └── calibration_bench/
│       ├── __init__.py
│       ├── diagnostics.py          # Phase A: D-1 (optimality), D-2 (Jacobian), D-3 (steady tail), D-4 (CRLB), D-5 (FAR)
│       ├── calibrators.py          # Phase B: BaseOnlineCalibrator + M0..M7 implementations
│       ├── runner.py               # Unified 3-split benchmark loop, timing harness & Decision Matrix evaluator
│       └── reporting.py            # Exports calibration_leaderboard.csv, JSON reports & Parquet predictions
└── kernels/
    └── bench_calibration_pi_gru/   # Thin Kaggle kernel mounting prod8k-scada + pipetwin-train-lib + train-pi-gru output
        ├── kernel-metadata.json
        └── script.py
scripts/
└── run_calibration_bench.py        # Local CLI wrapper (supports --smoke 10-scenario CPU/GPU dry run)
tests/kaggle/
└── test_calibration_bench.py       # Offline unit tests C-01..C-05
~~~

### 7.2 Compute Budget & Execution Plan
* **Hardware:** `1x Tesla T4` (or `T4 x2`, using `cuda:0`) on Kaggle, mounting `pipetwin-v4-1-prod8k-scada`, `pipetwin-train-lib` v2.2, and `pipetwin-v4-1-train-pi-gru` output (`checkpoint_best.pt` + `predictions_eval.parquet`).
* **Estimated Runtime:**
  * Phase A (`D-1`..`D-5`): $\approx 2\text{--}3\text{ min}$.
  * Phase B (`M0` baseline $\approx 10\text{ min}$ on `test_cal_80` + cached OOD reuse; `M1`--`M7` batched methods $\approx 1\text{--}2\text{ min}$ each across all $240$ scenarios): $\approx 12\text{--}18\text{ min}$ total.
  * **Total Wall Time:** $\le 25\text{ min}$ (`< 0.5 h` of weekly GPU quota, zero training cost).

### 7.3 Pre-Push Verification Matrix (`tests/kaggle/test_calibration_bench.py`)

| Test ID | Target Test | Acceptance Criterion |
|---|---|---|
| **C-01** | `test_truncated_rollout_exact_prefix_parity` | Asserts `PI-GRU` forward pass truncated to `W = 48` decoder steps matches the first $48$ steps of the full `168`-step rollout to `< 1e-6` max absolute difference in `float32`. |
| **C-02** | `test_batched_lm_jacobian_and_step_sanity` | Verifies `M2`/`M3` batched `bs=4` finite-difference Jacobian matches `torch.autograd.functional.jacobian` within `< 1e-3` relative error on a synthetic `float32` test window, reduces objective cost monotonically, and respects box bounds. |
| **C-03** | `test_fisher_arrival_cost_observability_gating` | Verifies `M3` recursive Fisher update preserves prior $k_c$ precision when the $(k_c, k_c)$ Jacobian column is zero (calm hold) while continuing to update $(\alpha_\varepsilon, \varepsilon_{\text{drift}})$, and keeps eigenvalues inside $[\lambda_{\min}^{\text{info}}, \lambda_{\max}^{\text{info}}]$. |
| **C-04** | `test_ukf_and_huber_calibrators_smoke` | Runs `M0`--`M7` for $3$ rolling origins on CPU against Pilot-128 shards; asserts finite parameters, valid covariance shapes `(3, 3)`, and exact `calibration_leaderboard.csv` + `calibration_decision_report.json` schemas. |
| **C-05** | `scripts/verify_release.py --strict` | Passes Gate R-1 (zero enterprise/regional identifier leaks across `calibration_bench/`, `kernels/bench_calibration_pi_gru/`, and `specs/`). |
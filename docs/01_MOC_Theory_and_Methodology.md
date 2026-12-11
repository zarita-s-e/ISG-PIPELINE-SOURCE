---
id: MOC-THEORY-METHODOLOGY
title: "PipeTwin-450 Theory & Methodology Hub"
type: moc
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/moc
  - pipetwin/theory
aliases:
  - "Theory & Methodology MOC"
  - "Physics & Math Hub"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/transient_kernels.py"
  - "engine/steady_state.py"
  - "engine/properties.py"
  - "engine/thermal_model.py"
  - "kaggle/lib/pipetwin_train/models.py"
  - "kaggle/lib/pipetwin_train/physics.py"
  - "kaggle/lib/pipetwin_train/mhe_eval.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/calibrators.py"
  - "kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py"
---

# PipeTwin-450 Theory & Methodology Hub

**Author & Maintainer:** Phd. PE. S. E. ZARITA  
**Vault Navigation:** [Master Hub](00_MOC_PipeTwin_450.md) · [Codebase Index](02_MOC_Codebase_Index.md) · [Architecture & Methodology](architecture_and_methodology.md) · [Literature Review](literature_review_and_positioning.md)

This hub synthesizes the governing equations, numerical discretizations, physics-informed surrogate formulations, online calibration algorithms, fault detection theory, and Cramér–Rao observability foundations across **PipeTwin-450** (`engine/` + `data_generation/` + `pipetwin_train v2.4.0`).

---

## 1. 1-D Compressible FVM PDEs & Half-Cell Discretization

The physical reference engine models a `450,085 m` (`48 in` / `1.2192 m` ID) buried natural-gas transmission trunkline in the Algerian Sahara (`z = 462 m` Inlet to `z = 751 m` Outlet) using 1-D non-isothermal compressible continuity and momentum conservation:

$$\frac{\partial \rho}{\partial t} + \frac{1}{A}\frac{\partial \dot{m}}{\partial x} = 0, \qquad \frac{1}{A}\frac{\partial \dot{m}}{\partial t} + \frac{\partial P}{\partial x} + \frac{f(\mathrm{Re}, \varepsilon/D)\,\dot{m}|\dot{m}|}{2 \rho D A^2} + \rho g \frac{\mathrm{d}z}{\mathrm{d}x} = 0$$

- **Half-Cell Control Volumes ($N = 40$ nodes, $N_{\text{seg}} = 39$ segments, $\Delta x = 11{,}540.64\text{ m}$):** Boundary pressure nodes $i \in \{0, N-1\}$ receive $\frac{1}{2} A \Delta x$ while interior nodes $1 \le i \le N-2$ receive $A \Delta x$, enforcing exact geometric pipe volume $V_0 = \sum_i V_i = 525{,}453.5479\text{ m}^3$ (`0.0000%` volume error; $N=40$ vs. $N=320$ outlet RMSE `0.000791 bar`; nominal steady linepack `26,777.15 t`).
- **Capacitance & Stiff Integration:** Applying the barotropic chain rule with empirical capacitance multiplier $k_c$ gives $k_c V_i (\partial \rho / \partial P)_i \frac{\mathrm{d}P_i}{\mathrm{d}t} = \dot{m}_{i-1/2} - \dot{m}_{i+1/2}$. Banded-Jacobian implicit `BDF` / `Radau` integration removes the `~28 s` acoustic CFL limit (`0.253 s` for `240 h` at $N=40$, `17.5×` speedup over `RK45`).
- **Deep References:** [System Architecture (Engine)](architecture.md) · [Consolidated v2.4 Methodology](architecture_and_methodology.md) · [Engine Reference](engine/README.md) · [`engine/transient_kernels.py`](../engine/transient_kernels.py) · [`engine/steady_state.py`](../engine/steady_state.py)

---

## 2. GERG-2008 Thermodynamics & `TorchPVTTable`

Real-gas density $\rho(P, T)$, compressibility $(\partial \rho / \partial P)_T$, viscosity $\mu(P, T)$, and $Z(P, T)$ are pre-tabulated from CoolProp GERG-2008 / HEOS onto a `50 × 50` uniform grid (`[1, 100] bar × [230, 350] K`, `0` NaNs across `[35, 75] bar × [285, 330] K`; bilinear $\partial\rho/\partial P$ $p_{99}$ error `0.00986%`).

- **Differentiable Surrogate Lookup:** [`TorchPVTTable`](../kaggle/lib/pipetwin_train/physics.py) promotes inputs strictly to `torch.float32` outside AMP autocast (`torch.amp.autocast(..., enabled=False)`), evaluates 2-D bilinear interpolation (`lookup`), embeds the 40-node Saharan PCHIP axial cooling shape (`compute_nodal_temperature`), and computes half-cell EOS linepack (`compute_linepack_eos`):
  $$M_{\text{EOS}}(P_{0:39}, T_{\text{in}}, T_{\text{out}}, k_c) = \sum_{i=0}^{39} k_c V_i\,\rho\bigl(P_i,\, T_{\text{in}} + f_i (T_{\text{out}} - T_{\text{in}})\bigr)$$
- **Startup Parity Gate:** `verify_pvt_parity` asserts `float32` parity against Phase-2 `m0_eos` and `linepack_kg[0]` on steady-prefix `train` windows (`< 1e-4`; observed `9.87e-8`–`1.51e-7`).
- **Deep References:** [`engine/properties.py`](../engine/properties.py) · [`engine/thermal_model.py`](../engine/thermal_model.py) · [`kaggle/lib/pipetwin_train/physics.py`](../kaggle/lib/pipetwin_train/physics.py)

---

## 3. 38-Mode DST-I Interior Pressure Basis (`DSTIReconstructor`)

To eliminate PDE re-runs during ML dataset preparation while preserving exact `float64` spatial reconstruction (`7.11e-15 bar` error), Phase 2 decomposes the 38 interior pressure nodes into a linear endpoint chord plus 38 orthonormal Discrete Sine Transform Type-I (DST-I) modes $\Psi \in \mathbb{R}^{38 \times 38}$ ($\|\Psi^\top \Psi - I\|_\infty = 2.79 \times 10^{-15}$):

$$P_{\text{chord}, i} = (1 - s_i) P_0 + s_i P_{39}, \quad s_i = \frac{i}{39}, \qquad P_{1:38} = P_{\text{chord}, 1:38} + c_{\Psi} \Psi$$

- **Parseval Energy Equivalence:** Orthonormality guarantees $\sum_{m=0}^{37} (\hat{c}_m - c_m)^2 = \|\hat{P}_{1:38}^{\text{dev}} - P_{1:38}^{\text{dev}}\|_2^2$, enabling exact spatial pressure error supervision via `L_modal` in [`DSTIReconstructor`](../kaggle/lib/pipetwin_train/physics.py).
- **Deep References:** [Data Generation Guide](data_generation_guide.md) · [`data_generation/modal.py`](../data_generation/modal.py) · [`kaggle/lib/pipetwin_train/physics.py`](../kaggle/lib/pipetwin_train/physics.py)

---

## 4. Five-Term Physics-Informed Loss (`relative_m0` & Causal `L_grad`)

[`PhysicsInformedLoss`](../kaggle/lib/pipetwin_train/physics.py) supervises all four $\theta$-conditioned surrogate architectures (`PIGRU`, `PILSTM`, `FNOFiLM`, `PipelineTransformer`) strictly in `float32`:

$$\mathcal{L}_{\text{total}} = w_1 \mathcal{L}_{\text{data}} + \alpha_{\text{warm}}(e)\bigl(w_2 \mathcal{L}_{\text{mass}} + w_3 \mathcal{L}_{\text{eos}} + w_5 \mathcal{L}_{\text{grad}}\bigr) + w_4 \mathcal{L}_{\text{modal}}$$

1. **`L_data`:** Huber loss ($\delta = 0.5\text{ bar}$) on `P_ends_fut` and `mode_dP_bar` plus normalized MSE on `delta_F_seg` and `0.25 * linepack_kg`.
2. **`L_modal`:** Physical-unit ($\text{bar}^2$) Parseval modal energy error across all 38 DST-I modes.
3. **`L_eos` (Option A `relative_m0`):** Dimensionless relative-$M_0$ EOS linepack loss via `compute_eos_loss_relative_m0` with $\text{tol} = 0.02$ and $M_{\text{floor}} = 10^5\text{ kg}$ (`float32` safe against $\mathcal{O}(2.68 \times 10^7\text{ kg})$ magnitudes).
4. **`L_mass`:** Finite-volume barotropic step continuity matching $\sum_i k_c V_i (\partial \rho / \partial P)_i \Delta P_i / \Delta t$ against de-biased net boundary flow $(\dot{m}_{\text{in,sched}} - \varepsilon_{\text{drift}}) - \dot{m}_{\text{out}}$.
5. **`L_grad` (Causal Future-Calm Mask, `v2.2+`):** Hutchinson Rademacher second-order penalty on $\partial \hat{P}_{\text{ends}} / \partial k_c$ masked strictly by `compute_future_calm_mask` ($M_{\text{calm}}(b, \tau) = \mathbb{I}[a_\tau \le 10^{-12}] \cdot \mathbb{I}[d_{\text{in}}(b,\tau) < 0.25 \wedge d_{\text{out}}(b,\tau) < 0.25\text{ kg/s}]$ anchored to the lookback steady mean), keeping `steady_state` $k_c$ leakage at `0.00211` (`< 0.05`) without suppressing post-calm transient response (`PATH_2` eliminated).

---

## 5. Boundary De-Biasing & Analytical Barotropic Mass-Balance Skip (`v2.3+`)

Implemented uniformly in [`BasePipelineSurrogate`](../kaggle/lib/pipetwin_train/models.py) (`pipetwin_train v2.4.0`):

1. **Boundary De-Biasing & FiLM Slot Masking (`v2.2+`):** `_debias_x_hist` and `_debias_u_fut` subtract physical $\varepsilon_{\text{drift}}$ from normalized inlet flow channels (`X_hist[..., 1]` and `U_fut[..., 0]`), while `_mask_theta_for_film` zeroes slot 2 so FiLM layers (`FiLMModulator`) read only $(\alpha_\varepsilon, k_c)$. Training-only `hist_flow_drop_prob = 0.45` and `hist_dp_jitter_std = 0.05` prevent history-encoder shortcutting of $(\alpha_\varepsilon, \varepsilon_{\text{drift}})$.
2. **Exact Analytical Barotropic Mass-Balance Skip (`v2.3`):** Eliminates the recurrent leaky-integrator ceiling ($\tau_{\text{eff}} \approx 24\text{ h}$) by computing the exact `float32` cumulative mass integral outside autocast and evaluating local compressibility $\overline{\partial \rho / \partial P}(\tau)$ via central difference ($\delta_P = 0.25\text{ bar}$) on `TorchPVTTable`:
   $$\Delta M_{\text{cum}}(\tau) = \sum_{s=1}^{\tau} \bigl(\dot{m}_{\text{in,corr}}(s) - \dot{m}_{\text{out}}(s)\bigr)\,\Delta t, \qquad \Delta P_{\text{baro}}(\tau) = \frac{\Delta M_{\text{cum}}(\tau)}{k_c\,V_0\,\overline{\partial\rho/\partial P}(\tau)}$$
   $$\hat{P}_{\text{ends}}(\tau) = P_{0,\text{ends}} + \Delta P_{\text{baro}}(\tau)\,\mathbf{1}_2 + \delta\hat{P}_{\text{net}}(\tau)$$
   Under `SPEC-PIPETWIN-V2.3-FINAL`, `PI-GRU v2.3` achieves `D-2` **`passed = True`** with $\eta_{\text{drift}} = 0.994$ (`48 h` and `168 h`), $\eta_\alpha = 0.759$, and calm-step $k_c$ leakage `0.00211`.

---

## 6. Online Calibration (`M6_iukf`)

[`IteratedHuberUKFCalibrator`](../kaggle/lib/pipetwin_train/calibration_bench/calibrators.py) (`M6_iukf`, `ukf_iterated_huber_sigma_point`) replaces `1,100–1,570 ms` cuDNN-disabled L-BFGS (`M0`) with a batched `torch.no_grad()` solver running in **`12.9 ms`** on Tesla T4 (`100%` convergence):

- **Haaland Cold Warm Start:** On cold-start origins ($t_0 = 24\text{ h}$), `estimate_physics_warm_start` provides an analytical `0.1 ms` roughness estimate $\hat{\alpha}_\varepsilon$.
- **Clipped Sigma-Point Statistical Linearization:** Evaluates 7 box-clipped sigma points in a single batched `float32` forward pass (`return_delta=True`, adding `P_0_ends` in `float64` to eliminate 1-ULP cancellation), recovering local Jacobian $H \in \mathbb{R}^{2W \times 3}$ and diagonal linearization covariance $\sigma_{\text{lin}}^2$.
- **Rank-3 Woodbury / Information-Form Gauss–Newton & Huber Inflation:** Inflates diagonal measurement noise $R_{\text{eff},ii} = R_{ii} / \min(1, \delta_{\text{huber}} / |v_i|)$ ($\delta_{\text{huber}} = 2.5$), solves a single $3 \times 3$ information system with prior-preserving recursive covariance forgetting (`cov_forget = 0.90`), and enforces cost-monotone damping across `n_ukf_iters = 2` (`n_cold_iters = 3`).
- **Measured Arena Accuracy (`v2.3`):** `test_cal_80` settled `RMSEs = 0.0780 bar` (`aMAE = 0.0441, kMAE = 0.0071, dMAE = 0.060 kg/s`), `ood_v4_0_corner_mhe` `RMSEs = 0.1115 bar` (`kMAE = 0.0050, dMAE = 0.051 kg/s`), `ood_v4_0_functional_zeroshot` `RMSEs = 0.0946 bar` (`dMAE = 0.056 kg/s`).

---

## 7. Fault Detection & Isolation: Dual-Timescale AR(1)-CUSUM + 24 h EWMA

[`TwoLayerCUSUM`](../kaggle/lib/pipetwin_train/mhe_eval.py) monitors common-mode ($r_{\text{cm}} = \frac{1}{2}(r_{\text{in}} + r_{\text{out}})$) and differential ($r_{\text{diff}} = r_{\text{in}} - r_{\text{out}}$) pressure innovations to freeze MHE parameter updates before faulty telemetry corrupts $\hat{\theta}$:

- **Causal Empirical-Bayes Centering:** Removes between-scenario static bias during an 8-step warmup (`_causal_eb_baseline_step`) without leaking future data.
- **Fast Channel (AR(1)-Prewhitened CUSUM):** Estimates $(\hat{\mu}, \hat{\sigma}_w, \hat{\rho})$ across healthy validation sequences without crossing scenario boundaries, prewhitens $\tilde{e}_t = e_t - \hat{\rho} e_{t-1}$, and tracks two-sided CUSUM statistics with $k_{\text{slack}} = 0.75$ and $h_{\text{cm}} = h_{\text{diff}} = 6.75$ for rapid `step_meter_bias` and `stuck_pressure` detection.
- **Slow Channel (24 h EWMA):** Tracks $z_t = \lambda e_t + (1 - \lambda) z_{t-1}$ ($\lambda_{\text{ewma}} = 0.08$, threshold calibrated at the $99.9\text{th}$ validation quantile and $3.35\,\sigma_z$) to catch slow thermal drifts (`stuck_temperature`).
- **Measured `D-5` Performance (`v2.3`):** Nominal **`FAR / 30 days = 0.19`** (`1.2%` clean freeze rate), with **`100% / 96% / 99%`** TPR across `step_meter_bias`, `stuck_pressure`, and `stuck_temperature`.

---

## 8. Cramér–Rao Lower Bound (CRLB) & Physical Error Propagation

[`run_d4_crlb_observability_floor`](../kaggle/lib/pipetwin_train/calibration_bench/diagnostics.py) evaluates the multi-day Fisher Information Matrix $F_W = \sum_{t=0}^{W-1} J_t^\top \Sigma_{\text{res}}^{-1} J_t$, where $\Sigma_{\text{res}} = \Sigma_{\text{emp}} + \operatorname{diag}(0.5\,\sigma_{\text{scada}}^2, 2.0\,\sigma_{\text{scada}}^2)$ ($\sigma_{\text{scada}} = 0.03\text{ bar}$) and lag-1 autocorrelation $\rho_1$ yields the effective-sample inflation factor $\sqrt{(1 + \rho_1)/(1 - \rho_1)}$:

- **48 h CRLB (`v2.3`):** `(0.0263, 0.0052, 0.024 kg/s)` on `test_cal_80` and `(0.0502, 0.0159, 0.036 kg/s)` on `ood_v4_0_corner_mhe`.
- **Physical CRLB Propagation Mechanism:** Because the `v2.3` barotropic mass-balance skip enforces **exact mass conservation** ($\eta_{\text{drift}} = 0.994$, eliminating the `v2.2` leaky-integrator damping $\tau_{\text{eff}} \approx 24\text{ h}$), any residual flowmeter-drift error $\delta\varepsilon_{\text{drift}}$ integrates linearly in time into pressure error:
  $$|\delta P_{\text{baro}}(\tau)| = \frac{|\delta\varepsilon_{\text{drift}}|\,\tau}{k_c\,V_0\,\overline{\partial\rho/\partial P}}$$
  Over a `168 h` forecast horizon, `test_cal_80`'s residual `dMAE = 0.060 kg/s` integrates physically into `~0.065 bar` (explaining why cold-origin `RMSE_all` rises when artificial leaky damping is removed, while settled-origin `RMSEs` reaches `0.0780 bar` against the `0.0233 bar` settled oracle floor).

---

## Further Reading

- [PipeTwin-450 v2.4.0 Consolidated Architecture & Methodology](architecture_and_methodology.md)
- [PipeTwin-450 v1.0–v2.3 Progression & Benchmark Report](pipetwin_v4_1_progression_report.md)
- [Thematic Literature Review & SOTA Positioning](literature_review_and_positioning.md)
- [LaTeX Progression Manuscript](pipetwin_v4_1_progression_report.tex) · [Master LaTeX Monograph](latex/main.pdf)

---
id: ARCH-PIPETWIN-ENGINE-V4.1
title: "PipeTwin-450 System Architecture & Physics Formulation"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/theory
aliases:
  - "System Architecture"
  - "Physics Engine Architecture"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/simulation.py"
  - "engine/transient_kernels.py"
  - "engine/steady_state.py"
  - "engine/properties.py"
  - "engine/friction.py"
  - "engine/thermal_model.py"
  - "engine/geo_kc_calibration.py"
  - "data_generation/runner.py"
---

# PipeTwin-450 System Architecture & Physics Formulation

**Author:** Phd. PE. S. E. ZARITA  
**Scope:** End-to-end architecture, governing 1-D compressible gas-flow equations, half-cell finite-volume discretization, GERG-2008 PVT tabulation, Saharan Two-Scale thermal closure, and downstream Physics Pool / ML / MHE interfaces.

---

## 1. Physical Domain & System Overview

**PipeTwin-450** models a `48-inch` (`1.2192 m` inner diameter), `450.085 km` high-pressure natural-gas transmission trunkline traversing the **Algerian Sahara** from the **Inlet Station** ($x = 0\text{ m}$, elevation $z = 462\text{ m}$) to the **Outlet Station** ($x = 450{,}085\text{ m}$, elevation $z = 751\text{ m}$).

| Physical Property | Canonical Value | Source |
|---|---|---|
| Length $L$ | `450,085 m` (`450.085 km`) | [`data/elevation_profile.csv`](../data/elevation_profile.csv) (`13` block-valve waypoints) |
| Inner Diameter $D$ | `1.2192 m` (`48 in`) | [`configs/simulation_config.json`](../configs/simulation_config.json) |
| Cross-Sectional Area $A$ | `1.16745 m²` | $\pi D^2 / 4$ |
| Exact Geometric Pipe Volume $V$ | `525,453.5479 m³` | $A \cdot L$ |
| Baseline Wall Roughness $\varepsilon_0$ | `7.47e-5 m` (`0.0747 mm`) | Calibrated against steady-state pressure drop |
| Gas Composition (11-component lean gas) | `96.36% CH₄`, `2.18% N₂`, `1.22% C₂H₆`, `0.14% C₃H₈`, trace $\text{CO}_2/\text{C}_4+$ | [`configs/simulation_config.json`](../configs/simulation_config.json) |
| Production Spatial Grid | $N_{\text{nodes}} = 40$ pressure nodes, $N_{\text{seg}} = 39$ flow segments ($\Delta x = 11{,}540.64\text{ m}$) | Half-cell endpoint FVM stencil |
| Nominal Steady Linepack $M_0$ | `26,777.15 t` (`26,777.2 t ± 0.5 t` invariance anchor) | [`benchmarks/engine_vv_report.json`](../benchmarks/engine_vv_report.json) |

---

## 2. Subsystem Architecture

```mermaid
flowchart TB
    subgraph Core["1. Core Physics & Assets"]
        CFG["configs/simulation_config.json"]
        ELEV["data/elevation_profile.csv\n(13 block-valve waypoints)"]
        SCADA["data/scada_transient_317h.csv\n(371 h anonymized benchmark)"]
        PCHIP["data/temperature_shape_model.pkl\n(Saharan axial PCHIP profile)"]
        PVT["lookup_tables/*_table.npz\n(50x50 CoolProp GERG-2008)"]
    end

    subgraph Engine["2. Physics Engine (engine/)"]
        SS["steady_state.py\nSpatial marching + Brent root-find"]
        THERM["thermal_model.py\nTwo-Scale Saharan diurnal/synoptic\n+ Causal Kalman Forecaster"]
        KERN["transient_kernels.py\nNumba @njit staggered half-cell FVM\n+ Haaland friction + sparse Jacobian"]
        SIM["simulation.py\nBDF / Radau / RK45 ODE driver\n+ trip events + linepack closure"]
        CAL["geo_kc_calibration.py\nOLS k_c & inlet-policy drift"]
    end

    subgraph Factory["3. Physics Pool & ML Factory (data_generation/)"]
        P1["Phase 1: runner.py + sampling.py\nScrambled Sobol-2^m (240 h @ 900 s)\n+ 3 OOD packs + GL-16 quadrature"]
        P2["Phase 2: prepare_ml.py + modal.py\n38-mode DST-I + Virtual SCADA\n+ Train-only Welford normalization"]
        QA["qa_audit.py + baselines.py\n12 ISO/IEC 5259-2 gates + Gate D"]
    end

    subgraph Apps["4. Interactive & Cloud Interfaces"]
        EDA["eda_studio/\nStreamlit + Plotly QA Workbench"]
        COLAB["notebooks/colab_gpu_train_*.ipynb\nPyTorch Surrogates + Optuna HPO\n+ L-BFGS MHE + CUSUM"]
    end

    Core --> Engine
    Engine --> P1
    P1 --> P2
    P2 --> QA
    P1 --> EDA
    P2 --> EDA
    P2 --> COLAB
    COLAB -. "predictions_eval.parquet" .-> EDA
```

---

## 3. Governing PDEs & Half-Cell Staggered Discretization

### 3.1 Continuity and Momentum Conservation

In 1-D compressible pipeline flow with cross-sectional area $A$, elevation angle $\sin\theta = \mathrm{d}z/\mathrm{d}x$, local real-gas density $\rho(P, T)$, and Darcy–Weisbach friction factor $f(\mathrm{Re}, \varepsilon/D)$:

$$\frac{\partial \rho}{\partial t} + \frac{1}{A}\frac{\partial \dot{m}}{\partial x} = 0$$

$$\frac{1}{A}\frac{\partial \dot{m}}{\partial t} + \frac{\partial P}{\partial x} + \frac{f \dot{m}|\dot{m}|}{2 \rho D A^2} + \rho g \frac{\mathrm{d}z}{\mathrm{d}x} = 0$$

Using the isothermal-in-time barotropic compressibility chain rule $\partial\rho/\partial t \approx (\partial\rho/\partial P)_T \, \partial P/\partial t$ with empirical capacitance multiplier $k_c$ (`kc_multiplier`) yields the pressure-rate state equation on pressure nodes $i \in \{0, \dots, N-1\}$:

$$k_c V_i \left(\frac{\partial \rho}{\partial P}\right)_i \frac{\mathrm{d}P_i}{\mathrm{d}t} = \dot{m}_{i-\frac{1}{2}} - \dot{m}_{i+\frac{1}{2}}$$

### 3.2 Half-Cell Endpoint Control Volumes (`v4.0+`)

Prior to v4.0, uniform nodal volumes $V_i = A\Delta x$ over-counted total geometric volume by $(N/(N-1) - 1) = O(1/N)$ (`+2.56%` at $N=40$, inflating outlet pressure error to `0.461 bar`). **PipeTwin-450 v4.0+** assigns exact half-cell control volumes at the pipeline boundaries:

$$V_i = \begin{cases} \tfrac{1}{2} A \Delta x, & i \in \{0, N-1\} \\ A \Delta x, & 1 \le i \le N-2 \end{cases}, \qquad \sum_{i=0}^{N-1} V_i = (N - 1) A \Delta x = A L \equiv 525{,}453.5479\text{ m}^3$$

This reduces geometric volume error to machine zero (`0.0000%`) and cuts $N=40$ outlet pressure RMSE vs. the $N=320$ reference from `0.461 bar` to **`0.000791 bar`** (`583×` improvement).

### 3.3 Real-Gas Thermodynamics (GERG-2008 Bilinear Lookup)

Rather than invoking CoolProp HEOS inside every ODE RHS call, [`engine/properties.py`](../engine/properties.py) loads a precomputed `50×50` uniform $(P, T)$ lookup table (`lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz`, `72.8 KiB`) and evaluates $\rho$, $(\partial\rho/\partial P)_T$, $\mu$, and $Z$ via Numba `@njit` bilinear interpolation at **`44.4 ns/node`**, with $p_{99}$ error **`0.00986%`** on $\partial\rho/\partial P$ across `[35, 75] bar × [285, 330] K` (`0` NaNs).

### 3.4 Friction Closure & Stiff ODE Integration

- **Friction ([`engine/friction.py`](../engine/friction.py)):** Turbulent Darcy–Weisbach friction via explicit Haaland correlation with smooth laminar transition ($\mathrm{Re} < 2300$), compiled with `@njit` and optional LRU/vectorized caching.
- **Stiff Integration ([`engine/simulation.py`](../engine/simulation.py)):** Acoustic wave speed $c \approx 400\text{ m/s}$ imposes an explicit CFL limit $\Delta t_{\text{CFL}} \approx \Delta x / c \approx 28\text{ s}$ at $N=40$. Passing the exact banded Jacobian sparsity pattern (`jac_sparsity`) to `scipy.integrate.solve_ivp` with implicit `BDF` or L-stable `Radau` eliminates the CFL bottleneck, achieving **`17.5×` speedup at $N=40$** (`0.253 s` for `240 h`) and **`205.6×` at $N=320$**.
- **Deterministic Routing in Phase 1 ([`data_generation/runner.py`](../data_generation/runner.py)):** `ode_method="auto"` routes underdamped low-flow/low-roughness acoustic corners ($\dot{m}_{\text{ss}} < 78\text{ kg/s}$, $\dot{m}_{\text{ss}}\alpha_\varepsilon < 95\text{ kg/s}$, or `ood_corner_mhe`) to L-stable `Radau`, and all other trajectories to sparse `BDF` (`rtol=1e-6, atol=1e-8`).

---

## 4. Saharan Thermal Model & Calibration

### 4.1 Axial PCHIP Shape & Buried Thermal Closure

Along the 450 km Algerian Sahara trunkline, warm compressed inlet gas (`~46 °C`, `319.15 K`) cools exponentially toward buried Saharan soil temperature (`~17.9 °C`, `291.01 K` at the outlet). [`data/temperature_shape_model.pkl`](../data/temperature_shape_model.pkl) stores a dimensionless PCHIP axial cooling curve $\phi(s) \in [0, 1]$ ($s = x/L$), combined with boundary temperatures under three configurable modes (`thermal_mode`):

1. `pchip_instant` — instantaneous axial interpolation between $T_{\text{in}}(t)$ and $T_{\text{out}}(t)$ (Phase-1 production default).
2. `pchip_damped_buried` — buried soil attenuation damping high-frequency diurnal boundary oscillations in the pipe interior.
3. `isothermal_const` — static initial axial profile $T(x, 0)$ held constant in time (zero thermal breathing ablation).

### 4.2 Two-Scale Diurnal/Synoptic Generator & Causal Kalman Forecaster

Implemented in `engine/thermal_model.py` (`TwoScaleThermalParams.default_trunkline()`), boundary temperatures decompose into:
- **Synoptic weather drift** (correlated Ornstein–Uhlenbeck / AR(1) slow process across Inlet and Outlet stations, empirical lag-0 correlation `0.610`).
- **Diurnal & semi-diurnal harmonics** (`24 h` and `12 h` Saharan solar cycle with calibrated amplitudes `.inlet_harm` and `.outlet_harm`).
- **Strictly causal Kalman forecaster** (`t > t_0`) achieving `0.0871 bar` mean rolling 168 h outlet pressure RMSE (within `0.0058 bar` of an oracle thermal driver) and `93.44%` OOS 90% prediction-interval coverage.

### 4.3 Field Calibration (`policy="inlet"`)

Calibrating against the 371 h anonymized SCADA benchmark ([`data/scada_transient_317h.csv`](../data/scada_transient_317h.csv)) under the locked `capacitance_policy = "inlet"` yields:
- Reciprocal engine capacitance multiplier $k_c^{\text{engine}} = \mathbf{0.921482}$ ($k_c^{\text{OLS}} = 1.085208$),
- Systematic inlet meter drift $\varepsilon_{\text{drift}} = \mathbf{+1.605457\text{ kg/s}}$,
- Calibrated 371 h hindcast RMSE = **`0.114 bar` (Inlet)** and **`0.100 bar` (Outlet)** ($R^2 = 0.9990 / 0.9993$), a `~33×` error reduction from the uncalibrated baseline (`3.42 / 3.54 bar`).

---

## 5. Deep Dive References

- Module-by-module Engine API docs: [`docs/engine/README.md`](engine/README.md)
- Full LaTeX/PDF mathematical derivation: [`docs/latex/main.pdf`](latex/main.pdf)
- Data Generation & Modal Basis guide: [`docs/data_generation_guide.md`](data_generation_guide.md)
- Full V&V and ISO 5259-2 scorecard: [`docs/benchmarks_and_assurance.md`](benchmarks_and_assurance.md)

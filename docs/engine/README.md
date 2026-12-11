---
id: REF-ENGINE-INDEX
title: "engine/ — 1-D Compressible Gas Pipeline Physics Engine"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/theory
aliases:
  - "Engine Package Index"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/__init__.py"
  - "engine/simulation.py"
---

# `engine/` — 1-D Compressible Gas Pipeline Physics Engine

**Package root:** [engine/](../../engine/)

`engine/` implements the hydraulic and quasi-thermal transient digital twin of the **Inlet–Outlet high-pressure natural gas transmission pipeline** ($L = 450.085\text{ km}$, internal diameter $D = 1.2192\text{ m}$ / 48 in, net elevation gain $\Delta z = +289.0\text{ m}$). It discretizes the 1-D compressible pipe-flow conservation laws using the **Method of Lines (MoL)** on a staggered spatial grid, evaluates real-gas thermodynamic and transport properties via Numba-accelerated bilinear interpolation over precomputed **CoolProp HEOS** lookup tables, initializes from a nonlinear boundary-value steady state, and integrates forward in time with `scipy.integrate.solve_ivp`.

---

## 1. Governing Physics & Discretization Summary

On a uniform staggered grid of $N$ pressure/temperature nodes ($x_i = i\,\Delta x$, $\Delta x = L/(N-1)$, $A = \pi D^2/4$) and $N - 1$ interior mass-flow segments, the state vector is:

$$\mathbf{y}(t) = \big[\,P_0(t), \dots, P_{N-1}(t),\;\; m_0(t), \dots, m_{N-2}(t)\,\big]^\top \in \mathbb{R}^{2N-1}$$

1. **Mass conservation** at node $i \in \{0, \dots, N-1\}$ ([transient_kernels.py#L35-L182](../../engine/transient_kernels.py#L35-L182)):
   $$\frac{dP_i}{dt} = \frac{m_{\text{in},i} - m_{\text{out},i}}{C_i(P_i, T_i)}, \qquad C_i(P_i, T_i) = k_c \, A \, \Delta x \left(\frac{\partial \rho}{\partial P}\right)_T (P_i, T_i)$$
   with Neumann (flow–flow) boundary conditions $m_{\text{in},0} = \dot{m}_{\text{in}}(t)$ and $m_{\text{out},N-1} = \dot{m}_{\text{out}}(t)$.

2. **Momentum conservation** on segment $j \in \{0, \dots, N-2\}$ ([transient_kernels.py#L185-L363](../../engine/transient_kernels.py#L185-L363), neglecting convective acceleration $\partial(m^2/\rho A)/\partial x$):
   $$\frac{dm_j}{dt} = \frac{A}{\Delta x}\left[(P_j - P_{j+1}) - \frac{f_j \, \Delta x}{2 \, D \, \bar{\rho}_j \, A^2}\, m_j |m_j| - \bar{\rho}_j \, g \, \Delta z_j\right]$$
   evaluated at segment midpoints $\bar{P}_j = \tfrac{1}{2}(P_j + P_{j+1})$, $\bar{T}_j = \tfrac{1}{2}(T_j + T_{j+1})$, $\bar{\rho}_j = \rho(\bar{P}_j, \bar{T}_j)$, with $g = 9.80665\text{ m/s}^2$.

3. **Darcy friction closure** ([friction.py#L84-L101](../../engine/friction.py#L84-L101)):
   $$f(\text{Re}, \varepsilon_{\text{eff}}/D) = \begin{cases} 0, & \text{Re} < 10^{-3} \\ 64 / \text{Re}, & 10^{-3} \le \text{Re} < 2300 \\ \left[-1.8 \log_{10}\!\left(\left(\dfrac{\varepsilon_{\text{eff}}/D}{3.7}\right)^{1.11} + \dfrac{6.9}{\text{Re}} + 10^{-30}\right)\right]^{-2}, & \text{Re} \ge 2300 \end{cases}$$
   where $\text{Re} = |m_j| D / (A \mu(\bar{P}_j, \bar{T}_j))$ and $\varepsilon_{\text{eff}} = \text{roughness} \times \text{roughness\_multiplier}$.

4. **Prescribed non-isothermal spatial temperature** ([properties.py#L33](../../engine/properties.py#L33), [transient_kernels.py#L509-L540](../../engine/transient_kernels.py#L509-L540)):
   $$T_i(t) = T_{\text{in}}(t) + \mathcal{P}\!\left(\frac{i}{N-1}\right)\big[T_{\text{out}}(t) - T_{\text{in}}(t)\big]$$
   where $\mathcal{P}(s)$ is a learned `PchipInterpolator` loaded at import time from `data/temperature_shape_model.pkl` ($\mathcal{P}(0)=0$, $\mathcal{P}(0.5)\approx 0.7178$, $\mathcal{P}(1)=1$). No energy PDE is integrated.

5. **Steady-state initialization ($t = 0$)** ([steady_state.py#L110-L316](../../engine/steady_state.py#L110-L316)):
   Solves $P_{N-1}(\dot{m}) - P_{\text{outlet,target}} = 0$ via 300-point grid bracketing + `scipy.optimize.brentq` (with 4-step per-segment midpoint fixed-point iteration and `minimize_scalar` fallback), or marches directly when `fixed_mass_flow=True`.

6. **Line pack (inventory)** ([simulation.py#L187-L272](../../engine/simulation.py#L187-L272)):
   $$M(t_k) = k_c \sum_{i=0}^{N-1} \rho\!\big(P_i(t_k), T_i(t_k)\big)\, A \, \Delta x \qquad [\text{kg}]$$

---

## 2. End-to-End Call Graph & Data Flow

```mermaid
flowchart TD
  subgraph External["External Callers & Assets"]
    BENCH["benchmarks/ & scripts/"]
    DGEN["data_generation/simulation/runner.py"]
    JSON["configs/simulation_config.json"]
    NPZF["lookup_tables/*.npz"]
    CSVF["data/elevation_profile.csv & temperature_shape_model.pkl"]
  end

  subgraph Core["engine/ Runtime Pipeline"]
    RPS["simulation.run_pipeline_simulation"]
    LEP["properties.load_elevation_profile"]
    NPZ["properties.create_property_functions_from_npz"]
    BIL["properties.bilinear_interp_2d_uniform (@njit)"]
    FF["friction.create_friction_factor_function"]
    HV["friction.compute_haaland_vectorized (@njit)"]
    SS["steady_state.solve_steady_state (brentq)"]
    BC["boundary_conditions.create_boundary_conditions_from_schedule / override + drift"]
    CAP["transient_kernels.create_capacitance_function"]
    RHS["transient_kernels.create_rhs_function"]
    MC["compute_mass_conservation_derivatives (@njit)"]
    MOM["compute_momentum_derivatives (@njit)"]
    RTS["simulation.run_transient_simulation (solve_ivp RK45)"]
    JAC["simulation.build_staggered_jacobian_sparsity (BDF/Radau)"]
    LP["simulation.compute_line_pack"]
    LPK["transient_kernels.compute_line_pack_kernel (@njit parallel)"]
    MCE["simulation.compute_mass_conservation_error"]
  end

  subgraph Aux["Offline Calibration, PVT Generation & Reporting"]
    PVTGEN["PVT_lookup.py / PVT_lookup_multicomponent.py"]
    GEOKC["geo_kc_calibration.py"]
    PLOT["plotting.py & summary.py"]
  end

  JSON --> BENCH & DGEN
  BENCH & DGEN --> RPS
  PVTGEN -. "generates" .-> NPZF
  GEOKC -. "calibrates k_c & drift_info" .-> JSON
  CSVF --> LEP
  NPZF --> NPZ --> BIL
  RPS --> LEP & NPZ & FF & SS & BC & CAP & RHS & RTS & LP & MCE
  FF --> HV
  RHS --> MC & MOM & BIL & HV
  RTS -. "optional stiff mode" .-> JAC
  LP --> LPK
  RPS --> PLOT
```

---

## 3. Units, Station Naming & Reference Parameters

| Quantity | Engine Internal Unit | Field CSV / Display Unit | Conversion Formula | Shipped Inlet–Outlet Baseline (`configs/simulation_config.json`) |
|---|---|---|---|---|
| Pressure $P$ | Pa (absolute) | barg (gauge) | $P_{\text{Pa}} = (P_{\text{barg}} + 1.01325)\times 10^5$ | Inlet: `7,106,325 Pa` (`70.05 barg`), Outlet: `6,578,325 Pa` (`64.77 barg`) |
| Temperature $T$ | K | °C | $T_{\text{K}} = T_{^\circ\text{C}} + 273.15$ | Inlet: `319.15 K` (`46.0 °C`), Outlet: `291.01 K` (`17.86 °C`) |
| Mass flow $\dot{m}$ | kg/s | kg/s (or kg/h in logs) | $\dot{m}_{\text{kg/h}} = 3600\,\dot{m}_{\text{kg/s}}$ | Steady solved: `113.30 kg/s` (`407.88 t/h`) |
| Length / Elevation | m | m (or km in summary) | — | $L = 450{,}085\text{ m}$ (`elevation_profile.csv`), $D = 1.2192\text{ m}$, $\varepsilon = 7.47\times 10^{-5}\text{ m}$ |
| Inventory (Line pack) | kg | tonnes (t) | $M_{\text{t}} = M_{\text{kg}} / 1000$ | Steady inventory: `27,447.03 t` ($N=40$, $k_c=1.0$) |
| Time $t$ | s | hours (in schedules) | $t_{\text{s}} = 3600\,t_{\text{hr}}$ | `t_end = 324,000 s` (`90 h`), `max_step = 14.0 s` |

Station convention across the codebase: **Inlet** = upstream inlet ($x = 0$, node `0`), **Outlet** = downstream outlet ($x = L$, node `N - 1`).

---

## 4. Module Documentation Index

### 4.1 Core Transient Physics & Support Modules

| Source File | Lines | Responsibility | Reference Doc |
|---|---:|---|---|
| [engine/simulation.py](../../engine/simulation.py) | 668 | Top-level orchestrator (`run_pipeline_simulation`), `solve_ivp` wrapper, sparse Jacobian pattern, line pack, mass-balance diagnostics, boundary drift injection | [simulation.md](simulation.md) |
| [engine/transient_kernels.py](../../engine/transient_kernels.py) | 587 | Staggered-grid mass & momentum `@njit` kernels, parallel line-pack kernel, capacitance closure, ODE `rhs(t, y)` factory | [transient_kernels.md](transient_kernels.md) |
| [engine/steady_state.py](../../engine/steady_state.py) | 316 | Spatial pressure marching with 4-step fixed-point coupling and grid-bracketed `brentq` / `minimize_scalar` BVP solver | [steady_state.md](steady_state.md) |
| [engine/boundary_conditions.py](../../engine/boundary_conditions.py) | 308 | Piecewise-linear ramped flow & temperature schedule interpolators (`interp1d`), constant & shutoff BC factories | [boundary_conditions.md](boundary_conditions.md) |
| [engine/properties.py](../../engine/properties.py) | 225 | `@njit` 2-D uniform-grid bilinear PVT interpolator, PCHIP temperature profile loader, CSV elevation survey mapper | [properties.md](properties.md) |
| [engine/data_structures.py](../../engine/data_structures.py) | 221 | Typed configuration & BC dataclasses (`PipelineConfig`, `FluidConfig`, `OperatingConditions`, `SimulationConfig`, `DataFilesConfig`, `BoundaryConditions`) | [data_structures.md](data_structures.md) |
| [engine/friction.py](../../engine/friction.py) | 190 | Laminar ($64/\text{Re}$) + Haaland turbulent Darcy friction factor (`@njit` scalar & vectorized) and viscosity-coupled closure | [friction.md](friction.md) |
| [engine/utils.py](../../engine/utils.py) | 154 | `r_squared`, `rmse`, `normalize_composition`, `encode_logo_to_base64`, `NumpyEncoder` | [utils.md](utils.md) |
| [engine/summary.py](../../engine/summary.py) | 102 | Console report formatter (`print_summary_statistics`) converting SI results to barg, °C, kg/h, and tonnes | [summary.md](summary.md) |
| [engine/\_\_init\_\_.py](../../engine/__init__.py) | 30 | Package star-re-exports (`import engine as pt` flat namespace) and import-time side effects | [package_init.md](package_init.md) |

### 4.2 Offline PVT Tables, Empirical Calibration & Visualization

| Source File(s) | Responsibility | Reference Doc |
|---|---|---|
| [engine/PVT_lookup.py](../../engine/PVT_lookup.py), [engine/PVT_lookup_multicomponent.py](../../engine/PVT_lookup_multicomponent.py), [engine/pvt_helpers.py](../../engine/pvt_helpers.py) | Offline CoolProp (`PropsSI` pure-fluid and `AbstractState("HEOS", ...)` multi-component mixture with per-isobar `multiprocessing`) generators producing `lookup_tables/*.npz` (`P_grid`, `T_grid`, `rho_grid`, `viscosity_grid`, `drho_dp_grid`, `z_factor_grid`, `metadata` JSON) with nearest-neighbour NaN healing. Shipped table: PipeTwin-450 10-component gas mix, $1\text{–}100\text{ bar abs}$, $230\text{–}350\text{ K}$, $50\times 50$. `pvt_helpers.py` provides an alternative `RegularGridInterpolator` wrapper in bar-abs/°C with silent extrapolation. | [pvt.md](pvt.md) |
| [engine/geo_kc_calibration.py](../../engine/geo_kc_calibration.py) | **Inventory/mass-drift calibration** (not a thermal solver): fits theoretical thermodynamic inventory change $\Delta M_{\text{th}}(t)$ against metered DCS cumulative mass $\Delta M_{\text{dcs}}(t)$ via OLS $\Delta M_{\text{th}} \approx k_c\,\Delta M_{\text{dcs}} + b\,t$ on hourly SCADA data (`data/scada_transient_317h.csv`), yielding effective capacitance factor $k_c$ (`~0.991–1.024`) and inlet flow bias $\varepsilon_{\text{inlet}} = -b / 3600\text{ kg/s}$ (`R² ≈ 0.986`), plus interactive Plotly HTML diagnostics. | [geo_calibration.md](geo_calibration.md) |
| [engine/plotting.py](../../engine/plotting.py) | Matplotlib/Seaborn post-processing suite generating spatial profiles, boundary time series, 2-D Hovmöller spatiotemporal heatmaps, line-pack trajectories, and mass-conservation error panels (`generate_all_plots`). | [plotting.md](plotting.md) |

---

## 5. Minimal End-to-End Usage

```python
import json, pandas as pd
import engine as pt

with open("configs/simulation_config.json") as f:
    cfg = json.load(f)

L = float(pd.read_csv(cfg["elevation_file"])["x"].max())  # 450085.0 m

results = pt.run_pipeline_simulation(
    pipeline_config=pt.PipelineConfig(
        length=L, diameter=cfg["diameter"], roughness=cfg["roughness"],
        elevation_change=0.0, n_nodes=cfg["n_nodes"],
    ),
    fluid_config=pt.FluidConfig(name=cfg["fluid_name"]),
    operating_cond=pt.OperatingConditions(
        mass_flow=113.3, p_inlet=cfg["p_inlet"], p_outlet=cfg["p_outlet"],
        T_inlet=cfg["T_inlet"], T_outlet=cfg["T_outlet"],
    ),
    sim_config=pt.SimulationConfig(
        t_end=3600.0, rtol=cfg["rtol"], atol=cfg["atol"], max_step=cfg["max_step"],
    ),
    data_files_config=pt.DataFilesConfig(
        pvt_lookup_file=cfg["pvt_file"], elevation_file=cfg["elevation_file"],
    ),
    kc_multiplier=cfg["kc_multiplier"],
    drift_info=cfg["drift_info"],
)
pt.print_summary_statistics(results)
```

---

## 6. Key Architectural Gotchas & Known Issues

1. **Import-time file dependency:** Importing `engine` (or `engine.properties`) immediately calls `joblib.load("<repo>/data/temperature_shape_model.pkl")` ([properties.py#L33](../../engine/properties.py#L33)) and imports `matplotlib`, `seaborn`, and `CoolProp`. Moving `data/temperature_shape_model.pkl` breaks package import.
2. **In-place dataclass mutation:** `run_pipeline_simulation` mutates `pipeline_config.dz_array`, `fluid_config.viscosity_func`, and `operating_cond.mass_flow` (or `operating_cond.p_outlet` when `fixed_mass_flow=True`).
3. **Shadowed duplicate function:** `simulation.py:40-79` contains an incomplete stub `def run_transient_simulation` immediately shadowed by the real implementation at `simulation.py:112-185`.
4. **Solver method is always explicit `RK45` unless patched:** `SimulationConfig` defines no `method` field; `simulation.py:141` reads `getattr(sim_config, "method", "RK45")`. The `build_staggered_jacobian_sparsity` path (`BDF`/`Radau`) and `min_pressure_Pa` terminal event require dynamic `setattr` on `SimulationConfig` (used by `data_generation/simulation/runner.py:252-253`).
5. **Effective volume factor $N/(N-1)$:** All $N$ pressure nodes (including endpoints `0` and `N-1`) are assigned full control volume $A\,\Delta x$ with $\Delta x = L/(N-1)$, giving total model volume $\frac{N}{N-1}AL$ (`+2.56%` at $N=40$) in both `create_capacitance_function` and `compute_line_pack`.
6. **Silent PVT clamping:** `bilinear_interp_2d_uniform` ([properties.py#L61-L90](../../engine/properties.py#L61-L90)) clamps out-of-domain $(P, T)$ queries to table boundaries (`[1, 100] bar`, `[230, 350] K`) without warning.
7. **Discontinuous friction transitions:** `compute_haaland_vectorized` jumps from $64/\text{Re} = 0.0278$ to Haaland $0.0485$ at $\text{Re} = 2300$ (for $\varepsilon/D = 10^{-5}$) and drops to `f = 0.0` for $\text{Re} < 10^{-3}$.
8. **Unconditional debug prints:** `[LINEPACK_DEBUG]`, `[DRIFT_DEBUG]`, and `[MASS_CONS_DEBUG]` ignore `verbose=False`; silence via `contextlib.redirect_stdout` in batch workloads.
9. **Dead kernel:** `steady_state.compute_pressure_profile_marching` (`@njit`, `steady_state.py:33-108`) is never called.

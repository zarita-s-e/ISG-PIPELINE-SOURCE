---
id: REF-ENGINE-FRICTION
title: "Darcy Friction Factor Correlations (engine/friction.py)"
type: theory
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/theory
  - pipetwin/architecture
aliases:
  - "Engine Friction"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/friction.py"
---

# Darcy Friction Factor Correlations (`engine/friction.py`)

Source: [`engine/friction.py`](../../engine/friction.py) (190 lines).

## Purpose and Architectural Role

Wall shear stress is the dominant dissipative term in long-distance high-pressure gas transmission pipelines. `engine/friction.py` evaluates the dimensionless **Darcy–Weisbach friction factor** $f$ entering both the steady-state pressure march ([`steady_state.py:214-217`](steady_state.md)) and the transient momentum RHS ([`transient_kernels.py:321, 564`](transient_kernels.md)):

$$
\Delta P_{\text{fric}, j} = \frac{f_j\,\Delta x}{2\,D\,\bar{\rho}_j\,A^2}\,\dot{m}_j\,|\dot{m}_j|
$$

Rather than solving the implicit Colebrook–White equation iteratively at every segment and RK45 sub-stage, `engine/friction.py` combines:
- Exact Hagen–Poiseuille laminar flow ($f = 64/\mathrm{Re}$) for $\mathrm{Re} < 2300$,
- S. E. Haaland's (1983) explicit turbulent approximation for $\mathrm{Re} \ge 2300$,
- Numba `@njit(cache=True)` compilation (`compute_haaland_vectorized`) to evaluate all $N-1$ spatial segments in compiled machine code without Python loop overhead.

### Callers Across the Repository

| Caller | Location | Arguments & Usage |
|---|---|---|
| `run_pipeline_simulation` | [`engine/simulation.py:454-457`](../../engine/simulation.py#L454-L457) | Builds `friction_func` once per simulation run; passes `sim_config.use_lru_cache` positionally into `use_cache` and forwards `roughness_multiplier`. |
| `calibrate_roughness` (CLI) | [`data_generation/cli.py:143`](../../data_generation/cli.py#L143) | Rebuilds `friction_func` at every candidate `pipeline_config.roughness` during bounded scalar optimization (`use_cache=False, verbose=False`). |

Cross-links: [README.md](README.md) · [simulation.md](simulation.md) · [transient_kernels.md](transient_kernels.md) · [steady_state.md](steady_state.md) · [properties.md](properties.md) · [data_structures.md](data_structures.md).

---

## Mathematical Formulation

### 1. Velocity, Reynolds Number, and Effective Relative Roughness

Given segment mass flow $\dot{m}$ $[\text{kg/s}]$, segment-average pressure $\bar{P}$ $[\text{Pa}]$, segment-average temperature $\bar{T}$ $[\text{K}]$, internal diameter $D$ $[\text{m}]$, cross-sectional area $A = \pi D^2/4$ $[\text{m}^2]$, nominal wall roughness $\varepsilon$ $[\text{m}]$, and scalar `roughness_multiplier` $k_\varepsilon$ (`friction.py:138-140, 173-180`):

$$
\frac{\varepsilon_{\text{eff}}}{D} = \frac{k_\varepsilon\,\varepsilon}{D}
$$

$$
\rho = \rho(\bar{P}, \bar{T}), \qquad \mu = \mu(\bar{P}, \bar{T}), \qquad v = \frac{\dot{m}}{\rho A}
$$

$$
\mathrm{Re} = \left|\frac{\rho\,v\,D}{\mu}\right| = \frac{|\dot{m}|\,D}{A\,\mu}
$$

Note that $\rho$ cancels algebraically out of $\mathrm{Re} = |\rho (\dot{m}/\rho A) D / \mu| = |\dot{m}| D / (A \mu)$, although the implementation explicitly computes `rho = rho_func(p, T)`, `v = m / (rho * A)`, and `Re = np.abs(rho * v * D / mu)` (`friction.py:173-180`; see Known Issues #3).

### 2. Piecewise Friction Correlation

In the production vectorized kernel `compute_haaland_vectorized` (`friction.py:84-101`):

$$
f(\mathrm{Re}, \varepsilon_{\text{eff}}/D) = \begin{cases}
0, & \mathrm{Re} < 10^{-3} \text{ or } \mathrm{Re}\text{ non-finite} \\[6pt]
\dfrac{64}{\mathrm{Re}}, & 10^{-3} \le \mathrm{Re} < 2300 \quad\text{(Hagen–Poiseuille laminar)} \\[10pt]
\left[-1.8\,\log_{10}\!\left(\left(\dfrac{\varepsilon_{\text{eff}}/D}{3.7}\right)^{1.11} + \dfrac{6.9}{\mathrm{Re}} + 10^{-30}\right)\right]^{-2}, & \mathrm{Re} \ge 2300 \quad\text{(Haaland turbulent)}
\end{cases}
$$

The regularization constant $10^{-30}$ (`friction.py:78, 99`) prevents $\log_{10}(0)$ if both $\varepsilon_{\text{eff}} = 0$ (hydraulically smooth pipe) and $\mathrm{Re} \to \infty$.

---

## Public and Internal Functions

### 1. `create_friction_factor_function` (`friction.py:103-190`)

```python
def create_friction_factor_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    use_cache: bool = True,
    verbose: bool = True,
    roughness_multiplier: float = 1.0
) -> Callable:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `pipeline_config` | `PipelineConfig` | SI (`m`, `m²`) | *required* | Reads `area`, `diameter`, and `roughness` (`friction.py:138-140`). |
| `fluid_config` | `FluidConfig` | `Pa·s` | *required* | Reads `viscosity_func` first; if `None`, falls back to constant `fluid_config.viscosity` (`friction.py:143-152`). |
| `rho_func` | `Callable` | `Pa, K -> kg/m³` | *required* | Density evaluator $\rho(P, T)$ accepting 1-D NumPy arrays. |
| `use_cache` | `bool` | — | `True` | Legacy parameter accepted for backward compatibility (`simulation.py:455` passes `sim_config.use_lru_cache`); **completely unused** inside the function body. |
| `verbose` | `bool` | — | `True` | When `True`, prints viscosity source (`NPZ lookup table` vs `constant viscosity`) and `"Using vectorized friction factor computation."` (`friction.py:146-161`). |
| `roughness_multiplier` | `float` | `-` | `1.0` | Multiplicative scaling factor $k_\varepsilon$ applied once at factory creation: `eps_D = (pipeline_config.roughness * roughness_multiplier) / D` (`:140`). Used by `data_generation` scenario perturbation (`roughness_multiplier` in `Scenario`). |

#### Step-by-Step Factory Setup & Nested Closures

1. **Geometry extraction (`:138-140`):** Captures `A = pipeline_config.area`, `D = pipeline_config.diameter`, and `eps_D = (pipeline_config.roughness * roughness_multiplier) / D` in closure scope.
2. **Viscosity dispatcher (`:143-158`):**
   - If `fluid_config.viscosity_func is not None` (the normal runtime path after `simulation.py:449` attaches the NPZ table interpolator), binds `mu_func = fluid_config.viscosity_func` (`:148`).
   - Otherwise binds `mu_const = fluid_config.viscosity` and defines nested fallback **`mu_func(P, T)` (`friction.py:153-158`)**, which converts `P = np.atleast_1d(P)`, fills an array with `mu_const` (`dtype=float`), and returns `float(result[0])` if `result.shape == (1,)` else `result`. *(Warning: if both `viscosity_func` and `viscosity` are `None`, `mu_func` produces an array of `NaN`s — see Known Issues #4.)*
3. **Returned closure — `friction_func(m, p, T)` (`friction.py:163-188`):**

| Closure Arg | Type | Units | Description |
|---|---|---|---|
| `m` | `float \| np.ndarray` | `kg/s` | Segment mass flow rate(s) (scalar in `steady_state.py:214`, array of length $N-1$ in `transient_kernels.py:564`). |
| `p` | `float \| np.ndarray` | `Pa` | Segment-average absolute pressure(s). |
| `T` | `float \| np.ndarray` | `K` | Segment-average temperature(s). |

   - Promotes `m`, `p`, `T` via `np.atleast_1d(...)` (`:169-171`).
   - Evaluates `rho = rho_func(p, T)` and `mu = mu_func(p, T)` (`:173-174`).
   - Computes `v = m / (rho * A)` and `Re = np.abs(rho * v * D / mu)` (`:177-180`).
   - Calls `f = compute_haaland_vectorized(Re, eps_D)` (`:183`).
   - Unpacks scalar `return float(f[0])` when `f.shape == (1,)` (including 1-element arrays!), else returns `f: np.ndarray` (`:186-188`).

---

### 2. `compute_haaland_vectorized` (`friction.py:84-101`, `@njit(cache=True)` at `:83`)

```python
@njit(cache=True)
def compute_haaland_vectorized(Re: np.ndarray, eps_D: float) -> np.ndarray:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `Re` | `np.ndarray` | `-` | *required* | 1-D array of non-negative Reynolds numbers. |
| `eps_D` | `float` | `-` | *required* | Dimensionless relative roughness $\varepsilon_{\text{eff}}/D$. |

- **Algorithm (`:89-101`):** Allocates `f = np.zeros_like(Re, dtype=np.float64)` and hoists `term1 = (eps_D / 3.7)**1.11` outside the loop. Loops `i` over `range(len(Re))`:
  - If `r >= 1e-3 and np.isfinite(r)`:
    - If `r < 2300.0`: `f[i] = 64.0 / r`
    - Else: `f_inv_sqrt = -1.8 * np.log10(term1 + 6.9 / r + 1e-30); f[i] = (1.0 / f_inv_sqrt)**2`
  - Otherwise leaves `f[i] = 0.0`.
- **Returns:** `f: np.ndarray` (`dtype=np.float64`) of the same shape as `Re`.

---

### 3. `haaland_friction_factor` (`friction.py:28-81`, `@njit(cache=True)` at `:27`)

```python
@njit(cache=True)
def haaland_friction_factor(Re: float, eps_D: float) -> float:
```

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `Re` | `float` | `-` | *required* | Scalar Reynolds number. |
| `eps_D` | `float` | `-` | *required* | Dimensionless relative roughness $\varepsilon/D$. |

- **Returns:** Scalar Darcy friction factor `float`.
- **Difference from `compute_haaland_vectorized` & Dead-Code Status:** `haaland_friction_factor` is **never called anywhere in the repository** (superseded by `compute_haaland_vectorized`). Crucially, unlike `compute_haaland_vectorized`, `haaland_friction_factor` has **no lower-bound guard at `Re < 1e-3`**: for `Re == 0.0`, `if Re < 2300: return 64.0 / Re` executes `64.0 / 0.0` (raising `ZeroDivisionError` in Numba / returning `inf` in float division), and for `Re < 0` it returns a **negative** friction factor!

---

## Configuration Keys Consumed

| Dataclass / Arg | Field | JSON Key (`simulation_config.json`) | Shipped Value | Notes |
|---|---|---|---|---|
| `PipelineConfig` | `diameter` | `"diameter"` | `1.2192` m | Used in $A = \pi D^2/4$, $\varepsilon/D$, and $\mathrm{Re}$. |
| `PipelineConfig` | `roughness` | `"roughness"` | `7.47e-5` m (`0.0747` mm) | Calibrated from SCADA steady-state matching (`ss_results.optimal_roughness_mm = 0.07467`). Gives $\varepsilon/D = 6.127\times 10^{-5}$. |
| `FluidConfig` | `viscosity_func` | *(populated from `"pvt_file"`)* | NPZ bilinear lookup ($\mu \approx 1.29\times 10^{-5}\ \text{Pa}\cdot\text{s}$) | Preferred over constant `FluidConfig.viscosity`. |
| `SimulationConfig` | `use_lru_cache` | `"use_lru_cache"` | `true` | Passed to `use_cache`, which is ignored. |
| `run_pipeline_simulation` | `roughness_multiplier` | *(scenario override in `data_generation`)* | `1.0` | Scales `pipeline_config.roughness`. |

---

## Worked Example (Verified with `./venv/bin/python`)

Evaluating both `compute_haaland_vectorized` across all flow regimes and `create_friction_factor_function` at Inlet–Outlet operating conditions (`D = 1.2192` m, $\varepsilon = 7.47\times 10^{-5}$ m, $\dot{m} = 113.3$ kg/s, $\bar{P} = 68$ bar abs, $\bar{T} = 305$ K):

```python
import json, numpy as np, pandas as pd
from engine.data_structures import DataFilesConfig, PipelineConfig, FluidConfig
from engine.properties import create_property_functions_from_npz
from engine.friction import compute_haaland_vectorized, create_friction_factor_function

with open("configs/simulation_config.json") as f:
    cfg = json.load(f)

files = DataFilesConfig(pvt_lookup_file=cfg["pvt_file"], elevation_file=cfg["elevation_file"])
pipe = PipelineConfig(
    length=450085.0,
    diameter=cfg["diameter"],
    roughness=cfg["roughness"],
    elevation_change=0.0,
    n_nodes=cfg["n_nodes"],
)
fluid = FluidConfig(name=cfg["fluid_name"])
rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
fluid.viscosity_func = mu_fn

eps_D = pipe.roughness / pipe.diameter  # 6.1269685e-05
re_samples = np.array([0.0, 5e-4, 1e-3, 100.0, 2299.9, 2300.0, 1e7])
print("Re samples:", re_samples)
print("f(Re):     ", np.round(compute_haaland_vectorized(re_samples, eps_D), 6))

fric_fn = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)
print("f(113.3 kg/s, 6.8e6 Pa, 305 K) =", round(fric_fn(113.3, 6.8e6, 305.0), 6))
```

Verified output:
```text
Re samples: [0.0000e+00 5.0000e-04 1.0000e-03 1.0000e+02 2.2999e+03 2.3000e+03 1.0000e+07]
f(Re):      [0.0000e+00 0.0000e+00 6.4000e+04 6.4000e-01 2.7827e-02 4.8519e-02 1.1198e-02]
f(113.3 kg/s, 6.8e6 Pa, 305 K) = 0.011219
```
At Inlet–Outlet nominal flow ($\dot{m} = 113.3\ \text{kg/s}$, $\mu \approx 1.28\times 10^{-5}\ \text{Pa}\cdot\text{s}$), $\mathrm{Re} = \dot{m} D / (A \mu) \approx 9.25\times 10^6$ (deeply turbulent) and $f \approx 0.01122$.

---

## Edge Cases, Invariants, and Known Bugs

1. **Two step discontinuities in $f(\mathrm{Re})$ (`friction.py:94-100`):**
   - **At $\mathrm{Re} = 2300$ (laminar–turbulent switch, no cubic/transitional blending):** $f$ jumps upward by $+74\%$ from $64/2300 = 0.027826$ at $\mathrm{Re} = 2300^-$ to $0.048519$ at $\mathrm{Re} = 2300^+$ (for $\varepsilon/D = 6.13\times 10^{-5}$). If a shut-in or flow-reversal transient crosses $\mathrm{Re} = 2300$ (roughly $|\dot{m}| \approx 0.028\ \text{kg/s}$ in the 48-in Inlet–Outlet line), the non-smooth RHS forces adaptive RK45 step rejections.
   - **At $\mathrm{Re} = 10^{-3}$ (low-flow cutoff):** $f$ jumps from $0.0$ at $\mathrm{Re} < 10^{-3}$ to $64/10^{-3} = 64000$ at $\mathrm{Re} = 10^{-3}$. However, because the momentum equation multiplies $f$ by $\dot{m}|\dot{m}| \propto \mathrm{Re}^2$, the physical friction pressure drop $\Delta P_{\text{fric}} \propto f\,\mathrm{Re}^2$ is continuous up to $O(10^{-3})$ ($\approx 64 \times 10^{-3}$ scaled units, i.e. $< 10^{-9}\ \text{Pa}$), and for $\mathrm{Re} < 10^{-3}$ acoustic waves are completely undamped by wall friction.
2. **Negative `eps_D` causes `NaN` in Numba (`friction.py:69, 90`):**
   `(eps_D / 3.7)**1.11` raises a negative base to a non-integer float exponent `1.11`, evaluating to `NaN` if `roughness < 0` or `roughness_multiplier < 0`.
3. **Redundant `rho_func` evaluation on every ODE stage (`friction.py:173` vs `transient_kernels.py:563-564`):**
   In `transient_kernels.rhs`, `rho_values = rho_func(p_avg_segments, T_avg_segments)` is computed immediately before `f_values = friction_func(m, p_avg_segments, T_avg_segments)`. Inside `friction_func`, `rho = rho_func(p, T)` is computed a **second time** solely to form `v = m / (rho * A)` and then immediately multiply `rho` back in `Re = np.abs(rho * v * D / mu)`! Using `Re = np.abs(m) * D / (A * mu)` would eliminate `rho_func` from `friction.py` completely (and save one 2-D table lookup per RHS call).
4. **Silent `f = 0.0` (frictionless segment) when `mu` is `NaN` or `None` (`friction.py:94, 152-155, 180-183`) — Verified Bug:**
   - **Shipped NPZ two-phase `NaN`s:** The shipped mixture table contains 418 `NaN` cells in `viscosity_grid` ($P \in [11.1, 100]\ \text{bar}$, $T \le 288.78\ \text{K}$; see [`properties.md`](properties.md)). Whenever segment $(\bar{P}, \bar{T})$ enters a cell touching that region (for instance, `P = 39 bar, T = 291.01 K` during a depressurization), `mu_func` returns `nan`, `Re` becomes `nan`, and `if r >= 1e-3 and np.isfinite(r):` (`:94`) evaluates to `False`, silently setting `f[i] = 0.0` (zero friction loss) for that segment!
   - **Uninitialized `FluidConfig`:** `FluidConfig(name=...)` defaults both `viscosity=None` and `viscosity_func=None` (`data_structures.py:121-122`). Calling `create_friction_factor_function` before setting either field makes `np.full_like(P, None, dtype=float)` fill an array of `np.nan`, again silently returning `f = 0.0` everywhere without raising an exception.
5. **1-element 1-D array unpacked to Python `float` (`friction.py:186-188`):**
   `if f.shape == (1,): return float(f[0])` means a pipeline configured with `n_nodes = 2` (`nM = 1` segment) causes `friction_func(m, p_avg, T_avg)` to return a Python `float` instead of a 1-element `np.ndarray`, which crashes `compute_momentum_derivatives` (`@njit` expects `f_values: np.ndarray` and indexes `f_values[i]` at `transient_kernels.py:295`) with a Numba `TypingError`! Thus `n_nodes >= 3` is an implicit invariant of the engine.

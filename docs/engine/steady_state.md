---
id: REF-ENGINE-STEADY-STATE
title: "Steady-State Initialization (engine/steady_state.py)"
type: theory
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/theory
  - pipetwin/architecture
aliases:
  - "Engine Steady State"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/steady_state.py"
---

# Steady-State Initialization (`engine/steady_state.py`)

Source: [`engine/steady_state.py`](../../engine/steady_state.py) (316 lines).

## Purpose and Architectural Role

Before `scipy.integrate.solve_ivp` advances the transient conservation equations in [`simulation.py`](simulation.md), the state vector $y(0) = [P_0, \dots, P_{N-1}, \dot{m}_0, \dots, \dot{m}_{N-2}]$ must satisfy spatial momentum balance at $t = 0$. Supplying an unbalanced initial pressure profile produces an artificial acoustic shockwave on the first time step that stalls adaptive step control.

`engine/steady_state.py` solves the 1-D steady-state compressible pipe flow problem ($\partial/\partial t = 0$, spatially uniform mass flow $\dot{m}$) in two modes:

1. **Pressure–Pressure BVP (`fixed_mass_flow=False`, default):** Given upstream pressure $P_{\text{in}}$ (Inlet) and target downstream pressure $P_{\text{out,target}}$ (Outlet), find the unique non-negative steady mass flow rate $\dot{m}^* \ge 0$ whose forward-marched pressure profile satisfies $P_{N-1}(\dot{m}^*) = P_{\text{out,target}}$, and mutate `operating_cond.mass_flow = m_solution` in place.
2. **Fixed-Flow IVP (`fixed_mass_flow=True`):** Given $P_{\text{in}}$ and a prescribed $\dot{m} = \text{operating\_cond.mass\_flow}$, march the pressure profile from inlet to outlet once and mutate `operating_cond.p_outlet = p_steady[-1]` in place.

### Callers Across the Repository

| Caller | Location | Mode & Usage |
|---|---|---|
| `run_pipeline_simulation` | [`engine/simulation.py:466`](../../engine/simulation.py#L466-L469) | Pre-transient initialization (`fixed_mass_flow` forwarded from caller; `False` by default and in `runner.py`). |
| `calibrate_roughness` (CLI) & `tests/test_steady_state_matching.py` | [`data_generation/cli.py:156`](../../data_generation/cli.py#L156) | Roughness calibration via `scipy.optimize.minimize_scalar` against measured SCADA mass flow (`fixed_mass_flow=False`). |

Cross-links: [README.md](README.md) · [simulation.md](simulation.md) · [transient_kernels.md](transient_kernels.md) · [friction.md](friction.md) · [properties.md](properties.md) · [data_structures.md](data_structures.md).

---

## Governing Equations

At steady state ($\partial P/\partial t = 0$, $\partial \dot{m}/\partial t = 0$), mass conservation reduces to spatially uniform mass flow $\dot{m}_0 = \dot{m}_1 = \dots = \dot{m}_{N-2} = \dot{m}$. Setting the discrete segment momentum derivative in [`transient_kernels.py:359`](../../engine/transient_kernels.py#L359) to zero (which omits the convective inertia term $\partial(\dot{m}^2/\rho A)/\partial x$) yields the segment pressure drop from node $i-1$ to node $i$ ($i = 1, \dots, N-1$):

$$
P_i = P_{i-1} + \Delta P_{\text{fric}, i-1} + \Delta P_{\text{grav}, i-1}
$$

with Darcy–Weisbach friction loss and hydrostatic head (`steady_state.py:217-220`):

$$
\Delta P_{\text{fric}, i-1} = -\frac{f_{i-1}}{2 D}\,\bar{\rho}_{i-1}\,v_{i-1}^2\,\Delta x_{i-1}, \qquad v_{i-1} = \frac{\dot{m}}{\bar{\rho}_{i-1} A}
$$

$$
\Delta P_{\text{grav}, i-1} = -\bar{\rho}_{i-1}\,g\,\Delta z_{i-1}
$$

where:
- $D$ is internal diameter $[\text{m}]$, $A = \pi D^2/4$ is cross-sectional area $[\text{m}^2]$,
- $\Delta x_{i-1}$ is segment length $[\text{m}]$ (`pipeline_config.dx`),
- $\Delta z_{i-1} = z_i - z_{i-1}$ is segment elevation change $[\text{m}]$ ($\Delta z > 0$ uphill $\implies$ pressure loss),
- $g = 9.80665\ \text{m/s}^2$ is standard gravity,
- $\bar{T}_{i-1} = \tfrac{1}{2}(T_{i-1} + T_i)$ is the segment-mean temperature $[\text{K}]$ from the PCHIP shape profile ([`properties.py:106`](properties.md)),
- $\bar{P}_{i-1} = \tfrac{1}{2}(P_{i-1} + P_i)$ is the segment-mean pressure $[\text{Pa}]$ resolved via local fixed-point iteration,
- $\bar{\rho}_{i-1} = \rho(\bar{P}_{i-1}, \bar{T}_{i-1})$ $[\text{kg/m}^3]$ and $f_{i-1} = f(\dot{m}, \bar{P}_{i-1}, \bar{T}_{i-1})$ $[-]$ ([`friction.py:163`](friction.md)).

> **Consistency invariant:** Because $\dot{m} \ge 0$ in `solve_steady_state`, $\rho v^2 = \dot{m}^2/(\rho A^2) = \dot{m}|\dot{m}|/(\rho A^2)$, matching `compute_momentum_derivatives` (`transient_kernels.py:321`) to machine precision once the fixed-point iteration on $\bar{P}_{i-1}$ converges.

For the pressure–pressure BVP (`fixed_mass_flow=False`), the scalar root-finding residual is (`steady_state.py:228-233`):

$$
R(\dot{m}) = P_{N-1}(\dot{m}) - P_{\text{out,target}} = 0
$$

---

## Public and Internal Functions

### 1. `solve_steady_state` (`steady_state.py:110-316`)

```python
def solve_steady_state(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    rho_func: Callable,
    friction_func: Callable,
    g: float = 9.80665,
    fixed_mass_flow: bool = False
) -> np.ndarray:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `pipeline_config` | `PipelineConfig` | SI (`m`, `-`) | *required* | Pipeline geometry; reads `n_nodes`, `area`, `dx`, `dz`, `diameter`, `length` (`steady_state.py:170-175`). |
| `fluid_config` | `FluidConfig` | — | *required* | Accepted for interface uniformity; **unused** inside `solve_steady_state` (viscosity is already bound inside `friction_func`). |
| `operating_cond` | `OperatingConditions` | SI (`kg/s`, `Pa`, `K`) | *required* | Reads `mass_flow`, `p_inlet`, `p_outlet`, `T_inlet`, `T_outlet` (`steady_state.py:177-181`). **Mutated in place** (see Returns & Side Effects). |
| `rho_func` | `Callable[[float, float], float]` | `Pa, K -> kg/m³` | *required* | Real-gas density evaluator $\rho(P, T)$, typically from `create_property_functions_from_npz`. |
| `friction_func` | `Callable[[float, float, float], float]` | `kg/s, Pa, K -> -` | *required* | Darcy friction factor evaluator $f(\dot{m}, P, T)$ from `create_friction_factor_function`. |
| `g` | `float` | `m/s²` | `9.80665` | Gravitational acceleration constant. |
| `fixed_mass_flow` | `bool` | — | `False` | If `True`, marches once at `operating_cond.mass_flow` without root-finding; if `False`, solves $R(\dot{m}) = 0$ for $\dot{m}$. |

#### Returns and Side Effects

- **Returns:** `p_steady: np.ndarray` of shape `(N,)` (`dtype=float64`), steady-state nodal absolute pressures $[\text{Pa}]$ with `p_steady[0] == operating_cond.p_inlet`.
- **In-place mutations:**
  - When `fixed_mass_flow=False`: sets `operating_cond.mass_flow = float(m_solution)` (`steady_state.py:313`).
  - When `fixed_mass_flow=True`: sets `operating_cond.p_outlet = float(p_steady[-1])` (`steady_state.py:240`).
- **Stdout:** Prints one summary line (`✓ Steady-state solved: ...` at `:314` or `✓ Steady-state (fixed flow): ...` at `:241`).
- **Exceptions:** Raises `RuntimeError` if pressures become non-finite (`:239`, `:311`) or if neither bracketing nor fallback bounded minimization achieves $|R(\dot{m})| \le \text{tol\_pa}$ (`:297-307`).

#### Step-by-Step Algorithm

1. **Spatial & thermal setup (`steady_state.py:183-184`):** Construct `x_nodes = np.linspace(0, L, N)` and evaluate the steady nodal temperature array `T_nodes_ss = temperature_profile(x_nodes, 0, L, T_in, T_out)`.
2. **Fixed-flow shortcut (`steady_state.py:235-242`):** If `fixed_mass_flow=True`, evaluate `p_steady = pressure_profile_for_mass(float(m_flow_guess))`. Verify all entries are finite (else `RuntimeError`), overwrite `operating_cond.p_outlet = float(p_steady[-1])`, print summary, and return `p_steady`.
3. **Candidate search bounds (`steady_state.py:244-245`):** Compute positive flow bounds from `m_flow_guess`:
   $$
   \dot{m}_{\min} = \max\!\bigl(10^{-6},\ 10^{-3}\max(1.0, |\dot{m}_{\text{guess}}|)\bigr), \qquad
   \dot{m}_{\max} = \max\!\bigl(10^{3},\ \max(10.0, 100\,|\dot{m}_{\text{guess}}|)\bigr)
   $$
4. **Coarse 300-point bracketing grid (`steady_state.py:248-271`):** Evaluate `downstream_pressure_residual(mm)` on `m_grid = np.linspace(m_min_candidate, m_max_candidate, 300)`. Scan from $i = 0$ to $298$ for the first adjacent finite pair with exact zero `r1 == 0.0` or sign change `r1 * r2 < 0` to set `[m_low, m_high]`.
5. **Brent's root finder (`steady_state.py:272-276`):** If a bracket was found (note: even if `r1 == 0.0` broke out of the loop without setting `m_low`, see Known Issues #2), run `scipy.optimize.brentq(downstream_pressure_residual, m_low, m_high, xtol=1e-6, maxiter=200)`. On `ValueError`, set `bracket_found = False`.
6. **Fallback bounded scalar minimization (`steady_state.py:278-307`):** If no sign-change bracket succeeded, run `scipy.optimize.minimize_scalar(lambda mm: abs(downstream_pressure_residual(mm)), bounds=(m_min_candidate, m_max_candidate), method='bounded', options={'maxiter': 200})`. Accept `res.x` only if:
   $$
   |R(\dot{m}^*)| \le \max\!\bigl(100\ \text{Pa},\ 10^{-4}\,|P_{\text{out,target}}|\bigr)
   $$
   Otherwise raise `RuntimeError` (`steady_state.py:295-307`).
7. **Final profile & mutation (`steady_state.py:309-316`):** Re-compute `p_steady = pressure_profile_for_mass(m_solution)`, check `np.all(np.isfinite(p_steady))`, mutate `operating_cond.mass_flow = float(m_solution)`, and return `p_steady`.

---

### 2. Nested Helper: `pressure_profile_for_mass` (`steady_state.py:186-226`)

Defined inside `solve_steady_state`, closing over `N, p_in, T_nodes_ss, rho_func, friction_func, dz, dx, A, D, g`.

```python
def pressure_profile_for_mass(m_try: float) -> np.ndarray:
```

| Parameter | Type | Units | Description |
|---|---|---|---|
| `m_try` | `float` | `kg/s` | Candidate non-negative steady mass flow rate. |

- **Guard (`:188-189`):** If `not np.isfinite(m_try) or m_try < 0`, returns `np.full(N, np.nan)`.
- **Spatial march with 4-step Picard iteration (`:194-225`):** Sets `p_profile[0] = p_in`. For each node $i = 1, \dots, N-1$:
  1. Sets `p_prev = p_profile[i - 1]`, `T_avg = 0.5 * (T_nodes_ss[i - 1] + T_nodes_ss[i])`, and initial midpoint pressure guess `p_avg_guess = p_prev`.
  2. Executes **4 fixed-point iterations** (`for _ in range(4):` at `:201`):
     - Evaluates `rho_avg = rho_func(p_avg_guess, T_avg)`; returns `np.full(N, np.nan)` on exception or if `rho_avg <= 0` or non-finite (`:202-209`).
     - Extracts segment `dz_i` (supports length $N-1$ sequence or scalar) and `dx_i` (supports scalar or length $N-1$ sequence) (`:211-212`).
     - Evaluates `f = friction_func(m_try, p_avg_guess, T_avg)` and velocity `v = m_try / (rho_avg * A)` (`:214-215`).
     - Updates `p_current = p_prev - (f / (2*D)) * rho_avg * v**2 * dx_i - rho_avg * g * dz_i` and refines `p_avg_guess = 0.5 * (p_prev + p_current)` (`:217-222`).
  3. Stores `p_profile[i] = p_current`.

---

### 3. Nested Helper: `downstream_pressure_residual` (`steady_state.py:228-233`)

Defined inside `solve_steady_state`, closing over `pressure_profile_for_mass` and `p_out_target`.

```python
def downstream_pressure_residual(m_try: float) -> float:
```

| Parameter | Type | Units | Description |
|---|---|---|---|
| `m_try` | `float` | `kg/s` | Candidate mass flow rate evaluated by grid search, `brentq`, or `minimize_scalar`. |

- Calls `p_profile = pressure_profile_for_mass(m_try)`.
- If any element of `p_profile` is non-finite (`NaN`/`Inf`), returns penalty `+1e8` when `m_try > 0` else `-1e8` (`:231-232`). Note the sign bug documented under Known Issues #1!
- Otherwise returns `p_profile[-1] - p_out_target` $[\text{Pa}]$ (`:233`).

---

### 4. `compute_pressure_profile_marching` (`steady_state.py:33-108`, `@njit(cache=True)` at `:32`)

```python
@njit(cache=True)
def compute_pressure_profile_marching(
    p_in: float,
    m_try: float,
    T_nodes_ss: np.ndarray,
    dz_array: np.ndarray,
    rho_values: np.ndarray,
    f_values: np.ndarray,
    A: float,
    D: float,
    dx: float,
    g: float = 9.80665
) -> np.ndarray:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `p_in` | `float` | `Pa` | *required* | Inlet boundary pressure $P_0$. |
| `m_try` | `float` | `kg/s` | *required* | Trial mass flow rate. |
| `T_nodes_ss` | `np.ndarray` | `K` | *required* | Nodal temperatures of length $N$ (used **only** for `N = len(T_nodes_ss)` at `:86`). |
| `dz_array` | `np.ndarray` | `m` | *required* | Segment elevation differences of length $N-1$. |
| `rho_values` | `np.ndarray` | `kg/m³` | *required* | Pre-computed segment densities of length $N-1$. |
| `f_values` | `np.ndarray` | `-` | *required* | Pre-computed segment Darcy friction factors of length $N-1$. |
| `A` | `float` | `m²` | *required* | Pipe internal cross-sectional area. |
| `D` | `float` | `m` | *required* | Pipe internal diameter. |
| `dx` | `float` | `m` | *required* | Uniform segment length. |
| `g` | `float` | `m/s²` | `9.80665` | Gravitational acceleration. |

- **Returns:** `p_profile: np.ndarray` of shape `(N,)` $[\text{Pa}]$. If `rho_values[i-1] <= 0` or non-finite, sets `p_profile[i] = np.nan` and `continue`s (`:96-98`), causing `p_profile[i+1:]` to propagate `NaN`.
- **Status — Dead Code:** Despite its docstring claiming it is called repeatedly by `scipy.optimize.brentq` (`:48-50`), `compute_pressure_profile_marching` is **never called anywhere in the repository** (verified via repo-wide grep). `solve_steady_state` uses the Python closure `pressure_profile_for_mass` instead because $\rho$ and $f$ depend on the local pressure being marched. Furthermore, `dp_friction = -f / (2.0 * D) * rho_avg * v**2 * dx` (`:103`) uses `v**2` rather than `v * abs(v)`, which would give the wrong sign if ever called with `m_try < 0`.

---

## Configuration Keys Consumed

`steady_state.py` consumes dataclass fields populated from [`configs/simulation_config.json`](../../configs/simulation_config.json) (or YAML overrides in `data_generation/`):

| Dataclass | Field | JSON Key (`simulation_config.json`) | Shipped Value | Role in `solve_steady_state` |
|---|---|---|---|---|
| `PipelineConfig` | `length` | *(derived from `elevation_file` max `x`, or `450085.0` m default)* | `450085.0` m | Thermal coordinate span $[0, L]$ and `dx`. |
| `PipelineConfig` | `diameter` | `"diameter"` | `1.2192` m (48 in) | $D$ and $A = \pi D^2/4$. |
| `PipelineConfig` | `n_nodes` | `"n_nodes"` | `40` | Grid size $N$ ($39$ segments, $\Delta x \approx 11540.6\ \text{m}$). |
| `PipelineConfig` | `dz` (`dz_array`) | `"elevation_file"` (`data/elevation_profile.csv`) | 39-element array ($\sum \Delta z = +289\ \text{m}$) | Hydrostatic head $-\bar{\rho} g \Delta z_i$. |
| `OperatingConditions` | `mass_flow` | *(caller / scenario `mass_flow`)* | `113.3` kg/s | Initial guess for bracket scaling (overwritten in BVP mode) or fixed flow rate (`fixed_mass_flow=True`). |
| `OperatingConditions` | `p_inlet` | `"p_inlet"` | `7106325.0` Pa (`70.05` barg) | Upstream boundary condition $P_0$. |
| `OperatingConditions` | `p_outlet` | `"p_outlet"` | `6578325.0` Pa (`64.77` barg) | Downstream BVP target $P_{\text{out,target}}$ (overwritten in `fixed_mass_flow=True` mode). |
| `OperatingConditions` | `T_inlet` | `"T_inlet"` | `319.15` K (`46.0` °C) | Upstream temperature $T_0$. |
| `OperatingConditions` | `T_outlet` | `"T_outlet"` | `291.01` K (`17.86` °C) | Downstream temperature $T_{N-1}$. |

---

## Worked Example (Verified with `./venv/bin/python`)

Solving both BVP mode (`fixed_mass_flow=False`) and fixed-flow mode (`fixed_mass_flow=True`) on the shipped Inlet–Outlet configuration (`configs/simulation_config.json`):

```python
import json, pandas as pd
from engine.data_structures import DataFilesConfig, PipelineConfig, FluidConfig, OperatingConditions
from engine.properties import load_elevation_profile, create_property_functions_from_npz
from engine.friction import create_friction_factor_function
from engine.steady_state import solve_steady_state

with open("configs/simulation_config.json") as f:
    cfg = json.load(f)

df_elev = pd.read_csv(cfg["elevation_file"])
files = DataFilesConfig(pvt_lookup_file=cfg["pvt_file"], elevation_file=cfg["elevation_file"])
pipe = PipelineConfig(
    length=float(df_elev["x"].max()),
    diameter=cfg["diameter"],
    roughness=cfg["roughness"],
    elevation_change=0.0,
    n_nodes=cfg["n_nodes"],
)
pipe.dz_array = load_elevation_profile(files, pipe)

fluid = FluidConfig(name=cfg["fluid_name"])
rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
fluid.viscosity_func = mu_fn
fric_fn = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)

# 1. Pressure-Pressure BVP (solves for mass_flow given p_inlet & p_outlet)
op_bvp = OperatingConditions(
    mass_flow=100.0,  # initial guess only
    p_inlet=cfg["p_inlet"],
    p_outlet=cfg["p_outlet"],
    T_inlet=cfg["T_inlet"],
    T_outlet=cfg["T_outlet"],
)
p_ss = solve_steady_state(pipe, fluid, op_bvp, rho_fn, fric_fn, fixed_mass_flow=False)
print(f"Solved m_dot = {op_bvp.mass_flow:.6f} kg/s, P_out residual = {p_ss[-1] - cfg['p_outlet']:.2e} Pa")

# 2. Fixed-Flow IVP (marches pressure given mass_flow = 113.3 kg/s)
op_fix = OperatingConditions(
    mass_flow=113.3,
    p_inlet=cfg["p_inlet"],
    p_outlet=0.0,     # overwritten in-place
    T_inlet=cfg["T_inlet"],
    T_outlet=cfg["T_outlet"],
)
p_fix = solve_steady_state(pipe, fluid, op_fix, rho_fn, fric_fn, fixed_mass_flow=True)
print(f"Marched P_out = {op_fix.p_outlet:.2f} Pa ({op_fix.p_outlet/1e5 - 1.01325:.4f} barg)")
```

Verified output:
```text
  ✓ Steady-state solved: ṁ = 113.30 kg/s | P: 71.1→65.8 bar
Solved m_dot = 113.299795 kg/s, P_out residual = 4.09e-05 Pa
  ✓ Steady-state (fixed flow): ṁ = 113.30 kg/s | P: 71.1→65.8 bar
Marched P_out = 6578323.62 Pa (64.7700 barg)
```

---

## Edge Cases, Invariants, and Known Bugs

1. **Inverted penalty sign on non-finite march (`steady_state.py:231-232`) — Bug:**
   When `m_try > 0` is so large that frictional pressure drop drives $P_i \le 0$ (or causes non-finite $\rho$, though note `bilinear_interp_2d_uniform` clamps $P$ at $P_{\min} = 1\ \text{bar} > 0$, so $\rho$ stays positive unless `rho_func` is a custom callable that fails for $P \le 0$), `downstream_pressure_residual` returns `+1e8` for `m_try > 0`. Physically, at small $\dot{m}$, $P_{N-1}(\dot{m}) > P_{\text{out,target}} \implies R(\dot{m}) > 0$, while at large $\dot{m}$, $P_{N-1}(\dot{m}) \ll P_{\text{out,target}} \implies R(\dot{m}) < 0$. Returning `+1e8` at high $\dot{m}$ flips $R$ back to positive, creating a **spurious sign-change root** across the failure boundary if `rho_func` ever returns `NaN`/$\le 0$ at negative pressures! With the NPZ lookup table (`properties.py`), $P < P_{\min}$ is clamped to $1\ \text{bar}$ (`rho > 0`), so `p_profile` remains finite (even if negative in Pa) and $R(\dot{m}) < 0$ is preserved cleanly.
2. **`UnboundLocalError` if grid hits exact zero (`steady_state.py:262-274`) — Bug:**
   In the bracketing loop, if `r1 == 0.0` at `:262`, the code sets `m_solution = m_grid[i]`, `bracket_found = True`, and `break`s **without defining `m_low` or `m_high`**. Immediately afterward at `:272-274`, `if bracket_found:` unconditionally calls `brentq(downstream_pressure_residual, m_low, m_high, ...)`, which raises `UnboundLocalError: cannot access local variable 'm_low'`. In floating-point practice `r1 == 0.0` almost never triggers.
3. **No reverse or zero flow (`steady_state.py:188, 244`):**
   `m_try < 0` returns `NaN`, and `m_min_candidate >= 1e-6` (or `0.001 * abs(m_flow_guess)` when `abs(m_flow_guess) > 1`, e.g., `0.1133 kg/s` for a `113.3 kg/s` guess). Very low steady flows below $0.001\,|\dot{m}_{\text{guess}}|$ cannot be bracketed and fall back to `minimize_scalar` on `[m_min_candidate, m_max_candidate]`. If $P_{\text{in}} - \bar{\rho} g \Delta z_{\text{total}} < P_{\text{out,target}}$ (e.g., uphill static head already exceeds $P_{\text{in}} - P_{\text{out,target}}$), no $\dot{m} \ge 0$ can reach $P_{\text{out,target}}$ and `RuntimeError` is raised (`:297`).
4. **Silent caller mutation (`steady_state.py:240, 313`):**
   `operating_cond` is mutated in place (`mass_flow` or `p_outlet`). Callers reusing an `OperatingConditions` instance across sweeps (such as roughness optimization loops) must instantiate a fresh object per evaluation or reset `mass_flow`.
5. **Fixed 4 Picard iterations (`steady_state.py:201`):**
   `pressure_profile_for_mass` runs a fixed 4 iterations per spatial step with no convergence check. Over $\Delta x \approx 11.5\ \text{km}$ at $\sim 70\ \text{bar}$, $\Delta P_{\text{seg}} \approx 0.14\ \text{bar}$ ($\sim 0.2\%$ of $P$), so 4 Picard iterations converge to $< 10^{-10}\ \text{Pa}$.
6. **Redundant import (`steady_state.py:30, 168`):**
   `minimize_scalar` is imported both at module top level (`:30`) and locally inside `solve_steady_state` (`:168`); `m_best_guess` at `:282` is computed and never used.

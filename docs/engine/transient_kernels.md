---
id: REF-ENGINE-TRANSIENT-KERNELS
title: "engine/transient_kernels.py — Semi-Discrete ODE Right-Hand Side & Numba Kernels"
type: theory
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/theory
  - pipetwin/architecture
aliases:
  - "Engine Transient Kernels"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/transient_kernels.py"
---

# `engine/transient_kernels.py` — Semi-Discrete ODE Right-Hand Side & Numba Kernels

**Source:** [engine/transient_kernels.py](../../engine/transient_kernels.py) (587 lines)

## 1. Purpose & Architectural Role

`engine/transient_kernels.py` implements the inner physics core of the 1-D transient compressible gas pipeline simulator. Using the **Method of Lines (MoL)** on a uniform 1-D staggered spatial grid, it converts the partial differential equations (PDEs) of mass and momentum conservation into a coupled system of $2N - 1$ ordinary differential equations (ODEs):

$$\frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y})$$

To sustain fast single-scenario execution and bulk synthetic trajectory generation, the inner spatial loops for mass conservation, momentum conservation, and post-simulation line-pack integration are compiled to native machine code with Numba (`@njit(cache=True)`). High-level factory functions (`create_capacitance_function`, `create_rhs_function`) bind pipeline geometry, boundary condition callables, learned spatial temperature shapes, and PVT lookup closures into the `rhs(t, y)` callable consumed by `scipy.integrate.solve_ivp` in [simulation.md](simulation.md).

---

## 2. Staggered Grid Topology & State Vector Layout

The pipeline of total length $L$ (`PipelineConfig.length`) is discretized into $N$ (`PipelineConfig.n_nodes`) pressure/temperature nodes separated by $N - 1$ uniform momentum segments of length:

$$\Delta x = \frac{L}{N - 1}$$

(`PipelineConfig.dx`, [data_structures.py#L87-L92](../../engine/data_structures.py#L87-L92)).

```
Inlet BC                                                                Outlet BC
m_in(t), T_in(t)                                                     m_out(t), T_out(t)
   │                                                                        │
   ▼                                                                        ▼
  (P_0, T_0) ──[ m_0, Δz_0 ]──► (P_1, T_1) ──[ m_1, Δz_1 ]──► ... ──[ m_{N-2}, Δz_{N-2} ]──► (P_{N-1}, T_{N-1})
  x_0 = 0                       x_1 = Δx                                                      x_{N-1} = L
  |◄─── C_0 ───►|               |◄─── C_1 ───►|                                               |◄── C_{N-1} ──►|
```

- **Nodal variables** ($i \in \{0, \dots, N-1\}$, position $x_i = i\,\Delta x$):
  - Absolute pressure $P_i(t)$ [Pa]
  - Gas temperature $T_i(t)$ [K] (prescribed algebraically, not an ODE state)
  - Control-volume fluid capacitance $C_i(P_i, T_i)$ [kg/Pa]
- **Segment variables** ($j \in \{0, \dots, N-2\}$, midpoint $x_{j+1/2} = (j + \tfrac{1}{2})\Delta x$ connecting nodes $j$ and $j+1$):
  - Segment mass flow rate $m_j(t)$ [kg/s] (positive from Inlet toward Outlet)
  - Elevation change $\Delta z_j = z_{j+1} - z_j$ [m] (`dz_array[j]`, positive uphill)
  - Segment-averaged pressure $\bar{P}_j = \tfrac{1}{2}(P_j + P_{j+1})$, temperature $\bar{T}_j = \tfrac{1}{2}(T_j + T_{j+1})$, density $\bar{\rho}_j = \rho(\bar{P}_j, \bar{T}_j)$, and Darcy friction factor $f_j = f(m_j, \bar{P}_j, \bar{T}_j)$

### State Vector Organization ([transient_kernels.py#L484-L486](../../engine/transient_kernels.py#L484-L486), [#L529-L530](../../engine/transient_kernels.py#L529-L530), [#L585](../../engine/transient_kernels.py#L585))

$$\mathbf{y}(t) = \underbrace{\begin{bmatrix} P_0 & P_1 & \dots & P_{N-1} \end{bmatrix}}_{\text{indices } 0 \dots N-1\text{ (length } N\text{)}} \,\Vert\, \underbrace{\begin{bmatrix} m_0 & m_1 & \dots & m_{N-2} \end{bmatrix}}_{\text{indices } N \dots 2N-2\text{ (length } N-1\text{)}} \in \mathbb{R}^{2N-1}$$

For the default Inlet–Outlet configuration ($N = 40$), $\dim(\mathbf{y}) = 79$ ($40$ pressures + $39$ segment mass flows).

---

## 3. Governing Equations & Spatial Discretization

### 3.1 Simplifying Assumptions Relative to Full 1-D Euler Equations

Starting from the 1-D compressible pipe-flow conservation laws over cross-sectional area $A = \frac{\pi D^2}{4}$:

1. **No energy PDE:** Gas temperature is not integrated dynamically; instead it follows a quasi-steady spatial PCHIP profile anchored at the time-varying inlet and outlet temperatures (Section 3.4), and density derivatives ignore thermal expansion ($\frac{\partial \rho}{\partial T}\frac{\partial T}{\partial t}$ is omitted from mass conservation).
2. **Neglected convective momentum flux:** The spatial acceleration (ram-pressure) term $\frac{\partial}{\partial x}\!\left(\frac{m^2}{\rho A}\right)$ is omitted from momentum conservation, valid in low-Mach transmission pipelines ($v \sim 5\text{–}15\text{ m/s} \ll c \sim 360\text{ m/s}$, $\text{Ma}^2 < 2\times 10^{-3}$).
3. **Flow–flow (Neumann) boundary conditions:** Both ends prescribe mass flow rates $\dot{m}_{\text{in}}(t)$ and $\dot{m}_{\text{out}}(t)$ rather than pressure boundary conditions during transient integration.

### 3.2 Mass Conservation (`compute_mass_conservation_derivatives`, [L35–L182](../../engine/transient_kernels.py#L35-L182))

Starting from $\frac{\partial (\rho A)}{\partial t} + \frac{\partial m}{\partial x} = 0$ integrated over a nodal control volume $V_{\text{node}} = A\,\Delta x$ at constant $T$ during an infinitesimal step, $\frac{dM_i}{dt} = V_{\text{node}}\left(\frac{\partial \rho}{\partial P}\right)_T \frac{dP_i}{dt}$ is scaled by the empirical calibration multiplier $k_c$ (`kc_multiplier`):

$$C_i(P_i, T_i) = k_c \, A \, \Delta x \left(\frac{\partial \rho}{\partial P}\right)_T (P_i, T_i) \qquad [\text{kg/Pa}]$$

$$\frac{dP_i}{dt} = \frac{m_{\text{in},i} - m_{\text{out},i}}{C_i(P_i, T_i)} \qquad [\text{Pa/s}], \quad i = 0, \dots, N-1$$

with boundary-coupled inflows and outflows ([L118–L150](../../engine/transient_kernels.py#L118-L150)):

$$m_{\text{in},i} = \begin{cases} \dot{m}_{\text{in}}(t), & i = 0 \\ m_{i-1}, & 1 \le i \le N-1 \end{cases}, \qquad m_{\text{out},i} = \begin{cases} m_i, & 0 \le i \le N-2 \\ \dot{m}_{\text{out}}(t), & i = N-1 \end{cases}$$

> **Boundary volume convention:** Node $0$ and node $N-1$ are assigned full control-volume capacitance $k_c A \Delta x (\partial \rho/\partial P)_T$ rather than half-cell volumes $\tfrac{1}{2}A\Delta x$. Summing over $i=0\dots N-1$ gives an effective model volume of $N A \Delta x = \frac{N}{N-1} A L$ (see Section 7).

### 3.3 Momentum Conservation (`compute_momentum_derivatives`, [L185–L363](../../engine/transient_kernels.py#L185-L363))

For each segment $j \in \{0, \dots, N-2\}$ between nodes $j$ and $j+1$:

$$\frac{dm_j}{dt} = \frac{A}{\Delta x}\Big[\,(P_j - P_{j+1}) - \Delta P_{\text{fric},j} - \Delta P_{\text{grav},j}\,\Big] \qquad [\text{kg/s}^2]$$

where:

- **Segment averages** ([L560–L564](../../engine/transient_kernels.py#L560-L564)):
  $$\bar{P}_j = \frac{P_j + P_{j+1}}{2}, \qquad \bar{T}_j = \frac{T_j + T_{j+1}}{2}, \qquad \bar{\rho}_j = \rho(\bar{P}_j, \bar{T}_j), \qquad f_j = f(m_j, \bar{P}_j, \bar{T}_j)$$
- **Darcy–Weisbach friction drop** preserving sign under flow reversal ([L321](../../engine/transient_kernels.py#L321)):
  $$\Delta P_{\text{fric},j} = \frac{f_j \, \Delta x}{2 \, D \, \bar{\rho}_j \, A^2} \, m_j \, |m_j| \qquad [\text{Pa}]$$
- **Hydrostatic gravity head** ([L335](../../engine/transient_kernels.py#L335)):
  $$\Delta P_{\text{grav},j} = \bar{\rho}_j \, g \, \Delta z_j \qquad [\text{Pa}], \quad g = 9.80665\text{ m/s}^2$$
  ($\Delta z_j > 0$ uphill opposes positive flow; $\Delta z_j < 0$ downhill assists positive flow.)

### 3.4 Prescribed Non-Isothermal Temperature Profile ([L509–L511](../../engine/transient_kernels.py#L509-L511), [L535–L540](../../engine/transient_kernels.py#L535-L540))

At every RHS evaluation time $t$, nodal temperatures are evaluated algebraically from the boundary temperature functions and a pre-computed dimensionless shape vector:

$$s_i = \frac{i}{N - 1} \in [0, 1], \qquad f_{\text{shape},i} = \mathcal{P}(s_i), \qquad T_i(t) = T_{\text{in}}(t) + f_{\text{shape},i}\,\big[T_{\text{out}}(t) - T_{\text{in}}(t)\big]$$

where $\mathcal{P}$ is `_pchip_model` (`scipy.interpolate.PchipInterpolator` loaded from `data/temperature_shape_model.pkl` in [properties.py#L33](../../engine/properties.py#L33), satisfying $\mathcal{P}(0)=0$, $\mathcal{P}(0.5)\approx 0.7178$, $\mathcal{P}(1)=1$). Precomputing `f_shape = _pchip_model(s_nodes)` once in `create_rhs_function` avoids calling SciPy inside the inner ODE integration loop.

---

## 4. Public & Closure API Reference

### 4.1 `compute_mass_conservation_derivatives`

- **Decorator:** `@njit(cache=True)` ([L34](../../engine/transient_kernels.py#L34))
- **Definition:** [L35–L182](../../engine/transient_kernels.py#L35-L182)

```python
@njit(cache=True)
def compute_mass_conservation_derivatives(
    p: np.ndarray,
    m: np.ndarray,
    m_in: float,
    m_out: float,
    T_nodes: np.ndarray,
    capacitance_values: np.ndarray
) -> np.ndarray
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `p` | `np.ndarray` (`float64`, shape `(N,)`) | Pa | *required* | Nodal absolute pressures $P_0 \dots P_{N-1}$ (used only for `N = len(p)`). |
| `m` | `np.ndarray` (`float64`, shape `(N-1,)`) | kg/s | *required* | Segment mass flow rates $m_0 \dots m_{N-2}$. |
| `m_in` | `float` | kg/s | *required* | Instantaneous inlet boundary mass flow $\dot{m}_{\text{in}}(t)$ entering node `0`. |
| `m_out` | `float` | kg/s | *required* | Instantaneous outlet boundary mass flow $\dot{m}_{\text{out}}(t)$ leaving node `N-1`. |
| `T_nodes` | `np.ndarray` (`float64`, shape `(N,)`) | K | *required* | Nodal temperatures (**unused** inside function body; retained in signature). |
| `capacitance_values` | `np.ndarray` (`float64`, shape `(N,)`) | kg/Pa | *required* | Pre-evaluated nodal capacitances $C_i$ (must be non-zero). |

**Returns:** `dpdt` (`np.ndarray`, `float64`, shape `(N,)`, units `Pa/s`) — time derivatives $dP_i/dt$.

**Algorithm:**
1. Sets `N = len(p)`, `nM = len(m)`, allocates `dpdt = np.zeros(N)` ([L95–L99](../../engine/transient_kernels.py#L95-L99)).
2. Loops `i` from `0` to `N - 1` ([L105](../../engine/transient_kernels.py#L105)):
   - `inflow = m_in` if `i == 0` else `m[i - 1]` ([L118–L127](../../engine/transient_kernels.py#L118-L127)).
   - `outflow = m_out` if `i == nM` else `m[i]` ([L140–L150](../../engine/transient_kernels.py#L140-L150)).
   - `dpdt[i] = (inflow - outflow) / capacitance_values[i]` ([L178](../../engine/transient_kernels.py#L178)).

---

### 4.2 `compute_momentum_derivatives`

- **Decorator:** `@njit(cache=True)` ([L184](../../engine/transient_kernels.py#L184))
- **Definition:** [L185–L363](../../engine/transient_kernels.py#L185-L363)

```python
@njit(cache=True)
def compute_momentum_derivatives(
    p: np.ndarray,
    m: np.ndarray,
    T_nodes: np.ndarray,
    rho_values: np.ndarray,
    f_values: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    g: float = 9.80665
) -> np.ndarray
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `p` | `np.ndarray` (`float64`, shape `(N,)`) | Pa | *required* | Nodal absolute pressures. |
| `m` | `np.ndarray` (`float64`, shape `(N-1,)`) | kg/s | *required* | Segment mass flow rates. |
| `T_nodes` | `np.ndarray` (`float64`, shape `(N,)`) | K | *required* | Nodal temperatures (**unused** inside kernel body). |
| `rho_values` | `np.ndarray` (`float64`, shape `(N-1,)`) | kg/m³ | *required* | Segment-midpoint gas densities $\bar{\rho}_j$. |
| `f_values` | `np.ndarray` (`float64`, shape `(N-1,)`) | — | *required* | Segment Darcy friction factors $f_j$. |
| `dz_array` | `np.ndarray` (`float64`, shape `(N-1,)`) | m | *required* | Elevation change per segment $\Delta z_j = z_{j+1} - z_j$. |
| `A` | `float` | m² | *required* | Internal pipe cross-sectional area $\pi D^2/4$. |
| `D` | `float` | m | *required* | Internal pipe diameter. |
| `dx` | `float` | m | *required* | Uniform segment length $L/(N-1)$. |
| `g` | `float` | m/s² | `9.80665` | Standard gravitational acceleration. |

**Returns:** `dmdt` (`np.ndarray`, `float64`, shape `(N-1,)`, units `kg/s²`) — time derivatives $dm_j/dt$.

**Algorithm:**
1. Allocates `dmdt = np.zeros(nM)` and pre-computes `inv_L_seg = A / dx` ([L259–L270](../../engine/transient_kernels.py#L259-L270)).
2. For each segment `i` in `0 .. nM - 1` ([L276](../../engine/transient_kernels.py#L276)):
   - Guard: if `not np.isfinite(rho_avg) or rho_avg <= 0`, sets `dmdt[i] = 0.0` and `continue`s ([L286–L291](../../engine/transient_kernels.py#L286-L291)).
   - Computes `friction_term = (f * dx) / (2.0 * D * rho_avg * A**2) * m[i] * abs(m[i])` ([L321](../../engine/transient_kernels.py#L321)).
   - Computes `gravity_term = rho_avg * g * dz_i` ([L335](../../engine/transient_kernels.py#L335)).
   - Sets `dmdt[i] = inv_L_seg * (p[i] - p[i + 1] - friction_term - gravity_term)` ([L359](../../engine/transient_kernels.py#L359)).

---

### 4.3 `compute_line_pack_kernel`

- **Decorator:** `@njit(cache=True, parallel=True)` ([L365](../../engine/transient_kernels.py#L365))
- **Definition:** [L366–L393](../../engine/transient_kernels.py#L366-L393)

```python
@njit(cache=True, parallel=True)
def compute_line_pack_kernel(
    p_solution: np.ndarray,
    rho_grid: np.ndarray,
    V_node: float
) -> np.ndarray
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `p_solution` | `np.ndarray` (`(N, T)`) | Pa | *required* | Spatiotemporal pressure matrix (used **only** for `N, n_times = p_solution.shape`). |
| `rho_grid` | `np.ndarray` (`(N, T)`) | kg/m³ | *required* | Pre-evaluated nodal densities $\rho(P_i(t_k), T_i(t_k))$. |
| `V_node` | `float` | m³ | *required* | Nodal control volume $A \cdot \Delta x$. |

**Returns:** `pack` (`np.ndarray`, `float64`, shape `(T,)`, units `kg`) — unscaled gas mass inventory:

$$M_{\text{unscaled}}(t_k) = \sum_{\substack{i=0 \\ \rho_{i,k}\text{ finite}}}^{N-1} \rho_{i,k} \, V_{\text{node}}$$

Parallelized across time steps `j` via `numba.prange(n_times)` ([L385](../../engine/transient_kernels.py#L385)). Note that `compute_line_pack` in [simulation.py#L272](../../engine/simulation.py#L272) multiplies the returned array by `kc_multiplier`.

---

### 4.4 `create_capacitance_function` & Nested `capacitance_func`

- **Factory Definition:** [L395–L445](../../engine/transient_kernels.py#L395-L445)
- **Closure Definition:** `capacitance_func(p, T)` at [L422–L443](../../engine/transient_kernels.py#L422-L443)

```python
def create_capacitance_function(
    pipeline_config: PipelineConfig,
    drho_dp_func: Callable,
    kc_multiplier: float = 1.0
) -> Callable
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `pipeline_config` | `PipelineConfig` | — | *required* | Reads `.area` ($A$ [m²]) and `.dx` ($\Delta x$ [m]). |
| `drho_dp_func` | `Callable[[Any, Any], Any]` | kg/(m³·Pa) | *required* | Isothermal compressibility derivative $(\partial \rho/\partial P)_T(P, T)$ from `create_property_functions_from_npz`. |
| `kc_multiplier` | `float` | — | `1.0` | Scalar effective-capacitance calibration factor $k_c$ (from `geo_kc_calibration`). |

**Returned closure `capacitance_func(p, T)`:**
1. Evaluates `drho_dp = np.atleast_1d(drho_dp_func(p, T))` ([L429–L432](../../engine/transient_kernels.py#L429-L432)).
2. Clamps non-finite or non-positive derivatives to a positive floor `1e-10` kg/(m³·Pa) ([L435](../../engine/transient_kernels.py#L435)):
   ```python
   drho_dp = np.where((np.isfinite(drho_dp) & (drho_dp > 0)), drho_dp, 1e-10)
   ```
   This guarantees $C_i > 0$ and prevents division-by-zero in `compute_mass_conservation_derivatives`.
3. Computes `result = kc_multiplier * A * dx * drho_dp` ([L438](../../engine/transient_kernels.py#L438)).
4. Unpacks length-1 output (`result.shape == (1,)`) to Python `float`, otherwise returns `np.ndarray` ([L441–L443](../../engine/transient_kernels.py#L441-L443)).

---

### 4.5 `create_rhs_function` & Nested `rhs`

- **Factory Definition:** [L447–L587](../../engine/transient_kernels.py#L447-L587)
- **Closure Definition:** `rhs(t: float, y: np.ndarray) -> np.ndarray` at [L519–L585](../../engine/transient_kernels.py#L519-L585)

```python
def create_rhs_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    boundary_conditions: BoundaryConditions,
    rho_func: Callable,
    friction_func: Callable,
    capacitance_func: Callable,
    kc_multiplier: float = 1.0,
    g: float = 9.80665
) -> Callable
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `pipeline_config` | `PipelineConfig` | — | *required* | Reads `n_nodes`, `area`, `diameter`, `dx`, `dz`, `length`. |
| `fluid_config` | `FluidConfig` | — | *required* | Accepted for API symmetry; **not read** inside `create_rhs_function`. |
| `boundary_conditions` | `BoundaryConditions` | — | *required* | Reads `inlet_flow_func`, `outlet_flow_func`, `Tinlet_func`, `Toutlet_func`. |
| `rho_func` | `Callable` | kg/m³ | *required* | Vectorized density lookup $\rho(P, T)$. |
| `friction_func` | `Callable` | — | *required* | Vectorized Darcy friction factor $f(m, P, T)$. |
| `capacitance_func` | `Callable` | kg/Pa | *required* | Vectorized capacitance $C(P, T)$ (already incorporates `kc_multiplier`). |
| `kc_multiplier` | `float` | — | `1.0` | **Unused** inside `create_rhs_function` (`k_c` enters solely through `capacitance_func`). |
| `g` | `float` | m/s² | `9.80665` | Gravitational acceleration passed to `compute_momentum_derivatives`. |

**Step-by-step Setup (Closure Scope, [L490–L517](../../engine/transient_kernels.py#L490-L517)):**
1. Extracts geometry scalars `N, nM = N-1, A, D, dx, dz, L` and unpacks the 4 boundary condition callables.
2. Computes `inv_L_seg = A / dx` ([L505](../../engine/transient_kernels.py#L505) — dead local variable in closure scope; recomputed inside `compute_momentum_derivatives`).
3. Precomputes normalized coordinates `s_nodes = np.linspace(0.0, 1.0, N)` and imports `_pchip_model` from `.properties` to cache `f_shape = _pchip_model(s_nodes)` ([L509–L511](../../engine/transient_kernels.py#L509-L511)).
4. Normalizes `dz` into a C-contiguous `float64` array `dz_array` of length `N - 1` (broadcasting scalar `dz` if `dz` lacks length `N - 1`, [L514–L517](../../engine/transient_kernels.py#L514-L517)).

**Step-by-step Per-Call Execution (`rhs(t, y)`, [L519–L585](../../engine/transient_kernels.py#L519-L585)):**
1. Slices `p = y[:N]` and `m = y[N:]` (views into `y`, zero copy).
2. Evaluates scalar boundary temperatures `T_in_t = T_in_func(t)` and `T_out_t = T_out_func(t)`, then forms `T_nodes = T_in_t + f_shape * (T_out_t - T_in_t)`.
3. Evaluates scalar boundary flows `m_in = m_in_func(t)` and `m_out = m_out_func(t)`.
4. Evaluates nodal `capacitance_values = capacitance_func(p, T_nodes)` and calls JIT kernel `compute_mass_conservation_derivatives`.
5. Computes midpoint arrays `T_avg_segments = 0.5 * (T_nodes[:-1] + T_nodes[1:])` and `p_avg_segments = 0.5 * (p[:-1] + p[1:])`.
6. Evaluates `rho_values = rho_func(p_avg_segments, T_avg_segments)` and `f_values = friction_func(m, p_avg_segments, T_avg_segments)`, then calls JIT kernel `compute_momentum_derivatives`.
7. Returns `np.concatenate([dpdt, dmdt])` of shape `(2N - 1,)`.

---

## 5. Numerics, Acoustic Stiffness & CFL Behaviour

### 5.1 Acoustic Wave Speed & Eigenvalue Spectrum

Linearizing the frictionless horizontal system around uniform $(\rho_0, c_T)$ where isothermal sound speed is:

$$c_T = \frac{1}{\sqrt{(\partial \rho / \partial P)_T}}$$

gives the discrete wave equation $\frac{d^2 P_i}{dt^2} = \frac{c_T^2}{k_c\,\Delta x^2}(P_{i-1} - 2P_i + P_{i+1})$, whose fastest semi-discrete imaginary eigenvalues have magnitude:

$$|\lambda_{\max}| \approx \frac{2 \, c_T}{\sqrt{k_c}\,\Delta x}$$

On the shipped Inlet–Outlet configuration (`configs/simulation_config.json` + `data/elevation_profile.csv`: $L = 450{,}085\text{ m}$, $D = 1.2192\text{ m}$, $A = 1.16745\text{ m}^2$, $N = 40 \implies \Delta x = 11{,}540.64\text{ m}$, $P \in [65.78, 71.06]\text{ bar abs}$, $T \in [291.01, 319.15]\text{ K}$):
- Verified isothermal sound speed across the steady profile: $c_T \in [339.44, 369.07]\text{ m/s}$.
- Acoustic transit time per segment: $\Delta t_{\text{acoustic}} = \Delta x / c_{T,\max} = 31.27\text{ s}$.
- Explicit RK45 imaginary-axis stability limit ($|\lambda_{\max}|\Delta t \le 2\sqrt{2} \approx 2.83$, i.e. $\Delta t \lesssim \sqrt{2}\,\Delta x / c_T$): $\Delta t_{\text{max,RK45}} \approx 44.2\text{ s}$ at $N = 40$.
- In `configs/simulation_config.json`, `max_step = 14.0` s is chosen comfortably below $\Delta t_{\text{max,RK45}} \approx 44.2\text{ s}$ (for a 1-hour steady run, RK45 takes $264 \approx \lceil 3600/14 \rceil$ steps). However, with `SimulationConfig`'s default `max_step = 60.0` s—or whenever `n_nodes` is refined above $N \gtrsim 110$ ($\Delta x \lesssim 4{,}130\text{ m} \implies \Delta t_{\text{max,RK45}} \lesssim 15.8\text{ s}$)—explicit RK45 becomes stability-limited by the acoustic wave speed, scaling total work as $O(N^2)$.
- No explicit CFL check is performed in code; `solve_ivp`'s error estimator enforces stability automatically via step rejection. For stiff/fine-$N$ grids, setting `sim_config.method = "BDF"` or `"Radau"` enables `build_staggered_jacobian_sparsity` ([simulation.py#L80-L109](../../engine/simulation.py#L80-L109)).

### 5.2 Numba JIT Caching

All three kernels use `@njit(cache=True)`, writing LLVM `.nbc`/`.nbi` cache files into `engine/__pycache__/`. `compute_line_pack_kernel` additionally uses `parallel=True` (`prange`). As noted in `AGENTS.md`, if a kernel signature or referenced global changes, stale `engine/__pycache__` artifacts should be cleared.

---

## 6. Configuration Fields Consumed

| Source Object | Attributes Read | Where Used |
|---|---|---|
| `PipelineConfig` | `n_nodes`, `area` (property), `diameter`, `dx` (property), `dz` (property), `length` | `create_capacitance_function` ([L419–L420](../../engine/transient_kernels.py#L419-L420)), `create_rhs_function` ([L490–L496](../../engine/transient_kernels.py#L490-L496)) |
| `BoundaryConditions` | `inlet_flow_func`, `outlet_flow_func`, `Tinlet_func`, `Toutlet_func` | `create_rhs_function` ([L499–L502](../../engine/transient_kernels.py#L499-L502)) |
| Scalar args | `kc_multiplier` (default `1.0`), `g` (default `9.80665`) | `create_capacitance_function` ([L398](../../engine/transient_kernels.py#L398)), `create_rhs_function` ([L455](../../engine/transient_kernels.py#L455)) |

---

## 7. Worked Example (Verified Against Code)

Running from the repository root with `./venv/bin/python`:

```python
import json, numpy as np, pandas as pd
from engine import (
    PipelineConfig, FluidConfig, OperatingConditions, DataFilesConfig,
    BoundaryConditions, load_elevation_profile, create_property_functions_from_npz,
    create_friction_factor_function, solve_steady_state,
    create_capacitance_function, create_rhs_function,
)

with open("configs/simulation_config.json") as f:
    cfg = json.load(f)

L = float(pd.read_csv(cfg["elevation_file"])["x"].max())  # 450085.0 m
pipe = PipelineConfig(L, cfg["diameter"], cfg["roughness"], 0.0, cfg["n_nodes"])
fluid = FluidConfig(name=cfg["fluid_name"])
op = OperatingConditions(113.3, cfg["p_inlet"], cfg["p_outlet"], cfg["T_inlet"], cfg["T_outlet"])
files = DataFilesConfig(cfg["pvt_file"], cfg["elevation_file"])

pipe.dz_array = load_elevation_profile(files, pipe)
rho_fn, drho_dp_fn, mu_fn = create_property_functions_from_npz(files, fluid)
fluid.viscosity_func = mu_fn
fric_fn = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)
p_ss = solve_steady_state(pipe, fluid, op, rho_fn, fric_fn)

bc = BoundaryConditions(
    inlet_flow_func=lambda t: op.mass_flow,
    outlet_flow_func=lambda t: op.mass_flow,
    Tinlet_func=lambda t: op.T_inlet,
    Toutlet_func=lambda t: op.T_outlet,
)
cap_fn = create_capacitance_function(pipe, drho_dp_fn, kc_multiplier=1.0)
rhs = create_rhs_function(pipe, fluid, bc, rho_fn, fric_fn, cap_fn)

y0 = np.concatenate([p_ss, np.full(pipe.n_nodes - 1, op.mass_flow)])
dydt0 = rhs(0.0, y0)
print("max |dP/dt| at steady state [Pa/s]:", np.max(np.abs(dydt0[:pipe.n_nodes])))
print("max |dm/dt| at steady state [kg/s^2]:", np.max(np.abs(dydt0[pipe.n_nodes:])))
# At equilibrium, both dpdt == 0.0 exactly and max |dm/dt| ~ 0 (machine/fixed-point precision)
```

---

## 8. Invariants, Edge Cases & Known Issues

1. **Exact steady-state equilibrium compatibility:** `solve_steady_state` ([steady_state.py#L214-L222](../../engine/steady_state.py#L214-L222)) uses the exact same midpoint pressure/temperature averaging $\bar{P}_j = \tfrac{1}{2}(P_j + P_{j+1})$, $\bar{T}_j = \tfrac{1}{2}(T_j + T_{j+1})$ and Darcy/gravity expressions as `rhs`. Thus, if $\dot{m}_{\text{in}}(0) = \dot{m}_{\text{out}}(0) = \dot{m}_{\text{steady}}$, then $dP_i/dt = 0$ identically and $|dm_j/dt| \approx 0$ up to the 4-iteration fixed-point residual in `solve_steady_state`.
2. **Boundary cell volume over-counting ($N/(N-1)$):** Every node $i \in \{0, \dots, N-1\}$ receives capacitance $k_c A \Delta x (\partial \rho/\partial P)_T$ where $\Delta x = L/(N-1)$. Summing all $N$ control volumes yields $N A \Delta x = \frac{N}{N-1} A L$ (for $N = 40$, $+2.564\%$ larger than geometric $\pi D^2 L / 4$). Because `compute_line_pack` ([simulation.py#L232-L265](../../engine/simulation.py#L232-L265)) uses the same $V_{\text{node}} = A \Delta x$ for all $N$ nodes, discrete mass conservation $\sum_i C_i \frac{dP_i}{dt} = \dot{m}_{\text{in}} - \dot{m}_{\text{out}}$ remains internally consistent (at constant $T$), and empirical $k_c$ calibration absorbs the $\frac{N}{N-1}$ factor when fitting against SCADA inventory.
3. **Thermal rate term omitted from mass balance:** When `Tinlet_func(t)` or `Toutlet_func(t)` varies in time, $M(t) = k_c \sum_i \rho(P_i, T_i)\,A\Delta x$ changes via $(\partial \rho/\partial T)_P \frac{dT_i}{dt}$, whereas `compute_mass_conservation_derivatives` only integrates $(\partial \rho/\partial P)_T \frac{dP_i}{dt} = (\dot{m}_{\text{in}} - \dot{m}_{\text{out}})/(k_c A \Delta x)$. Time-varying temperature schedules therefore create an apparent non-zero discrepancy in `compute_mass_conservation_error`.
4. **Redundant `rho_func` evaluation per RHS step:** `rhs` evaluates `rho_func(p_avg_segments, T_avg_segments)` at [L563](../../engine/transient_kernels.py#L563), and `friction_func` immediately calls `rho_func(p, T)` again on the exact same midpoint arrays ([friction.py#L173](../../engine/friction.py#L173)).
5. **Unused parameters & dead variables:**
   - `T_nodes` is passed into `compute_mass_conservation_derivatives` ([L40](../../engine/transient_kernels.py#L40)) and `compute_momentum_derivatives` ([L188](../../engine/transient_kernels.py#L188)) without being read.
   - `p_solution` in `compute_line_pack_kernel` ([L367](../../engine/transient_kernels.py#L367)) is read only for `.shape`.
   - `fluid_config` and `kc_multiplier` in `create_rhs_function` ([L449](../../engine/transient_kernels.py#L449), [#L454](../../engine/transient_kernels.py#L454)) and `inv_L_seg` in closure scope ([L505](../../engine/transient_kernels.py#L505)) are unused.
6. **Silent segment freezing on invalid density:** If `rho_avg <= 0` or `NaN`, `compute_momentum_derivatives` sets `dmdt[i] = 0.0` without raising or logging ([L286–L291](../../engine/transient_kernels.py#L286-L291)).
7. **Zero friction below $\text{Re} = 10^{-3}$:** `compute_haaland_vectorized` returns `f = 0.0` for $\text{Re} < 10^{-3}$ ([friction.py#L94](../../engine/friction.py#L94)), leaving shut-in acoustic oscillations undamped near zero flow.

---

## 9. Cross-References

- Time integration, Jacobian sparsity & line-pack driver: [simulation.md](simulation.md)
- Steady-state BVP initialization ($t=0$): [steady_state.md](steady_state.md)
- Haaland/laminar friction factor closure: [friction.md](friction.md)
- Uniform-grid bilinear PVT lookup & PCHIP temperature shape: [properties.md](properties.md)
- Dataclass definitions (`PipelineConfig`, `BoundaryConditions`, etc.): [data_structures.md](data_structures.md)

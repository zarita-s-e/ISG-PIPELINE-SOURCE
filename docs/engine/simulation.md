---
id: REF-ENGINE-SIMULATION
title: "engine/simulation.py — End-to-End Orchestrator, Time Integration & Line Pack"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/theory
aliases:
  - "Engine Simulation"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/simulation.py"
---

# `engine/simulation.py` — End-to-End Orchestrator, Time Integration & Line Pack

**Source:** [engine/simulation.py](../../engine/simulation.py) (668 lines)

## 1. Purpose & Architectural Role

`engine/simulation.py` is the top-level driver of the physics engine. It connects external survey/PVT assets, steady-state initialization, boundary-condition synthesis (including empirical mass-drift injection), adaptive ODE integration via `scipy.integrate.solve_ivp`, line-pack (inventory) integration, and mass-conservation verification into a single orchestration call (`run_pipeline_simulation`).

Two primary external caller families invoke this module:
1. **Synthetic dataset generator** (`run_single_scenario` in [data_generation/simulation/runner.py#L271-L286](../../data_generation/simulation/runner.py#L271-L286) and Phase-1 v4.1 worker runners in `data_generation/runner.py`), which mutes `stdout`, attaches dynamic early-termination attributes (`min_pressure_Pa`, `n_nodes`) onto `SimulationConfig`, and extracts spatiotemporal arrays for ML windowing.
2. **V&V benchmarks, standalone scripts, and tests** ([benchmarks/run_sim_config_perf.py](../../benchmarks/run_sim_config_perf.py), [benchmarks/scada_accuracy.py](../../benchmarks/scada_accuracy.py), `scripts/run_engine_benchmarks.py`, and `tests/`), which replay `configs/simulation_config.json` and `data/scada_transient_317h.csv` for accuracy and performance verification.

`engine/plotting.py` ([L28](../../engine/plotting.py#L28)) also imports `compute_line_pack` and `compute_mass_conservation_error` directly.

---

## 2. Governing Equations & Post-Processing Formulations

### 2.1 Initial-Value Problem & Terminal Envelope Event

Given the semi-discrete RHS $\mathbf{f}(t, \mathbf{y})$ from [transient_kernels.md](transient_kernels.md) on $\mathbf{y} = [P_0, \dots, P_{N-1}, m_0, \dots, m_{N-2}]^\top \in \mathbb{R}^{2N-1}$, `run_transient_simulation` integrates:

$$\frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y}), \qquad t \in [0, t_{\text{end}}], \qquad \mathbf{y}(0) = \begin{bmatrix} \mathbf{P}_{\text{steady}} \\ m_0\,\mathbf{1}_{N-1} \end{bmatrix}$$

where initial uniform segment flow $m_0$ is initialized from the $t=0$ boundary flows ([L569–L578](../../engine/simulation.py#L569-L578)):

$$m_0 = \begin{cases} \dfrac{1}{2}\big[\dot{m}_{\text{in}}(0) + \dot{m}_{\text{out}}(0)\big], & \text{if finite} \\[6pt] \dot{m}_{\text{operating}}, & \text{otherwise (fallback)} \end{cases}$$

When `sim_config.min_pressure_Pa` ($P_{\min} > 0$) is present, a terminal downward-crossing zero-event halts integration early if any nodal pressure drops below $P_{\min}$ ([L155–L161](../../engine/simulation.py#L155-L161)):

$$g_{\text{env}}(t, \mathbf{y}) = \min_{0 \le i \le N-1} P_i(t) - P_{\min} = 0, \qquad \text{terminal} = \text{True}, \quad \text{direction} = -1$$

### 2.2 Staggered-Grid Jacobian Sparsity (`build_staggered_jacobian_sparsity`, [L80–L109](../../engine/simulation.py#L80-L109))

For implicit stiff solvers (`method in ("BDF", "Radau")`), the $(2N-1) \times (2N-1)$ structural Jacobian $\mathbf{S} \in \{0, 1\}^{(2N-1)\times(2N-1)}$ encodes exact nearest-neighbour coupling:

- **Mass rows** ($0 \le i \le N-1$, state $P_i$):
  $$S_{i,i} = 1, \qquad S_{i,\,N+i-1} = 1\;\;(i > 0), \qquad S_{i,\,N+i} = 1\;\;(i < N-1)$$
- **Momentum rows** ($r = N + j$ for $0 \le j \le N-2$, state $m_j$):
  $$S_{N+j,\,N+j} = 1, \qquad S_{N+j,\,j} = 1, \qquad S_{N+j,\,j+1} = 1$$

Total non-zeros: $\text{nnz}(\mathbf{S}) = (3N - 2) + 3(N - 1) = 6N - 5$ (verified for $N=5$: shape `(9, 9)`, `nnz = 25`; for $N=40$: shape `(79, 79)`, `nnz = 235` out of $6{,}241$ entries, $96.2\%$ sparse). Note that because $T_i(t)$ is state-independent, there is no remote coupling across non-adjacent nodes.

### 2.3 Boundary Mass-Drift Injection ([L530–L553](../../engine/simulation.py#L530-L553))

When `drift_info = {"enabled": True, "value": eps, "policy": policy}` is supplied (from `geo_kc_calibration.py`, where $\varepsilon = -b / 3600$ [kg/s]), raw flow schedules $(\dot{m}_{\text{in,raw}}, \dot{m}_{\text{out,raw}})$ are wrapped into corrected boundary callables so that net inflow decreases by $\varepsilon$:

$$(\dot{m}_{\text{in}}, \dot{m}_{\text{out}})(t) = \begin{cases} (\dot{m}_{\text{in,raw}}(t) - \varepsilon,\;\; \dot{m}_{\text{out,raw}}(t)), & \text{policy} = \texttt{"inlet"} \\ (\dot{m}_{\text{in,raw}}(t),\;\; \dot{m}_{\text{out,raw}}(t) + \varepsilon), & \text{policy} = \texttt{"outlet"} \\ (\dot{m}_{\text{in,raw}}(t) - \tfrac{1}{2}\varepsilon,\;\; \dot{m}_{\text{out,raw}}(t) + \tfrac{1}{2}\varepsilon), & \text{otherwise (e.g. }\texttt{"split"}\text{)} \end{cases}$$

In all three policies, $\dot{m}_{\text{in}}(t) - \dot{m}_{\text{out}}(t) = \dot{m}_{\text{in,raw}}(t) - \dot{m}_{\text{out,raw}}(t) - \varepsilon$.

### 2.4 Non-Isothermal Line Pack (`compute_line_pack`, [L187–L272](../../engine/simulation.py#L187-L272))

At each solver output timestamp $t_k$ ($k = 0, \dots, T-1$), nodal temperatures $T_i(t_k)$ are reconstructed via `temperature_profile(x_nodes, 0, L, T_in(t_k), T_out(t_k))` and total gas inventory is computed as:

$$M(t_k) = k_c \sum_{i=0}^{N-1} \rho\!\big(P_i(t_k),\, T_i(t_k)\big) \, A \, \Delta x \qquad [\text{kg}]$$

### 2.5 Mass Conservation Diagnostics (`compute_mass_conservation_error`, [L274–L374](../../engine/simulation.py#L274-L374))

Comparing inventory rate of change against net boundary mass flux:

$$\dot{M}_{\text{pack}}(t_k) = \left.\frac{dM}{dt}\right|_{t_k} \approx \texttt{np.gradient}(M, \mathbf{t})_k, \qquad \dot{m}_{\text{net}}(t_k) = \dot{m}_{\text{in}}(t_k) - \dot{m}_{\text{out}}(t_k)$$

$$e(t_k) = \dot{M}_{\text{pack}}(t_k) - \dot{m}_{\text{net}}(t_k) \quad [\text{kg/s}], \qquad e_{\text{rel}}(t_k) = \frac{|e(t_k)|}{|\dot{m}_{\text{net}}(t_k)| + 10^{-12}} \times 100\%$$

$$\text{MAE} = \frac{1}{T}\sum_{k=0}^{T-1}|e_k|, \qquad \text{RMSE} = \sqrt{\frac{1}{T}\sum_{k=0}^{T-1} e_k^2}, \qquad \text{NMAE} = \begin{cases} \dfrac{\text{MAE}}{\frac{1}{T}\sum_k |\dot{m}_{\text{net},k}|}\times 100\%, & \overline{|\dot{m}_{\text{net}}|} \ge 10^{-6} \\[8pt] \text{MAE}, & \overline{|\dot{m}_{\text{net}}|} < 10^{-6} \end{cases}$$

---

## 3. Function & Helper Reference

### 3.1 Shadowed Stub: `run_transient_simulation` ([L40–L79](../../engine/simulation.py#L40-L79))

> **Dead code bug:** Lines 40–79 define a first `def run_transient_simulation(...)` whose body contains only two `print` statements (`L78–L79`) before `def build_staggered_jacobian_sparsity` begins on `L80`. Python immediately overwrites the module symbol when the real `def run_transient_simulation` is executed at `L112` (verified via `inspect.getsourcelines(run_transient_simulation)[1] == 112`). Notice that the detailed docstring lives on the dead `L40` definition while the active `L112` definition has a 1-line docstring.

---

### 3.2 `build_staggered_jacobian_sparsity` ([L80–L109](../../engine/simulation.py#L80-L109))

```python
def build_staggered_jacobian_sparsity(n_nodes: int) -> scipy.sparse.csc_matrix
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `n_nodes` | `int` | — | *required* | Number of pressure nodes $N$ ($N \ge 2$). |

**Returns:** `scipy.sparse.csc_matrix` of `dtype=int` and shape `(2*n_nodes - 1, 2*n_nodes - 1)` constructed via `lil_matrix` then converted with `.tocsc()`.

---

### 3.3 `run_transient_simulation` ([L112–L185](../../engine/simulation.py#L112-L185)) & Nested Helpers

```python
def run_transient_simulation(
    rhs_func: Callable,
    y0: np.ndarray,
    t_end: float,
    sim_config: SimulationConfig,
    progress_callback: Optional[Callable[[float], None]] = None
) -> dict
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `rhs_func` | `Callable[[float, np.ndarray], np.ndarray]` | — | *required* | ODE right-hand side `rhs(t, y)`. |
| `y0` | `np.ndarray` (`(2N-1,)`) | Pa, kg/s | *required* | Initial state vector $[P_{\text{steady}}, m_0]$ at $t=0$. |
| `t_end` | `float` | s | *required* | Final simulation horizon. |
| `sim_config` | `SimulationConfig` | — | *required* | Reads `.rtol`, `.atol`, `.max_step`, plus optional dynamic attrs `method`, `n_nodes`, `min_pressure_Pa`. |
| `progress_callback` | `Optional[Callable[[float], None]]` | % | `None` | Optional progress hook receiving percentage in `[0.0, 100.0]`. |

**Nested Helpers inside `run_transient_simulation`:**
1. **`tracked_rhs(t, y)` ([L131–L136](../../engine/simulation.py#L131-L136)):** Created only when `progress_callback` is truthy and `t_end > 0`. Computes `p = (t / t_end) * 100`; whenever `p - last_p[0] >= 1.0`, invokes `progress_callback(p)` and updates `last_p[0] = p`, then delegates to `rhs_func(t, y)`. Note: because rejected/trial RK stages can move `t` non-monotonically by small amounts, `p - last_p[0] >= 1.0` throttles callbacks to forward $\ge 1\%$ increments.
2. **`pressure_envelope_event(t, y)` ([L155–L160](../../engine/simulation.py#L155-L160)):** Created when `getattr(sim_config, "min_pressure_Pa", None)` is $> 0$. Slices `p_nodes = y[:n_nodes]` (with `n_nodes = getattr(sim_config, "n_nodes", (len(y0) + 1) // 2)`) and returns `float(np.min(p_nodes) - min_p_val)` with `.terminal = True` and `.direction = -1`.

**Step-by-step Execution:**
1. Reads `method = getattr(sim_config, "method", "RK45")` ([L141](../../engine/simulation.py#L141)) and builds `solve_kwargs = {"method": method, "rtol": sim_config.rtol, "atol": sim_config.atol, "max_step": sim_config.max_step}`.
2. If `method in ("BDF", "Radau")` and `hasattr(sim_config, "n_nodes")`, attaches `solve_kwargs["jac_sparsity"]` ([L148–L149](../../engine/simulation.py#L148-L149)).
3. Attaches `solve_kwargs["events"] = [pressure_envelope_event]` if `min_pressure_Pa > 0` ([L152–L161](../../engine/simulation.py#L152-L161)).
4. Calls `sol = solve_ivp(target_rhs, [0, t_end], y0, **solve_kwargs)` ([L164–L169](../../engine/simulation.py#L164-L169)). No `t_eval` is passed, so `sol.t` contains the solver's native adaptive steps.
5. Calls `progress_callback(100.0)` if provided ([L174–L175](../../engine/simulation.py#L174-L175)).
6. Raises `RuntimeError(f"ODE integration failed: {sol.message}")` if `not sol.success` ([L178–L179](../../engine/simulation.py#L178-L179); note that `sol.status == 1` from a terminal event still sets `sol.success == True` in SciPy).

**Returns (`dict`):**
- `'solution'`: SciPy `OdeResult` (`sol.t`, `sol.y`, `sol.status`, `sol.t_events`, `sol.nfev`, etc.)
- `'execution_time'`: `float` [s] wall-clock integration time
- `'n_steps'`: `int`, `len(sol.t)`

---

### 3.4 `compute_line_pack` ([L187–L272](../../engine/simulation.py#L187-L272))

```python
def compute_line_pack(
    p_solution: np.ndarray,
    times: np.ndarray,
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    boundary_conditions: BoundaryConditions,
    kc_multiplier: float = 1.0
) -> np.ndarray
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `p_solution` | `np.ndarray` (`(N, T)`) | Pa | *required* | Nodal pressures across all $T$ output times. |
| `times` | `np.ndarray` (`(T,)`) | s | *required* | Solver output timestamps `sol.t`. |
| `pipeline_config` | `PipelineConfig` | — | *required* | Reads `n_nodes`, `area`, `dx`, `length`, `diameter`. |
| `fluid_config` | `FluidConfig` | — | *required* | **Unused** inside `compute_line_pack`. |
| `rho_func` | `Callable` | kg/m³ | *required* | Density lookup $\rho(P, T)$. |
| `boundary_conditions` | `BoundaryConditions` | — | *required* | Reads `Tinlet_func`, `Toutlet_func`. |
| `kc_multiplier` | `float` | — | `1.0` | Scalar capacitance factor $k_c$ applied to inventory. |

**Algorithm:**
1. Computes `V_node = A * dx` and `x_nodes = np.linspace(0, L, N)` ([L232–L234](../../engine/simulation.py#L232-L234)).
2. Allocates `rho_grid = np.zeros((N, n_times))` and loops in Python over `j in range(n_times)` and scalar `i in range(N)`, calling `temperature_profile` per timestamp and `rho_func(p_solution[i, j], T_nodes_j[i])` per cell ([L247–L259](../../engine/simulation.py#L247-L259)). *(Performance note: `rho_func` supports 1-D arrays, so the inner `for i in range(N)` scalar loop incurs $N\times$ unnecessary Python/Numba dispatch overhead.)*
3. Calls `pack = compute_line_pack_kernel(p_solution, rho_grid, V_node)` ([L265](../../engine/simulation.py#L265)).
4. Returns `pack * float(kc_multiplier)` ([L272](../../engine/simulation.py#L272), shape `(T,)`, units `kg`).

---

### 3.5 `compute_mass_conservation_error` ([L274–L374](../../engine/simulation.py#L274-L374)) & Nested `safe_array`

```python
def compute_mass_conservation_error(
    pack: np.ndarray,
    times: np.ndarray,
    boundary_conditions: BoundaryConditions
) -> dict
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `pack` | `np.ndarray` (`(T,)`) | kg | *required* | Line-pack time series $M(t)$. |
| `times` | `np.ndarray` (`(T,)`) | s | *required* | Timestamps `sol.t` (generally non-uniform). |
| `boundary_conditions` | `BoundaryConditions` | — | *required* | Reads `inlet_flow_func` and `outlet_flow_func` (post-drift if drift is active). |

**Nested Helper `safe_array(a, fallback)` ([L333–L338](../../engine/simulation.py#L333-L338)):** Casts `a` to `np.ndarray`; if `a.shape != times.shape`, returns an array of `fallback` matching `times.shape`, otherwise replaces non-finite entries (`NaN`, `±inf`) with `fallback`.

**Algorithm:**
1. Differentiates `pack` wrt `times` via `np.gradient(pack, times)` ([L294](../../engine/simulation.py#L294)), with a manual 2nd-order central / 1st-order endpoint finite-difference fallback ([L296–L304](../../engine/simulation.py#L296-L304), e.g., if `len(times) < 2` or duplicate timestamps occur).
2. Evaluates `net_flow` at each `t in times`; falls back to zeros with a warning if boundary evaluation raises ([L307–L315](../../engine/simulation.py#L307-L315)).
3. Logs `[MASS_CONS_DEBUG]` diagnostics (including `np.trapz(net_flow, times)`, [L320–L326](../../engine/simulation.py#L320-L326)).
4. Sanitizes arrays via `safe_array(..., 0.0)` and computes summary statistics.

**Returns (`dict`):**

| Key | Type | Units | Definition |
|---|---|---|---|
| `'pack_rate'` | `np.ndarray (T,)` | kg/s | $dM/dt$ via `np.gradient` |
| `'net_flow'` | `np.ndarray (T,)` | kg/s | $\dot{m}_{\text{in}}(t) - \dot{m}_{\text{out}}(t)$ |
| `'error'` | `np.ndarray (T,)` | kg/s | `pack_rate - net_flow` |
| `'relative_error'` | `np.ndarray (T,)` | % | `abs(error) / (abs(net_flow) + 1e-12) * 100.0` |
| `'mean_abs_error'` | `float` | kg/s | Mean of `|error|` |
| `'max_abs_error'` | `float` | kg/s | Max of `|error|` |
| `'rms_error'` | `float` | kg/s | $\sqrt{\text{mean}(\text{error}^2)}$ |
| `'mean_rel_error'` | `float` | % | Mean of `relative_error` |
| `'max_rel_error'` | `float` | % | Max of `relative_error` |
| `'norm_mean_abs_error'` | `float` | % (or kg/s) | `mean_abs_error / mean(|net_flow|) * 100`, or `mean_abs_error` if `mean(|net_flow|) < 1e-6` |

---

### 3.6 `run_pipeline_simulation` ([L376–L668](../../engine/simulation.py#L376-L668))

```python
def run_pipeline_simulation(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    sim_config: SimulationConfig,
    data_files_config: DataFilesConfig,
    inlet_schedule_override: Optional[dict] = None,
    outlet_schedule_override: Optional[dict] = None,
    inlet_temp_schedule_override: Optional[dict] = None,
    outlet_temp_schedule_override: Optional[dict] = None,
    boundary_conditions_override: Optional[BoundaryConditions] = None,
    kc_multiplier: float = 1.0,
    roughness_multiplier: float = 1.0,
    kc_model: Optional[Any] = None,
    drift_info: Optional[dict] = None,
    verbose: bool = True,
    progress_callback: Optional[Callable[[float], None]] = None,
    fixed_mass_flow: bool = False,
    **kwargs
) -> dict
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `pipeline_config` | `PipelineConfig` | SI | *required* | Pipe geometry; **mutated in-place** (`dz_array` set at [L440](../../engine/simulation.py#L440)). |
| `fluid_config` | `FluidConfig` | SI | *required* | Fluid spec; **mutated in-place** (`viscosity_func` set at [L449](../../engine/simulation.py#L449)). |
| `operating_cond` | `OperatingConditions` | SI | *required* | $t=0$ operating point; **mutated in-place** (`mass_flow` or `p_outlet` updated by `solve_steady_state`). |
| `sim_config` | `SimulationConfig` | SI | *required* | Solver tolerances, `t_end`, `max_step`, and optional dynamic attrs. |
| `data_files_config` | `DataFilesConfig` | paths | *required* | Paths to `.npz` PVT table and `.csv` elevation survey. |
| `inlet_schedule_override` | `Optional[dict]` | hr, —, s | `None` | Multiplier schedule `{'times_hr', 'multipliers', 'transition_time'}`; ignored if `boundary_conditions_override` is set. |
| `outlet_schedule_override` | `Optional[dict]` | hr, —, s | `None` | Outlet multiplier schedule; ignored if `boundary_conditions_override` is set. |
| `inlet_temp_schedule_override` | `Optional[dict]` | hr, K, s | `None` | Inlet temperature schedule `{'times_hr', 'values', 'transition_time'}`. |
| `outlet_temp_schedule_override` | `Optional[dict]` | hr, K, s | `None` | Outlet temperature schedule. |
| `boundary_conditions_override` | `Optional[BoundaryConditions]` | — | `None` | Pre-built `BoundaryConditions` (used by `data_generation` and SCADA replay benchmarks). Bypasses `create_boundary_conditions_from_schedule`. |
| `kc_multiplier` | `float` | — | `1.0` | Scalar capacitance & line-pack multiplier $k_c$. |
| `roughness_multiplier` | `float` | — | `1.0` | Multiplies `pipeline_config.roughness` inside `create_friction_factor_function`. |
| `kc_model` | `Optional[Any]` | — | `None` | Legacy parameter; **unused** in body. |
| `drift_info` | `Optional[dict]` | kg/s | `None` | `{'enabled': bool, 'value': float, 'policy': 'inlet'\|'outlet'\|'split'}`. Applied to **both** override and schedule BCs ([L530](../../engine/simulation.py#L530)). |
| `verbose` | `bool` | — | `True` | Controls banner `print`s (many debug `print`s ignore this flag; see Section 6). |
| `progress_callback` | `Optional[Callable[[float], None]]` | % | `None` | Forwarded to `run_transient_simulation`. |
| `fixed_mass_flow` | `bool` | — | `False` | Forwarded to `solve_steady_state` (`True` fixes `mass_flow` and updates `p_outlet`; `False` solves for `mass_flow` matching `p_outlet`). |
| `**kwargs` | `Any` | — | `{}` | Absorbs extra keyword arguments silently; **unused**. |

**10-Stage Execution Workflow:**
1. **Load Elevation ([L439–L440](../../engine/simulation.py#L439-L440)):** Calls `load_elevation_profile` and writes `pipeline_config.dz_array`.
2. **Load PVT Lookups ([L443–L449](../../engine/simulation.py#L443-L449)):** Calls `create_property_functions_from_npz` and writes `fluid_config.viscosity_func`.
3. **Create Friction Closure ([L454–L457](../../engine/simulation.py#L454-L457)):** Calls `create_friction_factor_function(pipeline_config, fluid_config, rho_func, sim_config.use_lru_cache, roughness_multiplier=roughness_multiplier)` (`use_lru_cache` maps positionally to `use_cache`, which is ignored).
4. **Solve Steady-State BVP ([L466–L469](../../engine/simulation.py#L466-L469)):** Computes `p_steady = solve_steady_state(...)` and updates `operating_cond.mass_flow` (or `p_outlet` if `fixed_mass_flow=True`).
5. **Build Raw Boundary Conditions ([L487–L527](../../engine/simulation.py#L487-L527)):**
   - If `boundary_conditions_override is not None`, uses it directly.
   - Else builds multiplier schedules, falling back to hardcoded defaults when overrides are `None`:
     - Inlet default: `times_hr = [0.0, 2.0, 6.0]`, `multipliers = [1.0, 0.7, 1.0]`, `transition_time = 600.0` s ([L498–L502](../../engine/simulation.py#L498-L502)).
     - Outlet default: `times_hr = [0.0, 6.0]`, `multipliers = [1.0, 1.2]`, `transition_time = 1800.0` s ([L503–L507](../../engine/simulation.py#L503-L507)).
     - Temperature defaults: constant `operating_cond.T_inlet` and `operating_cond.T_outlet`.
6. **Inject Boundary Drift ([L530–L556](../../engine/simulation.py#L530-L556)):** Wraps flow callables in lambda closures `(lambda t, f=..., e=eps: ...)` if `drift_info.get('enabled')` is truthy.
7. **Assemble Initial State Vector `y0` ([L561–L581](../../engine/simulation.py#L561-L581)):** Sets `p0 = p_steady.copy()`, `m0 = np.ones(N - 1) * 0.5 * (m_in(0) + m_out(0))` (post-drift!), and `y0 = np.concatenate([p0, m0])`.
8. **Build Capacitance & RHS Closures ([L586–L599](../../engine/simulation.py#L586-L599)):** Instantiates `capacitance_func` and `rhs_func`.
9. **Integrate ODE System ([L609](../../engine/simulation.py#L609)):** Calls `run_transient_simulation(rhs_func, y0, sim_config.t_end, sim_config, progress_callback)`.
10. **Post-Process Inventory & Mass Balance ([L619–L668](../../engine/simulation.py#L619-L668)):** Slices `p_solution = sol.y[:N, :]`, `m_solution = sol.y[N:, :]`, computes `pack = compute_line_pack(...)` and `conservation = compute_mass_conservation_error(...)`, and returns the results dictionary.

**Return Payload Schema (`dict`, [L647–L668](../../engine/simulation.py#L647-L668)):**

| Key | Type / Shape | Units | Description |
|---|---|---|---|
| `'times'` | `np.ndarray (T,)` | s | Adaptive solver timestamps `sol.t` |
| `'pressures'` | `np.ndarray (N, T)` | Pa abs | Nodal pressure trajectories (`[0, :]` = Inlet, `[N-1, :]` = Outlet) |
| `'mass_flows'` | `np.ndarray (N-1, T)` | kg/s | Segment mass flows (`[0, :]` = first segment, `[N-2, :]` = last segment) |
| `'line_pack'` | `np.ndarray (T,)` | kg | $k_c$-scaled total gas inventory $M(t)$ |
| `'p_steady'` | `np.ndarray (N,)` | Pa abs | Initial $t=0$ steady-state pressure profile |
| `'execution_time'` | `float` | s | Wall-clock time spent inside `run_transient_simulation` |
| `'n_steps'` | `int` | — | Number of solver output time points $T$ |
| `'conservation'` | `dict` | kg/s, % | Output of `compute_mass_conservation_error` |
| `'functions'` | `dict` | — | `{'rho': rho_func, 'drho_dp': drho_dp_func, 'friction': friction_func}` |
| `'boundaries'` | `BoundaryConditions` | — | Active `BoundaryConditions` instance (including drift wrapper if enabled) |
| `'config'` | `dict` | — | `{'pipeline': ..., 'fluid': ..., 'operating': ..., 'simulation': ...}` |

---

## 4. Configuration Keys & Dynamic Attributes Consumed

| Config / Dict | Key / Attribute | Default | Notes |
|---|---|---|---|
| `SimulationConfig` | `t_end`, `rtol`, `atol`, `max_step`, `use_lru_cache` | `rtol=1e-4`, `atol=1e-4`, `max_step=60.0` | Shipped JSON uses `rtol=1e-5`, `atol=1e-5`, `max_step=14.0`, `t_end=324000.0` (90 h). |
| `SimulationConfig` (dynamic) | `method` | `"RK45"` | Read via `getattr` ([L141](../../engine/simulation.py#L141)); **never set** anywhere in repo, so RK45 is always used unless manually attached. |
| `SimulationConfig` (dynamic) | `min_pressure_Pa` | `None` | Set via `setattr` in `data_generation/simulation/runner.py:252` (`config.validation.pressure_min_Pa`, typically $5\times 10^5$ Pa). |
| `SimulationConfig` (dynamic) | `n_nodes` | `(len(y0)+1)//2` | Set via `setattr` in `runner.py:253`; required for `jac_sparsity` if `method` is `"BDF"` or `"Radau"`. |
| `configs/simulation_config.json` | `kc_multiplier`, `drift_info` | `1.0`, `{"enabled": true, "value": 1.4527, "policy": "inlet"}` | Read from `configs/simulation_config.json` by standalone/benchmark callers; `runner.py:281-285` passes `drift_info={'enabled': False, ...}` because `build_boundary_conditions` already subtracts `inlet_drift_kg_s`. |

---

## 5. Worked Example (Verified Inlet–Outlet 1-Hour Run)

```python
import json, pandas as pd
from engine import (
    PipelineConfig, FluidConfig, OperatingConditions,
    SimulationConfig, DataFilesConfig, run_pipeline_simulation
)

with open("configs/simulation_config.json") as f:
    cfg = json.load(f)

L = float(pd.read_csv(cfg["elevation_file"])["x"].max())  # 450085.0 m
res = run_pipeline_simulation(
    pipeline_config=PipelineConfig(L, cfg["diameter"], cfg["roughness"], 0.0, cfg["n_nodes"]),
    fluid_config=FluidConfig(name=cfg["fluid_name"]),
    operating_cond=OperatingConditions(113.3, cfg["p_inlet"], cfg["p_outlet"], cfg["T_inlet"], cfg["T_outlet"]),
    sim_config=SimulationConfig(t_end=3600.0, rtol=1e-5, atol=1e-5, max_step=14.0),
    data_files_config=DataFilesConfig(cfg["pvt_file"], cfg["elevation_file"]),
    verbose=False,
)
# Verified output:
# - Steady mass_flow solved: 113.30 kg/s (71.06 bar abs -> 65.78 bar abs over 450.085 km, Δz = +289.0 m)
# - Default multiplier schedule holds m_in = m_out = 113.30 kg/s for t in [0, 3600 s] (ramp starts at t = 2 h)
# - n_steps: 264, line_pack: 27,447.03 tonnes, mean_abs_error: 1.16e-7 kg/s
```

---

## 6. Edge Cases & Known Issues / Bugs

1. **Shadowed duplicate `run_transient_simulation` (`L40–L79` vs `L112–L185`):** The top of the file leaves an incomplete function header and body (`L40–L79`) directly above `build_staggered_jacobian_sparsity`. Python silently rebinds `run_transient_simulation` at `L112`, leaving `L40–L79` dead.
2. **Unconditional `stdout` spam (`verbose=False` ignored in helpers):** Even with `verbose=False`, `load_elevation_profile`, `create_property_functions_from_npz`, `solve_steady_state`, `create_boundary_conditions_from_schedule`, `run_transient_simulation`, `compute_line_pack` (`[LINEPACK_DEBUG]`), `compute_mass_conservation_error` (`[MASS_CONS_DEBUG]`), and `run_pipeline_simulation` (`[DRIFT_DEBUG]`, `L537/L556/L572/L593`) print ~35 lines to `stdout`. Batch callers must wrap calls in `contextlib.redirect_stdout` (as `runner.py:269` does).
3. **In-place mutation of input dataclasses:** `run_pipeline_simulation` mutates `pipeline_config.dz_array` (`L440`), `fluid_config.viscosity_func` (`L449`), and `operating_cond.mass_flow` or `operating_cond.p_outlet` (`steady_state.py:240, 313`). Re-using config instances across runs carries mutated state forward.
4. **Initial $t=0$ shock when schedules/drift disagree with `solve_steady_state`:** `p_steady` is solved for `operating_cond.mass_flow`, whereas `m0` is initialized to $\tfrac{1}{2}(\dot{m}_{\text{in}}(0) + \dot{m}_{\text{out}}(0))$ *after* `boundary_conditions_override` and `drift_info` are applied (`L569–L575`). If $\dot{m}_{\text{in}}(0)$ or $\dot{m}_{\text{out}}(0)$ differs from the BVP root (for instance when `drift_info` subtracts `1.45 kg/s` or SCADA `t=0` flow differs from steady equilibrium), `p_steady` and `m0` are not in momentum balance at $t=0$, launching an immediate acoustic adjustment wave.
5. **`relative_error` explodes to $>10^7\%$ during balanced flow:** In `compute_mass_conservation_error` (`L330`), dividing floating-point gradient noise (`~1e-7 kg/s`) by `abs(net_flow) + 1e-12` when `net_flow == 0` yields `mean_rel_error ≈ 1.16e7%` and `max_rel_error ≈ 2.67e9%` (verified above). Always prefer `mean_abs_error`, `rms_error`, or `norm_mean_abs_error`.
6. **Control-volume total $N/(N-1) \cdot A L$:** In `compute_line_pack` (`L232–L237`), `total_volume = V_node * N = A * dx * N` equals $\frac{40}{39} A L = 538{,}926.7\text{ m}^3$ instead of true geometric pipe volume $A L = 525{,}453.5\text{ m}^3$ (`+2.56%`). Consistent with `create_capacitance_function` so $dM/dt = \dot{m}_{\text{in}} - \dot{m}_{\text{out}}$ holds.
7. **Deprecated `np.trapz` (`L326`):** `np.trapz(net_flow, times)` is called inside `[MASS_CONS_DEBUG]`; NumPy 2.0+ deprecates/removes `np.trapz` in favour of `np.trapezoid`.
8. **Unused imports & parameters:** `from datetime import datetime, timedelta` and `from engine.utils import rmse, r_squared` (`L36–L38`), plus parameters `kc_model` and `**kwargs` (`L389, L394`) and `fluid_config` in `compute_line_pack` (`L191`), are unused.

---

## 7. Cross-References

- Semi-discrete ODE RHS & Numba kernels: [transient_kernels.md](transient_kernels.md)
- Steady-state initialization (`solve_steady_state`): [steady_state.md](steady_state.md)
- Schedule-to-callable ramps (`create_boundary_conditions_from_schedule`): [boundary_conditions.md](boundary_conditions.md)
- PVT NPZ table & elevation loader: [properties.md](properties.md)
- Darcy friction factor closure: [friction.md](friction.md)
- Empirical $k_c$ and mass-drift calibration: [geo_calibration.md](geo_calibration.md)
- Result summary printer: [summary.md](summary.md) and plotting suite: [plotting.md](plotting.md)

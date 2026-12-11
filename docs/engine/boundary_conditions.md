---
id: REF-ENGINE-BOUNDARY-CONDITIONS
title: "Boundary Condition Schedules (engine/boundary_conditions.py)"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/theory
aliases:
  - "Engine Boundary Conditions"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/boundary_conditions.py"
---

# Boundary Condition Schedules (`engine/boundary_conditions.py`)

Source: [`engine/boundary_conditions.py`](../../engine/boundary_conditions.py) (308 lines).

## Purpose and Architectural Role

The semi-discrete ODE system in [`transient_kernels.py`](transient_kernels.md) imposes **Neumann (flow–flow) hydraulic boundary conditions** and **prescribed endpoint temperatures** at every RHS evaluation $t \in [0, t_{\text{end}}]$:

- Inlet mass flow $\dot{m}_{\text{in}}(t)$ $[\text{kg/s}]$ at Inlet ($x = 0$),
- Outlet mass flow $\dot{m}_{\text{out}}(t)$ $[\text{kg/s}]$ at Outlet ($x = L$),
- Inlet gas temperature $T_{\text{in}}(t)$ $[\text{K}]$ at Inlet ($x = 0$),
- Outlet gas temperature $T_{\text{out}}(t)$ $[\text{K}]$ at Outlet ($x = L$).

`engine/boundary_conditions.py` converts discrete event schedules (trigger times in hours + target flow multipliers or absolute temperatures in Kelvin) into continuous, piecewise-linear functions $f: \mathbb{R} \to \mathbb{R}$ wrapped in the [`BoundaryConditions`](data_structures.md) dataclass. Replacing instantaneous step jumps with finite-duration linear ramps ($\tau > 0$) prevents stiff derivative spikes during adaptive RK45 integration.

### How Boundary Conditions Enter the System (Two Paths)

Not every simulation goes through `engine/boundary_conditions.py` — callers use two distinct paths into [`run_pipeline_simulation`](simulation.md):

| Caller / Mode | Factory Used | Interpolation Kernel | Reference |
|---|---|---|---|
| Engine default / `"multiplier"` mode | `engine.boundary_conditions.create_boundary_conditions_from_schedule` | Piecewise-linear (`scipy.interpolate.interp1d`, `kind='linear'`), `transition_time` in **seconds** | [`simulation.py:519`](../../engine/simulation.py#L519-L527) |
| Synthetic dataset generator (`data_generation`) & custom callers | `runner.build_boundary_conditions` $\to$ `runner.make_absolute_bc` (or custom callable via `boundary_conditions_override`) | $C^\infty$ normalized **logistic sigmoid** on $[-6, 6]$, `transition_time` in **hours** ($\times 3600$ inside `make_absolute_bc`), or caller-supplied piecewise callables | [`data_generation/simulation/runner.py:58-203`](../../data_generation/simulation/runner.py#L58-L203) |

Unit tests: [`tests/test_boundary_logic.py`](../../tests/test_boundary_logic.py) (3 tests exercising scalar and per-event array `transition_time` on `create_step_boundary_condition` and `create_temperature_boundary_condition`).

Cross-links: [README.md](README.md) · [simulation.md](simulation.md) · [transient_kernels.md](transient_kernels.md) · [data_structures.md](data_structures.md).

---

## Mathematical Formulation of Piecewise-Linear Ramps

Given $K \ge 1$ scheduled events with trigger times $t_k^{\text{hr}}$ $[\text{h}]$ ($k = 0, \dots, K-1$), target values $v_k$ (either $v_k = \mu_k \cdot v_{\text{base}}$ $[\text{kg/s}]$ for flow multipliers $\mu_k$, or $v_k = T_k$ $[\text{K}]$ for temperature schedules), and transition durations $\tau_k \ge 0$ $[\text{s}]$:

1. Convert start times to seconds: $t_{k,\text{start}} = 3600\,t_k^{\text{hr}}$ and $t_{k,\text{end}} = t_{k,\text{start}} + \tau_k$.
2. Initialize the holding state prior to the first event as $v_{-1} \equiv v_0$ (`current_val = schedule_multipliers[0] * base_value` at `boundary_conditions.py:60`, or `schedule_values[0]` at `:130`).
3. Unroll $2K + 1$ knot pairs $(\hat{t}_m, \hat{v}_m)$:

$$
(\hat{t}, \hat{v}) = \Bigl[\underbrace{(t_{0,\text{start}}, v_0),\ (t_{0,\text{end}}, v_0)}_{k=0\text{ (flat baseline)}},\ (t_{1,\text{start}}, v_0),\ (t_{1,\text{end}}, v_1),\ \dots,\ (t_{K-1,\text{start}}, v_{K-2}),\ (t_{K-1,\text{end}}, v_{K-1}),\ (10^{10}, v_{K-1})\Bigr]
$$

Assuming non-overlapping chronological ramps ($t_{0,\text{start}} \le t_{0,\text{end}} \le t_{1,\text{start}} \le \dots \le t_{K-1,\text{end}} < 10^{10}$), the resulting function $f(t)$ is:

$$
f(t) = \begin{cases}
v_0, & t < t_{1,\text{start}} \\[4pt]
v_{k-1} + \dfrac{t - t_{k,\text{start}}}{\tau_k}\,(v_k - v_{k-1}), & t_{k,\text{start}} \le t \le t_{k,\text{start}} + \tau_k \quad (k \ge 1,\ \tau_k > 0) \\[8pt]
v_k, & t_{k,\text{start}} + \tau_k < t < t_{k+1,\text{start}} \quad (1 \le k \le K-2) \\[4pt]
v_{K-1}, & t \ge t_{K-1,\text{start}} + \tau_{K-1}
\end{cases}
$$

> **Key consequence of `current_val = v_0` (`:60, :130`):** Event $k = 0$ **always transitions from $v_0$ to $v_0$** (a flat segment), regardless of `base_value`! For example, if `base_value = 100.0`, `schedule_times_hr = [1.0, 2.0]`, and `schedule_multipliers = [0.5, 1.0]`, then $f(0) = 50.0\ \text{kg/s}$ (not $100.0\ \text{kg/s}$), stays at $50.0\ \text{kg/s}$ across $[0, 7200\ \text{s}]$, and only ramps $50 \to 100\ \text{kg/s}$ starting at $t = 7200\ \text{s}$. This exact behavior is asserted in [`tests/test_boundary_logic.py:15-29`](../../tests/test_boundary_logic.py#L15-L29). To start at `base_value` and drop to $0.5\times$ at $t = 1\ \text{h}$, the schedule must include an explicit $t = 0$ anchor: `times_hr = [0.0, 1.0]`, `multipliers = [1.0, 0.5]`.

---

## Public and Internal Functions

### 1. `create_step_boundary_condition` (`boundary_conditions.py:21-97`)

```python
def create_step_boundary_condition(
    base_value: float,
    schedule_times_hr: np.ndarray,
    schedule_multipliers: np.ndarray,
    transition_time: float = 1800.0,
    bc_type: str = "outlet"
) -> Callable:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `base_value` | `float` | `kg/s` | *required* | Reference steady-state mass flow rate multiplied by `schedule_multipliers`. |
| `schedule_times_hr` | `np.ndarray \| Sequence[float]` | `hours` | *required* | Chronological event start times $t_k^{\text{hr}}$ (length $K \ge 1$). |
| `schedule_multipliers` | `np.ndarray \| Sequence[float]` | `-` | *required* | Dimensionless multipliers $\mu_k$ applied to `base_value` (length $K$). |
| `transition_time` | `float \| list \| np.ndarray` | `s` | `1800.0` | Ramp duration $\tau$. Scalar applies to every event; `list` or `np.ndarray` (`isinstance(..., (np.ndarray, list))` at `:66`) supplies per-event $\tau_k$ (`float(transition_time[i])`). |
| `bc_type` | `str` | — | `"outlet"` | Label printed in stdout log (`f"  > {bc_type.capitalize()} Flow BC: ..."` at `:55`). |

#### Nested Closure & Return Value

- **Nested function:** `bc_function(t: float) -> float` (`boundary_conditions.py:94-95`) evaluates `float(interp_func(t))` where `interp_func = scipy.interpolate.interp1d(..., kind='linear', bounds_error=False, fill_value=(flow_values[0], flow_values[-1]))` (`:86-92`).
- **Returns:** `bc_function: Callable[[float], float]` mapping simulation time $t$ $[\text{s}]$ to mass flow $[\text{kg/s}]$.

---

### 2. `create_temperature_boundary_condition` (`boundary_conditions.py:100-165`)

```python
def create_temperature_boundary_condition(
    schedule_times_hr: np.ndarray,
    schedule_values: np.ndarray,
    transition_time: float = 1800.0,
    bc_type: str = "outlet"
) -> Callable:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `schedule_times_hr` | `np.ndarray \| Sequence[float]` | `hours` | *required* | Chronological event start times $t_k^{\text{hr}}$ (length $K \ge 1$). |
| `schedule_values` | `np.ndarray \| Sequence[float]` | `K` | *required* | Absolute target temperatures $T_k$ at each event (length $K$). |
| `transition_time` | `float \| list \| np.ndarray` | `s` | `1800.0` | Scalar or per-event ramp duration $\tau_k$ (`:137-140`). |
| `bc_type` | `str` | — | `"outlet"` | Label printed to stdout (`:126`). |

#### Nested Closure & Return Value

- **Nested function:** `bc_function(t: float) -> float` (`boundary_conditions.py:162-163`), identical linear `interp1d` construction (`:154-160`) using absolute Kelvin values instead of `multiplier * base_value`.
- **Returns:** `bc_function: Callable[[float], float]` mapping $t$ $[\text{s}]$ to temperature $[\text{K}]$.

---

### 3. `create_constant_boundary_condition` (`boundary_conditions.py:168-175`)

```python
def create_constant_boundary_condition(value: float, bc_type: str = "unknown") -> Callable:
```

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `value` | `float` | `kg/s` | *required* | Constant mass flow returned for all $t$. |
| `bc_type` | `str` | — | `"unknown"` | Label for stdout log (`:170`). |

- **Nested function:** `bc_function(t: float) -> float` (`boundary_conditions.py:172-173`) returning `value` directly (no `interp1d` overhead).

---

### 4. `create_constant_temperature_boundary_condition` (`boundary_conditions.py:178-185`)

```python
def create_constant_temperature_boundary_condition(value: float, bc_type: str = "unknown") -> Callable:
```

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `value` | `float` | `K` | *required* | Constant temperature returned for all $t$. |
| `bc_type` | `str` | — | `"unknown"` | Label for stdout log (`:180`). |

- **Nested function:** `bc_function(t: float) -> float` (`boundary_conditions.py:182-183`) returning `value`.

---

### 5. `create_shutoff_boundary_condition` (`boundary_conditions.py:188-202`)

```python
def create_shutoff_boundary_condition(
    shutoff_time: float,
    initial_value: float,
    bc_type: str = "unknown"
) -> Callable:
```

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `shutoff_time` | `float` | `s` | *required* | Simulation time $t_{\text{shut}}$ **in seconds** (unlike `schedule_times_hr` which is in hours!) at which flow drops instantaneously to `0.0`. |
| `initial_value` | `float` | `kg/s` | *required* | Flow rate returned for $t < t_{\text{shut}}$. |
| `bc_type` | `str` | — | `"unknown"` | Label for stdout log (`:197`). |

- **Nested function:** `bc_function(t: float) -> float` (`boundary_conditions.py:199-200`) returning `0.0 if t >= shutoff_time else initial_value`.
- **Status:** Exported via `engine/__init__.py`, **unused** anywhere in `engine/` or `data_generation/`. Introduces a true $C^{-1}$ step discontinuity.

---

### 6. `create_boundary_conditions_from_schedule` (`boundary_conditions.py:205-308`)

```python
def create_boundary_conditions_from_schedule(
    base_mass_flow: float,
    T_inlet_base: float,
    T_outlet_base: float,
    inlet_schedule: Optional[dict] = None,
    outlet_schedule: Optional[dict] = None,
    inlet_temp_schedule: Optional[dict] = None,
    outlet_temp_schedule: Optional[dict] = None,
) -> BoundaryConditions:
```

#### Parameters

| Name | Type | Units | Default | Description |
|---|---|---|---|---|
| `base_mass_flow` | `float` | `kg/s` | *required* | Steady-state reference flow rate (typically `operating_cond.mass_flow` after `solve_steady_state`). |
| `T_inlet_base` | `float` | `K` | *required* | Baseline inlet temperature used when `inlet_temp_schedule is None`. |
| `T_outlet_base` | `float` | `K` | *required* | Baseline outlet temperature used when `outlet_temp_schedule is None`. |
| `inlet_schedule` | `Optional[dict]` | — | `None` | Flow schedule dict `{'times_hr': ..., 'multipliers': ..., 'transition_time': ...}` (`transition_time` optional, defaults to `1800.0` s at `:256`). If `None`, uses constant `base_mass_flow`. |
| `outlet_schedule` | `Optional[dict]` | — | `None` | Outlet flow schedule dict (same schema; `transition_time` default `1800.0` s at `:269`). If `None`, uses constant `base_mass_flow`. |
| `inlet_temp_schedule` | `Optional[dict]` | — | `None` | Inlet temperature dict `{'times_hr': ..., 'values': ..., 'transition_time': ...}` (`values` in K; `transition_time` default `1800.0` s at `:281`). If `None`, uses constant `T_inlet_base`. |
| `outlet_temp_schedule` | `Optional[dict]` | — | `None` | Outlet temperature dict (same schema; `transition_time` default `1800.0` s at `:293`). If `None`, uses constant `T_outlet_base`. |

#### Algorithm & Return Value

1. Prints banner `BOUNDARY CONDITIONS` and `Base Mass Flow` in `kg/h` (`base_mass_flow * 3600`, `:246`).
2. Builds `inlet_func` and `outlet_func` via `create_constant_boundary_condition` (when schedule is `None`) or `create_step_boundary_condition` (`:248-271`).
3. Builds `Tinlet_func` and `Toutlet_func` via `create_constant_temperature_boundary_condition` (when schedule is `None`) or `create_temperature_boundary_condition` (`:273-295`).
4. Evaluates all four callables at `t_test = 0.0` and logs initial flows and temperatures (`:298-301`).
5. Returns `BoundaryConditions(inlet_flow_func=inlet_func, outlet_flow_func=outlet_func, Tinlet_func=Tinlet_func, Toutlet_func=Toutlet_func)` (`:303-308`).

---

## Configuration Keys & Schedule Schemas

When `run_pipeline_simulation` (`simulation.py:495-527`) is called without `boundary_conditions_override`:
- **Built-in fallback schedules (`simulation.py:498-507`):**
  - `inlet_schedule = {'times_hr': np.array([0.0, 2.0, 6.0]), 'multipliers': np.array([1.0, 0.7, 1.0]), 'transition_time': 600.0}`
  - `outlet_schedule = {'times_hr': np.array([0.0, 6.0]), 'multipliers': np.array([1.0, 1.2]), 'transition_time': 1800.0}`
  - `inlet_temp_schedule = None`, `outlet_temp_schedule = None`
- **JSON schedule keys (`configs/simulation_config.json`):**
  - `"bc_mode"`: `"multiplier"` (routes through `create_boundary_conditions_from_schedule`) or `"absolute"` (absolute flow schedules in `kg/s` supplied via `boundary_conditions_override`).
  - `"inlet_times_hr"`, `"outlet_times_hr"` (`hours`), `"inlet_multipliers"` / `"inlet_abs_values"`, `"outlet_multipliers"` / `"outlet_abs_values"`, `"inlet_transition"` (`3600.0` s in shipped config), `"outlet_transition"` (`3600.0` s).

---

## Worked Example (Verified with `./venv/bin/python`)

```python
import numpy as np
from engine.boundary_conditions import create_boundary_conditions_from_schedule

bc = create_boundary_conditions_from_schedule(
    base_mass_flow=100.0,
    T_inlet_base=319.15,
    T_outlet_base=291.01,
    inlet_schedule={
        "times_hr": np.array([0.0, 1.0]),
        "multipliers": np.array([1.0, 0.8]),
        "transition_time": 600.0,   # 10-minute ramp starting at t = 3600 s
    },
    outlet_schedule=None,           # constant 100.0 kg/s
    inlet_temp_schedule={
        "times_hr": np.array([0.0, 2.0]),
        "values": np.array([319.15, 310.0]),
        "transition_time": 1200.0,  # 20-minute ramp starting at t = 7200 s
    },
    outlet_temp_schedule=None,      # constant 291.01 K
)

print("m_in(t):", [round(bc.inlet_flow_func(t), 4) for t in [0, 3600, 3900, 4200, 7200]])
print("T_in(t):", [round(bc.Tinlet_func(t), 4) for t in [0, 7200, 7800, 8400]])
```

Verified output:
```text
m_in(t): [100.0, 100.0, 90.0, 80.0, 80.0]
T_in(t): [319.15, 319.15, 314.575, 310.0]
```

---

## Edge Cases, Invariants, and Known Bugs

1. **Overlapping ramps distort ramp timing and slope silently (`boundary_conditions.py:71-78, 86-92`) — Bug:**
   If event $k$ has $t_{k,\text{start}} + \tau_k > t_{k+1,\text{start}}$ (for example, `times_hr = [0.0, 0.25]` i.e. $0\ \text{s}$ and $900\ \text{s}$ with $\tau = 1800\ \text{s}$), the raw knot sequence `[(0, 100), (1800, 100), (900, 100), (2700, 50)]` is **non-monotonic**. Because `scipy.interpolate.interp1d` defaults to `assume_sorted=False`, SciPy silently sorts `time_points_sec` and permutes `flow_values` to `[(0, 100), (900, 100), (1800, 100), (2700, 50)]` — delaying the ramp start from $900\ \text{s}$ to $1800\ \text{s}$ and doubling its slope ($1800 \to 2700\ \text{s}$ instead of $900 \to 2700\ \text{s}$, verified in Python). With three overlapping events of mixed sign, sorting swaps intermediate target values into the wrong timestamps, creating non-physical sawtooth spikes without raising an error. (By contrast, `data_generation/simulation/runner.py:86` explicitly checks `if i > 0 and t_start < time_points[-1]:` and pops the previous endpoint, whereas `engine/boundary_conditions.py` lacks that guard.)
2. **Instantaneous step (`transition_time = 0.0`) creates duplicate knots (`:71-78`):**
   When $\tau_k = 0$, `time_points_sec` contains duplicate $x$-values `[..., t_start, t_start, ...]`. In SciPy 1.11.4, `interp1d(..., kind='linear')` uses `np.searchsorted(..., side='right')`, so $f(t)$ evaluates cleanly as a right-continuous step ($f(t_{\text{start}}^-) = v_{k-1}$, $f(t_{\text{start}}) = v_k$, verified at `t = 3600.0 -> 80.0`), but introduces a true $C^{-1}$ jump discontinuity into the ODE RHS that forces `solve_ivp` to reject steps down to tolerance limits. Prefer a small positive $\tau_k > 0$ unless testing step responses.
3. **Empty schedule raises `IndexError` (`:60, :130`):**
   Passing `schedule_times_hr = []` / `schedule_multipliers = []` crashes immediately on `schedule_multipliers[0]`. Use `inlet_schedule=None` for constant BCs.
4. **Tuple `transition_time` treated as scalar (`:66, :137`):**
   `isinstance(transition_time, (np.ndarray, list))` excludes `tuple`; passing `(600.0, 1200.0)` triggers `TypeError: float() argument must be a string or a real number, not 'tuple'` at `:69`.
5. **Unit mismatch across modules (`s` vs `hr`):**
   `engine/boundary_conditions.py` takes `transition_time` in **seconds** (e.g., `1800.0` s), whereas `data_generation/simulation/runner.py:82-84` takes `transition_time` in **hours** and multiplies by `3600.0`. Moreover, `create_shutoff_boundary_condition` takes `shutoff_time` in **seconds**, while all other functions in `boundary_conditions.py` take `schedule_times_hr` in **hours**.
6. **Schedules surpassing `1e10` s (`~317 years`) (`:83, :151`):**
   Appending `time_points_sec.append(1e10)` assumes all schedule times satisfy $t_{K-1,\text{end}} < 10^{10}\ \text{s}$, which holds for all realistic pipeline runs.
7. **Unconditional `print()` calls:**
   Every factory function prints directly to `stdout` with no `verbose` parameter; bulk callers (such as `data_generation/simulation/runner.py`) wrap engine calls in `contextlib.redirect_stdout`.

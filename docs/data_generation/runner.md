---
id: REF-DG-RUNNER
title: "data_generation/simulation/runner.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Runner"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/runner.py"
  - "data_generation/runner.py"
---

# `data_generation/simulation/runner.py`

Verified against `data_generation/simulation/runner.py` (352 lines) and `engine/simulation.py`.

---

## 1. Overview

`data_generation/simulation/runner.py` is the adapter between `data_generation`'s `Scenario` / `SimulationConfig` dataclasses and the `engine/` physics solver (`import engine as pt`). It contains four public definitions:

1. **`SimulationResult`** (`runner.py:21`) — Standardized container for ODE solver time-series arrays, spatial fields, linepack, mass-conservation error, and failure tracebacks.
2. **`make_absolute_bc`** (`runner.py:58`) — Converts discrete `(times_hr, values, transition)` schedule vectors into a smooth $C^\infty$ piecewise-logistic callable $f(t_{\text{seconds}}) \to \text{kg/s}$.
3. **`build_boundary_conditions`** (`runner.py:147`) — Routes `Scenario` schedules and isothermal boundary temperatures into `engine.boundary_conditions.BoundaryConditions`.
4. **`run_single_scenario`** (`runner.py:206`) — Instantiates `engine` configs, runs `pt.run_pipeline_simulation` with `stdout` suppressed, back-synchronizes `scenario.initial_conditions`, extracts staggered boundary arrays, and catches solver exceptions.

---

## 2. `SimulationResult` Dataclass (`runner.py:21-55`)

| Field | Type | Shape | Units | Default | Source in `pt.run_pipeline_simulation` Output (`runner.py:298-343`) |
|---|---|---|---|---|---|
| `status` | `str` | — | — | — | `"SUCCESS"` or `"FAILED"` |
| `reason` | `str` | — | — | — | `""` on success; `f"{type(e).__name__}: {e}\n{traceback.format_exc()}"` on exception |
| `times` | `Optional[np.ndarray]` | `(M,)` | $\text{s}$ | `None` | `results["times"]` (`sol.t`, non-uniform adaptive RK45 timestamps) |
| `inlet_pressure` | `Optional[np.ndarray]` | `(M,)` | $\text{Pa}$ | `None` | `results["pressures"][0, :]` (node `0`, Inlet) |
| `inlet_flow` | `Optional[np.ndarray]` | `(M,)` | $\text{kg/s}$ | `None` | `results["mass_flows"][0, :]` (center of segment `0`) |
| `inlet_temperature` | `Optional[np.ndarray]` | `(M,)` | $\text{K}$ | `None` | `results["temperatures"][0, :]` if key exists, else constant `T_inlet` *(always constant; see §6.2)* |
| `outlet_pressure` | `Optional[np.ndarray]` | `(M,)` | $\text{Pa}$ | `None` | `results["pressures"][N - 1, :]` (node `N - 1`, Outlet) |
| `outlet_flow` | `Optional[np.ndarray]` | `(M,)` | $\text{kg/s}$ | `None` | `results["mass_flows"][N - 2, :]` (center of last segment `N - 2`) |
| `outlet_temperature` | `Optional[np.ndarray]` | `(M,)` | $\text{K}$ | `None` | `results["temperatures"][N - 1, :]` if key exists, else constant `T_outlet` *(always constant)* |
| `full_pressures` | `Optional[np.ndarray]` | `(N, M)` | $\text{Pa}$ | `None` | `results["pressures"]` iff `config.save_full_state` is `True`, else `None` |
| `full_mass_flows` | `Optional[np.ndarray]` | `(N-1, M)` | $\text{kg/s}$ | `None` | `results["mass_flows"]` iff `config.save_full_state` is `True`, else `None` |
| `full_temperatures` | `Optional[np.ndarray]` | `None` | $\text{K}$ | `None` | `results.get("temperatures")` iff `config.save_full_state`, **always `None`** because `engine` omits `"temperatures"` |
| `linepack` | `Optional[np.ndarray]` | `(M,)` | $\text{kg}$ | `None` | `results.get("line_pack", np.zeros_like(times))` |
| `mass_conservation_error` | `Optional[float]` | scalar | $\%$ (or $\text{kg/s}$) | `None` | `results.get("conservation", {}).get("norm_mean_abs_error", 0.0)` |
| `solver_metadata` | `Optional[Dict[str, Any]]` | — | — | `None` | `results.get("solver_info", {})` (**always `{}`** because `engine` omits `"solver_info"`) |

---

## 3. `make_absolute_bc` (`runner.py:58-144`)

```python
def make_absolute_bc(
    times_hr: Sequence[float],
    values: Sequence[float],
    transition: float | Sequence[float],
) -> Callable[[float], float]:
```

### Parameters

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `times_hr` | `list` / `np.ndarray` | $\text{h}$ | — | Sequence of ramp **start** timestamps (converted internally to seconds via `* 3600.0`). |
| `values` | `list` / `np.ndarray` | $\text{kg/s}$ | — | Target mass-flow values reached at the **end** of each transition. |
| `transition` | `float` \| `list` \| `np.ndarray` | $\text{h}$ | — | Scalar ramp duration or per-knot sequence (missing trailing entries default to `0.0`, `line 82`). |

### Step-by-Step Knot Unrolling & Normalized Sigmoid Equation

1. **Empty schedule guard (`lines 70-71`):** If `len(times_hr) == 0`, returns `lambda t: values[0] if len(values) > 0 else 0.0`.
2. **Knot unrolling (`lines 73-105`):**
   Initializes `current_val = values[0]`. For each index $i = 0, \dots, K-1$:
   - Converts $t_{\text{start}} = 3600 \cdot \text{times\_hr}[i]$ and $t_{\text{trans}} = 3600 \cdot \text{transition}[i]$.
   - **Backward-time safeguard (`lines 86-93`):** If $i > 0$ and $t_{\text{start}} < \text{time\_points}[-1]$ (i.e. previous transition overlapped into $t_{\text{start}}$), pops the previous `(time_points[-1], flow_vals[-1])` pair before appending.
   - Appends two knots: $(t_{\text{start}},\, \text{current\_val})$ and $(t_{\text{start}} + t_{\text{trans}},\, \text{values}[i])$, then sets `current_val = values[i]`.
   - Finally appends a sentinel knot $(10^{10},\, \text{current\_val})$ (`lines 103-104`).
3. **Exact $[0, 1]$-Normalized Logistic Interpolation (`lines 112-144`):**
   > [!NOTE]
   > Despite the docstring at `line 65` saying *"continuous linear interpolator"*, `sigmoid_interp` actually implements a **rescaled logistic S-curve** so $\dot{m}(t)$ has zero slope at both knot endpoints ($C^1$ smooth transitions reduce ODE stiffness in `solve_ivp`).

   Precomputes endpoint constants on $[-6, 6]$:
   $$s_{\min} = \frac{1}{1 + e^{6}} \approx 0.0024726, \qquad s_{\max} = \frac{1}{1 + e^{-6}} \approx 0.9975274, \qquad s_{\text{range}} = s_{\max} - s_{\min}$$
   Given query time $t \in \mathbb{R}$ (seconds):
   - Clamps $t \le t_0 \implies v_0$ and $t \ge t_{n-1} \implies v_{n-1}$.
   - Linearly scans `idx` (`lines 124-127`) to find the active interval $[t_k, t_{k+1}]$ with $t_k \le t < t_{k+1}$.
   - If $t_k == t_{k+1}$, returns $v_{k+1}$ (**instantaneous jump**); if $v_k == v_{k+1}$, returns $v_k$ (**flat hold**).
   - Otherwise maps $\tau = \frac{t - t_k}{t_{k+1} - t_k} \in [0, 1]$ to $x = 12(\tau - 0.5) \in [-6, 6]$ and returns:
     $$f(t) = v_k + (v_{k+1} - v_k) \cdot \frac{\frac{1}{1 + e^{-12(\tau - 0.5)}} - s_{\min}}{s_{\max} - s_{\min}}$$
     which satisfies $f(t_k) = v_k$ and $f(t_{k+1}) = v_{k+1}$ to machine precision.

---

## 4. `build_boundary_conditions` (`runner.py:147-203`)

```python
def build_boundary_conditions(
    scenario: Scenario, config: SimulationConfig
) -> BoundaryConditions:
```

### Complete Schedule Routing Truth Table (`lines 161-189`)

`build_boundary_conditions` selects **either** `event` **or** `pre` for each boundary — it **never** concatenates `pre_event_schedule + event_schedule + post_event_schedule` (noted in the inline comment at `line 160`).

| `scenario.scenario_family` | `event.get("is_dual")` | `"inlet"` in family? | `"outlet"` in family? | `"combined"` in family? | Resulting `inlet_sched` | Resulting `outlet_sched` |
|---|---|---|---|---|---|---|
| `inlet_shutdown` | **`True`** | Yes | No | No | `event["inlet"]` | `event["outlet"]` (ESD trip) |
| `fsm_continuous` | **`True`** | No | No | No | `event["inlet"]` | `event["outlet"]` (slow drift) |
| `inlet_reduction` | `False` | **Yes** | No | No | `event` *(flat before $t_{\text{ev}}$)* | `pre` |
| `inlet_recovery` | `False` | **Yes** | No | No | `event` *(flat before $t_{\text{ev}}$)* | `pre` |
| `outlet_withdrawal_change` | `False` | No | **Yes** | No | `pre` | `event` *(flat before $t_{\text{ev}}$)* |
| `combined_disturbance` | `False` | No | No | **Yes** | `event` | `event` *(identical)* |
| **`maintenance_intervention`** | `False` | **No!** | **No!** | **No!** | **`pre` (BUG!)** | **`pre` (BUG!)** |
| `no_event_control` | `False` | No | No | No | `pre` | `pre` |

Boundary temperatures are constant lambdas `T_in_func = lambda t: T_in` and `T_out_func = lambda t: T_out` (`lines 192-196`).

---

## 5. `run_single_scenario` (`runner.py:206-352`)

```python
def run_single_scenario(
    scenario: Scenario, config: SimulationConfig
) -> SimulationResult:
```

### Step-by-Step Translation & Execution

1. **`pt.PipelineConfig` (`lines 220-226`):** Sets `length`, `diameter`, `roughness`, `elevation_change=0.0` (overridden inside `engine` by `elevation_file`), `n_nodes`.
2. **`pt.FluidConfig` (`line 229`):** `name=config.simulator.fluid_name`, `viscosity=None`.
3. **`pt.OperatingConditions` (`lines 232-240`):** Passes `mass_flow`, `p_inlet`, `p_outlet`, `T_inlet`, `T_outlet` from `scenario.initial_conditions`, and converts trip gauge pressure from `barg` to absolute `Pa`:
   $$P_{\text{trip,Pa}} = \texttt{outlet\_trip\_pressure\_barg} \times 10^5 + 101\,325.0$$
   *(Equivalent to `(barg + 1.01325) * 1e5`.)*
4. **`pt.SimulationConfig` (`lines 243-253`):** Sets `t_end=scenario.simulation_end`, `rtol`, `atol`, `max_step`, `use_lookup_table=False`, `use_lru_cache=False`, `lookup_table_points=2000`, and dynamically attaches two extra attributes consumed by `engine/simulation.py`'s terminal pressure event:
   - `setattr(simulation, "min_pressure_Pa", config.validation.pressure_min_Pa)`
   - `setattr(simulation, "n_nodes", config.simulator.n_nodes)`
5. **`pt.DataFilesConfig` & `BoundaryConditions` (`lines 256-262`):** Points to `pvt_file` and `elevation_file` and builds `bc`.
6. **Engine Call with `stdout` Redirection (`lines 269-286`):**
   Redirects `sys.stdout` to `os.devnull` and invokes `pt.run_pipeline_simulation(...)` with:
   - `fixed_mass_flow=False`
   - `kc_multiplier=scenario.kc_multiplier`
   - `roughness_multiplier=scenario.roughness_multiplier`
   - `drift_info={'enabled': False, 'value': scenario.inlet_drift_kg_s, 'policy': 'inlet'}`
7. **Initial Condition Synchronization (`lines 289-293`):**
   Updates `scenario.initial_conditions["mass_flow"]`, `["p_outlet"]`, and `["p_inlet"]` from `results["config"]["operating"]`.
8. **Staggered Spatial Extraction (`lines 298-324`):**
   In `engine`'s staggered grid, pressures live on $N$ nodes (`0 .. N-1`) while mass flows live on $N - 1$ segments (`0 .. N-2`). Thus `inlet_p = pressures[0, :]`, `outlet_p = pressures[N - 1, :]`, `inlet_m = mass_flows[0, :]`, and `outlet_m = mass_flows[N - 2, :]`.
9. **Exception Handling (`lines 345-352`):** Any `Exception` returns `SimulationResult(status="FAILED", reason=...)` with full traceback so a single stiff scenario never crashes a `multiprocessing.Pool` worker.

---

## 6. Worked Python Example (Verified)

```python
from data_generation.simulation.runner import make_absolute_bc

# 1-hour S-curve ramp starting at t = 2.0 h from 114.0 -> 80.0 kg/s
bc_fn = make_absolute_bc(
    times_hr=[0.0, 2.0, 90.0],
    values=[114.0, 80.0, 80.0],
    transition=[0.0, 1.0, 0.0],
)

for t_hr in [0.0, 2.0, 2.25, 2.5, 2.75, 3.0, 10.0]:
    print(f"t = {t_hr:5.2f} h -> q = {bc_fn(t_hr * 3600.0):6.2f} kg/s")
# t =  0.00 h -> q = 114.00 kg/s
# t =  2.00 h -> q = 114.00 kg/s
# t =  2.25 h -> q = 112.46 kg/s
# t =  2.50 h -> q =  97.00 kg/s  (exact midpoint)
# t =  2.75 h -> q =  81.54 kg/s
# t =  3.00 h -> q =  80.00 kg/s
# t = 10.00 h -> q =  80.00 kg/s
```

---

## 7. Known Bugs & Gotchas

1. **`maintenance_intervention` event is completely ignored (`runner.py:165-180`):**
   Because `"inlet"` is not a substring of `"maintenance_intervention"`, `build_boundary_conditions` assigns `pre` (pre-event history) to **both** `inlet_sched` and `outlet_sched`! Even though `maintenance_intervention` has the second-highest weight in `events.yaml` (`15.35%`) and records its ramp/hold/recovery in `manifest.parquet`'s `event_schedule_json`, the simulated trajectory never executes the maintenance event!
2. **`inlet_drift_kg_s` is sampled, saved, and disabled (`runner.py:281-285`):**
   `drift_info` is hardcoded with `'enabled': False`, so the LHS-sampled `scenario.inlet_drift_kg_s` (saved as a conditioning column in every trajectory `.parquet`) has **zero physical effect** on the simulation! (If it were enabled without adjusting validation, Check 6 `boundary_consistency` or mass balance could interact with it.)
3. **`results["temperatures"]` and `results["solver_info"]` do not exist in `engine` (`runner.py:311, 324, 342`):**
   `engine.run_pipeline_simulation` (`engine/simulation.py:647-667`) returns neither `"temperatures"` nor `"solver_info"`. Consequently:
   - `inlet_temperature` and `outlet_temperature` are always flat arrays filled from `initial_conditions`.
   - `full_temperatures` is always `None` (so `T_node_i` columns are never written to Parquet even with `--save-full-state`).
   - `solver_metadata` is always `{}`.
4. **History vs Event Mutual Exclusion on Single-Boundary Families (`runner.py:165-180`):**
   In Class B `inlet_reduction`, `inlet` is flat at `baseline` for $t < t_{\text{event}}$ while `outlet` executes the dynamic `pre_event_schedule`! Thus pre-event dynamic perturbations occur only on the *opposite* end of the pipe from the main event.

---

## 8. Cross-Links

- `engine.run_pipeline_simulation` internals: [../engine/simulation.md](../engine/simulation.md)
- `engine.boundary_conditions.BoundaryConditions`: [../engine/boundary_conditions.md](../engine/boundary_conditions.md)
- Event & history schedule generators: [events.md](events.md), [history.md](history.md)
- Multiprocessing caller: [parallel.md](parallel.md)

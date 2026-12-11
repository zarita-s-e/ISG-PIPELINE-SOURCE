---
id: REF-DG-EVENTS
title: "data_generation/simulation/events.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/fdi
  - pipetwin/training
aliases:
  - "Data Generation Events"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/events.py"
  - "data_generation/events.py"
---

# `data_generation/simulation/events.py`

Verified against `data_generation/simulation/events.py` (687 lines) and `data_generation/configs/events.yaml`.

---

## 1. Overview

`data_generation/simulation/events.py` synthesizes the primary operational anomaly or control regime starting at `event_time_hr` for each scenario, and converts abstract event descriptions into discrete schedule dictionaries consumed by `runner.make_absolute_bc`.

It supports **8 event families**:
1. `inlet_shutdown` — Complete inlet loss toward target flow with delayed Emergency Shutdown (ESD) outlet trip.
2. `inlet_reduction` — Partial inlet flow drop.
3. `inlet_recovery` — Inlet flow surge/recovery upward.
4. `outlet_withdrawal_change` — Customer demand step/ramp up or down at Outlet (outlet).
5. `combined_disturbance` — Simultaneous identical flow drop at both inlet and outlet.
6. `maintenance_intervention` — Ramp to maintenance flow, hold, and recover back to baseline.
7. `no_event_control` — Flat steady baseline control scenario.
8. `fsm_continuous` — Continuous 1-minute stochastic 4-state Markov-like schedule on inlet + slow random drift on outlet + Gaussian-filtered operational noise.

---

## 2. `EventDefinition` Dataclass (`events.py:15-54`)

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `event_type` | `str` | — | — | Boundary tag: `"inlet_flow"`, `"outlet_flow"`, `"combined"`, `"none"`, or `"fsm_continuous"`. |
| `event_time_hr` | `float` | $\text{h}$ | — | Simulation time (hours from $t=0$) when the event begins (`total_pre_incident_hr`). |
| `initial_value` | `float` | $\text{kg/s}$ | — | Pre-event steady/baseline mass flow $q_0$. |
| `target_value` | `float` | $\text{kg/s}$ | — | Post-ramp target mass flow $q_{\text{target}}$ (for FSM, final sample `flows_in[-1]`). |
| `ramp_duration_hr` | `float` | $\text{h}$ | — | Transition duration $r$ from `initial_value` to `target_value` (`0.0` for `fsm_continuous`). |
| `hold_duration_hr` | `Optional[float]` | $\text{h}$ | `None` | Maintenance hold duration (`maintenance_intervention` only). |
| `recovery_time_hr` | `Optional[float]` | $\text{h}$ | `None` | Absolute simulation time (h) when recovery ramp begins (`maintenance_intervention` only). |
| `recovery_target` | `Optional[float]` | $\text{kg/s}$ | `None` | Post-recovery mass flow (`baseline` for `maintenance_intervention`). |
| `fsm_times_hr` | `Optional[list]` | $\text{h}$ | `None` | Explicit inlet time vector (populated for both `fsm_continuous` and `inlet_shutdown`). |
| `fsm_values` | `Optional[list]` | $\text{kg/s}$ | `None` | Explicit inlet flow vector. |
| `fsm_outlet_times_hr` | `Optional[list]` | $\text{h}$ | `None` | Explicit outlet time vector. |
| `fsm_outlet_values` | `Optional[list]` | $\text{kg/s}$ | `None` | Explicit outlet flow vector. |
| `fsm_metadata` | `Optional[Dict[str, Any]]` | — | `None` | Stochastic state sequence & noise hyperparameters (`fsm_continuous` only); copied into `Scenario.metadata` (`cli.py:195`). |

---

## 3. Helper Functions

### 3.1 `s_curve_ramp` (`events.py:57-65`)

```python
def s_curve_ramp(
    start_v: float, end_v: float, duration_mins: float, dt_min: float = 1.0
) -> np.ndarray:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `start_v` | `float` | $\text{kg/s}$ | — | Starting mass flow $v_0$. |
| `end_v` | `float` | $\text{kg/s}$ | — | Ending mass flow $v_1$. |
| `duration_mins` | `float` | $\text{min}$ | — | Ramp duration in minutes. |
| `dt_min` | `float` | $\text{min}$ | `1.0` | Time discretization step. |

- **Equation:** Computes $K = \lfloor \text{duration\_mins} / \text{dt\_min} \rfloor$. If $K \le 0$, returns empty `np.array([])`. Otherwise evaluates the logistic curve on $K$ linearly spaced points $\tau_k \in [-5, 5]$:
  $$v_k = v_0 + \frac{v_1 - v_0}{1 + e^{-\tau_k}}, \qquad k = 0, \dots, K-1$$
  Note: unlike `runner.make_absolute_bc` (which rescales $[-6, 6]$ to exact $[0, 1]$), `s_curve_ramp` is unnormalized, so $v_0 + (v_1 - v_0)/(1 + e^5) \approx v_0 + 0.0067(v_1 - v_0)$ at $k=0$ and $v_0 + 0.9933(v_1 - v_0)$ at $k=K-1$.

---

### 3.2 `_generate_operational_noise` (`events.py:68-84`)

```python
def _generate_operational_noise(
    rng: np.random.Generator, length: int, std_dev: float, sigma: float = 30.0
) -> np.ndarray:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `rng` | `np.random.Generator` | — | — | Scenario RNG. |
| `length` | `int` | samples | — | Number of time steps $L$. |
| `std_dev` | `float` | $\text{kg/s}$ | — | Desired post-smoothing standard deviation $\sigma_{\text{target}}$. |
| `sigma` | `float` | samples | `30.0` | Standard deviation of the 1D Gaussian kernel (`scipy.ndimage.gaussian_filter1d`). |

- **Algorithm & Equation:**
  1. Draws white noise $z \sim \mathcal{N}(0, I_L)$.
  2. Convolves with 1D Gaussian filter: $\tilde{z} = G_\sigma * z$.
  3. Rescales empirical standard deviation $s = \operatorname{std}(\tilde{z})$ (if $L > 1$ and $s > 0$) so the output has exact amplitude $\sigma_{\text{target}}$:
     $$\eta = \tilde{z} \cdot \frac{\sigma_{\text{target}}}{\operatorname{std}(\tilde{z})}$$

---

### 3.3 `_generate_fsm_flows` (`events.py:87-307`)

```python
def _generate_fsm_flows(
    rng: np.random.Generator,
    current_inlet: float,
    current_outlet: float,
    duration_hr: float,
    dt_min: float,
    params: dict,
    env_inlet: VariableBounds,
    env_outlet: VariableBounds,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
```

Synthesizes dense uniform-step flow series of length $N_{\text{steps}} = \lfloor 60 \cdot \text{duration\_hr} / \text{dt\_min} \rfloor$ (returning `([current_inlet], [current_outlet], {})` if $N_{\text{steps}} \le 0$).

#### Step-by-Step Algorithm

1. **Inlet 4-State Loop (`lines 130-251`):**
   Normalizes `state_probs` $p = (p_0, p_1, p_2, p_3)$ to sum to `1.0` (falling back to `[1, 0, 0, 0]` if $\sum p_j \le 0$). While `current_step < total_steps`, draws $S \in \{\texttt{NOMINAL}, \texttt{SUSTAINED\_DRAFT}, \texttt{VOLATILE\_CYCLE}, \texttt{TRIP}\}$ **i.i.d.** from `norm_probs` (memoryless categorical draw; flow continuity is maintained via `curr_in`):

   | State $S$ | Sequence Appended to `q_inlet_list` | Code Default (`params.get`) | Shipped `events.yaml` |
   |---|---|---|---|
   | `NOMINAL` (`142`) | `s_curve_ramp(curr_in, target, ramp_nominal)` + hold `dur` steps at $q_{\text{target}} = \operatorname{clip}(q_{\text{base}} + \mathcal{U}(\Delta q_{\text{nom}}), q_{\min}, q_{\max})$ | `dur_nominal=[60,240]`, `flow_nominal_var=[-4,4]`, `ramp_nominal=60` | `dur=[60,720]`, `var=[-4,4]`, `ramp=360` |
   | `SUSTAINED_DRAFT` (`165`) | `s_curve_ramp(curr_in, target, ramp_draft_down)` + hold `dur` steps at $q_{\text{target}} = \operatorname{clip}(\mathcal{U}(q_{\text{sev,low}}), q_{\min}, q_{\max})$ | `dur_draft=[240,480]`, `flow_severe_low=[70,85]`, `ramp_draft_down=12` | `dur=[240,480]`, `low=[70,85]`, `ramp=12` |
   | `VOLATILE_CYCLE` (`188`) | Repeats $C \sim \mathcal{U}\{c_{\min}, c_{\max}\}$ full cycles (inclusive upper bound via `rng.integers(c0, c1 + 1)`): each cycle ramps down (`ramp_cycle_down`) to $\mathcal{U}(q_{\text{sev,low}})$, holds $\mathcal{U}\{d_{\text{cyc}}\}$, then ramps up (`ramp_cycle_up`) to $\mathcal{U}(q_{\text{sev,high}})$, holds $\mathcal{U}\{d_{\text{cyc}}\}$ | `cycle_count=[1,3]`, `flow_severe_high=[140,160]`, `dur_cycle_hold=[120,360]`, `ramp_cycle_down=90`, `ramp_cycle_up=90` | `cycle_count=[1,3]`, `high=[114,140]`, `dur=[120,720]`, `ramp=90/90` |
   | `TRIP` (`227`) | Crash `s_curve_ramp(curr_in, q_trip, ramp_trip_crash)` to $q_{\text{trip}} = \operatorname{clip}(\mathcal{U}(q_{\text{trip,low}}), q_{\min}, q_{\max})$, hold $\mathcal{U}\{d_{\text{trip}}\}$, recover `s_curve_ramp(q_trip, base_flow, ramp_trip_recover)` back to `base_flow` | `flow_trip_low=[15,30]`, `dur_trip_down=[45,120]`, `ramp_trip_crash=20`, `ramp_trip_recover=60` | `low=[40,60]`, `dur=[45,120]`, `crash=20`, `recover=60` |

   *(Note: `rng.integers(low, high)` for durations is half-open $[low, high)$, whereas `cycle_count` uses `high + 1` for closed $[c_0, c_1]$. All FSM durations and ramps are in **minutes**.)*

2. **Outlet Slow-Drift Loop (`lines 254-269`):**
   Hardcoded low-volatility demand wander around `current_outlet`: repeatedly draws $q_{\text{out,target}} = \operatorname{clip}(q_{\text{out},0} + \mathcal{U}(-3.0, 3.0),\, \text{env\_outlet.min},\, \text{env\_outlet.max})$, linearly ramps (`np.linspace`) over $\lfloor \mathcal{U}(30, 60) / \Delta t \rfloor$ steps, and holds for $\lfloor 60 \cdot \mathcal{U}(4.0, 8.0) / \Delta t \rfloor$ steps ($4\text{–}8\text{ hours}$).
3. **Truncation & Operational Noise (`lines 271-298`):**
   Truncates both lists to `[:total_steps]`, adds `_generate_operational_noise` (`noise_std_inlet=2.4`, `noise_sigma_inlet=25.0`, `noise_std_outlet=1.0`, `noise_sigma_outlet=30.0` in shipped `events.yaml`; code defaults `0.5` and `30.0`), and clips to `env_inlet` / `env_outlet`.
4. **Metadata (`lines 299-307`):**
   Returns `(final_inlet, final_outlet, {"fsm_state_sequence": state_sequence, "noise_std_inlet": ..., ...})`.

---

## 4. `generate_event` (`events.py:310-601`)

```python
def generate_event(
    rng: np.random.Generator,
    family: str,
    baseline: float,
    envelope: OperatingEnvelope,
    event_time_hr: float,
    t_end_hr: float,
    parameters: Optional[Dict[str, Any]] = None,
) -> EventDefinition:
```

### Global Ramp Duration Cap (`events.py:339`)

Before branching on `family`, `generate_event` computes a hard upper cap on ramp duration:

$$r_{\text{abs\_max}} = \min\left(1.0,\; 0.5 \cdot (t_{\text{end,hr}} - t_{\text{event,hr}})\right)$$

Every ramp-based family then clamps its configured `max_ramp_hr` and `min_ramp_hr`:

$$r_{\max} = \min(r_{\text{abs\_max}},\, \texttt{max\_ramp\_hr}), \qquad r_{\min} = \min(\texttt{min\_ramp\_hr},\, r_{\max}), \qquad r \sim \mathcal{U}(r_{\min}, r_{\max})$$

> [!IMPORTANT]
> Because $r_{\text{abs\_max}} \le 1.0\text{ h}$ unconditionally, **every configured ramp duration above 1.0 hour in `events.yaml` is silently clamped to 1.0 hour!** Specifically, in shipped `events.yaml`:
> - `inlet_shutdown` (`min_ramp_hr: 4.0, max_ramp_hr: 24`) $\implies r_{\min} = r_{\max} = 1.0\text{ h}$ deterministic!
> - `inlet_reduction` (`1.0`–`12.0`), `inlet_recovery` (`1.0`–`6`), `maintenance_intervention` (`1.0`–`12`) $\implies r = 1.0\text{ h}$ deterministic!
> - `combined_disturbance` (`3.0`–`6.0`) $\implies r = 1.0\text{ h}$ deterministic!
> Only `outlet_withdrawal_change` (`0.5`–`1.0 h`) actually samples a non-degenerate uniform ramp when $t_{\text{end}} - t_{\text{event}} \ge 2\text{ h}$.

### Complete Family Specification Table (E1–E8)

Let $[q_{\min}, q_{\max}]$ be `outlet_flow_kg_s` for `outlet_*`, `inlet_flow_kg_s` $\cap$ `outlet_flow_kg_s` for `combined_disturbance`, and `inlet_flow_kg_s` otherwise (`lines 342-360`), and let $b = \text{baseline}$.

| Family (`lines`) | Shipped Weight | `event_type` | Target Flow $q_{\text{target}}$ Formula | Special Fields & Timing |
|---|---|---|---|---|
| `inlet_shutdown` (`364-397`) | `0.0760` | `"inlet_flow"` *(with dual `fsm_*` lists)* | $\max(\texttt{target\_value},\, q_{\min})$. Shipped `target_value: 0.1` is clamped to `inlet.min = 20.0 kg/s`! | Builds ESD outlet trip: $\Delta t_{\text{ESD}} \sim \mathcal{U}(0.05, 0.15)\text{ h}$, $t_{\text{out},0} = \min(t_{\text{end}} - 0.1,\, t_{\text{ev}} + \Delta t_{\text{ESD}})$, `fsm_times_hr = [t_ev, min(t_end, t_ev + r)]`, `fsm_outlet_times_hr = [t_out_0, min(t_end, t_out_0 + r_out)]`. |
| `inlet_reduction` (`402-420`) | `0.0949` | `"inlet_flow"` | $\mathcal{U}\!\left(q_{\min},\; \max(q_{\min},\, f_{\max} b)\right)$, $f_{\max} = 0.8$ | Standard single ramp. *(If solved $b < q_{\min}$, drops/rises into $[q_{\min}, q_{\min}] = 20\text{ kg/s}$; if $0.8 b > q_{\max}$, `target_max` can exceed $q_{\max}$!)* |
| `inlet_recovery` (`425-451`) | `0.0773` | `"inlet_flow"` | $q_{\text{lo}} = \min(f_{\min} b,\, 0.99 q_{\max})$, $q_{\text{hi}} = \max(q_{\text{lo}},\, \min(f_{\max} b,\, q_{\max}))$, $q_{\text{target}} \sim \mathcal{U}(q_{\text{lo}}, q_{\text{hi}})$ ($f_{\min}=1.05, f_{\max}=1.2$ shipped) | Standard single ramp upward (capped at `inlet.max = 140 kg/s`). |
| `outlet_withdrawal_change` (`456-480`) | `0.0579` | `"outlet_flow"` | If $b > \frac{q_{\min}+q_{\max}}{2}$: $\mathcal{U}(q_{\min},\, \max(1.01 q_{\min},\, f_{\text{hi}} b))$; else: $\mathcal{U}(\min(f_{\text{lo}} b,\, 0.99 q_{\max}),\, q_{\max})$ ($f_{\text{hi}}=0.9, f_{\text{lo}}=1.1$) | Bidirectional customer demand step/ramp away from envelope midpoint ($112\text{ kg/s}$). |
| `combined_disturbance` (`485-501`) | `0.0227` | `"combined"` | $\mathcal{U}\!\left(q_{\min},\; \max(1.01 q_{\min},\, f_{\max} b)\right)$, $f_{\max} = 0.85$ on intersection $[105, 119]$ | Single schedule applied identically to both inlet and outlet (`runner.py:165-180`). |
| `maintenance_intervention` (`506-539`) | `0.1535` | `"inlet_flow"` | $\mathcal{U}(q_{\min}, q_{\max})$ | $h \sim \mathcal{U}(h_{\min}, h_{\max})$ (`[2, 12] h` shipped); $t_{\text{rec}} = \max(\min(t_{\text{ev}} + h,\, t_{\text{end}} - 0.5),\, t_{\text{ev}} + r + 0.01)$; `recovery_target = baseline`. **Bug in `runner.py:168`:** never routed to inlet BC! |
| `no_event_control` (`544-554`) | `0.0278` | `"none"` | $b$ | Flat baseline control (`ramp_duration_hr = 0.1`). |
| `fsm_continuous` (`559-597`) | `0.4900` | `"fsm_continuous"` | `flows_in[-1]` | Calls `_generate_fsm_flows` from `event_time_hr` to `t_end_hr` at `dt_minutes = 1.0`. |

---

## 5. `event_to_schedule` (`events.py:604-687`)

```python
def event_to_schedule(event: EventDefinition, t_end_hr: float) -> Dict[str, Any]:
```

Converts an `EventDefinition` into the schedule dictionary consumed by `runner.build_boundary_conditions`:

1. **`event.event_type == "none"` (`lines 616-621`):**
   Returns `{"times_hr": [event_time_hr, t_end_hr], "values": [initial_value, initial_value], "transition_time": [0.0, 0.0]}`.
2. **Dual / FSM branch (`event.event_type == "fsm_continuous" or event.fsm_times_hr is not None`, `lines 624-661`):**
   Applies `build_sched` independently to `(fsm_times_hr, fsm_values)` and `(fsm_outlet_times_hr, fsm_outlet_values)` and returns:
   ```python
   {"is_dual": True, "inlet": <sched>, "outlet": <sched>}
   ```
   Inside `build_sched(t_list, v_list)`:
   - Prepends `(0.0, event.initial_value)` if `times[0] > 0.0`.
   - Computes `dt_hr = (times[2] - times[1]) if len(times) > 2 else 0.0`.
   - Sets `transitions = [0.0, 0.0] + [dt_hr] * (len(times) - 3) + [0.0]` (if `len(times) > 2`, else all `0.0`).
   - Appends `(t_end_hr, values[-1], 0.0)` if `times[-1] < t_end_hr - 1e-6`.
3. **Standard single-boundary ramp (`lines 664-687`):**
   - Starts with `times = [t_ev, t_ev + r]`, `values = [q_0, q_target]`, `transitions = [0.0, r]`.
   - If `recovery_time_hr` and `recovery_target` are not `None`, extends with `[t_rec, t_rec + r]`, `[q_target, q_rec]`, `[0.0, r]`.
   - Appends `(t_end_hr, values[-1], 0.0)`.

---

## 6. Worked Python Example (Verified)

```python
import numpy as np
from data_generation.config import load_simulation_config
from data_generation.simulation.events import generate_event, event_to_schedule

cfg = load_simulation_config("data_generation/configs/simulation.yaml")
rng = np.random.default_rng(0)

# Example 1: inlet_reduction
ev_red = generate_event(
    rng, "inlet_reduction", 114.0, cfg.envelope,
    event_time_hr=2.5, t_end_hr=90.0, parameters=cfg.events.parameters
)
print(event_to_schedule(ev_red, 90.0))
# {'times_hr': [2.5, 3.5, 90.0], 'values': [114.0, 65.46..., 65.46...],
#  'transition_time': [0.0, 1.0, 0.0]}

# Example 2: inlet_shutdown (dual schedule with zero transitions!)
ev_sd = generate_event(
    rng, "inlet_shutdown", 114.0, cfg.envelope,
    event_time_hr=5.0, t_end_hr=90.0, parameters=cfg.events.parameters
)
print(event_to_schedule(ev_sd, 90.0)["inlet"])
# {'times_hr': [0.0, 5.0, 6.0, 90.0], 'values': [114.0, 114.0, 20.0, 20.0],
#  'transition_time': [0.0, 0.0, 0.0, 0.0]}
```

---

## 7. Known Bugs & Edge Cases

1. **`inlet_shutdown` produces an instantaneous step instead of a ramp (`events.py:381, 641-648`, verified numerically):**
   `inlet_shutdown` populates 2-element `fsm_times_hr = [t_ev, t_ev + r]`. In `build_sched`, prepending `0.0` gives `len(times) == 3` (`[0.0, 5.0, 6.0]`), so `(len(times) - 3) == 0` and **`transitions` becomes `[0.0, 0.0, 0.0]`** (plus `0.0` at `t_end`)! When `make_absolute_bc` (`runner.py:58`) evaluates this schedule, flow stays at `114.0 kg/s` up to $t = 6.0\text{ h}$ and **steps discontinuously in $0\text{ s}$** to `20.0 kg/s` at $t = 6.0\text{ h}$, often triggering `flow_continuity` ($dq/dt > 50\text{ kg/s}^2$) rejections!
2. **`inlet_shutdown` `target_value: 0.1` is clamped to `20.0 kg/s` (`events.py:367`):**
   `target = max(target, envelope_bounds.min)` clamps `0.1` up to `envelope.inlet_flow_kg_s.min = 20.0 kg/s`, so a "complete shutdown" never reaches zero flow under the shipped envelope.
3. **1.0-hour `abs_max_ramp` overrides `events.yaml` (`events.py:339`):**
   See Section 4 above — multi-hour ramps configured in `events.yaml` (`min_ramp_hr: 4.0`, `max_ramp_hr: 24`, etc.) are silently truncated to `1.0 h`.
4. **`events.ramp_minutes` in `events.yaml` is dead config:**
   Parsed and validated in `config.py:250, 523`, edited in `scenario_configurator.py:456`, and never referenced anywhere in `events.py`.
5. **High steady-state `baseline` can exceed `envelope.max` in `inlet_reduction` / `combined_disturbance` (`events.py:411, 492`):**
   When `solve_steady_state` produces e.g. `baseline = 280 kg/s` (`> inlet.max = 140`), `inlet_reduction` computes `target_max = 0.8 * 280 = 224 kg/s` without clamping to `envelope_bounds.max`!

---

## 8. Cross-Links

- Boundary schedule routing & `make_absolute_bc`: [runner.md](runner.md)
- Pre-event history schedules: [history.md](history.md)
- Event configuration YAML & Streamlit preview: [config.md](config.md), [scenario_configurator.md](scenario_configurator.md)

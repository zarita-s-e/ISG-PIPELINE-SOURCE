---
id: REF-DG-HISTORY
title: "data_generation/simulation/history.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation History"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/history.py"
---

# `data_generation/simulation/history.py`

Verified against `data_generation/simulation/history.py` (218 lines) and `data_generation/configs/events.yaml`.

---

## 1. Overview

`data_generation/simulation/history.py` synthesizes the **pre-event boundary mass-flow schedule** covering $[0,\, t_{\text{hold}} + t_{\text{dyn}}]$ before the main anomaly event begins at $t_{\text{event}} = t_{\text{hold}} + t_{\text{dyn}}$. Every pattern starts with a flat warmup hold $[0, t_{\text{hold}}]$ at `baseline` so initial steady-state discretization transients can settle, optionally executes a dynamic trajectory over $[t_{\text{hold}},\, t_{\text{hold}} + t_{\text{dyn}}]$, and strictly returns to `baseline` at $t_{\text{event}}$ for C0 continuity with the event schedule.

---

## 2. Function Signature & Parameters (`history.py:16-43`)

```python
def generate_history(
    rng: np.random.Generator,
    pattern: str,
    dynamic_duration_hr: float,
    steady_hold_duration_hr: float,
    baseline: float,
    envelope_bounds: VariableBounds,
) -> Tuple[List[float], List[float], List[float]]:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `rng` | `np.random.Generator` | — | — | Per-scenario random generator (`s_rng` in `cli.py:169`). |
| `pattern` | `str` | — | — | Pattern name: `"stable"`, `"fsm_continuous"`, `"slow_drift"`, `"ramp"`, `"oscillation"`, `"multiple_disturbances"`, `"recovery_before_event"`, or `"near_boundary"` (`ValueError` otherwise at `line 200`). |
| `dynamic_duration_hr` | `float` | $\text{h}$ | — | Length $D$ of the dynamic pre-event window (`0.0` for Class A scenarios; chosen from `history.duration_minutes / 60` for Class B and `fsm_continuous`). |
| `steady_hold_duration_hr` | `float` | $\text{h}$ | — | Mandatory flat warmup period $H$ (`config.steady_hold.duration_minutes / 60`, shipped `0.5 h`). |
| `baseline` | `float` | $\text{kg/s}$ | — | Solved initial steady-state mass flow $\dot{m}_0$ (`ic["mass_flow"]`). |
| `envelope_bounds` | `VariableBounds` | $\text{kg/s}$ | — | Allowable excursion bounds. `cli.py:165` passes `_get_steady_state_flow_bounds(config.envelope)` ($[105.0, 119.0]\text{ kg/s}$ shipped). |

### Return Value

- `Tuple[List[float], List[float], List[float]]` — `(times_hr, values, transitions)`:
  - `times_hr`: knot start timestamps in hours ($0 = t_0 \le t_1 \le \dots \le H + D$).
  - `values`: target mass flows in $\text{kg/s}$ reached after each transition ($v_0 = v_1 = \dots = v_{-1} = \text{baseline}$).
  - `transitions`: transition durations in hours. Note how `runner.make_absolute_bc` (`runner.py:76-99`) interprets `(times_hr[i], values[i], transitions[i])`: at $t = \text{times\_hr}[i]$, the boundary begins ramping from `values[i-1]` to `values[i]` over duration `transitions[i]`, finishing at $\text{times\_hr}[i] + \text{transitions}[i]$!

---

## 3. Step-by-Step Algorithm

1. **Mandatory Steady Hold (`lines 47-50`):**
   Initializes `times = [0.0, H]`, `values = [baseline, baseline]`, `transitions = [0.0, 0.0]`.
2. **Early Exit for Class A (`lines 52-53`):**
   If $D \le 0$, returns `(times, values, transitions)` immediately (`2` knots).
3. **Short-Duration Guard (`lines 58-61`):**
   If $0 < D < 0.5\text{ h}$ (`MIN_DYNAMIC_DURATION_HR = 0.5`), overrides `pattern = "stable"` to avoid negative or inverted random sub-intervals such as `rng.uniform(0.1, D - 0.2)`.
4. **Dynamic Pattern Synthesis on $[0, D]$ (`lines 66-200`):**
   Constructs local arrays `(dyn_times, dyn_values, dyn_transitions)` starting at `0.0` and ending at `D` with `dyn_values[0] = dyn_values[-1] = baseline`.
5. **Time-Shift & Splice (`lines 206-218`):**
   Shifts `shifted_dyn_times = [t + H for t in dyn_times]`. Because `dyn_times[0] == 0.0` for all 7 patterns, `shifted_dyn_times[0] == H` always matches `times[-1]`, so `lines 209-212` drop index `0` of the dynamic lists (`times.extend(shifted_dyn_times[1:])`, etc.) to prevent a duplicate knot at $t = H$.

---

## 4. Complete Pattern Reference (H1–H7)

Let $b = \text{baseline}$, $[q_{\min}, q_{\max}] = [\text{envelope\_bounds.min},\, \text{envelope\_bounds.max}]$, and $D = \text{dynamic\_duration\_hr} \ge 0.5$.

| ID | Pattern (`lines`) | Shipped Weight (`events.yaml`) | Relative Knots `dyn_times` (h) | Flow Targets `dyn_values` (kg/s) | Transitions `dyn_transitions` (h) | Stochastic Draws |
|---|---|---|---|---|---|---|
| H1 | `stable` / `fsm_continuous` (`66-82`) | `0.0` *(forced for Class A & FSM)* | `linspace(0, D, max(1, int(2*D)))` | `[b, b, ..., b]` (white noise was removed per comment at `line 73`) | `[0.1] * K` | None (0 RNG draws) |
| H2 | `slow_drift` (`87-93`) | `0.2375` | `[0.0, 0.1, D]` | `[b, q_start, b]` | `[0.0, 0.1, D - 0.1]` | $q_{\text{start}} \sim \mathcal{U}(q_{\min}, q_{\max})$ |
| H3 | `ramp` (`98-106`) | `0.2375` | `[0.0, 0.1, t_r, t_r + d_r, D]` | `[b, q_start, q_start, b, b]` | `[0.0, 0.1, 0.0, d_r, 0.0]` | $q_{\text{start}} \sim \mathcal{U}(q_{\min}, q_{\max})$, $t_r \sim \mathcal{U}(0.1, 0.5 D)$, $d_r \sim \mathcal{U}(0.1, 0.3 D)$ |
| H4 | `oscillation` (`111-130`) | `0.0` | `linspace(0, D, max(2, int(4*D/P)))` | $v_k = \operatorname{clip}\!\left(b + A \sin\frac{2\pi t_k}{P}, q_{\min}, q_{\max}\right)$, with $v_{-1} = b$ | `[P / 8] * K` | $P \sim \mathcal{U}(0.5, 2.0)\text{ h}$, $A \sim \mathcal{U}(0.01, 0.10) \cdot b$ |
| H5 | `multiple_disturbances` (`135-155`) | `0.05` | `[0.0, t_1, t_1+0.1, ..., t_m, t_m+0.1, D]` | `[b, b, q_1, q_1, q_2, ..., b]` | `[0.0, 0.0, 0.1, ..., 0.0, 0.1, 0.1]` | $m \sim \mathcal{U}\{2, 3\}$ (`rng.integers(2, 4)`), sorted $t_j \sim \mathcal{U}(0.1, D - 0.2)$, $q_j \sim \mathcal{U}(q_{\min}, q_{\max})$ |
| H6 | `recovery_before_event` (`159-174`) | `0.2375` | `[0.0, t_d, t_d+0.1, t_rec, t_rec+0.2, D]` | `[b, b, q_d, q_d, b, b]` | `[0.0, 0.0, 0.1, 0.0, 0.2, 0.0]` | $t_d \sim \mathcal{U}(0.1, 0.4 D)$, $q_d \sim \mathcal{U}(q_{\min}, q_{\max})$, $t_{\text{rec}} \sim \mathcal{U}(t_d + 0.1, D - 0.1)$ |
| H7 | `near_boundary` (`179-196`) | `0.2375` | `[0.0, r_in, 0.8 D, D]` | `[b, q_near, q_near, b]` | `[0.0, r_in, 0.0, 0.2 D]` | `rng.random() > 0.5` selects upper ($q_{\max} - 0.05\Delta$) vs lower ($q_{\min} + 0.05\Delta$), $r_{\text{in}} = \min(0.1, 0.1 D)$ |

---

## 5. Crucial Interaction with `make_absolute_bc` and `build_boundary_conditions`

### 5.1 Ramp Start vs End Timing Offsets
Because `make_absolute_bc` (`runner.py:77-98`) starts each transition **at** `times_hr[i]` and finishes at `times_hr[i] + transitions[i]`, a final history knot `(H + D, baseline, trans_last)` with `trans_last > 0` actually **starts** returning to `baseline` at $t = H + D = t_{\text{event}}$ and finishes at $t_{\text{event}} + \text{trans\_last}$! Specifically:
- In **`slow_drift`** (`dyn_times = [0, 0.1, D]`, `dyn_transitions = [0, 0.1, D - 0.1]`):
  - At $t = H + 0.1$, flow ramps from $b$ to $q_{\text{start}}$ over $[H+0.1,\, H+0.2]$.
  - Flow **holds at $q_{\text{start}}$** all the way until $t = H + D = t_{\text{event}}$, and only **starts** drifting back toward $b$ at $t = H + D$, finishing at $H + 2D - 0.1$ (well into the post-event window on the non-event boundary!).
- Similarly, **`near_boundary`** starts its $0.2 D$ return ramp at $t = H + D$, and **`multiple_disturbances`** starts its $0.1\text{ h}$ return ramp at $t = H + D$ (plus if two drawn `step_times` are closer than $0.1\text{ h}$, `t_2 < t_1 + 0.1` triggers the backward-time knot popper in `make_absolute_bc` at `runner.py:86-93`).
- By contrast, **`ramp`** and **`recovery_before_event`** finish returning to `baseline` *before* $D$ and end with `(D, baseline, 0.0)`.

### 5.2 Which Boundary Actually Sees `pre_event_schedule`?
In `runner.build_boundary_conditions` (`runner.py:161-180`), `pre_event_schedule` and `event_schedule` are **never concatenated** along the same boundary:
- For `inlet_reduction` / `inlet_recovery`: only **outlet** uses `pre_event_schedule`; inlet uses `event_schedule` (which is flat at `baseline` for $t < t_{\text{event}}$).
- For `outlet_withdrawal_change`: only **inlet** uses `pre_event_schedule`.
- For `inlet_shutdown`, `fsm_continuous`, and `combined_disturbance`: **neither** boundary uses `pre_event_schedule`!
- For `maintenance_intervention` and `no_event_control`: **both** boundaries use `pre_event_schedule` for the entire simulation!

---

## 6. Worked Python Example (Verified)

```python
import numpy as np
from data_generation.config import VariableBounds
from data_generation.simulation.history import generate_history

rng = np.random.default_rng(42)
bounds = VariableBounds(nominal=114.0, min=105.0, max=119.0)

times, vals, trans = generate_history(
    rng=rng,
    pattern="ramp",
    dynamic_duration_hr=2.0,
    steady_hold_duration_hr=0.5,
    baseline=114.0,
    envelope_bounds=bounds,
)
for t, v, tr in zip(times, vals, trans):
    print(f"t={t:5.2f} h | target={v:6.2f} kg/s | ramp={tr:4.2f} h")
# t= 0.00 h | target=114.00 kg/s | ramp=0.00 h
# t= 0.50 h | target=114.00 kg/s | ramp=0.00 h
# t= 0.60 h | target=115.84 kg/s | ramp=0.10 h
# t= 1.00 h | target=115.84 kg/s | ramp=0.00 h
# t= 1.51 h | target=114.00 kg/s | ramp=0.51 h
# t= 2.50 h | target=114.00 kg/s | ramp=0.00 h
```

---

## 7. Cross-Links

- Schedule interpolation (`make_absolute_bc`) & boundary routing: [runner.md](runner.md)
- Steady-state flow intersection (`_get_steady_state_flow_bounds`): [distributions.md](distributions.md)
- Unit tests (`test_history.py`): [tests.md](tests.md)

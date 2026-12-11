---
id: REF-DG-VALIDATION
title: "data_generation/simulation/validation.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/benchmark
aliases:
  - "Data Generation Validation"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/validation.py"
---

# `data_generation/simulation/validation.py`

Verified against `data_generation/simulation/validation.py` (375 lines), `data_generation/config.py`, and `data_generation/configs/validation.yaml`.

---

## 1. Overview

`data_generation/simulation/validation.py` implements the post-simulation **Quality Assurance (QA) Firewall** for Phase-1 trajectories. Every completed `SimulationResult` is evaluated against up to **16 physical and numerical acceptance checks** before being routed to `trajectories/` (`ACCEPTED`) or `rejected/trajectories/` (`REJECTED`).

All checks inspect **boundary time series** (`inlet_pressure`, `outlet_pressure`, `inlet_flow`, `outlet_flow`, `inlet_temperature`, `outlet_temperature`), global `linepack`, and `mass_conservation_error`; interior spatial nodes (`full_pressures`, `full_mass_flows`) are never inspected.

---

## 2. Public Types & Signatures

### 2.1 `ValidationResult` Dataclass (`validation.py:21-30`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `status` | `str` | — | `"ACCEPTED"` if all executed checks return `True`; `"REJECTED"` otherwise. |
| `reason` | `str` | — | `"Passed all checks"` when accepted, `"Simulator failure: <reason>"` on solver failure, or `" \| "`-joined failure messages across all failed checks. |
| `checks` | `Dict[str, bool]` | `field(default_factory=dict)` | Per-check pass/fail map (`{}` if rejected at Step 0 due to `result.status != "SUCCESS"`). |

### 2.2 `validate_result` (`validation.py:32-375`)

```python
def validate_result(
    result: SimulationResult,
    scenario: Scenario,
    config: SimulationConfig,
) -> ValidationResult:
```

| Parameter | Type | Meaning |
|---|---|---|
| `result` | `SimulationResult` | Output from `runner.run_single_scenario`. |
| `scenario` | `Scenario` | Scenario definition (with `initial_conditions` already synchronized to steady-state solver output by `runner.py:289-293`). |
| `config` | `SimulationConfig` | Supplies `config.validation` (`ValidationConfig`) and `config.steady_hold` (`SteadyHoldConfig`). |

---

## 3. Complete 16-Check Reference & Mathematical Criteria

Let $t = (t_0, \dots, t_{M-1})$ be the adaptive solver timestamps (`result.times`), $P_{\text{in}}, P_{\text{out}}$ pressures ($\text{Pa}$), $q_{\text{in}}, q_{\text{out}}$ mass flows ($\text{kg/s}$), $T_{\text{in}}, T_{\text{out}}$ temperatures ($\text{K}$), and $M_{\text{lp}}$ linepack ($\text{kg}$).

### Step 0: Solver Status Gate (`lines 40-41`)
If `result.status != "SUCCESS"`, returns `ValidationResult("REJECTED", f"Simulator failure: {result.reason}")` immediately without running Checks 1–16 (`checks == {}`).

### Checks 1–16 Summary Table

| # | `checks` Key (`lines`) | Gate Condition | Pass Inequality / Formula | Code Default | Shipped `validation.yaml` |
|---|---|---|---|---|---|
| 1 | `finite_values` (`50-60`) | `val.finite_values_enabled` | $\operatorname{isfinite}(P_{\text{in}}) \land \operatorname{isfinite}(P_{\text{out}}) \land \operatorname{isfinite}(q_{\text{in}}) \land \operatorname{isfinite}(q_{\text{out}})$ across all $t_k$ *(note: $T$ and $M_{\text{lp}}$ not checked here)* | `True` | `true` |
| 2 | `pressure_validity` (`67-74`) | Always | $P_{\min} \le \min(P_{\text{in}}, P_{\text{out}}) \;\land\; \max(P_{\text{in}}, P_{\text{out}}) \le P_{\max}$ | $[10^6,\, 10^7]\text{ Pa}$ | $[10,\, 100]\text{ bar}$ |
| 3 | `flow_validity` (`80-86`) | Always | $\max(\|q_{\text{in}}\|_\infty,\, \|q_{\text{out}}\|_\infty) \le q_{\max,\text{abs}}$ | $500.0\text{ kg/s}$ | $500.0\text{ kg/s}$ |
| 4 | `mass_conservation` (`93-98`) | Always | $\varepsilon_{\text{mass}} \le \varepsilon_{\max,\%}$ (`result.mass_conservation_error`) | $5.0\%$ | **`200.0%`** *(see §5.1)* |
| 5 | `temperature_validity` (`103-108`) | Always | $T_{\min} \le \min(T_{\text{in}}, T_{\text{out}}) \;\land\; \max(T_{\text{in}}, T_{\text{out}}) \le T_{\max}$ | $[200,\, 400]\text{ K}$ | $[200,\, 400]\text{ K}$ |
| 6 | `boundary_consistency` (`114-125`) | Always | $\|q_{\text{IC}} - q_{\text{in}}(t_0)\| \le \max\!\left(\tau_{\min},\, \tau_{\%} \cdot q_{\text{IC}}\right)$ | $\tau_{\min}=1.0\text{ kg/s}$, $\tau_{\%}=0.05$ | $1.0\text{ kg/s}$, $5\%$ |
| 7 | `state_continuity_pressure` (`131-142`) | Always (`True` if $M \le 1$) | $\max_{k}\left(\left|\frac{\Delta P_{\text{in},k}}{\Delta t_k}\right|,\, \left|\frac{\Delta P_{\text{out},k}}{\Delta t_k}\right|\right) \le \left(\frac{dP}{dt}\right)_{\max}$ | $10^6\text{ Pa/s}$ | $10\text{ bar/s}$ |
| 8 | `linepack_bounds` (`148-158`) | `val.linepack_enabled` | $M_{\text{lp},\min} \le \frac{\min M_{\text{lp}}}{1000} \;\land\; \frac{\max M_{\text{lp}}}{1000} \le M_{\text{lp},\max}$ | $[5000,\, 50000]\text{ t}$ | $[5000,\, 50000]\text{ t}$ |
| 9 | `flow_continuity` (`163-170`) | `val.flow_continuity_enabled` and $M > 1$ | $\max_{k}\left(\left|\frac{\Delta q_{\text{in},k}}{\Delta t_k}\right|,\, \left|\frac{\Delta q_{\text{out},k}}{\Delta t_k}\right|\right) \le \left(\frac{dq}{dt}\right)_{\max}$ | $50.0\text{ kg/s}^2$ | $50.0\text{ kg/s}^2$ |
| 10 | `temperature_continuity` (`175-184`) | `val.temperature_continuity_enabled` and $M > 1$ | $\max_{k}\left(\left|\frac{\Delta T_{\text{in},k}}{\Delta t_k}\right|,\, \left|\frac{\Delta T_{\text{out},k}}{\Delta t_k}\right|\right) \le \left(\frac{dT}{dt}\right)_{\max}$ | $1.0\text{ K/s}$ | $1.0\text{ K/s}$ |
| 11 | `flow_reversal` (`191-201`) | Always | If `!flow_reversal_allowed`: $\min(q_{\text{in}}, q_{\text{out}}) \ge 0$; else: $\min(q_{\text{in}}, q_{\text{out}}) \ge -\|q_{\text{rev},\max}\|$ | allowed, $-100\text{ kg/s}$ | allowed, $-100\text{ kg/s}$ |
| 12 | `max_pressure_drop` (`206-212`) | `val.max_pressure_drop_enabled` | $\max_k \|P_{\text{in}}(t_k) - P_{\text{out}}(t_k)\| \le \Delta P_{\max}$ | `True`, $4\times 10^6\text{ Pa}$ | **`false`** ($40\text{ bar}$) |
| 13 | `min_delivery_pressure` (`217-222`) | `val.min_delivery_pressure_enabled` | $\min_k P_{\text{out}}(t_k) \ge P_{\text{deliv},\min}$ | `True`, $3\times 10^6\text{ Pa}$ | **`false`** ($30\text{ bar}$) |
| 14 | `numeric_instability` (`227-283`) | `val.numeric_instability_enabled` (`True` if $M \le 2$ or $\le 2$ pts in $[t_0, t_0+1800]$) | Over $t_k - t_0 \le 1800\text{ s}$ ($30\text{ min}$), for `INLET_P`, `OUTLET_P`, `INLET_Q`, `OUTLET_Q`, `LINEPACK`: sign flips $\le F_{\max}$ **and** $\text{TV}/\text{Range} \le R_{\max}$ *(detailed in §4.1)* | `True`; fallback $(100, 5.0)$ | `true`; `P`: $(100, 5)$, `Q`: $(100, 10)$, `LP`: $(100, 2)$ |
| 15 | `full_duration` (`289-296`) | `val.full_duration_required` | $\|t_{M-1} - t_{\text{end}}\| < 1.0\text{ s}$ | `True` | **`false`** |
| 16 | `steady_hold` (`303-369`) | `scenario.steady_hold_duration > 0` | Over $0 \le t_k \le t_{\text{hold}}$: non-empty mask, and drift range within relative (+ absolute for flows) tolerances *(detailed in §4.2)* | $t_{\text{hold}} = 1800\text{ s}$, tol $1\%$ | $1800\text{ s}$, tol $1\%$ |

*(Note: when a gated check such as Check 9, 12, 13, or 15 is disabled in `validation.yaml`, its key is **omitted** from `ValidationResult.checks`, whereas Checks 7 and 14 explicitly write `True` when skipped on short arrays.)*

---

## 4. Nested Helper Algorithms

### 4.1 Check 14: `check_flips` & `check_tv` (`validation.py:233-279`)

Evaluated **strictly on the initial 30-minute window** `mask_30min = (result.times - result.times[0]) <= 1800.0` (hardcoded `1800.0 s`, independent of `scenario.steady_hold_duration`) across five signals: `INLET_P`, `OUTLET_P`, `INLET_Q`, `OUTLET_Q`, `LINEPACK`.

1. **Zero-Crossing Direction Flips (`check_flips`, `lines 233-244`):**
   Removes exact zero differences $d = \{x_{k+1} - x_k \mid x_{k+1} \neq x_k\}$. If $|d| < 2$, passes. Otherwise counts consecutive sign reversals:
   $$N_{\text{flips}} = \sum_{j=0}^{|d|-2} \mathbb{I}\!\left(d_j \cdot d_{j+1} < 0\right) \le F_{\max}$$
2. **Total Variation Ratio (`check_tv`, `lines 246-257`):**
   Computes total variation $\operatorname{TV}(x) = \sum_k |x_{k+1} - x_k|$ and range $R(x) = \max(x) - \min(x)$.
   - **Flat-signal exemption:** If $R(x) < 10^{-3}$ (in raw SI units — e.g. $0.001\text{ Pa}$, $0.001\text{ kg/s}$, $0.001\text{ kg}$), returns `True` immediately.
   - Otherwise requires:
     $$\frac{\operatorname{TV}(x)}{\max(x) - \min(x)} \le R_{\max}$$
     (A purely monotonic transition has $\operatorname{TV}/\text{Range} = 1.0$; oscillatory ringing inflates $\operatorname{TV}/\text{Range} \gg 1$.)

> [!NOTE]
> Uses bitwise `&=` (`instability_valid &= check_flips(...)` at `lines 276-277`), which deliberately avoids short-circuiting so **every** failing signal appends its diagnostic message to `reasons`!

### 4.2 Check 16: `check_steady` (`validation.py:312-369`)

Evaluated on `steady_mask = (result.times >= 0) & (result.times <= scenario.steady_hold_duration)` for six series (`INLET_Q`, `OUTLET_Q`, `INLET_T`, `OUTLET_T`, `INLET_P`, `OUTLET_P`):

```python
def check_steady(arr, name, tolerance_pct, nominal, abs_tol=None) -> bool:
```

Let $\Delta x = \max(\text{arr}) - \min(\text{arr})$:
1. **Hardcoded absolute flow gate (`abs_tol=0.1` passed for `INLET_Q` and `OUTLET_Q` at `lines 336, 343`):**
   Requires $\Delta q \le 0.1\text{ kg/s}$ **in addition to** the relative percentage check!
2. **Relative percentage gate (`lines 321-328`):**
   Requires $\Delta x \le \max(\texttt{tolerance\_pct} \cdot |\text{nominal}|,\, 10^{-6}\text{ if nominal==0})$. With shipped `tolerance_pct = 0.01` ($1\%$) and `mass_flow = 114 kg/s`, `allowed = 1.14 kg/s`, so for mass flows the hardcoded `abs_tol = 0.1 kg/s` is **11× stricter** than the configured YAML `INLET_Q: 0.01` tolerance!

---

## 5. Worked Python Example (Verified)

```python
import numpy as np
from data_generation.config import load_simulation_config
from data_generation.simulation.runner import SimulationResult
from data_generation.simulation.scenario import Scenario
from data_generation.simulation.validation import validate_result

cfg = load_simulation_config("data_generation/configs/simulation.yaml")
sc = Scenario(
    scenario_id="S000000", seed=42, scenario_family="no_event_control",
    history_pattern="stable",
    initial_conditions={"mass_flow": 114.0, "p_inlet": 6.8e6, "p_outlet": 6.0e6,
                        "T_inlet": 319.15, "T_outlet": 291.01},
    pre_event_schedule={}, event_schedule={}, post_event_schedule={},
    simulation_start=0.0, event_time=1800.0, simulation_end=324000.0,
)
t = np.linspace(0.0, 324000.0, 500)
res = SimulationResult(
    status="SUCCESS", reason="", times=t,
    inlet_pressure=np.full_like(t, 6.8e6), outlet_pressure=np.full_like(t, 6.0e6),
    inlet_flow=np.full_like(t, 114.0), outlet_flow=np.full_like(t, 114.0),
    inlet_temperature=np.full_like(t, 319.15), outlet_temperature=np.full_like(t, 291.01),
    linepack=np.full_like(t, 28.3e6), mass_conservation_error=0.02, solver_metadata={},
)

verdict = validate_result(res, sc, cfg)
print(verdict.status, verdict.reason)  # ACCEPTED Passed all checks
```

---

## 6. Known Bugs & Subtle Gotchas

1. **Why `mass_conservation.max_error_percent` is set to `200.0%` in `validation.yaml`:**
   `runner.py:319` extracts `conservation["norm_mean_abs_error"]`. In `engine/simulation.py:356-365`, `engine` normalizes `mean_abs_error` ($\text{kg/s}$) by `mean_abs_flow = np.mean(np.abs(net_flow))`, where `net_flow = q_in - q_out` (the **net imbalance**, not the through-flow `q_in`!). Whenever a scenario is nearly mass-balanced ($\overline{|q_{\text{in}} - q_{\text{out}}|} \to 0$, e.g. `no_event_control`, `combined_disturbance`, or balanced `fsm_continuous`), dividing tiny solver error by tiny `net_flow` produces huge percentages ($50\%\text{–}150\%$). Do **not** lower `max_error_percent` back to `5.0` without changing `runner.py` or `engine/simulation.py`!
2. **Checks 13 & 15 are disabled in `validation.yaml`, allowing pressure-tripped early terminations to pass:**
   When `engine/simulation.py`'s `pressure_envelope_event` terminates `solve_ivp` early because pressure hits `min_pressure_Pa`, `result.status` is still `"SUCCESS"` with `times[-1] < simulation_end`. Because `full_duration.require_full_duration: false` and `min_delivery_pressure.enabled: false` in `validation.yaml`, truncated trajectories are **ACCEPTED** into `trajectories/` (where Phase-2 `prepare-ml` later extracts fewer windows from them).
3. **`steady_hold.tolerances["linepack"]` is dead config (`validation.py:331-368`):**
   Configured in `simulation.yaml` (`linepack: 0.01`) and `config.py:268`, but Check 16 only calls `check_steady` on the 6 boundary $P, Q, T$ arrays, never on `result.linepack`. Also, missing any of the 6 keys in `steady_hold.tolerances` raises `KeyError`.
4. **Adaptive ODE micro-steps can trip Checks 7 & 9:**
   `np.diff(series) / np.diff(result.times)` uses raw adaptive RK45 step intervals $\Delta t_k$, which can shrink below $10^{-3}\text{ s}$ around sharp discontinuities (such as `inlet_shutdown`'s zero-transition step).

---

## 7. Cross-Links

- `ValidationConfig` & `SteadyHoldConfig` parsing: [config.md](config.md)
- `norm_mean_abs_error` computation in engine: [../engine/simulation.md](../engine/simulation.md)
- Unit tests (`test_validation.py`): [tests.md](tests.md)

---
id: REF-DG-SCENARIO
title: "data_generation/simulation/scenario.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Scenario"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/scenario.py"
---

# `data_generation/simulation/scenario.py`

Verified against `data_generation/simulation/scenario.py` (118 lines).

---

## 1. Overview

`data_generation/simulation/scenario.py` defines the `Scenario` `@dataclass`, which is the self-contained, picklable specification of a single synthetic pipeline simulation run. Every `Scenario` carries:

- Provenance & RNG isolation (`scenario_id`, `seed`, `scenario_family`, `history_pattern`, `scenario_class`).
- Thermodynamic & hydraulic initial state at $t = 0$ (`initial_conditions`).
- Piecewise boundary schedules (`pre_event_schedule`, `event_schedule`, `post_event_schedule`).
- Chronological phase timestamps in seconds (`simulation_start`, `steady_hold_duration`, `dynamic_history_duration`, `total_pre_incident_duration`, `event_time`, `simulation_end`).
- Sampled physics conditioning multipliers (`roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`).
- Optional stochastic state metadata (`metadata`, populated for `fsm_continuous`).

---

## 2. Chronological Timeline Inside a `Scenario`

```mermaid
flowchart LR
    T0["t = 0.0 s<br/>(simulation_start)"] -->|"steady_hold_duration<br/>(default 1800 s = 0.5 h)"| TH["t = t_hold<br/>Mandatory flat warmup"]
    TH -->|"dynamic_history_duration<br/>(0 s for Class A;<br/>60–720 min for Class B / FSM)"| TE["t = event_time<br/>(= total_pre_incident_duration)"]
    TE -->|"forecast / event window<br/>(simulation_end - event_time)"| TEND["t = simulation_end<br/>(default 324,000 s = 90 h)"]
```

All timestamps and durations stored on `Scenario` are in **seconds** (`float`), whereas the inner schedule dictionaries (`pre_event_schedule`, `event_schedule`, `post_event_schedule`) store `times_hr` and `transition_time` in **hours**!

---

## 3. `Scenario` Dataclass Field Reference (`scenario.py:14-74`)

### 3.1 Required Positional Fields (11 fields, `lines 23-53`)

| Pos | Field | Type | Units | Populated By (`cli.py:198-210`) | Meaning |
|---|---|---|---|---|---|
| `0` | `scenario_id` | `str` | — | `f"S{accepted_scenarios:06d}"` | Dense zero-padded identifier (`"S000000"`, `"S000001"`, …). |
| `1` | `seed` | `int` | — | `int(rng.integers(0, 2**32 - 1))` | Isolated per-scenario 32-bit unsigned seed used to construct `s_rng`. |
| `2` | `scenario_family` | `str` | — | `s_rng.choice(families, p=...)` | One of the 8 event families (`"inlet_shutdown"`, `"fsm_continuous"`, etc.). |
| `3` | `history_pattern` | `str` | — | `s_rng.choice(patterns, p=...)` *(overridden to `"stable"` for Class A and `"fsm_continuous"` for FSM)* | Pre-event operational drift family. |
| `4` | `initial_conditions` | `Dict[str, float]` | Pa, K, kg/s | LHS + `solve_steady_state` | Keys: `"p_inlet"`, `"p_outlet"`, `"T_inlet"`, `"T_outlet"`, `"mass_flow"`. *(Comment at `scenario.py:34` omits `mass_flow`, which is added at `cli.py:157`.)* |
| `5` | `pre_event_schedule` | `Dict[str, Any]` | h, kg/s | `generate_history(...)` | `{"times_hr": list[float], "values": list[float], "transition_time": list[float]}`. |
| `6` | `event_schedule` | `Dict[str, Any]` | h, kg/s | `event_to_schedule(...)` | Either single-boundary `{"times_hr", "values", "transition_time"}` or dual-boundary `{"is_dual": True, "inlet": {...}, "outlet": {...}}`. |
| `7` | `post_event_schedule` | `Dict[str, Any]` | h, kg/s | `event_sched` (copy) | Architectural placeholder (`cli.py:206`); never read by `runner.py`. |
| `8` | `simulation_start` | `float` | $\text{s}$ | `0.0` | Simulation start timestamp. |
| `9` | `event_time` | `float` | $\text{s}$ | `total_pre_incident_hr * 3600.0` | Onset of main transient event (`steady_hold_duration + dynamic_history_duration`). |
| `10` | `simulation_end` | `float` | $\text{s}$ | `config.simulator.t_end` | Target ODE integration end time (`324000.0 s` = $90\text{ h}$ shipped). |

### 3.2 Optional Defaulted Fields (7 fields, `lines 56-73`)

| Pos | Field | Type | Units | Default | Meaning |
|---|---|---|---|---|---|
| `11` | `scenario_class` | `str` | — | `"A"` | `"A"` = clean steady entry (`dynamic_history_duration == 0`, or `fsm_continuous`); `"B"` = dynamic pre-event history. |
| `12` | `steady_hold_duration` | `float` | $\text{s}$ | `1800.0` | Mandatory flat warmup duration (`30 min` default), checked by `validation.py:303-369`. |
| `13` | `dynamic_history_duration` | `float` | $\text{s}$ | `0.0` | Pre-event dynamic drift window length. |
| `14` | `total_pre_incident_duration` | `float` | $\text{s}$ | `1800.0` | `steady_hold_duration + dynamic_history_duration` (equals `event_time` in `cli.py:208, 213`). |
| `15` | `metadata` | `Dict[str, Any]` | — | `field(default_factory=dict)` | For `fsm_continuous`, stores `{"fsm_state_sequence": [...], "noise_std_inlet": ..., ...}`; `{}` for all other families. |
| `16` | `roughness_multiplier` | `float` | — | `1.0` | LHS multiplier scaling pipe wall roughness $\varepsilon$ in Darcy-Weisbach friction. |
| `17` | `kc_multiplier` | `float` | — | `1.0` | LHS multiplier scaling fluid capacitance / linepack term $k_c$. |
| `18` | `inlet_drift_kg_s` | `float` | $\text{kg/s}$ | `0.0` | Sampled inlet mass-flow sensor drift (`runner.py:282` currently passes `'enabled': False`). |

---

## 4. Method Reference (`scenario.py:75-118`)

### 4.1 `to_dict(self) -> Dict[str, Any]` (`lines 75-97`)

Returns a plain dictionary containing all 18 dataclass fields (shallow references to nested `dict`/`list` attributes). Used by `serialization.save_trajectory` (`serialization.py:61`) to embed the complete `Scenario` JSON inside every trajectory `.parquet` file's PyArrow schema metadata (`b"scenario"`).

### 4.2 `from_dict(cls, data: Dict[str, Any]) -> Scenario` (`lines 99-105`)

```python
@classmethod
def from_dict(cls, data: Dict[str, Any]) -> "Scenario":
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)
```

- **Backward/forward compatibility:** Filters `data` against `cls.__dataclass_fields__` before unpacking, silently dropping deprecated keys present in older Parquet datasets (such as `sampling_dt` or `split`) while filling newly added optional fields (`roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`) from their defaults.
- Raises `TypeError` if any of the 11 required fields (`0`–`10`) is missing from `data`.

### 4.3 `to_boundary_conditions(self)` (`lines 107-118`)

**Dead architectural stub.** Imports `BoundaryConditions` from `engine.boundary_conditions` and executes `pass`, returning `None`. Actual translation is performed by `runner.build_boundary_conditions(scenario, config)` (`runner.py:147`).

---

## 5. Runtime Mutation & Persistence Lifecycle

1. **Creation (`cli.py:198`):** Constructed in the parent process inside `_sample_scenarios`.
2. **Pickling to Worker (`parallel.py:101, 119`):** Pickled across `mp.Pool` IPC to `_worker_run`.
3. **In-Place Mutation During Simulation (`runner.py:289-293`):**
   After `pt.run_pipeline_simulation` finishes its internal steady-state solve, `run_single_scenario` **mutates `scenario.initial_conditions` in place**:
   ```python
   scenario.initial_conditions["mass_flow"] = float(solved_op.mass_flow)
   scenario.initial_conditions["p_outlet"] = float(solved_op.p_outlet)
   scenario.initial_conditions["p_inlet"] = float(solved_op.p_inlet)
   ```
4. **Validation & Serialization (`parallel.py:61-75`):**
   Both `validate_result` (Check 6 `boundary_consistency` and Check 16 `steady_hold`), `save_trajectory` (`b"scenario"` Parquet header), and `_worker_run`'s return value `(scenario, val_result, metadata)` -> `ManifestManager.append` see the **post-engine mutated** `initial_conditions`.

---

## 6. Worked Python Example (Verified)

```python
import json
from data_generation.simulation.scenario import Scenario

raw = {
    "scenario_id": "S000000",
    "seed": 12345,
    "scenario_family": "inlet_reduction",
    "history_pattern": "stable",
    "initial_conditions": {
        "p_inlet": 6.8e6, "p_outlet": 6.0e6,
        "T_inlet": 319.15, "T_outlet": 291.01, "mass_flow": 114.0,
    },
    "pre_event_schedule": {"times_hr": [0.0, 0.5], "values": [114.0, 114.0], "transition_time": [0.0, 0.0]},
    "event_schedule": {"times_hr": [0.5, 1.5, 90.0], "values": [114.0, 80.0, 80.0], "transition_time": [0.0, 1.0, 0.0]},
    "post_event_schedule": {},
    "simulation_start": 0.0,
    "event_time": 1800.0,
    "simulation_end": 324000.0,
    "legacy_split_field": "train",  # ignored by from_dict
}

sc = Scenario.from_dict(raw)
assert sc.roughness_multiplier == 1.0
roundtrip = Scenario.from_dict(json.loads(json.dumps(sc.to_dict())))
assert roundtrip == sc
```

---

## 7. Cross-Links

- Scenario construction in `_sample_scenarios`: [cli.md](cli.md)
- Execution & `initial_conditions` synchronization: [runner.md](runner.md)
- Parquet header & manifest JSON serialization: [serialization.md](serialization.md), [manifest.md](manifest.md)
- Positional-argument bug in `test_integration.py`: [tests.md](tests.md)

---
id: REF-DG-CONFIG
title: "data_generation/config.py and data_generation/__init__.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Config"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/config.py"
  - "data_generation/__init__.py"
---

# `data_generation/config.py` and `data_generation/__init__.py`

Verified against `data_generation/config.py` (532 lines), `data_generation/__init__.py` (23 lines), `data_generation/configs/*.yaml`, and `configs/simulation_config.json`.

---

## 1. Overview & Package Exports

`data_generation/config.py` defines all 13 typed `@dataclass` structures used across Phase 1 (physics trajectory generation) and Phase 2 (ML window preparation), implements recursive YAML `includes:` merging, bridges the generator YAML hierarchy with the shared engine JSON (`configs/simulation_config.json`), and validates probability weights, physical bounds, and lookup-file existence.

`data_generation/__init__.py` (`__init__.py:9-23`) re-exports five symbols at package level:

```python
__all__ = [
    "SimulationConfig",
    "MLPrepConfig",
    "load_simulation_config",
    "load_ml_prep_config",
    "validate_simulation_config",
]
```

> [!NOTE]
> The module header comment in `config.py:6` mentions `load_generation_config`; that function was split during refactoring into `load_simulation_config` (Phase 1) and `load_ml_prep_config` (Phase 2).

---

## 2. Shipped Configuration Hierarchy

```mermaid
flowchart TD
    SIM["data_generation/configs/simulation.yaml<br/>(Phase 1 entry point)"] -->|includes| ENV["envelope.yaml"]
    SIM -->|includes| EVT["events.yaml"]
    SIM -->|includes| VAL["validation.yaml"]
    SIM -->|includes| WIN["windows.yaml"]
    SIM -->|simulation_config_path| JSON["configs/simulation_config.json<br/>(Shared with engine & scenario_configurator)"]
    JSON -->|basename re-rooted| PVT["lookup_tables/*.npz"]
    JSON -->|basename re-rooted| ELEV["data/*.csv"]
    MLP["data_generation/configs/ml_prep.yaml<br/>(Phase 2 entry point)"] -->|includes| WIN
    MLP -->|includes| VAL
```

---

## 3. Dataclass Reference (All 13 Classes)

### 3.1 `VariableBounds` (`config.py:16-20`)

| Field | Type | Units | Meaning |
|---|---|---|---|
| `nominal` | `float` | variable-specific | Reference / steady nominal value; returned by `sample_variable` when `min == max`. |
| `min` | `float` | variable-specific | Lower physical or sweep bound. |
| `max` | `float` | variable-specific | Upper physical or sweep bound. |

### 3.2 `OperatingEnvelope` (`config.py:23-31`)

Parsed from `envelope:` (`envelope.yaml`). All keys are **required** (`KeyError` if omitted).

| Field | Type | Units | YAML Key | Shipped `envelope.yaml` `(min, nominal, max)` |
|---|---|---|---|---|
| `inlet_flow_kg_s` | `VariableBounds` | $\text{kg/s}$ | `envelope.inlet_flow_kg_s` | `(20.0, 114.0, 140.0)` |
| `inlet_pressure_Pa` | `VariableBounds` | $\text{Pa}$ (abs) | `envelope.inlet_pressure_Pa` | `(5.0e6, 6.8e6, 7.5e6)` |
| `inlet_temperature_K` | `VariableBounds` | $\text{K}$ | `envelope.inlet_temperature_K` | `(313.0, 319.15, 325.0)` |
| `outlet_flow_kg_s` | `VariableBounds` | $\text{kg/s}$ | `envelope.outlet_flow_kg_s` | `(105.0, 114.0, 119.0)` |
| `outlet_pressure_Pa` | `VariableBounds` | $\text{Pa}$ (abs) | `envelope.outlet_pressure_Pa` | `(4.0e6, 6.078325e6, 6.8e6)` |
| `outlet_temperature_K` | `VariableBounds` | $\text{K}$ | `envelope.outlet_temperature_K` | `(288.0, 291.01, 295.0)` |
| `outlet_trip_pressure_barg` | `float` | $\text{barg}$ | `envelope.outlet_trip_pressure_barg` | `40.0` (converted in `runner.py:238` via $P_{\text{abs}} = P_{\text{barg}} \cdot 10^5 + 101325$) |

### 3.3 `SimulatorSettings` (`config.py:34-48`)

Populated exclusively from the JSON file pointed to by `simulation_config_path` (default `"configs/simulation_config.json"`, resolved against `project_root` at `config.py:201-207`).

| Field | Type | Units | JSON Key | Loader Default (`config.py:214-228`) | Shipped `simulation_config.json` |
|---|---|---|---|---|---|
| `pvt_file` | `str` | path | `pvt_file` | **Required**; basename re-rooted to `<repo>/lookup_tables/<basename>` | `lookup_tables/pvt_...npz` |
| `elevation_file` | `str` | path | `elevation_file` | **Required**; basename re-rooted to `<repo>/data/<basename>` | `data/elevation_profile.csv` |
| `n_nodes` | `int` | nodes | `n_nodes` | **Required** | `40` (shared across `configs/simulation_config.json`) |
| `diameter` | `float` | $\text{m}$ | `diameter` | **Required** | `1.2192` ($48''$) |
| `roughness` | `float` | $\text{m}$ | `roughness` | **Required** | `7.47e-5` |
| `fluid_name` | `str` | — | `fluid_name` | **Required** | `"Methane_96.4pct_..."` |
| `rtol` | `float` | — | `rtol` | **Required** | `1e-5` |
| `atol` | `float` | — | `atol` | **Required** | `1e-5` |
| `max_step` | `float` | $\text{s}$ | `max_step` | **Required** | `14.0` |
| `kc_multiplier` | `float` | — | `kc_multiplier` | `1.0` | `1.024...` (overridden by `Scenario.kc_multiplier` in `runner.py:279`) |
| `drift_info` | `dict` | — | `drift_info` | `{"enabled": False}` | present (overridden by hardcoded dict in `runner.py:281-285`) |
| `length` | `float` | $\text{m}$ | `length` | `450085.0` | *absent in JSON* → uses `450085.0` |
| `t_end` | `float` | $\text{s}$ | `t_end` | `324000.0` ($90\text{ h}$) | `324000.0` |

### 3.4 `HistoryConfig` (`config.py:51-54`) & `EventsConfig` (`config.py:57-61`)

Parsed from `events.yaml`.

| Dataclass | Field | Type | Units | YAML Key | Code Default | Shipped `events.yaml` |
|---|---|---|---|---|---|---|
| `HistoryConfig` | `duration_minutes` | `List[float]` | $\text{min}$ | `history.duration_minutes` | **Required** | `[60, 120, 240, 360, 720]` |
| `HistoryConfig` | `patterns` | `Dict[str, float]` | probability | `history.patterns` | **Required** | `stable: 0`, `slow_drift: 0.2375`, `ramp: 0.2375`, `oscillation: 0`, `multiple_disturbances: 0.05`, `recovery_before_event: 0.2375`, `near_boundary: 0.2375` |
| `EventsConfig` | `weights` | `Dict[str, float]` | probability | `events.weights` | **Required** | 8 families summing to `1.0` (`fsm_continuous: 0.49`, `maintenance_intervention: 0.1535`, etc.) |
| `EventsConfig` | `ramp_minutes` | `List[float]` | $\text{min}$ | `events.ramp_minutes` | **Required** | `[30, 45, 60, 120, 240]` (**unused** by `events.py`) |
| `EventsConfig` | `parameters` | `Dict[str, Any]` | mixed | `events.parameters` | `{}` | Per-family dict (see [events.md](events.md)) |

### 3.5 `SteadyHoldConfig` (`config.py:79-82`) & `ParameterSweepConfig` (`config.py:85-90`)

Parsed from `simulation.yaml`.

| Dataclass | Field | Type | Units | YAML Key | Code Default | Shipped `simulation.yaml` |
|---|---|---|---|---|---|---|
| `SteadyHoldConfig` | `duration_minutes` | `float` | $\text{min}$ | `steady_hold.duration_minutes` | `30.0` | `30.0` |
| `SteadyHoldConfig` | `tolerances` | `Dict[str, float]` | fraction | `steady_hold.tolerances` | `0.01` for `INLET_P/Q/T`, `OUTLET_P/Q/T`, `linepack` | same (`0.01` = $1\%$) |
| `ParameterSweepConfig` | `roughness_multiplier` | `VariableBounds` | — | `parameter_sweep.roughness_multiplier` | `(1.0, 1.0, 1.0)` | `min: 0.5, nominal: 1.0, max: 0.9` |
| `ParameterSweepConfig` | `kc_multiplier` | `VariableBounds` | — | `parameter_sweep.kc_multiplier` | `(1.0, 1.0, 1.0)` | `min: 0.9, nominal: 1.0, max: 1.05` |
| `ParameterSweepConfig` | `inlet_drift_kg_s` | `VariableBounds` | $\text{kg/s}$ | `parameter_sweep.inlet_drift_kg_s` | `(0.0, 0.0, 0.0)` | `min: 0.0, nominal: 0.0, max: 2.5` |

> [!WARNING]
> Look closely at `simulation.yaml`'s `roughness_multiplier`: `nominal: 1.0, min: 0.5, max: 0.9` (`nominal > max`!). This loads without error because `validate_simulation_config` (`config.py:501-518`) checks `min <= nominal <= max` **only** on the 6 `OperatingEnvelope` bounds, **not** on `ParameterSweepConfig`! Conversely, if you omit `parameter_sweep:` from YAML so it falls back to `(1.0, 1.0, 1.0)`, `generate_lhs_operating_points` crashes in `scipy.stats.qmc.scale` because `min == max` (`distributions.py:136`).

### 3.6 `NumericInstabilityThresholds` (`config.py:93-96`) & `ValidationConfig` (`config.py:99-128`)

Parsed identically in both `load_simulation_config` (`config.py:274-352`) and `load_ml_prep_config` (`config.py:405-483`) from **top-level** YAML keys (provided via `validation.yaml`).

| `ValidationConfig` Field | Type | Units | Top-Level YAML Key | Code Default | Shipped `validation.yaml` |
|---|---|---|---|---|---|
| `finite_values_enabled` | `bool` | — | `finite_values.enabled` | `True` | `true` |
| `pressure_min_Pa` | `float` | $\text{Pa}$ | `pressure_bounds.min_Pa` | `1_000_000.0` | `1_000_000.0` ($10\text{ bar}$) |
| `pressure_max_Pa` | `float` | $\text{Pa}$ | `pressure_bounds.max_Pa` | `10_000_000.0` | `10_000_000.0` ($100\text{ bar}$) |
| `flow_max_absolute_kg_s` | `float` | $\text{kg/s}$ | `flow_bounds.max_absolute_kg_s` | `500.0` | `500.0` |
| `temperature_min_K` | `float` | $\text{K}$ | `temperature_bounds.min_K` | `200.0` | `200.0` |
| `temperature_max_K` | `float` | $\text{K}$ | `temperature_bounds.max_K` | `400.0` | `400.0` |
| `mass_conservation_max_error` | `float` | $\%$ | `mass_conservation.max_error_percent` | `5.0` | **`200.0`** |
| `boundary_consistency_min_tolerance` | `float` | $\text{kg/s}$ | `boundary_consistency.min_tolerance_kg_s` | `1.0` | `1.0` |
| `boundary_consistency_percent_tolerance` | `float` | fraction | `boundary_consistency.percent_tolerance` | `0.05` ($5\%$) | `0.05` |
| `state_continuity_max_dP_dt_Pa_s` | `float` | $\text{Pa/s}$ | `state_continuity_pressure.max_dP_dt_Pa_s` | `1_000_000.0` | `1_000_000.0` ($10\text{ bar/s}$) |
| `linepack_enabled` | `bool` | — | `linepack_bounds.enabled` | `True` | `true` |
| `linepack_min_tonnes` | `float` | $\text{t}$ | `linepack_bounds.min_tonnes` | `5000.0` | `5000.0` |
| `linepack_max_tonnes` | `float` | $\text{t}$ | `linepack_bounds.max_tonnes` | `50000.0` | `50000.0` |
| `nominal_target_linepack_kg` | `float` | $\text{kg}$ | `linepack_bounds.nominal_target_kg` | `28_300_115.6` | `28_300_115.6` (used in Phase-2 `derived_labels.py`, not Phase-1 `validation.py`) |
| `flow_continuity_enabled` | `bool` | — | `flow_continuity.enabled` | `True` | `true` |
| `flow_continuity_max_dq_dt` | `float` | $\text{kg/s}^2$ | `flow_continuity.max_dq_dt_kg_s2` | `50.0` | `50.0` |
| `temperature_continuity_enabled` | `bool` | — | `temperature_continuity.enabled` | `True` | `true` |
| `temperature_continuity_max_dT_dt` | `float` | $\text{K/s}$ | `temperature_continuity.max_dT_dt_K_s` | `1.0` | `1.0` |
| `flow_reversal_allowed` | `bool` | — | `flow_reversal.allow_reversal` | `True` | `true` |
| `flow_reversal_max_reverse_kg_s` | `float` | $\text{kg/s}$ | `flow_reversal.max_reverse_flow_kg_s` | `-100.0` | `-100.0` |
| `max_pressure_drop_enabled` | `bool` | — | `max_pressure_drop.enabled` | `True` | **`false`** |
| `max_pressure_drop_Pa` | `float` | $\text{Pa}$ | `max_pressure_drop.max_drop_Pa` | `4_000_000.0` | `4_000_000.0` |
| `min_delivery_pressure_enabled` | `bool` | — | `min_delivery_pressure.enabled` | `True` | **`false`** |
| `min_delivery_pressure_Pa` | `float` | $\text{Pa}$ | `min_delivery_pressure.min_Pa` | `3_000_000.0` | `3_000_000.0` |
| `full_duration_required` | `bool` | — | `full_duration.require_full_duration` | `True` | **`false`** |
| `numeric_instability_enabled` | `bool` | — | `numeric_instability.enabled` | `True` | `true` |
| `numeric_instability_thresholds` | `Dict[str, NumericInstabilityThresholds]` | flips, ratio | `numeric_instability.thresholds.<COL>` | `{}` (inner defaults `100.0`, `5.0`) | `INLET_P/OUTLET_P`: `(100, 5)`, `INLET_Q/OUTLET_Q`: `(100, 10)`, `LINEPACK`: `(100, 2)` |

### 3.7 `WindowsConfig` (`config.py:64-69`), `SplittingConfig` (`config.py:72-76`), `MLPrepConfig` (`config.py:147-153`)

Used by Phase 2 (`prepare-ml`), parsed from `windows.yaml` + `validation.yaml`.

| Dataclass | Field | Type | Units | YAML Key | Shipped `windows.yaml` |
|---|---|---|---|---|---|
| `WindowsConfig` | `history_length_minutes` | `float` | $\text{min}$ | `windows.history_length_minutes` | `60.0` |
| `WindowsConfig` | `forecast_horizon_minutes` | `float` | $\text{min}$ | `windows.forecast_horizon_minutes` | `1440.0` ($24\text{ h}$) |
| `WindowsConfig` | `stride_minutes` | `float` | $\text{min}$ | `windows.stride_minutes` | `15.0` |
| `WindowsConfig` | `ml_sampling_dt_seconds` | `float` | $\text{s}$ | `windows.ml_sampling_dt_seconds` | `60.0` |
| `SplittingConfig` | `train` / `validation` / `test` | `float` | fraction | `splitting.{train,validation,test}` | `0.7` / `0.15` / `0.15` |
| `MLPrepConfig` | `windows`, `splitting`, `validation` | dataclasses | — | — | — |

### 3.8 `SimulationConfig` (`config.py:130-145`)

Root Phase-1 container returned by `load_simulation_config`:

| Field | Type | Default (`config.py:140-144` / `378-381`) | Shipped `simulation.yaml` | Notes |
|---|---|---|---|---|
| `steady_hold` | `SteadyHoldConfig` | — | `30.0 min` | Warmup hold duration & tolerances |
| `simulator` | `SimulatorSettings` | — | from JSON | Geometry, fluid, solver tolerances |
| `envelope` | `OperatingEnvelope` | — | from `envelope.yaml` | Safe operating bounds |
| `history` | `HistoryConfig` | — | from `events.yaml` | Pre-event durations & pattern weights |
| `events` | `EventsConfig` | — | from `events.yaml` | Family weights & parameters |
| `validation` | `ValidationConfig` | — | from `validation.yaml` | 16 QA checks |
| `parameter_sweep` | `ParameterSweepConfig` | `ParameterSweepConfig()` | roughness, $k_c$, drift | 3 LHS conditioning dimensions |
| `class_a_ratio` | `float` | `0.5` | `0.0` | Probability of Class A (zero dynamic history) |
| `noise` | `Dict[str, bool]` | `{"enabled": False}` | `{"enabled": False}` | Unused in Phase 1 |
| `units` | `Dict[str, str]` | `{}` | `{pressure: Pa, ...}` | Informational only |
| `save_full_state` | `bool` | `False` | `true` (**ignored!**) | **Never read from YAML** by `load_simulation_config` (`config.py:371-382` omits `save_full_state`); only set by `cli.py:242`! |

---

## 4. Function Reference

### 4.1 `_parse_variable_bounds(data: dict) -> VariableBounds` (`config.py:156-159`)
Casts `data["nominal"]`, `data["min"]`, `data["max"]` to `float` (`KeyError` if any key is missing). Compare with the nested helper `parse_bounds(b_dict, nom, m_min, m_max)` inside `load_simulation_config` (`config.py:356-363`), which tolerates `None` or partial dicts using `.get(...)`.

### 4.2 `deep_update(d: dict, u: Mapping) -> dict` (`config.py:165-171`)
Mutates `d` in place and returns it: for each `(k, v)` in `u`, recursively merges nested `collections.abc.Mapping` values via `deep_update(d.get(k, {}), v)`, and overwrites scalars or `list` values directly (lists are **replaced**, never concatenated).

### 4.3 `_load_yaml_with_includes(yaml_path: Path) -> dict` (`config.py:174-190`)
1. Reads `yaml_path` via `yaml.safe_load(f) or {}`.
2. If `"includes"` is in `data`:
   - Iterates through `data["includes"]` in order, resolving each `include_path = yaml_path.parent / include_file`.
   - Raises `FileNotFoundError(f"Included config not found: {include_path}")` if missing (`config.py:182-183`).
   - Recursively calls `_load_yaml_with_includes(include_path)` and merges into `base_data` via `deep_update`.
   - Deletes `data["includes"]` and merges `data` on top of `base_data` (`deep_update(base_data, data)`), so **keys in the parent file override keys in included files**, and later includes override earlier includes.

### 4.4 `load_simulation_config(yaml_path: str | Path) -> SimulationConfig` (`config.py:193-382`)
- Merges YAML via `_load_yaml_with_includes`.
- Resolves `project_root = Path(__file__).parent.parent` and opens `project_root / data.get("simulation_config_path", "configs/simulation_config.json")`.
- Strips directory components from `sim_data["pvt_file"]` and `sim_data["elevation_file"]` via `os.path.basename(...)` and re-roots them to `project_root / "lookup_tables" / pvt_name` and `project_root / "data" / elev_name` (`config.py:209-212`). This makes Windows or absolute file paths in `simulation_config.json` portable across Linux/Kaggle machines, at the cost of disallowing custom subdirectories.
- Constructs and returns `SimulationConfig` (noting that `save_full_state` is left at its dataclass default `False`).

### 4.5 `load_ml_prep_config(yaml_path: str | Path) -> MLPrepConfig` (`config.py:385-485`)
Loads `_load_yaml_with_includes(Path(yaml_path))` and constructs `WindowsConfig`, `SplittingConfig`, and `ValidationConfig` (via duplicated parsing code at `config.py:405-483`). Does **not** touch `configs/simulation_config.json`, so Phase-2 windowing can run on machines without engine lookup tables.

### 4.6 `validate_simulation_config(config: SimulationConfig) -> None` (`config.py:488-532`)

Enforces five invariants (raising `ValueError` or `FileNotFoundError`):

1. **History weights sum (`config.py:492-494`):**
   $$\left|\sum_{p} w_p - 1.0\right| \le 10^{-4}$$
2. **Event weights sum (`config.py:496-498`):**
   $$\left|\sum_{e} w_e - 1.0\right| \le 10^{-4}$$
3. **Envelope ordering (`config.py:501-518`):** For each of the 6 `OperatingEnvelope` `VariableBounds`: `bounds.min <= bounds.max` and `bounds.min <= bounds.nominal <= bounds.max`.
4. **Durations (`config.py:521-524`):** Every $d \in \text{history.duration\_minutes}$ satisfies $d > 0$; every $r \in \text{events.ramp\_minutes}$ satisfies $r \ge 0$.
5. **Asset existence (`config.py:526-532`):** `Path(config.simulator.pvt_file).exists()` and `Path(config.simulator.elevation_file).exists()`.

---

## 5. Worked Python Example (Verified)

```python
from data_generation import (
    load_simulation_config,
    load_ml_prep_config,
    validate_simulation_config,
)

sim_cfg = load_simulation_config("data_generation/configs/simulation.yaml")
validate_simulation_config(sim_cfg)

print("Length [m]:", sim_cfg.simulator.length)          # 450085.0
print("Duration [h]:", sim_cfg.simulator.t_end / 3600)  # 90.0
print("Class A ratio:", sim_cfg.class_a_ratio)          # 0.0
print("Save full state:", sim_cfg.save_full_state)      # False (YAML key ignored!)

ml_cfg = load_ml_prep_config("data_generation/configs/ml_prep.yaml")
print("Window lookback/horizon [min]:",
      ml_cfg.windows.history_length_minutes,
      ml_cfg.windows.forecast_horizon_minutes)          # 60.0 1440.0
```

---

## 6. Known Bugs & Gotchas

1. **`save_full_state` YAML key silently dropped (`config.py:371-382`):** `simulation.yaml` contains `save_full_state: true`, and `scenario_configurator.py:276` writes `sim_cfg_raw["save_full_state"]`, yet `load_simulation_config` never reads `data.get("save_full_state")`. Programmatic callers of `load_simulation_config` always get `save_full_state == False` unless they mutate the attribute manually.
2. **Shared mutable `configs/simulation_config.json`:** Clicking "Save All Configurations" in `scenario_configurator.py` or editing `configs/simulation_config.json` directly mutates `n_nodes`, `t_end`, `rtol`, `atol`, `max_step`, `pvt_file`, etc., changing every subsequent `load_simulation_config` call and engine baseline run.
3. **Unchecked constraints in `validate_simulation_config`:** Does not check `ParameterSweepConfig` ordering (`simulation.yaml` currently has `roughness_multiplier.nominal = 1.0 > max = 0.9`), does not check `inlet_flow` $\cap$ `outlet_flow` non-emptiness, does not check `splitting` ratios summing to `1.0`, and does not check `0.0 <= class_a_ratio <= 1.0`.
4. **Duplicated `ValidationConfig` parser (`config.py:274-352` vs `405-483`):** Adding a new validation rule requires editing both `load_simulation_config` and `load_ml_prep_config`.
5. **Dead/passthrough config fields:** `events.ramp_minutes`, `steady_hold.tolerances["linepack"]`, `noise`, `units`, `simulator.kc_multiplier`, and `simulator.drift_info` are parsed and stored on `SimulationConfig` but never drive Phase-1 simulation behavior.

---

## 7. Cross-Links

- Streamlit editor for these YAML/JSON files: [scenario_configurator.md](scenario_configurator.md)
- Repository-wide config overview: [../repository/configs.md](../repository/configs.md)
- CLI consumer: [cli.md](cli.md)
- Validation checks consuming `ValidationConfig`: [validation.md](validation.md)

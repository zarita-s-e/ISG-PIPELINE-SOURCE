---
id: REF-DG-SCENARIO-CONFIGURATOR
title: "data_generation/scenario_configurator.py"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Scenario Configurator"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/scenario_configurator.py"
---

# `data_generation/scenario_configurator.py`

Verified against `data_generation/scenario_configurator.py` (847 lines).

---

## 1. Overview & Launch

`data_generation/scenario_configurator.py` is a standalone interactive **Streamlit** web dashboard for inspecting, editing, previewing, and saving all YAML and JSON configuration files governing Phase-1 synthetic data generation, QA validation, and Phase-2 ML windowing.

### Launch Command

Run from the repository root:

```bash
./venv/bin/streamlit run data_generation/scenario_configurator.py
```

> [!WARNING]
> **Do not `import data_generation.scenario_configurator` in library or test code.** Lines `20-847` execute at module import time (`st.set_page_config`, file I/O into `st.session_state`, widget rendering). Also note that `streamlit` is imported at line 1 (`import streamlit as st`) even though `streamlit` is not listed in `requirements.txt` (see [../repository/requirements.md](../repository/requirements.md)).

---

## 2. Configuration Files Managed (`scenario_configurator.py:34-39`)

At startup (`lines 133-151`), the script loads six configuration files into `st.session_state` (`events_cfg`, `env_cfg`, `val_cfg`, `win_cfg`, `sim_cfg_raw`, `sim_json`). Clicking **"Save All Configurations"** at the bottom of the page (`lines 835-847`) overwrites **all six files** simultaneously:

| Constant (`line`) | File Path | Session State Key | Format & Writer |
|---|---|---|---|
| `EVENTS_YAML` (`34`) | `data_generation/configs/events.yaml` | `st.session_state.events_cfg` | `yaml.dump(..., sort_keys=False, default_flow_style=False)` |
| `ENV_YAML` (`35`) | `data_generation/configs/envelope.yaml` | `st.session_state.env_cfg` | `yaml.dump` |
| `VAL_YAML` (`36`) | `data_generation/configs/validation.yaml` | `st.session_state.val_cfg` | `yaml.dump` |
| `WIN_YAML` (`37`) | `data_generation/configs/windows.yaml` | `st.session_state.win_cfg` | `yaml.dump` |
| `SIM_YAML` (`38`) | `data_generation/configs/simulation.yaml` | `st.session_state.sim_cfg_raw` | `yaml.dump` |
| `SIM_JSON` (`39`) | `configs/simulation_config.json` | `st.session_state.sim_json` | `json.dump(..., indent=2)` |

---

## 3. Helper Functions (`scenario_configurator.py:112-172`)

| Function (`line`) | Signature | Behavior |
|---|---|---|
| `load_yaml` (`112`) | `(path: Path) -> dict` | Returns `{}` if `!path.exists()`, else `yaml.safe_load(f) or {}`. |
| `save_yaml` (`118`) | `(path: Path, data: dict) -> None` | Writes `yaml.dump(data, f, sort_keys=False, default_flow_style=False)`. Strips all `#` comments from target YAML files. |
| `load_json` (`122`) | `(path: Path) -> dict` | Returns `{}` if `!path.exists()`, else `json.load(f)`. |
| `save_json` (`128`) | `(path: Path, data: dict) -> None` | Writes `json.dump(data, f, indent=2)`. Preserves untouched keys in `sim_json` (e.g. `gas_composition`, `elevation_data`). |
| `normalize_group` (`153`) | `(keys: list[str], changed_key: str) -> None` | Streamlit `on_change` callback keeping probability/split slider groups normalized to $1.0$. |

### Simplex Normalization Formula (`normalize_group`, `lines 153-172`)

When user adjusts slider $k^*$ to value $w_{k^*} \in [0, 1]$, let $S_{\text{other}} = \sum_{k \neq k^*} w_k$ and $T = 1 - w_{k^*}$:

- If $T \le 0$: sets $w_{k^*} = 1.0$ and $w_k = 0.0$ for all $k \neq k^*$.
- Else if $S_{\text{other}} == 0$: distributes remainder equally, $w_k = T / (|K| - 1)$ for all $k \neq k^*$.
- Else: scales proportionally,
  $$w_k \leftarrow w_k \cdot \frac{1 - w_{k^*}}{\sum_{j \neq k^*} w_j} \quad \forall k \neq k^*$$

Used in Tab 3 (`pat_*` history weights), Tab 4 (`wt_*` event family weights), Tab 5 (`prob_fsm_continuous_state_probs_*`), and Tab 7 (`split_train`, `split_val`, `split_test`).

---

## 4. Tab-by-Tab Widget & Parameter Reference (`lines 176-830`)

### Tab 1: `Global & Solver` (`lines 192-342`)

Edits both `configs/simulation_config.json` (`sim_json`) and `data_generation/configs/simulation.yaml` (`sim_cfg_raw`).

| Widget Label | Target File & Key | UI Range / Step | Notes |
|---|---|---|---|
| Scenario Simulation Duration (hours) | `sim_json["t_end"]` | `1.0`–`1000.0 h`, step `1.0` | Multiplies hours by `3600.0` before storing in JSON (`line 207`). |
| Spatial Grid Nodes (`n_nodes`) | `sim_json["n_nodes"]` | `10`–`500`, step `5` | Fallback default `80`. |
| ODE Solver Max Step (seconds) | `sim_json["max_step"]` | `0.1`–`300.0 s`, step `1.0` | Fallback default `14.0`. |
| ODE Relative Tolerance (`rtol`) | `sim_json["rtol"]` | `1e-8`–`1e-2` (`%.1e`) | Fallback default `1e-5`. |
| ODE Absolute Tolerance (`atol`) | `sim_json["atol"]` | `1e-8`–`1e-2` (`%.1e`) | Fallback default `1e-5`. |
| Capacitance Multiplier (`kc_multiplier`) | `sim_json["kc_multiplier"]` | `0.1`–`10.0`, step `0.05` | **Misleading for Phase 1:** `runner.py:279` uses `scenario.kc_multiplier` sampled from `parameter_sweep.kc_multiplier`, ignoring `sim_json["kc_multiplier"]`! However, saving this mutates the shared `configs/simulation_config.json` read by direct engine runners and benchmarks! |
| Class A Scenario Ratio | `sim_cfg_raw["class_a_ratio"]` | `0.0`–`1.0`, step `0.05` | Fraction of clean steady-entry scenarios (`dyn_hist_dur_hr = 0`). |
| Save Full 2D Spatial State Matrices | `sim_cfg_raw["save_full_state"]` | checkbox (`bool`) | **Ineffective in CLI:** `cli.py:242` overwrites `config.save_full_state` with `--save-full-state` CLI flag. |
| Warmup Duration (minutes) | `sim_cfg_raw["steady_hold"]["duration_minutes"]` | `5.0`–`180.0 min`, step `5.0` | Preserves existing `steady_hold.tolerances` dict (`line 280`). |
| Roughness Multiplier Bounds | `sim_cfg_raw["parameter_sweep"]["roughness_multiplier"]` | range slider `0.5`–`2.0`, step `0.05` | Hardcodes `"nominal": 1.0` (`line 315`), which can violate `min <= nominal <= max` if user sets `r_max < 1.0` (as in shipped `simulation.yaml` `[0.5, 0.9]`). |
| Kc Multiplier Bounds | `sim_cfg_raw["parameter_sweep"]["kc_multiplier"]` | range slider `0.5`–`2.0`, step `0.05` | Hardcodes `"nominal": 1.0` (`line 327`). |
| Inlet Drift Bounds (kg/s) | `sim_cfg_raw["parameter_sweep"]["inlet_drift_kg_s"]` | range slider `0.0`–`5.0`, step `0.05` | Hardcodes `"nominal": 0.0` (`line 339`). Note `runner.py:282` passes `drift_info={'enabled': False, ...}`! |

> [!NOTE]
> Setting any range slider in `Parameter Sweep Configuration` to zero width (`min == max`, e.g. `(1.0, 1.0)`) will save cleanly here, pass `validate_simulation_config`, and then **crash `generate`** in `scipy.stats.qmc.scale` (`Bounds are not consistent 'l_bounds' < 'u_bounds'`).

### Tab 2: `Operating Envelope` (`lines 346-380`)

Iterates dynamically over `env_cfg["envelope"]`:
- Dict entries containing `"nominal"` render 3 `st.number_input` columns (`Min`, `Nominal`, `Max`).
- Scalar entries (`outlet_trip_pressure_barg`) render a single `st.number_input`.

### Tab 3: `History Patterns` (`lines 385-425`)

- Renders coupled `[0.0, 1.0]` sliders for every key in `events_cfg["history"]["patterns"]` with `on_change=normalize_group`.
- Renders a comma-separated text box for `events_cfg["history"]["duration_minutes"]`, parsing integers via `[int(x.strip()) for x in dur_str.split(",") if x.strip()]`.

### Tab 4: `Event Probabilities` (`lines 429-469`)

- Renders coupled `[0.0, 1.0]` sliders for every key in `events_cfg["events"]["weights"]` with `on_change=normalize_group`.
- Renders a comma-separated text box for `events_cfg["events"]["ramp_minutes"]` (note: `ramp_minutes` is validated by `config.py` but never consumed by `events.py`).

### Tab 5: `Event Families & FSM` (`lines 473-606`)

Creates one sub-tab per family in `events_cfg["events"]["parameters"]`:
- Dynamically generates `st.number_input` widgets for scalar parameters with heuristic bounds (`lines 499-519`: `"fraction"` $\to [0, 2]$; `"hr"|"minutes"|"dur"|"ramp"` $\to [0, 500]$; `"sigma"` $\to [1, 120]$; `"noise"` $\to [0, 5]$).
- For `state_probs` (`line 523`), renders 4 coupled sliders (`Nominal`, `Draft`, `Cycle`, `Trip`) normalized via `normalize_group`.
- Other `list` parameters render as comma-separated `st.text_input` fields (`lines 542-549`).
- **"Generate Preview for `<family>`" button (`lines 557-605`):**
  Synthesizes a sample boundary schedule using `generate_event` $\to$ `event_to_schedule` $\to$ `make_absolute_bc`, evaluates at 1-minute resolution (`np.arange(0, t_end_h, 1/60)`), and renders an interactive dark-theme Plotly figure (`INLET Flow` in `deepskyblue`, `OUTLET Flow` in `#FF9800`).

#### Discrepancies Between Tab 5 Preview and Actual `cli.py` / `runner.py` Execution

1. **Reads saved disk envelope, not unsaved Tab 2 edits (`line 564`):** Calls `load_simulation_config(SIM_YAML)` from disk to obtain `sim_cfg_obj.envelope`, whereas `baseline_flow` and `parameters` come from in-memory `st.session_state`.
2. **`inlet_shutdown` preview ignores dual ESD outlet schedule (`lines 576-585`):** The preview checks `if getattr(event_def, "event_type", None) == "fsm_continuous":` instead of `if schedules.get("is_dual"):`! For `inlet_shutdown`, `event_def.event_type` is `"inlet_flow"` while `schedules` is `{"is_dual": True, "inlet": ..., "outlet": ...}`. Passing `schedules` directly into `in_sched["times_hr"]` raises `KeyError: 'times_hr'` caught at `line 604` (`Failed to generate preview: 'times_hr'`)!
3. **Preview plots flat baseline on non-event boundaries (`line 582`):** Uses a synthetic `flat_sched` rather than `generate_history`.

### Tab 6: `QA Firewall & Validation` (`lines 610-759`)

Edits `val_cfg` (`validation.yaml`):
- **Left column (`Physical Absolute Limits`):** `finite_values.enabled`, `pressure_bounds.{min_Pa, max_Pa}`, `flow_bounds.max_absolute_kg_s`, `temperature_bounds.{min_K, max_K}`, `mass_conservation.max_error_percent`.
- **Right column (`Continuity & Delivery Limits`):** `max_pressure_drop.{enabled, max_drop_Pa}`, `min_delivery_pressure.{enabled, min_Pa}`, `full_duration.require_full_duration`, `flow_continuity.{enabled, max_dq_dt_kg_s2}`.
- **Bottom section (`Numerical Instability Checks`):** `numeric_instability.enabled` and per-column `max_flips_per_30_min` / `max_tv_ratio` for `INLET_P`, `OUTLET_P`, `INLET_Q`, `OUTLET_Q`, `LINEPACK` (UI fallback default for missing column flips is `10.0` at `line 745` vs `100.0` in `config.py:345`).
- **Validation settings NOT exposed in Tab 6** (preserved untouched in `val_cfg` on save): `boundary_consistency`, `state_continuity_pressure`, `linepack_bounds`, `temperature_continuity`, `flow_reversal`, and `steady_hold.tolerances`.

### Tab 7: `ML Prep & Windowing` (`lines 763-802`)

Edits `win_cfg` (`windows.yaml`):
- `windows.{history_length_minutes, forecast_horizon_minutes, stride_minutes, ml_sampling_dt_seconds}`.
- Coupled sliders for `splitting.{train, validation, test}` using `normalize_group`.

### Tab 8: `Static Specs (Read-Only)` (`lines 807-830`)

Displays read-only geometry (`length`, `diameter`, `roughness`, `elevation_file`) and fluid summary (`fluid_name`, `pvt_file`, hardcoded `"Methane (96.36% mol)"` / `"Nitrogen (2.18%), Ethane (1.22%)"` text) from `sim_json`.

---

## 5. `HELP_DICT` Tooltip Drift vs Actual Code (`lines 44-107`)

`HELP_DICT` provides `"Rigorous: ... \n\nSimple: ..."` tooltips for widgets, but several descriptions lag behind code refactors:

- **`class_a_ratio` (`line 52`):** Tooltip says *"Fraction of clean baseline scenarios generated without stochastic noise perturbations"*; in `cli.py:115-117`, Class A actually disables dynamic pre-event history (`dyn_hist_dur_hr = 0.0`, `pattern = "stable"`), and global trajectory noise was removed everywhere (`runner.py:326`).
- **`parameter_sweep` (`lines 296-299`):** Subheader says *"discrete grid values ... randomly sample one value from each list"*; in `distributions.py:116-136`, they are continuous 7D LHS bounds `[min, max]`.
- **`history_multiple_disturbances` (`line 59`):** Tooltip says *"Poisson-distributed sequence"*; `history.py:137-142` draws `rng.integers(2, 4)` (2 or 3 steps) at uniform times.
- **`wt_combined_disturbance` (`line 68`):** Tooltip says *"simultaneous uncorrelated shifts at both boundaries"*; `events.py:485-501` and `runner.py:165-180` apply the **exact same** single ramp schedule to both inlet and outlet.

---

## 6. Cross-Links

- Underlying YAML/JSON schemas & dataclasses: [config.md](config.md)
- Event preview functions (`generate_event`, `event_to_schedule`, `make_absolute_bc`): [events.md](events.md), [runner.md](runner.md)
- Shared `configs/simulation_config.json` impact on engine & pipeline: [../repository/configs.md](../repository/configs.md)

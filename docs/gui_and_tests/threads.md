# Asynchronous Worker Threads (`GUI/threads.py`)

Verified against `GUI/threads.py` (lines 1–717) on 2026-11-30.

## 1. Purpose & Architecture

`GUI/threads.py` encapsulates all long-running numerical, thermodynamic, and calibration workloads inside `PyQt6.QtCore.QThread` subclasses so the main Qt event loop never freezes during CoolProp EOS evaluations, ODE/PDE integration, or iterative parameter optimization.

All five thread classes are re-exported at package level in `GUI/__init__.py:11-17`. Each thread:
1. Accepts plain Python/NumPy/Pandas inputs in `__init__` (never mutating `QWidget` objects directly from the worker thread).
2. Runs heavy `engine` (`import engine as ISG`, `GUI/threads.py:18`) computations inside `run()`.
3. Streams status strings, captured `stdout`, structured result dicts, or formatted tracebacks back to the UI thread through `pyqtSignal` instances.
4. Is stored as an instance attribute on `PipelineSimulatorGUI` (`self.pvt_thread`, `self.simulation_thread`, `self.ss_thread`, `self.tm_thread`) to prevent premature Python garbage collection while the OS thread is executing.

```mermaid
flowchart LR
    subgraph GUI_Thread["Main Qt Thread (PipelineSimulatorGUI)"]
        MW["main_window.py"]
        SSTab["tabs/steady_state.py"]
        TMTab["tabs/transient.py"]
    end

    subgraph Worker_Threads["Background QThreads (GUI/threads.py)"]
        PVT1["PVTGenerationThread (:20)<br/>[Unused in GUI]"]
        PVTM["PVTGenerationThreadMulti (:86)"]
        SIM["SimulationThread (:150)"]
        SSM["SteadyStateMatchingThread (:458)"]
        TMM["TransientMatchingThread (:678)"]
    end

    subgraph Engine["Physics & Calibration Engine (engine/)"]
        EPVT1["PVT_lookup.GasPropertyTableGenerator"]
        EPVTM["PVT_lookup_multicomponent.<br/>MultiComponentGasPropertyTableGenerator"]
        ESIM["ISG.run_pipeline_simulation"]
        ESS["ISG.solve_steady_state +<br/>scipy.optimize.minimize_scalar"]
        EGEO["geo_kc_calibration.<br/>run_geo_calibration_gui"]
    end

    MW -->|"generate_pvt_lookup (:1926)"| PVTM --> EPVTM
    MW -->|"run_simulation (:1735)"| SIM --> ESIM
    SSTab -->|"run_steady_state_matching (:230)"| SSM --> ESS
    TMTab -->|"run_transient_matching (:255)"| TMM --> EGEO
    PVT1 -.-> EPVT1
```

### Summary of Thread Classes

| Class | Def Line | Instantiated By | Signals | Engine Entry Point |
|---|---|---|---|---|
| `PVTGenerationThread` | `GUI/threads.py:20` | *Unused* (re-exported in `GUI/__init__.py:12` only) | `finished(str, dict)`, `error(str)`, `progress(str)` | `engine.PVT_lookup.GasPropertyTableGenerator` |
| `PVTGenerationThreadMulti` | `GUI/threads.py:86` | `PipelineSimulatorGUI.generate_pvt_lookup` (`main_window.py:1926`) | `finished(str, dict)`, `error(str)`, `progress(str)` | `engine.PVT_lookup_multicomponent.MultiComponentGasPropertyTableGenerator` |
| `SimulationThread` | `GUI/threads.py:150` | `PipelineSimulatorGUI.run_simulation` (`main_window.py:1735`) | `finished(dict)`, `error(str)`, `log(str)` | `ISG.run_pipeline_simulation` |
| `SteadyStateMatchingThread` | `GUI/threads.py:458` | `SteadyStateMatchingTabMixin.run_steady_state_matching` (`tabs/steady_state.py:230`) | `finished(dict)`, `error(str)`, `progress(str)`, `debug_log(str)` | `ISG.solve_steady_state` inside `scipy.optimize.minimize_scalar` |
| `TransientMatchingThread` | `GUI/threads.py:678` | `TransientMatchingTabMixin.run_transient_matching` (`tabs/transient.py:255`) | `progress(str)`, `debug_log(str)`, `finished(dict)`, `error(str)` | `engine.geo_kc_calibration.run_geo_calibration_gui` |

---

## 2. `PVTGenerationThread` (`GUI/threads.py:20`)

Single-component CoolProp PVT lookup-table generator thread.

> [!NOTE]
> **Dead/unreferenced in the GUI:** `PipelineSimulatorGUI.generate_pvt_lookup` (`GUI/main_window.py:1926`) exclusively instantiates `PVTGenerationThreadMulti`. `PVTGenerationThread` remains exported in `GUI/__init__.py:12` for backward compatibility.

### Signals (`GUI/threads.py:31-33`)

| Signal | Payload Types | Meaning |
|---|---|---|
| `finished` | `(str, dict)` | `(output_file_path, validation_stats)` from `save_lookup_table()` and `validate_table()` |
| `error` | `(str,)` | `str(e)` without traceback (`GUI/threads.py:83`) |
| `progress` | `(str,)` | Human-readable stage status messages |

### Methods

#### `__init__(self, config)` (`GUI/threads.py:35`)

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `config` | `engine.PVT_lookup.LookupTableConfig` | SI (`Pa`, `K`) | *required* | Grid bounds (`p_min`, `p_max`, `T_min`, `T_max`, `nP`, `nT`), `fluid_name`, `output_dir` |

#### `run(self) -> None` (`GUI/threads.py:39`)

Sequential algorithm:
1. Imports `engine.PVT_lookup` lazily (`:45`) and instantiates `GasPropertyTableGenerator(self.config)` (`:49`).
2. Calls `generator.fill_property_grids()` (`:53`) to evaluate $\rho$, $\mu$, $(\partial\rho/\partial P)_T$, and $Z$ across the $(P, T)$ grid.
3. If `generator.failed_points > 0` (e.g., two-phase dome failures), calls `generator.handle_invalid_points()` (`:56-58`) for nearest-neighbour infill.
4. Calls `validation_stats = generator.validate_table()` (`:62`) and emits `f"Success rate: {validation_stats['success_rate']:.1f}%"`.
5. Calls `output_file = generator.save_lookup_table()` (`:67`) to write the compressed `.npz` archive.
6. Calls `generator.plot_property_surfaces_plotly(save_plots=True)` (`:72`) and `generator.plot_property_contours_plotly(save_plots=True)` (`:75`).
7. Emits `self.finished.emit(output_file, validation_stats)` (`:80`), or `self.error.emit(str(e))` (`:83`) on any exception.

---

## 3. `PVTGenerationThreadMulti` (`GUI/threads.py:86`)

Multi-component CoolProp HEOS mixture PVT lookup-table generator thread. Driven by the **Fluid** tab's **Generate PVT Gas Properties** button (`GUI/main_window.py:1847-1938`).

### Signals & Slot Wiring (`GUI/threads.py:96-98`, `GUI/main_window.py:1927-1929`)

| Signal | Payload Types | Connected GUI Slot |
|---|---|---|
| `progress` | `(str,)` | `PipelineSimulatorGUI.on_pvt_progress` (`main_window.py:1939`) |
| `finished` | `(str, dict)` | `PipelineSimulatorGUI.on_pvt_finished` (`main_window.py:1943`) |
| `error` | `(str,)` | `PipelineSimulatorGUI.on_pvt_error` (`main_window.py:1981`) |

### Methods

#### `__init__(self, config)` (`GUI/threads.py:100`)

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `config` | `engine.PVT_lookup_multicomponent.LookupTableConfig` | SI (`Pa` abs, `K`, mole fractions summing to `1.0`) | *required* | Normalized mixture `composition: dict[str, float]`, `p_min`, `p_max`, `T_min`, `T_max`, `nP`, `nT`, `output_dir="lookup_tables"` |

#### `run(self) -> None` (`GUI/threads.py:104`)

1. Imports `engine.PVT_lookup_multicomponent as PVT_multi` (`:107`) and creates `PVT_multi.MultiComponentGasPropertyTableGenerator(self.config)` (`:111`).
2. Evaluates mixture grids via `generator.fill_property_grids()` (`:115`, parallelized across CPU cores per isobar inside `engine/PVT_lookup_multicomponent.py`).
3. Repairs failed phase-envelope points when `generator.failed_points > 0` via `generator.handle_invalid_points()` (`:118-120`).
4. Runs `validation_stats = generator.validate_table()` (`:124`) and emits `success_rate`.
5. Saves `.npz` file via `output_file = generator.save_lookup_table()` (`:129`).
6. Generates interactive Plotly HTML diagnostics via `plot_property_surfaces_plotly(save_plots=True)` (`:134`) and `plot_property_contours_plotly(save_plots=True)` (`:137`).
7. Emits `self.finished.emit(output_file, validation_stats)` (`:142`). On exception, formats `f"{str(e)}\n\n{traceback.format_exc()}"` and emits `self.error` (`:144-147`).

> [!WARNING]
> **Plotly 7 compatibility bug after NPZ save (`GUI/threads.py:129-137`):** In `engine/PVT_lookup.py` and `engine/PVT_lookup_multicomponent.py` (see [../engine/pvt.md](../engine/pvt.md)), Plotly colorbar `titleside` is deprecated/removed in Plotly 7 and raises `ValueError` during Step 5 (`plot_property_surfaces_plotly`). Because Step 4 (`save_lookup_table` at `:129`) has already written the `.npz` file to `lookup_tables/`, the `.npz` file is created on disk, yet `PVTGenerationThreadMulti` jumps to `except Exception` (`:144`) and emits `error` instead of `finished`, leaving `self.pvt_file_path` unset until the user loads the saved `.npz` manually.

---

## 4. `SimulationThread` (`GUI/threads.py:150`)

Executes the full steady-state + transient Method-of-Lines PDE pipeline simulation (`ISG.run_pipeline_simulation`), captures solver `stdout`, embeds run metadata, and scans the HRM outlet pressure trajectory for emergency trip crossings.

### Signals & Slot Wiring (`GUI/threads.py:161-163`, `GUI/main_window.py:1736-1738`)

| Signal | Payload Types | Connected GUI Slot |
|---|---|---|
| `finished` | `(dict,)` | `PipelineSimulatorGUI.on_simulation_finished` (`main_window.py:1751`) |
| `error` | `(str,)` | `PipelineSimulatorGUI.on_simulation_error` (`main_window.py:1778`) |
| `log` | `(str,)` | `PipelineSimulatorGUI.on_simulation_log` (`main_window.py:1744`) |

### Methods

#### `__init__(self, config_dict)` (`GUI/threads.py:165`)

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `config_dict` | `dict` | SI (`m`, `Pa` abs, `K`, `kg/s`, `s`) + schedule hours (`times_hr`) | *required* | Flat dictionary produced by `PipelineSimulatorGUI.get_config_dict()` (`GUI/main_window.py:1481`); stored as `self.config` |

### Config Keys Consumed by `SimulationThread.run()`

| Key | Type | Units | Required / Optional | Used At |
|---|---|---|---|---|
| `'length'` | `float` | `m` | Required | `ISG.PipelineConfig` (`:179`) |
| `'diameter'` | `float` | `m` | Required | `ISG.PipelineConfig` (`:180`) |
| `'roughness'` | `float` | `m` | Required | `ISG.PipelineConfig` (`:181`) |
| `'elevation_change'` | `float` | `m` | Required | `ISG.PipelineConfig` (`:182`) |
| `'n_nodes'` | `int` | — | Required | `ISG.PipelineConfig` (`:183`) |
| `'fluid_name'` | `str` | — | Required | `ISG.FluidConfig(viscosity=None)` (`:186-189`) |
| `'mass_flow'` | `float` | `kg/s` | Required | `ISG.OperatingConditions` (`:192`) |
| `'p_inlet'`, `'p_outlet'` | `float` | `Pa` (abs) | Required | `ISG.OperatingConditions` (`:193-194`) |
| `'T_inlet'`, `'T_outlet'` | `float` | `K` | Required | `ISG.OperatingConditions` (`:195-196`), constant temp closures in `'absolute'` mode (`:302-305`) |
| `'hrm_trip_pressure'` | `float` | `Pa` (abs) | Optional (`.get()` at `:197`, `'in'` check at `:343`) | `ISG.OperatingConditions` + `detect_hrm_trips` (`:344`) |
| `'t_end'` | `float` | `s` | Required | `ISG.SimulationConfig` (`:201`) |
| `'rtol'`, `'atol'` | `float` | — | Required | `ISG.SimulationConfig` (`:202-203`) |
| `'max_step'` | `float` | `s` | Required | `ISG.SimulationConfig` (`:204`) |
| `'use_lru_cache'` | `bool` | — | Required | `ISG.SimulationConfig` (`:206`; note `use_lookup_table=False` and `lookup_table_points=2000` are hardcoded at `:205, :207`) |
| `'pvt_file'`, `'elevation_file'` | `str` | path | Required | `ISG.DataFilesConfig` (`:210-213`) |
| `'bc_mode'` | `str` | `'auto' \| 'multiplier' \| 'absolute'` | Required | Branch selector (`:224, :239`) |
| `'inlet_times_hr'`, `'outlet_times_hr'` | `np.ndarray` | `hours` | Required if `bc_mode != 'auto'` | Schedule timestamps relative to `simulation_start_datetime` (`:227, :232, :291, :297`) |
| `'inlet_multipliers'`, `'outlet_multipliers'` | `np.ndarray` | dimensionless | Required if `bc_mode == 'multiplier'` | Flow multipliers (`:228, :233`) |
| `'inlet_abs_values'`, `'outlet_abs_values'` | `np.ndarray` | `kg/s` | Required if `bc_mode == 'absolute'` | Absolute mass-flow targets (`:292, :298`) |
| `'inlet_transition'`, `'outlet_transition'` | `float \| np.ndarray` | `s` | Required if `bc_mode != 'auto'` | Ramp durations in **seconds** (converted from hours in `get_config_dict`) (`:229, :234, :293, :299`) |
| `'kc_multiplier'` | `float` | dimensionless | Optional (default `1.0`) | `float(self.config.get('kc_multiplier', 1.0) or 1.0)` (`:325`) |
| `'kc_model'` | `dict \| None` | — | Optional (`None`) | Passed to `run_pipeline_simulation` (`:326`) |
| `'drift_info'` | `dict \| None` | `{'enabled': bool, 'value': kg/s, 'policy': 'inlet'}` | Optional (`None`) | Passed to `run_pipeline_simulation` (`:327`) |
| `'simulation_start_datetime'` | `datetime` | local time | Optional | Copied into `results['simulation_start_datetime']` (`:339-340`) and used in `detect_hrm_trips` (`:418`) |

#### `run(self) -> None` (`GUI/threads.py:169`)

Step-by-step execution:
1. **Stdout redirection (`:174-176`):** Opens `output_buffer = io.StringIO()` inside `with contextlib.redirect_stdout(output_buffer):` so every `print(...)` inside `engine` and `detect_hrm_trips` is buffered until completion.
2. **Dataclass construction (`:178-213`):** Builds `ISG.PipelineConfig`, `ISG.FluidConfig(name=..., viscosity=None)`, `ISG.OperatingConditions`, `ISG.SimulationConfig(use_lookup_table=False, lookup_table_points=2000, ...)`, and `ISG.DataFilesConfig` (see [../engine/README.md](../engine/README.md)).
3. **Boundary-condition resolution (`:218-313`):**
   - `'auto'`: Leaves `boundary_conditions_override` and all four `*_schedule` dicts as `None`; `ISG.run_pipeline_simulation` uses its default internal schedules.
   - `'multiplier'` (`:224-237`): Populates `inlet_schedule` and `outlet_schedule` dicts (`{'times_hr', 'multipliers', 'transition_time'}`) and leaves `inlet_temp_schedule = outlet_temp_schedule = None`.
   - `'absolute'` (`:239-312`): Calls nested helper `make_absolute_bc` (`:243`) for inlet and outlet flows, builds constant temperature callables `lambda t: operating.T_inlet` and `lambda t: operating.T_outlet` (`:302-305`), and constructs `ISG.BoundaryConditions(inlet_flow_func, outlet_flow_func, Tinlet_func, Toutlet_func)` (`:307-312`).
4. **Solver invocation (`:317-329`):** Calls `ISG.run_pipeline_simulation(..., verbose=True)`.
5. **Post-processing & trip scan (`:332-345`):**
   - Injects `results['config'] = {'pipeline': pipeline, 'fluid': fluid, 'operating': operating, 'simulation': simulation_config}` (`:332-337`).
   - Copies `simulation_start_datetime` if present (`:339-340`).
   - If `'hrm_trip_pressure' in self.config`, invokes `self.detect_hrm_trips(results, self.config['hrm_trip_pressure'])` and stores `results['trip_events']` (`:343-345`).
6. **Signal emission (`:348-356`):** Emits `self.log.emit(output_buffer.getvalue())` (all buffered output in one batch at completion, not line-by-line during integration) followed by `self.finished.emit(results)`. Exceptions emit `f"{type(e).__name__}: {str(e)}\n\n{traceback.format_exc()}"` on `self.error`.

#### Nested Helper: `make_absolute_bc(times_hr, values, transition)` (`GUI/threads.py:243`)

Constructs a piecewise-linear function $q(t): \mathbb{R} \to \mathbb{R}$ (`kg/s` as a function of `t` in seconds) using `scipy.interpolate.interp1d` (`kind='linear'`, `bounds_error=False`, `fill_value=(flow_vals[0], flow_vals[-1])`).

| Parameter | Type | Units | Meaning |
|---|---|---|---|
| `times_hr` | `Sequence[float] \| np.ndarray` | `h` | Chronological event start offsets from $t = 0$ |
| `values` | `Sequence[float] \| np.ndarray` | `kg/s` | Target mass flow after each ramp |
| `transition` | `float \| Sequence[float] \| np.ndarray` | `s` | Scalar ramp duration or per-row ramp durations in **seconds** |

**Knot-construction algorithm (`GUI/threads.py:248-287`):**
- If `len(times_hr) == 0`, returns `lambda t: values[0] if len(values) > 0 else 0.0` (`:248-249`).
- Initializes `current_val = values[0]` (`:251`).
- For each event $i \in \{0, \dots, N-1\}$ with $t_{\text{start}, i} = 3600 \cdot \text{times\_hr}[i]$ and ramp duration $\Delta t_i$:
  - **Normal non-overlapping case** ($i = 0$ or $t_{\text{start}, i} \ge t_{\text{last}}$) (`:268-272`): appends two knots $(t_{\text{start}, i}, \text{current\_val})$ and $(t_{\text{start}, i} + \Delta t_i, v_i)$, so for $t \in [t_{\text{start}, i}, t_{\text{start}, i} + \Delta t_i]$:
    $$q(t) = \text{current\_val} + \frac{v_i - \text{current\_val}}{\Delta t_i}\,(t - t_{\text{start}, i})$$
  - **Overlapping ramp case** ($i > 0$ and $t_{\text{start}, i} < t_{\text{last}}$, i.e., previous ramp $t_{\text{start}, i-1} + \Delta t_{i-1}$ has not finished before $t_{\text{start}, i}$) (`:262-267`): pops `(t_last, v_{i-1})` and appends `(t_start_i, v_i)` directly, replacing both the unfinished tail of ramp $i-1$ and ramp $i$'s own duration $\Delta t_i$ with a single linear segment from $(t_{\text{start}, i-1}, v_{i-2})$ to $(t_{\text{start}, i}, v_i)$.
  - Sets `current_val = v_i` (`:274`).
- Appends sentinel `(1e10, current_val)` (`:276-277`) to hold the final value flat up to $10^{10}\,\text{s}$.

> [!IMPORTANT]
> **First-row flat behavior (`GUI/threads.py:251`):** Because `current_val` is initialized to `values[0]` (not `operating.mass_flow`), event $i = 0$ always produces a flat segment from `values[0]` to `values[0]`, and for $t < t_{\text{start}, 0}$, `fill_value` clamps $q(t) = \text{values}[0]$. If `values[0]` differs from the solved steady-state `operating.mass_flow`, the solver experiences an immediate step discontinuity at $t = 0^+$.

#### `detect_hrm_trips(self, results, hrm_trip_pressure_pa) -> list[dict]` (`GUI/threads.py:358`)

Scans the outlet pressure history $P_{\text{out}}(t)$ for crossings beneath the contractual HRM minimum delivery pressure $P_{\text{trip}}$.

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `results` | `dict` | SI | *required* | Simulation output dict containing `'times'` `(n_times,)` and `'pressures'` `(n_times, n_nodes)` (or transposed) |
| `hrm_trip_pressure_pa` | `float` | `Pa` (abs) | *required* | Absolute trip threshold $(P_{\text{trip, barg}} + 1.01325) \times 10^5$ |

**Algorithm (`GUI/threads.py:366-455`):**
1. Extracts `outlet_pressures`: `pressures[:, -1]` if `pressures.shape[0] == len(times)` else `pressures[-1, :]` (`:372-375`).
2. Computes $\Delta P_i = P_{\text{out}}(t_i) - P_{\text{trip}}$ (`:389`).
3. **Primary crossing scan (`:392-427`):** Finds the **first** index $i$ where $\Delta P_i \ge 0$ and $\Delta P_{i+1} < 0$. Linearly interpolates the exact crossing time:
   $$t_{\text{trip}} = t_i + \frac{P_{\text{trip}} - P_{\text{out}}(t_i)}{P_{\text{out}}(t_{i+1}) - P_{\text{out}}(t_i)}\,(t_{i+1} - t_i)$$
   Appends one dict (`'type': 'HRM_TRIP_START'`, `'description': 'HRM Trip activated at intersection'`, `'time': intersection_time`, `'pressure_pa': hrm_trip_pressure_pa`, `'pressure_barg': (hrm_trip_pressure_pa - 101325) / 1e5`) and breaks (`:427`).
4. **Fallback violation check (`:430-454`):** If no downward crossing occurred (`not trip_found`), checks `outlet_pressures < hrm_trip_pressure_pa` (e.g., simulation started below threshold at $t = 0$ and never rose above it) and records the first violating sample `first_below_idx`.
5. **Returns:** `list[dict]` containing `0` or `1` trip event dictionary.

---

## 5. `SteadyStateMatchingThread` (`GUI/threads.py:458`)

Calibrates internal pipe wall roughness $\varepsilon$ (`m`) against one or more historical steady-state DCS operating snapshots using bounded scalar optimization (`scipy.optimize.minimize_scalar(..., method='bounded')`, `GUI/threads.py:606-611`; based on Brent's method).

### Signals & Slot Wiring (`GUI/threads.py:464-467`, `GUI/tabs/steady_state.py:231-234`)

| Signal | Payload Types | Connected GUI Slot |
|---|---|---|
| `finished` | `(dict,)` | `SteadyStateMatchingTabMixin.on_ss_optimization_finished` (`tabs/steady_state.py:237`) |
| `error` | `(str,)` | `SteadyStateMatchingTabMixin.on_ss_optimization_error` (`tabs/steady_state.py:269`) |
| `progress` | `(str,)` | `lambda msg: self.ss_status_label.setText(msg)` |
| `debug_log` | `(str,)` | `lambda msg: self.output_text.append(msg)` |

### Methods

#### `__init__(self, data_rows, config_dict, opt_settings=None)` (`GUI/threads.py:469`)

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `data_rows` | `list[dict]` | `'flow'` (`kg/s`), `'p_in'`/`'p_out'` (`barg`), `'T_in'`/`'T_out'` (`°C`) | *required* | Parsed rows from `self.ss_matching_table` |
| `config_dict` | `dict` | SI (`m`, paths) | *required* | Flat config dict (`length`, `diameter`, `roughness`, `elevation_change`, `n_nodes`, `fluid_name`, `pvt_file`, `elevation_file`) |
| `opt_settings` | `dict \| None` | `m`, dimensionless | `{'lower_bound_m': 1e-6, 'upper_bound_m': 10e-3, 'maxiter': 50, 'xatol': 1e-6}` | Optimizer bounds and stopping tolerances |

#### `run(self) -> None` & `objective(roughness_m)` (`GUI/threads.py:481`, `:545`)

1. Builds `ISG.PipelineConfig`, `ISG.FluidConfig`, and `ISG.DataFilesConfig` (`:488-504`).
2. Loads `dz_array = ISG.load_elevation_profile(...)` and `(rho_func, drho_dp_func, viscosity_func) = ISG.create_property_functions_from_npz(...)` while silencing `sys.stdout` (`:507-517`).
3. Emits formatted table header to `debug_log` (`:523-541`).
4. **Objective evaluation (`objective(roughness_m)`, `:545-601`):**
   For candidate roughness $\varepsilon \in [\varepsilon_{\min}, \varepsilon_{\max}]$ (in meters):
   - Updates `pipeline_config.roughness = roughness_m` and rebuilds `friction_func = ISG.create_friction_factor_function(..., use_cache=False, verbose=False)` (`:550-553`).
   - For each observation row $k \in \{1, \dots, K\}$, converts gauge/Celsius inputs to SI:
     $$P_{\text{in}, k} = (p_{\text{in, barg}, k} + 1.01325)\times 10^5\;\text{Pa}, \qquad T_{\text{in}, k} = T_{\text{in, °C}, k} + 273.15\;\text{K}$$
     (likewise for outlet) and calls `ISG.solve_steady_state(pipeline_config, fluid_config, op_cond, rho_func, friction_func, g=9.80665)` (`:572-575`), which solves the steady-state BVP for `op_cond.mass_flow` $\hat{\dot{m}}_k(\varepsilon)$ in-place given fixed $(P_{\text{in}, k}, P_{\text{out}, k})$ (see [../engine/steady_state.md](../engine/steady_state.md)).
   - Accumulates the **mass-flow Sum of Squared Errors (SSE)**:
     $$J(\varepsilon) = \sum_{k=1}^{K} \bigl(\hat{\dot{m}}_k(\varepsilon) - \dot{m}_{\text{meas}, k}\bigr)^2$$
   - Failed row solves add a penalty of $+10^{10}$ (`:585`); if `valid_evals == 0`, returns $10^{18}$ (`:588-589`).
5. **Minimization (`:606-611`):** Runs `minimize_scalar(objective, bounds=(lb, ub), method='bounded', options={'xatol': ..., 'maxiter': ...})`.
6. **Final verification pass (`:613-669`):** Re-evaluates all rows at $\varepsilon_{\text{opt}} = \text{res.x}$, computes Mean Absolute Error:
   $$\text{MAE}_{\dot{m}} = \frac{1}{K_{\text{valid}}} \sum_{k} \bigl|\hat{\dot{m}}_k(\varepsilon_{\text{opt}}) - \dot{m}_{\text{meas}, k}\bigr|$$
   and emits `{'optimal_roughness_mm': opt_roughness_mm, 'mae_mf': mae_mf, 'success': True}` (`:665-669`). If `not res.success`, emits `self.error.emit(f"Optimization failed: {res.message}")` (`:671`).

---

## 6. `TransientMatchingThread` (`GUI/threads.py:678`)

Runs empirical linepack capacitance ($k_c$) and flow-meter drift ($b$, $\varepsilon_{\text{inlet}}$) calibration on historical DCS time-series data via `engine.geo_kc_calibration.run_geo_calibration_gui` (see [../engine/geo_calibration.md](../engine/geo_calibration.md)).

> [!NOTE]
> **Stale docstring (`GUI/threads.py:680-681, 695`):** The class and `run()` docstrings describe a *"machine-learning based transient friction model"* and *"neural network / XGBoost calibration sub-engine"*. In reality, `run_geo_calibration_gui` fits a 2-parameter Ordinary Least Squares (OLS) mass-balance model $\Delta M_{\text{th}}(t) \approx k_c\,\Delta M_{\text{dcs}}(t) + b\,t$ — there is no friction calibration, neural network, or XGBoost in the code.

### Signals & Methods (`GUI/threads.py:684-717`)

| Signal | Payload Types | Connected GUI Slot (`tabs/transient.py:256-259`) |
|---|---|---|
| `progress` | `(str,)` | `lambda msg: self.tm_exec_status.setText(msg)` |
| `debug_log` | `(str,)` | `lambda msg: self.output_text.append(msg)` |
| `finished` | `(dict,)` | `TransientMatchingTabMixin.on_tm_finished` (`tabs/transient.py:262`) |
| `error` | `(str,)` | `TransientMatchingTabMixin.on_tm_error` (`tabs/transient.py:295`) |

- **`__init__(self, data_df, config_dict)` (`:689`):** Stores `data_df` (`pd.DataFrame` with `DATE`, `INLET Q/P/T`, `OUTLET Q/P/T`) and `config_dict` (output of `get_config_dict()` augmented with `'n_segments'` at `tabs/transient.py:243`).
- **`run(self)` (`:694`):** Defines `callback(msg)` emitting to **both** `self.progress` and `self.debug_log` (`:699-701`), calls `models = geo_kc_calibration.run_geo_calibration_gui(self.data_df, self.config_dict, self.config_dict['pvt_file'], callback=callback)` (`:703-708`), and emits `{'success': True, 'models': models}` (`:710-713`).

---

## 7. Edge Cases & Known Issues

1. **Duplicate knots when `transition == 0` in `make_absolute_bc` (`GUI/threads.py:269-272`):** If a user imports a CSV with `Transition = 0.0` in `absolute` mode, `time_points` receives two identical timestamps `[t_start, t_start]` with distinct values `[current_val, new_val]`. In SciPy's `interp1d(..., kind='linear')`, dividing by `t_start - t_start = 0` produces `nan`/`inf` slopes or `ValueError` depending on SciPy version. (The GUI spinbox enforces `min = 0.001 h`, `tabs/boundary.py:108`, but CSV import at `tabs/boundary.py:261` allows `0.0`.)
2. **`None` trip pressure check (`GUI/threads.py:343`):** `if 'hrm_trip_pressure' in self.config:` checks key presence rather than `self.config.get('hrm_trip_pressure') is not None`. Passing `{'hrm_trip_pressure': None}` from custom caller code raises `TypeError: unsupported operand type(s) for -: 'NoneType' and 'int'` at `:379`. (From the GUI, `get_config_dict` always supplies a `float`.)
3. **Initial sub-threshold recovery masks $t = 0$ trip (`GUI/threads.py:397-430`):** If $P_{\text{out}}(0) < P_{\text{trip}}$, then rises above $P_{\text{trip}}$, and later crosses back below $P_{\text{trip}}$ at $t_2 > 0$, `detect_hrm_trips` reports the downward crossing at $t_2$ and skips the fallback check that would have flagged $t = 0$.
4. **Multi-row `debug_log` prints only Row 1's flow (`GUI/threads.py:594-600`):** Inside `SteadyStateMatchingThread.run()`, `mf_solved` and `err` logged per iteration always show `solved_flows[0]` and `mf_solved - self.data_rows[0]['flow']`, while `SSE` correctly sums over all `K` rows.
5. **Direct `sys.stdout` mutation (`GUI/threads.py:507-517, 569-577, 640-648`):** `SteadyStateMatchingThread` reassigns process-global `sys.stdout` (and `SimulationThread` uses `contextlib.redirect_stdout`, which also mutates `sys.stdout`). Running two threads concurrently (e.g., simulation + calibration) races on `sys.stdout`.

## 8. Cross-Links

- Caller window & slots: [main_window.md](main_window.md)
- Tab launchers (`SteadyStateMatchingTabMixin`, `TransientMatchingTabMixin`, `BoundaryTabMixin`, `FluidTabMixin`): [tabs.md](tabs.md)
- Unit tests mocking `SteadyStateMatchingThread`: [tests.md](tests.md)
- Engine physics & calibration targets: [../engine/simulation.md](../engine/simulation.md), [../engine/steady_state.md](../engine/steady_state.md), [../engine/pvt.md](../engine/pvt.md), [../engine/geo_calibration.md](../engine/geo_calibration.md)

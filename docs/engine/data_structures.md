# `engine/data_structures.py` — Typed Configuration Dataclasses

Source: [data_structures.py](../../engine/data_structures.py) (221 lines).

`engine/data_structures.py` defines the six `@dataclass` configuration containers consumed by the physics engine ([simulation.md](simulation.md), [steady_state.md](steady_state.md), [transient_kernels.md](transient_kernels.md), [friction.md](friction.md), [properties.md](properties.md), [boundary_conditions.md](boundary_conditions.md), [plotting.md](plotting.md), [summary.md](summary.md)). All physical quantities inside these dataclasses use strict **SI units** (`m`, `Pa` absolute, `K`, `kg/s`, `s`, `Pa·s`). Unit conversions from engineering inputs (`barg`, `°C`, `mm`, `hours`) happen upstream in `GUI/main_window.py`, `GUI/threads.py`, and `data_generation/`.

---

## Class Inventory

| Class | Line (`class`) | Decorator | Role |
|---|---|---|---|
| `DataFilesConfig` | [L21](../../engine/data_structures.py#L21) | `@dataclass` ([L20](../../engine/data_structures.py#L20)) | File paths to the `.npz` PVT property table and `.csv` elevation survey |
| `PipelineConfig` | [L44](../../engine/data_structures.py#L44) | `@dataclass` ([L43](../../engine/data_structures.py#L43)) | Pipe geometry, staggered-grid node count, and derived `area`, `dx`, `dz` |
| `FluidConfig` | [L107](../../engine/data_structures.py#L107) | `@dataclass` ([L106](../../engine/data_structures.py#L106)) | Fluid identifier, viscosity fallback/callable, and CoolProp molar-mass properties |
| `OperatingConditions` | [L135](../../engine/data_structures.py#L135) | `@dataclass` ([L134](../../engine/data_structures.py#L134)) | Steady-state boundary state at $t = 0$ and optional downstream trip setpoint |
| `SimulationConfig` | [L167](../../engine/data_structures.py#L167) | `@dataclass` ([L166](../../engine/data_structures.py#L166)) | ODE integration horizon, tolerances, step cap, and dynamically attached solver flags |
| `BoundaryConditions` | [L199](../../engine/data_structures.py#L199) | `@dataclass` ([L198](../../engine/data_structures.py#L198)) | Four continuous functions $f(t)$ supplying transient inlet/outlet flows and temperatures |

> **Name collision warning:** `data_generation/config.py:131` also defines a `@dataclass class SimulationConfig` (exported as `data_generation.SimulationConfig`). Inside `data_generation/simulation/runner.py`, the engine class is accessed via `import engine as ISG; ISG.SimulationConfig(...)` ([runner.py:243](../../data_generation/simulation/runner.py#L243)) while `SimulationConfig` bare refers to the data-generation YAML config.

---

## 1. `DataFilesConfig`

Defined at [data_structures.py:21-40](../../engine/data_structures.py#L21-L40).

```python
@dataclass
class DataFilesConfig:
    pvt_lookup_file: str
    elevation_file: str
```

### Fields

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `pvt_lookup_file` | `str` | file path | *required* | Path (relative to CWD or absolute) to a pre-computed `.npz` thermodynamic lookup table read by `create_property_functions_from_npz` ([properties.py:161](../../engine/properties.py#L161)) |
| `elevation_file` | `str` | file path | *required* | Path to a `.csv` terrain survey containing `x` [m] and `z` [m] columns read by `load_elevation_profile` ([properties.py:115](../../engine/properties.py#L115)) |

### Consumers & Path Resolution
- **Engine:** `load_elevation_profile` ([properties.py:126](../../engine/properties.py#L126)) and `create_property_functions_from_npz` ([properties.py:171](../../engine/properties.py#L171)) wrap both strings in `pathlib.Path(...)` directly without rebasing to the repository root. Running from outside the repo root with relative paths raises `FileNotFoundError`.
- **Data generation:** `load_simulation_config` ([data_generation/config.py:209-212](../../data_generation/config.py#L209-L212)) strips directory prefixes with `os.path.basename(...)` and resolves `lookup_tables/<pvt_name>` and `data/<elev_name>` under `project_root`.

---

## 2. `PipelineConfig`

Defined at [data_structures.py:44-105](../../engine/data_structures.py#L44-L105).

```python
@dataclass
class PipelineConfig:
    length: float
    diameter: float
    roughness: float
    elevation_change: float
    n_nodes: int
    dz_array: Optional[np.ndarray] = None
```

### Fields

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `length` | `float` | $\text{m}$ | *required* | Total axial pipeline length $L$ (e.g. `450085.0` m for KBA–HRM) |
| `diameter` | `float` | $\text{m}$ | *required* | Internal pipe diameter $D$ (e.g. `1.2192` m = 48 in) |
| `roughness` | `float` | $\text{m}$ | *required* | Absolute internal wall roughness $\varepsilon$ used in Haaland relative roughness $\varepsilon / D$ (e.g. `7.47e-5` m) |
| `elevation_change` | `float` | $\text{m}$ | *required* | Net inlet-to-outlet elevation difference $\Delta z_{\text{total}} = z_{\text{out}} - z_{\text{in}}$ (positive uphill); used only as fallback when `dz_array is None` |
| `n_nodes` | `int` | — | *required* | Number of pressure nodes $N$ in the staggered Method-of-Lines mesh ($N - 1$ momentum segments) |
| `dz_array` | `Optional[np.ndarray]` | $\text{m}$ | `None` | Per-segment elevation change array of shape `(n_nodes - 1,)`. Populated **in place** by `run_pipeline_simulation` ([simulation.py:440](../../engine/simulation.py#L440)) from `load_elevation_profile` |

### Computed `@property` Methods

| Property | Def Line | Return Type | Units | Formula |
|---|---|---|---|---|
| `area` | [L79](../../engine/data_structures.py#L79) | `float` | $\text{m}^2$ | $$A = \frac{\pi D^2}{4}$$ |
| `dx` | [L87](../../engine/data_structures.py#L87) | `float` | $\text{m}$ | $$\Delta x = \begin{cases} \dfrac{L}{N - 1} & N > 1 \\ L & N \le 1 \end{cases}$$ |
| `dz` | [L95](../../engine/data_structures.py#L95) | `np.ndarray` | $\text{m}$ | Returns `self.dz_array` verbatim if `self.dz_array is not None`; otherwise `np.full(n_nodes - 1, elevation_change / (n_nodes - 1) if n_nodes > 1 else elevation_change)` |

### Step-by-Step Behaviour & Invariants
1. Before `load_elevation_profile` runs, `dz_array` is `None`, so `pipeline.dz` synthesizes a constant-slope terrain array of length $N - 1$.
2. During `run_pipeline_simulation` ([simulation.py:439-440](../../engine/simulation.py#L439-L440)), `GUI/threads.py:510-511`, or `data_generation/cli.py:83`, `pipeline_config.dz_array` is overwritten in place with `np.diff(z_nodes)` of shape `(N - 1,)`. Thereafter `pipeline.dz` returns `dz_array` and ignores `elevation_change` completely (hence `runner.py:224` and `cli.py:80` pass `elevation_change=0.0`).
3. **Edge case (`n_nodes == 1`):** `dx` returns `length`, and `dz` (when `dz_array is None`) calls `np.full(0, elevation_change)`, returning an empty `float64` array `array([], dtype=float64)`. For `n_nodes < 1`, `np.full(n_nodes - 1, ...)` raises `ValueError: negative dimensions are not allowed`.
4. **No length check on `dz_array`:** `PipelineConfig` does not validate `len(dz_array) == n_nodes - 1`. Downstream, `create_rhs_function` ([transient_kernels.py:514-517](../../engine/transient_kernels.py#L514-L517)) checks `hasattr(dz, '__len__') and len(dz) == nM`; if a mismatched-length `dz_array` is attached, `float(dz)` raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`.

---

## 3. `FluidConfig`

Defined at [data_structures.py:107-132](../../engine/data_structures.py#L107-L132).

```python
@dataclass
class FluidConfig:
    name: str
    viscosity: Optional[float] = None
    viscosity_func: Optional[Callable] = None
```

### Fields

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `name` | `str` | — | *required* | Fluid identifier string. Checked case-insensitively against NPZ `metadata['fluid_name']` in `create_property_functions_from_npz` ([properties.py:188](../../engine/properties.py#L188)) |
| `viscosity` | `Optional[float]` | $\text{Pa}\cdot\text{s}$ | `None` | Constant dynamic viscosity fallback $\mu$ used by `create_friction_factor_function` ([friction.py:150-158](../../engine/friction.py#L150-L158)) **only** when `viscosity_func is None` |
| `viscosity_func` | `Optional[Callable]` | `(P, T) -> float \| ndarray` [$\text{Pa}\cdot\text{s}$] | `None` | Vectorized viscosity interpolator $\mu(P, T)$. Populated **in place** by `run_pipeline_simulation` ([simulation.py:449](../../engine/simulation.py#L449)) |

### Computed `@property` Methods

| Property | Def Line | Return Type | Units | Formula |
|---|---|---|---|---|
| `molar_mass` | [L125](../../engine/data_structures.py#L125) | `float` | $\text{kg/mol}$ | `CP.PropsSI('M', self.name)` |
| `specific_gas_constant` | [L130](../../engine/data_structures.py#L130) | `float` | $\text{J/(kg}\cdot\text{K)}$ | $$R_{\text{spec}} = \frac{\text{CP.PropsSI('GAS\_CONSTANT', self.name)}}{M}$$ |

### Known Bugs & Edge Cases
- **`molar_mass` and `specific_gas_constant` crash on multicomponent mixture names (verified):** When `name` is a pure CoolProp fluid (e.g. `'Methane'`), `molar_mass` returns `0.0160428` kg/mol and `specific_gas_constant` returns `518.2705` J/(kg·K). However, for the KBA–HRM production config (`fluid_name = "Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct"` in `configs/simulation_config.json:8`), accessing either property raises:
  `ValueError: Neither input to Props1SI [Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct,M] is a valid fluid`.
  Neither property is called anywhere in `engine/`, `GUI/`, or `data_generation/` (verified via repo-wide grep) because real-gas lookups come from the `.npz` grid.
- **Both `viscosity` and `viscosity_func` equal to `None`:** If `create_friction_factor_function` is called directly without first setting `fluid_config.viscosity_func` (as `run_pipeline_simulation` does) and `viscosity=None`, `friction.py:151` crashes immediately on `f"{fluid_config.viscosity:.6e}"` with `TypeError: unsupported format string passed to NoneType.__format__`.

---

## 4. `OperatingConditions`

Defined at [data_structures.py:135-163](../../engine/data_structures.py#L135-L163).

```python
@dataclass
class OperatingConditions:
    mass_flow: float
    p_inlet: float
    p_outlet: float
    T_inlet: float
    T_outlet: float
    hrm_trip_pressure: float = None
```

### Fields

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `mass_flow` | `float` | $\text{kg/s}$ | *required* | Initial guess for steady-state mass flow $\dot{m}$ when `fixed_mass_flow=False`, or exact prescribed flow when `fixed_mass_flow=True`. **Mutated in place** by `solve_steady_state` ([steady_state.py:313](../../engine/steady_state.py#L313)) when `fixed_mass_flow=False` |
| `p_inlet` | `float` | $\text{Pa}$ (abs) | *required* | Steady-state KBA inlet pressure $P_{\text{in}}$ at $t = 0$ |
| `p_outlet` | `float` | $\text{Pa}$ (abs) | *required* | Target steady-state HRM outlet pressure $P_{\text{out}}$ at $t = 0$. **Mutated in place** by `solve_steady_state` ([steady_state.py:240](../../engine/steady_state.py#L240)) when `fixed_mass_flow=True` |
| `T_inlet` | `float` | $\text{K}$ | *required* | Steady-state inlet gas temperature $T_{\text{in}}$ at $t = 0$; also base temperature for schedule BCs |
| `T_outlet` | `float` | $\text{K}$ | *required* | Steady-state outlet gas temperature $T_{\text{out}}$ at $t = 0$; also base temperature for schedule BCs |
| `hrm_trip_pressure` | `Optional[float]` | $\text{Pa}$ (abs) | `None` (typed `float`) | Downstream low-pressure trip threshold (e.g. 40 barg = `4101325.0` Pa). **Never read by `engine/`** — used only by `GUI/threads.py` (`detect_hrm_trips`, [threads.py:343-345](../../GUI/threads.py#L343-L345)) and `engine/plotting.py` |

### In-Place Mutation Contract
Callers rely on `solve_steady_state` mutating `OperatingConditions`:
- `GUI/threads.py:572-581` (`SteadyStateRoughnessThread`) reads `op_cond.mass_flow` after `solve_steady_state` to compute the SCADA flow residual.
- `data_generation/cli.py:156-157` passes `mass_flow=1.0` as a dummy placeholder and reads back `op.mass_flow` as the true equilibrium flow.
- `simulation.py:520` uses the post-BVP `operating_cond.mass_flow` as `base_mass_flow` for multiplier schedules.

---

## 5. `SimulationConfig`

Defined at [data_structures.py:167-195](../../engine/data_structures.py#L167-L195).

```python
@dataclass
class SimulationConfig:
    t_end: float
    rtol: float = 1e-4
    atol: float = 1e-4
    max_step: float = 60.0
    use_lookup_table: bool = True
    use_lru_cache: bool = True
    lookup_table_points: int = 2000
```

### Declared Fields

| Field | Type | Units | Default | Consumed in `engine/`? | Meaning |
|---|---|---|---|---|---|
| `t_end` | `float` | $\text{s}$ | *required* | Yes ([simulation.py:607,609](../../engine/simulation.py#L607)) | Integration horizon $[0, t_{\text{end}}]$ passed to `solve_ivp` |
| `rtol` | `float` | — | `1e-4` | Yes ([simulation.py:144](../../engine/simulation.py#L144)) | Relative local error tolerance for `scipy.integrate.solve_ivp` |
| `atol` | `float` | mixed (`Pa`, `kg/s`) | `1e-4` | Yes ([simulation.py:145](../../engine/simulation.py#L145)) | Scalar absolute tolerance applied uniformly to both pressure ($O(10^6\text{–}10^7)\,\text{Pa}$) and mass-flow ($O(10^1\text{–}10^2)\,\text{kg/s}$) entries of $y$ |
| `max_step` | `float` | $\text{s}$ | `60.0` | Yes ([simulation.py:146](../../engine/simulation.py#L146)) | Upper step-size bound $\Delta t_{\max}$ for `solve_ivp` |
| `use_lookup_table` | `bool` | — | `True` | **No** (legacy) | Unused flag; NPZ lookup tables are always loaded in `run_pipeline_simulation`. Callers (`GUI/threads.py:205`, `runner.py:248`) pass `False` |
| `use_lru_cache` | `bool` | — | `True` | Passed to `use_cache` ([simulation.py:455](../../engine/simulation.py#L455)), **ignored** in `friction.py:107` | Legacy scalar friction-cache toggle superseded by Numba vectorized `compute_haaland_vectorized` |
| `lookup_table_points` | `int` | — | `2000` | **No** (legacy) | Unused grid resolution parameter; actual grid dimensions come from the `.npz` file metadata |

### Undeclared Dynamic Attributes Read via `getattr`
`run_transient_simulation` ([simulation.py:141-155](../../engine/simulation.py#L141-L155)) probes three attributes **not declared** on `SimulationConfig`:

| Dynamic Attribute | Probed At | Fallback | Who Sets It | Effect |
|---|---|---|---|---|
| `method` | [simulation.py:141](../../engine/simulation.py#L141) | `"RK45"` | Nobody in repo | `solve_ivp` integration method; if `"BDF"` or `"Radau"`, triggers sparse Jacobian setup |
| `n_nodes` | [simulation.py:148,154](../../engine/simulation.py#L148) | `(len(y0) + 1) // 2` (at L154) | `runner.py:253` via `setattr` | Used to build `jac_sparsity` (for BDF/Radau) and slice pressure nodes `y[:n_nodes]` in the pressure envelope event |
| `min_pressure_Pa` | [simulation.py:152](../../engine/simulation.py#L152) | `None` | `runner.py:252` via `setattr(..., config.validation.pressure_min_Pa)` | When `> 0`, attaches a terminal `solve_ivp` event halting integration as soon as $\min_i P_i(t) \le P_{\min}$ |

---

## 6. `BoundaryConditions`

Defined at [data_structures.py:199-221](../../engine/data_structures.py#L199-L221). Re-imported by `engine/boundary_conditions.py:18` (so both `engine.data_structures.BoundaryConditions` and `engine.boundary_conditions.BoundaryConditions` resolve to the identical class object).

```python
@dataclass
class BoundaryConditions:
    inlet_flow_func: Callable[[float], float]
    outlet_flow_func: Callable[[float], float]
    Tinlet_func: Callable[[float], float]
    Toutlet_func: Callable[[float], float]
```

### Fields

| Field | Type | Argument | Return Units | Meaning |
|---|---|---|---|---|
| `inlet_flow_func` | `Callable[[float], float]` | $t$ [$\text{s}$] | $\text{kg/s}$ | KBA inlet mass flow rate $\dot{m}_{\text{in}}(t)$ |
| `outlet_flow_func` | `Callable[[float], float]` | $t$ [$\text{s}$] | $\text{kg/s}$ | HRM outlet mass flow rate $\dot{m}_{\text{out}}(t)$ |
| `Tinlet_func` | `Callable[[float], float]` | $t$ [$\text{s}$] | $\text{K}$ | KBA inlet gas temperature $T_{\text{in}}(t)$ |
| `Toutlet_func` | `Callable[[float], float]` | $t$ [$\text{s}$] | $\text{K}$ | HRM outlet gas temperature $T_{\text{out}}(t)$ |

> **Note on drift wrapping:** When `drift_info['enabled']` is `True`, `run_pipeline_simulation` ([simulation.py:548-553](../../engine/simulation.py#L548-L553)) constructs a **new** `BoundaryConditions` instance wrapping `inlet_flow_func` and/or `outlet_flow_func` with the drift offset $\varepsilon$, and returns that wrapped object under `results['boundaries']`.

---

## Mapping `configs/simulation_config.json` → Engine Dataclasses

`configs/simulation_config.json` is never parsed directly by `engine/`. Two distinct translation layers convert it into the six dataclasses:

1. **GUI path:** `PipelineSimulatorGUI.import_configuration` ([GUI/main_window.py:1124](../../GUI/main_window.py#L1124)) loads JSON into Qt spinboxes (converting `Pa → barg`, `K → °C`, `m → mm`, `s → hours`), `get_config_dict` ([GUI/main_window.py:1481](../../GUI/main_window.py#L1481)) converts back to SI in a Python `dict`, and `SimulationThread.run` ([GUI/threads.py:178-213](../../GUI/threads.py#L178-L213)) instantiates `ISG.*Config`.
2. **Data-generation path:** `load_simulation_config` ([data_generation/config.py:206-228](../../data_generation/config.py#L206-L228)) reads `configs/simulation_config.json` into `SimulatorSettings`, and `run_single_scenario` ([data_generation/simulation/runner.py:220-260](../../data_generation/simulation/runner.py#L220-L260)) + `cli.py:75-86,146` instantiate the engine dataclasses.

| `configs/simulation_config.json` Key (Sample Value) | Target Dataclass.Field | GUI Conversion (`main_window.py` → `threads.py`) | Data-Gen Conversion (`config.py` → `runner.py`) |
|---|---|---|---|
| *(computed from `elevation_file` `max(x)`)* | `PipelineConfig.length` | `float(np.max(x_data))` ([main_window.py:1500](../../GUI/main_window.py#L1500)) — **not** saved in exported JSON! | `sim_data.get("length", 450085.0)` ([config.py:226](../../data_generation/config.py#L226)) → defaults to `450085.0` m |
| `"diameter": 1.2192` | `PipelineConfig.diameter` | Direct [m] | `float(sim_data["diameter"])` [m] |
| `"roughness": 7.47e-05` | `PipelineConfig.roughness` | JSON [m] → spinbox `×1000` [mm] → `/1000` [m] ([L1157,1563](../../GUI/main_window.py#L1563)) | `float(sim_data["roughness"])` [m] |
| *(computed from `elevation_file` `z[-1]-z[0]`)* | `PipelineConfig.elevation_change` | `float(z_data[-1] - z_data[0])` ([L1564](../../GUI/main_window.py#L1564)) | Hardcoded `0.0` ([runner.py:224](../../data_generation/simulation/runner.py#L224); overridden by `dz_array`) |
| `"n_nodes": 40` | `PipelineConfig.n_nodes` (+ dynamic `SimulationConfig.n_nodes`) | `int` | `int(sim_data["n_nodes"])` + `setattr(simulation, "n_nodes", ...)` |
| `"pvt_file": "lookup_tables/..."` | `DataFilesConfig.pvt_lookup_file` | Repo-resolved path ([L1210-1225](../../GUI/main_window.py#L1210-L1225)) | `project_root / "lookup_tables" / basename(pvt_file)` ([config.py:209-211](../../data_generation/config.py#L209-L211)) |
| `"elevation_file": "data/BV_x_z.csv"` | `DataFilesConfig.elevation_file` | Repo-resolved path ([L1228-1243](../../GUI/main_window.py#L1228-L1243)) | `project_root / "data" / basename(elevation_file)` ([config.py:210-212](../../data_generation/config.py#L210-L212)) |
| `"fluid_name": "Methane_96.4pct_..."` | `FluidConfig.name` | Overwritten from NPZ metadata when PVT file loads (`viscosity=None`) | `sim_data["fluid_name"]` (`viscosity=None`) |
| `"mass_flow"` *(absent in current JSON; stripped by `cli.py:268`)* | `OperatingConditions.mass_flow` | Spinbox default (`100.0` kg/s) if key absent | Sampled / solved from LHS `(p_inlet, p_outlet, T_inlet, T_outlet)` |
| `"p_inlet": 7106325.0` | `OperatingConditions.p_inlet` | JSON [Pa] ↔ spinbox `(P/1e5) - 1.01325` [barg] | Overridden per scenario from LHS (`envelope.yaml`) |
| `"p_outlet": 6578325.0` | `OperatingConditions.p_outlet` | JSON [Pa] ↔ spinbox `(P/1e5) - 1.01325` [barg] | Overridden per scenario from LHS (`envelope.yaml`) |
| `"T_inlet": 319.15` | `OperatingConditions.T_inlet` | JSON [K] ↔ spinbox `T - 273.15` [°C] | Overridden per scenario from LHS (`envelope.yaml`) |
| `"T_outlet": 291.01` | `OperatingConditions.T_outlet` | JSON [K] ↔ spinbox `T - 273.15` [°C] | Overridden per scenario from LHS (`envelope.yaml`) |
| `"outlet_trip_pressure_barg": 40.0` / `"hrm_trip_pressure_barg"` | `OperatingConditions.hrm_trip_pressure` | **Key mismatch bug:** JSON has `outlet_trip_pressure_barg`, but GUI exports/imports `hrm_trip_pressure_barg` ([L1178,2202](../../GUI/main_window.py#L1178)), then converts `(barg + 1.01325)*1e5` | `envelope.outlet_trip_pressure_barg * 1e5 + 101325.0` ([runner.py:238-239](../../data_generation/simulation/runner.py#L238-L239)) |
| `"t_end": 324000.0` | `SimulationConfig.t_end` | `end_datetime - start_datetime` in seconds | `sim_data.get("t_end", 324000.0)` → `scenario.simulation_end` |
| `"rtol": 1e-05`, `"atol": 1e-05` | `SimulationConfig.rtol`, `.atol` | Direct `float` | `float(sim_data["rtol"])`, `float(sim_data["atol"])` |
| `"max_step": 14.0` | `SimulationConfig.max_step` | Direct `float` [s] | `float(sim_data["max_step"])` [s] |
| `"use_lru_cache": true` | `SimulationConfig.use_lru_cache` | Checkbox `bool` (`use_lookup_table=False`, `lookup_table_points=2000`) | Hardcoded `False` in `runner.py:249` |
| `"bc_mode"`, `"inlet_*"`, `"outlet_*"` | `BoundaryConditions` | Built in `SimulationThread.run` (`'absolute'` / `'multiplier'` / `'auto'`) | Built by `build_boundary_conditions(scenario, config)` ([runner.py:148](../../data_generation/simulation/runner.py#L148)) |

---

## Caller Matrix Across Repository

| Symbol | `engine/` Callers | `GUI/` Callers | `data_generation/` Callers |
|---|---|---|---|
| `DataFilesConfig` | `properties.py:116,162`, `simulation.py:381` | `threads.py:210,501` | `cli.py:82`, `runner.py:256` |
| `PipelineConfig` | `properties.py:117`, `friction.py:104`, `steady_state.py:111`, `transient_kernels.py:396,448`, `simulation.py:190,377`, `plotting.py` (12 plot fns) | `threads.py:178,488` | `cli.py:75`, `runner.py:220` |
| `FluidConfig` | `properties.py:163`, `friction.py:105`, `steady_state.py:112`, `transient_kernels.py:449`, `simulation.py:191,378` | `threads.py:186,496` | `cli.py:84`, `runner.py:229` |
| `OperatingConditions` | `steady_state.py:113`, `simulation.py:379` | `threads.py:191,561,632` | `cli.py:146`, `runner.py:232` |
| `SimulationConfig` | `simulation.py:44,116,380` | `threads.py:200` | `runner.py:243` (as `ISG.SimulationConfig`) |
| `BoundaryConditions` | `boundary_conditions.py:213,303`, `transient_kernels.py:450`, `simulation.py:193,277,386,548` | `threads.py:307` | `scenario.py:116`, `runner.py:149,198` |

---

## Worked Construction Example (Verified)

Executed with `./venv/bin/python`:

```python
import numpy as np
import engine as ISG

data_files = ISG.DataFilesConfig(
    pvt_lookup_file="lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz",
    elevation_file="data/BV_x_z.csv",
)
pipeline = ISG.PipelineConfig(
    length=450085.0, diameter=1.2192, roughness=7.47e-5,
    elevation_change=120.0, n_nodes=40,
)
print(round(pipeline.area, 6), round(pipeline.dx, 3), pipeline.dz.shape)
# -> 1.167454 11540.641 (39,)

pure_fluid = ISG.FluidConfig(name="Methane")
print(pure_fluid.molar_mass, round(pure_fluid.specific_gas_constant, 4))
# -> 0.0160428 518.2705

operating = ISG.OperatingConditions(
    mass_flow=113.3, p_inlet=7106325.0, p_outlet=6578325.0,
    T_inlet=319.15, T_outlet=291.01, hrm_trip_pressure=4101325.0,
)
sim_cfg = ISG.SimulationConfig(t_end=3600.0, rtol=1e-5, atol=1e-5, max_step=14.0)
bc = ISG.BoundaryConditions(
    inlet_flow_func=lambda t: 113.3,
    outlet_flow_func=lambda t: 113.3,
    Tinlet_func=lambda t: 319.15,
    Toutlet_func=lambda t: 291.01,
)
```

---

## Cross-Links
- Package re-exports: [package_init.md](package_init.md)
- Main orchestrator consuming all six dataclasses: [simulation.md](simulation.md)
- Steady-state solver mutating `OperatingConditions`: [steady_state.md](steady_state.md)
- Boundary schedule builders returning `BoundaryConditions`: [boundary_conditions.md](boundary_conditions.md)

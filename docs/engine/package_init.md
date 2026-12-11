---
id: REF-ENGINE-PACKAGE-INIT
title: "engine/__init__.py — Package Facade, Star Re-Exports & Import Side Effects"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Engine Package Init"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/__init__.py"
---

# `engine/__init__.py` — Package Facade, Star Re-Exports & Import Side Effects

Source: [\_\_init\_\_.py](../../engine/__init__.py) (30 lines).

`engine/__init__.py` flattens the core submodules of `engine/` into a single top-level namespace via eleven wildcard (`from ... import *`) statements ([L18-L30](../../engine/__init__.py#L18-L30)). Consumers such as the synthetic data generator (`data_generation/simulation/runner.py:15`), benchmarks, and test modules rely on this facade via the idiom:

```python
import engine as pt
```

---

## Import Order & Re-Export Map

`engine/__init__.py` executes the following star-imports in exact top-to-bottom order (later star-imports overwrite any identically named symbol from earlier lines; `__all__` is **not** defined):

| Line | Statement | Primary Public Symbols Contributed to `engine.*` |
|---|---|---|
| [L18](../../engine/__init__.py#L18) | `from engine.properties import *` | `bilinear_interp_2d_uniform`, `temperature_profile`, `load_elevation_profile`, `create_property_functions_from_npz` |
| [L19](../../engine/__init__.py#L19) | `from engine.friction import *` | `haaland_friction_factor`, `compute_haaland_vectorized`, `create_friction_factor_function` |
| [L20](../../engine/__init__.py#L20) | `from engine.steady_state import *` | `compute_pressure_profile_marching`, `solve_steady_state` |
| [L21](../../engine/__init__.py#L21) | `from engine.transient_kernels import *` | `compute_mass_conservation_derivatives`, `compute_momentum_derivatives`, `compute_line_pack_kernel`, `create_capacitance_function`, `create_rhs_function` |
| [L22](../../engine/__init__.py#L22) | `from engine.simulation import *` | `build_staggered_jacobian_sparsity`, `run_transient_simulation`, `compute_line_pack`, `compute_mass_conservation_error`, `run_pipeline_simulation` |
| [L23](../../engine/__init__.py#L23) | `from engine.plotting import *` | `add_logo_watermark`, `generate_all_plots`, and 15 `plot_*` functions (see [plotting.md](plotting.md)) |
| [L24](../../engine/__init__.py#L24) | `from engine.summary import *` | `print_summary_statistics` |
| [L26](../../engine/__init__.py#L26) | `from engine.PVT_lookup_multicomponent import *` | `LookupTableConfig`, `MultiComponentGasPropertyTableGenerator`, `build_heos_mix_string`, `compute_props_heos` |
| [L27](../../engine/__init__.py#L27) | `from engine.geo_kc_calibration import *` | `fit_calibrated_model`, `run_geo_calibration` (+ transitive `encode_logo_to_base64`, `r_squared`, `rmse`, `load_density_interpolator`, `compute_density`) |
| [L29](../../engine/__init__.py#L29) | `from engine.data_structures import *` | `DataFilesConfig`, `PipelineConfig`, `FluidConfig`, `OperatingConditions`, `SimulationConfig`, `BoundaryConditions` |
| [L30](../../engine/__init__.py#L30) | `from engine.boundary_conditions import *` | `create_step_boundary_condition`, `create_temperature_boundary_condition`, `create_constant_boundary_condition`, `create_constant_temperature_boundary_condition`, `create_shutoff_boundary_condition`, `create_boundary_conditions_from_schedule` |

In total, `dir(PipeTwin-450)` exposes **113 non-underscore attributes** (verified with `./venv/bin/python`), including third-party modules/helpers (`np`, `pd`, `plt`, `sns`, `go`, `CP`, `njit`, `prange`, `solve_ivp`, `minimize_scalar`, `interp1d`, `RegularGridInterpolator`, `Pool`, `joblib`, etc.) that leak through because none of the submodules define `__all__`.

---

## Submodules Excluded or Only Partially Exposed

Three files inside `engine/` are **not** listed in `engine/__init__.py`:

| Submodule | Direct Re-Export? | What Actually Appears on `engine.*` | How Callers Must Import It |
|---|---|---|---|
| `engine/PVT_lookup.py` | **No** (despite docstring [L12](../../engine/__init__.py#L12) mentioning `PVT_lookup.py`!) | **Nothing** — neither `PVT_lookup` module nor pure-fluid `GasPropertyTableGenerator` is in `PipeTwin-450`. Notably, both `PVT_lookup.py:41` and `PVT_lookup_multicomponent.py:148` define a `class LookupTableConfig` with different signatures; `pt.LookupTableConfig` is strictly the **multicomponent** one | `import engine.PVT_lookup as PVT_lookup` |
| `engine/pvt_helpers.py` | **No** | `load_density_interpolator` and `compute_density` leak transitively via `geo_kc_calibration.py:34` | `from engine.pvt_helpers import load_density_interpolator, compute_density` |
| `engine/utils.py` | **No** | `encode_logo_to_base64`, `r_squared`, `rmse` leak transitively via `geo_kc_calibration.py:33` and `simulation.py:38`; **`normalize_composition` and `NumpyEncoder` are NOT on `PipeTwin-450`** (`hasattr(PipeTwin-450, 'NumpyEncoder') == False`, verified) | `from engine.utils import normalize_composition, NumpyEncoder` |

---

## Import-Time Side Effects (Critical for Headless / Worker Processes)

Importing *any* submodule of `engine` (e.g. `from engine.utils import rmse` or `from engine.data_structures import PipelineConfig`) executes `engine/__init__.py` first, triggering **every** module-level side effect across the entire package:

1. **Disk I/O — Pickled PCHIP model load ([properties.py:32-33](../../engine/properties.py#L32-L33)):**
   Immediately calls `joblib.load("<repo_root>/data/temperature_shape_model.pkl")`. If `data/temperature_shape_model.pkl` is moved, deleted, or unreadable, **no part of `engine` can be imported** (`FileNotFoundError` at import time).
2. **Global Matplotlib / Seaborn rcParams mutation ([plotting.py:39-49](../../engine/plotting.py#L39-L49)):**
   Executes `sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#1a1a1a", "figure.facecolor": "#121212", ...})` globally at import time, altering Matplotlib styling for the entire Python process even in headless CLI runs (`data_generation/cli.py`).
3. **Heavy native library initialization:**
   Loads `CoolProp`, `numba` (LLVM runtime), `scipy.integrate`, `scipy.interpolate`, `scipy.optimize`, `matplotlib.pyplot`, `seaborn`, `plotly`, `pandas`, and `joblib` into memory. Cold-importing `engine` takes ~1–3 seconds per worker process (which is why `data_generation/simulation/parallel.py` reuses worker pools rather than spawning fresh interpreters per scenario).
4. **Numba `@njit(cache=True)` bytecode check:**
   Seven `@njit(cache=True)` functions across `properties.py`, `friction.py`, `steady_state.py`, and `transient_kernels.py` are registered on import and load or compile `.nbc`/`.nbi` cache files in `engine/__pycache__/`. If kernel signatures change and stale cache files remain, clear `engine/__pycache__/`.

---

## Caller Patterns Across the Codebase

| Subsystem | Import Pattern | Symbols Used via `pt.*` |
|---|---|---|
| `data_generation/simulation/runner.py` ([L15](../../data_generation/simulation/runner.py#L15)) | `import engine as pt` + `from engine.boundary_conditions import BoundaryConditions` | All five `*Config` / `OperatingConditions` dataclasses (disambiguating `pt.SimulationConfig` from `data_generation.config.SimulationConfig`) and `pt.run_pipeline_simulation` |
| `data_generation/cli.py` ([L34-37](../../data_generation/cli.py#L34-L37)) | Submodule imports (`from engine.data_structures import ...`, `from engine.simulation import ...`, `from engine.friction import ...`, `from engine.steady_state import ...`) | Note: `cli.py:35` imports `load_elevation_profile` and `create_property_functions_from_npz` from `engine.simulation` (where they were star-imported from `properties.py`) |
| `benchmarks/` & `scripts/run_engine_benchmarks.py` | `import engine as pt` + explicit submodule imports | `run_pipeline_simulation`, `solve_steady_state`, `run_geo_calibration`, `TwoScaleThermalParams`, `create_property_functions_from_npz` |
| `tests/test_boundary_logic.py` ([L3](../../tests/test_boundary_logic.py#L3)) | `from engine import create_step_boundary_condition, create_temperature_boundary_condition` | Boundary ramp constructors |

---

## Verification Snippet

```python
import engine as pt

assert pt.run_pipeline_simulation.__module__ == "engine.simulation"
assert pt.LookupTableConfig.__module__ == "engine.PVT_lookup_multicomponent"
assert hasattr(PipeTwin-450, "rmse") and not hasattr(PipeTwin-450, "NumpyEncoder")
assert not hasattr(PipeTwin-450, "GasPropertyTableGenerator")  # PVT_lookup.py is not star-imported
```

---

## Complete Re-Exported Symbol Table (Verified via `dir(engine)`)

Running `[k for k in dir(PipeTwin-450) if not k.startswith('_')]` returns **113 symbols**. Grouping them distinguishes intentional engine API symbols from leaked submodule/third-party symbols:

| Category | Count | Symbols on `engine.*` (`pt.*`) |
|---|---|---|
| Core simulation & steady state | 7 | `run_pipeline_simulation`, `run_transient_simulation`, `build_staggered_jacobian_sparsity`, `compute_line_pack`, `compute_mass_conservation_error`, `solve_steady_state`, `compute_pressure_profile_marching` |
| Transient JIT kernels & closures | 5 | `compute_mass_conservation_derivatives`, `compute_momentum_derivatives`, `compute_line_pack_kernel`, `create_capacitance_function`, `create_rhs_function` |
| Properties, friction & BCs | 13 | `bilinear_interp_2d_uniform`, `temperature_profile`, `load_elevation_profile`, `create_property_functions_from_npz`, `haaland_friction_factor`, `compute_haaland_vectorized`, `create_friction_factor_function`, `create_step_boundary_condition`, `create_temperature_boundary_condition`, `create_constant_boundary_condition`, `create_constant_temperature_boundary_condition`, `create_shutoff_boundary_condition`, `create_boundary_conditions_from_schedule` |
| Dataclasses (`data_structures.py`) | 6 | `DataFilesConfig`, `PipelineConfig`, `FluidConfig`, `OperatingConditions`, `SimulationConfig`, `BoundaryConditions` |
| Multicomponent PVT & calibration | 8 | `LookupTableConfig` *(from `PVT_lookup_multicomponent`)*, `MultiComponentGasPropertyTableGenerator`, `build_heos_mix_string`, `compute_props_heos`, `fit_calibrated_model`, `run_geo_calibration`, `load_density_interpolator`, `compute_density` |
| Plotting & summary | 20 | `print_summary_statistics`, `add_logo_watermark`, `generate_all_plots`, `plot_boundary_flows`, `plot_boundary_flows_and_temps`, `plot_boundary_temps`, `plot_density_profiles`, `plot_elevation_profile`, `plot_line_pack`, `plot_mass_conservation`, `plot_mass_flow_heatmap`, `plot_mass_flow_profiles`, `plot_pressure_heatmap`, `plot_pressure_profiles`, `plot_pressure_time_series`, `plot_pressure_time_series_interactive`, `plot_pressure_time_series_interactive_mouse`, `plot_pressure_time_series_interactive_simple`, `plot_temperature_profile`, `plot_viscosity_profiles` |
| Transitive `engine.utils` leaks | 3 | `encode_logo_to_base64`, `r_squared`, `rmse` *(missing: `normalize_composition`, `NumpyEncoder`)* |
| Submodule objects & third-party leaks | 51 | Submodules (`properties`, `friction`, `steady_state`, `transient_kernels`, `simulation`, `plotting`, `summary`, `PVT_lookup_multicomponent`, `geo_kc_calibration`, `data_structures`, `boundary_conditions`, `pvt_helpers`, `utils`) plus `np`, `pd`, `plt`, `sns`, `go`, `CP`, `AbstractState`, `njit`, `prange`, `solve_ivp`, `minimize_scalar`, `interp1d`, `RegularGridInterpolator`, `Pool`, `cpu_count`, `joblib`, `json`, `os`, `time`, `base64`, `Path`, `datetime`, `timedelta`, `dataclass`, `partial`, `Tuple`, `Callable`, `Dict`, `Any`, `List`, `Optional`, `OffsetImage`, `AnnotationBbox`, `mcolors`, `mdates`, `mpimg`, `make_subplots`, `plot` |

---

## Cross-Links
- Module overview & architecture diagram: [README.md](README.md)
- Dataclasses: [data_structures.md](data_structures.md)
- Utilities not star-exported: [utils.md](utils.md)
- Summary printer: [summary.md](summary.md)

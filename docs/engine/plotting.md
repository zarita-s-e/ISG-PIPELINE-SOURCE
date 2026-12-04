# Simulation Visualization Engine (`engine/plotting.py`)

Verified against source code (`engine/plotting.py`, 1,623 lines) and headless `./venv/bin/python` (`MPLBACKEND=Agg`) on 2026-11-30.

---

## 1. Overview, Import Side Effects & Callers

[engine/plotting.py](../../engine/plotting.py) renders static and interactive Matplotlib/Seaborn diagnostic charts from the dictionary returned by `engine.simulation.run_pipeline_simulation` (see [simulation.md](simulation.md)).

### Global Theme Side Effect (`plotting.py:39-49`)
Because `engine/__init__.py:23` executes `from engine.plotting import *`, **importing `engine` immediately mutates global Matplotlib/Seaborn `rcParams`** across the entire Python process:

```python
sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": "#1a1a1a",
    "figure.facecolor": "#121212",
    "grid.color": "#333333",
    "axes.labelcolor": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "text.color": "white",
    "axes.edgecolor": "#555555",
    "font.family": "monospace"
})
```

### Figure Lifecycle Convention
- Individual `plot_*` functions create new `matplotlib.figure.Figure` instances (`plt.subplots` / `plt.figure`), style them, attach the optional watermark via `add_logo_watermark(fig)`, call `plt.tight_layout()` (except `plot_pressure_time_series_interactive_simple`, which reserves bottom margin via `plt.subplots_adjust(bottom=0.18)`), **return `None`**, and **do not call `plt.show()`** or `fig.savefig(...)`.
- Only `generate_all_plots(results)` (`:1597-1623`) calls `plt.show()` at `:1622`.
- **Callers**:
  - `GUI/main_window.py:1837, 2146`: calls `ISG.generate_all_plots(self.results)`.
  - `GUI/main_window.py:2068-2125`: dispatches individual `ISG.plot_*` calls from the GUI Plot Selector dialog, followed by `plt.show()`. For interactive pressure time series, the GUI exclusively calls `ISG.plot_pressure_time_series_interactive_simple` (`:2077`).

---

## 2. Input Data Contract (`results: dict` & `pipeline_config: PipelineConfig`)

### 2.1 `results` Dictionary Schema Consumed
| Key | Type & Shape | Internal SI Units | Plotted Display Units | Consumed By |
|---|---|---|---|---|
| `'times'` | `np.ndarray (nt,)` | s | hours (`t / 3600`) or `datetime` | Every plot except `plot_elevation_profile` |
| `'pressures'` | `np.ndarray (N, nt)` | Pa (abs) | barg | `plot_pressure_*`, `plot_density_profiles`, `plot_viscosity_profiles` |
| `'mass_flows'` | `np.ndarray (N-1, nt)` | $\text{kg/s}$ | $\text{kg/h}$ | `plot_mass_flow_*`, `plot_boundary_flows` |
| `'boundaries'` | `BoundaryConditions` | $\text{kg/s}$, K | $\text{kg/h}$, ${}^\circ\text{C}$ | `plot_temperature_profile`, `plot_density_profiles`, `plot_viscosity_profiles`, `plot_boundary_*` |
| `'functions'` | `{'rho': Callable[[P, T], float]}` | $\text{kg/m}^3$ | $\text{kg/m}^3$ | `plot_density_profiles` (`:1135`) |
| `'line_pack'` | `np.ndarray (nt,)` | kg | tonnes (`pack / 1000`) | `plot_line_pack` (`:1387`) |
| `'conservation'` | `dict` (`'pack_rate'`, `'net_flow'`, `'error'`, `'relative_error'`) | $\text{kg/s}$, $\text{kg/s}$, $\text{kg/s}$, $\%$ | same | `plot_mass_conservation` (`:1411-1420`) |
| `'config'` | `{'pipeline': PipelineConfig, 'fluid': FluidConfig, 'operating': OperatingConditions}` | SI | mixed | `generate_all_plots`, `plot_viscosity_profiles`, `plot_pressure_time_series*` |
| `'trip_events'` *(opt.)* | `List[Dict[str, Any]]` (`[{'time': float, ...}]`) | s | hours or `datetime` | `plot_pressure_time_series*`, `plot_pressure_heatmap` (uses `trip_events[0]` only) |
| `'simulation_start_datetime'` *(opt.)* | `datetime \| str \| None` | wall clock | `%Y-%m-%d %H:%M` | All time-axis & snapshot plots except `plot_temperature_profile`, `plot_density_profiles`, `plot_viscosity_profiles` |

### 2.2 Display Unit Conversion Equations
Applied uniformly across all plotting routines:

$$
P_{\text{barg}} = \frac{P_{\text{Pa}}}{10^5} - 1.01325, \qquad
P_{\text{trip, barg}} = \frac{P_{\text{trip, Pa}} - 101325}{10^5}
$$

$$
\dot{m}_{\text{kg/h}} = 3600\,\dot{m}_{\text{kg/s}}, \qquad
T_{{}^\circ\text{C}} = T_{\text{K}} - 273.15, \qquad
\mu_{\mu\text{Pa}\cdot\text{s}} = 10^6\,\mu_{\text{Pa}\cdot\text{s}}, \qquad
M_{\text{tonnes}} = \frac{M_{\text{kg}}}{1000}
$$

Spatial coordinates for $N = \texttt{pipeline\_config.n\_nodes}$ pressure/temperature nodes and $n_M = N - 1$ staggered momentum segments (`dx = L / (N - 1)`):

$$
x_{\text{node}, i} = \frac{i\,\Delta x}{1000}\ \text{[km]} \quad (i = 0, \dots, N-1), \qquad
x_{\text{seg}, k} = \frac{(k + 0.5)\,\Delta x}{1000}\ \text{[km]} \quad (k = 0, \dots, N-2)
$$

---

## 3. Private Helpers & Watermark Utilities

### 3.1 `_logo_path() -> str` (`plotting.py:55-60`)
Resolves `os.path.join(os.path.dirname(__file__), "assets/In-Salah-Gas.png")` (falling back to `os.getcwd()` if `__file__` is undefined). **Note**: resolves to `<repo>/engine/assets/In-Salah-Gas.png`, which does not exist on disk (`assets/In-Salah-Gas.png` lives at repo root; see Bug #1).

### 3.2 `add_logo_watermark(fig, size_coeff=0.4, alpha=0.2) -> None` (`plotting.py:62-124`)
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `fig` | `matplotlib.figure.Figure` | — | *(required)* | Target figure to watermark at `(0.5, 0.5)` in `'figure fraction'` coordinates. |
| `size_coeff` | `float` | fraction | `0.4` | Target logo width as fraction of `min(fig_width_in, fig_height_in)`. |
| `alpha` | `float` | $[0, 1]$ | `0.2` | Opacity multiplier applied to the RGBA alpha channel. |

- **Nested helpers**:
  - `compute_zoom_for_fig(f) -> float` (`:84-90`): computes `OffsetImage` zoom factor `(size_coeff * min(w_in, h_in) * dpi) / img_width_px`.
  - `_on_resize(event) -> None` (`:108-115`): Matplotlib `'resize_event'` callback updating `fig._logo_offset_image.set_zoom(...)` and calling `fig.canvas.draw_idle()`.
- **Idempotency**: Removes any prior `fig._logo_ab` artist and disconnects `fig._logo_resize_cid` before attaching new ones (`:92-93, 117-120`). Returns silently if `_logo_path()` does not exist (`:64-65`).

### 3.3 Datetime Formatting Helpers (`plotting.py:166-226`)
- `_convert_times_to_datetime(times_seconds, start_datetime=None) -> np.ndarray` (`:166-175`):
  | Parameter | Type | Units | Default | Meaning |
  |---|---|---|---|---|
  | `times_seconds` | `Sequence[float] \| np.ndarray` | s | *(required)* | Elapsed seconds from simulation start. |
  | `start_datetime` | `datetime \| str \| None` | — | `None` | Reference timestamp; ISO strings (`'YYYY-MM-DD HH:MM:SS'` or `'...T...'`) are parsed via `datetime.fromisoformat(s.replace(' ', 'T'))`; `None` falls back to `datetime.now()`. |
  Returns an `object` `np.ndarray` of `datetime` instances `start_datetime + timedelta(seconds=float(t))`.
- `_configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10) -> None` (`:177-201`):
  Places `max(2, min(total_ticks, len(times_dt)))` evenly spaced Matplotlib date-number ticks (`mdates.date2num`). First and last ticks format as `'%Y-%m-%d %H:%M'`; interior ticks format as `'%H:%M'`. Rotates x-tick labels $45^\circ$.
- `_configure_datetime_index_axis(ax, times_dt, axis='y', total_ticks=10) -> None` (`:203-226`):
  Integer-index counterpart (`np.linspace(0, len(times_dt) - 1, total_ticks)`) formatting endpoints as `'%Y-%m-%d\n%H:%M'` and interior ticks as `'%H:%M'`. *(Defined at `:203`, though `plot_mass_flow_heatmap` and `plot_pressure_heatmap` currently construct `y_labels` inline instead of calling this helper.)*

---

## 4. Spatial Profile Plotters

All five spatial profile functions create a `(10, 6)` figure, sample the `"mako"` palette across snapshots, plot spatial distance $x \in [0, L/1000]$ [km] on the horizontal axis, and attach a legend + watermark.

### 4.1 `plot_pressure_profiles(results: dict, pipeline_config: PipelineConfig, snapshot_times: list = None) -> None` (`:126-164`)
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `results` | `dict` | SI | *(required)* | Must contain `'times'`, `'pressures'`; optional `'simulation_start_datetime'`. |
| `pipeline_config` | `PipelineConfig` | SI | *(required)* | Provides `n_nodes` and `length`. |
| `snapshot_times` | `Optional[Sequence[float]]` | s | `None` | Target snapshot times; when `None`, uses `np.linspace(0, t_end, 10)`. |

- **Algorithm**: For each `tt` in `snapshot_times`, selects nearest saved index `idx = np.argmin(np.abs(times - tt))` (`:151`) and plots nodal `psol[:, idx]/1e5 - 1.01325` [barg] vs `np.linspace(0, L/1000, N)` [km]. Legend labels show `'%Y-%m-%d %H:%M'` if `simulation_start_datetime` is set, else `f'{times[idx]/3600:.1f} hr'`. *(Lines `135-141` compute `inlet/midpoint/outlet_pressures_barg` twice as unused local variables.)*

### 4.2 `plot_mass_flow_profiles(results: dict, pipeline_config: PipelineConfig, snapshot_times: list = None) -> None` (`:1041-1081`)
Same `snapshot_times` selection as `plot_pressure_profiles`, plotting staggered segment flows `msol[:, idx] * 3600` [kg/h] against segment midpoints `x_segments_km = (np.arange(nM) + 0.5) * dx / 1000.0` (`nM = n_nodes - 1`). Title: `'Mass Flow Rate Evolution'`.

### 4.3 `plot_temperature_profile(results: dict, pipeline_config: PipelineConfig) -> None` (`:1083-1116`)
Evaluates `t_plot = np.linspace(0, times[-1], 10)` directly against continuous boundary functions `T_in = boundaries.Tinlet_func(t)`, `T_out = boundaries.Toutlet_func(t)` and reconstructs `T_profile = temperature_profile(x_nodes_m, 0, L, T_in, T_out)` (`properties.py:106`), plotting `T_profile - 273.15` [${}^\circ\text{C}$]. Does **not** accept `snapshot_times` and always formats legend labels in hours (`f'{t/3600:.1f} hr'`). Title: `'Temperature Profile Along Pipeline'`.

### 4.4 `plot_density_profiles(results: dict, pipeline_config: PipelineConfig, snapshot_times: list = None) -> None` (`:1118-1164`)
At each nearest stored snapshot `idx` (`t_current = times[idx]`), reconstructs nodal `T_nodes = temperature_profile(x_nodes, 0, L, Tinlet_func(t_current), Toutlet_func(t_current))` and evaluates `rho_profile = np.array([rho_func(psol[i, idx], T_nodes[i]) for i in range(N)])` [$\text{kg/m}^3$] via `results['functions']['rho']`. Always labels legend in hours. Title: `'Density Profile Evolution'`.

### 4.5 `plot_viscosity_profiles(results: dict, pipeline_config: PipelineConfig, snapshot_times: list = None) -> None` (`:1166-1216`)
Identical loop to `plot_density_profiles`, querying `viscosity_func = results['config']['fluid'].viscosity_func` at `(psol[i, idx], T_nodes[i])` and scaling by `1e6` to plot dynamic viscosity in $\mu\text{Pa}\cdot\text{s}$. Title: `'Viscosity Profile Evolution'`.

### 4.6 `plot_elevation_profile(results: dict, pipeline_config: PipelineConfig) -> None` (`:1566-1595`)
 *(Note: `results` is accepted for uniform call signature in `GUI/main_window.py` but is unused inside the body.)* Reconstructs relative cumulative elevation `z_cumulative = np.zeros(N); z_cumulative[1:] = np.cumsum(pipeline_config.dz)` [m] over `x_km = np.linspace(0, L/1000.0, N)` on a `(12, 6)` figure with brown `fill_between` (`#8B4513`, `alpha=0.3`) and cyan line (`#00baff`). Since `z_cumulative[0] == 0.0`, plotted elevation is **relative to KBA inlet** (e.g., $0 \to +289\ \text{m}$ for `data/BV_x_z.csv` where absolute elevation is $462 \to 751\ \text{m}$). Title: `'Pipeline Elevation Profile'`.

---

## 5. Time-Series, Interactive Marker & Boundary Plotters

### 5.1 `plot_pressure_time_series(results: dict, pipeline_config: PipelineConfig) -> None` (`:228-302`)
Plots three nodal pressure traces in barg on a `(10, 5)` figure:
- **Inlet** (`psol[0, :]`, `'deepskyblue'`), **Mid-point** (`psol[N // 2, :]`, `'green'`), **Outlet** (`psol[-1, :]`, `'#FF9800'`).
- **HRM Trip Overlay** (`:260-298`): When `results.get('trip_events')` is non-empty:
  1. If `results['config']['operating'].hrm_trip_pressure` exists, draws a horizontal red dashed threshold line at `(hrm_trip_pressure - 101325) / 1e5` barg.
  2. Extracts `event = trip_events[0]`, locates `event_time_idx = np.argmin(np.abs(times - event['time']))`, draws a coral vertical line (`#ff6f61`) at `event['time']`, and annotates `'TRIP EVENT'` with an arrow pointing to `(x_pos, outlet_pressures_barg[event_time_idx])`.
- Title: `'Transient Pressure Response'`.

### 5.2 Interactive Pressure Time-Series Variants (`:304-1039`)
Three evolutionary variants exist with identical signature `(results: dict, pipeline_config: PipelineConfig) -> None`:

| Function & Lines | Nested Handler Class | Interaction Mechanism | Status / Production Use |
|---|---|---|---|
| `plot_pressure_time_series_interactive` (`:304-557`) | `InteractiveTimeMarkers` (`:374-503`) + `ensure_focus` (`:533-544`) | Keyboard `'A'` toggles `add_mode`, left-click adds vertical orange marker, `'X'` removes last (`on_key_press`, `:485-503`); monkey-patches `fig.canvas.keyPressEvent` for PyQt6 (`qt_key_press_event`, `:457-484`). | **Legacy / Broken on datetime axes** (see Bugs #2 & #3). Unused by GUI. |
| `plot_pressure_time_series_interactive_mouse` (`:559-752`) | `MouseInteractiveTimeMarkers` (`:629-736`) + `test_event` (`:649-650`) | Left-click (`button == 1`) adds orange marker; right-click (`button == 3`) removes last marker; connects/disconnects transient `motion_notify_event` `test_event` (`:649-656`) and prints verbose mouse debug logs. | **Legacy / Broken on datetime axes** (see Bugs #2 & #3). Unused by GUI. |
| `plot_pressure_time_series_interactive_simple` (`:754-1039`) | `WidgetTimeMarkers` (`:861-1014`) | Two `matplotlib.widgets.Button` controls (`'ADD MARKER'` at `[0.24, 0.035, 0.16, 0.06]`, `'REMOVE LAST'` at `[0.6, 0.035, 0.16, 0.06]`) on a `(12, 8)` figure. | **Active GUI choice** (`GUI/main_window.py:2077`). |

#### Detailed `WidgetTimeMarkers` Mechanics (`:861-1026`)
- **`__init__(self, figure, axis, format_func, x_axis_values, series_info)`** (`:862-897`): stores `x_axis_values` as `float64` (`mdates.date2num(times_dt)` when `use_datetime=True`, else `times / 3600.0`), connects `'button_press_event'` to `on_click`, builds `Button` widgets (`create_buttons`, `:899-916`), and updates the two-line title (`update_title`, `:918-925`).
- **Two-step marker placement**:
  1. `on_click(event)` (`:927-932`): records `self.last_click_x = event.xdata` when clicking inside `self.ax`.
  2. `add_marker_at_click(event)` (`:934-941`) -> `add_marker(x_pos)` (`:943-991`): draws a solid gold vertical line (`#ffd166`) + dashed outline (`#f7b733`), formats time (`'%H:%M:%S'` for datetime via `mdates.num2date`, or `'HH:MM:SS'` elapsed for hours), finds nearest sample index `idx = int(np.argmin(np.abs(self.x_axis_values - float(x_pos))))` (`_get_index_for_x`, `:1010-1014`), and plots circular markers + boxed value annotations `f"{label}: {y_val:.2f} barg"` for Inlet, Mid-point, and Outlet.
  3. `remove_last_marker(event)` (`:993-1008`): pops the last dict from `self.markers` and removes `'vline'`, `'outline'`, `'time_label'`, `'points'`, and `'value_labels'`.
- **GC protection**: Stored on `fig._widget_time_markers_handler = interactive_handler` (`:1026`) so Python does not garbage-collect the `Button` widgets when the function returns.

### 5.3 Boundary & Inventory Time-Series Plotters
- `plot_boundary_flows(results: dict) -> None` (`:1218-1267`): `(12, 6)` figure comparing **prescribed** boundary functions sampled on 500 uniform points (`inlet_flow_func(t) * 3600` in dashed `#00baff`, `outlet_flow_func(t) * 3600` in dashed `#ff5c5c`) against **model end-segment** trajectories (`msol[0, :] * 3600` and `msol[-1, :] * 3600`, solid `alpha=0.7`). Title: `'Boundary Mass Flow Rates'`. *(Note: when `drift_info` is active in `simulation.py:548`, `results['boundaries']` already holds the drift-corrected functions.)*
- `plot_boundary_temps(results: dict) -> None` (`:1269-1310`): `(12, 6)` figure plotting 500 samples of `Tinlet_func(t) - 273.15` (`#00baff` dashed) and `Toutlet_func(t) - 273.15` (`#ff5c5c` dashed) in ${}^\circ\text{C}$. Title: `'Boundary Temperatures'`.
- `plot_boundary_flows_and_temps(results: dict) -> None` (`:1312-1317`): backward-compatibility wrapper calling `plot_boundary_flows(results)` then `plot_boundary_temps(results)`.
- `plot_line_pack(results: dict) -> None` (`:1385-1407`): `(10, 5)` figure plotting `results['line_pack'] / 1000` [tonnes] in gold (`#ffcc00`). Title: `'Total Pipeline Inventory (Line Pack)'`.

---

## 6. Hovmöller Spatiotemporal Heatmaps & Conservation Diagnostics

### 6.1 `plot_mass_flow_heatmap(results: dict, pipeline_config: PipelineConfig) -> None` (`:1319-1383`)
- Transposes `msol` to `[time, space]` (`Z_plot = msol.T`, shape `(nt, N-1)`), downsampling via integer `np.linspace` slicing to at most `n_times_max = 500` rows and `n_nodes_max = 200` columns (`:1332-1348`).
- Renders `sns.heatmap(Z_plot * 3600, cmap='mako', cbar_kws={'label': 'Mass Flow Rate (kg/h)'}, ...)` on a `(12, 8)` figure with 10 x-ticks (distance in km) and 10 y-ticks (`'%Y-%m-%d\n%H:%M'` or hours). Title: `'Mass Flow Rate Evolution (Heatmap)'`.

### 6.2 `plot_pressure_heatmap(results: dict, pipeline_config: PipelineConfig) -> None` (`:1482-1564`)
- Converts nodal pressures to barg and transposes: `Z_plot = (psol / 1e5 - 1.01325).T` (shape `(nt, N)`), downsampling to $\le 500 \times 200$.
- Renders `sns.heatmap(Z_plot, cmap='mako', cbar_kws={'label': 'Pressure (barg)'}, ...)` on a `(12, 8)` figure.
- If `results.get('trip_events')` is non-empty, draws a horizontal red line across the heatmap at row `time_idx = np.argmin(np.abs(t_plot - trip_events[0]['time']))` labeled `'!!! TRIP'` at the right edge (`:1549-1561`). Title: `'Pressure Evolution (Heatmap)'`.

### 6.3 `plot_mass_conservation(results: dict) -> None` (`:1409-1480`)
Defensive 3-panel shared-x `(12, 10)` diagnostic figure (`plt.subplots(3, 1, figsize=(12, 10), sharex=True)`):
- Returns early with a console warning if `results.get('times')` is `None` or empty (`:1413-1415`).
- Reads `'pack_rate'`, `'net_flow'`, `'error'`, `'relative_error'` from `results.get('conservation', {})`, defaulting missing keys to zeros (with a printed warning, `:1423-1425`) and coercing shape mismatches via nested helper `ensure_len(a)` (`np.resize(a, times.shape)`, `:1429-1433`).
- **Panel 0** (`'Mass Conservation Components'`): `d(Line Pack)/dt` vs dashed `ṁ_in - ṁ_out` [kg/s].
- **Panel 1** (`'Mass Conservation Error'`): signed `error` [kg/s] in red with black dotted zero line.
- **Panel 2** (`'Relative Mass Conservation Error'`): `relative_error` [%] in purple (`log` scale is **not** used; linear `%`).

### 6.4 `generate_all_plots(results: dict) -> None` (`:1597-1623`)
Extracts `pipeline_config = results['config']['pipeline']`, invokes all **13** standard non-interactive plotters in sequence (`plot_pressure_profiles`, `plot_pressure_time_series`, `plot_pressure_heatmap`, `plot_mass_flow_profiles`, `plot_temperature_profile`, `plot_density_profiles`, `plot_viscosity_profiles`, `plot_boundary_flows`, `plot_boundary_temps`, `plot_mass_flow_heatmap`, `plot_line_pack`, `plot_elevation_profile`, `plot_mass_conservation`), and calls `plt.show()` (`:1622`).

---

## 7. Worked Headless Runnable Example

Verified with `MPLBACKEND=Agg ./venv/bin/python` from the repository root (creates all 13 standard figures without opening GUI windows):

```python
import os
os.environ["MPLBACKEND"] = "Agg"

from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from engine.data_structures import (
    PipelineConfig, FluidConfig, OperatingConditions, BoundaryConditions
)
from engine.plotting import (
    plot_pressure_profiles, plot_pressure_time_series, plot_pressure_heatmap,
    plot_mass_flow_profiles, plot_temperature_profile, plot_density_profiles,
    plot_viscosity_profiles, plot_boundary_flows, plot_boundary_temps,
    plot_mass_flow_heatmap, plot_line_pack, plot_elevation_profile,
    plot_mass_conservation,
)

pipe = PipelineConfig(length=450_000.0, diameter=1.2192, roughness=7.47e-5,
                      elevation_change=289.0, n_nodes=40)
times = np.linspace(0.0, 36_000.0, 11)
psol = np.linspace(71.06325e5, 65.78325e5, pipe.n_nodes)[:, None] - 5e3 * (times / 36_000.0)[None, :]
msol = np.full((pipe.n_nodes - 1, len(times)), 114.0)

results = {
    "times": times,
    "pressures": psol,
    "mass_flows": msol,
    "boundaries": BoundaryConditions(lambda t: 114.0, lambda t: 114.0,
                                     lambda t: 319.15, lambda t: 291.01),
    "functions": {"rho": lambda P, T: float(P / (500.0 * T))},
    "line_pack": np.linspace(26.3e6, 26.25e6, len(times)),
    "conservation": {
        "pack_rate": np.full_like(times, -1.39),
        "net_flow": np.full_like(times, -1.39),
        "error": np.zeros_like(times),
        "relative_error": np.zeros_like(times),
    },
    "simulation_start_datetime": datetime(2026, 2, 6, 0, 0),
    "trip_events": [{"time": 18_000.0}],
    "config": {
        "pipeline": pipe,
        "fluid": FluidConfig(name="Methane", viscosity_func=lambda P, T: 1.27e-5),
        "operating": OperatingConditions(
            mass_flow=114.0, p_inlet=71e5, p_outlet=65e5,
            T_inlet=319.15, T_outlet=291.01, hrm_trip_pressure=4_101_325.0,
        ),
    },
}

for fn in (plot_pressure_profiles, plot_pressure_time_series, plot_pressure_heatmap,
           plot_mass_flow_profiles, plot_temperature_profile, plot_density_profiles,
           plot_viscosity_profiles, plot_mass_flow_heatmap, plot_elevation_profile):
    fn(results, pipe)
for fn in (plot_boundary_flows, plot_boundary_temps, plot_line_pack, plot_mass_conservation):
    fn(results)

print("Generated figures:", len(plt.get_fignums()))  # -> Generated figures: 13
plt.close("all")
```

---

## 8. Edge Cases, Gotchas & Known Bugs

1. **Broken logo watermark path (`_logo_path`, `:55-60`)**:
   `os.path.join(os.path.dirname(__file__), "assets/In-Salah-Gas.png")` resolves to `<repo>/engine/assets/In-Salah-Gas.png`, whereas the asset directory is `<repo>/assets/In-Salah-Gas.png`. `os.path.exists(path)` at `:64` is always `False`, so `add_logo_watermark` is a silent no-op across every plot.
2. **`AttributeError` & garbage-collected callbacks in the two legacy interactive functions (`:326, 506, 581, 739`)**:
   - In `plot_pressure_time_series_interactive` (`:324-326`) and `plot_pressure_time_series_interactive_mouse` (`:579-581`), when `simulation_start_datetime` is set, `format_time_label(x_pos)` calls `x_pos.strftime(...)`. However, Matplotlib mouse `event.xdata` on a date axis is a `float64` (`mdates.date2num`), raising `AttributeError: 'numpy.float64' object has no attribute 'strftime'`.
   - Neither function attaches `interactive_handler` to `fig`, so `interactive_handler` is garbage-collected as soon as the function returns, severing weakref callbacks in `fig.canvas.callbacks`. **Always use `plot_pressure_time_series_interactive_simple` (`:754`)**, which fixes both issues (`num2date` check at `:790-797` and `fig._widget_time_markers_handler` pin at `:1026`).
3. **String `simulation_start_datetime` breaks `timedelta` addition in snapshot/trip plots**:
   `_convert_times_to_datetime` (`:171-173`) parses `str` ISO timestamps, **but** `plot_pressure_profiles` (`:153`), `plot_mass_flow_profiles` (`:1069`), and all four trip-event blocks (`:280, 358, 613, 845`) compute `start_dt + timedelta(...)` directly, raising `TypeError: can only concatenate str (not "datetime.timedelta") to str` if `results['simulation_start_datetime']` is passed as a `str` instead of a `datetime.datetime` object.
4. **Heatmap tick decoupling (`:1354-1378, 1519-1543`)**:
   `sns.heatmap(..., xticklabels=..., yticklabels=...)` receives a 10-element `yticklabels` array (for a matrix with up to 500 rows) and then `ax.set_xticks(x_ticks)` / `ax.set_yticks(y_ticks)` overwrites tick positions after `sns.heatmap` draws. Also, if `times` is non-uniformly spaced (adaptive RK45 steps without uniform `t_eval`), `sns.heatmap` treats row indices uniformly while labeling ticks with linear `np.linspace(t_plot[0], t_plot[-1], 10)`, distorting the vertical time scale.
5. **Nearest-neighbour snapshot & marker lookup (no temporal interpolation)**:
   Snapshot profiles (`np.argmin(np.abs(times - tt))`), `WidgetTimeMarkers._get_index_for_x` (`:1013`), and heatmap trip lines (`:1554`) snap to the closest saved sample in `results['times']`. If `results['times']` has fewer than 10 steps, `snapshot_times` produces duplicate overlapping curves with identical timestamps.
6. **Per-node Python loops in `plot_density_profiles` (`:1154`) & `plot_viscosity_profiles` (`:1203`)**:
   Both evaluate `[func(psol[i, idx], T_nodes[i]) for i in range(N)]` scalar-by-scalar instead of passing vector arrays `(psol[:, idx], T_nodes)`. Also, `plot_temperature_profile`, `plot_density_profiles`, and `plot_viscosity_profiles` ignore `simulation_start_datetime` and always label snapshots in `hr`.
7. **Mid-point node index for even `n_nodes`**:
   `psol[N // 2, :]` (`:244, 319, 574, 768`) plots node index `20` when `n_nodes = 40` ($x = 20/39\,L = 51.28\%\,L$, not $50\%\,L$).
8. **Unused imports at module top (`:25-28`)**:
   `from engine.boundary_conditions import *` and `from .simulation import compute_line_pack, compute_mass_conservation_error` are imported at module load time (creating a circular-import constraint requiring `simulation.py` to define those functions before `plotting.py` is imported) even though neither `compute_line_pack` nor `compute_mass_conservation_error` is called inside `plotting.py`.

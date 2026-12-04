# `engine/summary.py` — Console Statistical Summary Formatter

Source: [summary.py](../../engine/summary.py) (102 lines).

`engine/summary.py` formats the dictionary returned by [`run_pipeline_simulation`](simulation.md) into a human-readable engineering report printed to `stdout`, converting internal SI quantities (`Pa` absolute, `K`, `kg/s`, `kg`, `m`) into standard pipeline operations units (`barg`, `°C`, `kg/h`, `tonnes`, `km`, `mm`).

---

## Public API

### `print_summary_statistics`

Defined at [summary.py:24-102](../../engine/summary.py#L24-L102). Re-exported at package level via `from engine.summary import *` in `engine/__init__.py:24` (`ISG.print_summary_statistics`).

```python
def print_summary_statistics(results: dict) -> None
```

### Parameter Table

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `results` | `dict` | SI payload | *required* | Dictionary produced by `engine.simulation.run_pipeline_simulation` ([simulation.py:647-668](../../engine/simulation.py#L647-L668)), optionally augmented with `'simulation_start_datetime'` |

- **Returns:** `None` (writes formatted report to `sys.stdout` via `print`).

---

## Required & Optional Keys in `results`

`print_summary_statistics` indexes directly into `results` (raising `KeyError` if any required key is missing):

| Key Path | Expected Type / Shape | Internal Units | Line Read | Printed Section & Display Units |
|---|---|---|---|---|
| `results['pressures']` | `np.ndarray`, shape `(N, T)` | $\text{Pa}$ (abs) | [L45, L83](../../engine/summary.py#L45) | `Transient Results → Pressure Range` $[\text{barg}]$ (`1` decimal) |
| `results['mass_flows']` | `np.ndarray`, shape `(N-1, T)` | $\text{kg/s}$ | [L46, L84](../../engine/summary.py#L46) | `Transient Results → Mass Flow Range` $[\text{kg/h}]$ (`1` decimal) |
| `results['line_pack']` | `np.ndarray`, shape `(T,)` | $\text{kg}$ | [L47, L88-90](../../engine/summary.py#L47) | `Line Pack Analysis → Initial / Final / Change` $[\text{tonnes}]$ (`1` decimal) |
| `results['conservation']` | `dict` (from `compute_mass_conservation_error`) | $\text{kg/s}$, $\%$ | [L48, L94-97](../../engine/summary.py#L48) | `Mass Conservation Statistics`: `mean_abs_error`, `max_abs_error`, `rms_error` $[\text{kg/s}]$, `norm_mean_abs_error` $[\%]$ (`4` decimals) |
| `results['config']['pipeline']` | `PipelineConfig` | $\text{m}$, — | [L51, L63-64](../../engine/summary.py#L51) | `Configuration`: `length/1000` $[\text{km}]$, `diameter*1000` $[\text{mm}]$, `n_nodes` |
| `results['config']['fluid']` | `FluidConfig` | — | [L52, L65](../../engine/summary.py#L52) | `Configuration → Fluid`: `fluid_config.name` |
| `results['config']['operating']` | `OperatingConditions` | $\text{Pa}$, $\text{K}$, $\text{kg/s}$ | [L53, L75-79](../../engine/summary.py#L53) | `Steady State (t=0)`: inlet/outlet pressures $[\text{barg}]$, temps $[{}^\circ\text{C}]$, mass flow $[\text{kg/h}]$ (`2` decimals) |
| `results['execution_time']` | `float` | $\text{s}$ | [L101](../../engine/summary.py#L101) | `Performance → Execution time` $[\text{s}]$ (`2` decimals) |
| `results['n_steps']` | `int` | — | [L102](../../engine/summary.py#L102) | `Performance → Time steps` |
| `results.get('simulation_start_datetime')` | `Optional[datetime.datetime]` | wall clock | [L60, L67-71](../../engine/summary.py#L60) | *Optional.* When truthy, also reads `results['times']` $[\text{s}]$ and prints `Simulation Period` (`YYYY-MM-DD HH:MM:SS` start to end) and `Duration` $[\text{hours}]$ |
| `results['times']` | `np.ndarray`, shape `(T,)` | $\text{s}$ | [L68-71](../../engine/summary.py#L68-L71) | Read **only** when `simulation_start_datetime` is present and truthy |

---

## Step-by-Step Formatting & Unit Conversion Equations

1. **Header & Configuration ([L55-71](../../engine/summary.py#L55-L71)):**
   - Prints an 80-column `=` banner and converts geometry:
     $$L_{\text{km}} = \frac{L}{1000}, \qquad D_{\text{mm}} = 1000\,D$$
   - If `start_dt = results.get('simulation_start_datetime')` is provided, computes wall-clock end time and duration from the final adaptive solver timestamp `times[-1]`:
     $$t_{\text{end,wall}} = t_{\text{start,wall}} + \text{timedelta}(\text{seconds}=\text{float}(t_{-1})), \qquad \Delta t_{\text{hr}} = \frac{t_{-1}}{3600}$$
2. **Steady State ($t = 0$) ([L74-79](../../engine/summary.py#L74-L79)):**
   - Converts `OperatingConditions` from SI to gauge pressure, Celsius, and hourly mass flow using standard atmospheric pressure $P_{\text{atm}} = 1.01325\,\text{bar}$:
     $$P_{\text{barg}} = \frac{P_{\text{Pa}}}{10^5} - 1.01325, \qquad T_{{}^\circ\text{C}} = T_{\text{K}} - 273.15, \qquad \dot{m}_{\text{kg/h}} = 3600\,\dot{m}_{\text{kg/s}}$$
3. **Transient Extrema ([L82-84](../../engine/summary.py#L82-L84)):**
   - Evaluates global spatio-temporal extrema across **all** nodes/segments and **all** solver steps:
     $$P_{\min,\max} = \frac{\min,\max_{i,k} P_{i,k}}{10^5} - 1.01325\;[\text{barg}], \qquad \dot{m}_{\min,\max} = 3600 \cdot \min,\max_{j,k} m_{j,k}\;[\text{kg/h}]$$
4. **Line Pack Analysis ([L87-90](../../engine/summary.py#L87-L90)):**
   - Converts mass inventory from $\text{kg}$ to metric tonnes ($\text{t} = 10^3\,\text{kg}$):
     $$M_0 = \frac{\text{pack}[0]}{1000}, \qquad M_{\text{final}} = \frac{\text{pack}[-1]}{1000}, \qquad \Delta M = \frac{\text{pack}[-1] - \text{pack}[0]}{1000}$$
5. **Mass Conservation & Performance ([L93-102](../../engine/summary.py#L93-L102)):**
   - Prints `mean_abs_error`, `max_abs_error`, `rms_error` $[\text{kg/s}]$, `norm_mean_abs_error` $[\%]$, wall-clock `execution_time` $[\text{s}]$, and `n_steps`.

---

## Who Calls `print_summary_statistics`? (Important Gotcha)

**Nobody in the current repository calls `print_summary_statistics`!**
- Repo-wide grep across `engine/`, `GUI/`, `GUI.py`, `data_generation/`, and `tests/` shows **zero callers** outside its own definition (`engine/summary.py:24`) and the star re-export in `engine/__init__.py:24`.
- **Why:** `GUI/main_window.py` implements its own duplicate method `PipelineSimulatorGUI.display_results_summary(self, results)` ([GUI/main_window.py:1791-1823](../../GUI/main_window.py#L1791-L1823)) that formats a slightly different summary directly into the Qt `self.output_text` console widget (omitting `Steady State (t=0)`, `rms_error`, and `norm_mean_abs_error`, while adding percentage linepack change and average step size).
- `print_summary_statistics` remains part of the public `engine` API for standalone Python scripts and notebooks driving `run_pipeline_simulation` without PyQt6.

---

## Edge Cases & Known Gotchas

1. **`simulation_start_datetime` is not populated by `run_pipeline_simulation`:** `engine/simulation.py:647-668` never sets `'simulation_start_datetime'` in the returned `results` dict; only `GUI/threads.py:339-340` injects it (`results['simulation_start_datetime'] = self.config['simulation_start_datetime']`). Furthermore, if a caller copies an ISO string from `configs/simulation_config.json` (`"2026-02-06T00:00:00"`) instead of a `datetime.datetime` object, `start_dt + timedelta(...)` ([L69](../../engine/summary.py#L69)) raises `TypeError: can only concatenate str (not "datetime.timedelta") to str`.
2. **Post-mutation `OperatingConditions` displayed:** Because `solve_steady_state` mutates `operating_cond.mass_flow` (when `fixed_mass_flow=False`) or `operating_cond.p_outlet` (when `fixed_mass_flow=True`) in place, the `Steady State (t=0)` section prints the **solved** equilibrium value, not the user's initial guess — and if `drift_info` or an absolute BC override changed flow at $t=0$, `operating_cond.mass_flow` will not reflect that drift/override.
3. **Fallback behavior of `norm_mean_abs_error`:** In `compute_mass_conservation_error` ([simulation.py:358-361](../../engine/simulation.py#L358-L361)), when `mean(|net_flow|) < 1e-6` kg/s (e.g. balanced steady hold), `norm_mean_abs_error` falls back to the **unnormalized absolute error in $\text{kg/s}$**, yet `summary.py:97` still appends a literal `%` suffix (`f"  Norm. mean abs error: {conservation['norm_mean_abs_error']:.4f}%"`).
4. **Unused wildcard imports:** Lines [16-19](../../engine/summary.py#L16-L19) import `typing.*`, `engine.data_structures.*`, and `engine.boundary_conditions.*`, none of which are referenced in the body.

---

## Worked Example (Verified)

Executed with `./venv/bin/python`:

```python
from datetime import datetime
import numpy as np
import engine as ISG

results = {
    "times": np.array([0.0, 3600.0]),
    "pressures": np.array([[71.06325e5, 70.5e5], [65.78325e5, 65.0e5]]),
    "mass_flows": np.array([[113.3, 110.0]]),
    "line_pack": np.array([25_000_000.0, 24_800_000.0]),
    "conservation": {
        "mean_abs_error": 0.012,
        "max_abs_error": 0.045,
        "rms_error": 0.018,
        "norm_mean_abs_error": 0.0106,
    },
    "execution_time": 0.42,
    "n_steps": 15,
    "simulation_start_datetime": datetime(2026, 2, 6, 0, 0, 0),
    "config": {
        "pipeline": ISG.PipelineConfig(450085.0, 1.2192, 7.47e-5, 120.0, 40),
        "fluid": ISG.FluidConfig("Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct"),
        "operating": ISG.OperatingConditions(113.3, 7106325.0, 6578325.0, 319.15, 291.01),
    },
}
ISG.print_summary_statistics(results)
```

Output:
```text
================================================================================
SIMULATION RESULTS SUMMARY
================================================================================

Configuration:
  Pipeline: 450.1 km, 1219 mm
  Nodes: 40
  Fluid: Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct
  Simulation Period: 2026-02-06 00:00:00 to 2026-02-06 01:00:00
  Duration: 1.00 hours

Steady State (t=0):
  Inlet Pressure: 70.05 barg
  Outlet Pressure: 64.77 barg
  Inlet Temperature: 46.00 °C
  Outlet Temperature: 17.86 °C
  Mass Flow: 407880.00 kg/h

Transient Results:
  Pressure Range: 64.0 - 70.0 barg
  Mass Flow Range: 396000.0 - 407880.0 kg/h

Line Pack Analysis:
  Initial: 25000.0 tonnes
  Final: 24800.0 tonnes
  Change: -200.0 tonnes

Mass Conservation Statistics:
  Mean absolute error: 0.0120 kg/s
  Max absolute error: 0.0450 kg/s
  RMS error: 0.0180 kg/s
  Norm. mean abs error: 0.0106%

Performance:
  Execution time: 0.42 seconds
  Time steps: 15
```

---

## Cross-Links
- Producer of the `results` dictionary: [simulation.md](simulation.md)
- Configuration dataclasses under `results['config']`: [data_structures.md](data_structures.md)
- GUI counterpart (`display_results_summary`): [../gui_and_tests/main_window.md](../gui_and_tests/main_window.md)

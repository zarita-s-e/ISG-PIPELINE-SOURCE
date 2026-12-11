---
id: REF-ML-SHOWCASE
title: "Event Family Showcase Generator (data_generation/analysis/showcase.py)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/fdi
aliases:
  - "Event Family Showcase"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/analysis/showcase.py"
---

# Event Family Showcase Generator (`data_generation/analysis/showcase.py`)

Standalone convenience utility that synthesizes a 1-scenario visual gallery across all **8** transient event families (`data_generation/event_showcase/<family>/`), invoking Phase 1 generation (`data_generation generate`) followed immediately by static plotting (`data_generation.analysis.generate_report`) for rapid subject-matter-expert inspection.

- **Source file**: [`data_generation/analysis/showcase.py`](../../data_generation/analysis/showcase.py) (87 lines)
- **Subprocess targets**: [`data_generation/cli.py`](../data_generation/cli.md) (`generate`), [`data_generation/analysis/generate_report.py`](generate_report.md)
- **Config consumed**: [`data_generation/configs/simulation.yaml`](../../data_generation/configs/simulation.yaml) → [`configs/simulation_config.json`](../../configs/simulation_config.json)

---

## 1. CLI Usage & Entry Point

Run from the repository root with the virtual environment activated on `PATH`:

```bash
source venv/bin/activate
python -m data_generation.analysis.showcase
```

*(Accepts no command-line flags or environment overrides; all paths and parameters are hardcoded in `main()`.)*

> [!WARNING]
> **Destructive startup (`showcase.py:35-36`)**: Immediately upon starting, `main()` executes `shutil.rmtree(Path("data_generation/event_showcase"))` if that directory exists, permanently deleting any previously generated showcase artifacts before running the first simulation.

---

## 2. Module Constants & Functions

### `FAMILIES` (`showcase.py:15-24`)

Ordered `List[str]` of all 8 event families iterated by `main()`:

| Index | Family Identifier | Physical Regime Summary |
|---|---|---|
| `0` | `"inlet_shutdown"` | Complete or near-complete Inlet flow cutoff |
| `1` | `"inlet_reduction"` | Partial step/ramp turndown in inlet supply |
| `2` | `"inlet_recovery"` | Ramp-up restoration of inlet flow |
| `3` | `"outlet_withdrawal_change"` | Step/ramp demand shift at Outlet |
| `4` | `"combined_disturbance"` | Simultaneous or staggered inlet + outlet transient |
| `5` | `"maintenance_intervention"` | Controlled turndown, hold, and recovery sequence |
| `6` | `"no_event_control"` | Unperturbed baseline control run |
| `7` | `"fsm_continuous"` | Continuous multi-regime Markov finite-state schedule |

---

### `main()` (`showcase.py:27`)

```python
def main() -> None
```

- **Parameters**: None.
- **Returns**: `None`.
- **Step-by-Step Algorithm (`showcase.py:32-84`)**:
  1. Sets `base_out = Path("data_generation/event_showcase")` (`:32`).
  2. If `base_out.exists()`, recursively deletes it via `shutil.rmtree(base_out)` (`:35-36`).
  3. Loops sequentially over each `family` in `FAMILIES` (`:38-83`):
     - Creates `out_dir = base_out / family` via `mkdir(parents=True, exist_ok=True)` (`:43-44`).
     - **Step 3a — Scenario Synthesis (`:47-66`)**: runs `subprocess.run(cmd_gen, check=True)` where:
       ```python
       cmd_gen = [
           "python", "-m", "data_generation", "generate",
           "--config", "data_generation/configs/simulation.yaml",
           "--output", str(out_dir),
           "--n-scenarios", "1",
           "--scenario-family", family,
       ]
       ```
       If `cmd_gen` exits non-zero (`subprocess.CalledProcessError`), logs `"Failed to generate for {family}: {e}"` and `continue`s to the next family (`:64-66`), skipping report generation.
     - **Step 3b — Static Plotting (`:69-81`)**: runs `subprocess.run(cmd_rep, check=True)` where:
       ```python
       cmd_rep = [
           "python", "-m", "data_generation.analysis.generate_report",
           "--dir", str(out_dir),
       ]
       ```
       If `cmd_rep` exits non-zero, logs `"Failed to plot for {family}: {e}"` and `continue`s (`:79-81`).

---

## 3. Inputs & Outputs on Disk

### Inputs Consumed Indirectly

- `data_generation/configs/simulation.yaml` (and its YAML `includes`: `envelope.yaml`, `history.yaml`, `events.yaml`, `validation.yaml`)
- `configs/simulation_config.json` (shared physics configuration referenced via `simulation_config_path`)
- `lookup_tables/*.npz` and `data/elevation_profile.csv` / `data/temperature_shape_model.pkl` (loaded by `engine/` during steady-state + transient execution)

### Output Directory Tree (`data_generation/event_showcase/`)

For each `family` whose single sampled scenario is **ACCEPTED** by physics validation:

```
data_generation/event_showcase/<family>/
├── manifest.parquet                  # 1-row ledger (S000000)
├── metadata/
│   └── generation_config.json        # Archived YAML + simulator JSON
├── trajectories/
│   └── S000000.parquet               # Raw solver time series
├── report.txt                        # Text summary from generate_report.py
├── plot_pressures.png                # Inlet & Outlet pressure traces (bar)
├── plot_flows.png                    # Inlet & Outlet flow traces (kg/s)
├── plot_temperatures.png             # Inlet & Outlet temperature traces (°C)
├── plot_linepack.png                 # Pipeline inventory trace (tonnes)
├── hist_initial_pressures.png        # 1-sample t=0 pressure histogram
├── hist_initial_flows.png            # 1-sample t=0 flow histogram
└── hist_global_pressures.png         # Downsampled pressure density plot
```

> [!NOTE]
> Current state in repository workspace: `data_generation/event_showcase/` contains partial prior runs (`inlet_shutdown/` and `fsm_continuous/`), reflecting an earlier interrupted execution.

---

## 4. Known Bugs, Edge Cases & Gotchas

1. **Hardcodes `"python"` instead of `sys.executable` (`showcase.py:48, 70`)**:
   Running `./venv/bin/python -m data_generation.analysis.showcase` **without** activating `./venv/bin` onto `PATH` spawns bare `"python"` in child subprocesses. On Linux systems where `python` is either missing (`FileNotFoundError`, unhandled!) or resolves to system Python lacking `numba`/`CoolProp`/`seaborn`, every family fails unless `source venv/bin/activate` is run first.
2. **Uncaught `FileNotFoundError` if `"python"` binary is absent (`showcase.py:62-66, 77-81`)**:
   The `try/except` blocks catch only `subprocess.CalledProcessError`, not `OSError` / `FileNotFoundError` raised when `"python"` is not installed on `PATH`.
3. **Silent no-plot completion when the single scenario is `REJECTED` (`showcase.py:56-83`)**:
   `--n-scenarios 1` simulates one LHS candidate (`S000000` with default `--seed 42`). If the transient solver trips or fails post-run validation, `data_generation generate` writes the Parquet under `rejected/trajectories/S000000.parquet` and exits with code `0`. Next, `generate_report` excludes `"rejected" in f.parts`, prints `"No trajectory files found"`, and also exits with code `0` — leaving `out_dir` with no plots and printing `"Completed showcase for <family>"`.
4. **Identical master seed (`42`) across all 8 families (`showcase.py:47-60`)**:
   Because `--seed` is omitted from `cmd_gen`, `cli.py` defaults to `--seed 42` (`cli.py:400`) for every family, meaning all 8 showcase scenarios start from the exact same first viable 7D Latin Hypercube operating point (`S000000`).
5. **Sensitive to shared `configs/simulation_config.json` state**:
   Because `simulation.yaml` loads pipeline geometry, solver tolerances, and `t_end` from `configs/simulation_config.json`, modifying `configs/simulation_config.json` with unusual settings beforehand (for example via `scenario_configurator.py` or manual edits) alters or breaks showcase generation.

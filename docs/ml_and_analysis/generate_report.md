---
id: REF-ML-GENERATE-REPORT
title: "Static Dataset Report & Plot Generator (data_generation/analysis/generate_report.py)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/benchmark
aliases:
  - "Dataset Report Generator"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/analysis/generate_report.py"
---

# Static Dataset Report & Plot Generator (`data_generation/analysis/generate_report.py`)

Batch visualization and reporting tool that recursively scans a generated dataset directory, compiles summary statistics (and optional DuckDB sliding-window aggregations) into `report.txt`, and renders **7** high-resolution (`300 DPI`) dark-theme Matplotlib/Seaborn diagnostic PNGs.

- **Source file**: [`data_generation/analysis/generate_report.py`](../../data_generation/analysis/generate_report.py) (568 lines)
- **Called by**: CLI (`python -m data_generation.analysis.generate_report --dir <dir>`), [`showcase.py`](showcase.md) (`showcase.py:69-78`)
- **Related modules**: [`dashboard.md`](dashboard.md), [`qa_analysis.md`](qa_analysis.md), [`showcase.md`](showcase.md)

---

## 1. CLI Usage & Entry Points

```bash
./venv/bin/python -m data_generation.analysis.generate_report --dir <dataset_dir>
```

### CLI Arguments (`__main__`, `generate_report.py:562-568`)

| Flag | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `--dir` | `str` | **Yes** | — | Root directory scanned recursively via `rglob("*.parquet")`; also the destination where `report.txt` and all PNGs are written |

> [!CAUTION]
> **Do not point `--dir` at a raw directory that already contains an `ml_ready/` subdirectory!** `base_dir.rglob("*.parquet")` (`generate_report.py:44`) descends into `ml_ready/`, picks up `ml_manifest.parquet` as if it were a trajectory (only exact `"manifest.parquet"` is excluded at `:49`), and crashes at `generate_report.py:283` with `KeyError: 'time_s'`. Even without `ml_manifest.parquet`, symlinked trajectories under `ml_ready/<split>/trajectories/` double-count every accepted scenario. Always point `--dir` at a directory containing only raw `trajectories/` (before `prepare-ml`) or copy/isolate `trajectories/` + `manifest.parquet` first.

---

## 2. Public & Nested Functions

### `setup_style()` (`generate_report.py:18`)

```python
def setup_style() -> None
```

- **Parameters**: None.
- **Returns**: `None` (mutates global Matplotlib/Seaborn rcParams via `sns.set_theme`, `:20-33`).
- **Theme Constants** (`generate_report.py:21-32`):

| rcParam Key | Value | Purpose |
|---|---|---|
| `style` | `"darkgrid"` | Seaborn base grid preset |
| `axes.facecolor` | `"#1a1a1a"` | Plot interior dark gray |
| `figure.facecolor` | `"#121212"` | Outer canvas near-black (passed explicitly to `savefig`) |
| `grid.color` | `"#333333"` | Subtle gridlines |
| `axes.labelcolor`, `xtick.color`, `ytick.color`, `text.color` | `"white"` | High-contrast white typography |
| `axes.edgecolor` | `"#555555"` | Subplot frame border |
| `font.family` | `"monospace"` | Monospaced labels and titles |

---

### `generate_report(output_dir: str)` (`generate_report.py:36`)

```python
def generate_report(output_dir: str) -> None
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `output_dir` | `str` | — | *(required)* | Target dataset folder to scan and write outputs into |

- **Returns**: `None` (returns early at `:58` if no trajectory files are found, or at `:156` if every file fails `pd.read_parquet`).

### `format_plot(ax, title, ylabel)` (nested helper, `generate_report.py:268`)

```python
def format_plot(ax, title, ylabel) -> None
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `ax` | `matplotlib.axes.Axes` | *(required)* | Target subplot axes |
| `title` | `str` | *(required)* | Bold white title (`pad=15`) |
| `ylabel` | `str` | *(required)* | Bold white y-axis label; also sets x-axis label to `"Time (hours)"` |

---

## 3. Step-by-Step Algorithm

1. **Recursive Parquet Discovery (`generate_report.py:41-59`)**:
   - Lists `parquet_files = list(base_dir.rglob("*.parquet"))`.
   - Filters `trajectory_files` (`:46-52`) by keeping files where:
     - `f.name != "manifest.parquet"`
     - `not f.name.endswith("_windows.parquet")`
     - `"rejected" not in f.parts`
   - Prints `"No trajectory files found in ..."` and returns early if `trajectory_files` is empty.
2. **Theme Initialization (`:62`)**: calls `setup_style()`.
3. **Manifest Summary (`:67-140`)**:
   - Appends static dataset description and 3-point validation boilerplate (`:80-110`).
   - If `<base_dir>/manifest.parquet` exists (`:112-138`), reads it with `pd.read_parquet` and appends:
     - `--- MANIFEST SUMMARY ---`: total rows and `status.value_counts()`.
     - `--- SCENARIO FAMILIES ---`: `scenario_family.value_counts()`.
     - `--- DATA SPLITS ---`: `split.value_counts()` if `"split"` column exists, else `"(split column not present in manifest)"`.
4. **Trajectory Concatenation & Global Statistics (`:144-180`)**:
   - Reads every `f` in `trajectory_files` into memory (`all_data`), injecting `df["scenario_id"] = f.stem` (`:149`), and concatenates into `merged_df` (`:158`).
   - Appends `Min`, `Max`, and `Mean` across `merged_df` for converted variables (`:163-180`):

| Label in `report.txt` | Source Column | Divisor (`scale`) | Reported Unit |
|---|---|---|---|
| `INLET Pressure` | `inlet_pressure_Pa` | `1e5` | `bar` (absolute) |
| `OUTLET Pressure` | `outlet_pressure_Pa` | `1e5` | `bar` (absolute) |
| `INLET Flow` | `inlet_flow_kg_s` | `1.0` | `kg/s` |
| `OUTLET Flow` | `outlet_flow_kg_s` | `1.0` | `kg/s` |
| `Linepack` *(if present)* | `linepack_kg` | `1000.0` | `tonnes` |

5. **Optional DuckDB Window Aggregation (`:184-250`)**:
   - Collects `window_files = [f for f in parquet_files if f.name.endswith("_windows.parquet")]`.
   - If non-empty, lazily imports `duckdb` (`:191`) and runs two SQL queries per window file (`:203, 214`):
     ```sql
     SELECT window_id, MAX(window_class) as w_class, COUNT(*) as pts
     FROM '<f>' GROUP BY window_id;

     SELECT partition, COUNT(*) as cnt
     FROM '<f>' GROUP BY partition;
     ```
   - Accumulates `total_windows`, `total_window_datapoints`, average rows per window, `w_classes` breakdown (`steady_state`, `mild_transient`, `heavy_transient`), and `partitions` row shares. If `duckdb` is not installed, catches `ImportError` at `:248-249` and writes `Error processing windows statistics: No module named 'duckdb'` into `report.txt`.
   - Writes `<base_dir>/report.txt` (`:256-257`).
6. **Dynamic Trace Opacity Calculation (`:265-266`)**:
   For $N = \text{len}(\text{all\_data})$ loaded scenarios, line alpha scales inversely with scenario count clamped to $[0.02, 0.60]$:
   $$\alpha = \max\!\left(0.02,\; \min\!\left(0.6,\; \frac{5.0}{N}\right)\right)$$
7. **Diagnostic Plot Rendering (`:278-558`)**: renders and closes 7 figures at `dpi=300` (not 5 as claimed in the docstring at `:39`).

---

## 4. Outputs Written to `<output_dir>`

| Output File | Lines | Dimensions (`figsize`, DPI) | Plotted Columns & Conversions | Condition |
|---|---|---|---|---|
| `report.txt` | `:256-257` | Plain text (UTF-8) | Header, manifest counts, trajectory min/max/mean, optional DuckDB window stats | Always (if $\ge 1$ valid trajectory) |
| `plot_pressures.png` | `:280-310` | `12×10` in, `300` DPI (2×1 shared-X) | Top: `inlet_pressure_Pa / 1e5` (`deepskyblue`); Bottom: `outlet_pressure_Pa / 1e5` (`#FF9800`) vs `time_s / 3600` (hours) | Always |
| `plot_flows.png` | `:314-344` | `12×10` in, `300` DPI (2×1 shared-X) | Top: `inlet_flow_kg_s` (`deepskyblue`); Bottom: `outlet_flow_kg_s` (`#FF9800`) vs `time_s / 3600` | Always |
| `plot_temperatures.png` | `:348-386` | `12×10` in, `300` DPI (2×1 shared-X) | Top: `inlet_temperature_K - 273.15` (°C); Bottom: `outlet_temperature_K - 273.15` (°C) vs `time_s / 3600` | Saved only if `"inlet_temperature_K"` in $\ge 1$ trajectory |
| `plot_linepack.png` | `:390-414` | `12×6` in, `300` DPI (1×1) | `linepack_kg / 1000.0` (tonnes, `mediumspringgreen`) vs `time_s / 3600` | Saved only if `"linepack_kg"` in $\ge 1$ trajectory |
| `hist_initial_pressures.png` | `:424-463` | `10×10` in, `300` DPI (2×1 shared-X) | `sns.histplot(..., kde=True, alpha=0.6)` of `df.iloc[0]` `inlet_pressure_Pa / 1e5` and `outlet_pressure_Pa / 1e5` | Inside `try/except` (`:419-557`) |
| `hist_initial_flows.png` | `:466-505` | `10×10` in, `300` DPI (2×1 shared-X) | `sns.histplot(..., kde=True, alpha=0.6)` of `df.iloc[0]` `inlet_flow_kg_s` and `outlet_flow_kg_s` | Inside `try/except` (`:419-557`) |
| `hist_global_pressures.png` | `:509-554` | `10×10` in, `300` DPI (2×1 shared-X) | Downsamples each trajectory to $\min(100, \text{len}(\text{df}))$ rows (`df.sample`), then plots `sns.histplot(..., kde=True, stat="density")` of inlet/outlet pressures (bar) | Inside `try/except` (`:419-557`) |

---

## 5. Worked Read-Only Example

Copy a raw dataset without `ml_ready/` into `/tmp` and generate all 8 output artifacts (`report.txt` + 7 PNGs):

```bash
mkdir -p /tmp/demo_report
cp -r test_dataset_full_state/manifest.parquet test_dataset_full_state/trajectories /tmp/demo_report/
./venv/bin/python -m data_generation.analysis.generate_report --dir /tmp/demo_report
ls -lh /tmp/demo_report/*.png /tmp/demo_report/report.txt
```

---

## 6. Known Bugs & Gotchas

1. **Crashes with `KeyError: 'time_s'` when `ml_ready/` exists inside `--dir` (`generate_report.py:44-52, 283`)**:
   `rglob("*.parquet")` finds `ml_ready/ml_manifest.parquet`, which passes `f.name != "manifest.parquet"`. It is loaded into `all_data`, corrupts `Total Trajectories Found` and `merged_df` row counts, and crashes at `:283` when plotting `df["time_s"]`. Furthermore, symlinked trajectories in `ml_ready/{train,validation,test}/trajectories/*.parquet` duplicate every accepted trajectory in memory and on plots.
2. **Severe multi-minute CPU stall in `hist_global_pressures.png` on near-steady scenarios (`generate_report.py:514-529`)**:
   When a sampled trajectory stays constant for $>95\%$ of steps (so interquartile range $\text{IQR} \approx 10^{-9}\text{ bar}$) while having a few transient excursion points several bar away, `sns.histplot(..., bins="auto")` computes a tiny Freedman–Diaconis bin width $h = 2\,\text{IQR}\,n^{-1/3}$ and allocates millions of Matplotlib patch rectangles (~3 minutes for a single 100-row sample on `test_dataset_full_state`).
3. **Docstring count mismatch (`generate_report.py:39`)**:
   Docstring states *"along with 5 high-resolution plot images"*; the function actually writes **7** PNG files (4 time-series plots + 3 histogram figures).
4. **Redundant axis title words (`generate_report.py:298, 301, 332, 335, 371, 375, 441, 449, 483, 491, 532, 540`)**:
   Titles read `"INLET Inlet Pressures"`, `"OUTLET Outlet Pressures"`, etc. (leftover from automated `Inlet -> INLET` / `Outlet -> OUTLET` string replacement).
5. **Dead `custom_lines` legend handles & unseeded downsampling (`generate_report.py:273-276, 510`)**:
   `custom_lines` is constructed at `:273-276` and never attached to any axes; `df.sample(min(100, len(df)))` at `:510` passes no `random_state`, making `hist_global_pressures.png` non-deterministic across runs.
6. **Hardcoded `"minimum of 30 minutes"` text in `report.txt` (`generate_report.py:101`)**:
   The validation methodology paragraph is static string boilerplate and does not read `steady_hold.duration_minutes` from dataset metadata.
7. **Full-dataset RAM footprint (`generate_report.py:146-158`)**:
   Loads every trajectory Parquet in full (including `P_node_*` and `F_seg_*` when `save_full_state=True`) into `all_data` AND `merged_df` simultaneously ($2\times$ peak RAM).

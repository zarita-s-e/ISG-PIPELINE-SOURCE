---
id: REF-ML-DASHBOARD
title: "Streamlit Dataset Explorer (data_generation/analysis/dashboard.py)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Dataset Explorer Dashboard"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/analysis/dashboard.py"
---

# Streamlit Dataset Explorer (`data_generation/analysis/dashboard.py`)

Interactive Streamlit + DuckDB + Plotly web application (**"PipeTwin-450 PIPELINE SML Dataset Explorer"**) for inspecting Phase 1 raw mechanistic simulation outputs, rejection diagnostics, Phase 2 sliding-window ML datasets, and embedded generation metadata.

- **Source file**: [`data_generation/analysis/dashboard.py`](../../data_generation/analysis/dashboard.py) (992 lines)
- **Related modules**: [`ml_prep.md`](ml_prep.md), [`windows.md`](windows.md), [`qa_analysis.md`](qa_analysis.md), [`generate_report.md`](generate_report.md)

---

## 1. Purpose & Architecture

`dashboard.py` executes top-to-bottom as a single-page Streamlit script (`layout="wide"`, `dashboard.py:9`) organized into a global path/split selector bar and five top-level tabs (`dashboard.py:101-109`), with six nested sub-tabs under **Configuration Parameters** (`dashboard.py:861-870`).

```
dashboard.py
 ├── Header & Path Resolution (:9-53)
 │    ├──Sim Dataset Path  ──► <sim_dir>/manifest.parquet, trajectories/, rejected/, metadata/generation_config.json
 │    ├──ML Dataset Path   ──► <ml_dir>/ml_manifest.parquet, <split>/{trajectories,windows}/, metadata/normalization*.json
 │    └──Split Selectbox   ──► raw_simulation | train | validation | test | rejected
 ├── Cached DuckDB Loaders (:56-88)
 │    ├── load_parquet_duckdb(filepath)
 │    └── aggregate_window_classes(dataset_dir)
 └── Main Tabs (:101-992)
      ├── Tab 1: Global Overview (:114-237)
      ├── Tab 2: Rejection & QA Analytics (:241-394)
      ├── Tab 3: Scenario Trajectories (:401-566)  [nested: plot_continuous]
      ├── Tab 4: Window Explorer (:570-840)        [nested: plot_timeseries]
      └── Tab 5: Configuration Parameters (:844-992)
           ├── Envelope & Events (:875-896)
           ├── Physics Validation (:897-914)
           ├── Simulator Settings (:915-932)
           ├── ML Pipeline (:933-958)              [reads repo configs/windows.yaml]
           ├── Normalization Statistics (:959-979)
           └── Raw JSON Config (:980-986)
```

---

## 2. Dependencies & CLI Usage

### Runtime Dependencies

| Package | Imported at | In `requirements.txt`? | In `./venv`? | Purpose |
|---|---|---|---|---|
| `streamlit` | `dashboard.py:1` | **No** | **No** | Web UI framework and `@st.cache_data` memoization |
| `duckdb` | `dashboard.py:3` | **No** | **No** | Out-of-core SQL reads and aggregations on Parquet files |
| `pandas` | `dashboard.py:2` | Yes | Yes | DataFrame manipulation for manifests, metadata, and tables |
| `plotly` (`graph_objects`, `express`) | `dashboard.py:5-6` | Yes | Yes | Interactive charts (`plotly_dark` time series, donuts, bars) |
| `PIL.Image` (`Pillow`) | `dashboard.py:7` | Yes | Yes | Optional header banner image loader |
| `PyYAML` (`yaml`) | `dashboard.py:935` | Yes | Yes | Lazy-loaded in Tab 5 (`ML Pipeline`) to parse `windows.yaml` |

> [!WARNING]
> Neither `streamlit` nor `duckdb` is pinned in [`requirements.txt`](../../requirements.txt) or installed in the repository `./venv`. Install both (`pip install streamlit duckdb`) before launching the explorer.

### Launch Command

Run from the repository root:

```bash
streamlit run data_generation/analysis/dashboard.py
```

Optional headless / custom port invocation:

```bash
streamlit run data_generation/analysis/dashboard.py --server.headless true --server.port 8501
```

---

## 3. Global Controls, Path Resolution & Inputs Expected on Disk

### Top Header Controls (`dashboard.py:25-36`)

Rendered in a 3-column layout (`st.columns([2, 2, 1])` at `dashboard.py:28`):

| Widget Label | Streamlit Call | Default | Widget Key / Options | Meaning |
|---|---|---|---|---|
| `Sim Dataset Path` | `st.text_input` (`:30`) | `"dataset_output"` (`:25`) | *(positional)* | Phase 1 raw simulation output directory (`sim_dir`) |
| `ML Dataset Path` | `st.text_input` (`:32`) | `"dataset_output_ml"` (`:26`) | *(positional)* | Phase 2 ML-ready output directory (`ml_dir`, e.g. `<raw>/ml_ready`) |
| `Select Split for Trajectories/Windows` | `st.selectbox` (`:35`) | `"raw_simulation"` | `["raw_simulation", "train", "validation", "test", "rejected"]` (`:34`) | Controls trajectory folder in Tab 3 and window split in Tab 4 |

### Path Resolution Logic (`dashboard.py:37-52`)

`project_root` is computed at `dashboard.py:37` as `Path(__file__).resolve().parent.parent.parent` (the repository root).

For both `sim_path` and `ml_path` (`dashboard.py:39-45`):
1. Check `Path(p).exists()` relative to the current working directory.
2. If not found and `(project_root / p).exists()`, resolve to `project_root / p`.
3. **Hard gate (`dashboard.py:47-52`)**: if `not sim_dir.exists()` or `not ml_dir.exists()`, the app renders `st.error(...)` and immediately halts execution via `st.stop()`. Both directories must exist on disk even if you only intend to inspect Phase 1 raw trajectories.

### Expected Disk Layout & Files Consumed

| Base Dir | Relative Path | Read at | Required? | Used by |
|---|---|---|---|---|
| `data_generation/` | `neutral PipeTwin-450 banner (enterprise logo removed)` | `:12-17` | Optional | Centered banner logo (broken path; see [§6](#6-known-bugs--gotchas)) |
| `sim_dir` | `manifest.parquet` | `:92, 95-96` | Recommended | Tabs 1, 2, 3, 4 (`m_df`) |
| `sim_dir` | `trajectories/<scenario_id>.parquet` | `:404, 412, 469` | Optional | Tab 3 when `split == "raw_simulation"` |
| `sim_dir` | `rejected/trajectories/<scenario_id>.parquet` | `:406, 412, 469` | Optional | Tab 3 when `split == "rejected"` |
| `sim_dir` | `metadata/generation_config.json` | `:853-858` | Optional | Tab 5 (all 6 sub-tabs are gated on this file existing) |
| `ml_dir` | `ml_manifest.parquet` | `:93, 97-98` | Optional | Tab 1 (`Split Distribution`, `ML Manifest` preview) & Tab 3 (`Split` badge) |
| `ml_dir` | `{train,validation,test}/trajectories/<id>.parquet` | `:408, 412, 469` | Optional | Tab 3 when `split` is an ML split |
| `ml_dir` | `{train,validation,test}/windows/<id>_windows.parquet` | `:74, 577-581, 643` | Optional | Tab 1 (`aggregate_window_classes`) & Tab 4 (`Window Explorer`) |
| `ml_dir` | `metadata/normalization.json` (fallback `normalization_stats.json`) | `:962-969` | Optional | Tab 5 → `Normalization Statistics` sub-tab |
| `data_generation/` | `configs/windows.yaml` | `:936-940` | Optional | Tab 5 → `ML Pipeline` sub-tab (reads live repo YAML, not dataset metadata) |

The dashboard is strictly **read-only** and writes no files to disk.

---

## 4. Functions & Plotting Helpers

### `load_parquet_duckdb` (`dashboard.py:57`)

Decorated with `@st.cache_data` (`dashboard.py:56`).

```python
@st.cache_data
def load_parquet_duckdb(filepath)
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `filepath` | `str \| Path` | — | *(required)* | Filesystem path to a `.parquet` file |

- **Returns**: `pd.DataFrame` — full table contents loaded via DuckDB, or an empty `pd.DataFrame()` if any exception occurs.
- **Algorithm**:
  1. Executes `duckdb.query(f"SELECT * FROM '{filepath}'").df()` (`dashboard.py:59`).
  2. Catches `Exception` (`dashboard.py:60-61`) and silently returns `pd.DataFrame()`.
- **Used at**: `dashboard.py:96` (`manifest.parquet`), `:98` (`ml_manifest.parquet`), `:471` (single scenario trajectory in Tab 3), `:645` (single scenario `*_windows.parquet` file in Tab 4).

---

### `aggregate_window_classes` (`dashboard.py:65`)

Decorated with `@st.cache_data` (`dashboard.py:64`).

```python
@st.cache_data
def aggregate_window_classes(dataset_dir: str)
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `dataset_dir` | `str` | — | *(required)* | String path to the Phase 2 ML dataset root (`str(ml_dir)`) |

- **Returns**: `Tuple[Dict[str, int], int]` — `(class_counts, total_windows)` where `class_counts` maps `"steady_state"`, `"mild_transient"`, `"heavy_transient"` (plus any unexpected `window_class` strings encountered) to distinct window counts across all splits.
- **Algorithm** (`dashboard.py:67-87`):
  1. Initializes `class_counts = {"steady_state": 0, "mild_transient": 0, "heavy_transient": 0}` and `total_windows = 0`.
  2. Iterates immediate subdirectories of `Path(dataset_dir)` whose names are in `["train", "validation", "test"]` (`:70-71`).
  3. For each `<split>/windows/*_windows.parquet` file (`:72-74`), runs out-of-core SQL via DuckDB (`:76-77`):
     ```sql
     SELECT window_class, COUNT(DISTINCT window_id) as cnt
     FROM read_parquet('<w_file>')
     GROUP BY window_class
     ```
  4. Accumulates `row["cnt"]` into `class_counts[c_name]` and `total_windows` (`:78-84`). Any corrupt file or missing `window_class` column is silently ignored (`except Exception: pass`, `:85-86`).

---

### `plot_continuous` (nested in Tab 3, `dashboard.py:510`)

Defined inside `with tab_traj:` when a non-empty trajectory `t_df` is loaded.

```python
def plot_continuous(df, y_cols, title, y_label, scale=1.0)
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `df` | `pd.DataFrame` | SI | *(required)* | Raw trajectory DataFrame containing `"time_s"` and physical columns |
| `y_cols` | `List[str]` | — | *(required)* | Candidate column names to plot on the shared axes |
| `title` | `str` | — | *(required)* | Plotly figure title |
| `y_label` | `str` | display units | *(required)* | Y-axis label after scaling |
| `scale` | `float` | — | `1.0` | Multiplicative unit conversion factor applied to `df[col]` |

- **Returns**: `plotly.graph_objects.Figure | None` — returns `None` if no column in `y_cols` exists in `df.columns` (`:513-515`).
- **Algorithm & Unit Scaling** (`dashboard.py:511-535`):
  - Filters `valid_cols = [c for c in y_cols if c in df.columns]`.
  - Plots each column as a `go.Scatter` line trace with color cycle `["#00BFFF", "#FF8C00", "#00FF7F", "#FF1493"]`:
    $$x = \frac{t_{\text{s}}}{3600}, \qquad y = \text{scale} \cdot \text{df}[\text{col}]$$
  - Applies `template="plotly_dark"`, `height=400`, margins `l=20, r=20, t=40, b=20`.

---

### `plot_timeseries` (nested in Tab 4, `dashboard.py:723`)

Defined inside `with tab_windows:` to plot partitioned ML sliding windows.

```python
def plot_timeseries(df, y_cols, title, y_label, scale=1.0)
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `df` | `pd.DataFrame` | SI | *(required)* | Single-window slice (`w_df = df[df["window_id"] == selected_window]`) |
| `y_cols` | `List[str]` | — | *(required)* | Columns to plot across partitions |
| `title` | `str` | — | *(required)* | Figure title |
| `y_label` | `str` | display units | *(required)* | Y-axis title |
| `scale` | `float` | — | `1.0` | Multiplicative conversion factor |

- **Returns**: `plotly.graph_objects.Figure`.
- **Algorithm** (`dashboard.py:724-792`):
  1. **Partitioned format (`"partition" in df.columns`, `:725-772`)**:
     - For each `col` in `y_cols` (present in `df`) and each unique `part` in `df["partition"].unique()`, plots `part_df["time_s"] / 3600.0` vs `part_df[col] * scale` named `f"{col} ({part})"` with partition-specific dash style (`:733-741`):
       - `"history"` → `"solid"`
       - `"future_prescribed_inputs"` → `"dashdot"`
       - `"future_responses"` (and any other partition) → `"dot"`
     - Computes `cutoff_time = hist_df["time_s"].max() / 3600.0` (`0.0` hours for current `windows.py`, where history `time_s` spans $[-3600, 0]\text{ s}$) and draws a vertical red dashed `vline` plus a red `"Future Prediction Starts"` annotation at the top of the plot (`:755-772`).
  2. **Legacy unpartitioned fallback (`:773-783`)**: plots one solid trace per column against `df["time_s"] / 3600.0`.

---

## 5. Tab-by-Tab Reference

### Tab 1: `Global Overview` (`dashboard.py:114-237`)

Requires `m_df` (`<sim_dir>/manifest.parquet`) to be non-empty (`:116`), otherwise shows `st.warning("Manifest file is empty or not found.")`.

- **KPI Row (`:117-124`)**:
  - `Total Scenarios`: `len(m_df)`
  - `Simulation Success Rate`: $\frac{|\{s : \text{status} = \text{ACCEPTED}\}|}{|m\_df|} \times 100\%$
  - `Dataset Families`: `len(m_df["scenario_family"].unique())`
- **Chart Grid Row 1 (`:127-154`)**:
  - **Left**: `Family Distribution (Accepted Only)` — Plotly donut (`hole=0.4`, Teal palette) of `accepted_df["scenario_family"]`.
  - **Right**: `Scenario Pre-Event History Pattern` — Plotly bar chart of `accepted_df["pattern"]` (**always empty** on current datasets because manifest column is `"history_pattern"`; see [§6](#6-known-bugs--gotchas)).
- **Chart Grid Row 2 (`:156-198`)**:
  - **Left**: `Split Distribution` — Plotly donut (`hole=0.4`, `Plotly3` palette) of `ml_df["split"]` (`<ml_dir>/ml_manifest.parquet`).
  - **Right**: `Rejection Reasons` — splits pipe-delimited strings in `rejected_df["reason"].dropna()` on `"|"` (`:179-180`) and plots horizontal count bar chart (`color_continuous_scale="Reds"`).
- **ML Window Analytics (`:200-229`)**: calls `aggregate_window_classes(str(ml_dir))` inside `st.spinner`, displaying `Total ML Windows Generated` metric and a Viridis donut chart of `steady_state` / `mild_transient` / `heavy_transient`.
- **Raw Manifest Previews (`:230-234`)**: renders `st.dataframe(m_df.head(100))` and `st.dataframe(ml_df.head(100))`.

---

### Tab 2: `Rejection & QA Analytics` (`dashboard.py:241-394`)

Analyzes `m_df` rejection strings in detail. Despite its title, **it does not load `qa/qa_report.json`** produced by [`qa_analysis.py`](qa_analysis.md); all metrics come solely from `<sim_dir>/manifest.parquet`.

- **KPI Cards (`:250-275`)**: `Total Rejected Scenarios`, `Rejection Rate` (%), `Accepted Scenarios`, and `Top Failure Category` (extracted by splitting `reason` on `"|"` and taking the prefix before `":"`, `cat = p.split(":")[0] if ":" in p else p` at `:266`).
- **Charts (`:279-359`)**:
  1. `Rejection Categories Distribution`: donut chart of prefix categories (`Reds_r`).
  2. `Acceptance vs Rejection by Scenario Family`: stacked bar chart (`ACCEPTED` `#00CC96`, `REJECTED` `#EF553B`).
  3. `Top Specific Rejection Root Causes`: horizontal bar of `reason_series.head(10)` full pipe-split tokens.
  4. `Rejection Distribution by Pre-Event Pattern`: grouped bar on `m_df["pattern"]` (**broken**: column is `"history_pattern"`).
- **Interactive Rejected Scenario Inspector (`:362-391`)**:
  - `Filter by Scenario Family` (`st.multiselect` on `rejected_df["scenario_family"].unique()`, `:364-368`)
  - `Search Scenario ID or Reason` (`st.text_input`, case-insensitive substring match on `scenario_id` or `reason`, `:369, 376-381`)
  - Table displaying subset of `["scenario_id", "scenario_family", "pattern", "reason", "seed"]` present in `filtered_rej` (`:384-389`).

---

### Tab 3: `Scenario Trajectories` (`dashboard.py:401-566`)

- **Directory Routing (`:403-408`)**:
  - `split == "raw_simulation"` → `sim_dir / "trajectories"`
  - `split == "rejected"` → `sim_dir / "rejected" / "trajectories"`
  - `split in {"train", "validation", "test"}` → `ml_dir / split / "trajectories"`
- **Widgets (`:432-467`)**:
  - `Filter by Family` (`st.selectbox`, `key="traj_fam_filter"`): maps `scenario_id -> scenario_family` via `m_df` (`:421-430`).
  - `Select Trajectory` (`st.selectbox`, `key="traj_select"`): sorted stem list (`S000000`, …).
  - `🎲 Random Scenario` (`st.button`, `key="btn_rand_traj"`, `:458-459`): sets `st.session_state.traj_select = random.choice(filtered_traj_names)`.
- **Metadata & Metrics (`:474-507`)**:
  - Displays red `st.error("🚨 **REJECTED SCENARIO:** ...")` banner if `status != "ACCEPTED"` (`:490-497`).
  - Shows `Family`, `Pattern` (always `"Unknown"` due to `"pattern"` column bug), and `Split` (looked up in `ml_df`), plus `Total Datapoints (Simulation Steps)` (`len(t_df)`) and `Simulation Duration (Hours)` (`t_df["time_s"].max() / 3600.0`).
- **Continuous Physics Plots (`:537-565`)**:
  1. `Continuous Pressures (bar)`: `["inlet_pressure_Pa", "outlet_pressure_Pa"]`, `scale=1e-5` ($\text{Pa} \to \text{bar abs}$).
  2. `Continuous Mass Flow (tonnes/hour)`: `["inlet_flow_kg_s", "outlet_flow_kg_s"]`, `scale=3.6` ($\text{kg/s} \times 3.6 = \text{t/h}$).
  3. `Continuous Linepack (tonnes)`: `["linepack_kg"]`, `scale=1e-3` ($\text{kg} \to \text{t}$).
  *(Temperatures and spatial `P_node_*` / `F_seg_*` profiles are not plotted.)*

---

### Tab 4: `Window Explorer` (`dashboard.py:570-840`)

- **Split Coercion (`:572-577`)**: `win_split = split if split in ["train", "validation", "test"] else "train"`. When top-level `split` is `"raw_simulation"` or `"rejected"`, displays an `st.info` notice and falls back to `"train"`, reading `ml_dir / win_split / "windows" / "*_windows.parquet"`.
- **Cross-Tab Sync (`:623-624`)**: if `win_select` is not yet in `st.session_state` and Tab 3's `selected_traj_name` has a matching `f"{selected_traj_name}_windows"` file in `filtered_scenario_names`, Tab 4 automatically defaults to that scenario.
- **Widgets (`:603-695`)**:
  - Row 1: `Filter by Family` (`key="win_fam_filter"`, strips `"_windows"` suffix to match `m_df["scenario_id"]` at `:599, 612`), `Select Scenario Window File` (`key="win_select"`), `🎲 Global Random Window` (`key="btn_rand_global_win"`, picks random scenario and sets `st.session_state.force_random_win = True`).
  - Row 2: `Filter by Window Class` (`key="win_class_filter"`), `Select Window ID` (`key="win_id_select"`), `🎲 Random Window (Current)` (`key="btn_rand_win"`).
- **Metrics (`:708-721`)**: `Window Class`, `Scenario Mode` (`"forecasting"`), `Total Datapoints` (`len(w_df)`, i.e. sum of rows across `history`, `future_prescribed_inputs`, and `future_responses` — typically $61 + 1440 + 1440 = 2941$).
- **Plots (`:794-839`)**: calls `plot_timeseries` for `["inlet_pressure_Pa", "outlet_pressure_Pa"]` (`scale=1e-5`), `["inlet_flow_kg_s", "outlet_flow_kg_s"]` (`scale=3.6`), and `["linepack_kg"]` (`scale=1e-3`).

---

### Tab 5: `Configuration Parameters` (`dashboard.py:844-992`)

Gated on `<sim_dir>/metadata/generation_config.json` existing (`:853-855`). Reads `gen_config = config_data.get("generator_config", {})` and `sim_config = config_data.get("simulator_config", {})` (`:872-873`) into 6 sub-tabs:

| Sub-Tab | Lines | Data Source | Displayed Fields |
|---|---|---|---|
| `Envelope & Events` | `:875-896` | `gen_config["envelope"]`, `gen_config["events"]["weights"]` | 6 nominal KPIs: Inlet/Outlet Flow (kg/s), Inlet/Outlet Pressure (`nominal / 1e5` bar abs), Inlet/Outlet Temp (K); table of scenario family probabilities |
| `Physics Validation` | `:897-914` | `gen_config` top-level validation keys | Table of `pressure_bounds` (bar), `flow_bounds.max_absolute_kg_s`, `temperature_bounds` (K), `linepack_bounds` (`enabled`, tonnes), `numeric_instability.enabled`, plus `numeric_instability.thresholds` DataFrame |
| `Simulator Settings` | `:915-932` | `sim_config` | `diameter` (m), `roughness`, `n_nodes`, `fluid_name`, `rtol`, `atol`, plus `gas_composition` table filtered to `Fraction > 0` |
| `ML Pipeline` | `:933-958` | **`data_generation/configs/windows.yaml`** (live repo file!) | `history_length_minutes`, `forecast_horizon_minutes`, `stride_minutes`, `ml_sampling_dt_seconds`, and `splitting` ratios table |
| `Normalization Statistics` | `:959-979` | `<ml_dir>/metadata/normalization.json` (or `normalization_stats.json`) | Full DataFrame of per-column training stats (`mean`, `std`, `min`, `max`, `p05`, `p95`) |
| `Raw JSON Config` | `:980-986` | `config_data` | Expandable JSON trees (`st.json`) for `generator_config` and `simulator_config` |

---

## 6. Known Bugs & Gotchas

1. **Future pressure responses are invisible in `Window Explorer` (`dashboard.py:794-809`)**:
   `p_cols` only selects `["inlet_pressure_Pa", "outlet_pressure_Pa"]`. In current Phase 2 windows ([`windows.py`](windows.md)), absolute pressures exist **only** in the `history` partition (`NaN` in `future_*`), while future pressures in `future_responses` are stored as `delta_inlet_pressure_Pa` and `delta_outlet_pressure_Pa` relative to `p0_*`. Consequently, the Pressure Timeseries chart renders only the 1-hour history segment and appears completely blank to the right of the `"Future Prediction Starts"` line.
2. **Wrong column name `"pattern"` vs `"history_pattern"` (`dashboard.py:147-153, 342-358, 386, 482-483`)**:
   `ManifestManager` writes the column as `"history_pattern"`, never `"pattern"`. As a result:
   - Tab 1 (`Scenario Pre-Event History Pattern`) always displays `"Pattern data not available."`
   - Tab 2 (`Rejection Distribution by Pre-Event Pattern`) always displays `"History pattern data not available."`
   - Tab 2's rejected scenario table omits the pattern column.
   - Tab 3 always displays `**Pattern:** Unknown`.
3. **`NameError: selected_window` on empty/legacy window files (`dashboard.py:647-696`)**:
   `selected_window` is bound only inside `if not df.empty and "window_id" in df.columns:` → `else:` (`:689`), but `w_df = df[df["window_id"] == selected_window]` (`:696`) and all subsequent metric/plotting statements (`:698-839`) are outdented to the outer `else:` block (`:619`). Opening an empty window file, a legacy window file without `window_id`, or any filter state where `window_ids` is empty raises an unhandled `NameError`.
4. **Banner logo path points to non-existent directory (`dashboard.py:11-17`)**:
   `script_dir.parent / "assets" / "PipeTwin-450 banner"` resolves to `data_generation/neutral PipeTwin-450 banner (enterprise logo removed)` (missing). The actual image is at repository root `neutral PipeTwin-450 banner (enterprise logo removed)` (`script_dir.parent.parent / "assets" / ...`). Guarded by `if assets_path.exists():`, so the logo is silently omitted.
5. **Tab 5 `ML Pipeline` displays live repository YAML instead of dataset provenance (`dashboard.py:936-955`)**:
   Reads `data_generation/configs/windows.yaml` directly from the source tree rather than from `<ml_dir>` metadata. Editing `windows.yaml` after generating a dataset causes Tab 5 to misreport the window/stride/split parameters of older datasets.
6. **SQL string interpolation in DuckDB queries (`dashboard.py:59, 76`)**:
   Paths containing single quotes (`'`) break `f"SELECT * FROM '{filepath}'"`; `load_parquet_duckdb` catches the `ParserException` and silently returns an empty DataFrame (`"Manifest file is empty or not found."`).
7. **Hard stop requires both `sim_dir` and `ml_dir` (`dashboard.py:47-52`)**:
   You cannot explore a newly generated raw dataset before running `prepare-ml` unless you point `ML Dataset Path` to some existing directory on disk (even an unrelated or empty folder).

---
id: REF-ML-WINDOWS
title: "data_generation.ml_prep.windows — Sliding-Window Extraction, Delta-P Grounding & Parquet Serialization"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Sliding-Window Extraction"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/ml_prep/windows.py"
---

# `data_generation.ml_prep.windows` — Sliding-Window Extraction, $\Delta P$ Grounding & Parquet Serialization

**Source:** [windows.py](../../data_generation/ml_prep/windows.py) (370 lines)  
**Unit test:** [test_windows.py](../../data_generation/tests/test_windows.py) (29 lines)  
**Called by:** `_process_single_window_scenario` ([ml_prep.py:340-361](../../data_generation/ml_prep/ml_prep.py#L340-L361))  
**Related modules:** [ml_prep.md](ml_prep.md), [qa_analysis.md](qa_analysis.md)

---

## 1. Overview

`windows.py` converts a single variable-step ODE trajectory DataFrame into discrete, uniform-grid supervised-learning windows (`MLWindow`) and serializes them into a partitioned long-format Parquet table (`<scenario_id>_windows.parquet`). It enforces three core invariants:

1. **Strict causal resampling & slicing:** Zero-order-hold backward lookup (`pd.merge_asof(..., direction="backward")`) onto a uniform $\Delta t$ grid; history covers $[-H, 0]$ inclusive and target covers $(0, F]$ strictly excluding $t=0$.
2. **$\Delta P$ target grounding:** Every future pressure column (boundary `inlet_pressure_Pa`, `outlet_pressure_Pa`, and optional interior `P_node_0 … P_node_{N-1}`) is converted to $\Delta P(t) = P(t_0 + t) - P(t_0)$ anchored at the final history row $t_0$, with scalar anchors `p0_<col>` preserved on every output row for exact reconstruction $P(t_0 + t) = P_0 + \Delta P(t)$.
3. **Spatial sensor masking (no interior input leakage):** Interior spatial columns (`P_node_*`, `F_seg_*`, `T_node_*`) are stripped from history inputs; `F_seg_*` and `T_node_*` are stripped from targets while `delta_P_node_*` is retained for full-profile surrogate supervision.

---

## 2. Constants & Dataclasses

### Module Constants

| Constant | Line | Value | Purpose |
|---|---|---|---|
| `_BOUNDARY_PRESSURE_COLS` | `:61` | `["inlet_pressure_Pa", "outlet_pressure_Pa"]` | Boundary pressure columns always converted to `delta_*` if present. |
| `_CONDITIONING_COLS` | `:100` | `["roughness_multiplier", "kc_multiplier", "inlet_drift_kg_s"]` | Constant per-scenario sweep scalars extracted from row 0 and dropped from time series. |

### `MLWindow` (`windows.py:25-56`)

```python
@dataclass
class MLWindow:
    scenario_id: str
    t_start: float
    mode: str
    history_df: pd.DataFrame
    target_df: pd.DataFrame
    metadata: Dict[str, Any]
    window_class: str = "unknown"
    conditioning: Dict[str, float] = field(default_factory=dict)
    p0_anchors: Dict[str, float] = field(default_factory=dict)
```

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `scenario_id` | `str` | — | *required* | Parent scenario ID (e.g. `"S000000"`). |
| `t_start` | `float` | s | *required* | Absolute simulation time $t_0$ of the history/future boundary (`window_t_start` on disk). |
| `mode` | `str` | — | *required* | `"forecasting"` (default when `WindowsConfig` lacks `.mode`) or `"what_if"`. |
| `history_df` | `pd.DataFrame` | SI | *required* | Lookback slice; `time_s` column in $[-H, 0]$, absolute pressures, boundary-only features. |
| `target_df` | `pd.DataFrame` | SI | *required* | Horizon slice; `time_s` column in $(0, F]$, pressures replaced by `delta_*`. |
| `metadata` | `Dict[str, Any]` | — | *required* | Currently always `{}` (`:283`). |
| `window_class` | `str` | — | `"unknown"` | `"steady_state"`, `"mild_transient"`, or `"heavy_transient"`. |
| `conditioning` | `Dict[str, float]` | SI / dimless | `{}` | Subset of `_CONDITIONING_COLS` present in input trajectory. |
| `p0_anchors` | `Dict[str, float]` | Pa | `{}` | Map `{col: P(t_start)}` for every pressure column before $\Delta P$ conversion. |

---

## 3. Configuration Keys (`WindowsConfig`)

Defined in [config.py:65-69](../../data_generation/config.py#L65-L69), populated from [windows.yaml:1-5](../../data_generation/configs/windows.yaml#L1-L5):

| Field / Attribute | In `WindowsConfig`? | YAML key | Shipped value | Units | Meaning |
|---|---|---|---|---|---|
| `history_length_minutes` | Yes (`:66`) | `windows.history_length_minutes` | `60.0` | min | Lookback duration $H = 60\,\text{min} = 3600\,\text{s}$ (61 steps). |
| `forecast_horizon_minutes` | Yes (`:67`) | `windows.forecast_horizon_minutes` | `1440.0` | min | Forecast duration $F = 1440\,\text{min} = 86400\,\text{s} = 24\,\text{h}$ (1440 steps). |
| `stride_minutes` | Yes (`:68`) | `windows.stride_minutes` | `15.0` | min | Sliding step $\Delta t_{\text{stride}} = 15\,\text{min} = 900\,\text{s}$. |
| `ml_sampling_dt_seconds` | Yes (`:69`) | `windows.ml_sampling_dt_seconds` | `60.0` | s | Uniform resampling interval $\Delta t = 60\,\text{s}$. |
| `keep_steady_state_ratio` | **No** (`getattr`, `:266`) | *(not parsed)* | `0.05` | dimless | Retention probability for `steady_state` windows in non-stable scenarios. |
| `mode` | **No** (`getattr`, `:269, 280`) | *(not parsed)* | `"forecasting"` | — | Stored in `MLWindow.mode`; if `"stable"`, disables steady-state down-sampling. |

---

## 4. Private Helper Functions

### 4.1 `_identify_pressure_columns` (`windows.py:64-72`)

```python
def _identify_pressure_columns(df: pd.DataFrame) -> List[str]
```

Returns `boundary + spatial`, where `boundary` preserves the order `["inlet_pressure_Pa", "outlet_pressure_Pa"]` (filtered to columns in `df`) and `spatial = sorted([c for c in df.columns if c.startswith("P_node_")])` (lexicographic sort: `"P_node_0"`, `"P_node_1"`, `"P_node_10"`, …). For a 40-node full-state run, returns 42 column names.

### 4.2 `_compute_delta_pressure` (`windows.py:75-95`)

```python
def _compute_delta_pressure(
    target_df: pd.DataFrame,
    p0_anchors: Dict[str, float],
    pressure_cols: List[str],
) -> pd.DataFrame
```

Copies `target_df`; for each `col` in `pressure_cols` present in both `df.columns` and `p0_anchors`, creates `df[f"delta_{col}"] = df[col] - p0_anchors[col]` and drops `col` in-place (`:92-94`). Newly added `delta_*` columns appear at the end of `target_df.columns`.

### 4.3 `_extract_conditioning` (`windows.py:103-109`)

```python
def _extract_conditioning(trajectory_df: pd.DataFrame) -> Dict[str, float]
```

Reads `float(trajectory_df[col].iloc[0])` for each column in `_CONDITIONING_COLS` present in `trajectory_df`. Assumes `trajectory_df` is non-empty (raises `IndexError` on a 0-row DataFrame).

---

## 5. Core Functions

### 5.1 `generate_windows` (`windows.py:112-292`)

```python
def generate_windows(
    trajectory_df: pd.DataFrame,
    scenario_id: str,
    config: WindowsConfig,
    seed: int = None,
) -> List[MLWindow]
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `trajectory_df` | `pd.DataFrame` | SI | *required* | Continuous trajectory; must contain `time_s`. Usually preprocessed by `ml_prep.py` (drift added + `net_boundary_flow_kg_s`). |
| `scenario_id` | `str` | — | *required* | Scenario identifier; substring `"stable"` (case-insensitive) disables steady-state subsampling (`:268`). |
| `config` | `WindowsConfig` | min / s | *required* | Window lengths, stride, and sampling step. |
| `seed` | `int \| None` | — | `None` | Seed for `np.random.default_rng(seed)` (`:133`) controlling steady-state stochastic filtering. |

**Returns:** `List[MLWindow]` (possibly empty if trajectory duration $< H + F$ or all steady-state windows were filtered out).

#### Step-by-step algorithm & equations

1. **Conditioning extraction & drop (`:135-140`):** Extract `conditioning = _extract_conditioning(trajectory_df)` and drop `_CONDITIONING_COLS` from `df` so constant scalars do not become redundant time-series channels.
2. **Causal uniform resampling (`:142-159`):**
   Let $t_{\min} = \min(\text{time\_s})$, $t_{\max} = \max(\text{time\_s})$, $\Delta t = \text{ml\_sampling\_dt\_seconds}$. Construct target grid:
   $$\mathcal{T} = \{t_{\min} + k\Delta t \mid k \in \mathbb{N}_0,\; t_{\min} + k\Delta t < t_{\max} + \Delta t\} \quad (\text{via } \texttt{np.arange(t\_min, t\_max + dt, dt)})$$
   Resample each state $x$ by causal zero-order hold (`pd.merge_asof(..., on="time_s", direction="backward")`, `:155-157`):
   $$\tilde{x}(\tau) = x\!\left(\max\{t \in \text{solver\_times} \mid t \le \tau\}\right)$$
   Set `time_s` as the DataFrame index (`:159`).
3. **Sliding-window bounds (`:167-180`):**
   Convert minutes to seconds: $H_s = 60\,H$, $F_s = 60\,F$, $S_s = 60\,\text{stride}$.
   $$t_{\text{start}} = t_{\min} + H_s, \qquad t_{\text{end}} = t_{\max} - F_s$$
   Number of candidate anchor positions before steady-state filtering (when $t_{\max} - t_{\min} \ge H_s + F_s$):
   $$N_{\text{cand}} = \left\lfloor \frac{(t_{\max} - t_{\min}) - (H_s + F_s)}{S_s} \right\rfloor + 1$$
   Example (`test_dataset_full_state/S000000`, $t_{\min}=0$, $t_{\max}=122\,400\,\text{s}=34\,\text{h}$, $H_s=3600$, $F_s=86\,400$, $S_s=900$): $N_{\text{cand}} = \lfloor(122400 - 90000)/900\rfloor + 1 = 37$ windows.
4. **History & target slicing with $\varepsilon = 10^{-6}\,\text{s}$ float guard (`:186-203`):**
   At anchor $t_0 = \texttt{current\_t}$:
   $$\mathcal{I}_{\text{hist}} = \{\tau \in \mathcal{T} \mid t_0 - H_s - 10^{-6} \le \tau \le t_0 + 10^{-6}\} \quad \Longrightarrow \quad L_h = \frac{H_s}{\Delta t} + 1 = 61\text{ rows}$$
   $$\mathcal{I}_{\text{tgt}} = \{\tau \in \mathcal{T} \mid t_0 + 10^{-6} < \tau \le t_0 + F_s + 10^{-6}\} \quad \Longrightarrow \quad L_f = \frac{F_s}{\Delta t} = 1440\text{ rows}$$
   Subtract $t_0$ from both indices (`:202-203`) so relative `time_s` spans $\{-3600, -3540, \dots, 0\}$ in history and $\{60, 120, \dots, 86400\}$ in target.
5. **$P_0$ anchor extraction & $\Delta P$ target grounding (`:213-222`):**
   From `last_hist_row = history_df.iloc[-1]` (relative $t=0$, absolute $t=t_0$):
   $$P_{0,c} = \text{history\_df}_{c}(0), \qquad \Delta P_c(\tau) = \text{target\_df}_{c}(\tau) - P_{0,c} \quad \forall c \in \text{all\_pressure\_cols},\; \tau > 0$$
6. **Spatial sensor masking (`:229-233`):**
   - Drop from `history_df`: all columns starting with `"P_node_"`, `"F_seg_"`, or `"T_node_"`.
   - Drop from `target_df`: all columns starting with `"F_seg_"` or `"T_node_"` (`delta_P_node_*` is **kept** because its prefix is `"delta_P_node_"`, not `"P_node_"`).
7. **Transient severity classification (`:241-262`):**
   Using `p_col = "delta_inlet_pressure_Pa"` (fallback `"delta_outlet_pressure_Pa"`, else `0.0`):
   $$\Delta P_{\text{range}} = \max_{\tau \in (0, F_s]} \Delta P_{\text{col}}(\tau) - \min_{\tau \in (0, F_s]} \Delta P_{\text{col}}(\tau) = \max P_{\text{col}} - \min P_{\text{col}}$$
   $$\Delta \dot{m}_{\text{range}} = \max_{c \in \{\dot{m}_{\text{in}}, \dot{m}_{\text{out}}\}} \left(\max_{\tau} c(\tau) - \min_{\tau} c(\tau)\right)$$
   $$\text{window\_class} = \begin{cases} \texttt{"heavy\_transient"} & \text{if } \Delta P_{\text{range}} > 300\,000\text{ Pa (3 bar)} \;\lor\; \Delta \dot{m}_{\text{range}} > 15.0\text{ kg/s} \\ \texttt{"steady\_state"} & \text{else if } \Delta P_{\text{range}} < 50\,000\text{ Pa (0.5 bar)} \;\land\; \Delta \dot{m}_{\text{range}} \le 5.0\text{ kg/s} \\ \texttt{"mild\_transient"} & \text{otherwise} \end{cases}$$
8. **Steady-state down-sampling (`:266-275`):**
   If `w_class == "steady_state"` and `"stable" not in scenario_id.lower()` and `getattr(config, "mode", "") != "stable"`, draw $u \sim \mathcal{U}(0, 1)$ from `rng`; discard the window if $u > \text{keep\_steady\_state\_ratio}$ (`0.05`).

---

### 5.2 `save_windows` (`windows.py:295-370`)

```python
def save_windows(windows: List[MLWindow], output_path: str | Path) -> None
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `windows` | `List[MLWindow]` | — | *required* | Extracted windows; if empty (`not windows`), returns immediately without writing a file (`:308-309`). |
| `output_path` | `str \| Path` | — | *required* | Destination `.parquet` path (`os.makedirs(os.path.dirname(output_path), exist_ok=True)`, `:313`). |

**Serialization structure (`:315-370`):**

Each window $i \in \{0, \dots, W-1\}$ is split into **three row blocks** tagged by `partition`, concatenated across all windows into a single flat DataFrame of $W \times (L_h + 2 L_f) = W \times (61 + 2880) = 2941\,W$ rows, and written via `df.to_parquet(output_path, index=False)`.

#### Metadata & conditioning columns repeated on every row (`:317-331`)

| Column | Type | Meaning |
|---|---|---|
| `window_id` | `int64` | 0-based index **within this scenario file** (`0 .. W-1`), NOT globally unique across files. |
| `scenario_id` | `str` | Scenario ID (e.g. `"S000000"`). |
| `window_t_start` | `float64` | Absolute cut time $t_0$ in seconds. |
| `mode` | `str` | `"forecasting"`. |
| `window_class` | `str` | `"steady_state"` \| `"mild_transient"` \| `"heavy_transient"`. |
| `cond_roughness_multiplier` | `float64` | Roughness sweep multiplier. |
| `cond_kc_multiplier` | `float64` | Linepack capacitance multiplier $k_c$. |
| `cond_inlet_drift_kg_s` | `float64` | Sensor drift offset $\epsilon_{\text{drift}}$ (kg/s). |
| `p0_inlet_pressure_Pa`, `p0_outlet_pressure_Pa`, `[p0_P_node_0..N-1]` | `float64` | Anchor pressures $P_0$ (Pa) at $t = t_0$. |
| `partition` | `str` | `"history"`, `"future_prescribed_inputs"`, or `"future_responses"`. |

#### Partition schemas & tensor shapes (default 60 min / 1440 min, $\Delta t = 60\,\text{s}$)

| `partition` | Rows / window | `time_s` range (s) | Time-series feature / target columns (`non-NaN`) | Batch tensor shape |
|---|---|---|---|---|
| `"history"` | $L_h = 61$ | $[-3600, 0]$ | `inlet_pressure_Pa`, `inlet_flow_kg_s`, `inlet_temperature_K`, `outlet_pressure_Pa`, `outlet_flow_kg_s`, `outlet_temperature_K`, `linepack_kg`, `net_boundary_flow_kg_s` (8 features + `time_s`) | $X_h \in \mathbb{R}^{B \times 61 \times 8}$ |
| `"future_prescribed_inputs"` | $L_f = 1440$ | $[60, 86400]$ | `inlet_flow_kg_s`, `outlet_flow_kg_s`, `inlet_temperature_K`, `outlet_temperature_K` (4 operator/BC controls + `time_s`, `:343-346`) | $U_f \in \mathbb{R}^{B \times 1440 \times 4}$ |
| `"future_responses"` | $L_f = 1440$ | $[60, 86400]$ | Boundary-only: `delta_inlet_pressure_Pa`, `delta_outlet_pressure_Pa`, `linepack_kg`, `net_boundary_flow_kg_s` (4 targets + `time_s`). Full-state ($N=40$): adds `delta_P_node_0 … delta_P_node_39` (44 targets + `time_s`). | $Y_f \in \mathbb{R}^{B \times 1440 \times 4}$ (or $44$) |
| *(scalar conditioning)* | 1 per window | — | `cond_roughness_multiplier`, `cond_kc_multiplier`, `cond_inlet_drift_kg_s` | $c \in \mathbb{R}^{B \times 3}$ |

Columns absent from a given partition (e.g. `delta_inlet_pressure_Pa` in `"history"`, or `inlet_pressure_Pa` in `"future_responses"`) are `NaN` on those rows in the combined Parquet table (`22` total columns in `test_dataset_5/ml_ready/train/windows/S000000_windows.parquet`, `64 702` rows = `22 windows × 2 941 rows`).

---

## 6. Worked Example (Verified Against `test_dataset_5` & `test_dataset_full_state`)

```python
import pandas as pd
import numpy as np

# Load a serialized window file from test_dataset_5 (boundary-only, 22 windows)
wdf = pd.read_parquet("test_dataset_5/ml_ready/train/windows/S000000_windows.parquet")
w0 = wdf[wdf["window_id"] == 0]

hist_cols = [
    "inlet_pressure_Pa", "inlet_flow_kg_s", "inlet_temperature_K",
    "outlet_pressure_Pa", "outlet_flow_kg_s", "outlet_temperature_K",
    "linepack_kg", "net_boundary_flow_kg_s",
]
ctrl_cols = ["inlet_flow_kg_s", "outlet_flow_kg_s", "inlet_temperature_K", "outlet_temperature_K"]
resp_cols = ["delta_inlet_pressure_Pa", "delta_outlet_pressure_Pa", "linepack_kg", "net_boundary_flow_kg_s"]

X_h = w0[w0["partition"] == "history"].sort_values("time_s")[hist_cols].to_numpy(np.float32)               # (61, 8)
U_f = w0[w0["partition"] == "future_prescribed_inputs"].sort_values("time_s")[ctrl_cols].to_numpy(np.float32)  # (1440, 4)
Y_f = w0[w0["partition"] == "future_responses"].sort_values("time_s")[resp_cols].to_numpy(np.float32)      # (1440, 4)

# Reconstruct absolute future outlet pressure (Pa) from P0 anchor + delta_P
p0_out = float(w0["p0_outlet_pressure_Pa"].iloc[0])
P_out_future_Pa = p0_out + Y_f[:, 1]
```

---

## 7. Edge Cases & Known Bugs

1. **Stale pre-refactor Parquet artifacts on disk:**
   - `test_dataset_full_state/ml_ready/train/windows/S000000_windows.parquet` (`181` cols) was generated *before* lines `229-233` were added and still contains `F_seg_0 .. F_seg_38` inside `"history"` and `"future_responses"`. Re-running `generate_windows` on `test_dataset_full_state/trajectories/S000000.parquet` today yields `(61, 9)` history and `(1440, 49)` target with zero `F_seg_*` columns.
   - `data/full_dataset_run_50/*/windows/*.parquet` (`15` cols) predates both $\Delta P$ grounding and `inlet_`/`outlet_` renaming (`inlet_*`/`outlet_*`, horizon 360 steps).
2. **`net_boundary_flow_kg_s` leaks prescribed inputs into `future_responses` (`:357-360`):** Because `response_cols` takes every column in `target_df` *except* `["inlet_flow_kg_s", "outlet_flow_kg_s", "inlet_temperature_K", "outlet_temperature_K"]`, `net_boundary_flow_kg_s` ($= \dot{m}_{\text{in}} - \dot{m}_{\text{out}}$) lands in `"future_responses"`, even though both of its summands are already given in `"future_prescribed_inputs"`. Select target columns explicitly in your `DataLoader` rather than taking all `"future_responses"` columns blindly.
3. **Boundary-Condition Mode Asymmetry in `"future_prescribed_inputs"` (`:344`):** `save_windows` hardcodes flows (`inlet_flow_kg_s`, `outlet_flow_kg_s`) and temperatures as prescribed future inputs and pressures as responses. In scenarios where inlet or outlet *flow* is the solved response to a prescribed pressure BC (or vice-versa — typically inlet flow + outlet pressure are prescribed in Phase 1, meaning `outlet_flow_kg_s` is actually a physical solver output during transients, or `outlet_flow_kg_s` + `inlet_flow_kg_s` are scheduled while both pressures respond), double-check which BCs were prescribed in Phase 1 before feeding both future flows as known controls.
4. **Overshoot of `target_times` by one step (`:148`):** `np.arange(t_min, t_max + dt, dt)` appends an extra grid point at `t_max + dt` whenever `(t_max - t_min)` is an exact integer multiple of `dt` (e.g. `t_min=0, t_max=122400, dt=60` produces `t=122460`), duplicating the final state via `merge_asof(..., direction="backward")` and allowing one extra window whose last target step is held constant for 60 s past `t_max`.
5. **Lexicographic sort of `P_node_*` (`:69`):** `sorted([c for c in df.columns if c.startswith("P_node_")])` orders `P_node_0, P_node_1, P_node_10, P_node_11, ..., P_node_2, ...`. Sort spatially by `int(col.split("_")[-1])` before reshaping to a 1D spatial grid `[B, T, N_nodes]`.
6. **`os.makedirs(os.path.dirname("foo.parquet"))` fails on bare filenames (`:313`):** Passing an unqualified filename without a directory prefix makes `os.path.dirname(output_path) == ""`, raising `FileNotFoundError`. Always pass a path with a parent directory or `Path`.
7. **Classification uses `delta_inlet_pressure_Pa` exclusively when present (`:241-248`):** A pure outlet-side pressure transient whose inlet pressure stays within 0.5 bar and flow stays within 5 kg/s can be classified `"steady_state"` because `delta_outlet_pressure_Pa` is only checked as an `elif` fallback when `delta_inlet_pressure_Pa` is missing.

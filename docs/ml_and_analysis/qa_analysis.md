---
id: REF-ML-QA-ANALYSIS
title: "Dataset QA Analysis (data_generation/analysis/qa_analysis.py)"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/benchmark
  - pipetwin/architecture
aliases:
  - "Dataset QA Analysis"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/analysis/qa_analysis.py"
---

# Dataset QA Analysis (`data_generation/analysis/qa_analysis.py`)

Automated 10-stage quality assurance suite for synthetic pipeline datasets. Evaluates structural integrity, numerical finiteness, physical envelope bounds, temporal monotonicity, trapezoidal mass conservation, cross-split leakage, window temporal ordering, operating-point diversity, steady/transient class balance, and persistence-forecast baseline difficulty, writing a machine-readable `qa_report.json` verdict.

- **Source file**: [`data_generation/analysis/qa_analysis.py`](../../data_generation/analysis/qa_analysis.py) (754 lines)
- **Related modules**: [`ml_prep.md`](ml_prep.md), [`windows.md`](windows.md), [`coverage.md`](coverage.md), [`dashboard.md`](dashboard.md)

---

## 1. CLI Usage & Entry Points

```bash
./venv/bin/python -m data_generation.analysis.qa_analysis \
    --dataset <dataset_dir> \
    [--max-load N] \
    [--output <output_dir>]
```

> [!NOTE]
> Module docstring typo (`qa_analysis.py:8`): the file header states `python -m data_generation.qa_analysis --dataset ...`, which fails with `ModuleNotFoundError`. The module lives under `data_generation.analysis.qa_analysis`.

> [!CAUTION]
> **Runtime blocker in `./venv` (`qa_analysis.py:73, 83`)**: `load_manifest` and `load_trajectory` explicitly pass `engine="fastparquet"` to `pd.read_parquet(...)`, whereas `fastparquet` is neither listed in [`requirements.txt`](../../requirements.txt) nor installed in `./venv` (the repo standardizes on `pyarrow`). Running the CLI in `./venv` without installing `fastparquet` raises `ImportError: Import fastparquet failed` at step `[1/10]`. See [§7](#7-known-bugs--gotchas) for details and a read-only Python workaround.

### CLI Arguments (`main`, `qa_analysis.py:734-750`)

| Flag | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `--dataset` | `str` | **Yes** | — | Dataset directory containing `manifest.parquet` (`dataset_dir`) |
| `--max-load` | `int` | No | `None` | Cap on the number of `ACCEPTED` trajectories loaded from the head of the manifest |
| `--output` | `str` | No | `<dataset_dir>/qa` | Directory where `qa_report.json` is written (`mkdir(parents=True, exist_ok=True)`) |

---

## 2. Module Constants & Physical Thresholds (`qa_analysis.py:25-47`)

| Constant | Line | Value | Equivalent | Used In | Meaning |
|---|---|---|---|---|---|
| `PRESSURE_MIN_PA` | `:25` | `1_000_000.0` | $10.0\text{ bar abs}$ ($1\text{ MPa}$) | `check_pressure_range` | Minimum allowable inlet/outlet pressure |
| `PRESSURE_MAX_PA` | `:26` | `10_000_000.0` | $100.0\text{ bar abs}$ ($10\text{ MPa}$) | `check_pressure_range` | Maximum allowable inlet/outlet pressure |
| `FLOW_MIN_KG_S` | `:27` | `-50.0` | $-50\text{ kg/s}$ | `check_flow_range` | Minimum allowable boundary mass flow (permits slight reverse flow) |
| `FLOW_MAX_KG_S` | `:28` | `500.0` | $500\text{ kg/s}$ | `check_flow_range` | Maximum allowable boundary mass flow |
| `LINEPACK_MIN_KG` | `:29` | `5_000_000.0` | $5\,000\text{ tonnes}$ | **Unused** (dead constant!) | Intended lower bound; `check_linepack` (`:240`) checks `< 0` instead |
| `LINEPACK_MAX_KG` | `:30` | `50_000_000.0` | $50\,000\text{ tonnes}$ | `check_linepack` | Maximum allowable total pipeline gas inventory |
| `EXPECTED_COLUMNS` | `:32-41` | 8 strings | `time_s`, `inlet_pressure_Pa`, `inlet_flow_kg_s`, `inlet_temperature_K`, `outlet_pressure_Pa`, `outlet_flow_kg_s`, `outlet_temperature_K`, `linepack_kg` | `check_schema_consistency` | Mandatory columns in every trajectory Parquet |
| `STEADY_STATE_PRESSURE_STD_MAX_PA` | `:43` | `50_000.0` | $0.5\text{ bar}$ | `check_steady_state` | Max sample std of inlet/outlet pressure during warmup |
| `STEADY_STATE_FLOW_STD_MAX_KG_S` | `:44` | `0.5` | $0.5\text{ kg/s}$ | `check_steady_state` | Max sample std of inlet/outlet flow during warmup |
| `STEADY_STATE_WINDOW_S` | `:45` | `1800.0` | $30\text{ min}$ | `check_steady_state` | Initial warmup window $t \le 1800\text{ s}$ |
| `MASS_BALANCE_MAX_RELATIVE_ERROR` | `:46` | `0.05` | $5\%$ | `check_mass_balance` | Max relative discrepancy between $\Delta\text{LP}$ and integrated net flow |
| `MAX_PRESSURE_JUMP_PA` | `:47` | `500_000.0` | $5.0\text{ bar}$ | `check_pressure_jumps` | Max single-step $|\Delta P|$ between consecutive trajectory rows |

Additional inline thresholds hardcoded inside check/analysis functions:
- **Reverse pressure gradient tolerance** (`check_cross_var`, `:364-365`): flags scenario if $P_{\text{inlet}} < P_{\text{outlet}} - 100\,000\text{ Pa}$ ($1\text{ bar}$) for $> 10\%$ (`0.1`) of rows.
- **Window sampling cap** (`check_windows`, `:424, 437`): inspects at most `3` window Parquet files per split and at most `2` `window_id`s per file.
- **Steady vs. transient timestep threshold** (`analyze_balance`, `:502-512`): a row is counted steady if $|\nabla P_{\text{inlet}}| < 1000.0\text{ Pa/step}$ ($0.01\text{ bar/step}$); `warning_imbalanced = True` if `steady_frac > 0.95`.
- **Persistence baseline horizon** (`analyze_baseline`, `:519, 524`): default `horizon=360` solver steps, starting at index `10` with stride `horizon`.

---

## 3. Severity Levels & Verdict Logic (`qa_analysis.py:50-66, 682-701`)

### `CheckResult` Class (`qa_analysis.py:50`)

```python
class CheckResult:
    def __init__(self, name, passed, severity="P2", count=0, details="", data=None)
    def to_dict(self) -> dict
```

| Attribute | Type | Default | Included in `to_dict()`? | Meaning |
|---|---|---|---|---|
| `name` | `str` | *(required)* | Yes | Unique check identifier (key in `results["checks"]`) |
| `passed` | `bool` | *(required)* | Yes | `True` if check succeeded with zero violations |
| `severity` | `str` | `"P2"` | Yes | Priority tier: `"P0"`, `"P1"`, or `"P2"` |
| `count` | `int` | `0` | Yes | Number of offending columns, files, or scenarios |
| `details` | `str` | `""` | Yes | Human-readable summary string |
| `data` | `Any` | `None` | **No** | Extra payload (only populated by `check_mass_balance`, stored separately at `results["mass_balance"]`) |

### Verdict State Machine (`run_qa`, `qa_analysis.py:622-624, 686-701`)

| Severity / Condition | Bucket when `passed == False` | Resulting `results["status"]` |
|---|---|---|
| `len(trajectories) == 0` (`:622`) | Early return before checks 4–10 | `"FATAL"` |
| Any `"P0"` check fails (`:695`) | Appended to `results["failures"]` | `"NOT_TRAINING_READY"` |
| No `"P0"` fails, but $\ge 1$ `"P1"` fails **or** $\ge 1$ `"P2"` fails (`:697`) | `"P1"` → `results["failures"]`; `"P2"` → `results["warnings"]` | `"TRAINING_READY_WITH_WARNINGS"` |
| Every check passes (`:700`) | Both lists empty | `"TRAINING_READY"` |

---

## 4. Reference of All Checks, Loaders & Analyzers

### Summary Table of All 19 Possible `CheckResult` Entries

*(18 checks run unconditionally; `valid_splits` runs only when `"split"` is present in `manifest.parquet`.)*

| # | Check `name` | Function (`def` line) | Severity | Pass Criterion |
|---|---|---|---|---|
| 1 | `manifest_schema` | `check_manifest_integrity` (`:104`) | `P0` | `scenario_id`, `status`, `output_path`, `scenario_family`, `seed` all in `manifest.columns` |
| 2 | `unique_scenario_ids` | `check_manifest_integrity` (`:104`) | `P0` | `manifest["scenario_id"].nunique() == len(manifest)` |
| 3 | `valid_splits` *(conditional)* | `check_manifest_integrity` (`:104`) | `P0` | For `ACCEPTED` rows (if `"split"` col exists), all values $\in \{\text{"train"}, \text{"validation"}, \text{"test"}\}$ |
| 4 | `file_existence` | `check_file_existence` (`:142`) | `P0` | Every `ACCEPTED` row's `output_path` exists (as-is or under `dataset_dir`) |
| 5 | `schema_consistency` | `check_schema_consistency` (`:161`) | `P0` | Every loaded trajectory has all 8 `EXPECTED_COLUMNS` |
| 6 | `no_nan` | `check_nan_inf` (`:179`) | `P0` | Zero `NaN` values across numeric columns of all trajectories |
| 7 | `no_inf` | `check_nan_inf` (`:179`) | `P0` | Zero $\pm\infty$ values across numeric columns of all trajectories |
| 8 | `pressure_range` | `check_pressure_range` (`:205`) | `P1` | Inlet & outlet pressure within $[10^6, 10^7]\text{ Pa}$ ($10\text{–}100\text{ bar}$) |
| 9 | `flow_range` | `check_flow_range` (`:222`) | `P1` | Inlet & outlet flow within $[-50, 500]\text{ kg/s}$ |
| 10 | `linepack_valid` | `check_linepack` (`:235`) | `P0` | `linepack_kg` has no `NaN`, $\min \ge 0$, and $\max \le 5\times 10^7\text{ kg}$ |
| 11 | `time_monotonic` | `check_time_monotonic` (`:252`) | `P0` | $\Delta t_k = t_{k+1} - t_k > 0$ strictly for all consecutive rows |
| 12 | `pressure_jumps` | `check_pressure_jumps` (`:268`) | `P1` | $\max_k |P_{k+1} - P_k| \le 500\,000\text{ Pa}$ ($5\text{ bar}$) for inlet and outlet |
| 13 | `steady_state` | `check_steady_state` (`:288`) | `P1` | $\ge 2$ rows in $t \le 1800\text{ s}$, with $\sigma_P \le 50\,000\text{ Pa}$ and $\sigma_Q \le 0.5\text{ kg/s}$ |
| 14 | `mass_balance` | `check_mass_balance` (`:314`) | `P1` | Relative mass conservation error $\varepsilon_{\text{rel}} \le 0.05$ ($5\%$) |
| 15 | `cross_variable` | `check_cross_var` (`:358`) | `P2` | Fraction of timesteps with $P_{\text{in}} < P_{\text{out}} - 1\text{ bar}$ is $\le 0.10$ |
| 16 | `no_seed_dups` | Inline in `run_qa` (`:650-660`) | `P2` | `len(accepted) == accepted["seed"].nunique()` |
| 17 | `no_split_leakage` | `check_split_leakage` (`:379`) | `P0` | Each `ACCEPTED` `scenario_id` maps to at most 1 unique `split` (vacuously `True` if no `split` col) |
| 18 | `normalization_exists` | `check_normalization` (`:396`) | `P1` | `<dataset_dir>/metadata/normalization.json` exists, parses as JSON, and is non-empty |
| 19 | `window_integrity` | `check_windows` (`:418`) | `P0` | Sampled window files have all 3 partitions and `history.time_s.max() < future_responses.time_s.min()` |

---

### Data Loaders (`qa_analysis.py:69-98`)

#### `load_manifest(dataset_dir)` (`qa_analysis.py:69`)
- **Parameters**: `dataset_dir` (`Path`) — root folder containing `manifest.parquet`.
- **Returns**: `pd.DataFrame`. Raises `FileNotFoundError` (`:72`) if `<dataset_dir>/manifest.parquet` is missing. Reads with `engine="fastparquet"` (`:73`).

#### `load_trajectory(path, dataset_dir)` (`qa_analysis.py:76`)
- **Parameters**: `path` (`Path`, from manifest `output_path`), `dataset_dir` (`Path`).
- **Returns**: `pd.DataFrame | None`. If `path` is relative and does not exist relative to CWD, falls back to `dataset_dir / path` (`:77-79`). Returns `None` if missing or unreadable (prints `WARNING`, `:85`).

#### `load_all_trajectories(manifest, dataset_dir, max_load=None)` (`qa_analysis.py:89`)
- **Parameters**: `manifest` (`pd.DataFrame`), `dataset_dir` (`Path`), `max_load` (`Optional[int] = None`).
- **Returns**: `Dict[str, pd.DataFrame]` mapping `scenario_id -> trajectory_df` for `ACCEPTED` rows (sliced via `.head(max_load)` when `max_load` is truthy).

---

### Detailed Check & Analysis Function Specifications

#### `check_manifest_integrity(manifest)` (`qa_analysis.py:104`)
- **Parameters**: `manifest` (`pd.DataFrame`).
- **Returns**: `List[CheckResult]` (2 results, or 3 if `"split"` is in `accepted.columns`).
- **Algorithm**: verifies presence of 5 required columns (`manifest_schema`, `P0`), uniqueness of `scenario_id` (`unique_scenario_ids`, `P0`), and that `accepted["split"]` contains only `{"train", "validation", "test"}` (`valid_splits`, `P0`).

#### `check_file_existence(manifest, dataset_dir)` (`qa_analysis.py:142`)
- **Parameters**: `manifest` (`pd.DataFrame`), `dataset_dir` (`Path`).
- **Returns**: `CheckResult` (`"file_existence"`, `P0`). Counts missing `output_path` files among `ACCEPTED` rows.

#### `check_schema_consistency(trajectories)` (`qa_analysis.py:161`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `CheckResult` (`"schema_consistency"`, `P0`). Counts trajectories missing $\ge 1$ column from `EXPECTED_COLUMNS`.

#### `check_nan_inf(trajectories)` (`qa_analysis.py:179`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `Tuple[CheckResult, CheckResult]` — `("no_nan", P0)` and `("no_inf", P0)`, scanning `df.select_dtypes(include=[np.number])`.

#### `check_pressure_range(trajectories)` (`qa_analysis.py:205`) & `check_flow_range(trajectories)` (`qa_analysis.py:222`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `CheckResult` (`P1`). Note that `count` counts **(scenario, column) pairs** out of bounds (up to 2 violations per scenario if both inlet and outlet violate bounds).

#### `check_linepack(trajectories)` (`qa_analysis.py:235`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `CheckResult` (`"linepack_valid"`, `P0`). Flags scenarios where `linepack_kg` has `< 0`, `> 50_000_000.0`, or `NaN`. (`LINEPACK_MIN_KG = 5_000_000.0` at `:29` is ignored.)

#### `check_time_monotonic(trajectories)` (`qa_analysis.py:252`) & `check_pressure_jumps(trajectories)` (`qa_analysis.py:268`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `CheckResult` (`"time_monotonic"` `P0`; `"pressure_jumps"` `P1`). `check_time_monotonic` checks `np.any(np.diff(df["time_s"].values) <= 0)`. `check_pressure_jumps` checks `np.abs(np.diff(df[c].values)).max() > 500_000.0` on raw solver output steps (not normalized by $\Delta t$).

#### `check_steady_state(trajectories)` (`qa_analysis.py:288`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `CheckResult` (`"steady_state"`, `P1`).
- **Algorithm**: filters warmup slice $w = \{t : t \le 1800\text{ s}\}$. Records a violation if $|w| < 2$, or if pandas sample standard deviation `w[col].std()` exceeds $50\,000\text{ Pa}$ (`inlet_pressure_Pa`, `outlet_pressure_Pa`) or $0.5\text{ kg/s}$ (`inlet_flow_kg_s`, `outlet_flow_kg_s`).

#### `check_mass_balance(trajectories)` (`qa_analysis.py:314`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `Tuple[CheckResult, Dict[str, float]]` — `("mass_balance", P1)` and summary `stats` (`mean`, `max`, `median`, `p95`, `n_violations`, `n_checked`).
- **Equations** (`qa_analysis.py:320-331`):
  For each trajectory with timestamps $t_0, \dots, t_{N-1}$, linepack $\text{LP}(t)$, and net boundary flow $q_{\text{net}}(t) = \dot{m}_{\text{in}}(t) - \dot{m}_{\text{out}}(t)$:
  $$\Delta M_{\text{stored}} = \text{LP}(t_{N-1}) - \text{LP}(t_0)$$
  $$\Delta M_{\text{flow}} = \sum_{k=0}^{N-2} \frac{q_{\text{net}}(t_k) + q_{\text{net}}(t_{k+1})}{2}\,(t_{k+1} - t_k)$$
  $$\varepsilon_{\text{rel}} = \frac{\left|\Delta M_{\text{stored}} - \Delta M_{\text{flow}}\right|}{\max\!\left(\left|\Delta M_{\text{stored}}\right|,\; \left|\Delta M_{\text{flow}}\right|,\; 1.0\text{ kg}\right)}$$
  Flags a violation when $\varepsilon_{\text{rel}} > 0.05$.

#### `check_cross_var(trajectories)` (`qa_analysis.py:358`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`).
- **Returns**: `CheckResult` (`"cross_variable"`, `P2`). Computes fraction of timesteps where $P_{\text{inlet}} < P_{\text{outlet}} - 10^5\text{ Pa}$; flags if $> 0.1$.

#### `check_split_leakage(manifest)` (`qa_analysis.py:379`), `check_normalization(dataset_dir)` (`qa_analysis.py:396`), `check_windows(dataset_dir, manifest)` (`qa_analysis.py:418`)
- **`check_split_leakage`**: groups `ACCEPTED` rows by `scenario_id` and checks `split.nunique() <= 1` (`P0`). Passes vacuously if `"split"` is not in `manifest.columns`.
- **`check_normalization`**: checks `<dataset_dir>/metadata/normalization.json` is present and non-empty (`P1`).
- **`check_windows`**: loops `split` in `["train", "validation", "test"]`, inspects up to 3 `*.parquet` files in `<dataset_dir>/<split>/windows` using default `pd.read_parquet(wf)` (`pyarrow`), checks `{"history", "future_prescribed_inputs", "future_responses"} <= set(wdf["partition"].unique())`, and for up to 2 `window_id`s checks strict temporal ordering:
  $$\max_{t \in \text{history}} t < \min_{t \in \text{future\_responses}} t$$
  *(Note: if no `<split>/windows` directories exist under `dataset_dir`, `checked == 0` and the check passes vacuously with `"Checked 0. OK"`.)*

#### `analyze_diversity(manifest, trajectories)` (`qa_analysis.py:458`)
- **Returns**: `dict` with `event_families`, `history_patterns`, `splits`, `family_per_split` (if `split` present), and `t=0` operating-point distributions (`min`, `max`, `mean`, `std`) for `init_P_bar` (`inlet_pressure_Pa.iloc[0] / 1e5`), `init_Qinlet`, and `init_Qoutlet`.

#### `analyze_balance(trajectories)` (`qa_analysis.py:496`)
- **Returns**: `dict` `{total, steady, transient, steady_frac, warning_imbalanced}`. Computes discrete difference `dp = np.abs(np.gradient(df["inlet_pressure_Pa"].values))` (`:502`) and classifies steps with `dp < 1000.0` Pa as steady.

#### `analyze_baseline(trajectories, horizon=360)` (`qa_analysis.py:519`)
- **Parameters**: `trajectories` (`Dict[str, pd.DataFrame]`), `horizon` (`int = 360`, in raw solver row steps).
- **Returns**: `dict` with `pressure_persistence_MAE_bar`, `pressure_persistence_p95_bar`, `linepack_persistence_MAE_tonnes`, `linepack_persistence_p95_tonnes`.
- **Equation**: At anchor indices $i \in \{10, 10 + H, 10 + 2H, \dots\}$ with $i + H < N$, evaluates naive constant-persistence error over the next $H = 360$ rows:
  $$\text{MAE}_i(y) = \frac{1}{H}\sum_{k=1}^{H} \left|y_{i+k} - y_i\right|$$
  Averages $\text{MAE}_i$ across both `inlet_pressure_Pa` and `outlet_pressure_Pa` ($\div 10^5 \to \text{bar}$) and across `linepack_kg` ($\div 10^3 \to \text{tonnes}$).

#### `compute_stats(trajectories)` (`qa_analysis.py:553`)
- **Returns**: `Dict[str, Dict[str, float]]` — global `min`, `max`, `mean`, `std` (population `np.ndarray.std`, `ddof=0`), `p05`, `p95` across concatenated non-null arrays for the 7 physical columns in `EXPECTED_COLUMNS` (excluding `time_s`).

#### `run_qa(dataset_dir, max_load=None)` (`qa_analysis.py:587`)
- **Parameters**: `dataset_dir` (`Path`), `max_load` (`Optional[int] = None`).
- **Returns**: `Dict[str, Any]` — complete report dictionary serialized to `qa_report.json` by `main()`.

---

## 5. `qa_report.json` Output Schema

Written to `<output_dir>/qa_report.json` (`default: <dataset_dir>/qa/qa_report.json`, `qa_analysis.py:742-749`):

```json
{
  "dataset_path": "test_dataset_full_state",
  "scenario_count": 1,
  "accepted": 1,
  "rejected": 0,
  "reject_reasons": { "<reason_str>": 3 },
  "loaded": 1,
  "status": "TRAINING_READY | TRAINING_READY_WITH_WARNINGS | NOT_TRAINING_READY | FATAL",
  "checks": {
    "<check_name>": {
      "name": "<check_name>",
      "passed": true,
      "severity": "P0 | P1 | P2",
      "count": 0,
      "details": "OK"
    }
  },
  "failures": [
    { "check": "<P0_or_P1_name>", "severity": "P0 | P1", "details": "..." }
  ],
  "warnings": [
    { "check": "<P2_name>", "severity": "P2", "details": "..." }
  ],
  "mass_balance": {
    "mean": 0.012, "max": 0.041, "median": 0.010, "p95": 0.035,
    "n_violations": 0, "n_checked": 1
  },
  "diversity": {
    "event_families": { "maintenance_intervention": 1 },
    "history_patterns": { "stable": 1 },
    "splits": {},
    "family_per_split": { "train": {}, "validation": {}, "test": {} },
    "init_P_bar": { "min": 73.03, "max": 73.03, "mean": 73.03, "std": 0.0 },
    "init_Qinlet": { "min": 269.26, "max": 269.26, "mean": 269.26, "std": 0.0 },
    "init_Qoutlet": { "min": 269.26, "max": 269.26, "mean": 269.26, "std": 0.0 }
  },
  "balance": {
    "total": 23151, "steady": 22783, "transient": 368,
    "steady_frac": 0.9841, "warning_imbalanced": true
  },
  "statistics": {
    "inlet_pressure_Pa": { "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "p05": 0.0, "p95": 0.0 }
  },
  "baseline": {
    "pressure_persistence_MAE_bar": 0.0827,
    "pressure_persistence_p95_bar": 0.3475,
    "linepack_persistence_MAE_tonnes": 0.0012,
    "linepack_persistence_p95_tonnes": 0.0109
  }
}
```

*(Note: `"reject_reasons"` is omitted when `rejected == 0` or `"reason"` is absent; `"family_per_split"` is omitted when `"split"` is absent; sections 4–10 are omitted when `status == "FATAL"`.)*

---

## 6. Worked Read-Only Snippet (`./venv/bin/python`)

Because `./venv` installs `pyarrow` rather than `fastparquet`, override `engine` in memory to execute `run_qa` read-only and save to `/tmp`:

```bash
./venv/bin/python -c '
import json, pandas as pd
from pathlib import Path
orig = pd.read_parquet
pd.read_parquet = lambda p, *a, **kw: orig(p)  # route fastparquet calls to pyarrow
from data_generation.analysis.qa_analysis import run_qa

res = run_qa(Path("test_dataset_full_state"))
Path("/tmp/qa_report.json").write_text(json.dumps(res, indent=2, default=str))
print("Verdict:", res["status"])
'
```

Verified output on `test_dataset_full_state`: `VERDICT: TRAINING_READY_WITH_WARNINGS (16/18 passed)` — `mass_balance` (`P1`, false positive on balanced recovery) and `normalization_exists` (`P1`, lives under `ml_ready/metadata/`) fail.

---

## 7. Known Bugs & Gotchas

1. **Hardcoded `engine="fastparquet"` crashes in `./venv` (`qa_analysis.py:73, 83`)**:
   `load_manifest` and `load_trajectory` require `fastparquet`, whereas `check_windows` (`:426`) uses default `pyarrow`. `fastparquet` is absent from `requirements.txt` and `./venv`.
2. **Phase 1 vs. Phase 2 directory layout mismatch (`qa_analysis.py:70, 397, 421`)**:
   `qa_analysis.py` assumes a single flat root containing **all three** of:
   - `<dataset_dir>/manifest.parquet` (`:70`)
   - `<dataset_dir>/metadata/normalization.json` (`:397`)
   - `<dataset_dir>/{train,validation,test}/windows/*.parquet` (`:421`)
   Current `prepare-ml` writes Phase 2 outputs into `<raw>/ml_ready/` with `ml_manifest.parquet` (not `manifest.parquet`). Therefore:
   - Pointing `--dataset` at `<raw>/ml_ready` crashes immediately with `FileNotFoundError: Manifest not found: .../ml_ready/manifest.parquet`.
   - Pointing `--dataset` at `<raw>` always fails `normalization_exists` (`P1`) and silently skips `check_windows` (`Checked 0. OK`) and `check_split_leakage` (`OK (no split column)`).
3. **False-positive `mass_balance` failure on cyclic / steady-return scenarios (`qa_analysis.py:326-330`)**:
   The denominator `ref = max(abs(d_stored), abs(d_flow), 1.0)` normalizes by net storage change over the full run rather than total linepack ($\sim 2.77 \times 10^7\text{ kg}$) or total throughput ($\int \dot{m}_{\text{in}}\,dt$). On scenarios that return to their initial steady state (e.g. `test_dataset_full_state`'s `maintenance_intervention`), both `d_stored` and `d_flow` are $\sim 2\text{ kg}$, so a $2\text{ kg}$ quadrature residual produces `rel = 100.09%` (`> 5%`), failing `mass_balance`.
4. **Dead constant `LINEPACK_MIN_KG` (`qa_analysis.py:29, 240`)**:
   `LINEPACK_MIN_KG = 5_000_000.0` is never referenced; `check_linepack` tests `df["linepack_kg"].min() < 0` instead.
5. **Uncaught `KeyError` in `analyze_diversity` on legacy schemas (`qa_analysis.py:478-480`)**:
   Even though `check_schema_consistency` gracefully flags missing `inlet_pressure_Pa` on legacy `inlet_*/outlet_*` datasets (such as `data/full_dataset_run_50`), `analyze_diversity` unconditionally accesses `df["inlet_pressure_Pa"].iloc[0]`, crashing `run_qa` at step `[9/10]` before `qa_report.json` is written.
6. **Variable-dt sensitivity in `pressure_jumps`, `analyze_balance`, and `analyze_baseline` (`qa_analysis.py:273, 502, 524`)**:
   All three operate on raw solver row indices rather than physical time `time_s`, so changing solver output cadence changes jump thresholds, `dp < 1000` steady fractions, and the physical duration of `horizon=360` steps.

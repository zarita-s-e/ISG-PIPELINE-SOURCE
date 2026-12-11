---
id: REF-ML-EXTRACT-STATS
title: "Window & Family Statistics Utility (extract_stats.py)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Extract Stats Utility"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "archive/legacy_scripts/extract_stats.py"
  - "data_generation/tests/test_ml_and_analysis.py"
---

# Window & Family Statistics Utility (`extract_stats.py`)

128-line repository-root CLI and library utility that inspects a Phase 2 ML dataset (`ml_manifest.parquet` + partitioned `*/windows/*_windows.parquet` files) and reports scenario family distributions, unique sliding-window counts (`window_id`), total long-table row counts, and the Parquet column schema.

- **Source file**: `extract_stats.py` (128 lines)
- **Automated tests**: [`data_generation/tests/test_ml_and_analysis.py`](../../data_generation/tests/test_ml_and_analysis.py) (`test_prepare_ml_end_to_end_and_extract_stats`)
- **Related modules**: [`ml_prep.md`](ml_prep.md), [`windows.md`](windows.md), [`generate_report.md`](generate_report.md), [`dashboard.md`](dashboard.md)

---

## 1. CLI Usage & Expected Disk Inputs

```bash
# Default lookup path (./dataset_output_ml); exits cleanly with guidance if absent
./venv/bin/python extract_stats.py

# Inspect any Phase 2 ML output directory (e.g. <raw_dir>/ml_ready)
./venv/bin/python extract_stats.py --ml-dir <path_to_ml_ready>
```

| CLI Flag | Type | Default | Description |
|---|---|---|---|
| `--ml-dir` | `str` | `"dataset_output_ml"` | Path to a Phase 2 ML dataset directory containing `ml_manifest.parquet` and `<split>/windows/*_windows.parquet` (`extract_stats.py:87-92`). |

### Disk Inputs Read (`extract_stats.py:16, 32`)

| Path Pattern | Expected Format |
|---|---|
| `<ml_dir>/ml_manifest.parquet` | Phase 2 ML manifest (27 columns) containing `"scenario_id"` and `"scenario_family"`. |
| `<ml_dir>/*/windows/*.parquet` | Partitioned long-format window Parquet files (`<scenario_id>_windows.parquet`) written by [`save_windows`](windows.md). |

The script is strictly **read-only** and writes only to `stdout`. If `<ml_dir>/ml_manifest.parquet` does not exist when invoked via `main()`, it prints an informational message and exits with return code `0` (`extract_stats.py:97-102`).

---

## 2. Public API Reference

### 2.1 `compute_ml_stats` (`extract_stats.py:13-80`)

```python
def compute_ml_stats(ml_dir: Union[str, Path]) -> Dict[str, Any]
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `ml_dir` | `str \| Path` | *required* | Root directory of a Phase 2 ML dataset. Raises `FileNotFoundError` (`:17-18`) if `<ml_dir>/ml_manifest.parquet` is missing. |

**Algorithm (`extract_stats.py:15-80`):**
1. Loads `<ml_dir>/ml_manifest.parquet` via `pd.read_parquet` (`:20`), computing `manifest_families` (`df["scenario_family"].value_counts().to_dict()`, `:21-25`) and `id_to_family` (`:26-30`).
2. Enumerates `sorted(ml_path.glob("*/windows/*.parquet"))` (`:32`) using `pathlib.Path` for cross-platform path handling.
3. For each window file (`:42-69`):
   - Extracts `split = w_file.parent.parent.name` (`:43`).
   - Strips the `"_windows.parquet"` suffix (`fname[: -len("_windows.parquet")]`, `:45-48`) so `scenario_id` matches `ml_manifest.parquet` accurately (falling back to `w_file.stem` if no `_windows` suffix is present).
   - Resolves `family = id_to_family.get(scenario_id, "unknown")` (`:50`).
   - Computes both `n_rows = int(len(wdf))` (`:53`) and unique sliding-window count `n_windows = int(wdf["window_id"].nunique())` (`:54-58`, falling back to `n_rows` if `"window_id"` is absent).
   - Accumulates `total_windows`, `total_rows`, `windows_by_family`, `windows_by_split`, `rows_by_family`, and `rows_by_split` (`:60-65`).
   - Captures `window_schema = [(col, str(dtype)) for col, dtype in wdf.dtypes.items()]` from the first non-empty file (`:67-68`).

**Returned Dictionary Keys (`extract_stats.py:70-80`):**

| Key | Type | Description |
|---|---|---|
| `"ml_dir"` | `str` | Stringified path to the inspected ML directory. |
| `"manifest_families"` | `Dict[str, int]` | Scenario count per `scenario_family` in `ml_manifest.parquet`. |
| `"total_windows"` | `int` | Sum of unique `window_id` values across all split window files. |
| `"total_rows"` | `int` | Total concatenated Parquet rows across all partitions (`history`, `future_prescribed_inputs`, `future_responses`). |
| `"windows_by_family"` | `Dict[str, int]` | Unique sliding-window count grouped by `scenario_family`. |
| `"windows_by_split"` | `Dict[str, int]` | Unique sliding-window count grouped by split (`train`, `validation`, `test`). |
| `"rows_by_family"` | `Dict[str, int]` | Long-format row count grouped by `scenario_family`. |
| `"rows_by_split"` | `Dict[str, int]` | Long-format row count grouped by split. |
| `"window_schema"` | `List[Tuple[str, str]] \| None` | Ordered `(column_name, dtype_str)` pairs from the first window Parquet file (`22` columns for standard boundary-only datasets), or `None` if no window files exist. |

---

### 2.2 `main` (`extract_stats.py:83-124`)

```python
def main(argv: Optional[List[str]] = None) -> int
```

CLI entry point supporting programmatic argument injection (`argv`) in unit tests. Parses `--ml-dir`, checks for `ml_manifest.parquet` (returning `0` with a helpful message if missing), calls `compute_ml_stats(ml_path)`, prints formatted `--- Family Stats ---`, `--- Window Stats ---`, and `--- Window Schema ---` sections, and returns `0`.

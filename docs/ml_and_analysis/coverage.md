---
id: REF-ML-COVERAGE
title: "data_generation.ml_prep.coverage — Dataset Coverage & Acceptance Analytics"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "ML Prep Coverage"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/ml_prep/coverage.py"
---

# `data_generation.ml_prep.coverage` — Dataset Coverage & Acceptance Analytics

**Source:** [coverage.py](../../data_generation/ml_prep/coverage.py) (56 lines)  
**CLI entry point:** `python -m data_generation coverage --dataset <dir>` $\to$ `cmd_coverage` ([cli.py:345-355](../../data_generation/cli.py#L345-L355), parser `:449-452`)  
**Related modules:** [ml_prep.md](ml_prep.md), [qa_analysis.md](qa_analysis.md)

---

## 1. Purpose

`coverage.py` summarizes a generated dataset's acceptance rate, scenario-family balance, history-pattern balance, split counts, and normalization distributions from `manifest.parquet` (via `ManifestManager`) and writes `<dataset>/metadata/coverage.json`.

---

## 2. Public Functions

### 2.1 `compute_coverage_report` (`coverage.py:16-50`)

```python
def compute_coverage_report(manifest: ManifestManager) -> Dict[str, Any]
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `manifest` | `ManifestManager` ([manifest.py:21](../../data_generation/simulation/manifest.py#L21)) | — | *required* | Ledger wrapper pointing at `<dataset>/manifest.parquet`. |

**Returns:** `Dict[str, Any]` with one of three shapes:

1. **Empty or missing manifest (`df.empty`, `:20-22`):**
   ```json
   {"error": "No data"}
   ```
2. **Zero accepted scenarios (e.g. `test_dataset/metadata/coverage.json`, `:24-29`):**
   ```json
   {
     "total_cases": 3,
     "status_counts": {"REJECTED": 3}
   }
   ```
3. **One or more accepted scenarios (`len(accepted) > 0`, `:29-50`):**
   ```json
   {
     "total_cases": 50,
     "status_counts": {"ACCEPTED": 42, "REJECTED": 8},
     "accepted_cases": 42,
     "family_distribution": {"inlet_shutdown": 0.1428, "...": "..."},
     "history_distribution": {"steady": 0.25, "...": "..."},
     "split_distribution": {"train": 29, "validation": 7, "test": 6},
     "distributions": {
       "inlet_pressure_Pa": {"mean": 6657068.98, "std": 472779.98, "min": 6095645.37, "max": 7142588.25, "p05": 6185432.31, "p95": 7129715.49}
     }
   }
   ```
   - `family_distribution` and `history_distribution` are **normalized proportions** (`value_counts(normalize=True)`, sum to `1.0`).
   - `split_distribution` and `status_counts` are **raw integer counts** (`value_counts()`).
   - `distributions` is embedded only if `manifest.output_dir / "metadata" / "normalization.json"` exists and parses cleanly (`:42-48`; exceptions silently swallowed via `except Exception: pass`).

---

### 2.2 `save_coverage_report` (`coverage.py:53-55`)

```python
def save_coverage_report(report: Dict[str, Any], output_path: Path) -> None
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `report` | `Dict[str, Any]` | — | *required* | Dictionary returned by `compute_coverage_report`. |
| `output_path` | `Path \| str` | — | *required* | Destination JSON path (`cli.py:351` passes `output_dir / "metadata" / "coverage.json"`). Does **not** create parent directories (`mkdir`), relying on `metadata/` already existing from Phase 1. |

Writes JSON with `indent=2`.

---

## 3. CLI Usage

```bash
./venv/bin/python -m data_generation coverage --dataset <dataset_dir>
```

---

## 4. Known Bugs & Structural Mismatches

> [!WARNING]
> **`KeyError: 'split'` on Phase 1 raw datasets & missing `manifest.parquet` on Phase 2 `ml_ready/` datasets (`coverage.py:20, 39`):**
>
> 1. **Against a raw Phase 1 directory (e.g. `test_dataset_5`):** `<raw_dir>/manifest.parquet` has 24 columns ([manifest.py:51-76](../../data_generation/simulation/manifest.py#L51-L76)) and **no `split` column** (`split` is added only in Phase 2's `ml_manifest.parquet`). Whenever `len(accepted) > 0`, line `39` (`accepted["split"].value_counts().to_dict()`) crashes with `KeyError: 'split'`. Furthermore, `ManifestManager._load()` ([manifest.py:48](../../data_generation/simulation/manifest.py#L48)) hardcodes `engine="fastparquet"`, which fails in `./venv` unless `fastparquet` is installed. (`test_dataset/metadata/coverage.json` only succeeded historically because all 3 scenarios were `REJECTED`, skipping `if len(accepted) > 0:`.)
> 2. **Against a Phase 2 `ml_ready/` directory (e.g. `test_dataset_5/ml_ready`):** Phase 2 names the ledger `ml_manifest.parquet`, whereas `ManifestManager` looks for `manifest.parquet` (`manifest.py:34`). `manifest._load()` therefore returns an empty DataFrame and `compute_coverage_report` returns `{"error": "No data"}` — unless Phase 2 was run in-place (`--output <raw_dir>`, as in legacy `data/full_dataset_run_50`) AND `manifest.parquet` was manually overwritten with `ml_manifest.parquet`.
> 3. **`normalization.json` path mismatch (`:42`):** Looks at `<dataset_dir>/metadata/normalization.json`, whereas default `prepare-ml` writes `<dataset_dir>/ml_ready/metadata/normalization.json`.

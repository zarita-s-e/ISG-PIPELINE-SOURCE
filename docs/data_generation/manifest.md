---
id: REF-DG-MANIFEST
title: "data_generation/simulation/manifest.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Manifest"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/manifest.py"
---

# `data_generation/simulation/manifest.py`

Verified against `data_generation/simulation/manifest.py` (190 lines) and on-disk datasets (`test_dataset_full_state/manifest.parquet` and `data/full_dataset_run_50/manifest.parquet`).

---

## 1. Overview

`data_generation/simulation/manifest.py` manages `<output_dir>/manifest.parquet`, the dataset ledger recording every scenario simulation attempt, its validation verdict, execution telemetry, serialized schedule JSONs, and configuration hash. It serves three roles:

1. **Crash recovery / implicit resume:** `ManifestManager.is_completed(scenario_id)` lets `parallel.run_parallel` skip previously `ACCEPTED` scenarios.
2. **Dataset audit & reproducibility:** Stores exact per-scenario seeds, initial conditions, boundary schedules, worker host/PID, and `compute_config_hash(full_metadata)`.
3. **Phase-2 & analytics index:** Consumed by `cli.cmd_validate`, `cli.cmd_coverage` (`ml_prep/coverage.py`), `ml_prep/ml_prep.py`, and `analysis/*`.

---

## 2. Class & Function Reference

### 2.1 `ManifestManager` (`manifest.py:21-181`)

#### `__init__` (`lines 26-43`)

```python
class ManifestManager:
    def __init__(
        self,
        output_dir: Path,
        generator_version: str = "1.0.0",
        simulator_version: str = "unknown",
        config_hash: str = "",
    ) -> None:
```

| Parameter | Type | Default | CLI Value (`cli.py:300-305`) | Meaning |
|---|---|---|---|---|
| `output_dir` | `Path` | — | `Path(args.output)` | Dataset root directory; created immediately via `mkdir(parents=True, exist_ok=True)`. |
| `generator_version` | `str` | `"1.0.0"` | `"1.0.0"` | Recorded in every newly appended row's `generator_version` column. |
| `simulator_version` | `str` | `"unknown"` | `"PipeTwin_4.1"` | Recorded in every newly appended row's `simulator_version` column. |
| `config_hash` | `str` | `""` | `compute_config_hash(full_metadata)` | 32-hex-char MD5 digest recorded in `config_hash` column. |

Internal state attributes initialized in `__init__`:
- `self.manifest_path = output_dir / "manifest.parquet"`
- `self._cache: Optional[pd.DataFrame] = None` (lazy-loaded DataFrame)
- `self._pending_records: list[dict] = []` (in-memory write buffer)
- `self._completed_ids: Optional[set[str]] = None` (set of `ACCEPTED` `scenario_id`s)

---

#### `_load(self) -> pd.DataFrame` (`lines 44-85`)

Lazy-loads `manifest.parquet` into `self._cache` on first access:
1. If `self.manifest_path.exists()`: reads `pd.read_parquet(self.manifest_path, engine="fastparquet")` (`line 48`).
2. Else: creates an empty `pd.DataFrame` with all 24 canonical column names (`lines 50-77`).
3. Populates `self._completed_ids`: if `self._cache` is non-empty and contains `"status"`, sets `self._completed_ids = set(self._cache[self._cache["status"] == "ACCEPTED"]["scenario_id"].values)`, else `set()`.

---

#### `append(...)` (`lines 103-153`)

```python
def append(
    self,
    scenario: Scenario,
    val_result: ValidationResult,
    output_file: str,
    metadata: Dict[str, Any] = None,
) -> None:
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `scenario` | `Scenario` | — | Completed scenario (with steady-state-synchronized `initial_conditions`). |
| `val_result` | `ValidationResult` | — | QA firewall verdict (`status`, `reason`). |
| `output_file` | `str` | — | Path string to trajectory `.parquet` (`trajectories/...` or `rejected/trajectories/...`). |
| `metadata` | `Dict[str, Any]` | `None` | Optional dict merged via `record.update(metadata)`; `_worker_run` passes `generation_time_s`, `timestamp`, `hostname`, `worker_pid`. |

- Adds `scenario.scenario_id` to `self._completed_ids` iff `val_result.status == "ACCEPTED"` (`lines 146-147`).
- Appends `record` to `self._pending_records` and calls `self.flush()` automatically whenever `len(self._pending_records) >= 50` (`lines 152-153`).

---

#### `flush(self) -> None` (`lines 87-101`)

1. Returns immediately if `not self._pending_records`.
2. Calls `df = self._load()`, builds `new_df = pd.DataFrame(self._pending_records)`, and clears `self._pending_records`.
3. Replaces `self._cache = new_df` if `df.empty or df.isna().all().all()`, else `pd.concat([df, new_df], ignore_index=True)`.
4. Rewrites the full table via `self._cache.to_parquet(self.manifest_path)` (using pandas's default `auto` engine, which resolves to `pyarrow`).

---

#### `is_completed(self, scenario_id: str) -> bool` (`lines 155-159`)

Ensures `_load()` has run, then returns `scenario_id in self._completed_ids` (`O(1)` hash-set lookup; `True` iff previously `ACCEPTED`).

---

#### `get_statistics(self) -> Dict[str, Any]` (`lines 161-181`)

Loads `df = self._load()` (note: does **not** flush `_pending_records` first) and returns:
- `{"total": 0}` if `df.empty`.
- Otherwise:
  ```python
  {
      "total": int,
      "accepted": int,
      "rejected": int,
      "acceptance_rate": float,          # accepted / total
      "by_family": dict[str, int],       # value_counts() over ACCEPTED rows only
  }
  ```

---

### 2.2 `compute_config_hash` (`manifest.py:184-190`)

```python
def compute_config_hash(config_dict: Dict[str, Any]) -> str:
```

Computes a deterministic 32-character lowercase hexadecimal MD5 digest:
$$\operatorname{MD5}\!\left(\texttt{json.dumps(config\_dict, sort\_keys=True).encode("utf-8")}\right)$$

In `cli.py:289-297`, `config_dict` is `full_metadata` (`{"generation_time_seconds": None, "generator_config": ..., "simulator_config": ...}`).

---

## 3. Complete 24-Column `manifest.parquet` Schema

Verified against `manifest.py:51-76, 117-141` and `test_dataset_full_state/manifest.parquet`:

| # | Column Name | Dtype | Units | Source / Formula |
|---|---|---|---|---|
| 1 | `scenario_id` | `str` | — | `scenario.scenario_id` (`"S000000"`, …) |
| 2 | `seed` | `int64` | — | `scenario.seed` |
| 3 | `scenario_family` | `str` | — | `scenario.scenario_family` |
| 4 | `history_pattern` | `str` | — | `scenario.history_pattern` |
| 5 | `generator_version` | `str` | — | `self.generator_version` (`"1.0.0"`) |
| 6 | `simulator_version` | `str` | — | `self.simulator_version` (`"PipeTwin_4.1"`) |
| 7 | `config_hash` | `str` | — | `self.config_hash` (MD5 hex) |
| 8 | `event_time` | `float64` | $\text{s}$ | `scenario.event_time` |
| 9 | `simulation_end` | `float64` | $\text{s}$ | `scenario.simulation_end` |
| 10 | `history_duration` | `float64` | $\text{s}$ | `scenario.event_time` (total pre-incident duration `hold + dyn`) |
| 11 | `forecast_horizon` | `float64` | $\text{s}$ | `scenario.simulation_end - scenario.event_time` |
| 12 | `status` | `str` | — | `val_result.status` (`"ACCEPTED"` or `"REJECTED"`) |
| 13 | `validation_status` | `str` | — | `"PASS"` if `ACCEPTED` else `"FAIL"` |
| 14 | `reason` | `str` | — | `val_result.reason` |
| 15 | `output_path` | `str` | — | Stringified trajectory path |
| 16 | `initial_conditions_json` | `str` | JSON | `json.dumps(scenario.initial_conditions)` |
| 17 | `pre_event_schedule_json` | `str` | JSON | `json.dumps(scenario.pre_event_schedule)` |
| 18 | `event_schedule_json` | `str` | JSON | `json.dumps(scenario.event_schedule)` |
| 19 | `post_event_schedule_json` | `str` | JSON | `json.dumps(scenario.post_event_schedule)` |
| 20 | `scenario_metadata_json` | `str` | JSON | `json.dumps(scenario.metadata)` |
| 21 | `generation_time_s` | `float64` | $\text{s}$ | Worker wall-clock runtime (`metadata`) |
| 22 | `timestamp` | `str` | ISO-8601 | Worker completion timestamp (`metadata`) |
| 23 | `hostname` | `str` | — | `socket.gethostname()` (`metadata`) |
| 24 | `worker_pid` | `int64` | PID | `os.getpid()` (`metadata`) |

> [!NOTE]
> **Legacy On-Disk Manifests:** Older datasets on disk such as `data/full_dataset_run_50/manifest.parquet` predated the Phase-1/Phase-2 split and have an 18-column schema (containing `split`, `critical_pressure_time_s`, `linepack_recovery_time_s`, and legacy `inlet_*` family names, without the `*_json` and worker telemetry columns). Current code produces the 24-column schema above (verified on `test_dataset_full_state/manifest.parquet`), and Phase-2 `prepare-ml` writes a separate `ml_manifest.parquet`.

---

## 4. Worked Python Example (Verified)

```python
import tempfile
from pathlib import Path
import pandas as pd
from data_generation.simulation.manifest import ManifestManager, compute_config_hash
from data_generation.simulation.scenario import Scenario
from data_generation.simulation.validation import ValidationResult

# 1. Creating & flushing a new manifest works in ./venv (uses pyarrow via pandas default):
with tempfile.TemporaryDirectory() as tmp:
    mm = ManifestManager(Path(tmp), simulator_version="PipeTwin_4.1", config_hash="abc123")
    sc = Scenario(
        "S000000", 42, "no_event_control", "stable",
        {"mass_flow": 114.0, "p_inlet": 6.8e6, "p_outlet": 6.0e6,
         "T_inlet": 319.15, "T_outlet": 291.01},
        {}, {}, {}, 0.0, 1800.0, 324000.0,
    )
    mm.append(sc, ValidationResult("ACCEPTED", "Passed all checks"), f"{tmp}/trajectories/S000000.parquet")
    mm.flush()
    print(mm.get_statistics())
    # {'total': 1, 'accepted': 1, 'rejected': 0, 'acceptance_rate': 1.0,
    #  'by_family': {'no_event_control': 1}}

# 2. Reading an existing manifest directly with pyarrow (bypassing _load's fastparquet requirement):
df = pd.read_parquet("test_dataset_full_state/manifest.parquet", engine="pyarrow")
print(df[["scenario_id", "scenario_family", "status"]].to_dict(orient="records"))
# [{'scenario_id': 'S000000', 'scenario_family': 'maintenance_intervention', 'status': 'ACCEPTED'}]
print("Hash:", compute_config_hash({"a": 1, "b": 2}))
```

---

## 5. Known Bugs & Gotchas

1. **`fastparquet` missing from `requirements.txt` & `./venv` breaks `_load()` on existing datasets (`lines 48, 101`, verified):**
   `_load` hardcodes `pd.read_parquet(self.manifest_path, engine="fastparquet")`, whereas `flush` calls `self._cache.to_parquet(self.manifest_path)` (which uses `pyarrow`). During a fresh `generate` run into an empty directory, `_load` initializes `self._cache` in memory before `manifest.parquet` exists, so the entire run succeeds with `pyarrow` alone. However, **any subsequent command that opens an existing `manifest.parquet` via `ManifestManager._load()`** — namely `python -m data_generation validate`, `python -m data_generation coverage`, or resuming `generate` without `--overwrite` — **crashes in `./venv` with `ImportError: Import fastparquet failed`** unless `fastparquet` is manually installed (`./venv/bin/pip install fastparquet`)! (Note: `ml_prep/ml_prep.py` and `analysis/*` read `manifest.parquet` directly via `pd.read_parquet` / `duckdb` with `pyarrow`, so `prepare-ml` works without `fastparquet`.)
2. **Resume does not verify `config_hash`:**
   `is_completed` checks only `scenario_id` membership, never comparing `self.config_hash` against existing rows in `manifest.parquet`. Resuming into an existing directory after editing YAML/JSON parameters silently mixes heterogeneous configurations (detectable afterward via `df["config_hash"].nunique() > 1`).
3. **Duplicate rows on re-run of `REJECTED` scenarios:**
   `append` never deduplicates `scenario_id`; if a run is resumed, previously `REJECTED` scenarios run again and append additional rows with the same `scenario_id`.
4. **`get_statistics()` ignores unflushed `_pending_records`:**
   Always call `manifest.flush()` before `manifest.get_statistics()` if fewer than 50 records have been appended since the last flush.

---

## 6. Cross-Links

- Multiprocessing caller (`run_parallel`): [parallel.md](parallel.md)
- Trajectory & metadata serialization: [serialization.md](serialization.md)
- Coverage report consumer (`cmd_coverage`): [cli.md](cli.md), [../ml_and_analysis/README.md](../ml_and_analysis/README.md)

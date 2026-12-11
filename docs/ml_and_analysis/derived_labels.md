---
id: REF-ML-DERIVED-LABELS
title: "data_generation.ml_prep.derived_labels — Event-Time Scalar Labels"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/fdi
  - pipetwin/training
aliases:
  - "Derived Labels"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/ml_prep/derived_labels.py"
---

# `data_generation.ml_prep.derived_labels` — Event-Time Scalar Labels

**Source:** [derived_labels.py](../../data_generation/ml_prep/derived_labels.py) (56 lines)  
**Called by:** `_process_single_label_task` ([ml_prep.py:98-114](../../data_generation/ml_prep/ml_prep.py#L98-L114)) $\to$ `compute_all_derived_labels` (`ml_prep.py:131-159`) $\to$ written into `ml_manifest.parquet` (`ml_prep.py:417-431`).  
**Related modules:** [ml_prep.md](ml_prep.md)

---

## 1. Purpose

In addition to dense sequence-to-sequence forecasting (`windows.py`), each accepted scenario receives two scenario-level scalar regression/survival labels stored in `<ml_ready>/ml_manifest.parquet`:

1. **`critical_pressure_time_s`** — Time-to-trip: earliest simulation timestamp when Outlet delivery pressure falls below the contractual minimum threshold.
2. **`linepack_recovery_time_s`** — Inventory recovery timestamp: earliest simulation timestamp at which pipeline linepack recovers back to $\ge 95\%$ of nominal target following a depletion below that threshold.

Both functions operate on the **raw adaptive-timestep Phase 1 trajectory** (`<data_dir>/trajectories/<scenario_id>.parquet`), not on 60 s resampled windows.

---

## 2. Public Functions

### 2.1 `compute_critical_pressure_time` (`derived_labels.py:15-27`)

```python
def compute_critical_pressure_time(
    trajectory_df: pd.DataFrame,
    threshold_Pa: float = 40.0 * 1e5 + 101325.0,
) -> Optional[float]
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `trajectory_df` | `pd.DataFrame` | SI | *required* | Trajectory DataFrame; must contain `"outlet_pressure_Pa"` and `"time_s"`. |
| `threshold_Pa` | `float` | Pa (abs) | `4_101_325.0` (`40.0 * 1e5 + 101325.0` = **40.0 barg**) | Contractual minimum Outlet delivery pressure $P_{\text{trip}}$. |

**Returns:** `float` timestamp in seconds (measured from simulation start $t = 0$) of the first sample strictly below `threshold_Pa`, or `None` if `outlet_pressure_Pa >= threshold_Pa` everywhere (serialized as `NaN` in `ml_manifest.parquet`).

**Equation & step-by-step algorithm:**

1. Build boolean Series `critical_mask = trajectory_df["outlet_pressure_Pa"] < threshold_Pa` (`:22`).
2. If `not critical_mask.any()`, return `None` (`:23-24`).
3. Locate first crossing index via `idx = critical_mask.idxmax()` (`:26`) and return `float(trajectory_df.loc[idx, "time_s"])` (`:27`):
   $$t_{\text{crit}} = \min\left\{t \in \text{time\_s} \;\middle|\; P_{\text{outlet}}(t) < P_{\text{trip}}\right\}$$

> [!IMPORTANT]
> **Hardcoded threshold in Phase 2 (`ml_prep.py:106`):** `_process_single_label_task` calls `compute_critical_pressure_time(df)` **without** passing `threshold_Pa`, so Phase 2 always uses `40.0 barg` (`4 101 325 Pa`), regardless of `envelope.outlet_trip_pressure_barg` in `envelope.yaml` or `min_delivery_pressure.min_Pa` (`3 000 000 Pa`) in `validation.yaml`. Also note that `compute_critical_pressure_time` snaps directly to the first discrete solver sample `idxmax()` strictly below `threshold_Pa` without sub-step linear interpolation.

---

### 2.2 `compute_linepack_recovery_time` (`derived_labels.py:30-56`)

```python
def compute_linepack_recovery_time(
    trajectory_df: pd.DataFrame,
    nominal_target_linepack_kg: float,
    recovery_criterion: float = 0.95,
) -> Optional[float]
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `trajectory_df` | `pd.DataFrame` | SI | *required* | Trajectory DataFrame; must contain `"linepack_kg"` and `"time_s"`. |
| `nominal_target_linepack_kg` | `float` | kg | *required* (`28_300_115.6` from `validation.yaml:20`) | Reference nominal pipeline gas inventory $M_{\text{nom}}$. |
| `recovery_criterion` | `float` | dimensionless | `0.95` | Fraction $\alpha \in (0, 1]$ of $M_{\text{nom}}$ defining depletion/recovery threshold. |

**Returns:** `float` **absolute simulation time** `time_s` (s) at which recovery occurs, or `None` if linepack never drops below $\alpha M_{\text{nom}}$ or never recovers within the simulated horizon.

**Equation & step-by-step algorithm:**

1. Compute threshold (`:39`):
   $$M_{\text{thresh}} = \alpha \cdot M_{\text{nom}} \qquad (\text{default: } 0.95 \times 28\,300\,115.6 = 26\,885\,109.82\text{ kg})$$
2. Test depletion (`:42-46`): `dropped = trajectory_df["linepack_kg"] < target`. If `not dropped.any()`, return `None`; else `first_drop_idx = dropped.idxmax()`:
   $$t_{\text{drop}} = \min\left\{t \;\middle|\; M(t) < M_{\text{thresh}}\right\}$$
3. Slice `post_drop = trajectory_df.loc[first_drop_idx:]` (`:49`) and test `recovered = post_drop["linepack_kg"] >= target` (`:50`).
4. If `not recovered.any()`, return `None` (`:52-53`); else `rec_idx = recovered.idxmax()` and return `float(trajectory_df.loc[rec_idx, "time_s"])` (`:55-56`):
   $$t_{\text{rec}} = \min\left\{t \ge t_{\text{drop}} \;\middle|\; M(t) \ge M_{\text{thresh}}\right\}$$

---

## 3. Worked Example

```python
import numpy as np
import pandas as pd
from data_generation.ml_prep.derived_labels import (
    compute_critical_pressure_time,
    compute_linepack_recovery_time,
)

df = pd.DataFrame({
    "time_s":             [0.0,    600.0,  1200.0, 1800.0, 2400.0],
    "outlet_pressure_Pa": [5.0e6,  4.2e6,  4.05e6, 3.9e6,  4.3e6],
    "linepack_kg":        [28.5e6, 26.5e6, 26.0e6, 27.0e6, 28.0e6],
})

t_crit = compute_critical_pressure_time(df)                       # 4.05e6 < 4_101_325.0 -> 1200.0 s
t_rec  = compute_linepack_recovery_time(df, 28_300_115.6)         # drops at 600s (<26.885e6), recovers at 1800s (>=26.885e6) -> 1800.0 s
assert t_crit == 1200.0 and t_rec == 1800.0
```

---

## 4. Edge Cases & Caveats

1. **Returns absolute timestamp $t_{\text{rec}}$, NOT elapsed recovery duration $\Delta t = t_{\text{rec}} - t_{\text{drop}}$:** Despite the docstring wording (*"Calculate the exact time (in seconds) it takes for the pipeline inventory to recover..."*, `:36-37`), line `56` returns `trajectory_df.loc[rec_idx, "time_s"]` (absolute clock time from $t=0$), not `t_rec - t_drop` and not `t_rec - event_time`. Subtract `event_time` (from `ml_manifest.parquet`) or `t_drop` if training a duration-to-recovery model.
2. **Initial-state depletion ($M(0) < M_{\text{thresh}}$):** Because wide Latin-Hypercube initial conditions can start a scenario with $M(0) < 0.95\,M_{\text{nom}}$ (e.g. low-pressure envelope draw), `first_drop_idx` evaluates to row `0` ($t=0$), and any steady ramp upward across $M_{\text{thresh}}$ during pre-event history registers a `linepack_recovery_time_s` *before* `event_time`.
3. **Requires default RangeIndex / unique monotonic index (`:26, 46, 49, 55`):** Both functions rely on `.idxmax()` followed by `.loc[idx]` / `.loc[first_drop_idx:]`. If passed a DataFrame with duplicate index labels, `trajectory_df.loc[idx, "time_s"]` returns a `pd.Series` and `float(...)` raises `TypeError`. Always pass a clean `RangeIndex` DataFrame (as `pd.read_parquet` produces).
4. **Unused import (`:12`):** `Tuple` (and `np`) are imported on lines `11-12` and never used.

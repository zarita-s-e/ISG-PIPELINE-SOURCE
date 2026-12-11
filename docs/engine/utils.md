---
id: REF-ENGINE-UTILS
title: "engine/utils.py — Shared Statistical, Composition, Encoding & JSON Utilities"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Engine Utils"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "engine/utils.py"
---

# `engine/utils.py` — Shared Statistical, Composition, Encoding & JSON Utilities

Source: [utils.py](../../engine/utils.py) (154 lines).

`engine/utils.py` collects five standalone helper functions/classes shared across `engine/` calibration, composition, and serialization workflows. They cover optional PNG base64 encoding (`encode_logo_to_base64`), calibration regression metrics (`r_squared`, `rmse`), gas mixture mole-fraction normalization (`normalize_composition`), and NumPy/datetime JSON serialization (`NumpyEncoder`).

> **Import note:** `engine/__init__.py` does **not** explicitly import `engine.utils` (see [package_init.md](package_init.md)). Only `encode_logo_to_base64`, `r_squared`, and `rmse` leak into `import engine as pt` indirectly via `from engine.geo_kc_calibration import *`. Always import `normalize_composition` and `NumpyEncoder` directly via `from engine.utils import normalize_composition, NumpyEncoder`.

---

## Public API Summary

| Symbol | Kind | Def Line | Signature | Returns |
|---|---|---|---|---|
| `encode_logo_to_base64` | function | [L18](../../engine/utils.py#L18) | `(logo_path)` | `str \| None` (`data:image/png;base64,...`) |
| `r_squared` | function | [L45](../../engine/utils.py#L45) | `(y_true, y_pred)` | `float` ($R^2 \in (-\infty, 1]$) |
| `rmse` | function | [L72](../../engine/utils.py#L72) | `(y_true, y_pred)` | `np.floating` / `float` |
| `normalize_composition` | function | [L97](../../engine/utils.py#L97) | `(comp_dict)` | `tuple[dict[str, float], float]` |
| `NumpyEncoder` | `json.JSONEncoder` subclass | [L135](../../engine/utils.py#L135) | `NumpyEncoder(*args, **kwargs)` / `default(self, obj)` ([L145](../../engine/utils.py#L145)) | JSON-serializable primitive |

---

## 1. `encode_logo_to_base64`

Defined at [utils.py:18-42](../../engine/utils.py#L18-L42).

```python
def encode_logo_to_base64(logo_path)
```

### Parameters & Returns

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `logo_path` | `str \| os.PathLike` | file path | *required* | Path to an optional PNG image file on disk |

- **Returns:** `str` formatted as `"data:image/png;base64,<ASCII-base64>"` on success, or `None` if **any** `Exception` occurs (`FileNotFoundError`, `PermissionError`, `IsADirectoryError`, `TypeError`, etc.).

### Step-by-Step Algorithm
1. Opens `logo_path` in binary mode (`open(logo_path, "rb")`, [L38](../../engine/utils.py#L38)).
2. Reads raw bytes, encodes with `base64.b64encode(...)`, decodes ASCII bytes to `str` ([L39](../../engine/utils.py#L39)).
3. Prefixes hardcoded MIME URI `"data:image/png;base64,"` ([L40](../../engine/utils.py#L40)).
4. Broad `except Exception:` returns `None` silently ([L41-42](../../engine/utils.py#L41-L42)).

### Callers & Known Issues
- **Callers:** Imported by `engine/geo_kc_calibration.py` and verified in [`tests/test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py) as a generic PNG-to-base64 utility (no logo images are bundled in the neutral public release, and `engine/plotting.py:_logo_path()` returns `None`).
- **Duplicate implementations:** `PVT_lookup.py` and `PVT_lookup_multicomponent.py` each define their own separate `encode_logo_to_base64(self)` method rather than calling `engine.utils.encode_logo_to_base64`.
- **Hardcoded MIME type:** Even if passed a `.jpg` or `.svg` path, the returned data URI header is always `data:image/png;base64,...`.

---

## 2. `r_squared`

Defined at [utils.py:45-69](../../engine/utils.py#L45-L69).

```python
def r_squared(y_true, y_pred)
```

### Parameters & Returns

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `y_true` | `np.ndarray` | arbitrary (must match `y_pred`) | *required* | Observed / reference series (e.g. theoretical or DCS cumulative linepack change $[\text{kg}]$) |
| `y_pred` | `np.ndarray` | same as `y_true` | *required* | Model-predicted series of identical shape (or broadcast-compatible with `y_true`) |

- **Returns:** `float` (or `np.float64`) — coefficient of determination $R^2$.

### Equation
$$
SS_{\text{res}} = \sum_{i=1}^{n} (y_{\text{true},i} - y_{\text{pred},i})^2, \qquad
SS_{\text{tot}} = \sum_{i=1}^{n} (y_{\text{true},i} - \bar{y}_{\text{true}})^2
$$
$$
R^2 = \begin{cases}
1 - \dfrac{SS_{\text{res}}}{SS_{\text{tot}}} & \text{if } SS_{\text{tot}} > 0 \\[6pt]
0.0 & \text{if } SS_{\text{tot}} \le 0
\end{cases}
$$
Implemented at [utils.py:67-69](../../engine/utils.py#L67-L69).

### Callers & Edge Cases
- **Callers:**
  - `engine/geo_kc_calibration.py:33,107`: evaluates OLS linepack calibration fit (`r_squared(y, pred[idx])`, stored in `configs/simulation_config.json` under `tm_models.calibrated.r2`, e.g. `0.9834`).
  - `engine/simulation.py:38`: imported at module top level, **never called** (dead import).
- **Edge cases:**
  - **Python lists fail:** Passing plain Python `list` objects raises `TypeError: unsupported operand type(s) for -: 'list' and 'list'` because `y_true - y_pred` is evaluated without `np.asarray(...)`. Inputs **must** be NumPy arrays.
  - **Constant `y_true` ($SS_{\text{tot}} = 0$):** Returns `0.0` even when `y_pred == y_true` (perfect constant prediction returns `0.0`, not `1.0`). Verified with `r_squared(np.array([5., 5.]), np.array([5., 5.])) == 0.0`.
  - **Negative $R^2$:** Contrary to the docstring's casual "bounded between 0 and 1 for typical fits", $R^2$ can be arbitrarily negative when $SS_{\text{res}} > SS_{\text{tot}}$ (e.g. uncalibrated model with strong drift).
  - **`NaN` propagation:** If any element is `NaN`, `ss_tot > 0` evaluates to `False`, so `r_squared` silently returns `0.0` instead of `NaN`!

---

## 3. `rmse`

Defined at [utils.py:72-92](../../engine/utils.py#L72-L92).

```python
def rmse(y_true, y_pred)
```

### Parameters & Returns

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `y_true` | `np.ndarray` | arbitrary (e.g. $\text{kg}$) | *required* | Observed / reference values |
| `y_pred` | `np.ndarray` | same as `y_true` | *required* | Predicted values |

- **Returns:** `np.float64` — root-mean-square error in the same physical units as `y_true`.

### Equation
$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_{\text{true},i} - y_{\text{pred},i})^2}
$$
Implemented at [utils.py:92](../../engine/utils.py#L92) as `np.sqrt(np.mean((y_true - y_pred) ** 2))`.

### Callers & Edge Cases
- **Callers:** `engine/geo_kc_calibration.py:33,108` (`rmse(y, pred[idx])` in $[\text{kg}]$; divide by `1000` to report in metric tonnes `[t]`); unused import in `engine/simulation.py:38`.
- **Edge cases:**
  - **Python lists fail** with `TypeError` (no `np.asarray`).
  - **Shape mismatch `(n, 1)` vs `(n,)`:** Broadcasts silently to `(n, n)` pairwise differences! Callers must pass 1-D arrays of equal length.
  - **Empty array:** Emits `RuntimeWarning: Mean of empty slice` and returns `np.nan`.

---

## 4. `normalize_composition`

Defined at [utils.py:97-132](../../engine/utils.py#L97-L132).

```python
def normalize_composition(comp_dict)
```

### Parameters & Returns

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `comp_dict` | `dict[str, float]` | mole fraction or mole % | *required* | Mapping from CoolProp component name (e.g. `"Methane"`, `"Nitrogen"`, `"n-Butane"`) to unnormalized concentration |

- **Returns:** `tuple[dict[str, float], float]` = `(normalized, total_input)`:
  - `normalized`: dictionary containing **only** entries with `value > 0`, rescaled by `value / total_input`.
  - `total_input`: raw sum `sum(comp_dict.values())` prior to normalization (allowing callers to check whether inputs summed to `1.0` or `100.0`).
- **Raises:** `ValueError("Cannot normalize composition with zero total")` if `total_input == 0.0` ([L126-127](../../engine/utils.py#L126-L127)).

### Step-by-Step Algorithm & Equations
1. Computes $S = \sum_{k} x_k$ over **all** values in `comp_dict` ([L124](../../engine/utils.py#L124)).
2. If $S = 0$, raises `ValueError` ([L126-127](../../engine/utils.py#L126-L127)).
3. Filters to strictly positive components ($x_k > 0$) and divides by $S$ ([L130](../../engine/utils.py#L130)):
   $$
   \tilde{x}_k = \frac{x_k}{S} \quad \forall\, k \text{ with } x_k > 0
   $$
4. Returns `(\tilde{x}, S)`.

### Callers & Known Bug with Negative Inputs
- **Callers:**
  - Standalone scripts and tests ([`tests/test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py)) normalizing gas mole fractions prior to multicomponent CoolProp HEOS table generation.
  - Note: `engine/PVT_lookup_multicomponent.py` (`build_heos_mix_string`) also normalizes positive mole fractions inline.
- **Subtle bug with negative values (verified):** `total_input = sum(comp_dict.values())` includes negative entries, whereas the comprehension `{comp: value / total_input for comp, value in comp_dict.items() if value > 0}` drops `value <= 0` **after** computing `total_input`. Consequently, if any entry is negative (e.g. `{'Methane': 96.0, 'Ethane': 4.0, 'Bad': -1.0}`), `total_input` is `99.0` and `sum(normalized.values())` equals `100 / 99 = 1.010101... ≠ 1.0`! Furthermore, if positive and negative entries cancel to `0.0`, `ValueError` is raised; if `total_input < 0`, positive entries become **negative** mole fractions. Callers should ensure all component concentrations are non-negative before calling `normalize_composition`.

---

## 5. `NumpyEncoder`

Defined at [utils.py:135-154](../../engine/utils.py#L135-L154).

```python
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj): ...
```

### Type Dispatch Table (`default`, [L145-L154](../../engine/utils.py#L145-L154))

| `isinstance(obj, ...)` | Line | Converted To |
|---|---|---|
| `np.integer` (e.g. `np.int32`, `np.int64`) | [L146-147](../../engine/utils.py#L146-L147) | `int(obj)` |
| `np.floating` (e.g. `np.float32`, `np.float64`) | [L148-149](../../engine/utils.py#L148-L149) | `float(obj)` |
| `np.ndarray` | [L150-151](../../engine/utils.py#L150-L151) | `obj.tolist()` |
| `datetime.datetime` (incl. `pd.Timestamp` subclass) | [L152-153](../../engine/utils.py#L152-L153) | `obj.isoformat()` (e.g. `"2026-02-06T00:00:00"`) |
| Anything else | [L154](../../engine/utils.py#L154) | `json.JSONEncoder.default(self, obj)` → raises `TypeError` |

### Callers & Known Bugs
- **Callers:**
  - Standalone scripts, notebooks, and [`tests/test_engine_plotting_and_utils.py`](../../tests/test_engine_plotting_and_utils.py) exporting NumPy/datetime payloads via `json.dump(..., cls=NumpyEncoder)`.
  - Note: `data_generation/simulation/serialization.py` defines its own JSON serialization helpers rather than importing `NumpyEncoder`.
- **Known bugs / unhandled types (verified):**
  1. **`np.bool_` raises `TypeError`:** In NumPy, `np.bool_` inherits from `np.generic`, **not** `bool` or `np.integer`. Passing `np.bool_(True)` (e.g. from `arr.any()` or a pandas boolean column) raises `TypeError: Object of type bool_ is not JSON serializable` (verified with `./venv/bin/python`).
  2. **`datetime.date` and `pathlib.Path` raise `TypeError`:** `datetime` is `from datetime import datetime`, so `datetime.date` (which `datetime` subclasses, not vice versa) and `Path` objects are not handled.
  3. **`NaN` / `Inf` emit non-standard JSON:** Because Python's `json.dumps` defaults to `allow_nan=True`, `np.float64(np.nan)` becomes bare `NaN` in output JSON (invalid strict RFC 8259 JSON, though accepted by Python's `json.load`).

---

## Worked Usage Snippet (Verified)

```python
import json
from datetime import datetime
import numpy as np
from engine.utils import (
    encode_logo_to_base64, r_squared, rmse, normalize_composition, NumpyEncoder
)

y_obs = np.array([1.0, 2.0, 3.0])
y_hat = np.array([1.1, 1.9, 3.05])
print(round(r_squared(y_obs, y_hat), 5))   # -> 0.98875
print(round(float(rmse(y_obs, y_hat)), 5)) # -> 0.0866

norm, raw_sum = normalize_composition({"Methane": 96.0, "Ethane": 4.0, "Propane": 0.0})
print(norm, raw_sum)                       # -> {'Methane': 0.96, 'Ethane': 0.04} 100.0

payload = json.dumps(
    {"step": np.int64(40), "p": np.array([70.0, 65.0]), "start": datetime(2026, 2, 6)},
    cls=NumpyEncoder,
)
print(payload)                             # -> {"step": 40, "p": [70.0, 65.0], "start": "2026-02-06T00:00:00"}
print(encode_logo_to_base64("missing.png"))  # -> None
```

---

## Cross-Links
- Calibration consumer of `encode_logo_to_base64`, `r_squared`, `rmse`: [geo_calibration.md](geo_calibration.md)
- Package namespace exposure: [package_init.md](package_init.md)

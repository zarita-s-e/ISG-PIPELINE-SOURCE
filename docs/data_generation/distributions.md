---
id: REF-DG-DISTRIBUTIONS
title: "data_generation/simulation/distributions.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Distributions"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/distributions.py"
---

# `data_generation/simulation/distributions.py`

Verified against `data_generation/simulation/distributions.py` (185 lines).

---

## 1. Overview

`data_generation/simulation/distributions.py` provides statistical and deterministic sampling strategies over the pipeline's `OperatingEnvelope` and `ParameterSweepConfig`.

| Function (`line`) | Strategy | Used in Production CLI (`cli.py`)? | Used in Unit Tests (`test_sampling.py`)? |
|---|---|---|---|
| `sample_variable` (`16`) | 1D uniform (degenerate-safe) | Indirectly? No | Indirectly via `sample_operating_point` |
| `_get_steady_state_flow_bounds` (`27`) | Interval intersection | **Yes** (`cli.py:165`) | Indirectly |
| `sample_operating_point` (`55`) | 5D independent uniform | No | **Yes** (`test_sampling.py:21`) |
| `sample_near_boundary` (`73`) | 1D boundary-biased uniform | No | No |
| `generate_lhs_operating_points` (`104`) | 7D Quasi-Monte Carlo LHS (`scipy.stats.qmc.LatinHypercube`) | **Yes** (`cli.py:90`) | **Yes** (`test_sampling.py:38`) |
| `generate_grid_sweep_operating_points` (`147`) | 5D Cartesian grid (`np.meshgrid`) | No | **Yes** (`test_sampling.py:50`) |

---

## 2. Function Reference

### 2.1 `sample_variable` (`distributions.py:16-24`)

```python
def sample_variable(rng: np.random.Generator, bounds: VariableBounds) -> float:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `rng` | `np.random.Generator` | — | — | NumPy random number generator. |
| `bounds` | `VariableBounds` | variable-specific | — | `(nominal, min, max)` bounds. |

- **Returns:** `float` — Returns `bounds.nominal` without advancing `rng` if `bounds.min == bounds.max`, otherwise draws $x \sim \mathcal{U}(\text{bounds.min}, \text{bounds.max})$.

---

### 2.2 `_get_steady_state_flow_bounds` (`distributions.py:27-52`)

```python
def _get_steady_state_flow_bounds(envelope: OperatingEnvelope) -> VariableBounds:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `envelope` | `OperatingEnvelope` | SI | — | Pipeline operating envelope containing `inlet_flow_kg_s` and `outlet_flow_kg_s`. |

- **Algorithm & Equation:**
  In steady state ($\partial \rho / \partial t = 0$), mass conservation requires $\dot{m}_{\text{in}} = \dot{m}_{\text{out}} = \dot{m}_0$. Therefore, a steady-state flow satisfying both station envelopes must lie in their intersection:
  $$\dot{m}_{\min} = \max\left(\dot{m}_{\text{in},\min},\, \dot{m}_{\text{out},\min}\right), \qquad \dot{m}_{\max} = \min\left(\dot{m}_{\text{in},\max},\, \dot{m}_{\text{out},\max}\right)$$
  - If $\dot{m}_{\min} > \dot{m}_{\max}$, raises `ValueError` (`lines 43-48`).
  - Returns `VariableBounds(nominal=envelope.inlet_flow_kg_s.nominal, min=min_flow, max=max_flow)` (`lines 50-52`).
- **Shipped Envelope Evaluation (`envelope.yaml`):**
  $$[20.0, 140.0] \cap [105.0, 119.0] = [105.0, 119.0]\text{ kg/s}, \quad \text{nominal} = 114.0\text{ kg/s}$$
- **Where used in CLI:** `cli.py:165` passes this intersection to `generate_history(...)` so pre-event dynamic flow excursions remain simultaneously legal at both Inlet (inlet) and Outlet (outlet).

---

### 2.3 `sample_operating_point` (`distributions.py:55-70`)

```python
def sample_operating_point(
    rng: np.random.Generator, envelope: OperatingEnvelope
) -> Dict[str, float]:
```

Samples a 5-key dictionary (`mass_flow`, `p_inlet`, `p_outlet`, `T_inlet`, `T_outlet`) independently via `sample_variable`, using `_get_steady_state_flow_bounds(envelope)` for `mass_flow`.

> [!NOTE]
> Independent sampling of `(mass_flow, p_inlet, p_outlet)` over-constrains steady-state pipe hydraulics (only 2 of the 3 can be chosen freely). That is why `cli.py` uses `generate_lhs_operating_points` (which omits `mass_flow`) followed by `solve_steady_state(..., fixed_mass_flow=False)`.

---

### 2.4 `sample_near_boundary` (`distributions.py:73-101`)

```python
def sample_near_boundary(
    rng: np.random.Generator,
    bounds: VariableBounds,
    boundary: str = "min",
    density_factor: float = 0.2,
) -> float:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `rng` | `np.random.Generator` | — | — | Random number generator. |
| `bounds` | `VariableBounds` | variable-specific | — | Physical variable bounds. |
| `boundary` | `str` | — | `"min"` | Either `"min"` or `"max"` (`ValueError` otherwise at `line 101`). |
| `density_factor` | `float` | fraction | `0.2` | Fractional width $\alpha \in (0, 1]$ of the boundary zone. |

- **Equation:** Let $\Delta = \text{bounds.max} - \text{bounds.min}$ and $w = \alpha \Delta$:
  - If `bounds.min == bounds.max`: returns `bounds.nominal`.
  - `"min"`: draws $\mathcal{U}(\text{min},\, \text{min} + w)$.
  - `"max"`: draws $\mathcal{U}(\text{max} - w,\, \text{max})$.
- Note: `history.py`'s `"near_boundary"` pattern (`history.py:179-196`) implements its own 5%-offset logic directly rather than calling `sample_near_boundary`.

---

### 2.5 `generate_lhs_operating_points` (`distributions.py:104-144`)

```python
def generate_lhs_operating_points(
    n_samples: int,
    envelope: OperatingEnvelope,
    sweep_config: ParameterSweepConfig,
    seed: int = 42,
) -> List[Dict[str, float]]:
```

#### Parameters

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `n_samples` | `int` | count | — | Number of stratified 7D points (`cli.py:90` passes `10 * n_scenarios`). |
| `envelope` | `OperatingEnvelope` | Pa, K | — | Supplies bounds for dimensions 0–3 (`p_inlet`, `p_outlet`, `T_inlet`, `T_outlet`). |
| `sweep_config` | `ParameterSweepConfig` | —, —, kg/s | — | Supplies bounds for dimensions 4–6 (`roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`). |
| `seed` | `int` | — | `42` | Seed passed to `scipy.stats.qmc.LatinHypercube(d=7, seed=seed)`. |

#### Returns

- `List[Dict[str, float]]` — Length `n_samples`; each element maps the 7 variable names below to `float`.

#### Step-by-Step Algorithm & Stratification Math

1. Instantiates `sampler = qmc.LatinHypercube(d=7, seed=seed)` and draws `sample_grid = sampler.random(n=n_samples)` with shape `(n_samples, 7)` in $[0, 1)^7$ (`lines 116-119`).
   In each coordinate $j \in \{0, \dots, 6\}$, the unit interval $[0, 1)$ is partitioned into $M = n_{\text{samples}}$ equal strata $\left[\frac{k}{M}, \frac{k+1}{M}\right)$, and exactly one sample is placed uniformly within each stratum using a random permutation $\pi_j$:
   $$u_{i,j} = \frac{\pi_j(i) + \xi_{i,j}}{M}, \qquad \xi_{i,j} \sim \mathcal{U}(0, 1)$$
2. Affine-scales unit coordinates to engineering units via `qmc.scale(sample_grid, l_bounds, u_bounds)` (`lines 132-136`):
   $$x_{i,j} = l_j + u_{i,j} (u_j - l_j)$$
3. Converts each row $i$ into a Python `dict` of native `float`s (`lines 139-144`).

#### The 7 LHS Dimensions & Shipped Ranges

| Dim $j$ | Dict Key | Bounds Source (`lines 122-130`) | Units | Shipped Range (`envelope.yaml` + `simulation.yaml`) |
|---|---|---|---|---|
| `0` | `"p_inlet"` | `envelope.inlet_pressure_Pa` | $\text{Pa}$ | $[5.0 \times 10^6,\, 7.5 \times 10^6]$ |
| `1` | `"p_outlet"` | `envelope.outlet_pressure_Pa` | $\text{Pa}$ | $[4.0 \times 10^6,\, 6.8 \times 10^6]$ |
| `2` | `"T_inlet"` | `envelope.inlet_temperature_K` | $\text{K}$ | $[313.0,\, 325.0]$ |
| `3` | `"T_outlet"` | `envelope.outlet_temperature_K` | $\text{K}$ | $[288.0,\, 295.0]$ |
| `4` | `"roughness_multiplier"` | `sweep_config.roughness_multiplier` | — | $[0.5,\, 0.9]$ |
| `5` | `"kc_multiplier"` | `sweep_config.kc_multiplier` | — | $[0.9,\, 1.05]$ |
| `6` | `"inlet_drift_kg_s"` | `sweep_config.inlet_drift_kg_s` | $\text{kg/s}$ | $[0.0,\, 2.5]$ |

---

### 2.6 `generate_grid_sweep_operating_points` (`distributions.py:147-185`)

```python
def generate_grid_sweep_operating_points(
    envelope: OperatingEnvelope, points_per_dim: int = 3
) -> List[Dict[str, float]]:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `envelope` | `OperatingEnvelope` | SI | — | Pipeline operating envelope. |
| `points_per_dim` | `int` | count | `3` | Number of `np.linspace(min, max, points_per_dim)` nodes along each non-degenerate axis. |

- **Algorithm:** Builds 1D node lists across the 5 axes `(mass_flow, p_inlet, p_outlet, T_inlet, T_outlet)`, collapsing any axis with `min == max` to a single-element list `[nominal]` (`lines 169-173`). Computes `np.meshgrid(*grids, indexing="ij")`, flattens in row-major (`C`) order, and returns $\prod_{d=1}^{5} k_d$ dictionaries (for 5 non-degenerate axes and `points_per_dim=3`, $3^5 = 243$ points).

---

## 3. Worked Python Example (Verified)

```python
import numpy as np
from data_generation.config import load_simulation_config
from data_generation.simulation.distributions import (
    _get_steady_state_flow_bounds,
    generate_lhs_operating_points,
    generate_grid_sweep_operating_points,
)

cfg = load_simulation_config("data_generation/configs/simulation.yaml")

ss_flow = _get_steady_state_flow_bounds(cfg.envelope)
print(ss_flow)
# VariableBounds(nominal=114.0, min=105.0, max=119.0)

lhs_pts = generate_lhs_operating_points(5, cfg.envelope, cfg.parameter_sweep, seed=42)
print(lhs_pts[0])
# {'p_inlet': ..., 'p_outlet': ..., 'T_inlet': ..., 'T_outlet': ...,
#  'roughness_multiplier': ..., 'kc_multiplier': ..., 'inlet_drift_kg_s': ...}

grid_pts = generate_grid_sweep_operating_points(cfg.envelope, points_per_dim=2)
print(len(grid_pts))  # 32 (2^5)
```

---

## 4. Edge Cases, Bugs & Gotchas

1. **`qmc.scale` crashes on degenerate bounds (`min == max`, `distributions.py:136`):**
   Unlike `sample_variable` and `generate_grid_sweep_operating_points`, `generate_lhs_operating_points` passes all 7 `(min, max)` pairs directly into `scipy.stats.qmc.scale(sample_grid, l_bounds, u_bounds)`, which enforces strict inequality $l_j < u_j$. Verified in `./venv/bin/python`: if **any** envelope or `parameter_sweep` variable has `min == max` (including `ParameterSweepConfig()`'s own defaults `1.0 == 1.0` and `0.0 == 0.0`!), `qmc.scale` raises:
   ```text
   ValueError: Bounds are not consistent 'l_bounds' < 'u_bounds'
   ```
   To hold a swept parameter nearly fixed without editing code, use an epsilon interval such as `[0.9999, 1.0001]`.
2. **Docstring says 8D; implementation is 7D (`distributions.py:113` vs `116`):**
   Line 113 comments *"8-dimensional operating space (m, Pin, Pout, Tin, Tout, and 3 sweep config params)"*, because `mass_flow` was removed from LHS when steady-state solving was introduced in `cli.py:156`.
3. **Overlap between `p_inlet` and `p_outlet` ranges causes LHS attrition:**
   In shipped `envelope.yaml`, `p_inlet` $\in [5.0, 7.5]\text{ MPa}$ overlaps `p_outlet` $\in [4.0, 6.8]\text{ MPa}$. Samples with $P_{\text{in}} \le P_{\text{out}} + \Delta P_{\text{grav}}$ fail `solve_steady_state` in `cli.py:156-161`, marginally distorting uniform LHS marginal stratification among surviving scenarios.

---

## 5. Cross-Links

- Caller in scenario factory: [cli.md](cli.md)
- `OperatingEnvelope` & `ParameterSweepConfig` definitions: [config.md](config.md)
- Unit tests (`test_sampling.py`): [tests.md](tests.md)

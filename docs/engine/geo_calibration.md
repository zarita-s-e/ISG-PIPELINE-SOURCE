# Linepack Capacitance ($k_c$) & Meter-Drift Calibration (`engine/geo_kc_calibration.py`)

Verified against source code (`engine/geo_kc_calibration.py`, 279 lines) and `./venv/bin/python -m engine.geo_kc_calibration` on 2026-11-30.

> [!IMPORTANT]
> **Naming Clarification ("GEO" $\ne$ Geothermal)**: Despite the filename `geo_kc_calibration.py` and the HTML banner `"GEO Calibration"`, **no geothermal, soil-conductivity, or heat-transfer parameter is fitted here**. Spatial gas temperature $T(x, t)$ is evaluated from the fixed, pre-trained PCHIP shape model in [properties.md](properties.md) (`engine.properties.temperature_profile`, `properties.py:106`). What this module calibrates is a **dimensionless linepack capacitance multiplier $k_c$** and a **constant mass-balance drift rate $b$ [kg/h]** (converted to an equivalent inlet flow bias $\varepsilon_{\text{inlet}}$ [kg/s]) by Ordinary Least Squares (OLS) against hourly SCADA/DCS measurements.

---

## 1. Engineering Purpose & System Integration

Over multi-day operating horizons (e.g., 15 days / 371 hours in `data/TRANSIENT.csv`), two independent measures of cumulative pipeline inventory change $\Delta M(t) = M(t) - M(0)$ diverge:
1. **Flow-meter inventory change $\Delta M_{\text{DCS}}(t)$**: time-integrated net boundary mass flow $(\dot{m}_{\text{KBA}} - \dot{m}_{\text{HRM}})$, which accumulates systematic custody/fiscal flow-meter bias linearly in time ($\propto b \cdot t$).
2. **Thermodynamic (PVT) inventory change $\Delta M_{\text{th}}(t)$**: spatial integral of $\rho(P(x,t), T(x,t))$ across the pipe volume $V = A L$, which scales with effective geometric/dead-leg volume and equation-of-state compressibility ($\propto k_c$).

| Caller / Consumer | File & Lines | Role |
|---|---|---|
| Standalone CLI | `engine/geo_kc_calibration.py:269-279` | Runs calibration on `data/TRANSIENT.csv` with $L = 450\,\text{km}$, $D = 1.2192\,\text{m}$, and the shipped mixture `.npz`. |
| Background GUI worker | `GUI/threads.py:678-717` (`TransientMatchingThread`) | Calls `run_geo_calibration_gui(self.data_df, self.config_dict, self.config_dict['pvt_file'], callback=callback)`. |
| Transient Matching UI tab | `GUI/tabs/transient.py:188-320` | Loads DCS CSV, sets `n_segments`, displays $k_c$, $R^2$, RMSE, $b$, and $\varepsilon_{\text{inlet}}$, populates `tm_val_box` ($k_c$), auto-checks `tm_enable_drift_cb`, and opens the HTML report. |
| Main window config export | `GUI/main_window.py:1401-1408, 1551-1558, 2179-2186` | Exports `"kc_multiplier"` and `"drift_info": {"enabled": ..., "value": eps_inlet_kg_per_s, "policy": "inlet" \| "outlet"}` into `configs/simulation_config.json`. |
| Transient ODE engine | `engine/simulation.py`, `engine/transient_kernels.py` | Scales nodal $\partial P / \partial t$ capacitance by $k_c$ and applies `drift_info` to boundary mass flows (see [simulation.md](simulation.md) and [transient_kernels.md](transient_kernels.md)). |
| Unit test suite | `tests/test_transient_matching.py:12-51` | Mocks `load_density_interpolator` and `plot`, asserting output schema and `geo_kc_calibration_result.html` path. |

---

## 2. Mathematical Formulation

Given $n$ hourly DCS records indexed by $i \in \{0, 1, \dots, n-1\}$ with assumed uniform 1-hour spacing $t_i = i\ \text{[hours]}$ (`:161`):

### 2.1 Pipe Geometry & Spatial Discretization (`:144-145, 175-179`)
With internal diameter $D$ [m], total length $L$ [m], and $N_{\text{seg}}$ uniform finite-volume cells (`n_segments`, default `50`):

$$
A = \frac{\pi}{4} D^2 \quad [\text{m}^2], \qquad
V = A L \quad [\text{m}^3], \qquad
\Delta x = \frac{L}{N_{\text{seg}}} \quad [\text{m}]
$$

Cell midpoints and normalized dimensionless coordinates $s_k \in (0, 1)$ for $k \in \{0, \dots, N_{\text{seg}}-1\}$:

$$
x_k = \left(k + \frac{1}{2}\right)\Delta x, \qquad s_k = \frac{x_k}{L}
$$

### 2.2 Cumulative DCS Flow-Meter Mass Change (`:160, 168-170`)
With net boundary mass flow $q_{\text{net}, i} = Q_{\text{in}, i} - Q_{\text{out}, i}$ [kg/s], cumulative mass change $\Delta M_{\text{DCS}}$ [kg] is integrated via the composite trapezoidal rule with $\Delta t = 3600\ \text{s}$:

$$
\Delta M_{\text{DCS}, 0} = 0, \qquad
\Delta M_{\text{DCS}, i} = \Delta M_{\text{DCS}, i-1} + \frac{1}{2}\left(q_{\text{net}, i-1} + q_{\text{net}, i}\right) \cdot 3600 \quad (i = 1, \dots, n-1)
$$

### 2.3 Quasi-Steady Spatial $P(x,t)$, $T(x,t)$ & Theoretical Inventory (`:181-197`)
At each hour $i$ and segment midpoint $s_k$:
1. **Parabolic (Weymouth) pressure profile** ($P^2$ linear in distance between measured station pressures $P_{\text{in}, i}$ and $P_{\text{out}, i}$, `:181-183`):

$$
P_{i, k} = \sqrt{P_{\text{in}, i}^2 - s_k \left(P_{\text{in}, i}^2 - P_{\text{out}, i}^2\right)}
$$

2. **Learned PCHIP temperature profile** (`engine.properties.temperature_profile`, `:186-189`, where $f_{\text{PCHIP}}(s) \in [0, 1]$ is loaded from `data/temperature_shape_model.pkl`):

$$
T_{i, k} = T_{\text{in}, i} + f_{\text{PCHIP}}(s_k)\,\left(T_{\text{out}, i} - T_{\text{in}, i}\right)
$$

3. **Bilinear PVT density lookup & spatial integration** (`:192-197`, via `pvt_helpers.compute_density`; see [pvt.md](pvt.md)):

$$
\rho_{i, k} = \hat{\rho}\!\left(P_{i,k}\cdot 10^5\ \text{Pa},\ T_{i,k} + 273.15\ \text{K}\right) \quad [\text{kg/m}^3]
$$

$$
M_{\text{total}, i} = \sum_{k=0}^{N_{\text{seg}}-1} \rho_{i, k}\, A\, \Delta x \quad [\text{kg}], \qquad
\Delta M_{\text{th}, i} = M_{\text{total}, i} - M_{\text{total}, 0} \quad [\text{kg}]
$$

### 2.4 Zero-Intercept Ordinary Least Squares Fit (`:68-93`)
Sample $i = 0$ is excluded (`idx = slice(1, None)`, `:68`) because $\Delta M_{\text{th}, 0} = \Delta M_{\text{DCS}, 0} = t_0 = 0$ identically. On $i = 1, \dots, n-1$, the design matrix $\mathbf{X} \in \mathbb{R}^{(n-1)\times 2}$ and observation vector $\mathbf{y} \in \mathbb{R}^{n-1}$ are (`:71-77`):

$$
\mathbf{X} = \begin{bmatrix} \Delta M_{\text{DCS}, 1} & t_1 \\ \vdots & \vdots \\ \Delta M_{\text{DCS}, n-1} & t_{n-1} \end{bmatrix}, \qquad
\mathbf{y} = \begin{bmatrix} \Delta M_{\text{th}, 1} \\ \vdots \\ \Delta M_{\text{th}, n-1} \end{bmatrix}
$$

Minimizing $\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$ via SVD pseudo-inverse (`np.linalg.lstsq(X, y, rcond=None)`, `:80`) yields $\boldsymbol{\beta} = [k_c,\ b]^\top$:

$$
\widehat{\Delta M}_{\text{th}, i} = \begin{cases} 0, & i = 0 \\ k_c \, \Delta M_{\text{DCS}, i} + b \, t_i, & i \ge 1 \end{cases}
$$

Derived drift parameters (`:89-92`) and goodness-of-fit metrics (`engine/utils.py:42-95`, evaluated on `idx = 1..n-1`, `:107-108`):

$$
b_{\text{t/day}} = \frac{24 \, b}{1000} \quad [\text{t/day}], \qquad
\varepsilon_{\text{inlet}} = -\frac{b}{3600} \quad [\text{kg/s}]
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{n-1}\left(y_i - \hat{y}_i\right)^2}{\sum_{i=1}^{n-1}\left(y_i - \bar{y}\right)^2}, \qquad
\text{RMSE} = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n-1}\left(y_i - \hat{y}_i\right)^2} \quad [\text{kg}]
$$

*(Sign convention in the engine: when $b < 0$, $\Delta M_{\text{DCS}}$ grows faster than $\Delta M_{\text{th}}$, meaning raw net metered inflow exceeds true inventory accumulation by $\varepsilon_{\text{inlet}} = -b / 3600 > 0$. In `engine/simulation.py:530-547`, `'policy': 'inlet'` subtracts $\varepsilon_{\text{inlet}}$ from `inlet_flow_func(t)`, `'outlet'` adds $\varepsilon_{\text{inlet}}$ to `outlet_flow_func(t)`, and `'split'` subtracts $\frac{1}{2}\varepsilon_{\text{inlet}}$ at the inlet while adding $\frac{1}{2}\varepsilon_{\text{inlet}}$ at the outlet—see [simulation.md](simulation.md).)*

---

## 3. Input Dataset Specification (`data/TRANSIENT.csv`)

Shipped empirical dataset: [data/TRANSIENT.csv](../../data/TRANSIENT.csv)
- **Row count**: **371 hourly data rows** (`len(df) == 371`; 1 header line + 371 records = 372 lines total, note `wc -l` prints `371` because the final line has no trailing `\n`), spanning `2026-02-06 00:00:00` to `2026-02-21 10:00:00` ($370\ \text{hours} \approx 15.42\ \text{days}$).
- **Raw header quirk**: `DATE,INLET Q ,INLET P,INLET T,OUTLET Q,OUTLET P,OUTLET T` — note the **trailing space** in `'INLET Q '`. Both `geo_kc_calibration.py:274` and `GUI/tabs/transient.py:196` execute `df.columns = df.columns.str.strip()` before calling `run_geo_calibration_gui`. Direct Python callers **must** strip column names first or `df['INLET Q']` raises `KeyError`.

| Column (stripped) | Physical Quantity | Field CSV Units | How `geo_kc_calibration.py` Treats It |
|---|---|---|---|
| `DATE` | Timestamp | ISO datetime (`YYYY-MM-DD HH:MM:SS`) | Used **only** as Plotly x-axis labels (`:147, 226`); time integration hardcodes $1\ \text{h}$ steps. |
| `INLET Q` | KBA inlet mass flow | $\text{kg/s}$ ($\sim 114\text{–}127$) | Multiplied by $3600\ \text{s/h}$ in trapezoidal integral (`:170`). |
| `INLET P` | KBA inlet pressure | $\text{barg}$ ($\sim 68.8\text{–}70.1$) | Passed **directly** to `compute_density` as `P_bar` without adding $1.01325\ \text{bar}$ (`:181-192`; see Bug #2). |
| `INLET T` | KBA inlet temperature | ${}^\circ\text{C}$ ($\sim 45.8\text{–}50.3$) | Passed in ${}^\circ\text{C}$ to `temperature_profile` (linear in $T$, so ${}^\circ\text{C}$ works identically to K) and shifted $+273.15$ inside `compute_density`. |
| `OUTLET Q` | HRM outlet mass flow | $\text{kg/s}$ ($\sim 113.8\text{–}115.1$) | Subtracted from `INLET Q` (`net_flow = q_in - q_out`, `:160`). |
| `OUTLET P` | HRM outlet pressure | $\text{barg}$ ($\sim 63.0\text{–}64.8$) | Passed **directly** to `compute_density` without $+1.01325\ \text{bar}$. |
| `OUTLET T` | HRM outlet temperature | ${}^\circ\text{C}$ ($\sim 16.9\text{–}19.3$) | Downstream endpoint of `temperature_profile`. |

---

## 4. Function Reference

### 4.1 `fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)` (`geo_kc_calibration.py:41-109`)
```python
def fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours) -> dict:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `delta_M_dcs` | `np.ndarray` `(n,)` | kg | *(required)* | Cumulative mass inventory change from integrated boundary flow meters ($\Delta M_{\text{DCS},0} = 0$). |
| `delta_M_th` | `np.ndarray` `(n,)` | kg | *(required)* | Cumulative theoretical inventory change from spatial PVT integration ($\Delta M_{\text{th},0} = 0$). |
| `time_hours` | `np.ndarray` `(n,)` | hours | *(required)* | Elapsed time vector ($t_0 = 0$). |

#### Return Dictionary Schema (`:94-109`)
| Key | Type | Units | Value / Formula |
|---|---|---|---|
| `'name'` | `str` | — | `'Calibrated (Mean k_c) + Drift'` |
| `'id'` | `str` | — | `'calibrated'` |
| `'kc_mean'` | `float` | dimensionless | Fitted slope $k_c = \beta_0$ |
| `'drift_kg_per_h'` | `float` | $\text{kg/h}$ | Fitted drift rate $b = \beta_1$ |
| `'eps_inlet_kg_per_s'` | `float` | $\text{kg/s}$ | $-b / 3600.0$ |
| `'params'` | `dict` | mixed | Display dict with keys `'k_c (mean)'`, `'drift [kg/h]'`, `'drift [t/day]'`, `'eps_inlet [kg/s]'` |
| `'prediction'` | `np.ndarray` `(n,)` | kg | $\hat{y}_0 = 0$; $\hat{y}_i = k_c \Delta M_{\text{DCS},i} + b t_i$ for $i \ge 1$ |
| `'r2'` | `float` | dimensionless | `r_squared(delta_M_th[1:], pred[1:])` |
| `'rmse'` | `float` | kg | `rmse(delta_M_th[1:], pred[1:])` (divide by `1000` for tonnes, as GUI does at `transient.py:278`) |

---

### 4.2 `run_geo_calibration_gui(df, pipeline_config, npz_path, callback=None)` (`geo_kc_calibration.py:115-267`)
```python
def run_geo_calibration_gui(df, pipeline_config, npz_path, callback=None) -> dict:
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `df` | `pd.DataFrame` | see §3 | *(required)* | Chronologically ordered DCS DataFrame containing `'DATE'`, `'INLET Q'`, `'OUTLET Q'`, `'INLET P'`, `'OUTLET P'`, `'INLET T'`, `'OUTLET T'`. |
| `pipeline_config` | `dict` | SI | *(required)* | Must contain `'length'` [m] and `'diameter'` [m]; optional `'n_segments'` (`int`, defaults to `50` at `:175`). |
| `npz_path` | `str \| Path` | path | *(required)* | Path to PVT `.npz` lookup archive; HTML report is saved into `Path(npz_path).parent`. |
| `callback` | `Optional[Callable[[str], None]]` | — | `None` | Optional progress logger invoked 5 times (`"Initializing calibration..."`, `"Integrating volume and theoretical mass..."`, `"Discretizing and evaluating spatial PVT grids..."`, `"Fitting calibrated model..."`, `"Generating Plotly HTML report..."`, `"Done."`). |

#### Step-by-Step Execution & Outputs
1. Computes `PIPE_AREA`, `PIPE_VOLUME`, extracts numpy arrays from `df`, and builds `time_hours = np.arange(n, dtype=float)` (`:144-162`).
2. Loads `rho_interp = load_density_interpolator(npz_path)` and integrates `delta_M_dcs` via a Python `for` loop (`:165-170`).
3. Evaluates `(n, N_SEG)` grids `P_grid`, `T_grid`, `rho_grid` and computes `delta_M_th = M_total - M_total[0]` (`:175-197`).
4. Calls `model = fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)` (`:201`).
5. Builds a 3-row shared-x dark-theme Plotly figure (`height=900`, row heights `[0.50, 0.25, 0.25]`, `:210-260`):
   - **Row 1** (`Cumulative ΔM [tonnes]`): `ΔM (Theoretical)` (`delta_M_th/1e3`), `ΔM (DCS, raw)` (`delta_M_dcs/1e3`), and `Calibrated (R²=...)` (`model['prediction']/1e3`).
   - **Row 2** (`Residual [tonnes]`): `(delta_M_th - model['prediction'])/1e3` with dashed zero line.
   - **Row 3** (`k_c (mean)`): horizontal constant line at `model['kc_mean']`.
6. Writes standalone HTML (`include_plotlyjs=True`, `auto_open=False`) to `str(Path(npz_path).parent / "geo_kc_calibration_result.html")` (`:261-262`). *(Note: unlike `PVT_lookup.py`, this figure uses only `go.Scatter` traces without `colorbar=dict(titleside=...)`, so it works cleanly under Plotly 7.0.0!)*
7. **Returns**: `{'calibrated': model, 'html_path': output_html}` (`:203-205, 264-267`).

---

## 5. Configuration Keys Consumed & Produced

| Config Key (`configs/simulation_config.json` / GUI `config_dict`) | Consumed / Produced | Default / Shipped Value | Notes |
|---|---|---|---|
| `'length'` | Consumed (`pipeline_config['length']`) | `450085.0` m (GUI from `data/BV_x_z.csv`) / `450000.0` m (`__main__`) | Note `length` is **not** stored directly in `simulation_config.json`; `GUI/main_window.py:1561` derives it from the last `x` coordinate of `elevation_file` (`450085.0` m). |
| `'diameter'` | Consumed (`pipeline_config['diameter']`) | `1.2192` m (48 in) | Internal pipe diameter. |
| `'n_segments'` | Consumed (`pipeline_config.get('n_segments', 50)`) | `50` | Set by `tm_segments_spin` in `GUI/tabs/transient.py:243`. |
| `'pvt_file'` | Consumed (`npz_path`) | `"lookup_tables/gas_properties_mixture_..._table.npz"` | Passed as 3rd argument by `TransientMatchingThread` (`GUI/threads.py:706`). |
| `'tm_file'` | GUI state (`simulation_config.json`) | `"data/TRANSIENT.csv"` | Auto-reloaded by GUI on config import. |
| `'kc_multiplier'` | Produced -> Engine | `1.0` (shipped JSON) | Set from `kc_mean` if `abs(kc_mean) > 0.001` else `1.0` (`GUI/tabs/transient.py:276, 289`). |
| `'drift_info'` | Produced -> Engine | `{"enabled": true, "value": 1.452701740762806, "policy": "inlet"}` | `'value'` receives `eps_inlet_kg_per_s` (`GUI/main_window.py:1555, 2183`). |

---

## 6. Worked Runnable Example

Verified with `./venv/bin/python` from the repository root:

```python
import pandas as pd
from engine.geo_kc_calibration import run_geo_calibration_gui

df = pd.read_csv("data/TRANSIENT.csv", parse_dates=["DATE"])
df.columns = df.columns.str.strip()  # Essential: strips trailing space on 'INLET Q '

res = run_geo_calibration_gui(
    df=df,
    pipeline_config={"length": 450000.0, "diameter": 1.2192, "n_segments": 50},
    npz_path="lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz",
)
m = res["calibrated"]
print(f"Rows      : {len(df)} ({df['DATE'].iloc[0]} -> {df['DATE'].iloc[-1]})")
print(f"k_c       : {m['kc_mean']:.6f}")
print(f"drift b   : {m['drift_kg_per_h']:.2f} kg/h ({m['params']['drift [t/day]']:.2f} t/day)")
print(f"eps_inlet : {m['eps_inlet_kg_per_s']:.6f} kg/s")
print(f"R² / RMSE : R² = {m['r2']:.4f}, RMSE = {m['rmse']/1e3:.2f} tonnes")
print(f"HTML path : {res['html_path']}")
```

Verified output:
```text
Rows      : 371 (2026-02-06 00:00:00 -> 2026-02-21 10:00:00)
k_c       : 1.023809
drift b   : -5568.98 kg/h (-133.66 t/day)
eps_inlet : 1.546938 kg/s
R² / RMSE : R² = 0.9862, RMSE = 173.82 tonnes
HTML path : lookup_tables/geo_kc_calibration_result.html
```
*(Underlying boundary inventories over the 370 h horizon: $M_{\text{total}}(0) = 25\,931.24\ \text{t}$, $M_{\text{total}}(t_{\text{end}}) = 25\,441.24\ \text{t}$, so $\Delta M_{\text{th}}(t_{\text{end}}) = -489.99\ \text{t}$ whereas uncalibrated $\Delta M_{\text{DCS}}(t_{\text{end}}) = +1\,572.39\ \text{t}$—demonstrating why drift correction is indispensable over 15 days.)*

---

## 7. Edge Cases, Gotchas & Known Bugs

1. **Module docstring vs. code regression direction (`:13` vs `:47, 70-80`)**:
   The module header (`:13`) writes $\Delta M_{\text{model}}(t) = k_c \Delta M_{\text{th}}(t) + b t$, whereas `fit_calibrated_model` (`:47, 70-80`) actually regresses **`delta_M_th` ($\mathbf{y}$) onto `[delta_M_dcs, time_hours]` ($\mathbf{X}$)**: $\Delta M_{\text{th}} \approx k_c \Delta M_{\text{DCS}} + b t$. Consequently, $k_c > 1$ means theoretical PVT inventory swings are *larger* than raw flow-meter swings—consistent with scaling theoretical capacitance $V_{\text{eff}} / V_{\text{geom}}$ when the transient ODE integrates $\frac{\partial \rho}{\partial P}\frac{\partial P}{\partial t}$ against boundary mass flows.
2. **Gauge pressure (`barg`) passed as absolute pressure (`bar`) to `compute_density`**:
   Field CSV columns `INLET P` ($\sim 70.06$) and `OUTLET P` ($\sim 64.78$) in `data/TRANSIENT.csv` are in **barg** (per repository convention; compare `p_inlet = 7106325.0 Pa = (70.05 + 1.01325)e5` in `configs/simulation_config.json`). Neither `GUI/tabs/transient.py:191` nor `run_geo_calibration_gui` adds `1.01325` before calling `compute_density(rho_interp, P_grid.ravel(), T_grid.ravel())` (`:192`), which multiplies `P_bar * 1e5` directly. Because $\Delta M_{\text{th}} = M(t) - M(0)$ differences out most constant density offset, the effect on $k_c$ is modest ($\sim 1\text{–}1.5\%$), but $M_{\text{total}}$ is biased low by $\sim 1.4\%$.
3. **Hardcoded 1-hour sampling (`:161, 170`)**:
   `time_hours = np.arange(n, dtype=float)` and the `* 3600.0` factor in the trapezoidal loop ignore actual `DATE` deltas. Passing 5-minute, 15-minute, or irregular/gappy SCADA data silently corrupts both $\Delta M_{\text{DCS}}$ and the units of $b$ and $\varepsilon_{\text{inlet}}$ without warning.
4. **Minimum row count & collinearity**:
   Because index `0` is sliced off (`idx = slice(1, None)`), `len(df) == 1` yields empty `(0, 2)` arrays (`r_squared` / `rmse` return `NaN` / `0.0`), and `len(df) == 2` under-determines the 2-parameter fit. Provide at least $n \ge 4$ non-stationary hours; if net flow is identically constant ($q_{\text{net}}(t) \equiv c$), $\Delta M_{\text{DCS}}(t) = 3600 c \, t$ becomes collinear with $t$, making $\mathbf{X}$ rank-1 (`lstsq` returns minimum-norm split between $k_c$ and $b$).
5. **Misleading docstrings in `GUI/threads.py:680-695` and dead code in `geo_kc_calibration.py`**:
   `TransientMatchingThread` claims to run a *"neural network / XGBoost calibration sub-engine"* to fit a *"machine-learning based transient friction model"*; in reality it calls the 2-parameter OLS linepack fit documented here. Inside `geo_kc_calibration.py`, `P_avg` (`:158`), `T_avg` (`:159`), `dP_dt` (`:162`), `PIPE_VOLUME` (`:145`), and imports `RegularGridInterpolator`, `json`, `os`, `encode_logo_to_base64` (`:23, 27-28, 33`) are remnants of an earlier prototype and are unused.
6. **HTML output location**:
   `output_html = str(Path(npz_path).parent / "geo_kc_calibration_result.html")` (`:261`) writes into the directory containing the `.npz` file (`lookup_tables/` in production), overwriting any previous calibration report. Ensure that directory is writable.

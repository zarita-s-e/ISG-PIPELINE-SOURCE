# Offline PVT Lookup Tables & Density Helpers (`engine/PVT_lookup.py`, `engine/PVT_lookup_multicomponent.py`, `engine/pvt_helpers.py`)

Verified against source code and `./venv/bin/python` (CoolProp `8.0.0`, SciPy `1.11.4`, Plotly `7.0.0`) on 2026-11-30.

---

## 1. Architectural Overview & Consumers

Evaluating the multi-parameter Helmholtz Energy Equation of State (HEOS) inline inside the transient solver across $N$ spatial nodes and thousands of RK45 stages is computationally prohibitive—especially for 10-component real natural gas mixtures requiring iterative Helmholtz mixing rules. Instead, thermophysical properties are pre-solved **offline** over a uniform 2D mesh $(P, T)$ and serialized into compressed NumPy `.npz` archives under `lookup_tables/`.

| Module | Lines | Purpose | CoolProp Backend | Execution Model |
|---|---|---|---|---|
| [engine/PVT_lookup.py](../../engine/PVT_lookup.py) | 687 | Pure-fluid table generator & Plotly surface/contour exporter | `CoolProp.CoolProp.PropsSI` | Sequential nested `(P, T)` loop |
| [engine/PVT_lookup_multicomponent.py](../../engine/PVT_lookup_multicomponent.py) | 602 | Multi-component mixture table generator & Plotly exporter | `CoolProp.AbstractState("HEOS", ...)` | `multiprocessing.Pool` per constant-$P$ isobar |
| [engine/pvt_helpers.py](../../engine/pvt_helpers.py) | 86 | Lightweight `RegularGridInterpolator` wrapper for $\rho(P, T)$ in $(\text{bar}, {}^\circ\text{C})$ | None (reads `.npz`) | Vectorized SciPy bilinear lookup |

### Downstream Consumers & Cross-Links
- **Core physics engine** ([properties.md](properties.md), `engine/properties.py:161-225`): `create_property_functions_from_npz` loads `P_grid`, `T_grid`, `rho_grid`, `drho_dp_grid`, and `viscosity_grid` into contiguous `float64` arrays and returns three closures (`rho_func`, `drho_dp_func`, `viscosity_func`) backed by the Numba bilinear interpolation kernel `bilinear_interp_2d_uniform` (`@njit`). Note `z_factor_grid` is stored in the `.npz` for diagnostics/plotting but is **not** read by `engine/properties.py`.
- **Linepack $k_c$ calibration** ([geo_calibration.md](geo_calibration.md), `engine/geo_kc_calibration.py:34,165,192`): imports `load_density_interpolator` and `compute_density` from `engine.pvt_helpers`.
- **PyQt6 GUI**:
  - `GUI/threads.py:24-137` (`PVTGenerationThread`, `PVTGenerationThreadMulti`): runs the generators off the UI thread.
  - `GUI/main_window.py:1905-1980`: normalizes UI mole-fraction inputs, builds `PVT_lookup_multicomponent.LookupTableConfig`, and launches `PVTGenerationThreadMulti`.
  - `GUI/tabs/fluid.py:296-375`: validates uploaded `.npz` files against required keys `['P_grid', 'T_grid', 'rho_grid', 'drho_dp_grid', 'viscosity_grid']` (`:312`) and opens HTML plots in `lookup_tables/`.
- **Synthetic data generation** (`data_generation/config.py`): resolves `os.path.basename(pvt_file)` under `<repo>/lookup_tables/`.

---

## 2. Thermodynamic Equations

At every grid point $(P_i, T_j)$ with absolute pressure $P_i \in [p_{\min}, p_{\max}]$ [Pa] and absolute temperature $T_j \in [T_{\min}, T_{\max}]$ [K], four state properties are computed:

### 2.1 Pure Fluids (`PVT_lookup.py:121-167`)
Queried via `CoolProp.CoolProp.PropsSI(..., 'P', P, 'T', T, fluid_name)`:

$$
\rho(P, T) = \operatorname{PropsSI}(\texttt{'D'}, P, T) \quad [\text{kg/m}^3], \qquad
\mu(P, T) = \operatorname{PropsSI}(\texttt{'V'}, P, T) \quad [\text{Pa}\cdot\text{s}]
$$

CoolProp exposes isothermal compressibility $\kappa_T = \frac{1}{\rho}\left(\frac{\partial \rho}{\partial P}\right)_T$ [$\text{Pa}^{-1}$], from which the mass-continuity Jacobian derivative is recovered (`:155-156`):

$$
\left(\frac{\partial \rho}{\partial P}\right)_T = \rho(P, T) \, \kappa_T(P, T) \quad \left[\frac{\text{kg}}{\text{m}^3 \cdot \text{Pa}}\right]
$$

Real-gas compressibility factor $Z$ (`:159-160`):

$$
R_{\text{spec}} = \frac{R_u}{M} = \frac{\operatorname{PropsSI}(\texttt{'GAS\_CONSTANT'}, \text{fluid})}{\operatorname{PropsSI}(\texttt{'M'}, \text{fluid})} \quad \left[\frac{\text{J}}{\text{kg}\cdot\text{K}}\right], \qquad
Z(P, T) = \frac{P}{\rho \, R_{\text{spec}} \, T} \quad [-]
$$

### 2.2 Multi-Component Mixtures (`PVT_lookup_multicomponent.py:37-144`)
Given raw component amounts $\{c_k\}_{k=1}^{K}$ (`comp_dict`), non-positive components are filtered out and mole fractions are normalized strictly to unity (`build_heos_mix_string`, `:49-53`):

$$
x_k = \frac{c_k}{\sum_{m:\, c_m > 0} c_m} \quad \forall k \text{ with } c_k > 0, \qquad \sum_k x_k = 1
$$

An `AbstractState("HEOS", "Comp1&Comp2&...")` instance is initialized once per isobar, configured via `state.set_mole_fractions(mole_fracs)`, and updated via `state.update(CP.PT_INPUTS, P, T)` (`:69-73`, `:119-129`). Properties use analytical Helmholtz partial derivatives (`:76-85`, `:131-134`):

$$
\rho = \texttt{state.rhomass()}, \qquad
\mu = \texttt{state.viscosity()}, \qquad
\left(\frac{\partial \rho}{\partial P}\right)_T = \texttt{state.first\_partial\_deriv}(\texttt{iDmass}, \texttt{iP}, \texttt{iT})
$$

$$
R_{\text{spec}} = \frac{\operatorname{PropsSI}(\texttt{'GAS\_CONSTANT'}, \texttt{'Methane'})}{\texttt{state.molar\_mass()}}, \qquad
Z = \frac{P}{\rho \, R_{\text{spec}} \, T}
$$

*(Here `'Methane'` is passed to `PropsSI('GAS_CONSTANT', ...)` solely because CoolProp's 1-output `PropsSI` requires a fluid string even when returning the universal gas constant $R_u = 8.314462618\ \text{J/(mol}\cdot\text{K)}$.)*

### 2.3 Invalid-Point Imputation (Nearest-Neighbour EDT)
If CoolProp raises an exception (e.g., $(P_i, T_j)$ lies inside the two-phase vapour–liquid envelope or below the triple point), the point is recorded as `NaN` and `self.failed_points` is incremented. Calling `handle_invalid_points()` (`PVT_lookup.py:194-220`, `PVT_lookup_multicomponent.py:269-294`) repairs each 2D grid $G \in \{\rho, \mu, \partial\rho/\partial P, Z\}$ independently using the Euclidean Distance Transform (`scipy.ndimage.distance_transform_edt`) in **grid-index space**:

$$
(i^*, j^*) = \arg\min_{(u, v):\, \text{isfinite}(G_{u,v})} \sqrt{(i - u)^2 + (j - v)^2}, \qquad G_{i,j} \leftarrow G_{i^*, j^*}
$$

---

## 3. Compressed `.npz` Archive Schema & Shipped Assets

Both `GasPropertyTableGenerator.save_lookup_table` (`PVT_lookup.py:246-284`) and `MultiComponentGasPropertyTableGenerator.save_lookup_table` (`PVT_lookup_multicomponent.py:296-331`) call `np.savez_compressed` with identical array keys:

| Key | Dtype & Shape | Units | Description |
|---|---|---|---|
| `P_grid` | `float64 (nP,)` | Pa (abs) | `np.linspace(p_min, p_max, nP)` |
| `T_grid` | `float64 (nT,)` | K | `np.linspace(T_min, T_max, nT)` |
| `rho_grid` | `float64 (nP, nT)` | $\text{kg/m}^3$ | Mass density $\rho(P_i, T_j)$; axis 0 is $P$, axis 1 is $T$ |
| `viscosity_grid` | `float64 (nP, nT)` | $\text{Pa}\cdot\text{s}$ | Dynamic viscosity $\mu(P_i, T_j)$ |
| `drho_dp_grid` | `float64 (nP, nT)` | $\text{kg/(m}^3\cdot\text{Pa)}$ | Isothermal derivative $(\partial\rho/\partial P)_T(P_i, T_j)$ |
| `z_factor_grid` | `float64 (nP, nT)` | dimensionless | Compressibility factor $Z(P_i, T_j)$ |
| `metadata` | `0-d str (<U...)` | JSON string | Decode via `json.loads(str(data['metadata']))` |

### `metadata` JSON Keys
- **Common keys**: `fluid_name` (`str`), `p_min` (`float`, Pa), `p_max` (`float`, Pa), `T_min` (`float`, K), `T_max` (`float`, K), `nP` (`int`), `nT` (`int`), `generation_time` (`str`, `"%Y-%m-%d %H:%M:%S"`), `computation_time_sec` (`float`), `failed_points` (`int`), `total_points` (`int`, `nP * nT`).
- **Mixture-only extra keys** (`PVT_lookup_multicomponent.py:303-317`):
  - `fluid_name` is hardcoded to `'Multi-Component Mixture'`.
  - `mixture_name` (`str`): top-3 species tag, e.g. `'Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct'`.
  - `composition` (`Dict[str, float]`): raw `self.composition` dictionary passed in `LookupTableConfig`.

### Default Output Filenames
- **Pure fluid**: `gas_properties_{fluid_name.lower()}_table.npz` (`PVT_lookup.py:252`).
- **Mixture**: `gas_properties_mixture_{mixture_name}_table.npz` (`PVT_lookup_multicomponent.py:299`).
- **Plotly HTML diagnostics** (written to `output_dir` when plotting is enabled; 4 properties $\times$ 2 chart types = 8 HTML files per run):
  - Pure 3D surfaces (`PVT_lookup.py:499-500`): `{density,viscosity,drho_dp,compressibility_factor}_{fluid_name.lower()}.html`
  - Pure 2D contours (`PVT_lookup.py:573-574`): `{density,viscosity,drho_dp,compressibility_factor}_contour_{fluid_name.lower()}.html`
  - Mixture 3D surfaces (`PVT_lookup_multicomponent.py:465`): `{density,viscosity,drho_dp,compressibility_factor}_{mixture_name}.html`
  - Mixture 2D contours (`PVT_lookup_multicomponent.py:564`): `{density,viscosity,drho_dp,compressibility_factor}_contour_{mixture_name}.html`

### Shipped `lookup_tables/` Inventory
Referenced by `configs/simulation_config.json` (`"pvt_file": "lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"`):
- **Single shipped `.npz` archive**: `gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz`
  - Grid: $50 \times 50 = 2500$ points, $P \in [10^5, 10^7]\ \text{Pa}$ ($1\text{–}100\ \text{bar abs}$), $T \in [230.0, 350.0]\ \text{K}$ ($-43.15\text{ to }76.85\ {}^\circ\text{C}$).
  - Normalized 10-species ISG composition: `Methane: 0.963930`, `Nitrogen: 0.021851`, `Ethane: 0.012164`, `Propane: 0.001440`, `IsoButane: 0.000175`, `n-Butane: 0.000163`, `CarbonDioxide: 0.000156`, `Isopentane: 0.000066`, `n-Hexane: 0.000035`, `n-Pentane: 0.000020`.
  - Generation stats in `metadata`: `failed_points = 0`, `computation_time_sec = 108.83`, `generation_time = "2026-04-16 10:39:15"`.
  - **Actual array integrity**: `rho_grid`, `drho_dp_grid`, and `z_factor_grid` contain `0` `NaN`s, **but `viscosity_grid` contains 418 `NaN` cells** ($16.7\%$ of the mesh) across $P \in [11.10, 100.0]\ \text{bar abs}$ and $T \in [230.0, 288.78]\ \text{K}$ ($\le 15.63\ {}^\circ\text{C}$) — see Known Bug #2 below for why `failed_points` still reported `0` and why `handle_invalid_points()` was bypassed.
- **33 HTML files** (gitignored / diagnostic): 8 plots each for 4 historical compositions (`Methane_100.0pct`, `Methane_88.4pct_Water_8.0pct_Nitrogen_2.2pct`, `Methane_93.4pct_Water_3.0pct_Nitrogen_2.2pct`, `Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct`) plus `geo_kc_calibration_result.html`.

---

## 4. Module Reference: `engine/PVT_lookup.py` (Pure Fluids)

### 4.1 `LookupTableConfig` (`PVT_lookup.py:41-71`)
```python
@dataclass
class LookupTableConfig:
    fluid_name: str
    p_min: float
    p_max: float
    T_min: float
    T_max: float
    nP: int
    nT: int
    output_dir: str
```

| Field | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `fluid_name` | `str` | — | *(required)* | Canonical CoolProp pure-fluid identifier (e.g. `'Methane'`, `'Nitrogen'`, `'CarbonDioxide'`). |
| `p_min` | `float` | Pa (abs) | *(required)* | Lower bound of pressure grid. |
| `p_max` | `float` | Pa (abs) | *(required)* | Upper bound of pressure grid. |
| `T_min` | `float` | K | *(required)* | Lower bound of temperature grid. |
| `T_max` | `float` | K | *(required)* | Upper bound of temperature grid. |
| `nP` | `int` | count | *(required)* | Number of uniform pressure grid points ($\ge 2$ for engine `dP` calculation). |
| `nT` | `int` | count | *(required)* | Number of uniform temperature grid points ($\ge 2$ for engine `dT` calculation). |
| `output_dir` | `str` | path | *(required)* | Destination folder for `.npz` and `.html` files (created via `os.makedirs(..., exist_ok=True)`). |

### 4.2 `GasPropertyTableGenerator` (`PVT_lookup.py:73-602`)

#### `__init__(self, config: LookupTableConfig)` (`:82-106`)
Creates `config.output_dir`, initializes 1D coordinate vectors `self.P_grid` (`(nP,)`) and `self.T_grid` (`(nT,)`), allocates `NaN`-filled `(nP, nT)` arrays (`rho_grid`, `viscosity_grid`, `drho_dp_grid`, `z_factor_grid`), sets counters (`computation_time = 0.0`, `failed_points = 0`, `total_points = nP * nT`), and sets `self.logo_path = "assets/In-Salah-Gas-Bordered.png"`, `self.logo_scale_coef = 0.3`.

#### `encode_logo_to_base64(self) -> Optional[str]` (`:108-119`)
Reads `self.logo_path` from disk and returns `"data:image/png;base64,..."`, or prints a warning and returns `None` if missing/unreadable.

#### `compute_properties_at_point(self, P: float, T: float) -> Tuple[float, float, float, float]` (`:121-167`)
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `P` | `float` | Pa (abs) | *(required)* | Thermodynamic pressure. |
| `T` | `float` | K | *(required)* | Thermodynamic temperature. |

- **Returns**: `(rho, viscosity, drho_dp, z_factor)` in $(\text{kg/m}^3,\ \text{Pa}\cdot\text{s},\ \text{kg/(m}^3\cdot\text{Pa)},\ -)$. On any CoolProp exception, logs a warning with $P$ in bar and $T$ in K and returns `(np.nan, np.nan, np.nan, np.nan)`.

#### `fill_property_grids(self) -> None` (`:169-192`)
Loops sequentially over `i, P in enumerate(self.P_grid)` (printing progress every isobar) and `j, T in enumerate(self.T_grid)`, populating all four 2D grids, incrementing `self.failed_points` whenever `not np.isfinite(rho)`, and recording `self.computation_time` [s].

#### `handle_invalid_points(self) -> None` (`:194-220`)
Applies `scipy.ndimage.distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)` in-place across `[rho_grid, viscosity_grid, drho_dp_grid, z_factor_grid]`. Raises `RuntimeError("No valid points in property grid!")` if an entire grid is `NaN`.

#### `create_interpolators(self) -> Dict[str, RegularGridInterpolator]` (`:222-244`)
Constructs and returns `{'density': ..., 'viscosity': ..., 'drho_dp': ..., 'z_factor': ...}`, each a `RegularGridInterpolator((self.P_grid, self.T_grid), grid, method='linear', bounds_error=False, fill_value=None)`. Used by `main()` for midpoint verification.

#### `save_lookup_table(self, filename: str = None) -> str` (`:246-284`)
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `filename` | `Optional[str]` | — | `None` | Basename inside `config.output_dir`. Defaults to `f"gas_properties_{self.fluid_name.lower()}_table.npz"`. |

- **Returns**: `filepath` (`str`) written via `np.savez_compressed`.

#### `validate_table(self) -> Dict[str, Any]` (`:286-309`)
Prints a formatted summary banner and returns:
`{'min_density', 'max_density', 'min_viscosity', 'max_viscosity', 'min_z_factor', 'max_z_factor', 'computation_time_sec', 'failed_points', 'success_rate'}` where `success_rate = (1 - failed_points / total_points) * 100`.

#### `sanitize_filename(self, name: str) -> str` (`:311-331`)
Replaces filesystem-unsafe and Greek characters (`'/' -> '_per_'`, `'\\'`, `':'`, `'*'`, `'?'`, `'"'`, `'<'`, `'>'`, `'|'` -> `'_'`, `'ρ' -> 'rho'`, `'∂' -> 'd'`).

#### Layout & Plotly Methods
- `create_dark_theme_layout(self, title: str, zaxis_title: str) -> dict` (`:333-396`): 1850$\times$970 dark 3D scene (`Pressure (bar)` on x, `Temperature (K)` on y, `zaxis_title` on z, monospace white fonts, optional base64 logo image).
- `create_dark_contour_layout(self, title: str) -> dict` (`:398-447`): 1850$\times$970 dark 2D layout (`Pressure (bar)` vs `Temperature (K)`).
- `plot_property_surfaces_plotly(self, save_plots: bool = True) -> None` (`:449-528`): builds `go.Surface` with `indexing='ij'` mesh `(P_grid/1e5, T_grid)` for Density (`Viridis`), Viscosity (`Plasma`), `drho_dP` (`Hot`), and Compressibility Factor (`RdYlBu`). Writes standalone offline HTML (`include_plotlyjs=True`) when `save_plots=True`, else calls `fig.show()`. *(See Known Bug #1 regarding Plotly 7.)*
- `plot_property_contours_plotly(self, save_plots: bool = True) -> None` (`:530-602`): builds `go.Contour` (`coloring='heatmap'`, `showlabels=True`) for the same four properties.

#### `main() -> None` (`:604-684`)
Standalone CLI entry point with hardcoded constants (`FLUID_NAME = "Methane"`, `P_MIN_BAR = 40.0`, `P_MAX_BAR = 80.0`, `T_MIN = 280.0`, `T_MAX = 330.0`, `N_PRESSURE_POINTS = 100`, `N_TEMPERATURE_POINTS = 100`, `OUTPUT_DIR = "./lookup_tables"`, `GENERATE_PLOTS = True`, `GENERATE_CONTOURS = True`). Runs generation, validation, saving, plotting, and a midpoint spot-check.

---

## 5. Module Reference: `engine/PVT_lookup_multicomponent.py` (Mixtures)

### 5.1 Module-Level Functions

#### `build_heos_mix_string(comp_dict) -> Tuple[str, List[float]]` (`:37-53`)
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `comp_dict` | `Dict[str, float]` | mole fraction / % | *(required)* | Mapping `{CoolProp_species_name: amount}`. Zero/negative entries are stripped; remaining positive entries are normalized to sum to `1.0`. |

- **Returns**: `(mix_string, mole_fracs)` — e.g. `("Nitrogen&Methane&Ethane", [0.022, 0.966, 0.012])`.
- **Raises**: `ValueError("Empty composition dictionary supplied.")` if `comp_dict` is empty; `ZeroDivisionError` if `comp_dict` is non-empty but sums to `0.0` (the GUI guards against this via `engine.utils.normalize_composition`).

#### `compute_props_heos(comp_dict, T, P) -> Dict[str, Any]` (`:56-96`)
Single-state convenience evaluator (not used inside the parallel grid loop, useful for point checks and tests).
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `comp_dict` | `Dict[str, float]` | mole fraction | *(required)* | Mixture composition dictionary. |
| `T` | `float` | K | *(required)* | Temperature (**note argument order `(comp_dict, T, P)`**, opposite to `(P, T)` in `PVT_lookup.py`!). |
| `P` | `float` | Pa (abs) | *(required)* | Absolute pressure. |

- **Returns**: `dict` with keys `'mix_string'` (`"HEOS::..."`), `'mole_fractions'`, `'T_K'`, `'P_Pa'`, `'density_kg_m3'`, `'drhodP_kg_m3_per_Pa'`, `'viscosity_Pa_s'`, `'z_factor'`.

#### `_compute_pressure_slice(args) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]` (`:99-144`)
Top-level picklable worker function dispatched by `multiprocessing.Pool.imap`.
- **Parameter `args`**: 4-tuple `(i, P, T_grid, comp_dict)` where `i` (`int`) is the pressure row index, `P` (`float`, Pa) is the constant isobar pressure, `T_grid` (`np.ndarray`, K) is the full 1D temperature array of length `nT`, and `comp_dict` (`dict`) is the mixture composition.
- **Algorithm**: Instantiates `AbstractState("HEOS", mix_string)` **once** for isobar `P`, computes `R_specific` once, then sweeps all `j, T in enumerate(T_grid)` calling `state.update(CP.PT_INPUTS, P, T)`. Points that throw exceptions leave `NaN` in the output row and increment `failed`. If `AbstractState` construction itself fails, sets `failed = nT`.
- **Returns**: `(i, rho_row, visc_row, drhodp_row, z_row, failed)`.

### 5.2 `LookupTableConfig` (`PVT_lookup_multicomponent.py:148-159`)
Identical to pure-fluid `LookupTableConfig`, except `fluid_name: str` is replaced by `composition: Dict[str, float]` (`{CoolProp_species_name: mole_fraction}`).

### 5.3 `MultiComponentGasPropertyTableGenerator` (`PVT_lookup_multicomponent.py:162-567`)
Shares the same grid lifecycle and `.npz` contract as `GasPropertyTableGenerator`, with these differences:
- `_create_mixture_name(self) -> str` (`:189-194`): sorts `self.composition` descending by mole fraction, formats the top 3 entries as `f"{comp}_{frac:.1%}"`, joins with `'_'`, and replaces `'%'` with `'pct'` (e.g. `'Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct'`). Note it formats raw `self.composition` values before normalization—pass normalized mole fractions so `:.1%` prints true percentages.
- `fill_property_grids(self, use_parallel=True, n_processes=None) -> None` (`:208-267`):
  | Parameter | Type | Units | Default | Meaning |
  |---|---|---|---|---|
  | `use_parallel` | `bool` | — | `True` | If `True`, distributes `nP` isobars across a `multiprocessing.Pool`; if `False`, runs `_compute_pressure_slice` sequentially in-process. |
  | `n_processes` | `Optional[int]` | workers | `None` | Worker count; when `None`, defaults to `max(1, cpu_count() - 1)`. |
- Does **not** implement `create_interpolators` or `sanitize_filename` (mixture HTML filenames use `title.lower().replace(' ', '_')` directly at `:465, 564`).
- Standalone `__main__` block (`:571-602`): builds a $50 \times 50$ table over $P \in [40, 80]\ \text{bar}$, $T \in [280, 330]\ \text{K}$ for the 10-species ISG gas composition into `./lookup_tables`.

---

## 6. Module Reference: `engine/pvt_helpers.py`

### 6.1 `load_density_interpolator(npz_path)` (`pvt_helpers.py:18-52`)
```python
def load_density_interpolator(npz_path) -> RegularGridInterpolator:
```
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `npz_path` | `str \| Path` | path | *(required)* | Path to a PVT `.npz` archive containing `'P_grid'`, `'T_grid'`, `'rho_grid'`. |

- **Returns**: `scipy.interpolate.RegularGridInterpolator((P_grid, T_grid), rho_grid, method='linear', bounds_error=False, fill_value=None)`. Expects query coordinates in **SI units `(P [Pa], T [K])`** and returns $\rho$ in $\text{kg/m}^3$. Out-of-domain queries linearly extrapolate without raising `ValueError`.

### 6.2 `compute_density(interpolator, P_bar, T_degC)` (`pvt_helpers.py:54-86`)
```python
def compute_density(interpolator, P_bar, T_degC) -> np.ndarray:
```
| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `interpolator` | `RegularGridInterpolator` | — | *(required)* | Interpolator returned by `load_density_interpolator`. |
| `P_bar` | `float \| np.ndarray` | **bar (abs)** | *(required)* | Gas pressure multiplied directly by $10^5$ (`P_pa = P_bar * 1e5`, `:79`). |
| `T_degC` | `float \| np.ndarray` | ${}^\circ\text{C}$ | *(required)* | Gas temperature shifted by $+273.15$ (`T_K = T_degC + 273.15`, `:82`). |

- **Algorithm**: Converts units, stacks query points via `pts = np.column_stack([P_pa, T_K])` (`:85`), and returns `interpolator(pts)` (`np.ndarray` of shape `(N,)` in $\text{kg/m}^3$; even scalar inputs return a 1-element `(1,)` `ndarray`).

---

## 7. Configuration Keys Consumed

| Source File | Key(s) | Default / Shipped Value | Notes |
|---|---|---|---|
| `configs/simulation_config.json` | `"pvt_file"` | `"lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"` | Loaded by GUI, `engine/properties.py`, and `data_generation` (which extracts basename only). |
| `configs/simulation_config.json` | `"fluid_name"` | `"Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct"` | Checked against `metadata['fluid_name']` in `engine/properties.py:189` (triggers benign mismatch warning on mixtures). |
| `configs/simulation_config.json` | `"gas_composition"` | 15-species dict (10 non-zero, 5 zero: `Neopentane`, `n-Heptane`..`n-Decane`) | Populates the GUI Fluid tab mole-fraction table for `PVT_lookup_multicomponent`. |

---

## 8. Worked Runnable Example

Verified with `./venv/bin/python` from the repository root:

```python
import json
import numpy as np
from engine.PVT_lookup import LookupTableConfig as PureConfig, GasPropertyTableGenerator
from engine.PVT_lookup_multicomponent import compute_props_heos
from engine.pvt_helpers import load_density_interpolator, compute_density

with open("configs/simulation_config.json") as f:
    sim_cfg = json.load(f)

# 1. Exact HEOS evaluation on the 10-active-species ISG mixture at 70 bar abs, 20 °C (293.15 K)
heos = compute_props_heos(sim_cfg["gas_composition"], T=293.15, P=70e5)
print(f"HEOS exact mixture : rho={heos['density_kg_m3']:.5f} kg/m³, "
      f"mu={heos['viscosity_Pa_s']:.3e} Pa·s, "
      f"drho/dP={heos['drhodP_kg_m3_per_Pa']:.3e}, Z={heos['z_factor']:.6f}")
# -> HEOS exact mixture : rho=54.05485 kg/m³, mu=1.271e-05 Pa·s, drho/dP=8.650e-06, Z=0.878831

# 2. Fast bilinear lookup from the shipped 50x50 NPZ table at the same state
rho_interp = load_density_interpolator(sim_cfg["pvt_file"])
rho_tab = compute_density(rho_interp, P_bar=np.array([70.0]), T_degC=np.array([20.0]))[0]
print(f"50x50 NPZ bilinear : rho={rho_tab:.5f} kg/m³ (interp error = {abs(rho_tab - heos['density_kg_m3']):.4f} kg/m³)")
# -> 50x50 NPZ bilinear : rho=54.05754 kg/m³ (interp error = 0.0027 kg/m³, i.e. 0.005%)

# 3. Compare against pure Methane at the same (P, T)
pure_gen = GasPropertyTableGenerator(PureConfig("Methane", 40e5, 80e5, 280.0, 330.0, 5, 5, "/tmp/demo_pvt"))
rho_ch4, mu_ch4, drhodp_ch4, z_ch4 = pure_gen.compute_properties_at_point(70e5, 293.15)
print(f"Pure Methane HEOS  : rho={rho_ch4:.5f} kg/m³, Z={z_ch4:.6f}")
# -> Pure Methane HEOS  : rho=52.34814 kg/m³, Z=0.880137 (3.2% lighter than ISG gas!)
```

---

## 9. Edge Cases & Known Bugs

1. **Plotly $\ge 6.0 / 7.0$ `titleside` crash after saving `.npz`**:
   Both `PVT_lookup.py` (`:476, 554`) and `PVT_lookup_multicomponent.py` (`:450, 545`) pass `colorbar=dict(..., titleside='right')` inside `go.Surface` and `go.Contour`. Removed in modern Plotly schemas (venv has `plotly==7.0.0`), this raises `ValueError: Invalid property specified for object of type plotly.graph_objs.surface.ColorBar: 'titleside'`. Because `go.Figure(...)` is constructed **outside** the `try/except` block (`PVT_lookup.py:463-503`), the exception is uncaught. In `GUI/threads.py:59-75` (`PVTGenerationThread`), `save_lookup_table()` runs at Step 4 **before** plotting at Step 5, so the `.npz` file is written cleanly to `lookup_tables/`, but the thread then emits `self.error` instead of `self.finished` (`PVTGenerationThreadMulti` in `GUI/threads.py:92-135` omits Step 5 HTML plot calls and therefore completes without hitting this crash!).
2. **418 un-imputed `NaN` cells in shipped `viscosity_grid` (`failed_points == 0` blind spot)**:
   In `_compute_pressure_slice` (`PVT_lookup_multicomponent.py:131-138`), CoolProp's `state.viscosity()` returns `float('nan')` **without raising an exception** inside/near the cricondentherm/two-phase region, while `rhomass()`, `first_partial_deriv(...)`, and `z_factor` succeed; hence `failed` stays `0` (similarly, `PVT_lookup.py:189` checks only `if not np.isfinite(rho): self.failed_points += 1`). Both `GUI/threads.py:55` and `GUI/threads.py:119` guard imputation behind `if generator.failed_points > 0: generator.handle_invalid_points()`. Because `failed_points == 0`, the GUI **skipped** `handle_invalid_points()`, leaving **418 `NaN` entries in `viscosity_grid`** of the shipped `.npz` over $P \in [11.10, 100.0]\ \text{bar abs}$, $T \in [230.0, 288.78]\ \text{K}$ ($\le 15.63\ {}^\circ\text{C}$). Notably, field HRM winter outlet temperatures reach $16.92\ {}^\circ\text{C}$ ($290.07\ \text{K}$ in `data/TRANSIENT.csv`)—only $1.3\ \text{K}$ above the `NaN` boundary! Any simulation or synthetic scenario cooling below $288.78\ \text{K}$ propagates `NaN` viscosity into Reynolds/Haaland friction calculations (unless `engine/properties.py` or `friction.py` falls back). Standalone `__main__` blocks call `handle_invalid_points()` unconditionally (`PVT_lookup.py:654`, `PVT_lookup_multicomponent.py:598`) and do not suffer from this skip.
3. **Silent linear extrapolation outside `[p_min, p_max] × [T_min, T_max]`**:
   `pvt_helpers.load_density_interpolator` sets `bounds_error=False, fill_value=None`. Querying `compute_density(rho_interp, 200.0, 20.0)` on the 1–100 bar table silently linearly extrapolates $\rho = 172.63\ \text{kg/m}^3$ with no warning. (By contrast, `engine/properties.py` clamps grid indices to `[0, nP-1]` / `[0, nT-1]` inside its Numba interpolator—see [properties.md](properties.md).)
4. **No gauge-to-absolute conversion in `compute_density`**:
   `compute_density` computes `P_pa = P_bar * 1e5` (`pvt_helpers.py:79`). Passing gauge pressure (`barg`) instead of absolute pressure (`bara = barg + 1.01325`) under-predicts density by $\sim 1.4\%$ at $70\ \text{bar}$ (this happens in `geo_kc_calibration.py`; see [geo_calibration.md](geo_calibration.md)).
5. **Broadcast/shape requirement in `compute_density`**:
   Because `np.column_stack([P_pa, T_K])` (`:85`) requires 1D arrays of matching length (or two scalars), passing a 2D mesh `(n, N_SEG)` directly raises `ValueError` or produces a `(n, 2*N_SEG)` array. Callers must `.ravel()` 2D grids first and `.reshape()` the result (as `geo_kc_calibration.py:192-193` does).
6. **Non-physical nearest-neighbour plateaus inside the two-phase envelope**:
   `handle_invalid_points()` copies constant values into `NaN` regions using isotropic index-space Euclidean distance (`ndimage.distance_transform_edt`), where $(\partial\rho/\partial P)_T$ becomes discontinuous along Voronoi seams and zero inside imputed pockets. Always verify `np.isnan(grid).sum() == 0` across all four grids (not just `metadata['failed_points'] == 0`).
7. **Anisotropic index-space distance & unnormalized `_create_mixture_name`**:
   `distance_transform_edt` measures index distance $\sqrt{\Delta i^2 + \Delta j^2}$ rather than physical $(\Delta P, \Delta T)$ distance, so changing `nP`/`nT` alters imputation values. Additionally, `_create_mixture_name()` (`PVT_lookup_multicomponent.py:189-194`) formats raw `config.composition` values prior to normalization and truncates to the top 3 components at `0.1%` resolution, so distinct trace-heavy mixtures can overwrite the same `.npz` filename.
8. **CWD-dependent paths & fluid-name mismatch warning**:
   `self.logo_path = "assets/In-Salah-Gas-Bordered.png"` and CLI default `output_dir = "./lookup_tables"` are resolved relative to the current working directory—always invoke from the repository root. Also, because `PVT_lookup_multicomponent` writes `'fluid_name': 'Multi-Component Mixture'` in `metadata`, `engine/properties.py:189` always logs `WARNING: Fluid mismatch! NPZ=Multi-Component Mixture, Config=Methane_96.4pct_...` when loading a mixture table.

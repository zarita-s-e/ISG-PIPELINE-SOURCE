"""
Shared benchmark problem definitions, batch scenario generators, and reference
accuracy utilities for the PipeTwin-450 1-D transient pipeline solver benchmarks.

All physics parameters and boundary conventions match `engine/transient_kernels.py`,
`engine/properties.py`, `engine/friction.py`, and `engine/steady_state.py` strictly
without mutating any repository configuration or asset files on disk.

Governing semi-discrete system (staggered grid, N pressure nodes, N-1 flow segments):
- State: P[0..N-1] [Pa abs], m[0..N-2] [kg/s], dx = L / (N - 1), A = pi * D^2 / 4.
- Prescribed non-isothermal temperature:
    T_i(t) = T_in(t) + f_shape[i] * (T_out(t) - T_in(t)),  i = 0..N-1.
- Nodal capacitance (all N nodes have full control volume V_node = A * dx):
    C_i(P_i, T_i) = kc_multiplier * A * dx * clip_pos(drho_dp(P_i, T_i), 1e-10).
- Mass conservation (Neumann flow-flow BCs m_in(t) at node 0, m_out(t) at node N-1):
    dP_0/dt     = (m_in(t) - m_0) / C_0
    dP_i/dt     = (m_{i-1} - m_i) / C_i,          1 <= i <= N - 2
    dP_{N-1}/dt = (m_{N-2} - m_out(t)) / C_{N-1}
- Segment midpoint states (j = 0..N-2):
    P_seg_j = 0.5 * (P_j + P_{j+1}),   T_seg_j = 0.5 * (T_j + T_{j+1})
    rho_j = rho(P_seg_j, T_seg_j),     mu_j = mu(P_seg_j, T_seg_j)
- Darcy friction (laminar + Haaland, `engine/friction.py:84-101`):
    Re_j = |m_j| * D / (A * mu_j)
    f_j  = 0.0                                                          if Re_j < 1e-3 or non-finite
         = 64.0 / Re_j                                                  if 1e-3 <= Re_j < 2300
         = (-1.8 * log10((eps_eff / (3.7 * D))**1.11 + 6.9/Re_j + 1e-30))**(-2)  if Re_j >= 2300
- Momentum conservation (`engine/transient_kernels.py:185-363`):
    dm_j/dt = (A / dx) * [ (P_j - P_{j+1})
                           - (f_j * dx / (2 * D * rho_j * A^2)) * m_j * |m_j|
                           - rho_j * g * dz_j ]
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from numba import njit
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
GRAVITY: float = 9.80665
BARG_TO_PA_OFFSET: float = 1.01325e5
CELSIUS_TO_KELVIN_OFFSET: float = 273.15

PRESET_NAMES: Tuple[str, ...] = (
    "steady_hold",
    "scheduled_ramp",
    "abrupt_demand",
    "supply_drop",
)


@functools.lru_cache(maxsize=4)
def load_shipped_kelvin_pvt_and_survey(
    repo_root: str | Path | None = None,
) -> Dict[str, Any]:
    """
    Read-only loader for shipped PipeTwin-450 configuration, elevation survey, PCHIP
    temperature shape model, and CoolProp `.npz` PVT lookup tables.

    Cached in memory so repeated `build_benchmark_case` / `build_benchmark_batch`
    calls incur zero disk I/O overhead and never mutate repository files.
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT

    cfg_path = root / "configs" / "simulation_config.json"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    elev_path = root / "data" / Path(cfg["elevation_file"]).name
    elev_df = pd.read_csv(elev_path)
    x_survey = np.ascontiguousarray(elev_df["x"].to_numpy(dtype=np.float64))
    z_survey = np.ascontiguousarray(elev_df["z"].to_numpy(dtype=np.float64))

    pchip_path = root / "data" / "temperature_shape_model.pkl"
    pchip_model = joblib.load(str(pchip_path))

    pvt_path = root / "lookup_tables" / Path(cfg["pvt_file"]).name
    with np.load(pvt_path, allow_pickle=True) as npz:
        P_grid = np.ascontiguousarray(npz["P_grid"], dtype=np.float64)
        T_grid = np.ascontiguousarray(npz["T_grid"], dtype=np.float64)
        rho_grid = np.ascontiguousarray(npz["rho_grid"], dtype=np.float64)
        drho_dp_grid = np.ascontiguousarray(npz["drho_dp_grid"], dtype=np.float64)
        mu_grid = np.ascontiguousarray(npz["viscosity_grid"], dtype=np.float64)

    # Nominal steady-state trunkline operating point from shipped config
    # (`ss_matching_data`: 113.3 kg/s at 70.05 barg -> 64.77 barg, 46.0 C -> 17.86 C)
    ss_flow = 113.3
    if cfg.get("ss_matching_data") and len(cfg["ss_matching_data"]) > 0:
        try:
            ss_flow = float(cfg["ss_matching_data"][0][0])
        except (TypeError, ValueError, IndexError):
            ss_flow = 113.3

    return {
        "cfg": cfg,
        "length": float(x_survey.max()),
        "diameter": float(cfg["diameter"]),
        "roughness": float(cfg["roughness"]),
        "fluid_name": str(cfg["fluid_name"]),
        "p_inlet": float(cfg["p_inlet"]),
        "p_outlet": float(cfg["p_outlet"]),
        "T_inlet": float(cfg["T_inlet"]),
        "T_outlet": float(cfg["T_outlet"]),
        "mass_flow_nominal": ss_flow,
        "kc_multiplier": float(cfg.get("kc_multiplier", 1.0)),
        "rtol_default": float(cfg.get("rtol", 1e-5)),
        "atol_default": float(cfg.get("atol", 1e-5)),
        "max_step_default": float(cfg.get("max_step", 14.0)),
        "x_survey": x_survey,
        "z_survey": z_survey,
        "pchip_model": pchip_model,
        "P_grid": P_grid,
        "T_grid": T_grid,
        "rho_grid": rho_grid,
        "drho_dp_grid": drho_dp_grid,
        "mu_grid": mu_grid,
        "pvt_path": str(pvt_path),
        "elev_path": str(elev_path),
    }


def make_output_grid(t_end: float, dt_out: float) -> np.ndarray:
    """
    Build a strictly increasing output timestamp grid spanning `[0.0, t_end]`.
    """
    if t_end <= 0.0:
        raise ValueError(f"t_end must be positive, got {t_end}")
    if dt_out <= 0.0:
        raise ValueError(f"dt_out must be positive, got {dt_out}")

    n_intervals = max(1, int(np.round(t_end / dt_out)))
    if np.isclose(n_intervals * dt_out, t_end, rtol=0.0, atol=1e-9):
        return np.linspace(0.0, t_end, n_intervals + 1, dtype=np.float64)

    grid = np.arange(0.0, t_end, dt_out, dtype=np.float64)
    if grid[-1] < t_end - 1e-9:
        grid = np.append(grid, float(t_end))
    else:
        grid[-1] = float(t_end)
    return np.ascontiguousarray(grid, dtype=np.float64)


@njit(cache=True)
def _scalar_bilinear_clamped(
    p_val: float,
    t_val: float,
    grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
) -> float:
    """Scalar uniform-grid bilinear interpolation matching `engine/properties.py:36-104`."""
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT

    if p_val <= P_min:
        p_idx = 0
        u = 0.0
    elif p_val >= P_max:
        p_idx = nP - 2
        u = 1.0
    else:
        p_float = (p_val - P_min) / dP
        p_idx = int(p_float)
        if p_idx >= nP - 1:
            p_idx = nP - 2
            u = 1.0
        else:
            u = p_float - p_idx

    if t_val <= T_min:
        t_idx = 0
        v = 0.0
    elif t_val >= T_max:
        t_idx = nT - 2
        v = 1.0
    else:
        t_float = (t_val - T_min) / dT
        t_idx = int(t_float)
        if t_idx >= nT - 1:
            t_idx = nT - 2
            v = 1.0
        else:
            v = t_float - t_idx

    v00 = grid[p_idx, t_idx]
    v10 = grid[p_idx + 1, t_idx]
    v01 = grid[p_idx, t_idx + 1]
    v11 = grid[p_idx + 1, t_idx + 1]
    return (
        (1.0 - u) * (1.0 - v) * v00
        + u * (1.0 - v) * v10
        + (1.0 - u) * v * v01
        + u * v * v11
    )


@njit(cache=True)
def _steady_state_march_batch_njit(
    p_in_batch: np.ndarray,
    m_flow_batch: np.ndarray,
    T_in_batch: np.ndarray,
    T_out_batch: np.ndarray,
    f_shape: np.ndarray,
    dz: np.ndarray,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    mu_grid: np.ndarray,
    g: float = GRAVITY,
) -> np.ndarray:
    """
    Exact compiled replica of `engine.steady_state.solve_steady_state(..., fixed_mass_flow=True)`
    (`engine/steady_state.py:194-226`) across `B` scenarios simultaneously.
    """
    B = p_in_batch.shape[0]
    N = f_shape.shape[0]
    P_out = np.empty((B, N), dtype=np.float64)
    term1 = (eps_D / 3.7) ** 1.11

    for b in range(B):
        p_in = p_in_batch[b]
        m_try = m_flow_batch[b]
        t_in = T_in_batch[b]
        t_out = T_out_batch[b]
        P_out[b, 0] = p_in

        for i in range(1, N):
            p_prev = P_out[b, i - 1]
            T_prev = t_in + f_shape[i - 1] * (t_out - t_in)
            T_curr = t_in + f_shape[i] * (t_out - t_in)
            T_avg = 0.5 * (T_prev + T_curr)

            p_avg_guess = p_prev
            p_current = p_prev
            dz_i = dz[i - 1]

            for _ in range(4):
                rho_avg = _scalar_bilinear_clamped(
                    p_avg_guess, T_avg, rho_grid, P_min, dP, nP, T_min, dT, nT
                )
                mu_avg = _scalar_bilinear_clamped(
                    p_avg_guess, T_avg, mu_grid, P_min, dP, nP, T_min, dT, nT
                )
                v = m_try / (rho_avg * area)
                re = abs(rho_avg * v * diameter / mu_avg)
                if re >= 1e-3 and np.isfinite(re):
                    if re < 2300.0:
                        f = 64.0 / re
                    else:
                        f_inv_sqrt = -1.8 * np.log10(term1 + 6.9 / re + 1e-30)
                        f = (1.0 / f_inv_sqrt) ** 2
                else:
                    f = 0.0

                dp_friction = -f / (2.0 * diameter) * rho_avg * (v ** 2) * dx
                dp_gravity = -rho_avg * g * dz_i
                p_current = p_prev + dp_friction + dp_gravity
                p_avg_guess = 0.5 * (p_prev + p_current)

            P_out[b, i] = p_current

    return P_out


@dataclass
class BenchmarkCase:
    """
    Self-contained PipeTwin-450 transient benchmark problem definition.

    All arrays are C-contiguous `float64` in strict SI units:
    pressures in `Pa` (abs), mass flows in `kg/s`, temperatures in `K`,
    lengths/elevations/roughness in `m`, times in `s`.
    """

    name: str
    n_nodes: int
    t_end: float
    dt_out: float
    length: float
    diameter: float
    roughness: float
    area: float
    dx: float
    dz: np.ndarray
    elevation_x: np.ndarray
    elevation_z: np.ndarray
    f_shape: np.ndarray
    P_grid: np.ndarray
    T_grid: np.ndarray
    rho_grid: np.ndarray
    drho_dp_grid: np.ndarray
    mu_grid: np.ndarray
    kc_multiplier: float
    P_init: np.ndarray
    m_init: np.ndarray
    schedule_t: np.ndarray
    P_in_sched: np.ndarray
    m_in_sched: np.ndarray
    m_out_sched: np.ndarray
    T_in_sched: np.ndarray
    T_out_sched: np.ndarray
    roughness_multiplier: float = 1.0
    fluid_name: str = "Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct"
    pvt_path: str = ""
    elev_path: str = ""

    @property
    def P_min(self) -> float:
        return float(self.P_grid[0])

    @property
    def dP(self) -> float:
        return float(self.P_grid[1] - self.P_grid[0])

    @property
    def nP(self) -> int:
        return int(self.P_grid.shape[0])

    @property
    def T_min(self) -> float:
        return float(self.T_grid[0])

    @property
    def dT(self) -> float:
        return float(self.T_grid[1] - self.T_grid[0])

    @property
    def nT(self) -> int:
        return int(self.T_grid.shape[0])

    @property
    def V_node(self) -> float:
        return float(self.area * self.dx)

    @property
    def eps_D(self) -> float:
        return float((self.roughness * self.roughness_multiplier) / self.diameter)

    @property
    def g(self) -> float:
        return GRAVITY

    @property
    def t_eval(self) -> np.ndarray:
        return make_output_grid(self.t_end, self.dt_out)

    @property
    def y0(self) -> np.ndarray:
        return np.concatenate([self.P_init, self.m_init]).astype(np.float64, copy=False)

    def build_scipy_boundary_conditions(self) -> Any:
        """
        Construct `engine.data_structures.BoundaryConditions` using `scipy.interpolate.interp1d`
        piecewise-linear closures identical in structure to `engine/boundary_conditions.py:86-96`.
        """
        from engine.data_structures import BoundaryConditions

        def _make_interp_closure(vals: np.ndarray) -> Callable[[float], float]:
            fn = interp1d(
                self.schedule_t,
                vals,
                kind="linear",
                bounds_error=False,
                fill_value=(float(vals[0]), float(vals[-1])),
            )
            return lambda t, _fn=fn: float(_fn(t))

        return BoundaryConditions(
            inlet_flow_func=_make_interp_closure(self.m_in_sched),
            outlet_flow_func=_make_interp_closure(self.m_out_sched),
            Tinlet_func=_make_interp_closure(self.T_in_sched),
            Toutlet_func=_make_interp_closure(self.T_out_sched),
        )

    def build_engine_components(self) -> Dict[str, Any]:
        """
        Instantiate fresh (unshared) `engine.*` dataclasses and closures for this
        `BenchmarkCase` so callers can invoke `engine.simulation` or `create_rhs_function`
        without mutating shared state.
        """
        from engine.data_structures import (
            DataFilesConfig,
            FluidConfig,
            OperatingConditions,
            PipelineConfig,
            SimulationConfig,
        )
        from engine.friction import create_friction_factor_function
        from engine.properties import create_property_functions_from_npz
        from engine.transient_kernels import (
            create_capacitance_function,
            create_rhs_function,
        )

        assets = load_shipped_kelvin_pvt_and_survey()
        pipe = PipelineConfig(
            length=self.length,
            diameter=self.diameter,
            roughness=self.roughness,
            elevation_change=float(self.elevation_z[-1] - self.elevation_z[0]),
            n_nodes=self.n_nodes,
            dz_array=self.dz.copy(),
        )
        fluid = FluidConfig(name=self.fluid_name)
        op = OperatingConditions(
            mass_flow=float(self.m_init[0]),
            p_inlet=float(self.P_init[0]),
            p_outlet=float(self.P_init[-1]),
            T_inlet=float(self.T_in_sched[0]),
            T_outlet=float(self.T_out_sched[0]),
        )
        sim_cfg = SimulationConfig(
            t_end=self.t_end,
            rtol=assets["rtol_default"],
            atol=assets["atol_default"],
            max_step=assets["max_step_default"],
        )
        setattr(sim_cfg, "n_nodes", self.n_nodes)
        files = DataFilesConfig(
            pvt_lookup_file=self.pvt_path or assets["pvt_path"],
            elevation_file=self.elev_path or assets["elev_path"],
        )

        with contextlib.redirect_stdout(io.StringIO()):
            rho_func, drho_dp_func, mu_func = create_property_functions_from_npz(
                files, fluid
            )
            fluid.viscosity_func = mu_func
            friction_func = create_friction_factor_function(
                pipe,
                fluid,
                rho_func,
                verbose=False,
                roughness_multiplier=self.roughness_multiplier,
            )

        bc = self.build_scipy_boundary_conditions()
        cap_func = create_capacitance_function(
            pipe, drho_dp_func, kc_multiplier=self.kc_multiplier
        )
        rhs_func = create_rhs_function(
            pipe,
            fluid,
            bc,
            rho_func,
            friction_func,
            cap_func,
            kc_multiplier=self.kc_multiplier,
            g=GRAVITY,
        )
        return {
            "pipeline_config": pipe,
            "fluid_config": fluid,
            "operating_cond": op,
            "sim_config": sim_cfg,
            "data_files_config": files,
            "boundary_conditions": bc,
            "rho_func": rho_func,
            "drho_dp_func": drho_dp_func,
            "mu_func": mu_func,
            "friction_func": friction_func,
            "capacitance_func": cap_func,
            "rhs_func": rhs_func,
        }


def compute_cfl_safe_dt(
    case_or_n_nodes: BenchmarkCase | int,
    safety: float = 0.72,
    length: float = 450085.0,
    c_max: float = 380.0,
) -> float:
    """
    Compute a stable explicit RK4 step size `dt` [s] respecting the acoustic
    imaginary-axis stability limit `|lambda_max| * dt <= 2 * sqrt(2) ~ 2.828`,
    where `|lambda_max| ~ 2 * c_max / dx` => `dt_max_rk4 ~ sqrt(2) * dx / c_max`.

    With `safety = 0.72`:
    - N = 25 (dx = 18.75 km): dt = 35.0 s -> capped to <= 10.0 s for accuracy
    - N = 50 (dx =  9.19 km): dt = 24.2 s -> 5.0 s default or CFL-safe
    - N = 100 (dx = 4.55 km): dt ~ 12.0 s -> 5.0 s
    - N = 200 (dx = 2.26 km): dt ~  6.0 s -> 4.0 s
    - N = 400 (dx = 1.13 km): dt ~  3.0 s -> 2.0 s
    """
    if isinstance(case_or_n_nodes, BenchmarkCase):
        n_nodes = case_or_n_nodes.n_nodes
        length = case_or_n_nodes.length
        kc = case_or_n_nodes.kc_multiplier
    else:
        n_nodes = int(case_or_n_nodes)
        kc = 1.0

    dx = length / max(1, n_nodes - 1)
    dt_acoustic_rk4 = np.sqrt(2.0 * kc) * dx / c_max
    return float(min(5.0, safety * dt_acoustic_rk4))


def _build_preset_schedules(
    preset: str,
    t_end: float,
    p_in0: float,
    m0: float,
    T_in0: float,
    T_out0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate `(schedule_t, P_in_sched, m_in_sched, m_out_sched, T_in_sched, T_out_sched)`
    with `K = 7` strictly increasing time knots over `[0.0, t_end]`.
    """
    if preset == "steady_hold":
        fracs = np.array([0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00], dtype=np.float64)
        m_in = np.full(7, m0, dtype=np.float64)
        m_out = np.full(7, m0, dtype=np.float64)
        T_in = np.full(7, T_in0, dtype=np.float64)
        T_out = np.full(7, T_out0, dtype=np.float64)
        P_in = np.full(7, p_in0, dtype=np.float64)

    elif preset == "scheduled_ramp":
        fracs = np.array([0.0, 0.10, 0.22, 0.50, 0.65, 0.85, 1.00], dtype=np.float64)
        m_in = m0 * np.array([1.00, 1.00, 1.10, 1.15, 0.94, 1.00, 1.00], dtype=np.float64)
        m_out = m0 * np.array([1.00, 1.00, 1.16, 1.15, 0.92, 1.00, 1.00], dtype=np.float64)
        T_in = T_in0 + np.array([0.0, 0.0, 1.5, 2.0, -1.0, 0.0, 0.0], dtype=np.float64)
        T_out = T_out0 + np.array([0.0, 0.0, 0.4, 0.8, 0.2, 0.0, 0.0], dtype=np.float64)
        P_in = p_in0 + np.array([0.0, 0.0, 0.5e5, 0.8e5, -0.4e5, 0.0, 0.0], dtype=np.float64)

    elif preset == "abrupt_demand":
        fracs = np.array([0.0, 0.10, 0.12, 0.42, 0.48, 0.78, 1.00], dtype=np.float64)
        m_in = m0 * np.array([1.00, 1.00, 1.00, 1.18, 1.14, 1.02, 1.00], dtype=np.float64)
        m_out = m0 * np.array([1.00, 1.00, 1.26, 1.26, 1.04, 1.00, 1.00], dtype=np.float64)
        T_in = T_in0 + np.array([0.0, 0.0, 0.0, 1.2, 1.5, 0.5, 0.0], dtype=np.float64)
        T_out = T_out0 + np.array([0.0, 0.0, 0.0, 0.5, 0.6, 0.2, 0.0], dtype=np.float64)
        P_in = p_in0 + np.array([0.0, 0.0, -0.6e5, -1.2e5, -0.4e5, 0.0, 0.0], dtype=np.float64)

    elif preset == "supply_drop":
        fracs = np.array([0.0, 0.10, 0.125, 0.52, 0.62, 0.85, 1.00], dtype=np.float64)
        m_in = m0 * np.array([1.00, 1.00, 0.72, 0.72, 1.16, 1.06, 1.00], dtype=np.float64)
        m_out = m0 * np.array([1.00, 1.00, 1.00, 0.90, 0.96, 1.00, 1.00], dtype=np.float64)
        T_in = T_in0 + np.array([0.0, 0.0, -2.5, -3.0, 1.0, 0.0, 0.0], dtype=np.float64)
        T_out = T_out0 + np.array([0.0, 0.0, 0.0, 0.3, 0.2, 0.0, 0.0], dtype=np.float64)
        P_in = p_in0 + np.array([0.0, 0.0, -1.8e5, -2.5e5, 0.4e5, 0.0, 0.0], dtype=np.float64)

    else:
        raise ValueError(
            f"Unknown preset {preset!r}. Expected one of {PRESET_NAMES}."
        )

    schedule_t = np.ascontiguousarray(fracs * float(t_end), dtype=np.float64)
    return schedule_t, P_in, m_in, m_out, T_in, T_out


def build_benchmark_case(
    preset: str = "abrupt_demand",
    n_nodes: int = 50,
    t_end: float = 14400.0,
    dt_out: float = 60.0,
) -> BenchmarkCase:
    """
    Build a `BenchmarkCase` from the shipped PipeTwin-450 assets and solve its initial
    steady state via `engine.steady_state.solve_steady_state` (`fixed_mass_flow=True`,
    fixing upstream pressure `p_inlet` and equilibrium flow `m0`).
    """
    if n_nodes < 3:
        raise ValueError(f"n_nodes must be >= 3, got {n_nodes}")

    assets = load_shipped_kelvin_pvt_and_survey()
    length = assets["length"]
    diameter = assets["diameter"]
    roughness = assets["roughness"]
    area = float(np.pi * (diameter ** 2) / 4.0)
    dx = float(length / (n_nodes - 1))

    elevation_x = np.ascontiguousarray(
        np.linspace(0.0, length, n_nodes, dtype=np.float64)
    )
    elevation_z = np.ascontiguousarray(
        np.interp(elevation_x, assets["x_survey"], assets["z_survey"]).astype(np.float64)
    )
    dz = np.ascontiguousarray(np.diff(elevation_z), dtype=np.float64)

    s_nodes = np.linspace(0.0, 1.0, n_nodes, dtype=np.float64)
    f_shape = np.ascontiguousarray(assets["pchip_model"](s_nodes), dtype=np.float64)

    p_in0 = assets["p_inlet"]
    m0 = assets["mass_flow_nominal"]
    T_in0 = assets["T_inlet"]
    T_out0 = assets["T_outlet"]

    schedule_t, P_in_sched, m_in_sched, m_out_sched, T_in_sched, T_out_sched = (
        _build_preset_schedules(preset, t_end, p_in0, m0, T_in0, T_out0)
    )

    # Solve steady state using `engine.steady_state.solve_steady_state` with
    # fixed p_inlet and fixed mass flow m0 (`fixed_mass_flow=True`).
    from engine.data_structures import (
        DataFilesConfig,
        FluidConfig,
        OperatingConditions,
        PipelineConfig,
    )
    from engine.friction import create_friction_factor_function
    from engine.properties import create_property_functions_from_npz
    from engine.steady_state import solve_steady_state

    pipe = PipelineConfig(
        length=length,
        diameter=diameter,
        roughness=roughness,
        elevation_change=float(elevation_z[-1] - elevation_z[0]),
        n_nodes=n_nodes,
        dz_array=dz.copy(),
    )
    fluid = FluidConfig(name=assets["fluid_name"])
    op = OperatingConditions(
        mass_flow=float(m0),
        p_inlet=float(p_in0),
        p_outlet=float(assets["p_outlet"]),
        T_inlet=float(T_in0),
        T_outlet=float(T_out0),
    )
    files = DataFilesConfig(
        pvt_lookup_file=assets["pvt_path"],
        elevation_file=assets["elev_path"],
    )

    with contextlib.redirect_stdout(io.StringIO()):
        rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn
        fric_fn = create_friction_factor_function(
            pipe, fluid, rho_fn, verbose=False, roughness_multiplier=1.0
        )
        p_steady = solve_steady_state(
            pipe, fluid, op, rho_fn, fric_fn, g=GRAVITY, fixed_mass_flow=True
        )

    P_init = np.ascontiguousarray(p_steady, dtype=np.float64)
    m_init = np.ascontiguousarray(np.full(n_nodes - 1, m0, dtype=np.float64))

    return BenchmarkCase(
        name=preset,
        n_nodes=n_nodes,
        t_end=float(t_end),
        dt_out=float(dt_out),
        length=length,
        diameter=diameter,
        roughness=roughness,
        area=area,
        dx=dx,
        dz=dz,
        elevation_x=elevation_x,
        elevation_z=elevation_z,
        f_shape=f_shape,
        P_grid=assets["P_grid"],
        T_grid=assets["T_grid"],
        rho_grid=assets["rho_grid"],
        drho_dp_grid=assets["drho_dp_grid"],
        mu_grid=assets["mu_grid"],
        kc_multiplier=assets["kc_multiplier"],
        P_init=P_init,
        m_init=m_init,
        schedule_t=schedule_t,
        P_in_sched=P_in_sched,
        m_in_sched=m_in_sched,
        m_out_sched=m_out_sched,
        T_in_sched=T_in_sched,
        T_out_sched=T_out_sched,
        roughness_multiplier=1.0,
        fluid_name=assets["fluid_name"],
        pvt_path=assets["pvt_path"],
        elev_path=assets["elev_path"],
    )


def _deduplicate_make_absolute_bc(
    times_hr: np.ndarray,
    values: np.ndarray,
    transition_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact strictly-increasing knot builder for piecewise-linear absolute boundary
    schedules in CPU/GPU kernels.
    """
    t_pts: list[float] = []
    v_pts: list[float] = []
    current_val = float(values[0])
    t_trans = float(transition_s)

    for i in range(len(times_hr)):
        t_start = float(times_hr[i]) * 3600.0
        new_val = float(values[i])
        if i > 0 and t_start < t_pts[-1]:
            t_pts.pop()
            v_pts.pop()
            t_pts.append(t_start)
            v_pts.append(new_val)
        else:
            if not t_pts or t_start > t_pts[-1] + 1e-12:
                t_pts.append(t_start)
                v_pts.append(current_val)
            elif abs(v_pts[-1] - current_val) > 1e-12:
                t_pts.append(t_start + 1e-7)
                v_pts.append(current_val)
            t_end_seg = t_start + t_trans
            if t_end_seg > t_pts[-1] + 1e-12:
                t_pts.append(t_end_seg)
                v_pts.append(new_val)
            else:
                v_pts[-1] = new_val
        current_val = new_val

    return (
        np.ascontiguousarray(t_pts, dtype=np.float64),
        np.ascontiguousarray(v_pts, dtype=np.float64),
    )


def build_simulation_config_case(
    config_path: str | Path | None = None,
    n_nodes: int | None = None,
    t_end: float | None = None,
    dt_out: float = 3600.0,
) -> BenchmarkCase:
    """
    Construct a `BenchmarkCase` reproducing the exact `configs/simulation_config.json`
    15.46-day (`371 h = 1,335,600 s`, `N = 40`, `rtol = 1e-5`, `atol = 1e-5`,
    `max_step = 14.0 s`) field-matched trunkline transient simulation, including:
    - `data/scada_transient_317h.csv` 371-row hourly inlet & outlet flow schedules
      mapped through piecewise-linear transition ramps (`transition = 3600 s`),
    - `drift_info` (`enabled = True`, `value = 1.45270174 kg/s`, `policy = "inlet"`),
    - BVP steady-state pressure profile (`fixed_mass_flow = False`, matching
      `p_inlet = 70.05 barg` -> `p_outlet = 64.77 barg`) and initial flow
      `m0 = 0.5 * (m_in(0) + m_out(0))` (`engine/simulation.py:466-575`).
    """
    assets = load_shipped_kelvin_pvt_and_survey()
    if config_path is not None:
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    else:
        cfg = assets["cfg"]

    N = int(n_nodes if n_nodes is not None else cfg["n_nodes"])
    sim_t_end = float(t_end if t_end is not None else cfg["t_end"])
    length = assets["length"]
    diameter = float(cfg["diameter"])
    roughness = float(cfg["roughness"])
    area = float(np.pi * (diameter ** 2) / 4.0)
    dx = float(length / (N - 1))

    elevation_x = np.ascontiguousarray(
        np.linspace(0.0, length, N, dtype=np.float64)
    )
    elevation_z = np.ascontiguousarray(
        np.interp(elevation_x, assets["x_survey"], assets["z_survey"]).astype(np.float64)
    )
    dz = np.ascontiguousarray(np.diff(elevation_z), dtype=np.float64)

    s_nodes = np.linspace(0.0, 1.0, N, dtype=np.float64)
    f_shape = np.ascontiguousarray(assets["pchip_model"](s_nodes), dtype=np.float64)

    # Load inlet & outlet field schedules (supports combined scada_transient_317h.csv with TIME_H or legacy DATE CSVs)
    inlet_csv = REPO_ROOT / "data" / Path(cfg["inlet_file"]).name
    outlet_csv = REPO_ROOT / "data" / Path(cfg["outlet_file"]).name
    df_in = pd.read_csv(inlet_csv)
    df_out = pd.read_csv(outlet_csv)
    df_in.columns = [c.strip() for c in df_in.columns]
    df_out.columns = [c.strip() for c in df_out.columns]

    def _extract_times_hr(df_sched: pd.DataFrame) -> np.ndarray:
        col_map = {c.upper(): c for c in df_sched.columns}
        for cand in ("TIME_H", "T_HOURS", "ELAPSED_H"):
            if cand in col_map:
                vals = pd.to_numeric(df_sched[col_map[cand]], errors="raise").to_numpy(dtype=np.float64)
                return vals - vals[0]
        if pd.api.types.is_numeric_dtype(df_sched.iloc[:, 0]):
            vals = pd.to_numeric(df_sched.iloc[:, 0], errors="raise").to_numpy(dtype=np.float64)
            return vals - vals[0]
        t_dt = pd.to_datetime(df_sched.iloc[:, 0])
        return ((t_dt - t_dt.iloc[0]).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)

    in_times_hr = _extract_times_hr(df_in)
    out_times_hr = _extract_times_hr(df_out)
    in_col_map = {c.upper(): c for c in df_in.columns}
    out_col_map = {c.upper(): c for c in df_out.columns}
    in_vals_raw = (
        df_in[in_col_map["INLET Q"]].to_numpy(dtype=np.float64)
        if "INLET Q" in in_col_map
        else df_in.iloc[:, 1].to_numpy(dtype=np.float64)
    )
    out_vals_raw = (
        df_out[out_col_map["OUTLET Q"]].to_numpy(dtype=np.float64)
        if "OUTLET Q" in out_col_map
        else df_out.iloc[:, 1].to_numpy(dtype=np.float64)
    )

    t_in_knots, m_in_knots = _deduplicate_make_absolute_bc(
        in_times_hr, in_vals_raw, float(cfg.get("inlet_transition", 3600.0))
    )
    t_out_knots, m_out_knots = _deduplicate_make_absolute_bc(
        out_times_hr, out_vals_raw, float(cfg.get("outlet_transition", 3600.0))
    )

    if np.array_equal(t_in_knots, t_out_knots):
        schedule_t = t_in_knots
        m_in_sched = m_in_knots.copy()
        m_out_sched = m_out_knots.copy()
    else:
        schedule_t = np.unique(np.concatenate([t_in_knots, t_out_knots]))
        m_in_sched = np.interp(schedule_t, t_in_knots, m_in_knots)
        m_out_sched = np.interp(schedule_t, t_out_knots, m_out_knots)

    # Apply `drift_info` (`engine/simulation.py:530-547`)
    drift_info = cfg.get("drift_info")
    if drift_info and drift_info.get("enabled"):
        eps = float(drift_info.get("value", 0.0) or 0.0)
        policy = str(drift_info.get("policy", "split"))
        if policy == "inlet":
            m_in_sched = m_in_sched - eps
        elif policy == "outlet":
            m_out_sched = m_out_sched + eps
        else:
            m_in_sched = m_in_sched - 0.5 * eps
            m_out_sched = m_out_sched + 0.5 * eps

    # Truncate/extend schedule cleanly if `sim_t_end` differs from full 371h
    if sim_t_end < schedule_t[-1] - 1e-9:
        m_in_end = float(np.interp(sim_t_end, schedule_t, m_in_sched))
        m_out_end = float(np.interp(sim_t_end, schedule_t, m_out_sched))
        keep = schedule_t < sim_t_end - 1e-9
        schedule_t = np.append(schedule_t[keep], sim_t_end)
        m_in_sched = np.append(m_in_sched[keep], m_in_end)
        m_out_sched = np.append(m_out_sched[keep], m_out_end)
    elif sim_t_end > schedule_t[-1] + 1e-9:
        schedule_t = np.append(schedule_t, sim_t_end)
        m_in_sched = np.append(m_in_sched, m_in_sched[-1])
        m_out_sched = np.append(m_out_sched, m_out_sched[-1])

    schedule_t = np.ascontiguousarray(schedule_t, dtype=np.float64)
    m_in_sched = np.ascontiguousarray(m_in_sched, dtype=np.float64)
    m_out_sched = np.ascontiguousarray(m_out_sched, dtype=np.float64)
    p_in0 = float(cfg["p_inlet"])
    p_out0 = float(cfg["p_outlet"])
    T_in0 = float(cfg["T_inlet"])
    T_out0 = float(cfg["T_outlet"])
    P_in_sched = np.ascontiguousarray(np.full_like(schedule_t, p_in0))
    T_in_sched = np.ascontiguousarray(np.full_like(schedule_t, T_in0))
    T_out_sched = np.ascontiguousarray(np.full_like(schedule_t, T_out0))

    # Solve exact BVP steady state (`fixed_mass_flow=False`) matching `engine/simulation.py:466-469`
    from engine.data_structures import (
        DataFilesConfig,
        FluidConfig,
        OperatingConditions,
        PipelineConfig,
    )
    from engine.friction import create_friction_factor_function
    from engine.properties import create_property_functions_from_npz
    from engine.steady_state import solve_steady_state

    pipe = PipelineConfig(
        length=length,
        diameter=diameter,
        roughness=roughness,
        elevation_change=float(elevation_z[-1] - elevation_z[0]),
        n_nodes=N,
        dz_array=dz.copy(),
    )
    fluid = FluidConfig(name=str(cfg["fluid_name"]))
    op = OperatingConditions(
        mass_flow=float(cfg["mass_flow"]),
        p_inlet=p_in0,
        p_outlet=p_out0,
        T_inlet=T_in0,
        T_outlet=T_out0,
    )
    files = DataFilesConfig(
        pvt_lookup_file=assets["pvt_path"],
        elevation_file=assets["elev_path"],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn
        fric_fn = create_friction_factor_function(
            pipe, fluid, rho_fn, verbose=False, roughness_multiplier=1.0
        )
        p_steady = solve_steady_state(
            pipe, fluid, op, rho_fn, fric_fn, g=GRAVITY, fixed_mass_flow=False
        )

    P_init = np.ascontiguousarray(p_steady, dtype=np.float64)
    m0_val = 0.5 * (float(m_in_sched[0]) + float(m_out_sched[0]))
    m_init = np.ascontiguousarray(np.full(N - 1, m0_val, dtype=np.float64))

    return BenchmarkCase(
        name="simulation_config",
        n_nodes=N,
        t_end=sim_t_end,
        dt_out=float(dt_out),
        length=length,
        diameter=diameter,
        roughness=roughness,
        area=area,
        dx=dx,
        dz=dz,
        elevation_x=elevation_x,
        elevation_z=elevation_z,
        f_shape=f_shape,
        P_grid=assets["P_grid"],
        T_grid=assets["T_grid"],
        rho_grid=assets["rho_grid"],
        drho_dp_grid=assets["drho_dp_grid"],
        mu_grid=assets["mu_grid"],
        kc_multiplier=float(cfg.get("kc_multiplier", 1.0)),
        P_init=P_init,
        m_init=m_init,
        schedule_t=schedule_t,
        P_in_sched=P_in_sched,
        m_in_sched=m_in_sched,
        m_out_sched=m_out_sched,
        T_in_sched=T_in_sched,
        T_out_sched=T_out_sched,
        roughness_multiplier=1.0,
        fluid_name=str(cfg["fluid_name"]),
        pvt_path=assets["pvt_path"],
        elev_path=assets["elev_path"],
    )


def build_simulation_config_batch(
    batch_size: int,
    n_nodes: int | None = None,
    t_end: float | None = None,
    dt_out: float = 3600.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Build a `(B, N)` ensemble batch around `configs/simulation_config.json`:
    - Trajectory `0` is the **exact unperturbed** `simulation_config.json` run
      (enabling exact accuracy verification at every batch size `B`).
    - Trajectories `1..B-1` sample realistic ensemble perturbations (`+-6%` boundary
      flow scaling, `+-0.8 kg/s` meter drift uncertainty, `+-1.5 bar` initial inlet
      pressure shift, `+-3.0 K` thermal boundary uncertainty) for UQ / digital-twin
      calibration rollouts.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    base = build_simulation_config_case(n_nodes=n_nodes, t_end=t_end, dt_out=dt_out)
    if batch_size == 1:
        return case_to_batch(base)

    rng = np.random.default_rng(seed)
    N = base.n_nodes
    K = base.schedule_t.size

    P_init = np.empty((batch_size, N), dtype=np.float64)
    m_init = np.empty((batch_size, N - 1), dtype=np.float64)
    P_in_sched = np.empty((batch_size, K), dtype=np.float64)
    m_in_sched = np.empty((batch_size, K), dtype=np.float64)
    m_out_sched = np.empty((batch_size, K), dtype=np.float64)
    T_in_sched = np.empty((batch_size, K), dtype=np.float64)
    T_out_sched = np.empty((batch_size, K), dtype=np.float64)

    P_init[0] = base.P_init
    m_init[0] = base.m_init
    P_in_sched[0] = base.P_in_sched
    m_in_sched[0] = base.m_in_sched
    m_out_sched[0] = base.m_out_sched
    T_in_sched[0] = base.T_in_sched
    T_out_sched[0] = base.T_out_sched

    for b in range(1, batch_size):
        dp_shift = rng.uniform(-1.5e5, 1.5e5)
        flow_scale = rng.uniform(0.94, 1.06)
        drift_delta = rng.uniform(-0.8, 0.8)
        dt_in = rng.uniform(-3.0, 3.0)
        dt_out_k = rng.uniform(-2.0, 2.0)

        P_init[b] = base.P_init + dp_shift
        P_in_sched[b] = base.P_in_sched + dp_shift
        m_in_sched[b] = base.m_in_sched * flow_scale + drift_delta
        m_out_sched[b] = base.m_out_sched * flow_scale
        m_init[b] = 0.5 * (m_in_sched[b, 0] + m_out_sched[b, 0])
        T_in_sched[b] = base.T_in_sched + dt_in
        T_out_sched[b] = base.T_out_sched + dt_out_k

    batch = case_to_batch(base)
    batch.update(
        {
            "batch_size": int(batch_size),
            "P_init": np.ascontiguousarray(P_init, dtype=np.float64),
            "m_init": np.ascontiguousarray(m_init, dtype=np.float64),
            "P_in_sched": np.ascontiguousarray(P_in_sched, dtype=np.float64),
            "m_in_sched": np.ascontiguousarray(m_in_sched, dtype=np.float64),
            "m_out_sched": np.ascontiguousarray(m_out_sched, dtype=np.float64),
            "T_in_sched": np.ascontiguousarray(T_in_sched, dtype=np.float64),
            "T_out_sched": np.ascontiguousarray(T_out_sched, dtype=np.float64),
        }
    )
    return batch


def build_benchmark_batch(
    batch_size: int,
    n_nodes: int = 50,
    t_end: float = 14400.0,
    dt_out: float = 60.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate `B = batch_size` diverse, physically valid PipeTwin-450 transient scenarios:
    - Initial inlet pressure `P_in` sampled in `[68.0, 74.0] barg`
    - Initial steady flow `m_0` sampled in `[75.0, 125.0] kg/s` with transient
      ramps/surges/drops across `[65.0, 135.0] kg/s`
    - Inlet temperature `T_in` in `[25.0, 40.0] C` (`298.15..313.15 K`)
    - Outlet temperature `T_out` in `[18.0, 28.0] C` (`291.15..301.15 K`)
    - Per-scenario equilibrium `P_init (B, N)` and `m_init (B, N-1)` computed via
      the exact 4-step fixed-point spatial steady-state march.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if n_nodes < 3:
        raise ValueError(f"n_nodes must be >= 3, got {n_nodes}")

    assets = load_shipped_kelvin_pvt_and_survey()
    rng = np.random.default_rng(seed)

    length = assets["length"]
    diameter = assets["diameter"]
    roughness = assets["roughness"]
    area = float(np.pi * (diameter ** 2) / 4.0)
    dx = float(length / (n_nodes - 1))
    eps_D = float(roughness / diameter)

    elevation_x = np.ascontiguousarray(
        np.linspace(0.0, length, n_nodes, dtype=np.float64)
    )
    elevation_z = np.ascontiguousarray(
        np.interp(elevation_x, assets["x_survey"], assets["z_survey"]).astype(np.float64)
    )
    dz = np.ascontiguousarray(np.diff(elevation_z), dtype=np.float64)

    s_nodes = np.linspace(0.0, 1.0, n_nodes, dtype=np.float64)
    f_shape = np.ascontiguousarray(assets["pchip_model"](s_nodes), dtype=np.float64)

    # Shared K = 7 schedule knot vector over [0, t_end]
    fracs = np.array([0.0, 0.10, 0.15, 0.45, 0.55, 0.80, 1.00], dtype=np.float64)
    schedule_t = np.ascontiguousarray(fracs * float(t_end), dtype=np.float64)
    K = schedule_t.shape[0]

    # Sample t=0 operating points
    p_in_barg = rng.uniform(68.0, 74.0, size=batch_size)
    p_in0 = p_in_barg * 1e5 + BARG_TO_PA_OFFSET
    m0 = rng.uniform(78.0, 122.0, size=batch_size)
    T_in0 = rng.uniform(25.0, 40.0, size=batch_size) + CELSIUS_TO_KELVIN_OFFSET
    T_out0 = rng.uniform(18.0, 28.0, size=batch_size) + CELSIUS_TO_KELVIN_OFFSET

    # Construct diverse transient schedules in [65, 135] kg/s, [68, 74] barg, [25..40]/[18..28] C
    m_in_sched = np.empty((batch_size, K), dtype=np.float64)
    m_out_sched = np.empty((batch_size, K), dtype=np.float64)
    P_in_sched = np.empty((batch_size, K), dtype=np.float64)
    T_in_sched = np.empty((batch_size, K), dtype=np.float64)
    T_out_sched = np.empty((batch_size, K), dtype=np.float64)

    # Start in equilibrium at k=0 and k=1 (pre-event hold)
    m_in_sched[:, 0] = m0
    m_in_sched[:, 1] = m0
    m_out_sched[:, 0] = m0
    m_out_sched[:, 1] = m0

    # Primary transient event (demand surge / supply drop / ramp)
    m_out_event = np.clip(m0 + rng.uniform(-22.0, 25.0, size=batch_size), 65.0, 135.0)
    m_in_event = np.clip(m0 + rng.uniform(-22.0, 22.0, size=batch_size), 65.0, 135.0)
    m_mid = np.clip(0.5 * (m0 + m_out_event) + rng.uniform(-8.0, 8.0, size=batch_size), 65.0, 135.0)

    m_out_sched[:, 2] = m_out_event
    m_out_sched[:, 3] = m_out_event
    m_out_sched[:, 4] = m_mid
    m_out_sched[:, 5] = m0
    m_out_sched[:, 6] = m0

    m_in_sched[:, 2] = m_in_event
    m_in_sched[:, 3] = np.clip(0.6 * m_in_event + 0.4 * m_out_event, 65.0, 135.0)
    m_in_sched[:, 4] = m_mid
    m_in_sched[:, 5] = m0
    m_in_sched[:, 6] = m0

    # Pressure reference schedule in 68..74 barg (converted to Pa abs)
    dp_event = rng.uniform(-1.5e5, 1.5e5, size=batch_size)
    p_lo = 68.0 * 1e5 + BARG_TO_PA_OFFSET
    p_hi = 74.0 * 1e5 + BARG_TO_PA_OFFSET
    P_in_sched[:, 0] = p_in0
    P_in_sched[:, 1] = p_in0
    P_in_sched[:, 2] = np.clip(p_in0 + dp_event, p_lo, p_hi)
    P_in_sched[:, 3] = np.clip(p_in0 + dp_event, p_lo, p_hi)
    P_in_sched[:, 4] = np.clip(p_in0 + 0.4 * dp_event, p_lo, p_hi)
    P_in_sched[:, 5] = p_in0
    P_in_sched[:, 6] = p_in0

    # Mild thermal schedules clamped to [25, 40] C and [18, 28] C
    dT_in = rng.uniform(-2.0, 2.0, size=batch_size)
    dT_out = rng.uniform(-1.0, 1.0, size=batch_size)
    T_in_lo, T_in_hi = 25.0 + CELSIUS_TO_KELVIN_OFFSET, 40.0 + CELSIUS_TO_KELVIN_OFFSET
    T_out_lo, T_out_hi = 18.0 + CELSIUS_TO_KELVIN_OFFSET, 28.0 + CELSIUS_TO_KELVIN_OFFSET

    T_in_sched[:, 0] = T_in0
    T_in_sched[:, 1] = T_in0
    T_in_sched[:, 2] = np.clip(T_in0 + dT_in, T_in_lo, T_in_hi)
    T_in_sched[:, 3] = np.clip(T_in0 + dT_in, T_in_lo, T_in_hi)
    T_in_sched[:, 4] = np.clip(T_in0 + 0.5 * dT_in, T_in_lo, T_in_hi)
    T_in_sched[:, 5] = T_in0
    T_in_sched[:, 6] = T_in0

    T_out_sched[:, 0] = T_out0
    T_out_sched[:, 1] = T_out0
    T_out_sched[:, 2] = np.clip(T_out0 + dT_out, T_out_lo, T_out_hi)
    T_out_sched[:, 3] = np.clip(T_out0 + dT_out, T_out_lo, T_out_hi)
    T_out_sched[:, 4] = np.clip(T_out0 + 0.5 * dT_out, T_out_lo, T_out_hi)
    T_out_sched[:, 5] = T_out0
    T_out_sched[:, 6] = T_out0

    P_grid = assets["P_grid"]
    T_grid = assets["T_grid"]
    P_min = float(P_grid[0])
    dP = float(P_grid[1] - P_grid[0])
    nP = int(P_grid.shape[0])
    T_min = float(T_grid[0])
    dT = float(T_grid[1] - T_grid[0])
    nT = int(T_grid.shape[0])

    P_init = _steady_state_march_batch_njit(
        p_in0,
        m0,
        T_in0,
        T_out0,
        f_shape,
        dz,
        area,
        diameter,
        dx,
        eps_D,
        P_min,
        dP,
        nP,
        T_min,
        dT,
        nT,
        assets["rho_grid"],
        assets["mu_grid"],
        GRAVITY,
    )
    m_init = np.ascontiguousarray(
        np.broadcast_to(m0[:, None], (batch_size, n_nodes - 1)).copy(),
        dtype=np.float64,
    )

    return {
        "batch_size": int(batch_size),
        "n_nodes": int(n_nodes),
        "t_end": float(t_end),
        "dt_out": float(dt_out),
        "t_eval": make_output_grid(t_end, dt_out),
        "length": length,
        "diameter": diameter,
        "roughness": roughness,
        "roughness_multiplier": 1.0,
        "eps_D": eps_D,
        "area": area,
        "dx": dx,
        "V_node": float(area * dx),
        "g": GRAVITY,
        "kc_multiplier": assets["kc_multiplier"],
        "dz": dz,
        "elevation_x": elevation_x,
        "elevation_z": elevation_z,
        "f_shape": f_shape,
        "P_grid": P_grid,
        "T_grid": T_grid,
        "P_min": P_min,
        "dP": dP,
        "nP": nP,
        "T_min": T_min,
        "dT": dT,
        "nT": nT,
        "rho_grid": assets["rho_grid"],
        "drho_dp_grid": assets["drho_dp_grid"],
        "mu_grid": assets["mu_grid"],
        "P_init": np.ascontiguousarray(P_init, dtype=np.float64),
        "m_init": m_init,
        "schedule_t": schedule_t,
        "P_in_sched": np.ascontiguousarray(P_in_sched, dtype=np.float64),
        "m_in_sched": np.ascontiguousarray(m_in_sched, dtype=np.float64),
        "m_out_sched": np.ascontiguousarray(m_out_sched, dtype=np.float64),
        "T_in_sched": np.ascontiguousarray(T_in_sched, dtype=np.float64),
        "T_out_sched": np.ascontiguousarray(T_out_sched, dtype=np.float64),
        "seed": int(seed),
    }


def case_to_batch(case: BenchmarkCase) -> Dict[str, Any]:
    """Wrap a single `BenchmarkCase` into a `B = 1` `batch_dict`."""
    return {
        "batch_size": 1,
        "n_nodes": case.n_nodes,
        "t_end": case.t_end,
        "dt_out": case.dt_out,
        "t_eval": case.t_eval,
        "length": case.length,
        "diameter": case.diameter,
        "roughness": case.roughness,
        "roughness_multiplier": case.roughness_multiplier,
        "eps_D": case.eps_D,
        "area": case.area,
        "dx": case.dx,
        "V_node": case.V_node,
        "g": case.g,
        "kc_multiplier": case.kc_multiplier,
        "dz": case.dz,
        "elevation_x": case.elevation_x,
        "elevation_z": case.elevation_z,
        "f_shape": case.f_shape,
        "P_grid": case.P_grid,
        "T_grid": case.T_grid,
        "P_min": case.P_min,
        "dP": case.dP,
        "nP": case.nP,
        "T_min": case.T_min,
        "dT": case.dT,
        "nT": case.nT,
        "rho_grid": case.rho_grid,
        "drho_dp_grid": case.drho_dp_grid,
        "mu_grid": case.mu_grid,
        "P_init": np.ascontiguousarray(case.P_init[None, :], dtype=np.float64),
        "m_init": np.ascontiguousarray(case.m_init[None, :], dtype=np.float64),
        "schedule_t": case.schedule_t,
        "P_in_sched": np.ascontiguousarray(case.P_in_sched[None, :], dtype=np.float64),
        "m_in_sched": np.ascontiguousarray(case.m_in_sched[None, :], dtype=np.float64),
        "m_out_sched": np.ascontiguousarray(case.m_out_sched[None, :], dtype=np.float64),
        "T_in_sched": np.ascontiguousarray(case.T_in_sched[None, :], dtype=np.float64),
        "T_out_sched": np.ascontiguousarray(case.T_out_sched[None, :], dtype=np.float64),
        "seed": 0,
    }


def extract_case_from_batch(batch_dict: Dict[str, Any], index: int = 0) -> BenchmarkCase:
    """Extract scenario `index` from a `batch_dict` as a standalone `BenchmarkCase`."""
    assets = load_shipped_kelvin_pvt_and_survey()
    return BenchmarkCase(
        name=f"batch_item_{index}",
        n_nodes=int(batch_dict["n_nodes"]),
        t_end=float(batch_dict["t_end"]),
        dt_out=float(batch_dict["dt_out"]),
        length=float(batch_dict["length"]),
        diameter=float(batch_dict["diameter"]),
        roughness=float(batch_dict["roughness"]),
        area=float(batch_dict["area"]),
        dx=float(batch_dict["dx"]),
        dz=np.ascontiguousarray(batch_dict["dz"], dtype=np.float64),
        elevation_x=np.ascontiguousarray(batch_dict["elevation_x"], dtype=np.float64),
        elevation_z=np.ascontiguousarray(batch_dict["elevation_z"], dtype=np.float64),
        f_shape=np.ascontiguousarray(batch_dict["f_shape"], dtype=np.float64),
        P_grid=np.ascontiguousarray(batch_dict["P_grid"], dtype=np.float64),
        T_grid=np.ascontiguousarray(batch_dict["T_grid"], dtype=np.float64),
        rho_grid=np.ascontiguousarray(batch_dict["rho_grid"], dtype=np.float64),
        drho_dp_grid=np.ascontiguousarray(batch_dict["drho_dp_grid"], dtype=np.float64),
        mu_grid=np.ascontiguousarray(batch_dict["mu_grid"], dtype=np.float64),
        kc_multiplier=float(batch_dict["kc_multiplier"]),
        P_init=np.ascontiguousarray(batch_dict["P_init"][index], dtype=np.float64),
        m_init=np.ascontiguousarray(batch_dict["m_init"][index], dtype=np.float64),
        schedule_t=np.ascontiguousarray(batch_dict["schedule_t"], dtype=np.float64),
        P_in_sched=np.ascontiguousarray(batch_dict["P_in_sched"][index], dtype=np.float64),
        m_in_sched=np.ascontiguousarray(batch_dict["m_in_sched"][index], dtype=np.float64),
        m_out_sched=np.ascontiguousarray(batch_dict["m_out_sched"][index], dtype=np.float64),
        T_in_sched=np.ascontiguousarray(batch_dict["T_in_sched"][index], dtype=np.float64),
        T_out_sched=np.ascontiguousarray(batch_dict["T_out_sched"][index], dtype=np.float64),
        roughness_multiplier=float(batch_dict.get("roughness_multiplier", 1.0)),
        fluid_name=assets["fluid_name"],
        pvt_path=assets["pvt_path"],
        elev_path=assets["elev_path"],
    )


def compute_reference_solution(
    case: BenchmarkCase,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> Dict[str, Any]:
    """
    Compute a tight-tolerance 8th-order Dormand-Prince (`DOP853`) reference
    trajectory of the exact `engine/transient_kernels.py` ODE system sampled at
    `case.t_eval` (`shape (T_out,)`).

    Returns `P` of shape `(T_out, N)` and `m` of shape `(T_out, N - 1)`.
    """
    comps = case.build_engine_components()
    rhs_func = comps["rhs_func"]
    t_eval = case.t_eval
    N = case.n_nodes

    t0 = time.perf_counter()
    sol = solve_ivp(
        rhs_func,
        (0.0, case.t_end),
        case.y0,
        method="DOP853",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        max_step=min(14.0, case.dt_out),
    )
    solve_wall_s = time.perf_counter() - t0
    if not sol.success:
        raise RuntimeError(f"DOP853 reference solve failed: {sol.message}")

    P = np.ascontiguousarray(sol.y[:N, :].T, dtype=np.float64)
    m = np.ascontiguousarray(sol.y[N:, :].T, dtype=np.float64)

    return {
        "method": "DOP853_reference",
        "times": t_eval,
        "P": P,
        "m": m,
        "pressures": sol.y[:N, :],
        "mass_flows": sol.y[N:, :],
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": 0.0,
        "n_steps": int(sol.t.size),
        "n_rhs_evals": int(sol.nfev),
        "n_rejected": 0,
        "rtol": float(rtol),
        "atol": float(atol),
        "sim_hours_per_sec": float((case.t_end / 3600.0) / max(solve_wall_s, 1e-12)),
    }


def _align_array(arr: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if a.ndim == r.ndim + 1 and a.shape[0] == 1:
        a = a[0]
    if a.shape == r.shape:
        return a
    if a.ndim == 2 and r.ndim == 2 and a.T.shape == r.shape and r.shape[0] != r.shape[1]:
        return a.T
    raise ValueError(
        f"Shape mismatch in compute_accuracy_metrics for {name}: "
        f"got {a.shape} vs reference {r.shape}"
    )


def compute_accuracy_metrics(
    P_test: np.ndarray,
    m_test: np.ndarray,
    P_ref: np.ndarray,
    m_ref: np.ndarray,
) -> Dict[str, float]:
    """
    Quantify pressure and mass-flow accuracy between a candidate solver output
    and a high-precision reference trajectory.
    """
    P_ref_64 = np.asarray(P_ref, dtype=np.float64)
    m_ref_64 = np.asarray(m_ref, dtype=np.float64)
    P_tst_64 = _align_array(P_test, P_ref_64, "P")
    m_tst_64 = _align_array(m_test, m_ref_64, "m")

    dP = P_tst_64 - P_ref_64
    dm = m_tst_64 - m_ref_64

    max_p_pa = float(np.max(np.abs(dP)))
    rmse_p_pa = float(np.sqrt(np.mean(dP * dP)))
    mae_p_pa = float(np.mean(np.abs(dP)))

    max_m = float(np.max(np.abs(dm)))
    rmse_m = float(np.sqrt(np.mean(dm * dm)))
    mae_m = float(np.mean(np.abs(dm)))

    return {
        "max_pressure_err_Pa": max_p_pa,
        "rmse_pressure_Pa": rmse_p_pa,
        "mae_pressure_Pa": mae_p_pa,
        "max_pressure_err_barg": max_p_pa / 1.0e5,
        "max_pressure_err_mbar": max_p_pa / 100.0,
        "rmse_pressure_mbar": rmse_p_pa / 100.0,
        "rel_l2_pressure": float(
            np.linalg.norm(dP) / max(float(np.linalg.norm(P_ref_64)), 1e-12)
        ),
        "max_flow_err_kg_s": max_m,
        "rmse_flow_kg_s": rmse_m,
        "mae_flow_kg_s": mae_m,
        "rel_l2_flow": float(
            np.linalg.norm(dm) / max(float(np.linalg.norm(m_ref_64)), 1e-12)
        ),
    }

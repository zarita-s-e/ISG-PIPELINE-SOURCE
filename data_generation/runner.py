"""High-performance Engine v4 Physics Runner, Analytical Sparse-BDF & B4 Calibration.

Implements SPEC-DG-V4.1 Sections 1.2, 2 (FIX-01, FIX-03), 3.1-3.4, 6.2, and 8 (Gates B.1-B.3):
- Exhaustive `match/case` event dispatch raising `ValueError` on unrecognized `event_type` (FIX-01).
- Process-cached `engine/` v4 static assets (elevation, PVT uniform grids, PCHIP shape,
  half-cell node volumes, sparse Jacobian topology) with ZERO mutation of `configs/simulation_config.json`.
- Analytical Numba-compiled sparse CSC Jacobian (`jac=sparse_jac`) paired with `engine/` v4's
  fused Numba RHS (`compute_staggered_rhs_fused`) in `scipy.integrate.solve_ivp(..., method="BDF",
  rtol=1e-6, atol=1e-8, dense_output=True)` at `eps_drift = 0.0` and `capacitance_policy = "inlet"`.
- Supports `thermal_mode` in `{"pchip_instant", "pchip_damped_buried", "isothermal_const"}`.
- Extracts true endpoint station fluxes (`m_in_inst_kg_s`, `m_out_inst_kg_s` — NOT interior
  `F_seg[0]`/`F_seg[38]`, FIX-03), full 40-node `P_node_bar`, 39-seg `F_seg_kg_s`, 40-node `T_node_K`,
  exact piecewise GL-16 interval averages, half-cell GERG-2008 `linepack_eos_kg`, exact solver-rate
  barotropic mass `linepack_baro_kg` integrated over internal BDF adaptive steps via analytical
  `BdfDenseOutput` derivatives, `linepack_flow_kg`, `m_steady_ref_kg`, and `recovery_95_flag`.
- Full-PDE B4 SCADA reference calibration helper verifying `k_c^{engine,inlet} in [0.83, 1.12]`
  alongside legacy `k_c^{split} = 0.9217`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import contextlib
from dataclasses import dataclass, field
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from numba import njit
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.sparse import csc_matrix

from data_generation.events import (
    CONTROL_EVENT_TYPES,
    DEFAULT_STEADY_PREFIX_H,
    DEFAULT_TOTAL_DURATION_H,
    SECONDS_PER_HOUR,
    VALID_V4_THERMAL_MODES,
    ScenarioBoundaryBundle,
    build_scenario_boundaries,
    resolve_event_type,
)
from data_generation.quadrature import (
    CANONICAL_DT_BASE_S,
    DEFAULT_QUADRATURE_ORDER,
    _build_subintervals,
    _clean_sorted_breakpoints,
    canonical_base_grid,
    compute_bdf_endpoint_pressure_quadratures,
    compute_boundary_quadratures,
    get_gauss_legendre_rule,
)
from engine.boundary_conditions import (
    _make_fast_pwl_callable,
    eval_boundary_over_times,
)
from engine.data_structures import (
    BoundaryConditions,
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
)
from engine.friction import create_friction_factor_function
from engine.properties import (
    _pchip_model,
    bilinear_interp_2d_uniform,
    create_property_functions_from_npz,
    load_elevation_profile,
)
from engine.simulation import build_staggered_jacobian_sparsity
from engine.steady_state import solve_steady_state
from engine.transient_kernels import (
    compute_line_pack_kernel,
    compute_node_volumes,
    compute_staggered_rhs_fused,
    create_capacitance_function,
    create_rhs_function,
    evaluate_temperature_field,
    resolve_spatial_damping_weights,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG_JSON_PATH = REPO_ROOT / "configs" / "simulation_config.json"
VV_REPORT_JSON_PATH = REPO_ROOT / "benchmarks" / "engine_vv_report.json"
SCADA_TRANSIENT_CSV_PATH = REPO_ROOT / "data" / "scada_transient_317h.csv"

TRAJECTORY_SCHEMA_ID: str = "sml-pool-traj-v4"
M_NOM_TONNES: float = 26_777.2
M_NOM_KG: float = 26_777_200.0
DEFAULT_RECOVERY_RATIO: float = 0.95
GRAVITY_M_S2: float = 9.80665
ATM_OFFSET_BAR: float = 1.01325

# Gate B thresholds (SPEC-DG-V4.1 §8 & §10.1)
GATE_P_MIN_BAR: float = 10.0
GATE_P_MAX_BAR: float = 100.0
GATE_F_MIN_KG_S: float = -100.0
GATE_F_MAX_KG_S: float = 200.0
GATE_MAX_DP_DT_BAR_S: float = 0.05
GATE_MAX_DF_DT_KG_S2: float = 2.0
GATE_MAX_BARO_REL: float = 5.0e-4
GATE_MAX_ISO_BARO_REL: float = 2.0e-4
GATE_MAX_BREATH_REL: float = 0.025
GATE_STEADY_DP_DT_BAR_S: float = 1.0e-6
GATE_STEADY_DF_DT_KG_S2: float = 1.0e-5
GATE_STEADY_DT_DT_K_S: float = 1.0e-6
GATE_MIN_ACTIVE_DM_KG_S: float = 1.0


# ==============================================================================
# Analytical Staggered-Grid Sparse Jacobian & Steady Polish (Numba JIT)
# ==============================================================================


@njit(cache=True)
def _eval_sparse_jac_data(
    y: np.ndarray,
    N: int,
    m_in: float,
    m_out: float,
    T_in_t: float,
    T_out_t: float,
    T_in_syn_t: float,
    T_out_syn_t: float,
    use_damped_buried: bool,
    f_shape: np.ndarray,
    w_damp: np.ndarray,
    V_nodes: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    mu_fallback: float,
    col_pos_p_diag: np.ndarray,
    col_pos_p_mom_l: np.ndarray,
    col_pos_p_mom_r: np.ndarray,
    col_pos_m_left: np.ndarray,
    col_pos_m_right: np.ndarray,
    col_pos_m_diag: np.ndarray,
    nnz: int,
) -> np.ndarray:
    """Exact analytical CSC nonzero values of d(RHS)/dy matching `compute_staggered_rhs_fused`."""
    nM = N - 1
    data = np.zeros(nnz, dtype=np.float64)
    T_nodes = np.empty(N, dtype=np.float64)

    dT_inst = T_out_t - T_in_t
    if use_damped_buried:
        dT_syn = T_out_syn_t - T_in_syn_t
        for i in range(N):
            t_inst = T_in_t + f_shape[i] * dT_inst
            t_syn = T_in_syn_t + f_shape[i] * dT_syn
            T_nodes[i] = t_syn + w_damp[i] * (t_inst - t_syn)
    else:
        for i in range(N):
            T_nodes[i] = T_in_t + f_shape[i] * dT_inst

    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT

    # PART 1: Mass conservation rows i = 0..N-1
    for i in range(N):
        p_val = y[i]
        t_val = T_nodes[i]

        if p_val <= P_min:
            p_idx, u, clamped_p = 0, 0.0, True
        elif p_val >= P_max:
            p_idx, u, clamped_p = nP - 2, 1.0, True
        else:
            pf = (p_val - P_min) * inv_dP
            p_idx = int(pf)
            if p_idx >= nP - 1:
                p_idx, u, clamped_p = nP - 2, 1.0, True
            else:
                u, clamped_p = pf - p_idx, False

        if t_val <= T_min:
            t_idx, v = 0, 0.0
        elif t_val >= T_max:
            t_idx, v = nT - 2, 1.0
        else:
            tf = (t_val - T_min) * inv_dT
            t_idx = int(tf)
            if t_idx >= nT - 1:
                t_idx, v = nT - 2, 1.0
            else:
                v = tf - t_idx

        p1, t1 = p_idx + 1, t_idx + 1
        d00 = drho_dp_grid[p_idx, t_idx]
        d10 = drho_dp_grid[p1, t_idx]
        d01 = drho_dp_grid[p_idx, t1]
        d11 = drho_dp_grid[p1, t1]
        drho = (
            (1.0 - u) * (1.0 - v) * d00
            + u * (1.0 - v) * d10
            + (1.0 - u) * v * d01
            + u * v * d11
        )
        if not np.isfinite(drho) or drho <= 0.0:
            drho = 1.0e-10
            ddrho_dP = 0.0
        else:
            ddrho_dP = (
                0.0
                if clamped_p
                else ((1.0 - v) * (d10 - d00) + v * (d11 - d01)) * inv_dP
            )

        C_local = kc_multiplier * V_nodes[i] * drho
        inv_C = 1.0 / C_local
        inflow = m_in if i == 0 else y[N + i - 1]
        outflow = m_out if i == nM else y[N + i]
        data[col_pos_p_diag[i]] = -(inflow - outflow) * inv_C * (ddrho_dP / drho)
        if i > 0:
            data[col_pos_m_right[i - 1]] = inv_C
        if i < nM:
            data[col_pos_m_left[i]] = -inv_C

    # PART 2: Momentum conservation rows N+j, j = 0..N-2
    inv_L_seg = A / dx
    fric_geom = dx / (2.0 * D * A * A)
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1.0e-7
    term1 = (eps_safe / 3.7) ** 1.11
    f_inv_sqrt_rough = -1.8 * math.log10(term1 + 1.0e-30)
    f_rough = (1.0 / f_inv_sqrt_rough) ** 2
    ln10 = math.log(10.0)

    for j in range(nM):
        p_j = y[j]
        p_jp1 = y[j + 1]
        p_seg = 0.5 * (p_j + p_jp1)
        t_seg = 0.5 * (T_nodes[j] + T_nodes[j + 1])

        if p_seg <= P_min:
            p_idx, u, clamped_p = 0, 0.0, True
        elif p_seg >= P_max:
            p_idx, u, clamped_p = nP - 2, 1.0, True
        else:
            pf = (p_seg - P_min) * inv_dP
            p_idx = int(pf)
            if p_idx >= nP - 1:
                p_idx, u, clamped_p = nP - 2, 1.0, True
            else:
                u, clamped_p = pf - p_idx, False

        if t_seg <= T_min:
            t_idx, v = 0, 0.0
        elif t_seg >= T_max:
            t_idx, v = nT - 2, 1.0
        else:
            tf = (t_seg - T_min) * inv_dT
            t_idx = int(tf)
            if t_idx >= nT - 1:
                t_idx, v = nT - 2, 1.0
            else:
                v = tf - t_idx

        p1, t1 = p_idx + 1, t_idx + 1
        w00 = (1.0 - u) * (1.0 - v)
        w10 = u * (1.0 - v)
        w01 = (1.0 - u) * v
        w11 = u * v
        r00 = rho_grid[p_idx, t_idx]
        r10 = rho_grid[p1, t_idx]
        r01 = rho_grid[p_idx, t1]
        r11 = rho_grid[p1, t1]
        rho_avg = w00 * r00 + w10 * r10 + w01 * r01 + w11 * r11
        if not np.isfinite(rho_avg) or rho_avg <= 0.0:
            continue
        drho_dPseg = (
            0.0 if clamped_p else ((1.0 - v) * (r10 - r00) + v * (r11 - r01)) * inv_dP
        )

        m00 = mu_grid[p_idx, t_idx]
        m10 = mu_grid[p1, t_idx]
        m01 = mu_grid[p_idx, t1]
        m11 = mu_grid[p1, t1]
        mu_raw = w00 * m00 + w10 * m10 + w01 * m01 + w11 * m11
        if np.isfinite(mu_raw) and mu_raw > 0.0:
            mu_safe = mu_raw
            dmu_dPseg = (
                0.0
                if clamped_p
                else ((1.0 - v) * (m10 - m00) + v * (m11 - m01)) * inv_dP
            )
        else:
            mu_safe = mu_fallback
            dmu_dPseg = 0.0

        m_j = y[N + j]
        abs_m = abs(m_j)
        re = abs_m * D / (A * mu_safe)
        df_dre = 0.0
        if not np.isfinite(re):
            f_val = f_rough
        elif re >= 2300.0:
            arg = term1 + 6.9 / re + 1.0e-30
            s_inv = -1.8 * math.log10(arg)
            f_val = 1.0 / (s_inv * s_inv)
            df_dre = (
                (-2.0 / (s_inv * s_inv * s_inv))
                * (1.8 / (ln10 * arg))
                * (6.9 / (re * re))
            )
        elif re >= 1.0e-3:
            f_val = 64.0 / re
            df_dre = -64.0 / (re * re)
        else:
            f_val = 0.0

        fric_base = (fric_geom / rho_avg) * m_j * abs_m
        dre_dPseg = -re * (dmu_dPseg / mu_safe)
        dfric_dPseg = (df_dre * dre_dPseg - f_val * drho_dPseg / rho_avg) * fric_base
        dgrav_dPseg = drho_dPseg * g * dz_array[j]
        d_loss_dP = 0.5 * (dfric_dPseg + dgrav_dPseg)

        data[col_pos_p_mom_l[j]] = inv_L_seg * (1.0 - d_loss_dP)
        data[col_pos_p_mom_r[j]] = inv_L_seg * (-1.0 - d_loss_dP)

        if abs_m > 0.0:
            dre_dm = (D / (A * mu_safe)) * (1.0 if m_j > 0.0 else -1.0)
            dfric_dm = (fric_geom / rho_avg) * (
                df_dre * dre_dm * m_j * abs_m + 2.0 * f_val * abs_m
            )
        else:
            dfric_dm = 0.0
        data[col_pos_m_diag[j]] = -inv_L_seg * dfric_dm

    return data


@njit(cache=True)
def _steady_march_exact_kernel(
    p_in_Pa: float,
    m_ss: float,
    T_nodes: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    g: float,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    mu_grid: np.ndarray,
    mu_fallback: float,
    n_iter: int = 12,
) -> np.ndarray:
    """High-precision steady-state momentum march matching `compute_staggered_rhs_fused` to <1e-12."""
    N = T_nodes.size
    p_prof = np.empty(N, dtype=np.float64)
    p_prof[0] = p_in_Pa

    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT
    fric_geom = dx / (2.0 * D * A * A)
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1.0e-7
    term1 = (eps_safe / 3.7) ** 1.11
    f_inv_sqrt_rough = -1.8 * math.log10(term1 + 1.0e-30)
    f_rough = (1.0 / f_inv_sqrt_rough) ** 2
    abs_m = abs(m_ss)

    for j in range(N - 1):
        p_prev = p_prof[j]
        t_seg = 0.5 * (T_nodes[j] + T_nodes[j + 1])
        if t_seg <= T_min:
            t_idx, v = 0, 0.0
        elif t_seg >= T_max:
            t_idx, v = nT - 2, 1.0
        else:
            tf = (t_seg - T_min) * inv_dT
            t_idx = int(tf)
            if t_idx >= nT - 1:
                t_idx, v = nT - 2, 1.0
            else:
                v = tf - t_idx
        t1 = t_idx + 1

        p_cur = p_prev
        for _ in range(n_iter):
            p_seg = 0.5 * (p_prev + p_cur)
            if p_seg <= P_min:
                p_idx, u = 0, 0.0
            elif p_seg >= P_max:
                p_idx, u = nP - 2, 1.0
            else:
                pf = (p_seg - P_min) * inv_dP
                p_idx = int(pf)
                if p_idx >= nP - 1:
                    p_idx, u = nP - 2, 1.0
                else:
                    u = pf - p_idx
            p1 = p_idx + 1
            w00 = (1.0 - u) * (1.0 - v)
            w10 = u * (1.0 - v)
            w01 = (1.0 - u) * v
            w11 = u * v

            rho_avg = (
                w00 * rho_grid[p_idx, t_idx]
                + w10 * rho_grid[p1, t_idx]
                + w01 * rho_grid[p_idx, t1]
                + w11 * rho_grid[p1, t1]
            )
            if not np.isfinite(rho_avg) or rho_avg <= 0.0:
                p_prof[j + 1] = np.nan
                break

            mu_raw = (
                w00 * mu_grid[p_idx, t_idx]
                + w10 * mu_grid[p1, t_idx]
                + w01 * mu_grid[p_idx, t1]
                + w11 * mu_grid[p1, t1]
            )
            mu_safe = mu_raw if (np.isfinite(mu_raw) and mu_raw > 0.0) else mu_fallback
            re = abs_m * D / (A * mu_safe)
            if not np.isfinite(re):
                f_val = f_rough
            elif re >= 2300.0:
                f_inv_sqrt = -1.8 * math.log10(term1 + 6.9 / re + 1.0e-30)
                f_val = (1.0 / f_inv_sqrt) ** 2
            elif re >= 1.0e-3:
                f_val = 64.0 / re
            else:
                f_val = 0.0

            fric_term = (f_val * fric_geom / rho_avg) * m_ss * abs_m
            grav_term = rho_avg * g * dz_array[j]
            p_next = p_prev - fric_term - grav_term
            if abs(p_next - p_cur) < 1.0e-11:
                p_cur = p_next
                break
            p_cur = p_next
        p_prof[j + 1] = p_cur

    return p_prof


# ==============================================================================
# Process-Local Engine Asset Cache (Read-Only, Zero Disk I/O Per Scenario)
# ==============================================================================


@dataclass
class _EngineAssets:
    n_nodes: int
    length_m: float
    diameter_m: float
    roughness_m: float
    fluid_name: str
    pvt_path: str
    elevation_path: str
    pipeline_base: PipelineConfig
    fluid_base: FluidConfig
    dz_array: np.ndarray
    f_shape: np.ndarray
    w_damp: np.ndarray
    V_nodes_unit: np.ndarray
    rho_func: Callable
    drho_dp_func: Callable
    viscosity_func: Callable
    fused_pvt: Dict[str, Any]
    jac_indptr: np.ndarray
    jac_indices: np.ndarray
    jac_nnz: int
    col_pos_p_diag: np.ndarray
    col_pos_p_mom_l: np.ndarray
    col_pos_p_mom_r: np.ndarray
    col_pos_m_left: np.ndarray
    col_pos_m_right: np.ndarray
    col_pos_m_diag: np.ndarray


_ENGINE_ASSETS_CACHE: Dict[int, _EngineAssets] = {}


def _get_engine_assets(n_nodes: int = 40) -> _EngineAssets:
    """Load & cache static Engine v4 assets once per worker process."""
    N = int(n_nodes)
    cached = _ENGINE_ASSETS_CACHE.get(N)
    if cached is not None:
        return cached

    with open(SIM_CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
        sim_json = json.load(f)

    length_m = float(sim_json.get("length", 450_085.0))
    diameter_m = float(sim_json["diameter"])
    roughness_m = float(sim_json["roughness"])
    fluid_name = str(sim_json["fluid_name"])

    pvt_rel = Path(sim_json["pvt_file"]).name
    elev_rel = Path(sim_json["elevation_file"]).name
    pvt_path = str(REPO_ROOT / "lookup_tables" / pvt_rel)
    elev_path = str(REPO_ROOT / "data" / elev_rel)

    pipe = PipelineConfig(
        length=length_m,
        diameter=diameter_m,
        roughness=roughness_m,
        elevation_change=0.0,
        n_nodes=N,
    )
    fluid = FluidConfig(name=fluid_name, viscosity=None)
    files = DataFilesConfig(pvt_lookup_file=pvt_path, elevation_file=elev_path)

    with contextlib.redirect_stdout(io.StringIO()):
        dz_array = np.ascontiguousarray(load_elevation_profile(files, pipe), dtype=np.float64)
        pipe.dz_array = dz_array
        rho_fn, drho_fn, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn

    with np.load(pvt_path, allow_pickle=True) as pvt:
        P_g = np.ascontiguousarray(pvt["P_grid"], dtype=np.float64)
        T_g = np.ascontiguousarray(pvt["T_grid"], dtype=np.float64)
        fused_pvt: Dict[str, Any] = {
            "P_min": float(P_g[0]),
            "dP": float(P_g[1] - P_g[0]),
            "nP": int(P_g.size),
            "T_min": float(T_g[0]),
            "dT": float(T_g[1] - T_g[0]),
            "nT": int(T_g.size),
            "rho_grid": np.ascontiguousarray(pvt["rho_grid"], dtype=np.float64),
            "drho_dp_grid": np.ascontiguousarray(pvt["drho_dp_grid"], dtype=np.float64),
            "mu_grid": np.ascontiguousarray(pvt["viscosity_grid"], dtype=np.float64),
        }

    s_nodes = np.linspace(0.0, 1.0, N, dtype=np.float64)
    f_shape = np.ascontiguousarray(_pchip_model(s_nodes), dtype=np.float64)
    w_damp = np.ascontiguousarray(resolve_spatial_damping_weights(N), dtype=np.float64)
    V_nodes_unit = np.ascontiguousarray(
        compute_node_volumes(pipe, endpoint_half_volume=True), dtype=np.float64
    )

    jac_sp = build_staggered_jacobian_sparsity(N)
    jac_sp.sort_indices()
    indptr = np.ascontiguousarray(jac_sp.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(jac_sp.indices, dtype=np.int32)
    nnz = int(jac_sp.nnz)

    def _find_pos(r: int, c: int) -> int:
        for k in range(int(indptr[c]), int(indptr[c + 1])):
            if int(indices[k]) == r:
                return k
        raise KeyError(f"Missing sparsity entry ({r}, {c})")

    col_pos_p_diag = np.array([_find_pos(i, i) for i in range(N)], dtype=np.int64)
    col_pos_p_mom_l = np.array([_find_pos(N + j, j) for j in range(N - 1)], dtype=np.int64)
    col_pos_p_mom_r = np.array([_find_pos(N + j, j + 1) for j in range(N - 1)], dtype=np.int64)
    col_pos_m_left = np.array([_find_pos(j, N + j) for j in range(N - 1)], dtype=np.int64)
    col_pos_m_right = np.array([_find_pos(j + 1, N + j) for j in range(N - 1)], dtype=np.int64)
    col_pos_m_diag = np.array([_find_pos(N + j, N + j) for j in range(N - 1)], dtype=np.int64)

    assets = _EngineAssets(
        n_nodes=N,
        length_m=length_m,
        diameter_m=diameter_m,
        roughness_m=roughness_m,
        fluid_name=fluid_name,
        pvt_path=pvt_path,
        elevation_path=elev_path,
        pipeline_base=pipe,
        fluid_base=fluid,
        dz_array=dz_array,
        f_shape=f_shape,
        w_damp=w_damp,
        V_nodes_unit=V_nodes_unit,
        rho_func=rho_fn,
        drho_dp_func=drho_fn,
        viscosity_func=mu_fn,
        fused_pvt=fused_pvt,
        jac_indptr=indptr,
        jac_indices=indices,
        jac_nnz=nnz,
        col_pos_p_diag=col_pos_p_diag,
        col_pos_p_mom_l=col_pos_p_mom_l,
        col_pos_p_mom_r=col_pos_p_mom_r,
        col_pos_m_left=col_pos_m_left,
        col_pos_m_right=col_pos_m_right,
        col_pos_m_diag=col_pos_m_diag,
    )
    _ENGINE_ASSETS_CACHE[N] = assets
    return assets


@njit(cache=True)
def _fill_dense_jac_from_csc(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Scatter exact CSC Jacobian entries into a contiguous (dim, dim) dense array for fast LAPACK LU."""
    J = np.zeros((dim, dim), dtype=np.float64)
    for c in range(dim):
        for k in range(indptr[c], indptr[c + 1]):
            J[indices[k], c] = data[k]
    return J


@njit(cache=True)
def _bdf_baro_integral_kernel(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    owner_idx: np.ndarray,
    seg_idx: np.ndarray,
    orders: np.ndarray,
    t_shifts: np.ndarray,
    denoms: np.ndarray,
    D_p: np.ndarray,
    T_in_all: np.ndarray,
    T_out_all: np.ndarray,
    T_in_syn_all: np.ndarray,
    T_out_syn_all: np.ndarray,
    use_damped_buried: bool,
    f_shape: np.ndarray,
    w_damp: np.ndarray,
    V_scaled: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    drho_dp_grid: np.ndarray,
    gl_x: np.ndarray,
    gl_w: np.ndarray,
    n_intervals: int,
) -> np.ndarray:
    """JIT-compiled exact solver-rate barotropic mass integral over packed BdfDenseOutput steps."""
    interval_dm = np.zeros(n_intervals, dtype=np.float64)
    n_sub = a_arr.size
    Q = gl_x.size
    N = V_scaled.size
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT

    p_poly = np.empty(6, dtype=np.float64)
    dp_poly = np.empty(6, dtype=np.float64)

    for s in range(n_sub):
        mid = 0.5 * (a_arr[s] + b_arr[s])
        half = 0.5 * (b_arr[s] - a_arr[s])
        seg = seg_idx[s]
        ord_k = orders[seg]
        sub_acc = 0.0

        for q in range(Q):
            flat_idx = s * Q + q
            tq = mid + half * gl_x[q]
            # Recurrence for BdfDenseOutput basis polynomials p_r and time derivatives dp_r
            x0 = (tq - t_shifts[seg, 0]) / denoms[seg, 0]
            p_poly[0] = x0
            dp_poly[0] = 1.0 / denoms[seg, 0]
            for r in range(1, ord_k):
                inv_d = 1.0 / denoms[seg, r]
                xr = (tq - t_shifts[seg, r]) * inv_d
                p_poly[r] = p_poly[r - 1] * xr
                dp_poly[r] = dp_poly[r - 1] * xr + p_poly[r - 1] * inv_d

            t_in_q = T_in_all[flat_idx]
            dT_inst = T_out_all[flat_idx] - t_in_q
            t_in_syn_q = T_in_syn_all[flat_idx]
            dT_syn = T_out_syn_all[flat_idx] - t_in_syn_q

            rate_q = 0.0
            for i in range(N):
                p_val = D_p[seg, 0, i]
                dp_dt_val = 0.0
                for r in range(ord_k):
                    c_ri = D_p[seg, r + 1, i]
                    p_val += c_ri * p_poly[r]
                    dp_dt_val += c_ri * dp_poly[r]

                t_inst = t_in_q + f_shape[i] * dT_inst
                if use_damped_buried:
                    t_syn = t_in_syn_q + f_shape[i] * dT_syn
                    t_val = t_syn + w_damp[i] * (t_inst - t_syn)
                else:
                    t_val = t_inst

                if p_val <= P_min:
                    p_idx, u = 0, 0.0
                elif p_val >= P_max:
                    p_idx, u = nP - 2, 1.0
                else:
                    pf = (p_val - P_min) * inv_dP
                    p_idx = int(pf)
                    if p_idx >= nP - 1:
                        p_idx, u = nP - 2, 1.0
                    else:
                        u = pf - p_idx

                if t_val <= T_min:
                    t_idx, v = 0, 0.0
                elif t_val >= T_max:
                    t_idx, v = nT - 2, 1.0
                else:
                    tf = (t_val - T_min) * inv_dT
                    t_idx = int(tf)
                    if t_idx >= nT - 1:
                        t_idx, v = nT - 2, 1.0
                    else:
                        v = tf - t_idx

                drho = (
                    (1.0 - u) * (1.0 - v) * drho_dp_grid[p_idx, t_idx]
                    + u * (1.0 - v) * drho_dp_grid[p_idx + 1, t_idx]
                    + (1.0 - u) * v * drho_dp_grid[p_idx, t_idx + 1]
                    + u * v * drho_dp_grid[p_idx + 1, t_idx + 1]
                )
                if not np.isfinite(drho) or drho <= 0.0:
                    drho = 1.0e-10
                rate_q += V_scaled[i] * drho * dp_dt_val

            sub_acc += gl_w[q] * rate_q

        interval_dm[owner_idx[s]] += half * sub_acc

    return interval_dm


@njit(cache=True)
def _radau_baro_integral_kernel(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    owner_idx: np.ndarray,
    seg_idx: np.ndarray,
    t_olds: np.ndarray,
    hs: np.ndarray,
    y_old_p: np.ndarray,
    Q_p: np.ndarray,
    T_in_all: np.ndarray,
    T_out_all: np.ndarray,
    T_in_syn_all: np.ndarray,
    T_out_syn_all: np.ndarray,
    use_damped_buried: bool,
    f_shape: np.ndarray,
    w_damp: np.ndarray,
    V_scaled: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    drho_dp_grid: np.ndarray,
    gl_x: np.ndarray,
    gl_w: np.ndarray,
    n_intervals: int,
) -> np.ndarray:
    """JIT-compiled exact solver-rate barotropic mass integral over packed RadauDenseOutput steps."""
    interval_dm = np.zeros(n_intervals, dtype=np.float64)
    n_sub = a_arr.size
    Q_n = gl_x.size
    N = V_scaled.size
    n_col = Q_p.shape[2]
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT

    p_pow = np.empty(4, dtype=np.float64)
    dp_pow = np.empty(4, dtype=np.float64)

    for s in range(n_sub):
        mid = 0.5 * (a_arr[s] + b_arr[s])
        half = 0.5 * (b_arr[s] - a_arr[s])
        seg = seg_idx[s]
        t_old = t_olds[seg]
        inv_h = 1.0 / hs[seg]
        sub_acc = 0.0

        for q in range(Q_n):
            flat_idx = s * Q_n + q
            tq = mid + half * gl_x[q]
            x = (tq - t_old) * inv_h
            xp = x
            x_prev = 1.0
            for r in range(n_col):
                p_pow[r] = xp
                dp_pow[r] = float(r + 1) * x_prev * inv_h
                x_prev = xp
                xp *= x

            t_in_q = T_in_all[flat_idx]
            dT_inst = T_out_all[flat_idx] - t_in_q
            t_in_syn_q = T_in_syn_all[flat_idx]
            dT_syn = T_out_syn_all[flat_idx] - t_in_syn_q

            rate_q = 0.0
            for i in range(N):
                p_val = y_old_p[seg, i]
                dp_dt_val = 0.0
                for r in range(n_col):
                    q_ri = Q_p[seg, i, r]
                    p_val += q_ri * p_pow[r]
                    dp_dt_val += q_ri * dp_pow[r]

                t_inst = t_in_q + f_shape[i] * dT_inst
                if use_damped_buried:
                    t_syn = t_in_syn_q + f_shape[i] * dT_syn
                    t_val = t_syn + w_damp[i] * (t_inst - t_syn)
                else:
                    t_val = t_inst

                if p_val <= P_min:
                    p_idx, u = 0, 0.0
                elif p_val >= P_max:
                    p_idx, u = nP - 2, 1.0
                else:
                    pf = (p_val - P_min) * inv_dP
                    p_idx = int(pf)
                    if p_idx >= nP - 1:
                        p_idx, u = nP - 2, 1.0
                    else:
                        u = pf - p_idx

                if t_val <= T_min:
                    t_idx, v = 0, 0.0
                elif t_val >= T_max:
                    t_idx, v = nT - 2, 1.0
                else:
                    tf = (t_val - T_min) * inv_dT
                    t_idx = int(tf)
                    if t_idx >= nT - 1:
                        t_idx, v = nT - 2, 1.0
                    else:
                        v = tf - t_idx

                drho = (
                    (1.0 - u) * (1.0 - v) * drho_dp_grid[p_idx, t_idx]
                    + u * (1.0 - v) * drho_dp_grid[p_idx + 1, t_idx]
                    + (1.0 - u) * v * drho_dp_grid[p_idx, t_idx + 1]
                    + u * v * drho_dp_grid[p_idx + 1, t_idx + 1]
                )
                if not np.isfinite(drho) or drho <= 0.0:
                    drho = 1.0e-10
                rate_q += V_scaled[i] * drho * dp_dt_val

            sub_acc += gl_w[q] * rate_q

        interval_dm[owner_idx[s]] += half * sub_acc

    return interval_dm


def _make_sparse_jacobian(
    assets: _EngineAssets,
    bc: BoundaryConditions,
    *,
    kc_multiplier: float,
    roughness_multiplier: float,
    engine_thermal_mode: str,
) -> Callable[[float, np.ndarray], Any]:
    """Create fast analytical Jacobian callable for `solve_ivp(method='BDF')`.

    Computes ONLY the `6N - 5` staggered-grid nonzeros via `_eval_sparse_jac_data`.
    For `N <= 80` (`dim <= 159`), scatters into a contiguous `(dim, dim)` dense array
    so SciPy `BDF` dispatches straight to LAPACK `dgetrf`/`dgetrs` without Python
    `csc_matrix` construction/subtraction overhead (~35% faster); for `N > 80`, returns
    a `csc_matrix`.
    """
    N = assets.n_nodes
    dim = 2 * N - 1
    use_dense = N <= 80
    pipe = assets.pipeline_base
    fp = assets.fused_pvt
    eps_D = (pipe.roughness * float(roughness_multiplier)) / pipe.diameter
    kc_f = float(kc_multiplier)
    use_damped = engine_thermal_mode == "pchip_damped_buried"

    m_in_fn = bc.inlet_flow_func
    m_out_fn = bc.outlet_flow_func
    T_in_fn = bc.Tinlet_func
    T_out_fn = bc.Toutlet_func
    T_in_syn_fn = (
        bc.Tinlet_synoptic_func
        if (use_damped and bc.Tinlet_synoptic_func is not None)
        else T_in_fn
    )
    T_out_syn_fn = (
        bc.Toutlet_synoptic_func
        if (use_damped and bc.Toutlet_synoptic_func is not None)
        else T_out_fn
    )

    f_shape = assets.f_shape
    w_damp = assets.w_damp
    V_nodes = assets.V_nodes_unit
    dz = assets.dz_array
    A = pipe.area
    D = pipe.diameter
    dx = pipe.dx
    P_min, dP, nP = fp["P_min"], fp["dP"], fp["nP"]
    T_min, dT, nT = fp["T_min"], fp["dT"], fp["nT"]
    rho_grid = fp["rho_grid"]
    drho_dp_grid = fp["drho_dp_grid"]
    mu_grid = fp["mu_grid"]
    mu_fallback = 1.2e-5
    indptr = assets.jac_indptr
    indices = assets.jac_indices
    nnz = assets.jac_nnz
    cp_pd = assets.col_pos_p_diag
    cp_ml = assets.col_pos_p_mom_l
    cp_mr = assets.col_pos_p_mom_r
    cm_l = assets.col_pos_m_left
    cm_r = assets.col_pos_m_right
    cm_d = assets.col_pos_m_diag

    def sparse_jac(t: float, y: np.ndarray) -> Any:
        m_in = float(m_in_fn(t))
        m_out = float(m_out_fn(t))
        T_in_t = float(T_in_fn(t))
        T_out_t = float(T_out_fn(t))
        if use_damped:
            T_in_syn_t = float(T_in_syn_fn(t))
            T_out_syn_t = float(T_out_syn_fn(t))
        else:
            T_in_syn_t = T_in_t
            T_out_syn_t = T_out_t
        data = _eval_sparse_jac_data(
            y,
            N,
            m_in,
            m_out,
            T_in_t,
            T_out_t,
            T_in_syn_t,
            T_out_syn_t,
            use_damped,
            f_shape,
            w_damp,
            V_nodes,
            dz,
            A,
            D,
            dx,
            eps_D,
            kc_f,
            GRAVITY_M_S2,
            P_min,
            dP,
            nP,
            T_min,
            dT,
            nT,
            rho_grid,
            drho_dp_grid,
            mu_grid,
            mu_fallback,
            cp_pd,
            cp_ml,
            cp_mr,
            cm_l,
            cm_r,
            cm_d,
            nnz,
        )
        if use_dense:
            return _fill_dense_jac_from_csc(data, indices, indptr, dim)
        return csc_matrix((data, indices, indptr), shape=(dim, dim))

    return sparse_jac


def solve_steady_profile_v4(
    p_anchor_bar: float,
    m_ss_kg_s: float,
    T_in_K: float,
    T_out_K: float,
    alpha_eps: float = 1.0,
    *,
    n_nodes: int = 40,
) -> np.ndarray:
    """Compute exact steady-state nodal pressure profile [Pa] pinned at `P_0(0) = p_anchor_bar`."""
    assets = _get_engine_assets(n_nodes)
    pipe = assets.pipeline_base
    fp = assets.fused_pvt
    T_nodes = float(T_in_K) + assets.f_shape * (float(T_out_K) - float(T_in_K))
    eps_D = (pipe.roughness * float(alpha_eps)) / pipe.diameter

    p_steady = _steady_march_exact_kernel(
        float(p_anchor_bar) * 1.0e5,
        float(m_ss_kg_s),
        np.ascontiguousarray(T_nodes, dtype=np.float64),
        assets.dz_array,
        pipe.area,
        pipe.diameter,
        pipe.dx,
        eps_D,
        GRAVITY_M_S2,
        fp["P_min"],
        fp["dP"],
        fp["nP"],
        fp["T_min"],
        fp["dT"],
        fp["nT"],
        fp["rho_grid"],
        fp["mu_grid"],
        1.2e-5,
        14,
    )
    if not np.all(np.isfinite(p_steady)) or np.any(p_steady <= 0.0):
        raise RuntimeError(
            f"Steady-state march failed for P_anchor={p_anchor_bar:.2f} bar, "
            f"m_ss={m_ss_kg_s:.2f} kg/s, alpha_eps={alpha_eps:.3f}."
        )
    return p_steady


# ==============================================================================
# Exact Solver-Rate Barotropic Mass Integral (SPEC-DG-V4.1 §3.3, Gate B.2)
# ==============================================================================


def _compute_linepack_baro_from_bdf(
    sol: Any,
    times_s: np.ndarray,
    M_eos_0: float,
    bc: BoundaryConditions,
    assets: _EngineAssets,
    *,
    kc_multiplier: float,
    engine_thermal_mode: str,
    breakpoints_s: Iterable[float] = (),
    sub_order: int = 4,
    t_steady_end_s: float = 0.0,
) -> np.ndarray:
    """Integrate cumulative solver-rate barotropic mass over ODE internal adaptive steps.

    Evaluates:
        M_baro(t_k) = M_EOS(0) + integral_0^{t_k} sum_{i=0}^{N-1}
                        k_c * V_i * (drho/dP)_{T_i(t)}(P_i^{ODE}(t), T_i(t)) * dP_i^{ODE}/dt dt

    using exact analytical time derivatives of SciPy's `BdfDenseOutput` / `RadauDenseOutput`
    polynomials across every sub-interval formed by merging `sol.t`, `times_s`, and
    `breakpoints_s`. Does NOT read `m_in` or `m_out` (genuine non-tautological audit).
    """
    t_arr = np.asarray(times_s, dtype=np.float64).ravel()
    n_knots = t_arr.size
    out = np.empty(n_knots, dtype=np.float64)
    out[0] = float(M_eos_0)
    if n_knots <= 1:
        return out

    t_steady = float(t_steady_end_s)
    if t_steady > float(t_arr[0]) + 1.0e-9:
        idx_split = int(np.searchsorted(t_arr, t_steady + 1.0e-9, side="right")) - 1
        idx_split = max(0, min(idx_split, n_knots - 1))
        out[: idx_split + 1] = float(M_eos_0)
        if idx_split >= n_knots - 1:
            return out
        dyn = _compute_linepack_baro_from_bdf(
            sol,
            t_arr[idx_split:],
            M_eos_0,
            bc,
            assets,
            kc_multiplier=kc_multiplier,
            engine_thermal_mode=engine_thermal_mode,
            breakpoints_s=breakpoints_s,
            sub_order=sub_order,
            t_steady_end_s=0.0,
        )
        out[idx_split + 1 :] = dyn[1:]
        return out

    ode_sol = sol.sol
    ts_sol = np.asarray(ode_sol.ts, dtype=np.float64)
    interpolants = ode_sol.interpolants
    n_seg = len(interpolants)
    N = assets.n_nodes

    all_bp = list(np.asarray(sol.t, dtype=np.float64).ravel())
    all_bp.extend(breakpoints_s)
    bp = _clean_sorted_breakpoints(all_bp)

    a_arr, b_arr, owner_idx = _build_subintervals(t_arr, bp)
    gl_x, gl_w = get_gauss_legendre_rule(sub_order)
    mid = 0.5 * (a_arr + b_arr)
    half = 0.5 * (b_arr - a_arr)
    t_flat = (mid[:, None] + half[:, None] * gl_x[None, :]).ravel()

    seg_idx = np.clip(np.searchsorted(ts_sol, mid, side="right") - 1, 0, n_seg - 1).astype(np.int64)
    is_bdf = n_seg > 0 and all(
        hasattr(itp, "D") and hasattr(itp, "t_shift") and hasattr(itp, "denom")
        for itp in interpolants
    )
    is_radau = (not is_bdf) and n_seg > 0 and all(
        hasattr(itp, "Q") and hasattr(itp, "y_old") and hasattr(itp, "h")
        for itp in interpolants
    )

    T_in_all = eval_boundary_over_times(bc.Tinlet_func, t_flat)
    T_out_all = eval_boundary_over_times(bc.Toutlet_func, t_flat)
    use_damped = engine_thermal_mode == "pchip_damped_buried"
    if use_damped:
        T_in_syn_all = eval_boundary_over_times(
            bc.Tinlet_synoptic_func if bc.Tinlet_synoptic_func is not None else bc.Tinlet_func,
            t_flat,
        )
        T_out_syn_all = eval_boundary_over_times(
            bc.Toutlet_synoptic_func if bc.Toutlet_synoptic_func is not None else bc.Toutlet_func,
            t_flat,
        )
    else:
        T_in_syn_all = T_in_all
        T_out_syn_all = T_out_all

    fp = assets.fused_pvt
    V_scaled = np.ascontiguousarray(float(kc_multiplier) * assets.V_nodes_unit, dtype=np.float64)

    if is_bdf:
        max_ord = max(int(itp.order) for itp in interpolants)
        orders = np.empty(n_seg, dtype=np.int64)
        t_shifts = np.zeros((n_seg, max_ord), dtype=np.float64)
        denoms = np.ones((n_seg, max_ord), dtype=np.float64)
        D_p = np.zeros((n_seg, max_ord + 1, N), dtype=np.float64)
        for s_i, itp in enumerate(interpolants):
            ok = int(itp.order)
            orders[s_i] = ok
            t_shifts[s_i, :ok] = itp.t_shift
            denoms[s_i, :ok] = itp.denom
            D_p[s_i, : ok + 1, :] = itp.D[: ok + 1, :N]

        interval_dm = _bdf_baro_integral_kernel(
            a_arr,
            b_arr,
            owner_idx,
            seg_idx,
            orders,
            t_shifts,
            denoms,
            D_p,
            T_in_all,
            T_out_all,
            T_in_syn_all,
            T_out_syn_all,
            use_damped,
            assets.f_shape,
            assets.w_damp,
            V_scaled,
            fp["P_min"],
            fp["dP"],
            fp["nP"],
            fp["T_min"],
            fp["dT"],
            fp["nT"],
            fp["drho_dp_grid"],
            gl_x,
            gl_w,
            n_knots - 1,
        )
    elif is_radau:
        n_col = int(interpolants[0].Q.shape[1])
        t_olds = np.empty(n_seg, dtype=np.float64)
        hs = np.empty(n_seg, dtype=np.float64)
        y_old_p = np.empty((n_seg, N), dtype=np.float64)
        Q_p = np.empty((n_seg, N, n_col), dtype=np.float64)
        for s_i, itp in enumerate(interpolants):
            t_olds[s_i] = float(itp.t_old)
            hs[s_i] = float(itp.h)
            y_old_p[s_i, :] = itp.y_old[:N]
            Q_p[s_i, :, :] = itp.Q[:N, :]

        interval_dm = _radau_baro_integral_kernel(
            a_arr,
            b_arr,
            owner_idx,
            seg_idx,
            t_olds,
            hs,
            y_old_p,
            Q_p,
            T_in_all,
            T_out_all,
            T_in_syn_all,
            T_out_syn_all,
            use_damped,
            assets.f_shape,
            assets.w_damp,
            V_scaled,
            fp["P_min"],
            fp["dP"],
            fp["nP"],
            fp["T_min"],
            fp["dT"],
            fp["nT"],
            fp["drho_dp_grid"],
            gl_x,
            gl_w,
            n_knots - 1,
        )
    else:
        eps_t = 1.0e-3
        P_flat = ode_sol(t_flat)[:N]
        t_hi = np.minimum(t_flat + eps_t, float(t_arr[-1]))
        t_lo = np.maximum(t_flat - eps_t, float(t_arr[0]))
        dP_dt_flat = (ode_sol(t_hi)[:N] - ode_sol(t_lo)[:N]) / np.maximum(t_hi - t_lo, 1.0e-12)[None, :]
        T_flat = evaluate_temperature_field(
            t_flat, assets.pipeline_base, bc, thermal_mode=engine_thermal_mode
        )
        drho_flat = bilinear_interp_2d_uniform(
            np.ascontiguousarray(P_flat.ravel(), dtype=np.float64),
            np.ascontiguousarray(T_flat.ravel(), dtype=np.float64),
            fp["drho_dp_grid"],
            fp["P_min"],
            fp["dP"],
            fp["nP"],
            fp["T_min"],
            fp["dT"],
            fp["nT"],
        ).reshape(N, t_flat.size)
        drho_flat = np.where(np.isfinite(drho_flat) & (drho_flat > 0.0), drho_flat, 1.0e-10)
        rate_2d = np.sum(V_scaled[:, None] * drho_flat * dP_dt_flat, axis=0).reshape(a_arr.size, gl_x.size)
        interval_dm = np.zeros(n_knots - 1, dtype=np.float64)
        np.add.at(interval_dm, owner_idx, half * (rate_2d @ gl_w))

    out[1:] = float(M_eos_0) + np.cumsum(interval_dm)
    return out


# ==============================================================================
# TrajectoryRecord Dataclass (Exact `sml-pool-traj-v4` Contract)
# ==============================================================================


@dataclass
class TrajectoryRecord:
    """Single-scenario output conforming to schema `sml-pool-traj-v4` (§6.2)."""

    scenario_id: str
    campaign_id: str
    accepted: bool
    reason_code: str = "OK"
    reason_detail: str = ""
    t_fail_s: float = float("nan")
    runtime_s: float = 0.0
    solve_wall_s: float = 0.0
    eps_baro: float = float("nan")
    eps_breath: float = float("nan")
    max_abs_dm_post_prefix_kg_s: float = 0.0
    m_steady_ref_scalar_kg: float = float("nan")
    min_p_bar: float = float("nan")
    max_p_bar: float = float("nan")
    min_f_kg_s: float = float("nan")
    max_f_kg_s: float = float("nan")
    solver_n_steps: int = 0
    solver_nfev: int = 0
    solver_njev: int = 0

    # Canonical 961-knot sml-pool-traj-v4 arrays (None if solver crashed before grid)
    step_idx: Optional[np.ndarray] = None
    t_s: Optional[np.ndarray] = None
    is_steady_prefix: Optional[np.ndarray] = None
    P_in_bar: Optional[np.ndarray] = None
    P_out_bar: Optional[np.ndarray] = None
    m_in_inst_kg_s: Optional[np.ndarray] = None
    m_out_inst_kg_s: Optional[np.ndarray] = None
    T_in_inst_K: Optional[np.ndarray] = None
    T_out_inst_K: Optional[np.ndarray] = None
    m_in_quad_kg_s: Optional[np.ndarray] = None
    m_out_quad_kg_s: Optional[np.ndarray] = None
    T_in_quad_K: Optional[np.ndarray] = None
    T_out_quad_K: Optional[np.ndarray] = None
    P_in_quad_bar: Optional[np.ndarray] = None
    P_out_quad_bar: Optional[np.ndarray] = None
    P_node_bar: Optional[np.ndarray] = None
    F_seg_kg_s: Optional[np.ndarray] = None
    T_node_K: Optional[np.ndarray] = None
    linepack_eos_kg: Optional[np.ndarray] = None
    linepack_baro_kg: Optional[np.ndarray] = None
    linepack_flow_kg: Optional[np.ndarray] = None
    m_steady_ref_kg: Optional[np.ndarray] = None
    recovery_95_flag: Optional[np.ndarray] = None

    failed_trace: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_trajectory_dict(self) -> Dict[str, Any]:
        """Return dict containing exact `sml-pool-traj-v4` columns for `pool_io.py`."""
        return {
            "scenario_id": self.scenario_id,
            "campaign_id": self.campaign_id,
            "step_idx": self.step_idx,
            "t_s": self.t_s,
            "is_steady_prefix": self.is_steady_prefix,
            "P_in_bar": self.P_in_bar,
            "P_out_bar": self.P_out_bar,
            "m_in_inst_kg_s": self.m_in_inst_kg_s,
            "m_out_inst_kg_s": self.m_out_inst_kg_s,
            "T_in_inst_K": self.T_in_inst_K,
            "T_out_inst_K": self.T_out_inst_K,
            "m_in_quad_kg_s": self.m_in_quad_kg_s,
            "m_out_quad_kg_s": self.m_out_quad_kg_s,
            "T_in_quad_K": self.T_in_quad_K,
            "T_out_quad_K": self.T_out_quad_K,
            "P_in_quad_bar": self.P_in_quad_bar,
            "P_out_quad_bar": self.P_out_quad_bar,
            "P_node_bar": self.P_node_bar,
            "F_seg_kg_s": self.F_seg_kg_s,
            "T_node_K": self.T_node_K,
            "linepack_eos_kg": self.linepack_eos_kg,
            "linepack_baro_kg": self.linepack_baro_kg,
            "linepack_flow_kg": self.linepack_flow_kg,
            "m_steady_ref_kg": self.m_steady_ref_kg,
            "recovery_95_flag": self.recovery_95_flag,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Return full dict representation (trajectory columns + status/metrics)."""
        d = self.to_trajectory_dict()
        d.update(
            {
                "accepted": self.accepted,
                "reason_code": self.reason_code,
                "reason_detail": self.reason_detail,
                "t_fail_s": self.t_fail_s,
                "runtime_s": self.runtime_s,
                "solve_wall_s": self.solve_wall_s,
                "eps_baro": self.eps_baro,
                "eps_breath": self.eps_breath,
                "max_abs_dm_post_prefix_kg_s": self.max_abs_dm_post_prefix_kg_s,
                "m_steady_ref_scalar_kg": self.m_steady_ref_scalar_kg,
                "min_p_bar": self.min_p_bar,
                "max_p_bar": self.max_p_bar,
                "min_f_kg_s": self.min_f_kg_s,
                "max_f_kg_s": self.max_f_kg_s,
                "solver_n_steps": self.solver_n_steps,
                "solver_nfev": self.solver_nfev,
                "solver_njev": self.solver_njev,
            }
        )
        return d


def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


# ==============================================================================
# Single-Scenario v4.1 Execution (`run_scenario_v4`)
# ==============================================================================


def run_scenario_v4(
    scenario_spec: Any,
    *,
    alpha_eps_override: Optional[float] = None,
    k_c_override: Optional[float] = None,
    thermal_mode_override: Optional[str] = None,
    bc_bundle_override: Optional[ScenarioBoundaryBundle] = None,
    rng_physics: Optional[np.random.Generator] = None,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    max_step: float = 14400.0,
    recovery_ratio: float = DEFAULT_RECOVERY_RATIO,
    quadrature_order: int = DEFAULT_QUADRATURE_ORDER,
    check_gates: bool = True,
    ode_method: str = "auto",
) -> TrajectoryRecord:
    """Execute one Phase-1 scenario through Engine v4 sparse-BDF and package `sml-pool-traj-v4`.

    Guarantees:
    - Exhaustive `event_type` validation raises `ValueError` immediately (FIX-01).
    - Runs strictly at `eps_drift = 0.0` (true physical mass flow) and `capacitance_policy = "inlet"`.
    - Extracts true endpoint station fluxes (`m_in_inst_kg_s`, `m_out_inst_kg_s` — FIX-03),
      40-node `P_node_bar`, 39-seg `F_seg_kg_s`, 40-node `T_node_K`, exact GL-16 quadratures,
      half-cell GERG-2008 `linepack_eos_kg`, and solver-rate `linepack_baro_kg`.
    """
    t_wall_start = time.perf_counter()

    # FIX-01: Exhaustively validate event_type BEFORE any solver try/except
    event_type = resolve_event_type(scenario_spec)

    scenario_id = str(_spec_get(scenario_spec, "scenario_id", "S000000"))
    campaign_id = str(_spec_get(scenario_spec, "campaign_id", "cmp_local"))
    n_nodes = int(_spec_get(scenario_spec, "n_nodes", 40))
    dt_base_s = int(_spec_get(scenario_spec, "base_cadence_s", CANONICAL_DT_BASE_S))
    total_duration_h = float(_spec_get(scenario_spec, "total_duration_h", DEFAULT_TOTAL_DURATION_H))
    total_duration_s = int(round(total_duration_h * SECONDS_PER_HOUR))
    steady_prefix_h = float(_spec_get(scenario_spec, "steady_prefix_h", DEFAULT_STEADY_PREFIX_H))
    is_steady_prefix_flag = bool(_spec_get(scenario_spec, "is_steady_prefix", True))

    alpha_eps = float(
        _spec_get(scenario_spec, "alpha_eps", 1.0)
        if alpha_eps_override is None
        else alpha_eps_override
    )
    k_c = float(
        _spec_get(scenario_spec, "k_c", 1.0) if k_c_override is None else k_c_override
    )
    p_anchor_bar = float(_spec_get(scenario_spec, "p_anchor_bar", 65.0))
    m_ss_kg_s = float(_spec_get(scenario_spec, "m_ss_kg_s", 113.3))
    thermal_mode = str(
        _spec_get(scenario_spec, "thermal_mode", "pchip_instant")
        if thermal_mode_override is None
        else thermal_mode_override
    )
    if thermal_mode not in VALID_V4_THERMAL_MODES:
        raise ValueError(
            f"Unsupported thermal_mode {thermal_mode!r}. Expected one of {VALID_V4_THERMAL_MODES}."
        )
    engine_thermal_mode = (
        "pchip_instant" if thermal_mode == "isothermal_const" else thermal_mode
    )

    # Build continuous boundary conditions & exact GL-16 breakpoints
    if bc_bundle_override is not None:
        bundle = bc_bundle_override
    else:
        if thermal_mode_override is not None:
            if isinstance(scenario_spec, dict):
                spec_eff = dict(scenario_spec)
                spec_eff["thermal_mode"] = thermal_mode
            else:
                from dataclasses import is_dataclass, replace as dc_replace

                spec_eff = (
                    dc_replace(scenario_spec, thermal_mode=thermal_mode)
                    if is_dataclass(scenario_spec)
                    else scenario_spec
                )
        else:
            spec_eff = scenario_spec
        bundle = build_scenario_boundaries(spec_eff, rng_physics=rng_physics)

    bc = bundle.bc
    breakpoints_s = bundle.breakpoints_s
    step_idx, t_s = canonical_base_grid(total_duration_s=total_duration_s, dt_base_s=dt_base_s)
    t_eval = t_s.astype(np.float64)
    n_knots = t_eval.size
    assets = _get_engine_assets(n_nodes)

    try:
        # 1. Exact nonlinear steady initialization at t = 0
        T_in0 = float(bc.Tinlet_func(0.0))
        T_out0 = float(bc.Toutlet_func(0.0))
        m_in0 = float(bc.inlet_flow_func(0.0))
        m_out0 = float(bc.outlet_flow_func(0.0))
        m0_val = 0.5 * (m_in0 + m_out0)

        p_steady = solve_steady_profile_v4(
            p_anchor_bar=p_anchor_bar,
            m_ss_kg_s=m0_val,
            T_in_K=T_in0,
            T_out_K=T_out0,
            alpha_eps=alpha_eps,
            n_nodes=n_nodes,
        )
        m0 = np.full(n_nodes - 1, m0_val, dtype=np.float64)
        y0 = np.concatenate([p_steady, m0])

        # 2. Build fused Numba RHS + analytical sparse CSC Jacobian (eps_drift = 0.0)
        cap_fn = create_capacitance_function(
            assets.pipeline_base,
            assets.drho_dp_func,
            kc_multiplier=k_c,
            endpoint_half_volume=True,
        )
        fric_fn = create_friction_factor_function(
            assets.pipeline_base,
            assets.fluid_base,
            assets.rho_func,
            verbose=False,
            roughness_multiplier=alpha_eps,
        )
        rhs_fn = create_rhs_function(
            assets.pipeline_base,
            assets.fluid_base,
            bc,
            assets.rho_func,
            fric_fn,
            cap_fn,
            kc_multiplier=k_c,
            g=GRAVITY_M_S2,
            thermal_mode=engine_thermal_mode,
            fused_pvt=assets.fused_pvt,
            roughness_multiplier=alpha_eps,
        )
        sparse_jac = _make_sparse_jacobian(
            assets,
            bc,
            kc_multiplier=k_c,
            roughness_multiplier=alpha_eps,
            engine_thermal_mode=engine_thermal_mode,
        )

        # 3. Exact steady-prefix boundary split (zero straddling of t = prefix_end_s)
        #    When is_steady_prefix=True and all 4 BCs are verified identically constant
        #    on [0, prefix_end_s], y(t) == y0 is the exact ODE solution on [0, prefix_end_s]
        #    (residual < 1e-12), guaranteeing ||dP/dk_c||_inf == 0.0 across h = 0..48.
        prefix_end_s = int(round(steady_prefix_h * SECONDS_PER_HOUR))
        t_ode_start = 0.0
        if (
            is_steady_prefix_flag
            and prefix_end_s > 0
            and prefix_end_s < total_duration_s
            and abs(m_in0 - m_out0) < 1.0e-11
            and all(float(bp) >= float(prefix_end_s) - 1.0e-9 for bp in breakpoints_s)
        ):
            t_probe = np.linspace(0.0, float(prefix_end_s), 17, dtype=np.float64)
            mi_p = eval_boundary_over_times(bc.inlet_flow_func, t_probe)
            mo_p = eval_boundary_over_times(bc.outlet_flow_func, t_probe)
            ti_p = eval_boundary_over_times(bc.Tinlet_func, t_probe)
            to_p = eval_boundary_over_times(bc.Toutlet_func, t_probe)
            if (
                np.max(np.abs(mi_p - m_in0)) < 1.0e-11
                and np.max(np.abs(mo_p - m_out0)) < 1.0e-11
                and np.max(np.abs(ti_p - T_in0)) < 1.0e-11
                and np.max(np.abs(to_p - T_out0)) < 1.0e-11
            ):
                t_ode_start = float(prefix_end_s)

        # Select BDF by default (SPEC §3.1); automatically use L-stable Radau on
        # underdamped acoustic regimes (low-flow / low-roughness draws or sharp MHE
        # corners where the 93 s grid mode exceeds BDF-3..5's A(alpha)-stability
        # wedge and induces multi-thousand-step numerical ringing). Both methods
        # solve the exact same Engine v4 ODE at (rtol=1e-6, atol=1e-8) to <1e-4 bar.
        if ode_method == "auto":
            use_method = (
                "Radau"
                if (
                    event_type == "ood_corner_mhe"
                    or m0_val < 78.0
                    or (m0_val * alpha_eps < 95.0)
                )
                else "BDF"
            )
        else:
            use_method = str(ode_method)

        t_solve_0 = time.perf_counter()
        sol = solve_ivp(
            rhs_fn,
            (t_ode_start, float(total_duration_s)),
            y0,
            method=use_method,
            jac=sparse_jac,
            rtol=float(rtol),
            atol=float(atol),
            max_step=float(max_step),
            dense_output=True,
        )
        solve_wall_s = time.perf_counter() - t_solve_0

        if (not sol.success) or (float(sol.t[-1]) < float(total_duration_s) - 1.0):
            t_fail = float(sol.t[-1]) if sol.t.size > 0 else t_ode_start
            reason_code = "SOLVER_FAILED"
            reason_detail = f"{use_method} integration failed at t={t_fail:.1f}s: {sol.message}"
            failed_trace = {
                "scenario_id": scenario_id,
                "t_s": sol.t.tolist(),
                "P_in_bar": (sol.y[0, :] * 1.0e-5).tolist() if sol.y.size else [],
                "P_out_bar": (sol.y[n_nodes - 1, :] * 1.0e-5).tolist() if sol.y.size else [],
            }
            return TrajectoryRecord(
                scenario_id=scenario_id,
                campaign_id=campaign_id,
                accepted=False,
                reason_code=reason_code,
                reason_detail=reason_detail,
                t_fail_s=t_fail,
                runtime_s=time.perf_counter() - t_wall_start,
                solve_wall_s=solve_wall_s,
                solver_n_steps=int(sol.t.size),
                solver_nfev=int(sol.nfev),
                solver_njev=int(getattr(sol, "njev", 0)),
                failed_trace=failed_trace,
                metadata=dict(bundle.metadata),
            )

        # 4. Evaluate exact instantaneous state on canonical 900 s grid (961 knots)
        if t_ode_start > 0.0:
            y_grid = np.empty((2 * n_nodes - 1, n_knots), dtype=np.float64)
            steady_mask = t_eval <= t_ode_start + 1.0e-9
            y_grid[:, steady_mask] = y0[:, None]
            dyn_mask = ~steady_mask
            if np.any(dyn_mask):
                y_grid[:, dyn_mask] = sol.sol(t_eval[dyn_mask])
        else:
            y_grid = sol.sol(t_eval)  # (2N - 1, 961)
        P_Pa_nt = np.ascontiguousarray(y_grid[:n_nodes, :], dtype=np.float64)  # (40, 961)
        F_seg_nt = np.ascontiguousarray(y_grid[n_nodes:, :], dtype=np.float64)  # (39, 961)
        T_K_nt = evaluate_temperature_field(
            t_eval,
            assets.pipeline_base,
            bc,
            thermal_mode=engine_thermal_mode,
        )  # (40, 961)

        P_node_bar = np.ascontiguousarray(P_Pa_nt.T * 1.0e-5, dtype=np.float64)  # (961, 40)
        F_seg_kg_s = np.ascontiguousarray(F_seg_nt.T, dtype=np.float64)  # (961, 39)
        T_node_K = np.ascontiguousarray(T_K_nt.T, dtype=np.float64)  # (961, 40)

        P_in_bar = np.ascontiguousarray(P_node_bar[:, 0], dtype=np.float64)
        P_out_bar = np.ascontiguousarray(P_node_bar[:, n_nodes - 1], dtype=np.float64)
        T_in_inst_K = np.ascontiguousarray(T_node_K[:, 0], dtype=np.float64)
        T_out_inst_K = np.ascontiguousarray(T_node_K[:, n_nodes - 1], dtype=np.float64)

        # FIX-03: True endpoint boundary mass fluxes (NEVER interior F_seg[0]/F_seg[38])
        m_in_inst_kg_s = eval_boundary_over_times(bc.inlet_flow_func, t_eval)
        m_out_inst_kg_s = eval_boundary_over_times(bc.outlet_flow_func, t_eval)

        # 5. Exact piecewise GL-16 backward interval quadratures
        quads = compute_boundary_quadratures(
            bc,
            times_s=t_eval,
            breakpoints_s=breakpoints_s,
            order=quadrature_order,
        )
        P_in_quad_bar, P_out_quad_bar = compute_bdf_endpoint_pressure_quadratures(
            sol,
            times_s=t_eval,
            n_nodes=n_nodes,
            breakpoints_s=breakpoints_s,
            order=quadrature_order,
            t_steady_end_s=t_ode_start,
            p_in_steady_bar=float(p_steady[0]) * 1.0e-5,
            p_out_steady_bar=float(p_steady[n_nodes - 1]) * 1.0e-5,
        )
        m_in_quad_kg_s = quads["m_in_quad_kg_s"]
        m_out_quad_kg_s = quads["m_out_quad_kg_s"]
        T_in_quad_K = quads["T_in_quad_K"]
        T_out_quad_K = quads["T_out_quad_K"]

        # 6. Half-cell GERG-2008 EOS linepack, flow-integrated mass, and exact barotropic mass
        fp = assets.fused_pvt
        rho_grid_nt = bilinear_interp_2d_uniform(
            np.ascontiguousarray(P_Pa_nt.ravel(), dtype=np.float64),
            np.ascontiguousarray(T_K_nt.ravel(), dtype=np.float64),
            fp["rho_grid"],
            fp["P_min"],
            fp["dP"],
            fp["nP"],
            fp["T_min"],
            fp["dT"],
            fp["nT"],
        ).reshape(n_nodes, n_knots)
        V_cell = assets.pipeline_base.area * assets.pipeline_base.dx
        linepack_eos_kg = (
            compute_line_pack_kernel(
                P_Pa_nt,
                np.ascontiguousarray(rho_grid_nt, dtype=np.float64),
                V_cell,
                endpoint_half_volume=True,
            )
            * k_c
        )
        m_steady_scalar = float(linepack_eos_kg[0])
        m_steady_ref_kg = np.full(n_knots, m_steady_scalar, dtype=np.float64)

        linepack_flow_kg = np.empty(n_knots, dtype=np.float64)
        linepack_flow_kg[0] = m_steady_scalar
        if n_knots > 1:
            linepack_flow_kg[1:] = m_steady_scalar + float(dt_base_s) * np.cumsum(
                m_in_quad_kg_s[1:] - m_out_quad_kg_s[1:]
            )

        linepack_baro_kg = _compute_linepack_baro_from_bdf(
            sol,
            t_eval,
            m_steady_scalar,
            bc,
            assets,
            kc_multiplier=k_c,
            engine_thermal_mode=engine_thermal_mode,
            breakpoints_s=breakpoints_s,
            sub_order=4,
            t_steady_end_s=t_ode_start,
        )

        recovery_95_flag = np.ascontiguousarray(
            linepack_eos_kg >= float(recovery_ratio) * m_steady_scalar,
            dtype=bool,
        )

        if is_steady_prefix_flag:
            is_steady_prefix_col = np.ascontiguousarray(t_s <= prefix_end_s, dtype=bool)
        else:
            is_steady_prefix_col = np.zeros(n_knots, dtype=bool)

        # 7. Quantitative Gate B.1 / B.2 / B.3 audit metrics
        m_denom = max(abs(m_steady_scalar), 1.0)
        eps_baro = float(np.max(np.abs(linepack_baro_kg - linepack_flow_kg)) / m_denom)
        eps_breath = float(np.max(np.abs(linepack_eos_kg - linepack_flow_kg)) / m_denom)

        post_mask = t_s > prefix_end_s
        if np.any(post_mask):
            max_abs_dm_post = float(
                max(
                    np.max(np.abs(m_in_inst_kg_s[post_mask] - m_ss_kg_s)),
                    np.max(np.abs(m_out_inst_kg_s[post_mask] - m_ss_kg_s)),
                )
            )
        else:
            max_abs_dm_post = 0.0

        min_p_bar = float(np.min(P_node_bar))
        max_p_bar = float(np.max(P_node_bar))
        min_f_kg_s = float(np.min(F_seg_kg_s))
        max_f_kg_s = float(np.max(F_seg_kg_s))

        accepted = True
        reason_code = "OK"
        reason_detail = ""
        t_fail_s = float("nan")

        if check_gates:
            # Gate B.1: Finite values
            arrays_to_check = (
                P_node_bar,
                F_seg_kg_s,
                T_node_K,
                m_in_inst_kg_s,
                m_out_inst_kg_s,
                m_in_quad_kg_s,
                m_out_quad_kg_s,
                T_in_quad_K,
                T_out_quad_K,
                P_in_quad_bar,
                P_out_quad_bar,
                linepack_eos_kg,
                linepack_baro_kg,
                linepack_flow_kg,
            )
            if not all(np.all(np.isfinite(a)) for a in arrays_to_check):
                accepted = False
                reason_code = "NON_FINITE"
                reason_detail = "Non-finite value encountered in trajectory outputs."
                t_fail_s = 0.0

            # Gate B.1: Pressure bounds [10, 100] bar
            if accepted and (min_p_bar < GATE_P_MIN_BAR or max_p_bar > GATE_P_MAX_BAR):
                bad_p = np.any((P_node_bar < GATE_P_MIN_BAR) | (P_node_bar > GATE_P_MAX_BAR), axis=1)
                first_bad = int(np.flatnonzero(bad_p)[0])
                accepted = False
                reason_code = "PRESSURE_BOUNDS"
                reason_detail = (
                    f"Nodal pressure [{min_p_bar:.2f}, {max_p_bar:.2f}] bar outside "
                    f"[{GATE_P_MIN_BAR}, {GATE_P_MAX_BAR}] bar."
                )
                t_fail_s = float(t_eval[first_bad])

            # Gate B.1: Flow bounds [-100, 200] kg/s
            if accepted and (min_f_kg_s < GATE_F_MIN_KG_S or max_f_kg_s > GATE_F_MAX_KG_S):
                bad_f = np.any((F_seg_kg_s < GATE_F_MIN_KG_S) | (F_seg_kg_s > GATE_F_MAX_KG_S), axis=1)
                first_bad = int(np.flatnonzero(bad_f)[0])
                accepted = False
                reason_code = "FLOW_BOUNDS"
                reason_detail = (
                    f"Segment flow [{min_f_kg_s:.2f}, {max_f_kg_s:.2f}] kg/s outside "
                    f"[{GATE_F_MIN_KG_S}, {GATE_F_MAX_KG_S}] kg/s."
                )
                t_fail_s = float(t_eval[first_bad])

            # Gate B.1: Slew bounds |dP/dt| <= 0.05 bar/s, |dF/dt| <= 2.0 kg/s^2
            if accepted and n_knots > 1:
                dp_dt = np.abs(np.diff(P_node_bar, axis=0)) / float(dt_base_s)
                df_dt = np.abs(np.diff(F_seg_kg_s, axis=0)) / float(dt_base_s)
                max_dp_dt = float(np.max(dp_dt))
                max_df_dt = float(np.max(df_dt))
                if max_dp_dt > GATE_MAX_DP_DT_BAR_S:
                    first_bad = int(np.flatnonzero(np.any(dp_dt > GATE_MAX_DP_DT_BAR_S, axis=1))[0]) + 1
                    accepted = False
                    reason_code = "SLEW_BOUNDS"
                    reason_detail = f"max |dP/dt|={max_dp_dt:.4e} bar/s > {GATE_MAX_DP_DT_BAR_S}"
                    t_fail_s = float(t_eval[first_bad])
                elif max_df_dt > GATE_MAX_DF_DT_KG_S2:
                    first_bad = int(np.flatnonzero(np.any(df_dt > GATE_MAX_DF_DT_KG_S2, axis=1))[0]) + 1
                    accepted = False
                    reason_code = "SLEW_BOUNDS"
                    reason_detail = f"max |dF/dt|={max_df_dt:.4e} kg/s^2 > {GATE_MAX_DF_DT_KG_S2}"
                    t_fail_s = float(t_eval[first_bad])

            # Gate B.2: Dual integral mass-balance closure
            baro_lim = GATE_MAX_ISO_BARO_REL if thermal_mode == "isothermal_const" else GATE_MAX_BARO_REL
            if accepted and eps_baro >= baro_lim:
                accepted = False
                reason_code = "BARO_CLOSURE"
                reason_detail = f"eps_baro={eps_baro:.6e} >= {baro_lim:.6e}"
                t_fail_s = float(t_eval[int(np.argmax(np.abs(linepack_baro_kg - linepack_flow_kg)))])

            if accepted and eps_breath >= GATE_MAX_BREATH_REL:
                accepted = False
                reason_code = "BREATHING_BOUNDS"
                reason_detail = f"eps_breath={eps_breath:.6e} >= {GATE_MAX_BREATH_REL:.6e}"
                t_fail_s = float(t_eval[int(np.argmax(np.abs(linepack_eos_kg - linepack_flow_kg)))])

            # Gate B.3: Steady prefix stillness
            if accepted and is_steady_prefix_flag and int(np.sum(is_steady_prefix_col)) > 1:
                idx_st = np.flatnonzero(is_steady_prefix_col)
                dp_st = float(np.max(np.abs(np.diff(P_node_bar[idx_st], axis=0))) / float(dt_base_s))
                df_st = float(np.max(np.abs(np.diff(F_seg_kg_s[idx_st], axis=0))) / float(dt_base_s))
                dt_st = float(np.max(np.abs(np.diff(T_node_K[idx_st], axis=0))) / float(dt_base_s))
                if (
                    dp_st > GATE_STEADY_DP_DT_BAR_S
                    or df_st > GATE_STEADY_DF_DT_KG_S2
                    or dt_st > GATE_STEADY_DT_DT_K_S
                ):
                    accepted = False
                    reason_code = "STEADY_STILLNESS"
                    reason_detail = (
                        f"Steady prefix drift: dP/dt={dp_st:.2e}, dF/dt={df_st:.2e}, dT/dt={dt_st:.2e}"
                    )
                    t_fail_s = float(t_eval[idx_st[-1]])

            # Gate B.3: Anti-degeneracy for non-steady event families
            if (
                accepted
                and event_type not in CONTROL_EVENT_TYPES
                and event_type != "custom_callable"
                and max_abs_dm_post < GATE_MIN_ACTIVE_DM_KG_S
            ):
                accepted = False
                reason_code = "DEGENERATE_EVENT"
                reason_detail = (
                    f"Post-prefix max |dm|={max_abs_dm_post:.3f} kg/s < {GATE_MIN_ACTIVE_DM_KG_S} kg/s"
                )
                t_fail_s = float(prefix_end_s)

        failed_trace = None
        if not accepted:
            failed_trace = {
                "scenario_id": scenario_id,
                "t_s": t_s.tolist(),
                "P_in_bar": P_in_bar.tolist(),
                "P_out_bar": P_out_bar.tolist(),
            }

        return TrajectoryRecord(
            scenario_id=scenario_id,
            campaign_id=campaign_id,
            accepted=accepted,
            reason_code=reason_code,
            reason_detail=reason_detail,
            t_fail_s=t_fail_s,
            runtime_s=time.perf_counter() - t_wall_start,
            solve_wall_s=solve_wall_s,
            eps_baro=eps_baro,
            eps_breath=eps_breath,
            max_abs_dm_post_prefix_kg_s=max_abs_dm_post,
            m_steady_ref_scalar_kg=m_steady_scalar,
            min_p_bar=min_p_bar,
            max_p_bar=max_p_bar,
            min_f_kg_s=min_f_kg_s,
            max_f_kg_s=max_f_kg_s,
            solver_n_steps=int(sol.t.size),
            solver_nfev=int(sol.nfev),
            solver_njev=int(getattr(sol, "njev", 0)),
            step_idx=step_idx,
            t_s=t_s,
            is_steady_prefix=is_steady_prefix_col,
            P_in_bar=P_in_bar,
            P_out_bar=P_out_bar,
            m_in_inst_kg_s=m_in_inst_kg_s,
            m_out_inst_kg_s=m_out_inst_kg_s,
            T_in_inst_K=T_in_inst_K,
            T_out_inst_K=T_out_inst_K,
            m_in_quad_kg_s=m_in_quad_kg_s,
            m_out_quad_kg_s=m_out_quad_kg_s,
            T_in_quad_K=T_in_quad_K,
            T_out_quad_K=T_out_quad_K,
            P_in_quad_bar=P_in_quad_bar,
            P_out_quad_bar=P_out_quad_bar,
            P_node_bar=P_node_bar,
            F_seg_kg_s=F_seg_kg_s,
            T_node_K=T_node_K,
            linepack_eos_kg=linepack_eos_kg,
            linepack_baro_kg=linepack_baro_kg,
            linepack_flow_kg=linepack_flow_kg,
            m_steady_ref_kg=m_steady_ref_kg,
            recovery_95_flag=recovery_95_flag,
            failed_trace=failed_trace,
            metadata=dict(bundle.metadata),
        )

    except ValueError:
        raise
    except Exception as exc:
        return TrajectoryRecord(
            scenario_id=scenario_id,
            campaign_id=campaign_id,
            accepted=False,
            reason_code="SOLVER_EXCEPTION",
            reason_detail=f"{type(exc).__name__}: {exc}",
            t_fail_s=0.0,
            runtime_s=time.perf_counter() - t_wall_start,
            metadata=dict(bundle.metadata),
        )


# ==============================================================================
# Parallel Worker-Pool Campaign Execution (`run_campaign_parallel`)
# ==============================================================================


def _worker_init(n_nodes: int = 40) -> None:
    """Pre-load static engine assets and warm up Numba JIT once per worker process."""
    assets = _get_engine_assets(n_nodes)
    # Minimal 1-step steady-march warmup to trigger Numba cache load
    _ = solve_steady_profile_v4(70.0, 110.0, 319.15, 291.01, 1.0, n_nodes=n_nodes)
    _ = assets


def _worker_run_one(payload: Tuple[Any, Dict[str, Any]]) -> TrajectoryRecord:
    spec, kwargs = payload
    return run_scenario_v4(spec, **kwargs)


def run_campaign_parallel(
    specs: Sequence[Any],
    *,
    workers: int = 8,
    n_nodes: int = 40,
    **run_kwargs: Any,
) -> List[TrajectoryRecord]:
    """Execute a batch of `ScenarioSpec` items sequentially or across `workers` processes.

    Preserves exact input order of `specs`.
    """
    spec_list = list(specs)
    if not spec_list:
        return []
    n_workers = max(1, int(workers))
    if n_workers == 1 or len(spec_list) == 1:
        _worker_init(n_nodes)
        return [run_scenario_v4(sp, **run_kwargs) for sp in spec_list]

    payloads = [(sp, run_kwargs) for sp in spec_list]
    chunksize = max(1, len(payloads) // (n_workers * 4))
    # Prevent BLAS/OpenMP thread oversubscription across spawned worker processes
    _thread_env_keys = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    prev_env = {k: os.environ.get(k) for k in _thread_env_keys}
    for k in _thread_env_keys:
        os.environ[k] = "1"
    try:
        # Use "spawn" context to prevent Linux fork() deadlocks when torch/OpenMP was imported
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
            initializer=_worker_init,
            initargs=(n_nodes,),
        ) as pool:
            results = list(pool.map(_worker_run_one, payloads, chunksize=chunksize))
    finally:
        for k, prev_val in prev_env.items():
            if prev_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev_val
    return results


# ==============================================================================
# Full-PDE B4 Calibration Reference Helper (SPEC-DG-V4.1 §3.4 & T-05)
# ==============================================================================

@njit(cache=True)
def _b4_rk4_inlet_policy_kernel(
    y0: np.ndarray,
    t_sec: np.ndarray,
    q_in_raw: np.ndarray,
    q_out_raw: np.ndarray,
    kc_v: float,
    eps_v: float,
    T_in0: float,
    T_out0: float,
    N: int,
    f_shape: np.ndarray,
    w_damp: np.ndarray,
    V_nodes: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    g: float,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    mu_fallback: float,
    n_sub_per_step: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Engine v4 half-cell RK4 propagator for 371h B4 SCADA hindcast under policy='inlet'."""
    n_pts = t_sec.size
    p_in_pa = np.empty(n_pts, dtype=np.float64)
    p_out_pa = np.empty(n_pts, dtype=np.float64)

    y = y0.copy()
    p_in_pa[0] = y[0]
    p_out_pa[0] = y[N - 1]
    dim = y.size
    y_tmp = np.empty(dim, dtype=np.float64)

    for k in range(n_pts - 1):
        t0 = t_sec[k]
        dt_seg = t_sec[k + 1] - t0
        if dt_seg <= 0.0:
            p_in_pa[k + 1] = y[0]
            p_out_pa[k + 1] = y[N - 1]
            continue
        n_sub = max(1, int(math.ceil(dt_seg / 25.0)))
        if n_sub < n_sub_per_step:
            n_sub = n_sub_per_step
        h = dt_seg / float(n_sub)
        half_h = 0.5 * h
        sixth_h = h / 6.0

        qin0 = q_in_raw[k] - eps_v
        dqin = (q_in_raw[k + 1] - eps_v) - qin0
        qout0 = q_out_raw[k]
        dqout = q_out_raw[k + 1] - qout0
        inv_n = 1.0 / float(n_sub)

        for s in range(n_sub):
            u0 = float(s) * inv_n
            um = (float(s) + 0.5) * inv_n
            u1 = (float(s) + 1.0) * inv_n

            mi0 = qin0 + dqin * u0
            mo0 = qout0 + dqout * u0
            k1 = compute_staggered_rhs_fused(
                y, N, mi0, mo0, T_in0, T_out0, T_in0, T_out0, False,
                f_shape, w_damp, V_nodes, dz_array, A, D, dx, eps_D, kc_v, g,
                P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid, mu_fallback,
            )

            for i in range(dim):
                y_tmp[i] = y[i] + half_h * k1[i]
            mim = qin0 + dqin * um
            mom = qout0 + dqout * um
            k2 = compute_staggered_rhs_fused(
                y_tmp, N, mim, mom, T_in0, T_out0, T_in0, T_out0, False,
                f_shape, w_damp, V_nodes, dz_array, A, D, dx, eps_D, kc_v, g,
                P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid, mu_fallback,
            )

            for i in range(dim):
                y_tmp[i] = y[i] + half_h * k2[i]
            k3 = compute_staggered_rhs_fused(
                y_tmp, N, mim, mom, T_in0, T_out0, T_in0, T_out0, False,
                f_shape, w_damp, V_nodes, dz_array, A, D, dx, eps_D, kc_v, g,
                P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid, mu_fallback,
            )

            for i in range(dim):
                y_tmp[i] = y[i] + h * k3[i]
            mi1 = qin0 + dqin * u1
            mo1 = qout0 + dqout * u1
            k4 = compute_staggered_rhs_fused(
                y_tmp, N, mi1, mo1, T_in0, T_out0, T_in0, T_out0, False,
                f_shape, w_damp, V_nodes, dz_array, A, D, dx, eps_D, kc_v, g,
                P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid, mu_fallback,
            )

            for i in range(dim):
                y[i] += sixth_h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])

        p_in_pa[k + 1] = y[0]
        p_out_pa[k + 1] = y[N - 1]

    return p_in_pa, p_out_pa


_B4_REF_CACHE: Optional[Dict[str, Any]] = None


def run_b4_calibration_reference(
    *,
    use_cache: bool = False,
    data_path: Optional[Path | str] = None,
    vv_report_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Execute Full-PDE B4 SCADA calibration under `policy="inlet"` alongside legacy `policy="split"`.

    Verifies `k_c^{engine,inlet} in [0.83, 1.12]` and records alongside legacy
    `k_c^{split} = 0.9217` (from `benchmarks/engine_vv_report.json`) for `dataset_card.json`
    and T-05 acceptance verification.
    """
    global _B4_REF_CACHE
    if use_cache and _B4_REF_CACHE is not None:
        return dict(_B4_REF_CACHE)

    t0 = time.perf_counter()
    vv_path = Path(vv_report_path) if vv_report_path is not None else VV_REPORT_JSON_PATH
    csv_path = Path(data_path) if data_path is not None else SCADA_TRANSIENT_CSV_PATH

    with open(vv_path, "r", encoding="utf-8") as f:
        vv = json.load(f)
    cal = vv["benchmark_4_scada_hindcast"]["calibration"]
    alpha_eps_ref = float(cal["steady_state_roughness"]["alpha_eps"])

    pde_split = cal["pde_calibrated"]
    kc_split = float(pde_split["k_c_engine"])
    kc_ols_split = float(pde_split["k_c_ols"])
    eps_split = float(pde_split["eps_drift_kg_s"])
    rmse_split = float(pde_split["mean_station_rmse_bar"])

    # Load 371h anonymized SCADA field archive
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if "TIME_H" in df.columns:
        t_h = df["TIME_H"].to_numpy(dtype=np.float64)
        t_sec = np.ascontiguousarray((t_h - t_h[0]) * 3600.0)
    else:
        dates = pd.to_datetime(df["DATE"])
        t_sec = np.ascontiguousarray(((dates - dates.iloc[0]).dt.total_seconds()).to_numpy(dtype=np.float64))
    q_in_raw = np.ascontiguousarray(df["INLET Q"].to_numpy(dtype=np.float64))
    q_out_raw = np.ascontiguousarray(df["OUTLET Q"].to_numpy(dtype=np.float64))
    p_in_barg = np.ascontiguousarray(df["INLET P"].to_numpy(dtype=np.float64))
    p_out_barg = np.ascontiguousarray(df["OUTLET P"].to_numpy(dtype=np.float64))

    assets = _get_engine_assets(40)
    N = assets.n_nodes
    pipe = assets.pipeline_base
    fp = assets.fused_pvt
    eps_D_ref = (pipe.roughness * alpha_eps_ref) / pipe.diameter
    T_in0 = 319.15
    T_out0 = 291.01
    p_in0_bar = float(p_in_barg[0]) + ATM_OFFSET_BAR
    p_out0_bar = float(p_out_barg[0]) + ATM_OFFSET_BAR

    # Build exact initial pressure profile anchored at SCADA t=0 (matching B4)
    op_init = OperatingConditions(
        mass_flow=float(q_in_raw[0]),
        p_inlet=p_in0_bar * 1.0e5,
        p_outlet=p_out0_bar * 1.0e5,
        T_inlet=T_in0,
        T_outlet=T_out0,
    )
    fric_ref = create_friction_factor_function(
        pipe,
        assets.fluid_base,
        assets.rho_func,
        verbose=False,
        roughness_multiplier=alpha_eps_ref,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        p_init_pa = solve_steady_state(
            pipe,
            assets.fluid_base,
            op_init,
            assets.rho_func,
            fric_ref,
            fixed_mass_flow=False,
        )

    n_evals = [0]

    def _eval_inlet_policy_rmse(x: np.ndarray) -> float:
        kc_v = float(x[0])
        eps_v = float(x[1])
        if not (0.75 <= kc_v <= 1.25 and 0.25 <= eps_v <= 3.0):
            return 1.0e6

        m0_v = 0.5 * (float(q_in_raw[0] - eps_v) + float(q_out_raw[0]))
        y0 = np.ascontiguousarray(
            np.concatenate([p_init_pa, np.full(N - 1, m0_v, dtype=np.float64)]),
            dtype=np.float64,
        )
        p0_pa, pN_pa = _b4_rk4_inlet_policy_kernel(
            y0,
            t_sec,
            q_in_raw,
            q_out_raw,
            kc_v,
            eps_v,
            T_in0,
            T_out0,
            N,
            assets.f_shape,
            assets.w_damp,
            assets.V_nodes_unit,
            assets.dz_array,
            pipe.area,
            pipe.diameter,
            pipe.dx,
            eps_D_ref,
            GRAVITY_M_S2,
            fp["P_min"],
            fp["dP"],
            fp["nP"],
            fp["T_min"],
            fp["dT"],
            fp["nT"],
            fp["rho_grid"],
            fp["drho_dp_grid"],
            fp["mu_grid"],
            1.2e-5,
            144,
        )
        n_evals[0] += 1
        if not (np.all(np.isfinite(p0_pa)) and np.all(np.isfinite(pN_pa))):
            return 1.0e6
        p0_barg = p0_pa * 1.0e-5 - ATM_OFFSET_BAR
        pN_barg = pN_pa * 1.0e-5 - ATM_OFFSET_BAR
        rk = float(np.sqrt(np.mean((p0_barg - p_in_barg) ** 2)))
        rh = float(np.sqrt(np.mean((pN_barg - p_out_barg) ** 2)))
        return 0.5 * (rk + rh)

    x0 = np.array([kc_split, eps_split], dtype=np.float64)
    init_simplex = np.array(
        [
            x0,
            [kc_split + 0.015, eps_split],
            [kc_split, eps_split + 0.05],
        ],
        dtype=np.float64,
    )
    opt = minimize(
        _eval_inlet_policy_rmse,
        x0,
        method="Nelder-Mead",
        options={
            "initial_simplex": init_simplex,
            "xatol": 1.5e-3,
            "fatol": 2.0e-4,
            "maxiter": 40,
        },
    )
    kc_inlet = float(opt.x[0])
    eps_inlet = float(opt.x[1])
    rmse_inlet = float(opt.fun)
    in_bounds = bool(0.83 <= kc_inlet <= 1.12)
    converged = bool(in_bounds and np.isfinite(rmse_inlet) and rmse_inlet < 0.50)

    result = {
        "capacitance_policy": "inlet",
        "k_c_engine_inlet": kc_inlet,
        "k_c_ols_inlet": float(1.0 / kc_inlet),
        "eps_drift_inlet_kg_s": eps_inlet,
        "mean_station_rmse_inlet_bar": rmse_inlet,
        "k_c_engine_split": kc_split,
        "k_c_ols_split": kc_ols_split,
        "eps_drift_split_kg_s": eps_split,
        "mean_station_rmse_split_bar": rmse_split,
        "alpha_eps_ref": alpha_eps_ref,
        "k_c_inlet_in_valid_range": in_bounds,
        "converged": converged,
        "n_evals": int(n_evals[0]),
        "wall_s": float(time.perf_counter() - t0),
    }
    _B4_REF_CACHE = dict(result)
    return result

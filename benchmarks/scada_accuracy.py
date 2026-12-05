"""
SCADA Ground-Truth Accuracy Benchmark for the PipeTwin-450 1-D Pipeline Digital Twin
against `data/scada_transient_317h.csv` (371 hourly plant observations, 371-hour SCADA archive).

Adopts the optimal solver methodologies established by the numerical cost benchmark:
- Single-scenario interactive/ablation runs: Fused `@njit` `solve_numba_rk4(dt=14.0)`
  (78.5x speedup over baseline `engine/`, `0.010 Pa` vs `DOP853` over 371 hours).
- High-throughput calibration sweeps & Monte Carlo UQ (`B >= 64`):
  - On GPU (Google Colab T4/L4/A100): XLA-fused `JaxBatchedSolver` (`jax_gpu`,
    `vmap + lax.scan`, `float32` gauge-conditioned `P - 6.5 MPa`, up to 10,621x).
  - On CPU: multi-core `numba.prange` (`@njit(parallel=True, nogil=True)`).
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize_scalar

from .common import (
    BARG_TO_PA_OFFSET,
    CELSIUS_TO_KELVIN_OFFSET,
    GRAVITY,
    REPO_ROOT,
    BenchmarkCase,
    build_simulation_config_case,
    case_to_batch,
    load_shipped_kelvin_pvt_and_survey,
)
from .cpu_solvers import (
    _fused_rhs_inplace,
    solve_numba_rk4,
    solve_numba_rk45,
    solve_scipy,
)
from .gpu_solvers import (
    get_compute_environment,
    list_available_gpu_backends,
    solve_batched,
)


# ---------------------------------------------------------------------------
# 1. Ground-Truth SCADA Loader & Linepack Estimator
# ---------------------------------------------------------------------------

def load_scada_ground_truth(
    csv_path: str | Path | None = None,
) -> Dict[str, Any]:
    """
    Load the 371-hour ground-truth SCADA dataset (`data/scada_transient_317h.csv`,
    371 hourly observations, TIME_H 0.0 -> 370.0 h).

    Note: Preserves handling of the trailing space in column `'INLET Q '`.
    """
    path = Path(csv_path) if csv_path is not None else (REPO_ROOT / "data" / "scada_transient_317h.csv")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    col_map = {c.upper(): c for c in df.columns}
    if "TIME_H" in col_map or "T_HOURS" in col_map or "ELAPSED_H" in col_map:
        tcol = col_map.get("TIME_H") or col_map.get("T_HOURS") or col_map.get("ELAPSED_H")
        t_hours = pd.to_numeric(df[tcol], errors="raise").to_numpy(dtype=np.float64)
        t_hours = t_hours - t_hours[0]
        dates = None
    elif "DATE" in col_map:
        dates = pd.to_datetime(df[col_map["DATE"]])
        t_hours = ((dates - dates.iloc[0]).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)
    else:
        t_hours = np.arange(len(df), dtype=np.float64)
        dates = None
    t_sec = t_hours * 3600.0

    q_in = df["INLET Q"].to_numpy(dtype=np.float64)
    q_out = df["OUTLET Q"].to_numpy(dtype=np.float64)
    p_in_barg = df["INLET P"].to_numpy(dtype=np.float64)
    p_out_barg = df["OUTLET P"].to_numpy(dtype=np.float64)
    t_in_c = df["INLET T"].to_numpy(dtype=np.float64)
    t_out_c = df["OUTLET T"].to_numpy(dtype=np.float64)

    return {
        "path": str(path),
        "n_rows": int(len(df)),
        "dates": dates,
        "t_hours": t_hours,
        "t_sec": t_sec,
        "Q_in": q_in,
        "Q_out": q_out,
        "net_Q_raw": q_in - q_out,
        "P_in_barg": p_in_barg,
        "P_out_barg": p_out_barg,
        "dP_barg": p_in_barg - p_out_barg,
        "P_in_Pa": p_in_barg * 1e5 + BARG_TO_PA_OFFSET,
        "P_out_Pa": p_out_barg * 1e5 + BARG_TO_PA_OFFSET,
        "T_in_C": t_in_c,
        "T_out_C": t_out_c,
        "T_in_K": t_in_c + CELSIUS_TO_KELVIN_OFFSET,
        "T_out_K": t_out_c + CELSIUS_TO_KELVIN_OFFSET,
    }


def compute_linepack_tonnes(
    P_Pa: np.ndarray,
    T_in_K: np.ndarray,
    T_out_K: np.ndarray,
    case: BenchmarkCase,
) -> np.ndarray:
    """
    Compute pipeline total gas mass inventory (linepack) in metric tonnes
    using the exact CoolProp `.npz` bilinear density table over `(T_out, N)`
    or `(N,)` pressure arrays.
    """
    P_2d = np.atleast_2d(np.asarray(P_Pa, dtype=np.float64))
    n_t, n_nodes = P_2d.shape
    T_in_arr = np.broadcast_to(np.asarray(T_in_K, dtype=np.float64), (n_t,))
    T_out_arr = np.broadcast_to(np.asarray(T_out_K, dtype=np.float64), (n_t,))
    T_2d = T_in_arr[:, None] + (T_out_arr - T_in_arr)[:, None] * case.f_shape[None, :]

    P_seg = 0.5 * (P_2d[:, :-1] + P_2d[:, 1:])
    T_seg = 0.5 * (T_2d[:, :-1] + T_2d[:, 1:])

    # Vectorized bilinear lookup on uniform PVT grid
    P_min = float(case.P_grid[0])
    dP = float(case.P_grid[1] - case.P_grid[0])
    nP = int(case.P_grid.size)
    T_min = float(case.T_grid[0])
    dT = float(case.T_grid[1] - case.T_grid[0])
    nT = int(case.T_grid.size)

    p_c = np.clip(P_seg, P_min, P_min + (nP - 1) * dP)
    t_c = np.clip(T_seg, T_min, T_min + (nT - 1) * dT)
    p_fl = (p_c - P_min) / dP
    t_fl = (t_c - T_min) / dT
    pi = np.clip(np.floor(p_fl).astype(np.int64), 0, nP - 2)
    ti = np.clip(np.floor(t_fl).astype(np.int64), 0, nT - 2)
    u = np.clip(p_fl - pi, 0.0, 1.0)
    v = np.clip(t_fl - ti, 0.0, 1.0)

    rg = case.rho_grid
    rho_seg = (
        (1.0 - u) * (1.0 - v) * rg[pi, ti]
        + u * (1.0 - v) * rg[pi + 1, ti]
        + (1.0 - u) * v * rg[pi, ti + 1]
        + u * v * rg[pi + 1, ti + 1]
    )
    return np.sum(rho_seg * case.area * case.dx, axis=1) / 1000.0


# ---------------------------------------------------------------------------
# 2. Statistical Accuracy Metrics & Regime Stratification
# ---------------------------------------------------------------------------

def compute_series_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """
    Compute comprehensive publication-grade goodness-of-fit statistics between
    simulated and SCADA ground-truth series.
    """
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    err = p - y
    abs_err = np.abs(err)

    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    bias = float(np.mean(err))
    std_err = float(np.std(err, ddof=1)) if err.size > 1 else 0.0
    max_err = float(np.max(abs_err))
    p95_err = float(np.percentile(abs_err, 95))
    mape = float(np.mean(abs_err / np.maximum(np.abs(y), 1e-6)) * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    nse = r2  # Identical to Nash-Sutcliffe Efficiency

    std_y = float(np.std(y))
    std_p = float(np.std(p))
    if std_y > 1e-12 and std_p > 1e-12:
        pearson_r = float(np.corrcoef(p, y)[0, 1])
    else:
        pearson_r = 0.0

    # Kling-Gupta Efficiency (Gupta et al., 2009)
    alpha = std_p / max(std_y, 1e-12)
    beta = float(np.mean(p)) / max(float(np.mean(y)), 1e-12)
    kge = float(1.0 - np.sqrt((pearson_r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))

    # Cross-correlation lag in hours on first differences (phase-shift check)
    dp_diff = np.diff(p)
    dy_diff = np.diff(y)
    lags = np.arange(-6, 7)
    best_lag = 0
    best_corr = -2.0
    for lag in lags:
        if lag < 0:
            a, b = dp_diff[:lag], dy_diff[-lag:]
        elif lag > 0:
            a, b = dp_diff[lag:], dy_diff[:-lag]
        else:
            a, b = dp_diff, dy_diff
        if np.std(a) > 1e-12 and np.std(b) > 1e-12:
            c = float(np.corrcoef(a, b)[0, 1])
            if c > best_corr:
                best_corr = c
                best_lag = int(lag)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "std_err": round(std_err, 4),
        "max_err": round(max_err, 4),
        "p95_err": round(p95_err, 4),
        "mape_pct": round(mape, 4),
        "r2": round(r2, 5),
        "nse": round(nse, 5),
        "kge": round(kge, 5),
        "pearson_r": round(pearson_r, 5),
        "diff_lag_h": int(best_lag),
        "diff_lag_corr": round(best_corr, 4),
    }


def classify_scada_regimes(scada: Dict[str, Any]) -> np.ndarray:
    """
    Stratify each of the 371 hourly SCADA timestamps into operational regimes:
    - 'Supply Drop (Q_in < 90 kg/s)'
    - 'Depletion (dP/dt < -0.10 bar/h)'
    - 'Repressurization (dP/dt > +0.10 bar/h)'
    - 'Nominal / Quasi-Steady'
    """
    q_in = scada["Q_in"]
    p_mean = 0.5 * (scada["P_in_barg"] + scada["P_out_barg"])
    dp_dt = np.gradient(p_mean, 1.0)  # barg / hour

    labels = np.full(q_in.size, "Nominal / Quasi-Steady", dtype=object)
    labels[dp_dt < -0.10] = "Depletion (dP/dt < -0.10 bar/h)"
    labels[dp_dt > 0.10] = "Repressurization (dP/dt > +0.10 bar/h)"
    labels[q_in < 90.0] = "Supply Drop (Q_in < 90 kg/s)"
    return labels


# ---------------------------------------------------------------------------
# 3. Scenario Builder for SCADA Ablations & Parameter Sweeps
# ---------------------------------------------------------------------------

def build_scada_case(
    scada: Dict[str, Any],
    *,
    name: str = "scada_custom",
    eps_drift: float = 1.452701740762806,
    drift_policy: str = "inlet",
    kc_multiplier: float = 1.0,
    roughness_multiplier: float = 1.0,
    dynamic_temp: bool = False,
    legacy_1h_lag: bool = False,
    n_nodes: int = 40,
    p_in_init_barg: Optional[float] = None,
    p_out_init_barg: Optional[float] = None,
) -> BenchmarkCase:
    """
    Build a `BenchmarkCase` aligned with `data/scada_transient_317h.csv` (`371` hourly points,
    `t = 0 .. 370 h`, or `0 .. 371 h` when `legacy_1h_lag=True` with 1-hour ramp lag).
    """
    base = build_simulation_config_case(n_nodes=n_nodes, dt_out=3600.0)
    if legacy_1h_lag and not dynamic_temp and abs(eps_drift - 1.452701740762806) < 1e-6 and drift_policy == "inlet" and abs(kc_multiplier - 1.0) < 1e-9 and abs(roughness_multiplier - 1.0) < 1e-9:
        return replace(base, name=name)

    q_in_raw = scada["Q_in"].copy()
    q_out_raw = scada["Q_out"].copy()
    t_in_raw = scada["T_in_K"].copy() if dynamic_temp else np.full(scada["n_rows"], float(base.T_in_sched[0]))
    t_out_raw = scada["T_out_K"].copy() if dynamic_temp else np.full(scada["n_rows"], float(base.T_out_sched[0]))

    if legacy_1h_lag:
        schedule_t = np.arange(scada["n_rows"] + 1, dtype=np.float64) * 3600.0
        q_in = np.concatenate([[q_in_raw[0]], q_in_raw])
        q_out = np.concatenate([[q_out_raw[0]], q_out_raw])
        t_in = np.concatenate([[t_in_raw[0]], t_in_raw])
        t_out = np.concatenate([[t_out_raw[0]], t_out_raw])
        t_end = float(scada["n_rows"] * 3600.0)
    else:
        schedule_t = scada["t_sec"].copy()
        q_in = q_in_raw
        q_out = q_out_raw
        t_in = t_in_raw
        t_out = t_out_raw
        t_end = float((scada["n_rows"] - 1) * 3600.0)

    if drift_policy == "inlet":
        q_in = q_in - eps_drift
    elif drift_policy == "outlet":
        q_out = q_out + eps_drift
    elif drift_policy == "split":
        q_in = q_in - 0.5 * eps_drift
        q_out = q_out + 0.5 * eps_drift
    elif drift_policy != "none":
        raise ValueError(f"Unknown drift_policy {drift_policy!r}")

    # Initial pressure profile: keep steady profile scaled/shifted if initial SCADA P differs
    P_init = base.P_init.copy()
    if p_in_init_barg is not None or p_out_init_barg is not None:
        p0_new = (p_in_init_barg * 1e5 + BARG_TO_PA_OFFSET) if p_in_init_barg is not None else float(P_init[0])
        pN_new = (p_out_init_barg * 1e5 + BARG_TO_PA_OFFSET) if p_out_init_barg is not None else float(P_init[-1])
        # Affine rescaling preserving the exact hydraulic/elevation shape
        frac = (P_init - P_init[-1]) / max(float(P_init[0] - P_init[-1]), 1.0)
        P_init = pN_new + frac * (p0_new - pN_new)

    m0_val = 0.5 * (float(q_in[0]) + float(q_out[0]))
    m_init = np.ascontiguousarray(np.full(n_nodes - 1, m0_val, dtype=np.float64))

    return replace(
        base,
        name=name,
        t_end=t_end,
        dt_out=3600.0,
        P_init=np.ascontiguousarray(P_init, dtype=np.float64),
        m_init=m_init,
        schedule_t=np.ascontiguousarray(schedule_t, dtype=np.float64),
        P_in_sched=np.ascontiguousarray(np.full_like(schedule_t, P_init[0]), dtype=np.float64),
        m_in_sched=np.ascontiguousarray(q_in, dtype=np.float64),
        m_out_sched=np.ascontiguousarray(q_out, dtype=np.float64),
        T_in_sched=np.ascontiguousarray(t_in, dtype=np.float64),
        T_out_sched=np.ascontiguousarray(t_out, dtype=np.float64),
        kc_multiplier=float(kc_multiplier),
        roughness_multiplier=float(roughness_multiplier),
    )


# ---------------------------------------------------------------------------
# 3b. Phase-1 Steady-State Roughness Matching (simulation_config.json)
# ---------------------------------------------------------------------------

def match_steady_state_roughness(
    n_nodes: int = 40,
    lower_bound_m: float = 1.0e-6,
    upper_bound_m: float = 1.0e-3,
    xatol: float = 1.0e-7,
    maxiter: int = 50,
) -> Dict[str, Any]:
    """
    Execute bounded scalar optimization of pipe roughness directly
    on `configs/simulation_config.json["ss_matching_data"]` to determine the
    physically consistent steady-state pipe roughness (`optimal_roughness_m`)
    and `roughness_multiplier` BEFORE running transient `(k_c, eps_drift)`
    calibration.
    """
    from engine.data_structures import (
        DataFilesConfig,
        FluidConfig,
        OperatingConditions,
        PipelineConfig,
    )
    from engine.friction import create_friction_factor_function
    from engine.properties import create_property_functions_from_npz
    from engine.steady_state import solve_steady_state

    assets = load_shipped_kelvin_pvt_and_survey()
    cfg = assets["cfg"]
    ss_rows_raw = cfg.get("ss_matching_data") or [["113.3", "70.05", "64.77", "46.0", "17.86"]]
    data_rows = [
        {
            "flow": float(r[0]),
            "p_in": float(r[1]),
            "p_out": float(r[2]),
            "T_in": float(r[3]),
            "T_out": float(r[4]),
        }
        for r in ss_rows_raw
    ]

    x_n = np.linspace(0.0, assets["length"], n_nodes, dtype=np.float64)
    z_n = np.interp(x_n, assets["x_survey"], assets["z_survey"]).astype(np.float64)
    pipe = PipelineConfig(
        length=assets["length"],
        diameter=assets["diameter"],
        roughness=assets["roughness"],
        elevation_change=float(z_n[-1] - z_n[0]),
        n_nodes=n_nodes,
        dz_array=np.ascontiguousarray(np.diff(z_n), dtype=np.float64),
    )
    fluid = FluidConfig(name=assets["fluid_name"], viscosity=None)
    files = DataFilesConfig(pvt_lookup_file=assets["pvt_path"], elevation_file=assets["elev_path"])

    with contextlib.redirect_stdout(io.StringIO()):
        rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn

    eval_count = [0]
    last_solved: List[float] = []

    def _objective(roughness_m: float) -> float:
        pipe.roughness = float(roughness_m)
        fric_fn = create_friction_factor_function(
            pipe, fluid, rho_fn, verbose=False
        )
        sse = 0.0
        solved_flows: List[float] = []
        for row in data_rows:
            op = OperatingConditions(
                mass_flow=row["flow"],
                p_inlet=(row["p_in"] + 1.01325) * 1e5,
                p_outlet=(row["p_out"] + 1.01325) * 1e5,
                T_inlet=row["T_in"] + CELSIUS_TO_KELVIN_OFFSET,
                T_outlet=row["T_out"] + CELSIUS_TO_KELVIN_OFFSET,
            )
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    solve_steady_state(pipe, fluid, op, rho_fn, fric_fn, g=GRAVITY, fixed_mass_flow=False)
                sse += (op.mass_flow - row["flow"]) ** 2
                solved_flows.append(float(op.mass_flow))
            except Exception:
                return 1.0e18
        eval_count[0] += 1
        last_solved[:] = solved_flows
        return float(sse)

    t0 = time.perf_counter()
    opt = minimize_scalar(
        _objective,
        bounds=(lower_bound_m, upper_bound_m),
        method="bounded",
        options={"xatol": xatol, "maxiter": maxiter},
    )
    wall_s = time.perf_counter() - t0

    opt_rough_m = float(opt.x)
    _objective(opt_rough_m)
    mae_mf = float(np.mean([abs(sf - row["flow"]) for sf, row in zip(last_solved, data_rows)]))
    rm_ss = float(opt_rough_m / assets["roughness"])

    return {
        "n_ss_rows": len(data_rows),
        "ss_matching_data": data_rows,
        "base_roughness_mm": round(assets["roughness"] * 1000.0, 6),
        "optimal_roughness_m": opt_rough_m,
        "optimal_roughness_mm": round(opt_rough_m * 1000.0, 6),
        "roughness_multiplier": round(rm_ss, 6),
        "solved_flows_kg_s": [round(x, 4) for x in last_solved],
        "mae_mf_kg_s": round(mae_mf, 6),
        "n_evals": int(eval_count[0]),
        "wall_s": round(wall_s, 3),
    }


# ---------------------------------------------------------------------------
# 4. Fast Parallel Parameter-Sweep Kernel (`Numba prange` for 2D/3D Calibration)
# ---------------------------------------------------------------------------

@njit(parallel=True, nogil=True)
def _sweep_kc_eps_rm_numba(
    kc_vec: np.ndarray,
    eps_vec: np.ndarray,
    rm_vec: np.ndarray,
    policy_code: int,  # 0=inlet, 1=outlet, 2=split
    y0_base: np.ndarray,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    base_eps_D: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    q_in_raw: np.ndarray,
    q_out_raw: np.ndarray,
    T_in_sched: np.ndarray,
    T_out_sched: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    t_eval: np.ndarray,
    dt_step: float,
    P_in_scada_barg: np.ndarray,
    P_out_scada_barg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parallel `@njit(parallel=True)` full-PDE calibration sweep across `B` parameter
    triples `(kc_b, eps_b, rm_b)`, returning `(rmse_inlet, rmse_outlet, rmse_dp)` in barg.
    """
    B = kc_vec.shape[0]
    dim = y0_base.shape[0]
    n_out = t_eval.shape[0]
    n_iv = n_out - 1
    dt_out = t_eval[1] - t_eval[0]
    n_sub = max(1, int(np.ceil(dt_out / dt_step - 1e-12)))
    h = dt_out / n_sub
    half_h = 0.5 * h
    h_six = h / 6.0

    rmse_inlet = np.empty(B, dtype=np.float64)
    rmse_outlet = np.empty(B, dtype=np.float64)
    rmse_dp = np.empty(B, dtype=np.float64)

    for b in prange(B):
        kc_b = kc_vec[b]
        eps_b = eps_vec[b]
        eps_D_b = base_eps_D * rm_vec[b]

        k_len = q_in_raw.shape[0]
        m_in_b = np.empty(k_len, dtype=np.float64)
        m_out_b = np.empty(k_len, dtype=np.float64)
        if policy_code == 0:
            for ki in range(k_len):
                m_in_b[ki] = q_in_raw[ki] - eps_b
                m_out_b[ki] = q_out_raw[ki]
        elif policy_code == 1:
            for ki in range(k_len):
                m_in_b[ki] = q_in_raw[ki]
                m_out_b[ki] = q_out_raw[ki] + eps_b
        else:
            half_eps = 0.5 * eps_b
            for ki in range(k_len):
                m_in_b[ki] = q_in_raw[ki] - half_eps
                m_out_b[ki] = q_out_raw[ki] + half_eps

        y = np.empty(dim, dtype=np.float64)
        for d in range(n_nodes):
            y[d] = y0_base[d]
        m0_val = 0.5 * (m_in_b[0] + m_out_b[0])
        for j in range(n_nodes - 1):
            y[n_nodes + j] = m0_val

        k1 = np.empty(dim, dtype=np.float64)
        k2 = np.empty(dim, dtype=np.float64)
        k3 = np.empty(dim, dtype=np.float64)
        k4 = np.empty(dim, dtype=np.float64)
        yt = np.empty(dim, dtype=np.float64)

        sq_in = 0.0
        sq_out = 0.0
        sq_dp = 0.0

        # Evaluate t = 0
        p0_barg = y[0] / 1e5 - 1.01325
        pN_barg = y[n_nodes - 1] / 1e5 - 1.01325
        e0 = p0_barg - P_in_scada_barg[0]
        eN = pN_barg - P_out_scada_barg[0]
        edp = (p0_barg - pN_barg) - (P_in_scada_barg[0] - P_out_scada_barg[0])
        sq_in += e0 * e0
        sq_out += eN * eN
        sq_dp += edp * edp

        for iv in range(n_iv):
            t_s = t_eval[iv]
            for s in range(n_sub):
                tc = t_s + s * h
                _fused_rhs_inplace(
                    tc, y, k1, n_nodes, area, diameter, dx, eps_D_b, kc_b, g, dz,
                    f_shape, schedule_t, m_in_b, m_out_b, T_in_sched, T_out_sched,
                    P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid,
                )
                for d in range(dim):
                    yt[d] = y[d] + half_h * k1[d]
                _fused_rhs_inplace(
                    tc + half_h, yt, k2, n_nodes, area, diameter, dx, eps_D_b, kc_b, g, dz,
                    f_shape, schedule_t, m_in_b, m_out_b, T_in_sched, T_out_sched,
                    P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid,
                )
                for d in range(dim):
                    yt[d] = y[d] + half_h * k2[d]
                _fused_rhs_inplace(
                    tc + half_h, yt, k3, n_nodes, area, diameter, dx, eps_D_b, kc_b, g, dz,
                    f_shape, schedule_t, m_in_b, m_out_b, T_in_sched, T_out_sched,
                    P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid,
                )
                for d in range(dim):
                    yt[d] = y[d] + h * k3[d]
                _fused_rhs_inplace(
                    tc + h, yt, k4, n_nodes, area, diameter, dx, eps_D_b, kc_b, g, dz,
                    f_shape, schedule_t, m_in_b, m_out_b, T_in_sched, T_out_sched,
                    P_min, dP, nP, T_min, dT, nT, rho_grid, drho_dp_grid, mu_grid,
                )
                for d in range(dim):
                    y[d] += h_six * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d])

            p0_barg = y[0] / 1e5 - 1.01325
            pN_barg = y[n_nodes - 1] / 1e5 - 1.01325
            e0 = p0_barg - P_in_scada_barg[iv + 1]
            eN = pN_barg - P_out_scada_barg[iv + 1]
            edp = (p0_barg - pN_barg) - (P_in_scada_barg[iv + 1] - P_out_scada_barg[iv + 1])
            sq_in += e0 * e0
            sq_out += eN * eN
            sq_dp += edp * edp

        rmse_inlet[b] = np.sqrt(sq_in / n_out)
        rmse_outlet[b] = np.sqrt(sq_out / n_out)
        rmse_dp[b] = np.sqrt(sq_dp / n_out)

    return rmse_inlet, rmse_outlet, rmse_dp


def _sweep_kc_eps_rm_jax_gpu(
    kc_vec: np.ndarray,
    eps_vec: np.ndarray,
    rm_vec: np.ndarray,
    policy_code: int,
    base: BenchmarkCase,
    scada: Dict[str, Any],
    dt_step: float = 14.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    XLA-fused GPU (`jax.lax.scan + fori_loop`, gauge-conditioned `float32`)
    batch sweep across `B` parameter triples `(kc_b, eps_b, rm_b)` simultaneously.
    Executes hundreds of full 371-hour trajectories in ~18-20s on a Tesla T4 GPU.
    """
    import jax
    import jax.numpy as jnp

    jd = jnp.float32
    p_ref = 6.5e6
    B = int(kc_vec.shape[0])
    N = base.n_nodes
    K = base.schedule_t.size

    m_in_b = np.repeat(scada["Q_in"][None, :], B, axis=0).astype(np.float64)
    m_out_b = np.repeat(scada["Q_out"][None, :], B, axis=0).astype(np.float64)
    if policy_code == 0:
        m_in_b -= eps_vec[:, None]
    elif policy_code == 1:
        m_out_b += eps_vec[:, None]
    else:
        m_in_b -= 0.5 * eps_vec[:, None]
        m_out_b += 0.5 * eps_vec[:, None]

    T_in_b = np.repeat(base.T_in_sched[None, :], B, axis=0)
    T_out_b = np.repeat(base.T_out_sched[None, :], B, axis=0)
    bc_j = jnp.asarray(np.stack([m_in_b, m_out_b, T_in_b, T_out_b], axis=1), dtype=jd)  # (B, 4, K)
    st_j = jnp.asarray(base.schedule_t, dtype=jd)

    p0 = jnp.asarray(np.repeat((base.P_init - p_ref)[None, :], B, axis=0), dtype=jd)
    m0 = jnp.asarray(np.repeat((0.5 * (m_in_b[:, 0] + m_out_b[:, 0]))[:, None], N - 1, axis=1), dtype=jd)

    kc_j = jnp.asarray(kc_vec, dtype=jd)[:, None]  # (B, 1)
    rr_j = jnp.asarray(((base.roughness * rm_vec / base.diameter) / 3.7) ** 1.11, dtype=jd)[:, None]  # (B, 1)
    rg_f = jnp.asarray(base.rho_grid.reshape(-1), dtype=jd)
    dg_f = jnp.asarray(base.drho_dp_grid.reshape(-1), dtype=jd)
    mg_f = jnp.asarray(base.mu_grid.reshape(-1), dtype=jd)
    fs_j = jnp.asarray(base.f_shape, dtype=jd)[None, :]
    dz_j = jnp.asarray(base.dz, dtype=jd)[None, :]

    P_min, dP, nP = base.P_min, base.dP, base.nP
    T_min, dT, nT = base.T_min, base.dT, base.nT
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    p_shift = jd(p_ref - P_min)
    inv_dP = jd(1.0 / dP)
    inv_dT = jd(1.0 / dT)
    vol_node = jd(base.area * base.dx)
    inv_2da2 = jd(base.dx / (2.0 * base.diameter * base.area * base.area))
    a_dx = jd(base.area / base.dx)
    d_over_a = jd(base.diameter / base.area)

    dt_out = float(base.t_eval[1] - base.t_eval[0])
    n_sub = max(1, int(np.ceil(dt_out / dt_step - 1e-12)))
    h_f = jd(dt_out / n_sub)
    t_starts_j = jnp.asarray(base.t_eval[:-1], dtype=jd)

    def rhs_j(tc, p_s, m_s):
        idx = jnp.clip(jnp.searchsorted(st_j, tc, side="right") - 1, 0, K - 2)
        t0_k = st_j[idx]
        t1_k = st_j[idx + 1]
        al = jnp.clip((tc - t0_k) / jnp.maximum(t1_k - t0_k, jd(1e-12)), jd(0.0), jd(1.0))
        bcs = bc_j[:, :, idx] + al * (bc_j[:, :, idx + 1] - bc_j[:, :, idx])
        m_in_v, m_out_v, tin_v, tout_v = bcs[:, 0], bcs[:, 1], bcs[:, 2], bcs[:, 3]
        T_n = tin_v[:, None] + (tout_v - tin_v)[:, None] * fs_j
        p_fl = jnp.clip((p_s + p_shift) * inv_dP, jd(0.0), jd(nP - 1))
        t_fl = jnp.clip((jnp.clip(T_n, jd(T_min), jd(T_max)) - jd(T_min)) * inv_dT, jd(0.0), jd(nT - 1))
        pi = jnp.clip(jnp.floor(p_fl).astype(jnp.int32), 0, nP - 2)
        ti = jnp.clip(jnp.floor(t_fl).astype(jnp.int32), 0, nT - 2)
        u = jnp.clip(p_fl - pi.astype(jd), jd(0.0), jd(1.0))
        v = jnp.clip(t_fl - ti.astype(jd), jd(0.0), jd(1.0))
        b00 = pi * nT + ti
        b10 = b00 + nT
        dr = (1 - u) * (1 - v) * dg_f[b00] + u * (1 - v) * dg_f[b10] + (1 - u) * v * dg_f[b00 + 1] + u * v * dg_f[b10 + 1]
        C = kc_j * vol_node * jnp.where(jnp.isfinite(dr) & (dr > jd(0.0)), dr, jd(1e-10))
        dP_dt = jnp.concatenate(
            [(m_in_v[:, None] - m_s[:, 0:1]) / C[:, 0:1], (m_s[:, :-1] - m_s[:, 1:]) / C[:, 1:-1], (m_s[:, -1:] - m_out_v[:, None]) / C[:, -1:]],
            axis=1,
        )
        p_seg_fl = jnp.clip((jd(0.5) * (p_s[:, :-1] + p_s[:, 1:]) + p_shift) * inv_dP, jd(0.0), jd(nP - 1))
        t_seg_fl = jnp.clip((jnp.clip(jd(0.5) * (T_n[:, :-1] + T_n[:, 1:]), jd(T_min), jd(T_max)) - jd(T_min)) * inv_dT, jd(0.0), jd(nT - 1))
        pis = jnp.clip(jnp.floor(p_seg_fl).astype(jnp.int32), 0, nP - 2)
        tis = jnp.clip(jnp.floor(t_seg_fl).astype(jnp.int32), 0, nT - 2)
        us = jnp.clip(p_seg_fl - pis.astype(jd), jd(0.0), jd(1.0))
        vs = jnp.clip(t_seg_fl - tis.astype(jd), jd(0.0), jd(1.0))
        s00 = pis * nT + tis
        s10 = s00 + nT
        w00 = (1 - us) * (1 - vs)
        w10 = us * (1 - vs)
        w01 = (1 - us) * vs
        w11 = us * vs
        rs = w00 * rg_f[s00] + w10 * rg_f[s10] + w01 * rg_f[s00 + 1] + w11 * rg_f[s10 + 1]
        ms = w00 * mg_f[s00] + w10 * mg_f[s10] + w01 * mg_f[s00 + 1] + w11 * mg_f[s10 + 1]
        ma = jnp.abs(m_s)
        re = ma * d_over_a / ms
        re_s = jnp.maximum(re, jd(1e-3))
        f_turb = (jd(-1.8) * jnp.log10(rr_j + jd(6.9) / re_s + jd(1e-30))) ** jd(-2.0)
        fr = jnp.where((~jnp.isfinite(re)) | (re < jd(1e-3)), jd(0.0), jnp.where(re < jd(2300.0), jd(64.0) / re_s, f_turb))
        dm_dt = a_dx * ((p_s[:, :-1] - p_s[:, 1:]) - (fr * inv_2da2 / rs) * m_s * ma - rs * jd(GRAVITY) * dz_j)
        return dP_dt, dm_dt

    @jax.jit
    def scan_sweep(p_in, m_in):
        hh = jd(0.5) * h_f
        h6 = h_f / jd(6.0)

        def iv_body(carry, t_s):
            pc, mc = carry

            def sub_body(s_idx, pm):
                ps, ms = pm
                tc = t_s + s_idx.astype(jd) * h_f
                k1p, k1m = rhs_j(tc, ps, ms)
                k2p, k2m = rhs_j(tc + hh, ps + hh * k1p, ms + hh * k1m)
                k3p, k3m = rhs_j(tc + hh, ps + hh * k2p, ms + hh * k2m)
                k4p, k4m = rhs_j(tc + h_f, ps + h_f * k3p, ms + h_f * k3m)
                return (ps + h6 * (k1p + 2 * k2p + 2 * k3p + k4p), ms + h6 * (k1m + 2 * k2m + 2 * k3m + k4m))

            pe, me = jax.lax.fori_loop(0, n_sub, sub_body, (pc, mc))
            return (pe, me), (pe[:, 0], pe[:, -1])

        _, (p0_seq, pN_seq) = jax.lax.scan(iv_body, (p_in, m_in), t_starts_j)
        p0_all = jnp.concatenate([p_in[:, 0][None, :], p0_seq], axis=0)  # (T, B)
        pN_all = jnp.concatenate([p_in[:, -1][None, :], pN_seq], axis=0)
        return p0_all, pN_all

    p0_dev, pN_dev = scan_sweep(p0, m0)
    p0_dev.block_until_ready()
    p0_barg = (np.asarray(p0_dev, dtype=np.float64) + p_ref) / 1e5 - 1.01325  # (T, B)
    pN_barg = (np.asarray(pN_dev, dtype=np.float64) + p_ref) / 1e5 - 1.01325
    e_inlet = p0_barg - scada["P_in_barg"][:, None]
    e_outlet = pN_barg - scada["P_out_barg"][:, None]
    e_dp = (p0_barg - pN_barg) - scada["dP_barg"][:, None]
    return (
        np.sqrt(np.mean(e_inlet ** 2, axis=0)),
        np.sqrt(np.mean(e_outlet ** 2, axis=0)),
        np.sqrt(np.mean(e_dp ** 2, axis=0)),
    )


def run_2d_pde_calibration_landscape(
    scada: Dict[str, Any],
    kc_grid: np.ndarray | None = None,
    eps_grid: np.ndarray | None = None,
    drift_policy: str = "split",
    dynamic_temp: bool = False,
    roughness_multiplier: float = 1.0,
    dt_step: float = 24.0,
    run_fine_3d_zoom: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate the full 371-hour PDE SCADA RMSE loss surface over `(kc, eps_drift)`
    using XLA-fused `JAX GPU` when available (or parallel Numba `prange` on CPU),
    followed by a 3-D `(kc, eps_drift, roughness_mult)` fine zoom.

    Note: At N=40 (`dx = 11.54 km`), the RK4 acoustic CFL limit is `~43 s`, so
    `dt_step = 24.0 s` (`150` substeps/h) gives `< 0.1 Pa` numerical error while
    running 1.72x faster than `dt = 14.0 s` during parameter-landscape sweeps.
    """
    if kc_grid is None:
        kc_grid = np.linspace(0.80, 1.06, 11, dtype=np.float64)
    if eps_grid is None:
        eps_grid = np.linspace(1.20, 2.15, 13, dtype=np.float64)

    base = build_scada_case(
        scada,
        eps_drift=0.0,
        drift_policy="none",
        kc_multiplier=1.0,
        roughness_multiplier=roughness_multiplier,
        dynamic_temp=dynamic_temp,
        legacy_1h_lag=False,
    )
    policy_map = {"inlet": 0, "outlet": 1, "split": 2}
    p_code = policy_map[drift_policy]
    use_gpu_sweep = "jax_gpu" in list_available_gpu_backends()

    def _eval_batch(k_v: np.ndarray, e_v: np.ndarray, r_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if use_gpu_sweep and k_v.size >= 32:
            return _sweep_kc_eps_rm_jax_gpu(k_v, e_v, r_v, p_code, base, scada, dt_step=dt_step)
        return _sweep_kc_eps_rm_numba(
            k_v, e_v, r_v, p_code,
            base.y0, base.n_nodes, base.area, base.diameter, base.dx,
            base.roughness / base.diameter, GRAVITY, base.dz, base.f_shape,
            base.schedule_t, scada["Q_in"], scada["Q_out"],
            base.T_in_sched, base.T_out_sched,
            base.P_min, base.dP, base.nP, base.T_min, base.dT, base.nT,
            base.rho_grid, base.drho_dp_grid, base.mu_grid,
            base.t_eval, dt_step,
            scada["P_in_barg"], scada["P_out_barg"],
        )

    KC_M, EPS_M = np.meshgrid(kc_grid, eps_grid, indexing="ij")
    kc_flat = np.ascontiguousarray(KC_M.ravel(), dtype=np.float64)
    eps_flat = np.ascontiguousarray(EPS_M.ravel(), dtype=np.float64)
    rm_flat = np.ascontiguousarray(np.full_like(kc_flat, roughness_multiplier), dtype=np.float64)

    t0 = time.perf_counter()
    r_inlet, r_outlet, r_dp = _eval_batch(kc_flat, eps_flat, rm_flat)
    sweep_s = time.perf_counter() - t0

    r_mean = 0.5 * (r_inlet + r_outlet)
    idx_best = int(np.argmin(r_mean))
    kc_init = float(kc_flat[idx_best])
    eps_init = float(eps_flat[idx_best])
    kc_opt, eps_opt, rm_opt = kc_init, eps_init, float(roughness_multiplier)

    t_opt0 = time.perf_counter()
    if run_fine_3d_zoom:
        # Stage 2: Parallel 7x7 = 49-point fine 2-D zoom over (kc, eps_drift) ONLY,
        # keeping steady-state matched `roughness_multiplier` strictly locked for physical consistency.
        kc_fine = np.linspace(max(0.75, kc_init - 0.03), min(1.15, kc_init + 0.03), 7, dtype=np.float64)
        eps_fine = np.linspace(max(0.50, eps_init - 0.12), min(3.00, eps_init + 0.12), 7, dtype=np.float64)
        KF, EF = np.meshgrid(kc_fine, eps_fine, indexing="ij")
        kf_flat = np.ascontiguousarray(KF.ravel(), dtype=np.float64)
        ef_flat = np.ascontiguousarray(EF.ravel(), dtype=np.float64)
        rf_flat = np.ascontiguousarray(np.full_like(kf_flat, roughness_multiplier), dtype=np.float64)

        rk_f, rh_f, rdp_f = _eval_batch(kf_flat, ef_flat, rf_flat)
        score_f = 0.5 * (rk_f + rh_f)
        idx_f = int(np.argmin(score_f))
        kc_opt = float(kf_flat[idx_f])
        eps_opt = float(ef_flat[idx_f])
        rm_opt = float(roughness_multiplier)
    opt_s = time.perf_counter() - t_opt0
    return {
        "kc_grid": kc_grid,
        "eps_grid": eps_grid,
        "rmse_inlet_2d": r_inlet.reshape(KC_M.shape),
        "rmse_outlet_2d": r_outlet.reshape(KC_M.shape),
        "rmse_mean_2d": r_mean.reshape(KC_M.shape),
        "rmse_dp_2d": r_dp.reshape(KC_M.shape),
        "n_grid_evals": int(kc_flat.size),
        "sweep_wall_s": round(sweep_s, 3),
        "polish_wall_s": round(opt_s, 3),
        "grid_best": {
            "kc": round(kc_init, 5),
            "eps_drift": round(eps_init, 5),
            "rmse_mean_barg": round(float(r_mean[idx_best]), 4),
        },
        "optimal_params": {
            "kc_multiplier": round(kc_opt, 5),
            "eps_drift_kg_s": round(eps_opt, 5),
            "roughness_multiplier": round(rm_opt, 5),
            "effective_roughness_mm": round(float(base.roughness * rm_opt * 1000.0), 5),
            "drift_policy": drift_policy,
            "dynamic_temp": dynamic_temp,
        },
    }


# ---------------------------------------------------------------------------
# 5. Monte Carlo Sensor Uncertainty Quantification (JAX GPU / Numba CPU)
# ---------------------------------------------------------------------------

def run_mc_uncertainty_envelope(
    scada: Dict[str, Any],
    best_case: BenchmarkCase,
    *,
    n_samples: int = 256,
    flow_rel_std: float = 0.004,
    drift_std_kg_s: float = 0.15,
    p_init_std_barg: float = 0.08,
    temp_std_K: float = 1.5,
    seed: int = 2026,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """
    Propagate industrial SCADA sensor & calibration uncertainties through the
    full 371-hour PDE ensemble (`JAX XLA Scan` on Colab GPU when available,
    otherwise multi-core `Numba prange` on CPU) to compute 90% & 95% predictive
    confidence bands and empirical SCADA coverage.
    """
    rng = np.random.default_rng(seed)
    B = int(n_samples)
    N = best_case.n_nodes
    K = best_case.schedule_t.size

    P_init_b = np.empty((B, N), dtype=np.float64)
    m_init_b = np.empty((B, N - 1), dtype=np.float64)
    P_in_b = np.empty((B, K), dtype=np.float64)
    m_in_b = np.empty((B, K), dtype=np.float64)
    m_out_b = np.empty((B, K), dtype=np.float64)
    T_in_b = np.empty((B, K), dtype=np.float64)
    T_out_b = np.empty((B, K), dtype=np.float64)

    # Member 0 = nominal deterministic trajectory
    P_init_b[0] = best_case.P_init
    m_init_b[0] = best_case.m_init
    P_in_b[0] = best_case.P_in_sched
    m_in_b[0] = best_case.m_in_sched
    m_out_b[0] = best_case.m_out_sched
    T_in_b[0] = best_case.T_in_sched
    T_out_b[0] = best_case.T_out_sched

    for b in range(1, B):
        dp_pa = rng.normal(0.0, p_init_std_barg * 1e5)
        f_scale = rng.normal(1.0, flow_rel_std)
        d_eps = rng.normal(0.0, drift_std_kg_s)
        dt_in = rng.normal(0.0, temp_std_K)
        dt_out = rng.normal(0.0, temp_std_K * 0.7)

        P_init_b[b] = best_case.P_init + dp_pa
        P_in_b[b] = best_case.P_in_sched + dp_pa
        m_in_b[b] = best_case.m_in_sched * f_scale - 0.5 * d_eps
        m_out_b[b] = best_case.m_out_sched * f_scale + 0.5 * d_eps
        m_init_b[b] = 0.5 * (m_in_b[b, 0] + m_out_b[b, 0])
        T_in_b[b] = best_case.T_in_sched + dt_in
        T_out_b[b] = best_case.T_out_sched + dt_out

    avail = list_available_gpu_backends()
    use_jax_gpu = prefer_gpu and ("jax_gpu" in avail)

    if use_jax_gpu:
        batch = case_to_batch(best_case)
        batch.update(
            {
                "batch_size": B,
                "P_init": np.ascontiguousarray(P_init_b),
                "m_init": np.ascontiguousarray(m_init_b),
                "P_in_sched": np.ascontiguousarray(P_in_b),
                "m_in_sched": np.ascontiguousarray(m_in_b),
                "m_out_sched": np.ascontiguousarray(m_out_b),
                "T_in_sched": np.ascontiguousarray(T_in_b),
                "T_out_sched": np.ascontiguousarray(T_out_b),
            }
        )
        res = solve_batched(
            batch,
            backend="jax_gpu",
            integrator="rk4",
            dt=20.0,
            dtype="float32",
            use_gauge_state=True,
            warmup=True,
        )
        P_inlet_all = res["P"][:, :, 0] / 1e5 - 1.01325
        P_outlet_all = res["P"][:, :, -1] / 1e5 - 1.01325
        backend_used = "jax_gpu_xla_scan_f32_gauge"
        wall_s = float(res["solve_wall_s"])
    else:
        from .cpu_solvers import solve_numba_batch_prange

        batch = case_to_batch(best_case)
        batch.update(
            {
                "batch_size": B,
                "P_init": np.ascontiguousarray(P_init_b),
                "m_init": np.ascontiguousarray(m_init_b),
                "P_in_sched": np.ascontiguousarray(P_in_b),
                "m_in_sched": np.ascontiguousarray(m_in_b),
                "m_out_sched": np.ascontiguousarray(m_out_b),
                "T_in_sched": np.ascontiguousarray(T_in_b),
                "T_out_sched": np.ascontiguousarray(T_out_b),
            }
        )
        res = solve_numba_batch_prange(batch, dt=24.0)
        P_inlet_all = res["P"][:, :, 0] / 1e5 - 1.01325
        P_outlet_all = res["P"][:, :, -1] / 1e5 - 1.01325
        backend_used = "cpu_numba_prange_rk4_f64"
        wall_s = float(res["solve_wall_s"])

    def _quantiles(arr: np.ndarray, truth: np.ndarray) -> Dict[str, Any]:
        q025, q05, q50, q95, q975 = np.percentile(arr, [2.5, 5.0, 50.0, 95.0, 97.5], axis=0)
        cov95 = float(np.mean((truth >= q025) & (truth <= q975)) * 100.0)
        cov90 = float(np.mean((truth >= q05) & (truth <= q95)) * 100.0)
        return {
            "q025": q025,
            "q05": q05,
            "q50": q50,
            "q95": q95,
            "q975": q975,
            "mean_width_95_barg": round(float(np.mean(q975 - q025)), 4),
            "coverage_95_pct": round(cov95, 2),
            "coverage_90_pct": round(cov90, 2),
        }

    return {
        "n_samples": B,
        "backend": backend_used,
        "wall_s": round(wall_s, 3),
        "assumptions": {
            "flow_rel_std": flow_rel_std,
            "drift_std_kg_s": drift_std_kg_s,
            "p_init_std_barg": p_init_std_barg,
            "temp_std_K": temp_std_K,
        },
        "inlet": _quantiles(P_inlet_all, scada["P_in_barg"]),
        "outlet": _quantiles(P_outlet_all, scada["P_out_barg"]),
    }


# ---------------------------------------------------------------------------
# 6. Full End-to-End SCADA Accuracy Benchmark Orchestrator
# ---------------------------------------------------------------------------

def run_scada_accuracy_benchmark(
    *,
    kc_points: int = 11,
    eps_points: int = 13,
    mc_samples: int = 128,
    grid_nodes: Tuple[int, ...] = (20, 40, 80, 120),
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Execute the complete 5-study SCADA ground-truth accuracy benchmark against
    `data/scada_transient_317h.csv`:
      1. Solver-fidelity parity vs. SCADA (`SciPy DOP853`, `Numba RK45`, `Numba RK4`,
         and `JAX GPU f64 / f32_gauge` when on Colab GPU).
      2. 7-model progressive physics & calibration ablation (`M0..M6`).
      3. Full-PDE 2D `(kc, eps_drift)` calibration landscape + 3D parallel zoom.
      4. Operational regime stratification & spatial mesh (`N = 20..120`) sensitivity.
      5. Monte Carlo sensor uncertainty propagation (90%/95% bands & coverage).
    """
    scada = load_scada_ground_truth()
    env = get_compute_environment()
    avail = list_available_gpu_backends()
    t_total0 = time.perf_counter()

    # --- Phase 1: Steady-State Roughness Matching (`simulation_config.json`) ---
    print("[1/6] Phase-1 Steady-State Roughness Matching (`configs/simulation_config.json` `ss_matching_data`)...")
    ss_cal = match_steady_state_roughness(n_nodes=40)
    rm_ss = float(ss_cal["roughness_multiplier"])
    print(
        f"      -> Locked steady-state roughness = {ss_cal['optimal_roughness_mm']:.5f} mm "
        f"(roughness_multiplier = {rm_ss:.5f}, flow MAE = {ss_cal['mae_mf_kg_s']:.4f} kg/s in {ss_cal['wall_s']:.2f}s)"
    )

    # --- Phase 2: Transient PDE (kc, eps_drift) Calibration with Steady-State Roughness Locked ---
    print(f"[2/6] Phase-2 Full-PDE 2D ({kc_points}x{eps_points}) transient calibration (roughness locked at {rm_ss:.5f})...")
    kc_grid = np.linspace(0.80, 1.06, kc_points, dtype=np.float64)
    eps_grid = np.linspace(1.20, 2.15, eps_points, dtype=np.float64)
    landscape = run_2d_pde_calibration_landscape(
        scada,
        kc_grid=kc_grid,
        eps_grid=eps_grid,
        drift_policy="split",
        dynamic_temp=False,
        roughness_multiplier=rm_ss,
        run_fine_3d_zoom=True,
    )
    opt_p = landscape["optimal_params"]
    print(f"      -> Done in {landscape['sweep_wall_s'] + landscape['polish_wall_s']:.1f}s | Optimal: {opt_p}")

    # Quick polish for dynamic-T optimum (still with steady-state roughness locked!)
    landscape_dynT = run_2d_pde_calibration_landscape(
        scada,
        kc_grid=np.linspace(opt_p["kc_multiplier"] - 0.03, opt_p["kc_multiplier"] + 0.03, 5),
        eps_grid=np.linspace(opt_p["eps_drift_kg_s"] - 0.10, opt_p["eps_drift_kg_s"] + 0.10, 5),
        drift_policy="split",
        dynamic_temp=True,
        roughness_multiplier=rm_ss,
        run_fine_3d_zoom=False,
    )
    opt_dyn = landscape_dynT["optimal_params"]
    print("[3/6] Running 7-model progressive physics & calibration ablation (M0..M6)...")

    # --- Study 2: 7-Model Progressive Physics Ablation ---
    model_specs = [
        ("M0_Uncalibrated", dict(eps_drift=0.0, drift_policy="none", kc_multiplier=1.0, dynamic_temp=False, legacy_1h_lag=False)),
        ("M1_Shipped_Legacy_Config", dict(eps_drift=1.452701740762806, drift_policy="inlet", kc_multiplier=1.0, dynamic_temp=False, legacy_1h_lag=True)),
        ("M2_ZeroLag_Drift_Inlet", dict(eps_drift=1.452701740762806, drift_policy="inlet", kc_multiplier=1.0, dynamic_temp=False, legacy_1h_lag=False)),
        ("M3_Archived_GeoCal_Split", dict(eps_drift=1.452701740762806, drift_policy="split", kc_multiplier=0.9909462935, dynamic_temp=False, legacy_1h_lag=False)),
        ("M4_Dynamic_SCADA_Temp", dict(eps_drift=1.452701740762806, drift_policy="split", kc_multiplier=0.9909462935, dynamic_temp=True, legacy_1h_lag=False)),
        (
            "M5_PDE_Calibrated_ConstT",
            dict(
                eps_drift=opt_p["eps_drift_kg_s"],
                drift_policy="split",
                kc_multiplier=opt_p["kc_multiplier"],
                roughness_multiplier=opt_p["roughness_multiplier"],
                dynamic_temp=False,
                legacy_1h_lag=False,
            ),
        ),
        (
            "M6_PDE_Calibrated_DynamicT",
            dict(
                eps_drift=opt_dyn["eps_drift_kg_s"],
                drift_policy="split",
                kc_multiplier=opt_dyn["kc_multiplier"],
                roughness_multiplier=opt_dyn["roughness_multiplier"],
                dynamic_temp=True,
                legacy_1h_lag=False,
            ),
        ),
    ]

    ablation_rows: List[Dict[str, Any]] = []
    trajectories: Dict[str, Dict[str, np.ndarray]] = {}
    cases_map: Dict[str, BenchmarkCase] = {}

    for m_name, kw in model_specs:
        c_obj = build_scada_case(scada, name=m_name, **kw)
        cases_map[m_name] = c_obj
        res = solve_numba_rk4(c_obj, dt=14.0)
        # Align M1 (372 points, t=0..371h) cleanly to SCADA t=0..370h
        P_Pa = res["P"][: scada["n_rows"]]
        m_arr = res["m"][: scada["n_rows"]]
        P_barg = P_Pa / 1e5 - 1.01325
        p_inlet = P_barg[:, 0]
        p_outlet = P_barg[:, -1]
        dp_sim = p_inlet - p_outlet
        lp_t = compute_linepack_tonnes(
            P_Pa,
            c_obj.T_in_sched[: scada["n_rows"]],
            c_obj.T_out_sched[: scada["n_rows"]],
            c_obj,
        )

        mk = compute_series_metrics(p_inlet, scada["P_in_barg"])
        mh = compute_series_metrics(p_outlet, scada["P_out_barg"])
        md = compute_series_metrics(dp_sim, scada["dP_barg"])

        trajectories[m_name] = {
            "P_barg_2d": P_barg,
            "m_2d": m_arr,
            "P_inlet_barg": p_inlet,
            "P_outlet_barg": p_outlet,
            "dP_barg": dp_sim,
            "err_inlet_barg": p_inlet - scada["P_in_barg"],
            "err_outlet_barg": p_outlet - scada["P_out_barg"],
            "linepack_tonnes": lp_t,
        }
        ablation_rows.append(
            {
                "model": m_name,
                "eps_drift_kg_s": round(float(kw["eps_drift"]), 4),
                "drift_policy": kw["drift_policy"],
                "kc_multiplier": round(float(kw["kc_multiplier"]), 4),
                "roughness_mult": round(float(kw.get("roughness_multiplier", 1.0)), 4),
                "dynamic_temp": bool(kw["dynamic_temp"]),
                "legacy_1h_lag": bool(kw["legacy_1h_lag"]),
                "solve_ms": round(res["solve_wall_s"] * 1000.0, 2),
                "inlet_rmse_barg": mk["rmse"],
                "inlet_mae_barg": mk["mae"],
                "inlet_bias_barg": mk["bias"],
                "inlet_max_barg": mk["max_err"],
                "inlet_r2": mk["r2"],
                "inlet_kge": mk["kge"],
                "inlet_lag_h": mk["diff_lag_h"],
                "outlet_rmse_barg": mh["rmse"],
                "outlet_mae_barg": mh["mae"],
                "outlet_bias_barg": mh["bias"],
                "outlet_max_barg": mh["max_err"],
                "outlet_r2": mh["r2"],
                "outlet_kge": mh["kge"],
                "outlet_lag_h": mh["diff_lag_h"],
                "dp_rmse_barg": md["rmse"],
                "dp_bias_barg": md["bias"],
                "mean_station_rmse_barg": round(0.5 * (mk["rmse"] + mh["rmse"]), 4),
            }
        )

    # --- Study 1: Solver Fidelity Parity vs. SCADA (on M5_PDE_Calibrated_ConstT) ---
    print("[4/6] Verifying solver-fidelity parity vs. SCADA & DOP853 (rtol=1e-8)...")
    best_case = cases_map["M5_PDE_Calibrated_ConstT"]
    solver_parity_rows: List[Dict[str, Any]] = []

    ref_dop = solve_scipy(best_case, method="DOP853", rtol=1e-8, atol=1e-10, max_step=14.0, use_fast_rhs=True)
    nb_rk45 = solve_numba_rk45(best_case, rtol=1e-5, atol=1e-5, max_step=14.0)
    nb_rk4 = solve_numba_rk4(best_case, dt=14.0)

    parity_candidates: List[Tuple[str, Dict[str, Any]]] = [
        ("SciPy_DOP853_Reference (rtol=1e-8)", ref_dop),
        ("Numba_Fused_RK45 (rtol=1e-5)", nb_rk45),
        ("Numba_Fused_RK4 (dt=14s)", nb_rk4),
    ]
    if "jax_gpu" in avail:
        b1 = case_to_batch(best_case)
        for dtype_s, ug, lbl in [
            ("float64", False, "JAX_GPU_XLA_Scan_RK4_f64 (dt=14s)"),
            ("float32", True, "JAX_GPU_XLA_Scan_RK4_f32_gauge (dt=14s)"),
        ]:
            rj = solve_batched(b1, backend="jax_gpu", integrator="rk4", dt=14.0, dtype=dtype_s, use_gauge_state=ug, warmup=True)
            parity_candidates.append((lbl, {"P": rj["P"][0], "solve_wall_s": rj["solve_wall_s"]}))

    P_dop_barg = ref_dop["P"] / 1e5 - 1.01325
    for s_lbl, s_res in parity_candidates:
        Ps_b = s_res["P"] / 1e5 - 1.01325
        mk = compute_series_metrics(Ps_b[:, 0], scada["P_in_barg"])
        mh = compute_series_metrics(Ps_b[:, -1], scada["P_out_barg"])
        max_num_Pa = float(np.max(np.abs(Ps_b - P_dop_barg)) * 1e5)
        solver_parity_rows.append(
            {
                "solver": s_lbl,
                "solve_ms": round(s_res["solve_wall_s"] * 1000.0, 2),
                "inlet_rmse_barg": mk["rmse"],
                "outlet_rmse_barg": mh["rmse"],
                "inlet_r2": mk["r2"],
                "outlet_r2": mh["r2"],
                "max_num_diff_vs_dop853_Pa": round(max_num_Pa, 4),
                "max_num_diff_vs_dop853_barg": round(max_num_Pa / 1e5, 7),
            }
        )

    # --- Study 4: Regime Stratification & Spatial Mesh (`N = 20..120`) Convergence ---
    print("[5/6] Computing operational regime stratification & spatial mesh convergence...")
    regimes = classify_scada_regimes(scada)
    regime_rows: List[Dict[str, Any]] = []
    for m_key in ("M1_Shipped_Legacy_Config", "M3_Archived_GeoCal_Split", "M5_PDE_Calibrated_ConstT"):
        ek = trajectories[m_key]["err_inlet_barg"]
        eh = trajectories[m_key]["err_outlet_barg"]
        for reg in sorted(set(regimes)):
            mask = regimes == reg
            regime_rows.append(
                {
                    "model": m_key,
                    "regime": str(reg),
                    "n_hours": int(mask.sum()),
                    "inlet_rmse_barg": round(float(np.sqrt(np.mean(ek[mask] ** 2))), 4),
                    "inlet_bias_barg": round(float(np.mean(ek[mask])), 4),
                    "outlet_rmse_barg": round(float(np.sqrt(np.mean(eh[mask] ** 2))), 4),
                    "outlet_bias_barg": round(float(np.mean(eh[mask])), 4),
                }
            )

    grid_rows: List[Dict[str, Any]] = []
    for n_g in grid_nodes:
        cg = build_scada_case(
            scada,
            name=f"grid_N{n_g}",
            eps_drift=opt_p["eps_drift_kg_s"],
            drift_policy="split",
            kc_multiplier=opt_p["kc_multiplier"],
            roughness_multiplier=opt_p["roughness_multiplier"],
            dynamic_temp=False,
            legacy_1h_lag=False,
            n_nodes=int(n_g),
        )
        # Choose CFL-safe dt for finer N
        dt_g = 14.0 if n_g <= 40 else (7.0 if n_g <= 80 else 4.0)
        rg = solve_numba_rk4(cg, dt=dt_g)
        Pg = rg["P"] / 1e5 - 1.01325
        mk = compute_series_metrics(Pg[:, 0], scada["P_in_barg"])
        mh = compute_series_metrics(Pg[:, -1], scada["P_out_barg"])
        md = compute_series_metrics(Pg[:, 0] - Pg[:, -1], scada["dP_barg"])
        grid_rows.append(
            {
                "n_nodes": int(n_g),
                "dx_km": round(cg.dx / 1000.0, 2),
                "endpoint_vol_factor_N_over_Nm1": round(n_g / (n_g - 1), 5),
                "dt_rk4_s": dt_g,
                "solve_ms": round(rg["solve_wall_s"] * 1000.0, 2),
                "inlet_rmse_barg": mk["rmse"],
                "outlet_rmse_barg": mh["rmse"],
                "dp_rmse_barg": md["rmse"],
            }
        )

    # --- Study 5: Monte Carlo Sensor Uncertainty Envelope ---
    print(f"[6/6] Running B={mc_samples} Monte Carlo 371h sensor uncertainty ensemble...")
    mc_res = run_mc_uncertainty_envelope(
        scada, best_case, n_samples=mc_samples, prefer_gpu=True
    )

    total_wall_s = time.perf_counter() - t_total0
    results = {
        "total_wall_s": round(total_wall_s, 2),
        "compute_environment": env,
        "steady_state_calibration": ss_cal,
        "scada": scada,
        "regimes": regimes,
        "ablation_table": ablation_rows,
        "solver_parity_table": solver_parity_rows,
        "regime_table": regime_rows,
        "grid_sensitivity_table": grid_rows,
        "landscape": landscape,
        "optimal_const_T": opt_p,
        "optimal_dynamic_T": opt_dyn,
        "trajectories": trajectories,
        "cases": cases_map,
        "uncertainty": mc_res,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ablation_rows).to_csv(out_p / "scada_ablation_metrics.csv", index=False)
        pd.DataFrame(solver_parity_rows).to_csv(out_p / "scada_solver_parity.csv", index=False)
        pd.DataFrame(regime_rows).to_csv(out_p / "scada_regime_breakdown.csv", index=False)
        pd.DataFrame(grid_rows).to_csv(out_p / "scada_grid_sensitivity.csv", index=False)
        summary_json = {
            "total_wall_s": results["total_wall_s"],
            "compute_environment": env,
            "steady_state_calibration": ss_cal,
            "ablation_table": ablation_rows,
            "solver_parity_table": solver_parity_rows,
            "regime_table": regime_rows,
            "grid_sensitivity_table": grid_rows,
            "optimal_const_T": opt_p,
            "optimal_dynamic_T": opt_dyn,
            "landscape_meta": {
                "n_grid_evals": landscape["n_grid_evals"],
                "sweep_wall_s": landscape["sweep_wall_s"],
                "polish_wall_s": landscape["polish_wall_s"],
                "grid_best": landscape["grid_best"],
            },
            "uncertainty_summary": {
                "n_samples": mc_res["n_samples"],
                "backend": mc_res["backend"],
                "wall_s": mc_res["wall_s"],
                "assumptions": mc_res["assumptions"],
                "inlet_coverage_95_pct": mc_res["inlet"]["coverage_95_pct"],
                "inlet_mean_width_95_barg": mc_res["inlet"]["mean_width_95_barg"],
                "outlet_coverage_95_pct": mc_res["outlet"]["coverage_95_pct"],
                "outlet_mean_width_95_barg": mc_res["outlet"]["mean_width_95_barg"],
            },
        }
        with (out_p / "scada_accuracy_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary_json, fh, indent=2)

    return results

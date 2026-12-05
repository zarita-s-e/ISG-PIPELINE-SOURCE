#!/usr/bin/env python3
"""
Reproducible Verification & Validation (V&V) Benchmark Runner for the PipeTwin-450
Gas Pipeline Digital Twin (v4 Engine & Thermal Subsystem Specification).

Executes all five mandatory Section 5 benchmarks:
  1. Spatial Grid Convergence & Volume Audit (N in {20, 40, 80, 160, 320};
     legacy full-cell vs. corrected half-cell endpoints over 240 h).
  2. Explicit RK45 vs. Implicit Sparse BDF / Radau Wall-Clock Scaling
     (N in {40, 80, 160, 320}; 240 h; rtol=1e-5, atol=1e-5).
  3. PVT Table Resolution Sensitivity (50x50 vs. 100x100 vs. 200x200 against
     5,000 random CoolProp HEOS points in [35, 75] bar x [285, 330] K + 240 h
     end-to-end trajectory sensitivity + production .npz NaN audit).
  4. Field Calibration & Open-Loop 371-Hour SCADA Hindcast (`data/scada_transient_317h.csv`)
     across the 4-stage ablation ladder, spatial thermal closure comparison
     (`pchip_instant` vs. `pchip_damped_buried`), and rolling 168 h Causal
     Kalman vs. Oracle SCADA look-ahead windows (t_0 in [60 h, 202 h]).
  5. Two-Scale Thermal Generative & Probabilistic Fidelity (200-member 371 h
     ensemble + Days 10-15 out-of-sample Causal Kalman evaluation).

Outputs:
  - Structured V&V ledger: `benchmarks/engine_vv_report.json`
  - Diagnostic figures:    `benchmarks/figures/fig01..fig05*.png`

Usage (from repository root):
  MPLBACKEND=Agg ./venv/bin/python scripts/run_engine_benchmarks.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Ensure headless Matplotlib backend before importing pyplot
os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import CoolProp
from CoolProp import AbstractState, CoolProp as CP
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numba
import numpy as np
import pandas as pd
import scipy
from scipy import ndimage, signal
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import minimize_scalar

# Engine imports (all read-only consumers)
from engine.data_structures import (
    BoundaryConditions,
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
    SimulationConfig,
)
from engine.friction import create_friction_factor_function
from engine.properties import (
    bilinear_interp_2d_uniform,
    create_property_functions_from_npz,
    load_elevation_profile,
)
from engine.simulation import (
    build_staggered_jacobian_sparsity,
    compute_line_pack,
    run_pipeline_simulation,
)
from engine.steady_state import solve_steady_state
from engine.transient_kernels import (
    create_capacitance_function,
    create_rhs_function,
)


# ---------------------------------------------------------------------------
# Constants & Shared Configuration
# ---------------------------------------------------------------------------

GRAVITY: float = 9.80665
BARG_TO_PA_OFFSET: float = 1.01325e5
CELSIUS_TO_KELVIN: float = 273.15
OUTLET_TRIP_BARG: float = 40.0
OUTLET_TRIP_PA: float = (OUTLET_TRIP_BARG + 1.01325) * 1e5

DEFAULT_REPORT_PATH = REPO_ROOT / "benchmarks" / "engine_vv_report.json"
DEFAULT_FIGURES_DIR = REPO_ROOT / "benchmarks" / "figures"

# Colorblind-safe Okabe-Ito publication palette
PALETTE: Dict[str, str] = {
    "truth": "#111827",     # Deep charcoal
    "blue": "#0072B2",      # Royal blue
    "teal": "#009E73",      # Bluish green
    "vermilion": "#D55E00", # Vermilion / orange-red
    "amber": "#E69F00",     # Amber
    "purple": "#CC79A7",    # Reddish purple
    "sky": "#56B4E9",       # Sky blue
    "slate": "#64748b",     # Neutral slate
    "light_gray": "#e2e8f0",
    "band": "#93c5fd",
}


def apply_journal_style(font_scale: float = 1.0) -> None:
    """Configure clean IEEE/Elsevier publication Matplotlib styling."""
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "text.color": "#0f172a",
            "axes.labelcolor": "#0f172a",
            "axes.titlecolor": "#0f172a",
            "legend.labelcolor": "#0f172a",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stix",
            "font.size": 9.5 * font_scale,
            "axes.titlesize": 10.5 * font_scale,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5 * font_scale,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.65,
            "xtick.labelsize": 8.5 * font_scale,
            "ytick.labelsize": 8.5 * font_scale,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "legend.framealpha": 0.94,
            "legend.fontsize": 8.0 * font_scale,
            "lines.linewidth": 1.65,
            "lines.antialiased": True,
        }
    )


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.09, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        va="bottom",
        ha="left",
    )


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Path types to clean JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Shared Helpers: Config, SCADA Loader, Canonical 240h Scenario & Metrics
# ---------------------------------------------------------------------------

def load_base_assets() -> Dict[str, Any]:
    """Read-only loader for shipped PipeTwin-450 configuration and asset paths."""
    cfg_path = REPO_ROOT / "configs" / "simulation_config.json"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    elev_path = REPO_ROOT / "data" / Path(cfg["elevation_file"]).name
    pvt_path = REPO_ROOT / "lookup_tables" / Path(cfg["pvt_file"]).name
    elev_df = pd.read_csv(elev_path)
    length = float(elev_df["x"].max())
    z_change = float(elev_df["z"].iloc[-1] - elev_df["z"].iloc[0])

    ss_flow = 113.3
    if cfg.get("ss_matching_data") and len(cfg["ss_matching_data"]) > 0:
        ss_flow = float(cfg["ss_matching_data"][0][0])

    return {
        "cfg": cfg,
        "length": length,
        "diameter": float(cfg["diameter"]),
        "roughness": float(cfg["roughness"]),
        "elevation_change": z_change,
        "fluid_name": str(cfg["fluid_name"]),
        "p_inlet": float(cfg["p_inlet"]),
        "p_outlet": float(cfg["p_outlet"]),
        "T_inlet": float(cfg["T_inlet"]),
        "T_outlet": float(cfg["T_outlet"]),
        "mass_flow_nominal": ss_flow,
        "pvt_path": str(pvt_path),
        "elev_path": str(elev_path),
    }


def load_transient_scada(csv_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load `data/scada_transient_317h.csv` (371 hourly rows) supporting TIME_H or DATE."""
    path = csv_path or (REPO_ROOT / "data" / "scada_transient_317h.csv")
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

    p_in_barg = df["INLET P"].to_numpy(dtype=np.float64)
    p_out_barg = df["OUTLET P"].to_numpy(dtype=np.float64)
    t_in_c = df["INLET T"].to_numpy(dtype=np.float64)
    t_out_c = df["OUTLET T"].to_numpy(dtype=np.float64)

    return {
        "df": df,
        "path": str(path),
        "n_rows": int(len(df)),
        "dates": dates,
        "t_hours": t_hours,
        "t_sec": t_sec,
        "Q_in": df["INLET Q"].to_numpy(dtype=np.float64),
        "Q_out": df["OUTLET Q"].to_numpy(dtype=np.float64),
        "P_in_barg": p_in_barg,
        "P_out_barg": p_out_barg,
        "P_in_Pa": p_in_barg * 1e5 + BARG_TO_PA_OFFSET,
        "P_out_Pa": p_out_barg * 1e5 + BARG_TO_PA_OFFSET,
        "T_in_C": t_in_c,
        "T_out_C": t_out_c,
        "T_in_K": t_in_c + CELSIUS_TO_KELVIN,
        "T_out_K": t_out_c + CELSIUS_TO_KELVIN,
    }


def _quintic_step(t: float, t0: float, dur: float) -> float:
    """C^2-smooth quintic step from 0 to 1 over [t0, t0 + dur]."""
    if t <= t0:
        return 0.0
    if t >= t0 + dur:
        return 1.0
    s = (t - t0) / dur
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _quintic_step_integral(t: float, t0: float, dur: float) -> float:
    """Exact analytic integral int_0^t _quintic_step(tau, t0, dur) dtau."""
    if t <= t0:
        return 0.0
    if t >= t0 + dur:
        return 0.5 * dur + (t - (t0 + dur))
    u = (t - t0) / dur
    return dur * (u ** 4) * (2.5 - 3.0 * u + u * u)


def build_canonical_240h_boundary_conditions(
    m0: float,
    T_in0: float,
    T_out0: float,
) -> Tuple[BoundaryConditions, Dict[str, Any]]:
    """
    Construct the canonical 240 h C^2-smooth dynamic pack / draft / trip / recovery scenario
    operating cleanly inside the PipeTwin-450 pressure envelope (~34.3 - 74.3 bar):
      -   0..12 h : steady hold (m_in = m_out = m0)
      -  12..36 h : linepack build (m_in = 1.10 m0, m_out = 0.96 m0; 2 h C^2 ramp)
      -  36..60 h : high-pack plateau (m_in = m_out = 1.00 m0; 2 h C^2 ramp)
      -  60..132 h: severe supply shortfall / drafting past Outlet 40 barg trip
                    (m_in = 0.60 m0, m_out = 1.08 m0; 2 h C^2 ramp, t_crit ~ 120 h)
      - 132..240 h: post-trip supply recovery / repressurization
                    (m_in = 1.12 m0, m_out = 0.94 m0; 2 h C^2 ramp)

    Constant steady-state temperature `(T_in0, T_out0)` is used for Benchmarks 1-3
    so integral mass conservation closure is audited cleanly without unmodeled
    `dT/dt` thermal breathing terms.
    """
    dur = 7200.0  # 2-hour C^2-smooth compressor/valve transitions
    t_events_hr = (12.0, 36.0, 60.0, 132.0)
    t_events_s = tuple(h * 3600.0 for h in t_events_hr)
    d_in = (0.10, -0.10, -0.40, 0.52)
    d_out = (-0.04, 0.04, 0.08, -0.14)
    d_net = tuple(a - b for a, b in zip(d_in, d_out))

    t1, t2, t3, t4 = t_events_s
    di1, di2, di3, di4 = d_in
    do1, do2, do3, do4 = d_out

    def _m_in(t: float) -> float:
        tf = float(t)
        return m0 * (
            1.0
            + di1 * _quintic_step(tf, t1, dur)
            + di2 * _quintic_step(tf, t2, dur)
            + di3 * _quintic_step(tf, t3, dur)
            + di4 * _quintic_step(tf, t4, dur)
        )

    def _m_out(t: float) -> float:
        tf = float(t)
        return m0 * (
            1.0
            + do1 * _quintic_step(tf, t1, dur)
            + do2 * _quintic_step(tf, t2, dur)
            + do3 * _quintic_step(tf, t3, dur)
            + do4 * _quintic_step(tf, t4, dur)
        )

    def _exact_cum_net_mass(times_s: np.ndarray) -> np.ndarray:
        out = np.empty(len(times_s), dtype=np.float64)
        for idx, tv in enumerate(times_s):
            tf = float(tv)
            acc = 0.0
            for te, dn in zip(t_events_s, d_net):
                acc += dn * _quintic_step_integral(tf, te, dur)
            out[idx] = m0 * acc
        return out

    bc = BoundaryConditions(
        inlet_flow_func=_m_in,
        outlet_flow_func=_m_out,
        Tinlet_func=lambda t, _v=float(T_in0): _v,
        Toutlet_func=lambda t, _v=float(T_out0): _v,
    )
    meta = {
        "horizon_hr": 240.0,
        "m0_kg_s": float(m0),
        "T_in_K": float(T_in0),
        "T_out_K": float(T_out0),
        "outlet_trip_barg": OUTLET_TRIP_BARG,
        "ramp_type": "C2_quintic",
        "ramp_duration_hr": dur / 3600.0,
        "event_times_hr": list(t_events_hr),
        "delta_in_mult": list(d_in),
        "delta_out_mult": list(d_out),
        "_exact_cum_net_mass_fn": _exact_cum_net_mass,
    }
    return bc, meta


def compute_exact_cumulative_boundary_mass(
    times_s: np.ndarray,
    bc: BoundaryConditions,
    knots_s: Optional[np.ndarray] = None,
    exact_cum_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """
    Compute cumulative net boundary mass `int_0^t (m_in(tau) - m_out(tau)) dtau` [kg]
    evaluated at `times_s`, using closed-form analytic integration when provided or
    exact sub-knot trapezoidal quadrature for piecewise-linear SCADA schedules.
    """
    times_s = np.asarray(times_s, dtype=np.float64)
    if exact_cum_fn is not None:
        return np.asarray(exact_cum_fn(times_s), dtype=np.float64)

    if knots_s is not None:
        all_t = np.unique(
            np.concatenate(
                [times_s, knots_s[(knots_s >= times_s[0]) & (knots_s <= times_s[-1])]]
            )
        )
    else:
        all_t = times_s

    net = np.array(
        [float(bc.inlet_flow_func(t) - bc.outlet_flow_func(t)) for t in all_t],
        dtype=np.float64,
    )
    dt = np.diff(all_t)
    seg_mass = 0.5 * (net[:-1] + net[1:]) * dt
    cum_all = np.concatenate([[0.0], np.cumsum(seg_mass)])
    if all_t.size == times_s.size:
        return cum_all
    return np.interp(times_s, all_t, cum_all)


def compute_integral_mass_closure_error_pct(
    times_s: np.ndarray,
    line_pack_kg: np.ndarray,
    bc: BoundaryConditions,
    knots_s: Optional[np.ndarray] = None,
    exact_cum_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Tuple[float, np.ndarray]:
    """
    Compute max_t |Delta M(t) - int_0^t (m_in - m_out) dtau| / M(0) * 100 [%].
    """
    delta_m = np.asarray(line_pack_kg, dtype=np.float64) - float(line_pack_kg[0])
    cum_flow = compute_exact_cumulative_boundary_mass(
        times_s, bc, knots_s=knots_s, exact_cum_fn=exact_cum_fn
    )
    err_kg = delta_m - cum_flow
    m0 = max(float(line_pack_kg[0]), 1.0)
    max_pct = float(np.max(np.abs(err_kg)) / m0 * 100.0)
    return max_pct, err_kg


def find_first_downward_crossing_hr(
    times_s: np.ndarray,
    p_outlet_Pa: np.ndarray,
    threshold_Pa: float = OUTLET_TRIP_PA,
) -> Optional[float]:
    """Linearly interpolate the exact first downward crossing time [h] of threshold_Pa."""
    diff = np.asarray(p_outlet_Pa, dtype=np.float64) - float(threshold_Pa)
    for i in range(len(diff) - 1):
        if diff[i] >= 0.0 and diff[i + 1] < 0.0:
            frac = diff[i] / max(diff[i] - diff[i + 1], 1e-30)
            t_cross_s = times_s[i] + frac * (times_s[i + 1] - times_s[i])
            return float(t_cross_s / 3600.0)
    return None


def compute_pressure_metrics_bar(pred_barg: np.ndarray, truth_barg: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, P95 error, max error, bias (bar), and R^2."""
    p = np.asarray(pred_barg, dtype=np.float64)
    y = np.asarray(truth_barg, dtype=np.float64)
    err = p - y
    abs_err = np.abs(err)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "rmse_bar": float(np.sqrt(np.mean(err ** 2))),
        "mae_bar": float(np.mean(abs_err)),
        "p95_bar": float(np.percentile(abs_err, 95)),
        "max_bar": float(np.max(abs_err)),
        "bias_bar": float(np.mean(err)),
        "r2": float(r2),
    }


def _run_engine_sim(
    assets: Dict[str, Any],
    *,
    n_nodes: int,
    t_end_s: float,
    bc: BoundaryConditions,
    method: str = "BDF",
    rtol: float = 1e-5,
    atol: float = 1e-5,
    max_step: float = 600.0,
    endpoint_half_volume: bool = True,
    thermal_mode: str = "pchip_instant",
    kc_multiplier: float = 1.0,
    roughness_multiplier: float = 1.0,
    drift_info: Optional[Dict[str, Any]] = None,
    p_inlet: Optional[float] = None,
    p_outlet: Optional[float] = None,
    T_inlet: Optional[float] = None,
    T_outlet: Optional[float] = None,
    mass_flow: Optional[float] = None,
    fixed_mass_flow: bool = True,
    pvt_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], float]:
    """
    Invoke `engine.simulation.run_pipeline_simulation` silently with all v4 options
    and return `(result_dict, total_wall_s)`.
    """
    pipe = PipelineConfig(
        length=assets["length"],
        diameter=assets["diameter"],
        roughness=assets["roughness"],
        elevation_change=assets["elevation_change"],
        n_nodes=int(n_nodes),
    )
    fluid = FluidConfig(name=assets["fluid_name"])
    op = OperatingConditions(
        mass_flow=float(mass_flow if mass_flow is not None else assets["mass_flow_nominal"]),
        p_inlet=float(p_inlet if p_inlet is not None else assets["p_inlet"]),
        p_outlet=float(p_outlet if p_outlet is not None else assets["p_outlet"]),
        T_inlet=float(T_inlet if T_inlet is not None else assets["T_inlet"]),
        T_outlet=float(T_outlet if T_outlet is not None else assets["T_outlet"]),
        outlet_trip_pressure=OUTLET_TRIP_PA,
    )
    sim_cfg = SimulationConfig(
        t_end=float(t_end_s),
        rtol=float(rtol),
        atol=float(atol),
        max_step=float(max_step),
        method=str(method),
        thermal_mode=str(thermal_mode),
        endpoint_half_volume=bool(endpoint_half_volume),
        n_nodes=int(n_nodes),
    )
    files = DataFilesConfig(
        pvt_lookup_file=str(pvt_path or assets["pvt_path"]),
        elevation_file=str(assets["elev_path"]),
    )

    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_pipeline_simulation(
            pipeline_config=pipe,
            fluid_config=fluid,
            operating_cond=op,
            sim_config=sim_cfg,
            data_files_config=files,
            boundary_conditions_override=bc,
            kc_multiplier=float(kc_multiplier),
            roughness_multiplier=float(roughness_multiplier),
            drift_info=drift_info,
            verbose=False,
            fixed_mass_flow=bool(fixed_mass_flow),
            endpoint_half_volume=bool(endpoint_half_volume),
        )
    wall_s = time.perf_counter() - t0
    return res, wall_s


def warmup_engine_jit(assets: Dict[str, Any]) -> None:
    """Warm up Numba JIT kernels before wall-clock timing measurements."""
    bc, _ = build_canonical_240h_boundary_conditions(
        assets["mass_flow_nominal"], assets["T_inlet"], assets["T_outlet"]
    )
    for m in ("RK45", "BDF"):
        _run_engine_sim(
            assets,
            n_nodes=12,
            t_end_s=3600.0,
            bc=bc,
            method=m,
            rtol=1e-4,
            atol=1e-4,
            max_step=600.0,
            endpoint_half_volume=True,
        )


# ---------------------------------------------------------------------------
# Benchmark 1: Spatial Grid Convergence & Volume Audit
# ---------------------------------------------------------------------------

def run_benchmark_1_grid_convergence(
    assets: Dict[str, Any],
    node_counts: Sequence[int] = (20, 40, 80, 160, 320),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Benchmark 1: Canonical 240 h pack/draft/trip scenario across N in {20..320}
    comparing legacy full-cell endpoints vs. corrected half-cell endpoints.
    """
    print("\n[Benchmark 1] Spatial Grid Convergence & Volume Audit (240 h, N={})...".format(list(node_counts)))
    bc, scen_meta = build_canonical_240h_boundary_conditions(
        assets["mass_flow_nominal"], assets["T_inlet"], assets["T_outlet"]
    )
    exact_cum_fn = scen_meta.pop("_exact_cum_net_mass_fn")
    t_end_s = 240.0 * 3600.0
    t_common_s = np.linspace(0.0, t_end_s, 481, dtype=np.float64)  # 30-min grid for RMSE

    area = math.pi * (assets["diameter"] ** 2) / 4.0
    v_exact = area * assets["length"]

    raw_runs: Dict[str, Dict[int, Dict[str, Any]]] = {"half_cell": {}, "legacy_full_cell": {}}
    plot_cache: Dict[str, Any] = {"t_common_hr": t_common_s / 3600.0, "trajectories": {"half_cell": {}, "legacy_full_cell": {}}}

    for mode_key, use_half in (("half_cell", True), ("legacy_full_cell", False)):
        for n in node_counts:
            res, wall_s = _run_engine_sim(
                assets,
                n_nodes=n,
                t_end_s=t_end_s,
                bc=bc,
                method="Radau",
                rtol=1e-6,
                atol=1e-6,
                max_step=np.inf,
                endpoint_half_volume=use_half,
                fixed_mass_flow=True,
            )
            times = np.asarray(res["times"], dtype=np.float64)
            p_outlet_Pa = np.asarray(res["pressures"][-1, :], dtype=np.float64)
            pack_kg = np.asarray(res["line_pack"], dtype=np.float64)

            p_outlet_common_barg = (np.interp(t_common_s, times, p_outlet_Pa) - BARG_TO_PA_OFFSET) / 1e5
            t_crit_hr = find_first_downward_crossing_hr(times, p_outlet_Pa, OUTLET_TRIP_PA)
            closure_pct, _ = compute_integral_mass_closure_error_pct(
                times, pack_kg, bc, exact_cum_fn=exact_cum_fn
            )

            dx = assets["length"] / (n - 1)
            v_disc = area * dx * ((n - 1) if use_half else n)
            v_rel_err = abs(v_disc - v_exact) / v_exact

            raw_runs[mode_key][int(n)] = {
                "n_nodes": int(n),
                "dx_m": float(dx),
                "discrete_volume_m3": float(v_disc),
                "volume_rel_err": float(v_rel_err),
                "volume_err_pct": float((v_disc - v_exact) / v_exact * 100.0),
                "M0_tonnes": float(pack_kg[0] / 1000.0),
                "p_outlet_common_barg": p_outlet_common_barg,
                "p_outlet_terminal_barg": float(p_outlet_common_barg[-1]),
                "t_crit_hr": t_crit_hr,
                "integral_mass_closure_error_pct": float(closure_pct),
                "solve_wall_s": float(res["execution_time"]),
                "total_wall_s": float(wall_s),
            }
            plot_cache["trajectories"][mode_key][int(n)] = p_outlet_common_barg
            print(
                f"  {mode_key:16s} N={n:3d} | M(0)={pack_kg[0]/1000:8.2f} t | "
                f"t_crit={t_crit_hr if t_crit_hr else -1:6.2f} h | "
                f"closure={closure_pct:.5f}% | wall={res['execution_time']:.2f}s"
            )

    ref_n = int(max(node_counts))
    ref = raw_runs["half_cell"][ref_n]
    ref_p = ref["p_outlet_common_barg"]
    ref_m0 = ref["M0_tonnes"]
    ref_tcrit = ref["t_crit_hr"]

    out_rows: Dict[str, List[Dict[str, Any]]] = {"half_cell": [], "legacy_full_cell": []}
    for mode_key in ("half_cell", "legacy_full_cell"):
        for n in node_counts:
            r = raw_runs[mode_key][int(n)]
            diff_p = r["p_outlet_common_barg"] - ref_p
            p_rmse = float(np.sqrt(np.mean(diff_p ** 2)))
            p_term = float(r["p_outlet_terminal_barg"] - ref["p_outlet_terminal_barg"])
            m0_rel_pct = float(abs(r["M0_tonnes"] - ref_m0) / ref_m0 * 100.0)
            tcrit_shift_min = (
                float((r["t_crit_hr"] - ref_tcrit) * 60.0)
                if (r["t_crit_hr"] is not None and ref_tcrit is not None)
                else None
            )
            row = {
                "n_nodes": r["n_nodes"],
                "dx_m": r["dx_m"],
                "discrete_volume_m3": r["discrete_volume_m3"],
                "volume_rel_err": r["volume_rel_err"],
                "volume_err_pct": r["volume_err_pct"],
                "M0_tonnes": r["M0_tonnes"],
                "M0_rel_diff_vs_N320_pct": m0_rel_pct,
                "P_outlet_rmse_vs_N320_bar": p_rmse,
                "P_outlet_terminal_diff_vs_N320_bar": p_term,
                "t_crit_hr": r["t_crit_hr"],
                "t_crit_shift_min": tcrit_shift_min,
                "integral_mass_closure_error_pct": r["integral_mass_closure_error_pct"],
                "solve_wall_s": r["solve_wall_s"],
            }
            out_rows[mode_key].append(row)

    n40_half = next(r for r in out_rows["half_cell"] if r["n_nodes"] == 40)
    n40_legacy = next(r for r in out_rows["legacy_full_cell"] if r["n_nodes"] == 40)
    vol_exact_ok = all(r["volume_rel_err"] < 1e-12 for r in out_rows["half_cell"])
    rmse_ok = n40_half["P_outlet_rmse_vs_N320_bar"] < 0.12
    m0_ok = n40_half["M0_rel_diff_vs_N320_pct"] < 0.10
    gate_pass = bool(vol_exact_ok and rmse_ok and m0_ok)

    print(
        f"  -> Gate N=40 Half-Cell: P_Outlet RMSE={n40_half['P_outlet_rmse_vs_N320_bar']:.4f} bar (<0.12: {rmse_ok}) | "
        f"M(0) diff={n40_half['M0_rel_diff_vs_N320_pct']:.4f}% (<0.10%: {m0_ok}) | "
        f"vs Legacy N=40 RMSE={n40_legacy['P_outlet_rmse_vs_N320_bar']:.4f} bar, M(0) diff={n40_legacy['M0_rel_diff_vs_N320_pct']:.3f}%"
    )

    report = {
        "scenario": scen_meta,
        "reference_n_nodes": ref_n,
        "exact_geometric_volume_m3": float(v_exact),
        "half_cell": out_rows["half_cell"],
        "legacy_full_cell": out_rows["legacy_full_cell"],
        "gates": {
            "n40_half_cell_p_outlet_rmse_bar": n40_half["P_outlet_rmse_vs_N320_bar"],
            "n40_half_cell_p_outlet_rmse_lt_0_12_bar": rmse_ok,
            "n40_half_cell_m0_rel_diff_pct": n40_half["M0_rel_diff_vs_N320_pct"],
            "n40_half_cell_m0_rel_diff_lt_0_10_pct": m0_ok,
            "half_cell_volume_exact_lt_1e_12": vol_exact_ok,
            "passed": gate_pass,
        },
    }
    return report, plot_cache


def plot_benchmark_1(report: Dict[str, Any], plot_cache: Dict[str, Any], out_dir: Path) -> Path:
    apply_journal_style()
    df_h = pd.DataFrame(report["half_cell"])
    df_l = pd.DataFrame(report["legacy_full_cell"])
    t_hr = plot_cache["t_common_hr"]
    traj_h = plot_cache["trajectories"]["half_cell"]
    traj_l = plot_cache["trajectories"]["legacy_full_cell"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), gridspec_kw={"hspace": 0.30, "wspace": 0.25})

    # (a) Initial linepack M(0) and discrete volume error vs N
    ax = axes[0, 0]
    _panel_tag(ax, "a")
    ax.plot(df_l["n_nodes"], df_l["M0_tonnes"], "o--", color=PALETTE["vermilion"], lw=1.9, label="Legacy Full-Cell Endpoints")
    ax.plot(df_h["n_nodes"], df_h["M0_tonnes"], "s-", color=PALETTE["blue"], lw=2.1, label="Corrected Half-Cell Endpoints")
    ax.axhline(df_h["M0_tonnes"].iloc[-1], color=PALETTE["slate"], ls=":", lw=1.0, label=f"N=320 Ref ({df_h['M0_tonnes'].iloc[-1]:.1f} t)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(df_h["n_nodes"])
    ax.set_xticklabels([str(int(n)) for n in df_h["n_nodes"]])
    ax.set_xlabel("Spatial Pressure Nodes $N$")
    ax.set_ylabel("Initial Linepack $M(0)$ [tonnes]")
    ax.set_title("Baseline Inventory & Endpoint Volume Elimination")
    ax.legend(loc="upper right", fontsize=8.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(df_l["n_nodes"], df_l["volume_err_pct"], "^:", color=PALETTE["amber"], lw=1.4, label="Legacy Vol. Error [%]")
    ax2.set_ylabel("Legacy Discrete Volume Excess [%]", color=PALETTE["amber"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["amber"])
    ax2.grid(False)

    # (b) 240 h dynamic pack/draft/trip Outlet trajectory
    ax = axes[0, 1]
    _panel_tag(ax, "b")
    ax.plot(t_hr, traj_h[320], color=PALETTE["truth"], lw=2.0, label="Half-Cell N=320 (Reference)")
    ax.plot(t_hr, traj_h[40], color=PALETTE["blue"], ls="--", lw=1.7, label="Half-Cell N=40")
    ax.plot(t_hr, traj_l[40], color=PALETTE["vermilion"], ls=":", lw=1.7, label="Legacy Full-Cell N=40")
    ax.plot(t_hr, traj_l[20], color=PALETTE["amber"], ls="-.", lw=1.3, alpha=0.85, label="Legacy Full-Cell N=20")
    ax.axhline(OUTLET_TRIP_BARG, color="#dc2626", ls="--", lw=1.2, label=f"Outlet Trip Setpoint ({OUTLET_TRIP_BARG:.0f} barg)")
    ax.set_xlabel("Elapsed Time [h]")
    ax.set_ylabel("Outlet Pressure $P_{\\mathrm{Outlet}}$ [barg]")
    ax.set_title("Canonical 240 h Pack / Draft / Trip Trajectory")
    ax.legend(loc="lower left", fontsize=7.6)

    # (c) Log-log spatial convergence of P_Outlet RMSE vs N=320
    ax = axes[1, 0]
    _panel_tag(ax, "c")
    sub_h = df_h[df_h["n_nodes"] < 320]
    sub_l = df_l[df_l["n_nodes"] < 320]
    ax.loglog(sub_l["n_nodes"], np.maximum(sub_l["P_outlet_rmse_vs_N320_bar"], 1e-6), "o--", color=PALETTE["vermilion"], lw=1.9, label="Legacy Full-Cell")
    ax.loglog(sub_h["n_nodes"], np.maximum(sub_h["P_outlet_rmse_vs_N320_bar"], 1e-6), "s-", color=PALETTE["blue"], lw=2.1, label="Corrected Half-Cell")
    ax.axhline(0.12, color=PALETTE["teal"], ls="--", lw=1.3, label="N=40 Target Gate (0.12 bar)")
    ax.axvline(40, color=PALETTE["slate"], ls=":", lw=1.0)
    ax.set_xticks(sub_h["n_nodes"])
    ax.set_xticklabels([str(int(n)) for n in sub_h["n_nodes"]])
    ax.set_xlabel("Spatial Pressure Nodes $N$")
    ax.set_ylabel("$P_{\\mathrm{Outlet}}$ RMSE vs. $N=320$ Reference [bar]")
    ax.set_title("Spatial Grid Convergence ($P_{\\mathrm{Outlet}}$ RMSE)")
    ax.legend(loc="upper right", fontsize=8.0)

    # (d) Outlet trip-time shift and mass closure error
    ax = axes[1, 1]
    _panel_tag(ax, "d")
    x = np.arange(len(sub_h))
    w = 0.36
    shift_l = [abs(v) if v is not None else 0.0 for v in sub_l["t_crit_shift_min"]]
    shift_h = [abs(v) if v is not None else 0.0 for v in sub_h["t_crit_shift_min"]]
    ax.bar(x - w / 2, shift_l, width=w, color=PALETTE["vermilion"], alpha=0.88, label="Legacy Full-Cell $|\\Delta t_{\\mathrm{crit}}|$ [min]")
    ax.bar(x + w / 2, shift_h, width=w, color=PALETTE["blue"], alpha=0.92, label="Half-Cell $|\\Delta t_{\\mathrm{crit}}|$ [min]")
    for xi, sl, sh in zip(x, shift_l, shift_h):
        ax.text(xi - w / 2, sl + max(shift_l) * 0.02, f"{sl:.1f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(xi + w / 2, sh + max(shift_l) * 0.02, f"{sh:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={int(n)}" for n in sub_h["n_nodes"]])
    ax.set_ylabel("Outlet Trip-Time Shift $|\\Delta t_{\\mathrm{crit}}|$ [min]")
    ax.set_title("Trip-Time Accuracy & Integral Mass Closure")
    ax.legend(loc="upper right", fontsize=7.8)

    out_path = out_dir / "fig01_grid_convergence_volume_audit.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Benchmark 2: Explicit RK45 vs. Implicit Sparse BDF / Radau Scaling
# ---------------------------------------------------------------------------

def _estimate_loglog_crossover(
    ns: Sequence[int],
    t_explicit: Sequence[float],
    t_implicit: Sequence[float],
) -> Optional[float]:
    """Interpolate exact crossover node count N* in log-log space where t_implicit == t_explicit."""
    arr_n = np.asarray(ns, dtype=np.float64)
    diff = np.log(np.asarray(t_implicit, dtype=np.float64)) - np.log(np.asarray(t_explicit, dtype=np.float64))
    for i in range(len(arr_n) - 1):
        if diff[i] >= 0.0 and diff[i + 1] <= 0.0:
            frac = diff[i] / max(diff[i] - diff[i + 1], 1e-30)
            log_n = math.log(arr_n[i]) + frac * (math.log(arr_n[i + 1]) - math.log(arr_n[i]))
            return float(math.exp(log_n))
    if np.all(diff < 0.0):
        # Implicit already faster at smallest N tested
        return float(arr_n[0])
    return None


def run_benchmark_2_solver_scaling(
    assets: Dict[str, Any],
    node_counts: Sequence[int] = (40, 80, 160, 320),
    rtol: float = 1e-5,
    atol: float = 1e-5,
    max_step: float = np.inf,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Benchmark 2: Wall-clock scaling of explicit RK45 vs. sparse-Jacobian BDF & Radau
    across N in {40, 80, 160, 320} over 240 h (rtol=1e-5, atol=1e-5).
    """
    print("\n[Benchmark 2] Explicit RK45 vs. Implicit Sparse BDF / Radau Scaling (240 h, N={})...".format(list(node_counts)))
    bc, scen_meta = build_canonical_240h_boundary_conditions(
        assets["mass_flow_nominal"], assets["T_inlet"], assets["T_outlet"]
    )
    exact_cum_fn = scen_meta.pop("_exact_cum_net_mass_fn")
    t_end_s = 240.0 * 3600.0
    t_common_s = np.linspace(0.0, t_end_s, 241, dtype=np.float64)

    methods = ("RK45", "BDF", "Radau")
    runs: List[Dict[str, Any]] = []
    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    p_grids: Dict[Tuple[str, int], np.ndarray] = {}

    for n in node_counts:
        for method in methods:
            res, wall_s = _run_engine_sim(
                assets,
                n_nodes=int(n),
                t_end_s=t_end_s,
                bc=bc,
                method=method,
                rtol=rtol,
                atol=atol,
                max_step=max_step,
                endpoint_half_volume=True,
                fixed_mass_flow=True,
            )
            times = np.asarray(res["times"], dtype=np.float64)
            pressures = np.asarray(res["pressures"], dtype=np.float64)
            pack_kg = np.asarray(res["line_pack"], dtype=np.float64)
            closure_pct, _ = compute_integral_mass_closure_error_pct(
                times, pack_kg, bc, exact_cum_fn=exact_cum_fn
            )
            sinfo = res.get("solver_info", {})

            # Interpolate all N nodes onto hourly grid: use C^2 CubicSpline for sparse implicit
            # trajectories (<= 10,000 steps) to eliminate chord sag, and zero-overhead linear
            # np.interp for dense explicit RK45 trajectories (dt ~ 4-44 s, avoiding >2 GB spline RAM).
            p_interp = np.empty((int(n), t_common_s.size), dtype=np.float64)
            if 4 <= times.size <= 10000:
                cs_p = CubicSpline(times, pressures, axis=1, bc_type="not-a-knot")
                p_interp[:, :] = cs_p(t_common_s)
            else:
                for i in range(int(n)):
                    p_interp[i, :] = np.interp(t_common_s, times, pressures[i, :])
            p_grids[(method, int(n))] = p_interp

            # Use monotonic perf_counter-bounded solve time so wall-clock NTP/suspend jumps in time.time() cannot corrupt timings
            exec_s = float(min(res["execution_time"], wall_s)) if res["execution_time"] > 0.0 else float(wall_s)
            rec = {
                "method": method,
                "n_nodes": int(n),
                "execution_time_s": exec_s,
                "total_wall_s": float(wall_s),
                "nfev": int(sinfo.get("nfev", -1)),
                "njev": int(sinfo.get("njev", 0)),
                "nlu": int(sinfo.get("nlu", 0)),
                "n_steps": int(res["n_steps"]),
                "max_conservation_error_pct": float(closure_pct),
                "max_abs_conservation_kg_s": float(res["conservation"]["max_abs_error"]),
            }
            del res, times, pressures, pack_kg
            by_key[(method, int(n))] = rec
            runs.append(rec)
            print(
                f"  N={n:3d} {method:5s} | solve={rec['execution_time_s']:7.3f}s | "
                f"nfev={rec['nfev']:7d} | steps={rec['n_steps']:6d} | closure={closure_pct:.5f}%"
            )

    # Compute speedups vs RK45 and pressure discrepancies
    for n in node_counts:
        t_rk = by_key[("RK45", int(n))]["execution_time_s"]
        p_rk = p_grids[("RK45", int(n))]
        p_bdf = p_grids[("BDF", int(n))]
        for method in methods:
            rec = by_key[(method, int(n))]
            rec["speedup_vs_rk45"] = float(t_rk / max(rec["execution_time_s"], 1e-9))
            rec["max_pressure_discrepancy_vs_rk45_Pa"] = float(np.max(np.abs(p_grids[(method, int(n))] - p_rk)))
            rec["max_pressure_discrepancy_vs_bdf_Pa"] = float(np.max(np.abs(p_grids[(method, int(n))] - p_bdf)))

    t_rk_list = [by_key[("RK45", int(n))]["execution_time_s"] for n in node_counts]
    t_bdf_list = [by_key[("BDF", int(n))]["execution_time_s"] for n in node_counts]
    t_rad_list = [by_key[("Radau", int(n))]["execution_time_s"] for n in node_counts]

    # If BDF already beats RK45 at N=40, probe smaller N in {8, 12, 20} to pinpoint exact crossover N*
    probe_ns = list(node_counts)
    probe_rk = list(t_rk_list)
    probe_bdf = list(t_bdf_list)
    probe_rad = list(t_rad_list)
    low_n_probes: List[Dict[str, Any]] = []
    if t_bdf_list[0] < t_rk_list[0]:
        for n_low in (3, 5, 8, 12, 20):
            times_low = {}
            for m in ("RK45", "BDF", "Radau"):
                res_l, wall_l = _run_engine_sim(
                    assets, n_nodes=n_low, t_end_s=t_end_s, bc=bc,
                    method=m, rtol=rtol, atol=atol, max_step=max_step,
                    endpoint_half_volume=True, fixed_mass_flow=True,
                )
                times_low[m] = float(min(res_l["execution_time"], wall_l))
            low_n_probes.append({"n_nodes": n_low, **times_low})
            probe_ns.insert(0, n_low)
            probe_rk.insert(0, times_low["RK45"])
            probe_bdf.insert(0, times_low["BDF"])
            probe_rad.insert(0, times_low["Radau"])
        order = np.argsort(probe_ns)
        probe_ns = [probe_ns[i] for i in order]
        probe_rk = [probe_rk[i] for i in order]
        probe_bdf = [probe_bdf[i] for i in order]
        probe_rad = [probe_rad[i] for i in order]

    n_star_bdf = _estimate_loglog_crossover(probe_ns, probe_rk, probe_bdf)
    n_star_radau = _estimate_loglog_crossover(probe_ns, probe_rk, probe_rad)

    n40_times = {m: by_key[(m, 40)]["execution_time_s"] for m in methods}
    n40_fastest_method = min(n40_times, key=n40_times.get)
    n40_fastest_time_s = n40_times[n40_fastest_method]
    n40_under_3s = n40_fastest_time_s < 3.0
    crossover_ok = n_star_bdf is not None and (by_key[("BDF", max(node_counts))]["speedup_vs_rk45"] > 1.0)
    gate_pass = bool(n40_under_3s and crossover_ok)

    print(
        f"  -> Gate: N* (BDF beats RK45) = {n_star_bdf:.1f} | "
        f"N=40 fastest = {n40_fastest_method} ({n40_fastest_time_s:.3f}s < 3.0s: {n40_under_3s}) | "
        f"N=320 BDF speedup = {by_key[('BDF', 320)]['speedup_vs_rk45']:.1f}x"
    )

    report = {
        "horizon_hr": 240.0,
        "rtol": rtol,
        "atol": atol,
        "max_step_s": max_step,
        "node_counts": [int(n) for n in node_counts],
        "runs": runs,
        "low_n_crossover_probes": low_n_probes,
        "crossover_n_star_bdf_vs_rk45": n_star_bdf,
        "crossover_n_star_radau_vs_rk45": n_star_radau,
        "n40_times_s": n40_times,
        "n40_fastest_method": n40_fastest_method,
        "n40_fastest_time_s": n40_fastest_time_s,
        "gates": {
            "crossover_n_star_established": crossover_ok,
            "n40_240h_under_3_0_s": n40_under_3s,
            "passed": gate_pass,
        },
    }
    return report, {"probe_ns": probe_ns, "probe_rk": probe_rk, "probe_bdf": probe_bdf, "probe_rad": probe_rad}


def plot_benchmark_2(report: Dict[str, Any], plot_cache: Dict[str, Any], out_dir: Path) -> Path:
    import matplotlib.ticker as mticker

    apply_journal_style()
    df = pd.DataFrame(report["runs"])
    ns = report["node_counts"]
    low_probes = report.get("low_n_crossover_probes", [])

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.1), gridspec_kw={"wspace": 0.30})

    colors = {"RK45": PALETTE["vermilion"], "BDF": PALETTE["blue"], "Radau": PALETTE["teal"]}
    markers = {"RK45": "o", "BDF": "s", "Radau": "^"}

    # (a) Wall-clock time vs N (including low-N crossover probes)
    ax = axes[0]
    _panel_tag(ax, "a", x=-0.10, y=1.06)
    for m in ("RK45", "BDF", "Radau"):
        sub = df[df["method"] == m].sort_values("n_nodes")
        if low_probes:
            p_ns = [p["n_nodes"] for p in low_probes] + list(sub["n_nodes"])
            p_ts = [p[m] for p in low_probes] + list(sub["execution_time_s"])
            order = np.argsort(p_ns)
            ax.loglog(
                [p_ns[i] for i in order], [p_ts[i] for i in order],
                ls=":", color=colors[m], lw=1.2, alpha=0.60,
            )
        ax.loglog(sub["n_nodes"], sub["execution_time_s"], marker=markers[m], color=colors[m], lw=2.0, label=f"{m}")
    ax.axhline(3.0, color=PALETTE["slate"], ls="--", lw=1.2, label="N=40 Gate (3.0 s)")
    n_star = report.get("crossover_n_star_bdf_vs_rk45")
    if n_star is not None:
        ax.axvline(n_star, color=PALETTE["amber"], ls=":", lw=1.3, label=f"$N^* \\leq {n_star:.0f}$")
    tick_ns = ([3, 10, 20] if low_probes else []) + list(ns)
    ax.set_xticks(tick_ns)
    ax.set_xticklabels([str(n) for n in tick_ns])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Spatial Pressure Nodes $N$")
    ax.set_ylabel("240 h Solve Wall-Clock Time [s]")
    ax.set_title("Wall-Clock Scaling: Explicit vs. Sparse Implicit", pad=12)
    ax.legend(loc="upper left", fontsize=7.6)

    # (b) RHS evaluation count vs N
    ax = axes[1]
    _panel_tag(ax, "b", x=-0.10, y=1.06)
    for m in ("RK45", "BDF", "Radau"):
        sub = df[df["method"] == m].sort_values("n_nodes")
        ax.loglog(sub["n_nodes"], np.maximum(sub["nfev"], 1), marker=markers[m], color=colors[m], lw=2.0, label=f"{m} RHS evals")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Spatial Pressure Nodes $N$")
    ax.set_ylabel("RHS Evaluations (`nfev`)")
    ax.set_title("Acoustic CFL Stiffness vs. Sparse Implicit Steps", pad=12)
    ax.legend(loc="center left", fontsize=7.8)

    # (c) Sparse implicit speedup factor vs RK45
    ax = axes[2]
    _panel_tag(ax, "c", x=-0.10, y=1.06)
    x = np.arange(len(ns))
    w = 0.36
    bdf_sub = df[df["method"] == "BDF"].sort_values("n_nodes")
    rad_sub = df[df["method"] == "Radau"].sort_values("n_nodes")
    ax.bar(x - w / 2, bdf_sub["speedup_vs_rk45"], width=w, color=PALETTE["blue"], label="BDF Speedup vs. RK45 ($\\times$)")
    ax.bar(x + w / 2, rad_sub["speedup_vs_rk45"], width=w, color=PALETTE["teal"], label="Radau Speedup vs. RK45 ($\\times$)")
    top_y = float(max(bdf_sub["speedup_vs_rk45"].max(), rad_sub["speedup_vs_rk45"].max()))
    for xi, sb, sr in zip(x, bdf_sub["speedup_vs_rk45"], rad_sub["speedup_vs_rk45"]):
        ax.text(xi - w / 2, sb + top_y * 0.015, f"{sb:.1f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(xi + w / 2, sr + top_y * 0.015, f"{sr:.1f}x", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.0, top_y * 1.15)
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel("Wall-Clock Speedup vs. RK45 [$\\times$]")
    ax.set_title("Sparse Implicit Speedup Factor", pad=12)
    ax.legend(loc="upper left", fontsize=7.8)

    out_path = out_dir / "fig02_solver_scaling_rk45_vs_implicit.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Benchmark 3: PVT Table Resolution Sensitivity (50x50 vs 100x100 vs 200x200)
# ---------------------------------------------------------------------------

def _heos_worker_points(args: Tuple[np.ndarray, np.ndarray, List[str], List[float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel worker evaluating exact CoolProp HEOS properties for a chunk of (P, T) points."""
    P_chunk, T_chunk, names, fracs = args
    st = AbstractState("HEOS", "&".join(names))
    st.set_mole_fractions(fracs)
    st.specify_phase(CP.iphase_gas)
    R_u = CP.PropsSI("GAS_CONSTANT", "Methane")
    R_spec = R_u / st.molar_mass()

    n = len(P_chunk)
    rho = np.full(n, np.nan, dtype=np.float64)
    drho = np.full(n, np.nan, dtype=np.float64)
    mu = np.full(n, np.nan, dtype=np.float64)
    z = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        P = float(P_chunk[i])
        T = float(T_chunk[i])
        try:
            st.update(CP.PT_INPUTS, P, T)
            r_v = st.rhomass()
            rho[i] = r_v
            drho[i] = st.first_partial_deriv(CP.iDmass, CP.iP, CP.iT)
            z[i] = P / (r_v * R_spec * T)
            try:
                mu[i] = st.viscosity()
            except Exception:
                mu[i] = np.nan
        except Exception:
            pass
    return rho, drho, mu, z


def _heos_worker_isobars(args: Tuple[np.ndarray, np.ndarray, List[str], List[float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel worker computing a batch of isobars on a uniform (P_chunk, T_grid) mesh."""
    P_chunk, T_grid, names, fracs = args
    st = AbstractState("HEOS", "&".join(names))
    st.set_mole_fractions(fracs)
    st.specify_phase(CP.iphase_gas)
    R_u = CP.PropsSI("GAS_CONSTANT", "Methane")
    R_spec = R_u / st.molar_mass()

    nP = len(P_chunk)
    nT = len(T_grid)
    rho = np.full((nP, nT), np.nan, dtype=np.float64)
    drho = np.full((nP, nT), np.nan, dtype=np.float64)
    mu = np.full((nP, nT), np.nan, dtype=np.float64)
    z = np.full((nP, nT), np.nan, dtype=np.float64)

    for i in range(nP):
        P = float(P_chunk[i])
        for j in range(nT):
            T = float(T_grid[j])
            try:
                st.update(CP.PT_INPUTS, P, T)
                r_v = st.rhomass()
                rho[i, j] = r_v
                drho[i, j] = st.first_partial_deriv(CP.iDmass, CP.iP, CP.iT)
                z[i, j] = P / (r_v * R_spec * T)
                try:
                    mu[i, j] = st.viscosity()
                except Exception:
                    mu[i, j] = np.nan
            except Exception:
                pass
    return rho, drho, mu, z


def _repair_grid_edt(grid: np.ndarray) -> np.ndarray:
    """Unconditional Euclidean distance transform nearest-neighbor NaN/Inf repair."""
    out = np.array(grid, dtype=np.float64, copy=True)
    valid = np.isfinite(out)
    if not valid.all():
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out[:] = out[tuple(idx)]
    return np.ascontiguousarray(out, dtype=np.float64)


def _generate_temp_pvt_npz(
    out_path: Path,
    nP: int,
    nT: int,
    p_min: float,
    p_max: float,
    T_min: float,
    T_max: float,
    composition: Dict[str, float],
    n_workers: int,
) -> Dict[str, Any]:
    """Generate a repaired temporary `.npz` table using the exact production schema."""
    names = [k for k, v in composition.items() if v > 0]
    total = sum(composition[k] for k in names)
    fracs = [composition[k] / total for k in names]

    P_grid = np.linspace(p_min, p_max, nP, dtype=np.float64)
    T_grid = np.linspace(T_min, T_max, nT, dtype=np.float64)

    chunks = np.array_split(P_grid, min(n_workers, nP))
    worker_args = [(ch, T_grid, names, fracs) for ch in chunks if len(ch) > 0]
    with Pool(processes=len(worker_args)) as pool:
        parts = pool.map(_heos_worker_isobars, worker_args)

    rho_grid = _repair_grid_edt(np.vstack([p[0] for p in parts]))
    drho_grid = _repair_grid_edt(np.vstack([p[1] for p in parts]))
    mu_grid = _repair_grid_edt(np.vstack([p[2] for p in parts]))
    z_grid = _repair_grid_edt(np.vstack([p[3] for p in parts]))

    meta = {
        "fluid_name": "Multi-Component Mixture",
        "mixture_name": "Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct",
        "composition": {k: float(composition[k] / total) for k in names},
        "p_min": float(p_min),
        "p_max": float(p_max),
        "T_min": float(T_min),
        "T_max": float(T_max),
        "nP": int(nP),
        "nT": int(nT),
        "failed_points": 0,
        "total_points": int(nP * nT),
    }
    np.savez_compressed(
        out_path,
        P_grid=P_grid,
        T_grid=T_grid,
        rho_grid=rho_grid,
        viscosity_grid=mu_grid,
        drho_dp_grid=drho_grid,
        z_factor_grid=z_grid,
        metadata=json.dumps(meta),
    )
    return {
        "P_grid": P_grid,
        "T_grid": T_grid,
        "rho_grid": rho_grid,
        "drho_dp_grid": drho_grid,
        "viscosity_grid": mu_grid,
        "z_factor_grid": z_grid,
        "npz_size_kb": float(out_path.stat().st_size / 1024.0),
    }


def _benchmark_lookup_latency_ns(
    P_grid: np.ndarray,
    T_grid: np.ndarray,
    rho_grid: np.ndarray,
    n_nodes: int = 40,
    n_iters: int = 40000,
) -> float:
    """Measure warm Numba bilinear lookup latency in nanoseconds per node."""
    P_min, dP, nP = float(P_grid[0]), float(P_grid[1] - P_grid[0]), int(len(P_grid))
    T_min, dT, nT = float(T_grid[0]), float(T_grid[1] - T_grid[0]), int(len(T_grid))
    P_vec = np.linspace(45e5, 72e5, n_nodes, dtype=np.float64)
    T_vec = np.linspace(320.0, 290.0, n_nodes, dtype=np.float64)

    # Warmup
    for _ in range(200):
        bilinear_interp_2d_uniform(P_vec, T_vec, rho_grid, P_min, dP, nP, T_min, dT, nT)

    samples = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        for _ in range(n_iters):
            bilinear_interp_2d_uniform(P_vec, T_vec, rho_grid, P_min, dP, nP, T_min, dT, nT)
        dt_ns = time.perf_counter_ns() - t0
        samples.append(dt_ns / (n_iters * n_nodes))
    return float(np.median(samples))


def run_benchmark_3_pvt_resolution(
    assets: Dict[str, Any],
    n_random_points: int = 5000,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Benchmark 3: PVT table resolution sensitivity (50x50 vs 100x100 vs 200x200)
    against 5,000 random CoolProp HEOS evaluations + 240 h trajectory sensitivity.
    """
    print(f"\n[Benchmark 3] PVT Table Resolution Sensitivity (50x50 vs 100x100 vs 200x200, {n_random_points} HEOS pts)...")
    shipped_path = Path(assets["pvt_path"])
    with np.load(shipped_path, allow_pickle=True) as d:
        shipped_meta = json.loads(str(d["metadata"]))
        shipped_grids = {
            "P_grid": np.ascontiguousarray(d["P_grid"], dtype=np.float64),
            "T_grid": np.ascontiguousarray(d["T_grid"], dtype=np.float64),
            "rho_grid": np.ascontiguousarray(d["rho_grid"], dtype=np.float64),
            "drho_dp_grid": np.ascontiguousarray(d["drho_dp_grid"], dtype=np.float64),
            "viscosity_grid": np.ascontiguousarray(d["viscosity_grid"], dtype=np.float64),
            "z_factor_grid": np.ascontiguousarray(d["z_factor_grid"], dtype=np.float64),
        }

    comp = shipped_meta["composition"]
    p_min = float(shipped_grids["P_grid"][0])
    p_max = float(shipped_grids["P_grid"][-1])
    T_min = float(shipped_grids["T_grid"][0])
    T_max = float(shipped_grids["T_grid"][-1])
    shipped_nP, shipped_nT = int(len(shipped_grids["P_grid"])), int(len(shipped_grids["T_grid"]))

    names = [k for k, v in comp.items() if v > 0]
    total = sum(comp[k] for k in names)
    fracs = [comp[k] / total for k in names]
    n_workers = max(1, min(cpu_count() - 1, 7))

    # 1. Ground-truth CoolProp HEOS at 5,000 random (P, T) in [35, 75] bar x [285, 330] K
    rng = np.random.default_rng(seed)
    Ps = rng.uniform(35.0e5, 75.0e5, n_random_points)
    Ts = rng.uniform(285.0, 330.0, n_random_points)

    t0 = time.perf_counter()
    p_chunks = np.array_split(Ps, n_workers)
    t_chunks = np.array_split(Ts, n_workers)
    with Pool(processes=n_workers) as pool:
        parts = pool.map(_heos_worker_points, [(pc, tc, names, fracs) for pc, tc in zip(p_chunks, t_chunks)])
    rho_ref = np.concatenate([p[0] for p in parts])
    drho_ref = np.concatenate([p[1] for p in parts])
    mu_ref = np.concatenate([p[2] for p in parts])
    z_ref = np.concatenate([p[3] for p in parts])
    heos_wall_s = time.perf_counter() - t0
    print(f"  Evaluated {n_random_points} exact CoolProp HEOS reference points in {heos_wall_s:.2f}s (finite mu: {int(np.isfinite(mu_ref).sum())}/{n_random_points})")

    def _eval_table_errors(grids: Dict[str, np.ndarray]) -> Tuple[Dict[str, Dict[str, float]], np.ndarray]:
        Pg, Tg = grids["P_grid"], grids["T_grid"]
        Pm, dP_g, nP_g = float(Pg[0]), float(Pg[1] - Pg[0]), int(len(Pg))
        Tm, dT_g, nT_g = float(Tg[0]), float(Tg[1] - Tg[0]), int(len(Tg))
        errs: Dict[str, Dict[str, float]] = {}
        drho_rel_vec = np.zeros(n_random_points, dtype=np.float64)
        for prop_key, grid_key, ref in (
            ("rho", "rho_grid", rho_ref),
            ("drho_dp", "drho_dp_grid", drho_ref),
            ("mu", "viscosity_grid", mu_ref),
            ("Z", "z_factor_grid", z_ref),
        ):
            pred = bilinear_interp_2d_uniform(Ps, Ts, grids[grid_key], Pm, dP_g, nP_g, Tm, dT_g, nT_g)
            mask = np.isfinite(ref) & (np.abs(ref) > 0.0) & np.isfinite(pred)
            rel = np.abs(pred[mask] - ref[mask]) / np.abs(ref[mask]) * 100.0
            if prop_key == "drho_dp":
                drho_rel_vec = np.abs(pred - ref) / np.maximum(np.abs(ref), 1e-30) * 100.0
            errs[prop_key] = {
                "max": float(np.max(rel)),
                "p99": float(np.percentile(rel, 99)),
                "median": float(np.median(rel)),
                "n_valid_ref": int(mask.sum()),
                "pred_nan_count": int(np.sum(~np.isfinite(pred))),
            }
        return errs, drho_rel_vec

    # Audit shipped production .npz
    shipped_nans = {
        k: int(np.sum(~np.isfinite(shipped_grids[k])))
        for k in ("rho_grid", "drho_dp_grid", "viscosity_grid", "z_factor_grid")
    }
    shipped_total_nans = int(sum(shipped_nans.values()))
    shipped_errs, shipped_drho_rel = _eval_table_errors(shipped_grids)
    shipped_latency_ns = _benchmark_lookup_latency_ns(
        shipped_grids["P_grid"], shipped_grids["T_grid"], shipped_grids["rho_grid"]
    )
    shipped_size_kb = float(shipped_path.stat().st_size / 1024.0)
    print(
        f"  Shipped production ({shipped_nP}x{shipped_nT}): NaNs={shipped_total_nans} | "
        f"drho_dp P99={shipped_errs['drho_dp']['p99']:.4f}% | size={shipped_size_kb:.1f} KB | "
        f"latency={shipped_latency_ns:.1f} ns/node"
    )

    # 2. Evaluate 50x50, 100x100, 200x200 + 240 h end-to-end trajectory sensitivity
    bc_240, _ = build_canonical_240h_boundary_conditions(
        assets["mass_flow_nominal"], assets["T_inlet"], assets["T_outlet"]
    )
    t_end_s = 240.0 * 3600.0
    t_common_s = np.linspace(0.0, t_end_s, 481, dtype=np.float64)

    res_rows: List[Dict[str, Any]] = []
    traj_by_label: Dict[str, Dict[str, Any]] = {}
    plot_cache: Dict[str, Any] = {
        "Ps_bar": Ps / 1e5,
        "Ts_K": Ts,
        "shipped_drho_rel_pct": shipped_drho_rel,
        "t_common_hr": t_common_s / 3600.0,
        "trajectories_Pa": {},
    }

    with tempfile.TemporaryDirectory(prefix="pvt_bench3_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        for res_n in (50, 100, 200):
            label = f"{res_n}x{res_n}"
            if res_n == shipped_nP and res_n == shipped_nT and shipped_total_nans == 0:
                npz_file = shipped_path
                grids = shipped_grids
                size_kb = shipped_size_kb
                errs = shipped_errs
                lat_ns = shipped_latency_ns
                nan_cnt = shipped_total_nans
            else:
                npz_file = tmp_p / f"pvt_{label}.npz"
                t_g0 = time.perf_counter()
                gen = _generate_temp_pvt_npz(
                    npz_file, res_n, res_n, p_min, p_max, T_min, T_max, comp, n_workers
                )
                print(f"  Generated temporary {label} table in {time.perf_counter() - t_g0:.1f}s ({gen['npz_size_kb']:.1f} KB)")
                grids = gen
                size_kb = gen["npz_size_kb"]
                errs, _ = _eval_table_errors(grids)
                lat_ns = _benchmark_lookup_latency_ns(grids["P_grid"], grids["T_grid"], grids["rho_grid"])
                nan_cnt = int(
                    sum(
                        np.sum(~np.isfinite(grids[k]))
                        for k in ("rho_grid", "drho_dp_grid", "viscosity_grid", "z_factor_grid")
                    )
                )

            # End-to-end 240 h trajectory sensitivity (N=40, BDF, tight tol)
            sim_res, _ = _run_engine_sim(
                assets,
                n_nodes=40,
                t_end_s=t_end_s,
                bc=bc_240,
                method="BDF",
                rtol=1e-6,
                atol=1e-6,
                max_step=np.inf,
                endpoint_half_volume=True,
                fixed_mass_flow=True,
                pvt_path=str(npz_file),
            )
            times = np.asarray(sim_res["times"], dtype=np.float64)
            p_outlet_Pa = np.asarray(sim_res["pressures"][-1, :], dtype=np.float64)
            p_common_Pa = np.interp(t_common_s, times, p_outlet_Pa)
            t_crit_hr = find_first_downward_crossing_hr(times, p_outlet_Pa, OUTLET_TRIP_PA)

            traj_by_label[label] = {"p_common_Pa": p_common_Pa, "t_crit_hr": t_crit_hr}
            plot_cache["trajectories_Pa"][label] = p_common_Pa

            res_rows.append(
                {
                    "label": label,
                    "nP": res_n,
                    "nT": res_n,
                    "npz_size_kb": float(size_kb),
                    "nan_count": int(nan_cnt),
                    "lookup_latency_ns_per_node": float(lat_ns),
                    "errors_pct": errs,
                }
            )
            print(
                f"  Grid {label:7s} | drho_dp P99={errs['drho_dp']['p99']:.4f}% (max={errs['drho_dp']['max']:.4f}%) | "
                f"rho P99={errs['rho']['p99']:.4f}% | mu P99={errs['mu']['p99']:.4f}% | Z P99={errs['Z']['p99']:.4f}%"
            )

    ref_200 = traj_by_label["200x200"]
    for row in res_rows:
        tr = traj_by_label[row["label"]]
        diff_Pa = tr["p_common_Pa"] - ref_200["p_common_Pa"]
        t_shift_s = (
            float((tr["t_crit_hr"] - ref_200["t_crit_hr"]) * 3600.0)
            if (tr["t_crit_hr"] is not None and ref_200["t_crit_hr"] is not None)
            else None
        )
        row["trajectory_240h_vs_200x200"] = {
            "max_p_outlet_diff_Pa": float(np.max(np.abs(diff_Pa))),
            "rmse_p_outlet_diff_Pa": float(np.sqrt(np.mean(diff_Pa ** 2))),
            "t_crit_shift_s": t_shift_s,
        }

    drho_p99_ok = shipped_errs["drho_dp"]["p99"] < 0.25
    zero_nans_ok = shipped_total_nans == 0
    gate_pass = bool(drho_p99_ok and zero_nans_ok)

    print(
        f"  -> Gate Production ({shipped_nP}x{shipped_nT}): "
        f"drho_dp P99={shipped_errs['drho_dp']['p99']:.4f}% (<0.25%: {drho_p99_ok}) | "
        f"NaNs={shipped_total_nans} (==0: {zero_nans_ok})"
    )

    report = {
        "domain_P_bar": [35.0, 75.0],
        "domain_T_K": [285.0, 330.0],
        "n_random_points": int(n_random_points),
        "seed": int(seed),
        "heos_eval_wall_s": float(heos_wall_s),
        "production_grid": f"{shipped_nP}x{shipped_nT}",
        "shipped_npz_audit": {
            "path": str(shipped_path.relative_to(REPO_ROOT)) if shipped_path.is_relative_to(REPO_ROOT) else str(shipped_path),
            "resolution": [shipped_nP, shipped_nT],
            "npz_size_kb": float(shipped_size_kb),
            "nan_counts": shipped_nans,
            "total_nans": shipped_total_nans,
            "lookup_latency_ns_per_node": float(shipped_latency_ns),
            "drho_dp_p99_rel_err_pct": shipped_errs["drho_dp"]["p99"],
            "errors_pct": shipped_errs,
        },
        "resolutions": res_rows,
        "gates": {
            "production_drho_dp_p99_lt_0_25_pct": drho_p99_ok,
            "production_zero_nans": zero_nans_ok,
            "passed": gate_pass,
        },
    }
    return report, plot_cache


def plot_benchmark_3(report: Dict[str, Any], plot_cache: Dict[str, Any], out_dir: Path) -> Path:
    apply_journal_style()
    rows = report["resolutions"]
    labels = [r["label"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), gridspec_kw={"hspace": 0.30, "wspace": 0.26})

    # (a) P99 relative error across resolutions for all 4 properties
    ax = axes[0, 0]
    _panel_tag(ax, "a")
    x = np.arange(len(labels))
    w = 0.19
    prop_specs = [
        ("rho", r"$\rho$", PALETTE["blue"]),
        ("drho_dp", r"$(\partial\rho/\partial P)_T$", PALETTE["vermilion"]),
        ("mu", r"$\mu$", PALETTE["teal"]),
        ("Z", r"$Z$", PALETTE["amber"]),
    ]
    for idx, (pkey, plbl, col) in enumerate(prop_specs):
        vals = [r["errors_pct"][pkey]["p99"] for r in rows]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=plbl)
    ax.axhline(0.25, color="#dc2626", ls="--", lw=1.2, label="Gate: $0.25\\%$ P99")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("P99 Relative Error vs. CoolProp HEOS [%]")
    ax.set_title("Bilinear Interpolation P99 Error (5,000 Random Points)")
    ax.legend(ncol=2, fontsize=7.6, loc="upper right")

    # (b) Spatial (P, T) scatter of drho_dp relative error on shipped production grid
    ax = axes[0, 1]
    _panel_tag(ax, "b")
    sc = ax.scatter(
        plot_cache["Ts_K"],
        plot_cache["Ps_bar"],
        c=np.log10(np.maximum(plot_cache["shipped_drho_rel_pct"], 1e-6)),
        cmap="viridis",
        s=7,
        alpha=0.80,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"$\log_{10}(\mathrm{Rel.\ Err.\ \%})$ on $(\partial\rho/\partial P)_T$", fontsize=8.0)
    ax.set_xlabel("Temperature $T$ [K]")
    ax.set_ylabel("Pressure $P$ [bar abs]")
    ax.set_title(f"Production {report['production_grid']} $(\\partial\\rho/\\partial P)_T$ Error Map (0 NaNs)")

    # (c) Archive size & online lookup latency
    ax = axes[1, 0]
    _panel_tag(ax, "c")
    sizes = [r["npz_size_kb"] for r in rows]
    lats = [r["lookup_latency_ns_per_node"] for r in rows]
    bars = ax.bar(x - 0.18, sizes, width=0.34, color=PALETTE["blue"], label=".npz Archive Size [KB]")
    for b_obj, sv in zip(bars, sizes):
        ax.text(b_obj.get_x() + b_obj.get_width() / 2, sv + max(sizes) * 0.02, f"{sv:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Compressed `.npz` File Size [KB]", color=PALETTE["blue"])
    ax.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax.set_title("Storage Footprint & Online Numba Lookup Latency")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + 0.18, lats, "s-", color=PALETTE["vermilion"], lw=2.0, ms=6.5, label="Lookup Latency [ns/node]")
    ax2.set_ylabel("Bilinear Lookup Latency [ns / node]", color=PALETTE["vermilion"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["vermilion"])
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    # (d) End-to-end 240 h trajectory sensitivity vs 200x200
    ax = axes[1, 1]
    _panel_tag(ax, "d")
    t_hr = plot_cache["t_common_hr"]
    p200 = plot_cache["trajectories_Pa"]["200x200"]
    for lbl, col, ls in (("50x50", PALETTE["blue"], "-"), ("100x100", PALETTE["teal"], "--")):
        diff_Pa = np.abs(plot_cache["trajectories_Pa"][lbl] - p200)
        ax.plot(t_hr, diff_Pa, color=col, ls=ls, lw=1.7, label=f"{lbl} vs. 200x200 (max={diff_Pa.max():.1f} Pa)")
    ax.set_xlabel("Elapsed Time [h]")
    ax.set_ylabel(r"$|P_{\mathrm{Outlet}}(t) - P_{\mathrm{Outlet}}^{200\times 200}(t)|$ [Pa]")
    ax.set_title("End-to-End 240 h Trajectory Sensitivity")
    ax.legend(loc="upper right", fontsize=8.0)

    out_path = out_dir / "fig03_pvt_resolution_sensitivity.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Benchmark 4: Field Calibration & Open-Loop 371-Hour SCADA Hindcast
# ---------------------------------------------------------------------------

def _match_steady_state_roughness(assets: Dict[str, Any], n_nodes: int = 40) -> Dict[str, Any]:
    """Match pipe roughness on `configs/simulation_config.json['ss_matching_data']`."""
    cfg = assets["cfg"]
    ss_rows_raw = cfg.get("ss_matching_data") or [["113.3", "70.05", "64.77", "46.0", "17.86"]]
    rows = [
        {
            "flow": float(r[0]),
            "p_in": float(r[1]),
            "p_out": float(r[2]),
            "T_in": float(r[3]),
            "T_out": float(r[4]),
        }
        for r in ss_rows_raw
    ]
    pipe = PipelineConfig(
        length=assets["length"],
        diameter=assets["diameter"],
        roughness=assets["roughness"],
        elevation_change=assets["elevation_change"],
        n_nodes=n_nodes,
    )
    fluid = FluidConfig(name=assets["fluid_name"])
    files = DataFilesConfig(pvt_lookup_file=assets["pvt_path"], elevation_file=assets["elev_path"])

    with contextlib.redirect_stdout(io.StringIO()):
        pipe.dz_array = load_elevation_profile(files, pipe)
        rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn

    def _obj(rough_m: float) -> float:
        pipe.roughness = float(rough_m)
        fric_fn = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)
        sse = 0.0
        for row in rows:
            op = OperatingConditions(
                mass_flow=row["flow"],
                p_inlet=(row["p_in"] + 1.01325) * 1e5,
                p_outlet=(row["p_out"] + 1.01325) * 1e5,
                T_inlet=row["T_in"] + CELSIUS_TO_KELVIN,
                T_outlet=row["T_out"] + CELSIUS_TO_KELVIN,
            )
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    solve_steady_state(pipe, fluid, op, rho_fn, fric_fn, g=GRAVITY, fixed_mass_flow=False)
                sse += (op.mass_flow - row["flow"]) ** 2
            except Exception:
                return 1e18
        return float(sse)

    opt = minimize_scalar(_obj, bounds=(1e-6, 1e-3), method="bounded", options={"xatol": 1e-7, "maxiter": 50})
    opt_r = float(opt.x)
    return {
        "base_roughness_m": float(assets["roughness"]),
        "optimal_roughness_m": opt_r,
        "optimal_roughness_mm": float(opt_r * 1000.0),
        "alpha_eps": float(opt_r / assets["roughness"]),
    }


def _run_geo_ols_calibration(scada: Dict[str, Any], assets: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run GEO OLS capacitance & drift calibration on `data/scada_transient_317h.csv` using
    upgraded `engine.pvt_helpers.compute_density(..., unit='barg')` and
    `engine.geo_kc_calibration.fit_calibrated_model` without mutating any files.
    """
    from engine.geo_kc_calibration import fit_calibrated_model
    from engine.properties import temperature_profile
    from engine.pvt_helpers import compute_density, load_density_interpolator

    area = math.pi * (assets["diameter"] ** 2) / 4.0
    length = assets["length"]
    n = scada["n_rows"]
    q_in = scada["Q_in"]
    q_out = scada["Q_out"]
    p_in_barg = scada["P_in_barg"]
    p_out_barg = scada["P_out_barg"]
    t_in_c = scada["T_in_C"]
    t_out_c = scada["T_out_C"]
    time_hours = scada["t_hours"]

    net_flow = q_in - q_out
    delta_M_dcs = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        delta_M_dcs[i] = delta_M_dcs[i - 1] + 0.5 * (net_flow[i - 1] + net_flow[i]) * 3600.0

    n_seg = 50
    dx = length / n_seg
    x_centers = np.linspace(dx / 2.0, length - dx / 2.0, n_seg)
    s_centers = (x_centers / length).reshape(1, -1)

    # P^2 linear interpolation in absolute bar (or gauge -> converted in compute_density)
    p_in_abs_bar = p_in_barg + 1.01325
    p_out_abs_bar = p_out_barg + 1.01325
    p_grid_bara = np.sqrt(
        (p_in_abs_bar ** 2).reshape(-1, 1)
        - s_centers * ((p_in_abs_bar ** 2) - (p_out_abs_bar ** 2)).reshape(-1, 1)
    )
    p_grid_barg = p_grid_bara - 1.01325
    T_grid_C = temperature_profile(x_centers, 0.0, length, t_in_c.reshape(-1, 1), t_out_c.reshape(-1, 1))

    rho_interp = load_density_interpolator(assets["pvt_path"])
    rho_1d = compute_density(rho_interp, p_grid_barg.ravel(), T_grid_C.ravel(), unit="barg")
    rho_grid = rho_1d.reshape(n, n_seg)
    M_total = np.sum(rho_grid * (area * dx), axis=1)
    delta_M_th = M_total - M_total[0]

    model = fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)
    k_c_ols = float(model.get("k_c_ols", model["kc_mean"]))
    k_c_engine = float(model.get("k_c_engine", 1.0 / k_c_ols))
    eps_inlet_ols = float(model["eps_inlet_kg_per_s"])
    eps_drift_engine = float(model.get("eps_drift_engine_kg_per_s", eps_inlet_ols / k_c_ols))
    return {
        "k_c_ols": k_c_ols,
        "k_c_engine": k_c_engine,
        "eps_inlet_ols_kg_s": eps_inlet_ols,
        "eps_drift_engine_kg_s": eps_drift_engine,
        "eps_drift_kg_s": eps_drift_engine,
        "drift_kg_per_h": float(model["drift_kg_per_h"]),
        "drift_engine_kg_per_h": float(model.get("drift_engine_kg_per_h", model["drift_kg_per_h"] / k_c_ols)),
        "r2": float(model["r2"]),
        "rmse_kg": float(model["rmse"]),
    }


def _build_scada_flow_callables(scada: Dict[str, Any]) -> Tuple[Callable[[float], float], Callable[[float], float]]:
    ts = np.ascontiguousarray(scada["t_sec"], dtype=np.float64)
    qi = np.ascontiguousarray(scada["Q_in"], dtype=np.float64)
    qo = np.ascontiguousarray(scada["Q_out"], dtype=np.float64)
    return (
        lambda t, _ts=ts, _q=qi: float(np.interp(t, _ts, _q)),
        lambda t, _ts=ts, _q=qo: float(np.interp(t, _ts, _q)),
    )


def _eval_371h_ablation_stage(
    assets: Dict[str, Any],
    scada: Dict[str, Any],
    *,
    stage_id: str,
    description: str,
    alpha_eps: float,
    kc_engine: float,
    eps_drift: float,
    drift_policy: str,
    endpoint_half_volume: bool,
    thermal_mode: str,
    T_in_func: Callable[[float], float],
    T_out_func: Callable[[float], float],
    T_in_syn_func: Optional[Callable[[float], float]] = None,
    T_out_syn_func: Optional[Callable[[float], float]] = None,
    T_in0_K: float,
    T_out0_K: float,
    n_nodes: int = 40,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one 371-hour SCADA ablation stage through `engine.simulation.run_pipeline_simulation`."""
    f_in, f_out = _build_scada_flow_callables(scada)
    bc = BoundaryConditions(
        inlet_flow_func=f_in,
        outlet_flow_func=f_out,
        Tinlet_func=T_in_func,
        Toutlet_func=T_out_func,
        Tinlet_synoptic_func=T_in_syn_func,
        Toutlet_synoptic_func=T_out_syn_func,
    )
    drift_info = (
        {"enabled": True, "value": float(eps_drift), "policy": str(drift_policy)}
        if abs(eps_drift) > 0.0
        else None
    )
    t_end_s = float(scada["t_sec"][-1])

    res, wall_s = _run_engine_sim(
        assets,
        n_nodes=n_nodes,
        t_end_s=t_end_s,
        bc=bc,
        method="BDF",
        rtol=1e-5,
        atol=1e-5,
        max_step=3600.0,
        endpoint_half_volume=endpoint_half_volume,
        thermal_mode=thermal_mode,
        kc_multiplier=kc_engine,
        roughness_multiplier=alpha_eps,
        drift_info=drift_info,
        p_inlet=float(scada["P_in_Pa"][0]),
        p_outlet=float(scada["P_out_Pa"][0]),
        T_inlet=float(T_in0_K),
        T_outlet=float(T_out0_K),
        mass_flow=float(scada["Q_in"][0]),
        fixed_mass_flow=False,
    )

    times = np.asarray(res["times"], dtype=np.float64)
    p_sol = np.asarray(res["pressures"], dtype=np.float64)
    m_sol = np.asarray(res["mass_flows"], dtype=np.float64)
    pack_sol = np.asarray(res["line_pack"], dtype=np.float64)
    t_hr_s = scada["t_sec"]

    p_inlet_barg = (np.interp(t_hr_s, times, p_sol[0, :]) - BARG_TO_PA_OFFSET) / 1e5
    p_outlet_barg = (np.interp(t_hr_s, times, p_sol[-1, :]) - BARG_TO_PA_OFFSET) / 1e5
    pack_hr_kg = np.interp(t_hr_s, times, pack_sol)

    # Interpolate full state y(t) at every hourly SCADA timestamp for rolling restarts
    p_hr_full = np.empty((n_nodes, t_hr_s.size), dtype=np.float64)
    m_hr_full = np.empty((n_nodes - 1, t_hr_s.size), dtype=np.float64)
    for i in range(n_nodes):
        p_hr_full[i, :] = np.interp(t_hr_s, times, p_sol[i, :])
    for j in range(n_nodes - 1):
        m_hr_full[j, :] = np.interp(t_hr_s, times, m_sol[j, :])

    inlet_m = compute_pressure_metrics_bar(p_inlet_barg, scada["P_in_barg"])
    outlet_m = compute_pressure_metrics_bar(p_outlet_barg, scada["P_out_barg"])

    # Thermodynamic vs. flow-integrated linepack discrepancy (%) using drift-corrected BCs
    bc_eff = res["boundaries"]
    disc_pct, err_kg = compute_integral_mass_closure_error_pct(
        t_hr_s, pack_hr_kg, bc_eff, knots_s=t_hr_s
    )
    rmse_lp_t = float(np.sqrt(np.mean((err_kg / 1000.0) ** 2)))

    row = {
        "stage": stage_id,
        "description": description,
        "alpha_eps": float(alpha_eps),
        "k_c_engine": float(kc_engine),
        "eps_drift_kg_s": float(eps_drift),
        "drift_policy": str(drift_policy),
        "endpoint_half_volume": bool(endpoint_half_volume),
        "thermal_mode": str(thermal_mode),
        "solve_wall_s": float(res["execution_time"]),
        "inlet": inlet_m,
        "outlet": outlet_m,
        "linepack_thermo_vs_flow_max_discrepancy_pct": float(disc_pct),
        "linepack_thermo_vs_flow_rmse_tonnes": float(rmse_lp_t),
    }
    cache = {
        "p_inlet_barg": p_inlet_barg,
        "p_outlet_barg": p_outlet_barg,
        "p_hr_full": p_hr_full,
        "m_hr_full": m_hr_full,
        "pack_hr_tonnes": pack_hr_kg / 1000.0,
        "lp_err_tonnes": err_kg / 1000.0,
        "res": res,
    }
    return row, cache


def _run_rolling_168h_window_ode(
    assets: Dict[str, Any],
    scada: Dict[str, Any],
    *,
    y_t0: np.ndarray,
    t0_hr: float,
    horizon_hr: float,
    alpha_eps: float,
    kc_engine: float,
    eps_drift: float,
    drift_policy: str,
    thermal_mode: str,
    T_in_func: Callable[[float], float],
    T_out_func: Callable[[float], float],
    T_in_syn_func: Optional[Callable[[float], float]],
    T_out_syn_func: Optional[Callable[[float], float]],
    n_nodes: int = 40,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Integrate the exact `engine` semi-discrete ODE from `t_0` to `t_0 + horizon_hr`
    starting from realized state `y(t_0)`, returning hourly `(P_inlet_barg, P_outlet_barg)`.
    """
    pipe = PipelineConfig(
        length=assets["length"],
        diameter=assets["diameter"],
        roughness=assets["roughness"],
        elevation_change=assets["elevation_change"],
        n_nodes=n_nodes,
    )
    fluid = FluidConfig(name=assets["fluid_name"])
    files = DataFilesConfig(pvt_lookup_file=assets["pvt_path"], elevation_file=assets["elev_path"])

    with contextlib.redirect_stdout(io.StringIO()):
        pipe.dz_array = load_elevation_profile(files, pipe)
        rho_fn, drho_fn, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn
        fric_fn = create_friction_factor_function(
            pipe, fluid, rho_fn, verbose=False, roughness_multiplier=alpha_eps
        )

    f_in_raw, f_out_raw = _build_scada_flow_callables(scada)
    if drift_policy == "inlet":
        f_in = lambda t, _f=f_in_raw, _e=eps_drift: float(_f(t)) - _e
        f_out = f_out_raw
    elif drift_policy == "outlet":
        f_in = f_in_raw
        f_out = lambda t, _f=f_out_raw, _e=eps_drift: float(_f(t)) + _e
    else:
        f_in = lambda t, _f=f_in_raw, _e=eps_drift: float(_f(t)) - 0.5 * _e
        f_out = lambda t, _f=f_out_raw, _e=eps_drift: float(_f(t)) + 0.5 * _e

    bc = BoundaryConditions(
        inlet_flow_func=f_in,
        outlet_flow_func=f_out,
        Tinlet_func=T_in_func,
        Toutlet_func=T_out_func,
        Tinlet_synoptic_func=T_in_syn_func,
        Toutlet_synoptic_func=T_out_syn_func,
    )
    with np.load(assets["pvt_path"], allow_pickle=True) as pvt_d:
        P_g = np.ascontiguousarray(pvt_d["P_grid"], dtype=np.float64)
        T_g = np.ascontiguousarray(pvt_d["T_grid"], dtype=np.float64)
        fused_pvt = {
            "P_min": float(P_g[0]), "dP": float(P_g[1] - P_g[0]), "nP": int(len(P_g)),
            "T_min": float(T_g[0]), "dT": float(T_g[1] - T_g[0]), "nT": int(len(T_g)),
            "rho_grid": np.ascontiguousarray(pvt_d["rho_grid"], dtype=np.float64),
            "drho_dp_grid": np.ascontiguousarray(pvt_d["drho_dp_grid"], dtype=np.float64),
            "mu_grid": np.ascontiguousarray(pvt_d["viscosity_grid"], dtype=np.float64),
        }

    cap_fn = create_capacitance_function(
        pipe, drho_fn, kc_multiplier=kc_engine, endpoint_half_volume=True
    )
    rhs_fn = create_rhs_function(
        pipe, fluid, bc, rho_fn, fric_fn, cap_fn,
        kc_multiplier=kc_engine, g=GRAVITY, thermal_mode=thermal_mode,
        roughness_multiplier=alpha_eps, fused_pvt=fused_pvt,
    )

    t0_s = t0_hr * 3600.0
    t1_s = (t0_hr + horizon_hr) * 3600.0
    t_eval_s = np.arange(int(round(t0_hr)), int(round(t0_hr + horizon_hr)) + 1, dtype=np.float64) * 3600.0
    jac_sp = build_staggered_jacobian_sparsity(n_nodes)

    sol = solve_ivp(
        rhs_fn,
        [t0_s, t1_s],
        y_t0,
        method="BDF",
        t_eval=t_eval_s,
        rtol=1e-5,
        atol=1e-5,
        max_step=3600.0,
        jac_sparsity=jac_sp,
    )
    if not sol.success:
        raise RuntimeError(f"Rolling 168h BDF failed at t0={t0_hr}h: {sol.message}")

    p_inlet_barg = (sol.y[0, :] - BARG_TO_PA_OFFSET) / 1e5
    p_outlet_barg = (sol.y[n_nodes - 1, :] - BARG_TO_PA_OFFSET) / 1e5
    return p_inlet_barg, p_outlet_barg


def _refine_pde_calibration_from_geo_ols(
    scada: Dict[str, Any],
    *,
    kc_init: float,
    eps_init: float,
    alpha_eps: float,
    drift_policy: str = "split",
) -> Dict[str, Any]:
    """
    Phase-2 full-PDE refinement of `(k_c_engine, eps_drift)` initialized from
    closed-form GEO OLS with steady-state roughness strictly locked at `alpha_eps`.
    Uses half-cell `benchmarks.cpu_solvers.solve_numba_rk4(dt=20.0)` with zero
    re-initialization overhead (~4 s total).
    """
    from dataclasses import replace as dc_replace
    from scipy.optimize import minimize
    from benchmarks.cpu_solvers import solve_numba_rk4
    from benchmarks.scada_accuracy import build_scada_case

    base_case = build_scada_case(
        scada,
        name="pde_cal_base",
        eps_drift=0.0,
        drift_policy="none",
        kc_multiplier=float(kc_init),
        roughness_multiplier=float(alpha_eps),
        dynamic_temp=False,
        legacy_1h_lag=False,
        n_nodes=40,
        p_in_init_barg=float(scada["P_in_barg"][0]),
        p_out_init_barg=float(scada["P_out_barg"][0]),
    )
    q_in_raw = scada["Q_in"]
    q_out_raw = scada["Q_out"]
    p_in_true = scada["P_in_barg"]
    p_out_true = scada["P_out_barg"]

    # Warmup JIT once
    _ = solve_numba_rk4(base_case, dt=20.0)
    t0 = time.perf_counter()
    n_evals = [0]

    def _obj(x: np.ndarray) -> float:
        kc_v, eps_v = float(x[0]), float(x[1])
        if not (0.75 <= kc_v <= 1.25 and 0.25 <= eps_v <= 3.0):
            return 1.0e6
        if drift_policy == "inlet":
            mi = np.ascontiguousarray(q_in_raw - eps_v, dtype=np.float64)
            mo = np.ascontiguousarray(q_out_raw, dtype=np.float64)
        elif drift_policy == "outlet":
            mi = np.ascontiguousarray(q_in_raw, dtype=np.float64)
            mo = np.ascontiguousarray(q_out_raw + eps_v, dtype=np.float64)
        else:
            mi = np.ascontiguousarray(q_in_raw - 0.5 * eps_v, dtype=np.float64)
            mo = np.ascontiguousarray(q_out_raw + 0.5 * eps_v, dtype=np.float64)
        m0_v = 0.5 * (float(mi[0]) + float(mo[0]))
        c_try = dc_replace(
            base_case,
            kc_multiplier=kc_v,
            m_init=np.ascontiguousarray(np.full(base_case.n_nodes - 1, m0_v, dtype=np.float64)),
            m_in_sched=mi,
            m_out_sched=mo,
        )
        r = solve_numba_rk4(c_try, dt=20.0)
        P_b = r["P"] / 1e5 - 1.01325
        rk = float(np.sqrt(np.mean((P_b[:, 0] - p_in_true) ** 2)))
        rh = float(np.sqrt(np.mean((P_b[:, -1] - p_out_true) ** 2)))
        n_evals[0] += 1
        return 0.5 * (rk + rh)

    opt = minimize(
        _obj,
        np.array([float(kc_init), float(eps_init)], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 60},
    )
    kc_opt = float(opt.x[0])
    eps_opt = float(opt.x[1])
    return {
        "k_c_engine": kc_opt,
        "k_c_ols": float(1.0 / kc_opt),
        "eps_drift_kg_s": eps_opt,
        "drift_policy": drift_policy,
        "alpha_eps": float(alpha_eps),
        "mean_station_rmse_bar": float(opt.fun),
        "n_evals": int(n_evals[0]),
        "wall_s": float(time.perf_counter() - t0),
    }


def run_benchmark_4_scada_hindcast(
    assets: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Benchmark 4: Field calibration & 371-hour open-loop SCADA hindcast (`data/scada_transient_317h.csv`)
    across the 4-stage ablation ladder + rolling 168 h Causal Kalman vs. Oracle windows.
    """
    from engine.thermal_model import (
        KalmanThermalForecaster,
        build_synoptic_boundary_callables,
    )

    print("\n[Benchmark 4] Field Calibration & Open-Loop 371-Hour SCADA Hindcast (`data/scada_transient_317h.csv`)...")
    scada = load_transient_scada()
    t_end_s = float(scada["t_sec"][-1])

    # 1. Phase-1 Steady-State Roughness + Closed-Form GEO OLS + Phase-2 Full-PDE Refinement
    ss_cal = _match_steady_state_roughness(assets, n_nodes=40)
    geo_cal = _run_geo_ols_calibration(scada, assets)
    alpha_eps = ss_cal["alpha_eps"]
    drift_policy = "split"
    pde_cal = _refine_pde_calibration_from_geo_ols(
        scada,
        kc_init=geo_cal["k_c_engine"],
        eps_init=geo_cal["eps_drift_engine_kg_s"],
        alpha_eps=alpha_eps,
        drift_policy=drift_policy,
    )
    k_c_engine = pde_cal["k_c_engine"]
    eps_drift = pde_cal["eps_drift_kg_s"]

    print(
        f"  SS Roughness: {ss_cal['optimal_roughness_mm']:.5f} mm (alpha_eps={alpha_eps:.5f}) | "
        f"GEO OLS: k_c_ols={geo_cal['k_c_ols']:.5f}, k_c_engine={geo_cal['k_c_engine']:.5f}, "
        f"eps_drift={geo_cal['eps_drift_engine_kg_s']:.5f} kg/s (R^2={geo_cal['r2']:.5f})"
    )
    print(
        f"  PDE Refined : k_c_ols={pde_cal['k_c_ols']:.5f}, k_c_engine={k_c_engine:.5f}, "
        f"eps_drift={eps_drift:.5f} kg/s (mean RMSE={pde_cal['mean_station_rmse_bar']:.4f} bar in {pde_cal['wall_s']:.2f}s)"
    )

    T_in_const = float(assets["T_inlet"])
    T_out_const = float(assets["T_outlet"])

    # Stage 1: Uncalibrated Raw (alpha_eps=1, kc=1, eps_drift=0, legacy volume, constant T)
    st1_row, st1_cache = _eval_371h_ablation_stage(
        assets, scada,
        stage_id="1_uncalibrated_raw",
        description="Uncalibrated Raw (alpha_eps=1, k_c=1, eps_drift=0, legacy full-cell volume, constant T)",
        alpha_eps=1.0, kc_engine=1.0, eps_drift=0.0, drift_policy="none",
        endpoint_half_volume=False, thermal_mode="pchip_instant",
        T_in_func=lambda t, _v=T_in_const: _v,
        T_out_func=lambda t, _v=T_out_const: _v,
        T_in0_K=T_in_const, T_out0_K=T_out_const,
    )

    # Stage 2a: Closed-form GEO OLS + SS Roughness + Half-Cell Volume (constant T)
    st2a_row, st2a_cache = _eval_371h_ablation_stage(
        assets, scada,
        stage_id="2a_geo_ols_calibrated_const_T",
        description="GEO OLS + Roughness + Half-Cell Volume (constant T)",
        alpha_eps=alpha_eps, kc_engine=geo_cal["k_c_engine"],
        eps_drift=geo_cal["eps_drift_engine_kg_s"], drift_policy=drift_policy,
        endpoint_half_volume=True, thermal_mode="pchip_instant",
        T_in_func=lambda t, _v=T_in_const: _v,
        T_out_func=lambda t, _v=T_out_const: _v,
        T_in0_K=T_in_const, T_out0_K=T_out_const,
    )

    # Stage 2b: Full-PDE Drift + Capacitance + Roughness + Half-Cell Volume (constant T)
    st2_row, st2_cache = _eval_371h_ablation_stage(
        assets, scada,
        stage_id="2_calibrated_const_T",
        description="Full-PDE Drift + Roughness + Half-Cell Volume Calibrated (constant T)",
        alpha_eps=alpha_eps, kc_engine=k_c_engine, eps_drift=eps_drift, drift_policy=drift_policy,
        endpoint_half_volume=True, thermal_mode="pchip_instant",
        T_in_func=lambda t, _v=T_in_const: _v,
        T_out_func=lambda t, _v=T_out_const: _v,
        T_in0_K=T_in_const, T_out0_K=T_out_const,
    )
    print(f"  Stage 1  Raw         : Inlet RMSE={st1_row['inlet']['rmse_bar']:.4f}, Outlet RMSE={st1_row['outlet']['rmse_bar']:.4f} bar (R2={st1_row['outlet']['r2']:.4f})")
    print(f"  Stage 2a GEO OLS     : Inlet RMSE={st2a_row['inlet']['rmse_bar']:.4f}, Outlet RMSE={st2a_row['outlet']['rmse_bar']:.4f} bar (R2={st2a_row['outlet']['r2']:.4f})")
    print(f"  Stage 2b PDE Const T : Inlet RMSE={st2_row['inlet']['rmse_bar']:.4f}, Outlet RMSE={st2_row['outlet']['rmse_bar']:.4f} bar (R2={st2_row['outlet']['r2']:.4f})")

    # Stage 3a & 3b: Full Calibrated + Oracle SCADA T(t) (`pchip_instant` vs `pchip_damped_buried`)
    T_in_oracle_sp = CubicSpline(scada["t_sec"], scada["T_in_K"], bc_type="not-a-knot")
    T_out_oracle_sp = CubicSpline(scada["t_sec"], scada["T_out_K"], bc_type="not-a-knot")
    T_in_oracle_fn = lambda t, _s=T_in_oracle_sp, _t1=t_end_s: float(_s(np.clip(t, 0.0, _t1)))
    T_out_oracle_fn = lambda t, _s=T_out_oracle_sp, _t1=t_end_s: float(_s(np.clip(t, 0.0, _t1)))
    T_in_syn_fn, T_out_syn_fn = build_synoptic_boundary_callables(
        T_in_oracle_fn, T_out_oracle_fn, t_end=t_end_s, dt_sample=3600.0, window_hours=24.0, method="causal_ma"
    )

    st3a_row, st3a_cache = _eval_371h_ablation_stage(
        assets, scada,
        stage_id="3a_calibrated_oracle_T_pchip_instant",
        description="Full Calibrated + Oracle SCADA T(t) (pchip_instant)",
        alpha_eps=alpha_eps, kc_engine=k_c_engine, eps_drift=eps_drift, drift_policy=drift_policy,
        endpoint_half_volume=True, thermal_mode="pchip_instant",
        T_in_func=T_in_oracle_fn, T_out_func=T_out_oracle_fn,
        T_in0_K=float(scada["T_in_K"][0]), T_out0_K=float(scada["T_out_K"][0]),
    )
    st3b_row, st3b_cache = _eval_371h_ablation_stage(
        assets, scada,
        stage_id="3b_calibrated_oracle_T_pchip_damped_buried",
        description="Full Calibrated + Oracle SCADA T(t) (pchip_damped_buried)",
        alpha_eps=alpha_eps, kc_engine=k_c_engine, eps_drift=eps_drift, drift_policy=drift_policy,
        endpoint_half_volume=True, thermal_mode="pchip_damped_buried",
        T_in_func=T_in_oracle_fn, T_out_func=T_out_oracle_fn,
        T_in_syn_func=T_in_syn_fn, T_out_syn_func=T_out_syn_fn,
        T_in0_K=float(scada["T_in_K"][0]), T_out0_K=float(scada["T_out_K"][0]),
    )
    print(
        f"  Stage 3a Oracle Inst : Inlet RMSE={st3a_row['inlet']['rmse_bar']:.4f}, Outlet RMSE={st3a_row['outlet']['rmse_bar']:.4f} bar "
        f"(R2={st3a_row['outlet']['r2']:.4f}, LP disc={st3a_row['linepack_thermo_vs_flow_max_discrepancy_pct']:.3f}%)"
    )
    print(
        f"  Stage 3b Oracle Damp : Inlet RMSE={st3b_row['inlet']['rmse_bar']:.4f}, Outlet RMSE={st3b_row['outlet']['rmse_bar']:.4f} bar "
        f"(R2={st3b_row['outlet']['r2']:.4f}, LP disc={st3b_row['linepack_thermo_vs_flow_max_discrepancy_pct']:.3f}%)"
    )

    # Choose the better spatial thermal closure mode for Stage 4 rolling forecast comparison
    if st3b_row["outlet"]["rmse_bar"] <= st3a_row["outlet"]["rmse_bar"]:
        best_mode = "pchip_damped_buried"
        st3_best_row, st3_best_cache = st3b_row, st3b_cache
    else:
        best_mode = "pchip_instant"
        st3_best_row, st3_best_cache = st3a_row, st3a_cache

    # Stage 4: Rolling 168 h windows (t_0 in [60h, 202h]) comparing Oracle T(t) vs Causal Kalman T_hat(t)
    t0_list = [60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 180, 192, 202]
    forecaster = KalmanThermalForecaster()
    window_rows: List[Dict[str, Any]] = []
    rolling_traces: Dict[int, Dict[str, np.ndarray]] = {}

    for t0_hr in t0_list:
        idx0 = int(t0_hr)
        idx1 = int(t0_hr + 168)
        y_t0 = np.concatenate([st3_best_cache["p_hr_full"][:, idx0], st3_best_cache["m_hr_full"][:, idx0]])

        # Causal Kalman forecast strictly from observations <= t0_hr
        kf = forecaster.forecast_from_scada(
            scada["t_hours"], scada["T_in_K"], scada["T_out_K"],
            t0_hr=float(t0_hr), horizon_hr=168.0, start_hour=0.0, confidence=0.90, include_oracle=False,
        )

        # Oracle slice directly from Stage 3 best (same state at t0, exact ODE)
        p_inlet_ora = st3_best_cache["p_inlet_barg"][idx0 : idx1 + 1]
        p_outlet_ora = st3_best_cache["p_outlet_barg"][idx0 : idx1 + 1]

        # Causal Kalman rollout from exact y(t0) over [t0, t0 + 168h]
        p_inlet_kal, p_outlet_kal = _run_rolling_168h_window_ode(
            assets, scada,
            y_t0=y_t0, t0_hr=float(t0_hr), horizon_hr=168.0,
            alpha_eps=alpha_eps, kc_engine=k_c_engine, eps_drift=eps_drift, drift_policy=drift_policy,
            thermal_mode=best_mode,
            T_in_func=kf.T_in_func, T_out_func=kf.T_out_func,
            T_in_syn_func=kf.T_in_synoptic_func, T_out_syn_func=kf.T_out_synoptic_func,
            n_nodes=40,
        )

        truth_inlet = scada["P_in_barg"][idx0 : idx1 + 1]
        truth_outlet = scada["P_out_barg"][idx0 : idx1 + 1]
        m_ora_outlet = compute_pressure_metrics_bar(p_outlet_ora, truth_outlet)
        m_kal_outlet = compute_pressure_metrics_bar(p_outlet_kal, truth_outlet)
        m_ora_inlet = compute_pressure_metrics_bar(p_inlet_ora, truth_inlet)
        m_kal_inlet = compute_pressure_metrics_bar(p_inlet_kal, truth_inlet)

        traj_diff_outlet_rmse = float(np.sqrt(np.mean((p_outlet_kal - p_outlet_ora) ** 2)))
        traj_diff_inlet_rmse = float(np.sqrt(np.mean((p_inlet_kal - p_inlet_ora) ** 2)))
        abs_rmse_diff_outlet = abs(m_kal_outlet["rmse_bar"] - m_ora_outlet["rmse_bar"])

        window_rows.append(
            {
                "t0_hr": int(t0_hr),
                "t_end_hr": int(idx1),
                "oracle_outlet_rmse_bar": m_ora_outlet["rmse_bar"],
                "kalman_outlet_rmse_bar": m_kal_outlet["rmse_bar"],
                "oracle_outlet_r2": m_ora_outlet["r2"],
                "kalman_outlet_r2": m_kal_outlet["r2"],
                "abs_outlet_rmse_diff_bar": float(abs_rmse_diff_outlet),
                "trajectory_rmse_kalman_vs_oracle_outlet_bar": traj_diff_outlet_rmse,
                "oracle_inlet_rmse_bar": m_ora_inlet["rmse_bar"],
                "kalman_inlet_rmse_bar": m_kal_inlet["rmse_bar"],
                "trajectory_rmse_kalman_vs_oracle_inlet_bar": traj_diff_inlet_rmse,
            }
        )
        rolling_traces[int(t0_hr)] = {
            "t_hr": scada["t_hours"][idx0 : idx1 + 1],
            "p_outlet_ora": p_outlet_ora,
            "p_outlet_kal": p_outlet_kal,
            "truth_outlet": truth_outlet,
        }

    mean_ora_outlet = float(np.mean([w["oracle_outlet_rmse_bar"] for w in window_rows]))
    mean_kal_outlet = float(np.mean([w["kalman_outlet_rmse_bar"] for w in window_rows]))
    mean_abs_diff = float(np.mean([w["abs_outlet_rmse_diff_bar"] for w in window_rows]))
    max_abs_diff = float(np.max([w["abs_outlet_rmse_diff_bar"] for w in window_rows]))
    mean_traj_diff = float(np.mean([w["trajectory_rmse_kalman_vs_oracle_outlet_bar"] for w in window_rows]))
    max_traj_diff = float(np.max([w["trajectory_rmse_kalman_vs_oracle_outlet_bar"] for w in window_rows]))

    print(
        f"  Stage 4 Rolling 168h ({len(t0_list)} windows, mode={best_mode}): "
        f"Oracle Outlet RMSE={mean_ora_outlet:.4f} bar, Kalman Outlet RMSE={mean_kal_outlet:.4f} bar | "
        f"mean |dRMSE|={mean_abs_diff:.4f} bar, mean traj diff={mean_traj_diff:.4f} bar (max={max_traj_diff:.4f} bar)"
    )

    outlet_rmse_ok = st3_best_row["outlet"]["rmse_bar"] < 0.55
    outlet_r2_ok = st3_best_row["outlet"]["r2"] > 0.96
    kalman_diff_ok = (mean_abs_diff < 0.08) and (mean_traj_diff < 0.08)
    gate_pass = bool(outlet_rmse_ok and outlet_r2_ok and kalman_diff_ok)

    print(
        f"  -> Gate: 371h Outlet RMSE={st3_best_row['outlet']['rmse_bar']:.4f} bar (<0.55: {outlet_rmse_ok}), "
        f"R2={st3_best_row['outlet']['r2']:.4f} (>0.96: {outlet_r2_ok}), "
        f"Oracle-vs-Kalman 7d diff={mean_traj_diff:.4f} bar (<0.08: {kalman_diff_ok})"
    )

    report = {
        "dataset": "data/scada_transient_317h.csv",
        "n_hours": int(scada["n_rows"]),
        "calibration": {
            "steady_state_roughness": ss_cal,
            "geo_ols": geo_cal,
            "pde_calibrated": pde_cal,
            "applied_drift_policy": drift_policy,
        },
        "ablation_ladder": [st1_row, st2a_row, st2_row, st3a_row, st3b_row],
        "spatial_thermal_closure_comparison": {
            "pchip_instant": st3a_row,
            "pchip_damped_buried": st3b_row,
            "recommended_mode": best_mode,
        },
        "rolling_168h_kalman_vs_oracle": {
            "t0_hours": t0_list,
            "n_windows": len(t0_list),
            "thermal_mode_used": best_mode,
            "windows": window_rows,
            "mean_oracle_outlet_rmse_bar": mean_ora_outlet,
            "mean_kalman_outlet_rmse_bar": mean_kal_outlet,
            "mean_abs_outlet_rmse_diff_bar": mean_abs_diff,
            "max_abs_outlet_rmse_diff_bar": max_abs_diff,
            "mean_trajectory_diff_outlet_rmse_bar": mean_traj_diff,
            "max_trajectory_diff_outlet_rmse_bar": max_traj_diff,
        },
        "gates": {
            "calibrated_371h_outlet_rmse_bar": st3_best_row["outlet"]["rmse_bar"],
            "calibrated_371h_outlet_rmse_lt_0_55_bar": outlet_rmse_ok,
            "calibrated_371h_outlet_r2": st3_best_row["outlet"]["r2"],
            "calibrated_371h_outlet_r2_gt_0_96": outlet_r2_ok,
            "rolling_168h_mean_abs_rmse_diff_bar": mean_abs_diff,
            "rolling_168h_mean_traj_diff_bar": mean_traj_diff,
            "rolling_168h_oracle_vs_kalman_diff_lt_0_08_bar": kalman_diff_ok,
            "passed": gate_pass,
        },
    }
    plot_cache = {
        "scada": scada,
        "st1": st1_cache,
        "st2a": st2a_cache,
        "st2": st2_cache,
        "st3a": st3a_cache,
        "st3b": st3b_cache,
        "rolling_traces": rolling_traces,
    }
    return report, plot_cache


def plot_benchmark_4(report: Dict[str, Any], plot_cache: Dict[str, Any], out_dir: Path) -> Path:
    apply_journal_style()
    scada = plot_cache["scada"]
    t_hr = scada["t_hours"]
    ab = report["ablation_ladder"]
    ab_by_id = {r["stage"]: r for r in ab}
    roll = report["rolling_168h_kalman_vs_oracle"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), gridspec_kw={"hspace": 0.32, "wspace": 0.25})

    # (a) 371-hour Outlet pressure hindcast across ablation ladder
    ax = axes[0, 0]
    _panel_tag(ax, "a")
    ax.plot(t_hr, scada["P_out_barg"], color=PALETTE["truth"], lw=1.8, label="SCADA Truth (Outlet)")
    ax.plot(t_hr, plot_cache["st1"]["p_outlet_barg"], color=PALETTE["slate"], ls=":", lw=1.3, label=f"1. Raw Uncal. (RMSE={ab_by_id['1_uncalibrated_raw']['outlet']['rmse_bar']:.2f} bar)")
    ax.plot(t_hr, plot_cache["st2a"]["p_outlet_barg"], color=PALETTE["amber"], ls="-.", lw=1.35, label=f"2a. GEO OLS (RMSE={ab_by_id['2a_geo_ols_calibrated_const_T']['outlet']['rmse_bar']:.3f} bar)")
    ax.plot(t_hr, plot_cache["st2"]["p_outlet_barg"], color=PALETTE["purple"], ls="--", lw=1.4, label=f"2b. PDE Const T (RMSE={ab_by_id['2_calibrated_const_T']['outlet']['rmse_bar']:.3f} bar)")
    ax.plot(t_hr, plot_cache["st3a"]["p_outlet_barg"], color=PALETTE["blue"], lw=1.6, label=f"3a. Oracle Instant (RMSE={ab_by_id['3a_calibrated_oracle_T_pchip_instant']['outlet']['rmse_bar']:.3f} bar)")
    ax.plot(t_hr, plot_cache["st3b"]["p_outlet_barg"], color=PALETTE["teal"], ls="--", lw=1.6, label=f"3b. Oracle Buried (RMSE={ab_by_id['3b_calibrated_oracle_T_pchip_damped_buried']['outlet']['rmse_bar']:.3f} bar)")
    ax.set_xlabel("Elapsed Time [h]")
    ax.set_ylabel("Outlet Pressure [barg]")
    ax.set_title("371-Hour Open-Loop SCADA Hindcast Ablation")
    ax.legend(loc="lower left", fontsize=7.0)

    # (b) Ablation RMSE & P95 bar chart
    ax = axes[0, 1]
    _panel_tag(ax, "b")
    labels = ["1. Raw\nUncal.", "2a. GEO\nOLS", "2b. PDE\nConst T", "3a. Oracle\nInstant", "3b. Oracle\nBuried"]
    x = np.arange(len(ab))
    w = 0.25
    inlet_r = [r["inlet"]["rmse_bar"] for r in ab]
    outlet_r = [r["outlet"]["rmse_bar"] for r in ab]
    outlet_p95 = [r["outlet"]["p95_bar"] for r in ab]
    ax.bar(x - w, inlet_r, width=w, color=PALETTE["blue"], label="Inlet RMSE [bar]")
    ax.bar(x, outlet_r, width=w, color=PALETTE["teal"], label="Outlet RMSE [bar]")
    ax.bar(x + w, outlet_p95, width=w, color=PALETTE["amber"], alpha=0.85, label="Outlet P95 Error [bar]")
    ax.axhline(0.55, color="#dc2626", ls="--", lw=1.2, label="Outlet RMSE Gate (0.55 bar)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Pressure Error vs. SCADA [bar]")
    ax.set_title("Ablation Ladder Error Breakdown")
    ax.legend(loc="upper right", fontsize=7.6)

    # (c) Rolling 168 h Oracle vs Causal Kalman Outlet RMSE & difference
    ax = axes[1, 0]
    _panel_tag(ax, "c")
    df_w = pd.DataFrame(roll["windows"])
    ax.plot(df_w["t0_hr"], df_w["oracle_outlet_rmse_bar"], "o-", color=PALETTE["blue"], lw=1.8, label="Oracle SCADA $T(t)$ Outlet RMSE")
    ax.plot(df_w["t0_hr"], df_w["kalman_outlet_rmse_bar"], "s--", color=PALETTE["vermilion"], lw=1.8, label="Causal Kalman $\\hat{T}(t)$ Outlet RMSE")
    ax.set_xlabel("Forecast Origin $t_0$ [h] (168 h Look-Ahead Windows)")
    ax.set_ylabel("7-Day Window Outlet RMSE [bar]")
    ax.set_title("Rolling 168 h Windows: Oracle vs. Causal Kalman")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(df_w["t0_hr"], df_w["trajectory_rmse_kalman_vs_oracle_outlet_bar"], width=5.5, color=PALETTE["teal"], alpha=0.35, label="Traj. Diff RMSE [bar]")
    ax2.axhline(0.08, color="#dc2626", ls=":", lw=1.2, label="Diff Gate (0.08 bar)")
    ax2.set_ylabel(r"$\mathrm{RMSE}(P_{\mathrm{Kalman}} - P_{\mathrm{Oracle}})$ [bar]", color=PALETTE["teal"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.1)

    # (d) Thermodynamic vs Flow-Integrated Linepack Discrepancy
    ax = axes[1, 1]
    _panel_tag(ax, "d")
    ax.plot(t_hr, plot_cache["st2"]["lp_err_tonnes"], color=PALETTE["amber"], ls="-.", lw=1.4, label=f"Const T (max={ab_by_id['2_calibrated_const_T']['linepack_thermo_vs_flow_max_discrepancy_pct']:.3f}%)")
    ax.plot(t_hr, plot_cache["st3a"]["lp_err_tonnes"], color=PALETTE["blue"], lw=1.6, label=f"Oracle pchip_instant (max={ab_by_id['3a_calibrated_oracle_T_pchip_instant']['linepack_thermo_vs_flow_max_discrepancy_pct']:.3f}%)")
    ax.plot(t_hr, plot_cache["st3b"]["lp_err_tonnes"], color=PALETTE["teal"], lw=1.7, label=f"Oracle pchip_damped_buried (max={ab_by_id['3b_calibrated_oracle_T_pchip_damped_buried']['linepack_thermo_vs_flow_max_discrepancy_pct']:.3f}%)")
    ax.axhline(0.0, color="#0f172a", lw=0.8)
    ax.set_xlabel("Elapsed Time [h]")
    ax.set_ylabel(r"$\Delta M_{\mathrm{thermo}}(t) - \Delta M_{\mathrm{flow}}(t)$ [tonnes]")
    ax.set_title("Thermodynamic vs. Flow-Integrated Linepack Closure")
    ax.legend(loc="best", fontsize=7.6)

    out_path = out_dir / "fig04_scada_371h_ablation_and_kalman.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Benchmark 5: Two-Scale Thermal Generative & Probabilistic Fidelity
# ---------------------------------------------------------------------------

def _compute_thermal_series_stats(T_in_K: np.ndarray, T_out_K: np.ndarray) -> Dict[str, Any]:
    """Compute marginal stds, median daily spreads, P95 hourly slews, lag-0 corr, and PSD shares."""
    ti = np.asarray(T_in_K, dtype=np.float64)
    to = np.asarray(T_out_K, dtype=np.float64)

    n_days = len(ti) // 24
    spreads_in = [float(np.max(ti[d * 24 : (d + 1) * 24]) - np.min(ti[d * 24 : (d + 1) * 24])) for d in range(n_days)]
    spreads_out = [float(np.max(to[d * 24 : (d + 1) * 24]) - np.min(to[d * 24 : (d + 1) * 24])) for d in range(n_days)]

    slew_in = float(np.percentile(np.abs(np.diff(ti)), 95))
    slew_out = float(np.percentile(np.abs(np.diff(to)), 95))
    corr0 = float(np.corrcoef(ti, to)[0, 1])

    def _psd_shares(arr: np.ndarray) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        freqs, pxx = signal.periodogram(arr - np.mean(arr), fs=1.0, window="hann")
        pos = freqs > 0.0
        f_p = freqs[pos]
        p_p = pxx[pos]
        total_p = max(float(np.sum(p_p)), 1e-30)
        syn = float(np.sum(p_p[f_p < (1.0 / 36.0)]) / total_p)
        d24 = float(np.sum(p_p[(f_p >= (1.0 / 36.0)) & (f_p < (1.0 / 18.0))]) / total_p)
        d12 = float(np.sum(p_p[(f_p >= (1.0 / 18.0)) & (f_p < (1.0 / 9.0))]) / total_p)
        hf = float(np.sum(p_p[f_p >= (1.0 / 9.0)]) / total_p)
        return (
            {"synoptic": syn, "diurnal_24h": d24, "semidiurnal_12h": d12, "high_freq": hf},
            f_p,
            p_p / total_p,
        )

    psd_in, f_p, p_norm_in = _psd_shares(ti)
    psd_out, _, p_norm_out = _psd_shares(to)

    return {
        "std_inlet_K": float(np.std(ti, ddof=1)),
        "std_outlet_K": float(np.std(to, ddof=1)),
        "median_daily_spread_inlet_K": float(np.median(spreads_in)),
        "median_daily_spread_outlet_K": float(np.median(spreads_out)),
        "p95_hourly_slew_inlet_K_per_h": slew_in,
        "p95_hourly_slew_outlet_K_per_h": slew_out,
        "lag0_cross_corr": corr0,
        "psd_band_shares_inlet": psd_in,
        "psd_band_shares_outlet": psd_out,
        "_freqs": f_p,
        "_p_norm_inlet": p_norm_in,
        "_p_norm_outlet": p_norm_out,
    }


def _summarize_scalar_ensemble(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)),
        "p05": float(np.percentile(a, 5)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
    }


def run_benchmark_5_thermal_fidelity(
    assets: Dict[str, Any],
    n_ensemble: int = 200,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Benchmark 5: 200-member 371 h Two-Scale Thermal Generative ensemble +
    Days 10-15 out-of-sample Causal 3-State Kalman evaluation.
    """
    from engine.thermal_model import (
        KalmanThermalForecaster,
        TwoScaleThermalConfig,
        TwoScaleThermalModel,
        TwoScaleThermalParams,
    )

    print(f"\n[Benchmark 5] Two-Scale Thermal Generative ({n_ensemble}-member 371 h) & OOS Kalman Fidelity...")
    scada = load_transient_scada()
    emp = _compute_thermal_series_stats(scada["T_in_K"], scada["T_out_K"])

    # 1. 200-member synthetic 371 h ensemble (t = 0..370 h, 371 hourly points)
    model = TwoScaleThermalModel(TwoScaleThermalParams.default_trunkline())
    base_cfg = TwoScaleThermalConfig(
        t_end_hr=370.0,
        dt_hr=1.0,
        start_hour=0.0,
        steady_prefix_hr=0.0,
        stochastic_scale=1.0,
    )

    member_stats: List[Dict[str, Any]] = []
    ens_T_in = np.empty((n_ensemble, 371), dtype=np.float64)
    ens_T_out = np.empty((n_ensemble, 371), dtype=np.float64)
    all_inside_bounds = True

    for s in range(n_ensemble):
        cfg_s = TwoScaleThermalConfig(
            t_end_hr=base_cfg.t_end_hr,
            dt_hr=base_cfg.dt_hr,
            T_in_min_K=base_cfg.T_in_min_K,
            T_in_max_K=base_cfg.T_in_max_K,
            T_out_min_K=base_cfg.T_out_min_K,
            T_out_max_K=base_cfg.T_out_max_K,
            start_hour=base_cfg.start_hour,
            steady_prefix_hr=0.0,
            stochastic_scale=1.0,
            seed=1000 + s,
        )
        traj = model.generate(cfg_s)
        ti = traj.T_in_K[:371]
        to = traj.T_out_K[:371]
        ens_T_in[s] = ti
        ens_T_out[s] = to
        if not (
            np.all(ti > cfg_s.T_in_min_K) and np.all(ti < cfg_s.T_in_max_K)
            and np.all(to > cfg_s.T_out_min_K) and np.all(to < cfg_s.T_out_max_K)
        ):
            all_inside_bounds = False
        member_stats.append(_compute_thermal_series_stats(ti, to))

    # Steady-prefix zero-derivative verification
    hold_traj = model.generate(
        TwoScaleThermalConfig(t_end_hr=48.0, dt_hr=1.0, steady_prefix_hr=6.0, stochastic_scale=1.0, seed=42)
    )
    t_check_s = np.linspace(0.0, 6.0 * 3600.0, 121)
    max_hold_dT_dt = float(
        max(
            np.max(np.abs(hold_traj.T_in_func.derivative(1)(t_check_s))),
            np.max(np.abs(hold_traj.T_out_func.derivative(1)(t_check_s))),
        )
    )

    scalar_keys = [
        "std_inlet_K", "std_outlet_K",
        "median_daily_spread_inlet_K", "median_daily_spread_outlet_K",
        "p95_hourly_slew_inlet_K_per_h", "p95_hourly_slew_outlet_K_per_h",
        "lag0_cross_corr",
    ]
    ens_summary: Dict[str, Any] = {
        k: _summarize_scalar_ensemble([ms[k] for ms in member_stats]) for k in scalar_keys
    }
    for st_k in ("psd_band_shares_inlet", "psd_band_shares_outlet"):
        ens_summary[st_k] = {
            band: _summarize_scalar_ensemble([ms[st_k][band] for ms in member_stats])
            for band in ("synoptic", "diurnal_24h", "semidiurnal_12h", "high_freq")
        }
    ens_summary["strict_bounds_all_members"] = bool(all_inside_bounds)
    ens_summary["steady_prefix_max_abs_dT_dt_K_per_s"] = max_hold_dT_dt

    # 2. Days 10-15 Out-of-Sample Causal Kalman Evaluation (targets t in [240h, 370h])
    forecaster = KalmanThermalForecaster(TwoScaleThermalParams.default_trunkline())
    horizons = (1, 6, 24, 48, 168)
    t_hours = scada["t_hours"]
    T_in_sc = scada["T_in_K"]
    T_out_sc = scada["T_out_K"]

    # Strict causality verification at t0=200h
    kf_orig = forecaster.forecast_from_scada(t_hours, T_in_sc, T_out_sc, t0_hr=200.0, horizon_hr=168.0)
    T_in_mut = T_in_sc.copy()
    T_out_mut = T_out_sc.copy()
    T_in_mut[201:] += 45.0
    T_out_mut[201:] -= 35.0
    kf_mut = forecaster.forecast_from_scada(t_hours, T_in_mut, T_out_mut, t0_hr=200.0, horizon_hr=168.0)
    causality_max_diff = float(
        max(
            np.max(np.abs(kf_orig.T_in_mean_K - kf_mut.T_in_mean_K)),
            np.max(np.abs(kf_orig.T_out_mean_K - kf_mut.T_out_mean_K)),
        )
    )

    # Precompute causal forecasts for all unique origins needed by target window [240, 370]
    target_indices = list(range(240, 371))
    needed_origins = sorted({t_idx - h for t_idx in target_indices for h in horizons if t_idx - h >= 1})
    kf_cache: Dict[int, Any] = {}
    for orig in needed_origins:
        max_h = max(h for h in horizons if orig + h <= 370)
        kf_cache[orig] = forecaster.forecast_from_scada(
            t_hours, T_in_sc, T_out_sc,
            t0_hr=float(orig), horizon_hr=float(max_h), start_hour=0.0, confidence=0.90, include_oracle=False,
        )

    oos_by_h: Dict[str, Dict[str, Any]] = {}
    all_covs: List[float] = []
    for h in horizons:
        err_in, err_out = [], []
        cov_in, cov_out = [], []
        wid_in, wid_out = [], []
        for t_idx in target_indices:
            orig = t_idx - h
            kf = kf_cache[orig]
            # Index t_idx inside stitched forecast (hourly 0..orig+max_h)
            pos = int(np.argmin(np.abs(kf.t_hours - float(t_idx))))
            m_in = float(kf.T_in_mean_K[pos])
            m_out = float(kf.T_out_mean_K[pos])
            lo_in, hi_in = float(kf.T_in_lower_90_K[pos]), float(kf.T_in_upper_90_K[pos])
            lo_out, hi_out = float(kf.T_out_lower_90_K[pos]), float(kf.T_out_upper_90_K[pos])
            y_in, y_out = float(T_in_sc[t_idx]), float(T_out_sc[t_idx])

            err_in.append(m_in - y_in)
            err_out.append(m_out - y_out)
            cov_in.append(lo_in <= y_in <= hi_in)
            cov_out.append(lo_out <= y_out <= hi_out)
            wid_in.append(hi_in - lo_in)
            wid_out.append(hi_out - lo_out)

        ei = np.asarray(err_in)
        eo = np.asarray(err_out)
        ci_pct = float(np.mean(cov_in) * 100.0)
        co_pct = float(np.mean(cov_out) * 100.0)
        all_covs.extend([ci_pct, co_pct])
        oos_by_h[f"+{h}h"] = {
            "horizon_hr": int(h),
            "n_targets": len(target_indices),
            "inlet_rmse_K": float(np.sqrt(np.mean(ei ** 2))),
            "inlet_mae_K": float(np.mean(np.abs(ei))),
            "inlet_cov90_pct": ci_pct,
            "inlet_mean_width90_K": float(np.mean(wid_in)),
            "outlet_rmse_K": float(np.sqrt(np.mean(eo ** 2))),
            "outlet_mae_K": float(np.mean(np.abs(eo))),
            "outlet_cov90_pct": co_pct,
            "outlet_mean_width90_K": float(np.mean(wid_out)),
        }
        print(
            f"  OOS Days 10-15 +{h:3d}h | Inlet RMSE={oos_by_h[f'+{h}h']['inlet_rmse_K']:.3f} K (Cov90={ci_pct:.1f}%) | "
            f"Outlet RMSE={oos_by_h[f'+{h}h']['outlet_rmse_K']:.3f} K (Cov90={co_pct:.1f}%)"
        )

    mean_corr = ens_summary["lag0_cross_corr"]["mean"]
    mean_oos_cov = float(np.mean(all_covs))
    corr_ok = 0.51 <= mean_corr <= 0.71
    bounds_ok = bool(all_inside_bounds)
    hold_ok = max_hold_dT_dt < 1e-10
    causality_ok = causality_max_diff == 0.0
    cov_ok = 82.0 <= mean_oos_cov <= 98.0
    gate_pass = bool(corr_ok and bounds_ok and hold_ok and causality_ok and cov_ok)

    print(
        f"  -> Gate: lag-0 corr={mean_corr:.3f} (0.61+-0.10: {corr_ok}) | "
        f"bounds_100pct={bounds_ok} | causality_diff={causality_max_diff:.1e} | "
        f"mean OOS 90% PI cov={mean_oos_cov:.1f}% ([82,98]: {cov_ok})"
    )

    emp_clean = {k: v for k, v in emp.items() if not k.startswith("_")}
    report = {
        "n_ensemble": int(n_ensemble),
        "horizon_hr": 371,
        "empirical_scada": emp_clean,
        "synthetic_ensemble": ens_summary,
        "oos_days_10_15_kalman": {
            "evaluation_hours": [240, 370],
            "strict_causality_max_diff_K": causality_max_diff,
            "horizons_hr": list(horizons),
            "by_horizon": oos_by_h,
            "mean_cov90_pct": mean_oos_cov,
        },
        "gates": {
            "lag0_cross_corr_mean": mean_corr,
            "lag0_cross_corr_in_0_61_pm_0_10": corr_ok,
            "strict_bounds_100_pct": bounds_ok,
            "steady_prefix_dT_dt_lt_1e_10": hold_ok,
            "strict_causality_zero_leak": causality_ok,
            "oos_mean_cov90_pct": mean_oos_cov,
            "oos_90pct_pi_coverage_in_82_98_pct": cov_ok,
            "passed": gate_pass,
        },
    }
    plot_cache = {
        "scada": scada,
        "emp": emp,
        "ens_T_in": ens_T_in,
        "ens_T_out": ens_T_out,
        "member_stats": member_stats,
        "example_kf": kf_cache[202],
        "oos_by_h": oos_by_h,
    }
    return report, plot_cache


def plot_benchmark_5(report: Dict[str, Any], plot_cache: Dict[str, Any], out_dir: Path) -> Path:
    apply_journal_style()
    scada = plot_cache["scada"]
    t_hr = scada["t_hours"]
    emp = plot_cache["emp"]
    ens_in = plot_cache["ens_T_in"] - CELSIUS_TO_KELVIN
    ens_out = plot_cache["ens_T_out"] - CELSIUS_TO_KELVIN
    m_stats = plot_cache["member_stats"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), gridspec_kw={"hspace": 0.32, "wspace": 0.25})

    # (a) Synthetic ensemble envelope & sample draw vs SCADA truth
    ax = axes[0, 0]
    _panel_tag(ax, "a")
    q05_in, q95_in = np.percentile(ens_in, [5, 95], axis=0)
    q05_out, q95_out = np.percentile(ens_out, [5, 95], axis=0)
    ax.fill_between(t_hr, q05_in, q95_in, color=PALETTE["vermilion"], alpha=0.18, label="Inlet Synth. 90% Envelope")
    ax.plot(t_hr, ens_in[0], color=PALETTE["vermilion"], lw=1.0, alpha=0.80, label="Inlet Sample Draw")
    ax.plot(t_hr, scada["T_in_C"], color=PALETTE["truth"], lw=1.35, label="SCADA Truth (Inlet & Outlet)")
    ax.fill_between(t_hr, q05_out, q95_out, color=PALETTE["blue"], alpha=0.20, label="Outlet Synth. 90% Envelope")
    ax.plot(t_hr, ens_out[0], color=PALETTE["blue"], lw=1.0, alpha=0.80, label="Outlet Sample Draw")
    ax.plot(t_hr, scada["T_out_C"], color=PALETTE["truth"], lw=1.35)
    ax.set_xlabel("Elapsed Time [h]")
    ax.set_ylabel("Station Gas Temperature [$^\\circ$C]")
    ax.set_title(f"Two-Scale Thermal Ensemble ($M={report['n_ensemble']}$) vs. 371 h SCADA")
    ax.legend(ncol=2, fontsize=7.2, loc="center right")

    # (b) Normalized Power Spectral Density (SCADA vs Ensemble Mean)
    ax = axes[0, 1]
    _panel_tag(ax, "b")
    freqs = emp["_freqs"]
    ens_psd_inlet = np.mean([m["_p_norm_inlet"] for m in m_stats], axis=0)
    ens_psd_outlet = np.mean([m["_p_norm_outlet"] for m in m_stats], axis=0)
    ax.semilogy(freqs, np.maximum(emp["_p_norm_inlet"], 1e-6), color=PALETTE["truth"], lw=1.4, label="SCADA Inlet PSD")
    ax.semilogy(freqs, np.maximum(ens_psd_inlet, 1e-6), color=PALETTE["vermilion"], lw=1.8, ls="--", label="Ensemble Mean Inlet PSD")
    ax.semilogy(freqs, np.maximum(emp["_p_norm_outlet"], 1e-6), color=PALETTE["slate"], lw=1.2, alpha=0.75, label="SCADA Outlet PSD")
    ax.semilogy(freqs, np.maximum(ens_psd_outlet, 1e-6), color=PALETTE["blue"], lw=1.6, ls=":", label="Ensemble Mean Outlet PSD")
    ax.axvline(1.0 / 24.0, color=PALETTE["teal"], ls="--", lw=1.0, label="24 h ($1/24\\,\\mathrm{h}^{-1}$)")
    ax.axvline(1.0 / 12.0, color=PALETTE["amber"], ls="--", lw=1.0, label="12 h ($1/12\\,\\mathrm{h}^{-1}$)")
    ax.set_xlim(0.0, 0.25)
    ax.set_xlabel("Frequency [cycles / hour]")
    ax.set_ylabel("Normalized Spectral Power")
    ax.set_title("Spectral Fidelity (Synoptic + 24 h + 12 h Harmonics)")
    ax.legend(ncol=2, fontsize=7.2, loc="upper right")

    # (c) Generative statistical fidelity scorecard
    ax = axes[1, 0]
    _panel_tag(ax, "c")
    metrics_cfg = [
        ("std_inlet_K", "Inlet $\\sigma$ [K]"),
        ("std_outlet_K", "Outlet $\\sigma$ [K]"),
        ("median_daily_spread_inlet_K", "Inlet Daily\nSpread [K]"),
        ("median_daily_spread_outlet_K", "Outlet Daily\nSpread [K]"),
        ("p95_hourly_slew_inlet_K_per_h", "Inlet P95\nSlew [K/h]"),
        ("lag0_cross_corr", "Lag-0 Corr\n$r(\\mathrm{Inlet,Outlet})$"),
    ]
    x = np.arange(len(metrics_cfg))
    emp_vals = [report["empirical_scada"][k] for k, _ in metrics_cfg]
    ens_means = [report["synthetic_ensemble"][k]["mean"] for k, _ in metrics_cfg]
    ens_lo = [ens_means[i] - report["synthetic_ensemble"][k]["p05"] for i, (k, _) in enumerate(metrics_cfg)]
    ens_hi = [report["synthetic_ensemble"][k]["p95"] - ens_means[i] for i, (k, _) in enumerate(metrics_cfg)]
    ax.bar(x - 0.18, emp_vals, width=0.34, color=PALETTE["truth"], alpha=0.88, label="SCADA Empirical")
    ax.bar(x + 0.18, ens_means, width=0.34, color=PALETTE["blue"], alpha=0.88, yerr=[ens_lo, ens_hi], capsize=3.5, label="Ensemble Mean (5-95%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_cfg], fontsize=7.6)
    ax.set_ylabel("Metric Value")
    ax.set_title("Generative Statistical Fidelity Scorecard")
    ax.legend(loc="upper right", fontsize=7.8)

    # (d) Days 10-15 OOS Causal Kalman RMSE & 90% PI Coverage across horizons
    ax = axes[1, 1]
    _panel_tag(ax, "d")
    oos = report["oos_days_10_15_kalman"]["by_horizon"]
    hs = report["oos_days_10_15_kalman"]["horizons_hr"]
    x_h = np.arange(len(hs))
    inlet_rmse = [oos[f"+{h}h"]["inlet_rmse_K"] for h in hs]
    outlet_rmse = [oos[f"+{h}h"]["outlet_rmse_K"] for h in hs]
    inlet_cov = [oos[f"+{h}h"]["inlet_cov90_pct"] for h in hs]
    outlet_cov = [oos[f"+{h}h"]["outlet_cov90_pct"] for h in hs]

    ax.plot(x_h, inlet_rmse, "o-", color=PALETTE["vermilion"], lw=1.9, label="Inlet OOS RMSE [K]")
    ax.plot(x_h, outlet_rmse, "s-", color=PALETTE["blue"], lw=1.9, label="Outlet OOS RMSE [K]")
    ax.set_xticks(x_h)
    ax.set_xticklabels([f"+{h}h" for h in hs])
    ax.set_xlabel("Forecast Lead Horizon")
    ax.set_ylabel("Out-of-Sample RMSE [K]")
    ax.set_title("Days 10–15 OOS Causal Kalman Skill & 90% PI Coverage")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.axhspan(82.0, 98.0, color=PALETTE["teal"], alpha=0.12, label="Target 90% PI Band [82–98%]")
    ax2.plot(x_h, inlet_cov, "^--", color=PALETTE["amber"], lw=1.6, label="Inlet 90% PI Cov. [%]")
    ax2.plot(x_h, outlet_cov, "D--", color=PALETTE["teal"], lw=1.6, label="Outlet 90% PI Cov. [%]")
    ax2.set_ylim(50.0, 105.0)
    ax2.set_ylabel("Empirical 90% PI Coverage [%]", color=PALETTE["teal"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.0)

    out_path = out_dir / "fig05_thermal_generative_and_kalman_fidelity.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="PipeTwin-450 v4 Engine V&V Benchmark Suite")
    parser.add_argument("--only", type=str, default="1,2,3,4,5", help="Comma-separated benchmark numbers to run")
    parser.add_argument("--update", action="store_true", help="Load existing report JSON and update only selected benchmarks")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()

    selected = {int(s.strip()) for s in args.only.split(",") if s.strip()}
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    t_all0 = time.perf_counter()
    assets = load_base_assets()
    warmup_engine_jit(assets)

    from engine.properties import audit_elevation_survey

    if args.update and args.report.exists():
        with args.report.open("r", encoding="utf-8") as fh:
            report: Dict[str, Any] = json.load(fh)
        report.setdefault("metadata", {})["updated_utc"] = datetime.now(timezone.utc).isoformat()
        report.setdefault("gate_summary", {})
        report.setdefault("figures", [])
    else:
        elev_audit = audit_elevation_survey()
        elev_p = Path(str(elev_audit.get("elevation_file", "")))
        if elev_p.is_absolute() and elev_p.is_relative_to(REPO_ROOT):
            elev_audit["elevation_file"] = str(elev_p.relative_to(REPO_ROOT))
        report = {
            "metadata": {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "spec_version": "v4",
                "repo_root": ".",
                "python_version": platform.python_version(),
                "coolprop_version": CoolProp.__version__,
                "scipy_version": scipy.__version__,
                "numba_version": numba.__version__,
                "cpu_count": int(cpu_count()),
                "elevation_survey_audit": elev_audit,
            },
            "gate_summary": {},
            "figures": [],
        }

    def _register_figure(fig_path: Path) -> None:
        rel = str(fig_path.relative_to(REPO_ROOT))
        if rel not in report["figures"]:
            report["figures"].append(rel)
        report["figures"] = sorted(report["figures"])

    def _save_report() -> None:
        report["metadata"]["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
        report["overall_gates_passed"] = bool(report["gate_summary"]) and all(
            bool(v.get("passed", False)) for v in report["gate_summary"].values()
        )
        with args.report.open("w", encoding="utf-8") as fh:
            json.dump(_to_json_safe(report), fh, indent=2)

    if 1 in selected:
        b1, c1 = run_benchmark_1_grid_convergence(assets)
        f1 = plot_benchmark_1(b1, c1, args.figures_dir)
        report["benchmark_1_grid_convergence"] = b1
        report["gate_summary"]["benchmark_1_grid_convergence"] = b1["gates"]
        _register_figure(f1)
        _save_report()

    if 2 in selected:
        b2, c2 = run_benchmark_2_solver_scaling(assets)
        f2 = plot_benchmark_2(b2, c2, args.figures_dir)
        report["benchmark_2_solver_scaling"] = b2
        report["gate_summary"]["benchmark_2_solver_scaling"] = b2["gates"]
        _register_figure(f2)
        _save_report()

    if 3 in selected:
        b3, c3 = run_benchmark_3_pvt_resolution(assets)
        f3 = plot_benchmark_3(b3, c3, args.figures_dir)
        report["benchmark_3_pvt_resolution"] = b3
        report["gate_summary"]["benchmark_3_pvt_resolution"] = b3["gates"]
        _register_figure(f3)
        _save_report()

    if 4 in selected:
        b4, c4 = run_benchmark_4_scada_hindcast(assets)
        f4 = plot_benchmark_4(b4, c4, args.figures_dir)
        report["benchmark_4_scada_hindcast"] = b4
        report["gate_summary"]["benchmark_4_scada_hindcast"] = b4["gates"]
        _register_figure(f4)
        _save_report()

    if 5 in selected:
        b5, c5 = run_benchmark_5_thermal_fidelity(assets)
        f5 = plot_benchmark_5(b5, c5, args.figures_dir)
        report["benchmark_5_thermal_fidelity"] = b5
        report["gate_summary"]["benchmark_5_thermal_fidelity"] = b5["gates"]
        _register_figure(f5)
        _save_report()

    print(f"\nSaved V&V report -> {args.report} (overall_gates_passed={report['overall_gates_passed']})")


if __name__ == "__main__":
    main()

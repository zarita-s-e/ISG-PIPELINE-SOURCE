"""

This module determines the optimal capacitance multiplier (k_c) and constant flow
meter drift by calibrating theoretical thermodynamic linepack changes against
measured Distributed Control System (DCS) boundary flow integrals.

Context & Reciprocal k_c Convention:
Theoretical linepack (M_th) integrates real-gas density over nominal pipe volume.
In the transient simulation engine (`engine/transient_kernels.py` & `engine/simulation.py`),
the capacitance and linepack are scaled by `k_c_engine`:
    ΔM_model(t) = k_c_engine * ΔM_th(t) ≈ ΔM_DCS(t) - 3600 * eps_drift_engine * t_hr

Ordinary Least Squares (OLS) regresses the theoretical linepack change on the
metered DCS cumulative flow change and elapsed time:
    ΔM_th(t) ≈ k_c_ols * ΔM_DCS(t) + b * t_hr

Comparing both identities gives the exact reciprocal conversion between the OLS
regression slope and the engine capacitance multiplier:
    k_c_engine = 1.0 / k_c_ols
    eps_drift_engine [kg/s] = -b / (3600.0 * k_c_ols) = -k_c_engine * b / 3600.0
    eps_inlet [kg/s]        = -b / 3600.0  (raw OLS-frame drift rate)

Both `k_c_ols` (also exposed under legacy alias `kc_mean`) and `k_c_engine` are
reported in all returned dictionaries, console outputs, and Plotly HTML diagnostics.
===============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import plot
import json
import os

# ==================================================================================
# HELPER FUNCTIONS (extracted to utils.py and pvt_helpers.py)
# ==================================================================================
from engine.utils import r_squared, rmse
from engine.pvt_helpers import (
    ATMOSPHERIC_PRESSURE_BAR,
    load_density_interpolator,
    compute_density,
)
from engine.properties import temperature_profile

# ==================================================================================
# MODEL FITTING
# ==================================================================================

def fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours):
    """
    Fits a linear model to calibrate the theoretical linepack against DCS data.
    
    Mathematical Formulation:
    We seek OLS coefficients [k_c_ols, b] minimizing sum of squared residuals:
        min Σ (ΔM_th,i - (k_c_ols * ΔM_dcs,i + b * t_i))^2

    Because the physics engine scales capacitance and linepack as
    ``ΔM_model = k_c_engine * ΔM_th ≈ ΔM_dcs - 3600 * eps_drift_engine * t``,
    the engine capacitance multiplier is the exact reciprocal:
        k_c_engine = 1.0 / k_c_ols
        eps_drift_engine = -b / (3600.0 * k_c_ols)

    Parameters
    ----------
    delta_M_dcs : np.ndarray
        Array of cumulative mass changes integrated from DCS boundary flow meters [kg].
    delta_M_th : np.ndarray
        Array of theoretical mass changes derived from DCS pressure/temperature sensors [kg].
    time_hours : np.ndarray
        Array of elapsed time for each data point [hours].

    Returns
    -------
    dict
        Dictionary containing both ``k_c_ols`` (and backward-compatible alias
        ``kc_mean``) and ``k_c_engine`` (= ``1 / k_c_ols``), OLS and engine-frame
        drift estimates, statistical metrics (R², RMSE), and predicted trajectory.
    """
    # Slice from 1 to None to skip the initial t=0 condition (which is strictly 0)
    idx = slice(1, None)

    # Design matrix: [ΔM_dcs, t]
    X = np.column_stack([
        delta_M_dcs[idx],
        time_hours[idx],
    ])
    
    # Observation vector: theoretical mass change
    y = delta_M_th[idx]

    # Ordinary Least Squares solver
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    kc_ols = float(beta[0])
    b_drift_kg_per_h = float(beta[1])
    kc_engine = float(1.0 / kc_ols) if abs(kc_ols) > 1e-12 else float("nan")

    # Reconstruct the prediction for plotting and metrics
    pred = np.zeros_like(delta_M_th, dtype=float)
    pred[idx] = kc_ols * delta_M_dcs[idx] + b_drift_kg_per_h * time_hours[idx]

    drift_tonnes_per_day = b_drift_kg_per_h * 24.0 / 1e3
    
    # Raw OLS-frame drift rate (preserved for backward compatibility)
    eps_inlet_kg_per_s = float(-b_drift_kg_per_h / 3600.0)
    # Engine-frame inlet drift matching k_c_engine * ΔM_th = ΔM_dcs - 3600 * eps_drift_engine * t
    drift_engine_kg_per_h = (
        float(b_drift_kg_per_h / kc_ols) if abs(kc_ols) > 1e-12 else float("nan")
    )
    eps_drift_engine_kg_per_s = (
        float(-b_drift_kg_per_h / (3600.0 * kc_ols)) if abs(kc_ols) > 1e-12 else float("nan")
    )

    return {
        'name': 'Calibrated (Mean k_c) + Drift',
        'id': 'calibrated',
        'kc_mean': kc_ols,
        'k_c_ols': kc_ols,
        'k_c_engine': kc_engine,
        'drift_kg_per_h': b_drift_kg_per_h,
        'drift_engine_kg_per_h': drift_engine_kg_per_h,
        'eps_inlet_kg_per_s': eps_inlet_kg_per_s,
        'eps_drift_engine_kg_per_s': eps_drift_engine_kg_per_s,
        'params': {
            'k_c (OLS)': kc_ols,
            'k_c (engine)': kc_engine,
            'k_c (mean)': kc_ols,
            'drift [kg/h]': b_drift_kg_per_h,
            'drift [t/day]': drift_tonnes_per_day,
            'eps_inlet [kg/s]': eps_inlet_kg_per_s,
            'eps_drift_engine [kg/s]': eps_drift_engine_kg_per_s,
        },
        'prediction': pred,
        'r2': r_squared(y, pred[idx]),
        'rmse': rmse(y, pred[idx]),
    }

# ==================================================================================
# CALIBRATION WORKFLOW API
# ==================================================================================

def run_geo_calibration(
    df,
    pipeline_config,
    npz_path,
    callback=None,
    pressure_unit: str = "barg",
):
    """
    Executes the full pipeline capacitance calibration workflow from a raw dataset.

    This function is designed to be invoked by programmatic workflows and CLI
    calibration benchmarks. It converts station pressures according to
    ``pressure_unit`` (default ``"barg"``, adding the ``+1.01325 bar`` atmospheric
    offset), evaluates theoretical thermodynamic linepack using pre-computed PVT
    tables, integrates DCS mass flow to find observed linepack change, fits both
    ``k_c_ols`` and ``k_c_engine = 1 / k_c_ols``, and generates an interactive
    Plotly HTML report.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw dataset containing chronologically ordered DCS tags:
        ``'TIME_H'`` (elapsed hours) or ``'DATE'``, plus ``'INLET Q'``,
        ``'OUTLET Q'``, ``'INLET P'``, ``'OUTLET P'``, ``'INLET T'``, ``'OUTLET T'``.
        Trailing/leading whitespace in column names is stripped automatically.
    pipeline_config : dict
        Pipeline physical parameters (``length``, ``diameter``, optional ``n_segments``).
    npz_path : str or Path
        Path to the `.npz` file containing the PVT lookup tables.
    callback : callable, optional
        Optional logging callback receiving progress messages as strings.
    pressure_unit : {"barg", "bara"}, optional
        Unit of ``INLET P`` and ``OUTLET P`` columns in ``df``. Defaults to
        ``"barg"`` (gauge bar, standard plant SCADA convention), adding the
        ``+1.01325 bar`` atmospheric offset prior to Weymouth P² interpolation
        and PVT density evaluation.

    Returns
    -------
    dict
        Dictionary containing ``'calibrated'`` model results (including both
        ``k_c_ols`` / ``kc_mean`` and ``k_c_engine``) and ``'html_path'``.
    """
    unit_norm = str(pressure_unit).strip().lower()
    if unit_norm not in {"barg", "bara"}:
        raise ValueError(
            f"Unsupported pressure_unit '{pressure_unit}'. Expected 'barg' or 'bara'."
        )

    if callback: callback("Initializing calibration...")

    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip()
    
    PIPE_AREA = np.pi / 4.0 * pipeline_config['diameter']**2
    PIPE_VOLUME = PIPE_AREA * pipeline_config['length']
    
    n = len(df_clean)

    # Standard columns expected
    q_in = np.asarray(df_clean['INLET Q'].values, dtype=np.float64)
    q_out = np.asarray(df_clean['OUTLET Q'].values, dtype=np.float64)
    p_in = np.asarray(df_clean['INLET P'].values, dtype=np.float64)
    p_out = np.asarray(df_clean['OUTLET P'].values, dtype=np.float64)
    t_in = np.asarray(df_clean['INLET T'].values, dtype=np.float64)
    t_out = np.asarray(df_clean['OUTLET T'].values, dtype=np.float64)

    net_flow = q_in - q_out
    col_upper = {c.upper(): c for c in df_clean.columns}
    if 'TIME_H' in col_upper or 'T_HOURS' in col_upper or 'ELAPSED_H' in col_upper:
        tcol = col_upper.get('TIME_H') or col_upper.get('T_HOURS') or col_upper.get('ELAPSED_H')
        raw_t = pd.to_numeric(df_clean[tcol], errors='coerce').to_numpy(dtype=np.float64)
        if np.all(np.isfinite(raw_t)) and n >= 2 and np.all(np.diff(raw_t) > 0.0):
            time_hours = raw_t - raw_t[0]
        else:
            time_hours = np.arange(n, dtype=np.float64)
        dates = time_hours
    elif 'DATE' in col_upper:
        dcol = col_upper['DATE']
        dates = df_clean[dcol].values
        try:
            if pd.api.types.is_numeric_dtype(df_clean[dcol]):
                raw_t = pd.to_numeric(df_clean[dcol], errors='coerce').to_numpy(dtype=np.float64)
                time_hours = raw_t - raw_t[0] if np.all(np.isfinite(raw_t)) else np.arange(n, dtype=np.float64)
            else:
                dt_series = pd.to_datetime(df_clean[dcol])
                elapsed_h = ((dt_series - dt_series.iloc[0]).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)
                if np.all(np.isfinite(elapsed_h)) and n >= 2 and np.all(np.diff(elapsed_h) > 0.0):
                    time_hours = elapsed_h
                else:
                    time_hours = np.arange(n, dtype=np.float64)
        except Exception:
            time_hours = np.arange(n, dtype=np.float64)
    else:
        time_hours = np.arange(n, dtype=np.float64)
        dates = time_hours
    
    if callback: callback("Integrating volume and theoretical mass...")
    rho_interp = load_density_interpolator(npz_path)
    
    # 1. Integrate the raw flow meters (trapezoidal rule)
    delta_M_dcs = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        dt_sec = (time_hours[i] - time_hours[i - 1]) * 3600.0
        delta_M_dcs[i] = delta_M_dcs[i - 1] + 0.5 * (net_flow[i - 1] + net_flow[i]) * dt_sec
        
    if callback: callback("Discretizing and evaluating spatial PVT grids...")
    
    # Define computational segments for high-resolution integration
    N_SEG = pipeline_config.get('n_segments', 50)
    dx = pipeline_config['length'] / N_SEG
    x_centers = np.linspace(dx/2, pipeline_config['length'] - dx/2, N_SEG)
    s_centers = (x_centers / pipeline_config['length']).reshape(1, -1)
    
    # Convert gauge pressures to absolute bar prior to Weymouth P^2 profile interpolation
    if unit_norm == "barg":
        p_in_abs = p_in + ATMOSPHERIC_PRESSURE_BAR
        p_out_abs = p_out + ATMOSPHERIC_PRESSURE_BAR
    else:
        p_in_abs = p_in
        p_out_abs = p_out

    # Non-linear absolute Pressure Profile (P_abs^2 is linear with distance)
    p_in_sq = (p_in_abs**2).reshape(-1, 1)
    p_out_sq = (p_out_abs**2).reshape(-1, 1)
    P_grid_bara = np.sqrt(p_in_sq - s_centers * (p_in_sq - p_out_sq))
    
    # Non-linear Temperature Profile (using PCHIP learned boundary layers)
    T_grid = temperature_profile(
        x_centers, 0.0, pipeline_config['length'], 
        t_in.reshape(-1, 1), t_out.reshape(-1, 1)
    )
    
    # Compute thermodynamic density for every segment at every time step
    rho_1d = compute_density(rho_interp, P_grid_bara.ravel(), T_grid.ravel(), unit="bara")
    rho_grid = rho_1d.reshape(n, N_SEG)
    
    # Integrate mass across all spatial segments
    M_total = np.sum(rho_grid * (PIPE_AREA * dx), axis=1)
    delta_M_th = M_total - M_total[0]
    
    if callback: callback("Fitting calibrated model...")

    model = fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)
    model['pressure_unit'] = unit_norm

    models = {
        'calibrated': model,
    }

    if callback: callback("Generating Plotly HTML report...")

    # Generate interactive visualization
    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.50, 0.25, 0.25],
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=[
            "Cumulative Linepack Change — Theoretical vs. Calibrated (from DCS)",
            "Residuals (Theoretical − Calibrated)",
            f"Calibrated k_c (k_c_OLS = {model['k_c_ols']:.4f} | k_c_engine = 1/k_c_OLS = {model['k_c_engine']:.4f})"
        ]
    )

    clr_dcs = '#00e5ff'
    clr_cal = '#69f0ae'
    clr_eng = '#ffca28'
    clr_th  = 'rgba(255,255,255,0.25)'

    num_dates = dates

    # Top panel: Linepack comparison
    fig.add_trace(go.Scatter(x=num_dates, y=delta_M_th/1e3, mode='lines', name='ΔM (Theoretical)', line=dict(color=clr_th, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=num_dates, y=delta_M_dcs/1e3, mode='lines', name='ΔM (DCS, raw)', line=dict(color=clr_dcs, width=1, dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=num_dates, y=model['prediction']/1e3, mode='lines', name=f"Calibrated (R²={model['r2']:.3f})", line=dict(color=clr_cal, width=2.6)), row=1, col=1)

    # Middle panel: Residuals
    fig.add_trace(go.Scatter(x=num_dates, y=(delta_M_th - model['prediction'])/1e3, mode='lines', name='Residual', line=dict(color=clr_cal, width=1.4)), row=2, col=1)
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1, row=2, col=1)

    # Bottom panel: Both k_c_ols and k_c_engine over time
    fig.add_trace(go.Scatter(
        x=num_dates,
        y=np.full_like(time_hours, float(model['k_c_ols']), dtype=float),
        mode='lines',
        name=f"k_c_OLS ({model['k_c_ols']:.4f})",
        line=dict(color=clr_cal, width=2)
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=num_dates,
        y=np.full_like(time_hours, float(model['k_c_engine']), dtype=float),
        mode='lines',
        name=f"k_c_engine = 1/k_c_OLS ({model['k_c_engine']:.4f})",
        line=dict(color=clr_eng, width=2, dash='dash')
    ), row=3, col=1)

    fig.update_layout(
        title=dict(
            text=(
                f"GEO Calibration — k<sub>c,OLS</sub>={model['k_c_ols']:.4f}, "
                f"k<sub>c,engine</sub>={model['k_c_engine']:.4f} & Drift ({unit_norm})"
            ),
            x=0.5,
            font=dict(size=20, family='monospace', color='white'),
        ),
        font=dict(family='monospace', size=12, color='white'),
        paper_bgcolor='rgb(10, 10, 10)',
        plot_bgcolor='rgb(18, 18, 18)',
        height=900,
        margin=dict(l=60, r=60, t=100, b=40),
        hovermode='x unified',
    )

    ax = dict(gridcolor='rgba(255,255,255,0.06)', zerolinecolor='rgba(255,255,255,0.12)', tickfont=dict(size=11, family='monospace', color='#bbb'))
    fig.update_yaxes(title_text='Cumulative ΔM [tonnes]', row=1, col=1, **ax)
    fig.update_yaxes(title_text='Residual [tonnes]', row=2, col=1, **ax)
    fig.update_yaxes(title_text='k<sub>c</sub> (OLS / engine)', row=3, col=1, **ax)

    output_html = str(Path(npz_path).parent / "geo_kc_calibration_result.html")
    plot(fig, filename=output_html, auto_open=False, config=dict(displayModeBar=True, displaylogo=False), include_plotlyjs=True)

    models['html_path'] = output_html

    if callback: callback("Done.")
    return models

if __name__ == "__main__":
    # Standalone execution
    from pathlib import Path
    SCRIPT_DIR = Path(__file__).resolve().parent
    df = pd.read_csv(SCRIPT_DIR.parent / "data" / "scada_transient_317h.csv")
    df.columns = df.columns.str.strip()
    pipeline_config = {'length': 450085.0, 'diameter': 1.2192}
    npz_path = SCRIPT_DIR.parent / "lookup_tables" / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
    models = run_geo_calibration(df, pipeline_config, str(npz_path), pressure_unit="barg")
    m = models['calibrated']
    print(
        f"Calibration finished. k_c_ols={m['k_c_ols']:.4f}, k_c_engine={m['k_c_engine']:.4f}, "
        f"drift_kg_per_h={m['drift_kg_per_h']:.2f}, eps_inlet={m['eps_inlet_kg_per_s']:.4f} kg/s, "
        f"eps_drift_engine={m['eps_drift_engine_kg_per_s']:.4f} kg/s, R2={m['r2']:.4f}"
    )

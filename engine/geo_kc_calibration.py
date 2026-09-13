"""

This module determines the optimal capacitance multiplier (k_c) by calibrating 
theoretical linepack changes against measured Distributed Control System (DCS) data.

Context:
Theoretical linepack (M) calculations rely on integrating the gas density over 
the pipeline volume. However, geometric uncertainties, dead volumes, sensor drift,
and simplified temperature profiles cause the theoretical model to diverge from 
reality over long durations.

We define a correction factor, k_c, such that:
    ΔM_model(t) = k_c * ΔM_th(t) + b * t
Where 'b' represents a constant drift (e.g., compounding sensor measurement bias).
By solving this using Ordinary Least Squares (OLS), we anchor the simulation 
to physical reality, preventing mass-balance violations.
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
from engine.utils import encode_logo_to_base64, r_squared, rmse
from engine.pvt_helpers import load_density_interpolator, compute_density
from engine.properties import temperature_profile

# ==================================================================================
# MODEL FITTING
# ==================================================================================

def fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours):
    """
    Fits a linear model to calibrate the theoretical linepack against DCS data.
    
    Mathematical Formulation:
    We seek coefficients [k_c, b] that minimize the sum of squared residuals:
        min Σ (ΔM_th,i - (k_c * ΔM_dcs,i + b * t_i))^2
        
    This is solved via a closed-form least-squares pseudo-inverse, which is 
    computationally efficient and robust against local minima.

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
        A dictionary containing the fitted coefficients, statistical metrics (R², RMSE),
        and the predicted model trajectory.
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

    kc = float(beta[0])
    b_drift_kg_per_h = float(beta[1])

    # Reconstruct the prediction for plotting and metrics
    pred = np.zeros_like(delta_M_th, dtype=float)
    pred[idx] = kc * delta_M_dcs[idx] + b_drift_kg_per_h * time_hours[idx]

    drift_tonnes_per_day = b_drift_kg_per_h * 24 / 1e3
    
    # eps_inlet represents an equivalent constant flow leak or injection error
    eps_inlet_kg_per_s = -b_drift_kg_per_h / 3600.0

    return {
        'name': 'Calibrated (Mean k_c) + Drift',
        'id': 'calibrated',
        'kc_mean': kc,
        'drift_kg_per_h': b_drift_kg_per_h,
        'eps_inlet_kg_per_s': float(eps_inlet_kg_per_s),
        'params': {
            'k_c (mean)': kc,
            'drift [kg/h]': b_drift_kg_per_h,
            'drift [t/day]': drift_tonnes_per_day,
            'eps_inlet [kg/s]': eps_inlet_kg_per_s,
        },
        'prediction': pred,
        'r2': r_squared(y, pred[idx]),
        'rmse': rmse(y, pred[idx]),
    }

# ==================================================================================
# API EXPOSED FOR GUI
# ==================================================================================

def run_geo_calibration_gui(df, pipeline_config, npz_path, callback=None):
    """
    Executes the full pipeline capacitance calibration workflow from a raw dataset.

    This function is designed to be invoked by the graphical user interface. It 
    calculates theoretical linepack using pre-computed thermodynamic tables, integrates 
    DCS mass flow to find the observed linepack change, fits the k_c model, and 
    generates an interactive Plotly HTML report.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw dataset containing chronologically ordered DCS tags:
        'INLET Q', 'OUTLET Q', 'INLET P', 'OUTLET P', 'INLET T', 'OUTLET T'.
    pipeline_config : dict
        Pipeline physical parameters (length, diameter).
    npz_path : str or Path
        Path to the `.npz` file containing the PVT lookup tables.

    callback : callable, optional
        A function to pipe string logs back to the GUI thread.

    Returns
    -------
    dict
        Dictionary containing the calibration results and the filepath to the HTML report.
    """
    if callback: callback("Initializing calibration...")
    
    PIPE_AREA = np.pi / 4.0 * pipeline_config['diameter']**2
    PIPE_VOLUME = PIPE_AREA * pipeline_config['length']
    
    dates = df['DATE'].values
    n = len(df)
    
    # Standard columns expected
    q_in = df['INLET Q'].values
    q_out = df['OUTLET Q'].values
    p_in = df['INLET P'].values
    p_out = df['OUTLET P'].values
    t_in = df['INLET T'].values
    t_out = df['OUTLET T'].values
    
    P_avg = (p_in + p_out) / 2.0
    T_avg = (t_in + t_out) / 2.0
    net_flow = q_in - q_out
    time_hours = np.arange(n, dtype=float)
    dP_dt = np.gradient(P_avg, time_hours)
    
    if callback: callback("Integrating volume and theoretical mass...")
    rho_interp = load_density_interpolator(npz_path)
    
    # 1. Integrate the raw flow meters (trapezoidal rule)
    delta_M_dcs = np.zeros(n)
    for i in range(1, n):
        delta_M_dcs[i] = delta_M_dcs[i - 1] + 0.5 * (net_flow[i - 1] + net_flow[i]) * 3600.0
        
    if callback: callback("Discretizing and evaluating spatial PVT grids...")
    
    # Define computational segments for high-resolution integration
    N_SEG = pipeline_config.get('n_segments', 50)
    dx = pipeline_config['length'] / N_SEG
    x_centers = np.linspace(dx/2, pipeline_config['length'] - dx/2, N_SEG)
    s_centers = (x_centers / pipeline_config['length']).reshape(1, -1)
    
    # Non-linear Pressure Profile (P^2 is linear with distance)
    p_in_sq = (p_in**2).reshape(-1, 1)
    p_out_sq = (p_out**2).reshape(-1, 1)
    P_grid = np.sqrt(p_in_sq - s_centers * (p_in_sq - p_out_sq))
    
    # Non-linear Temperature Profile (using PCHIP learned boundary layers)
    T_grid = temperature_profile(
        x_centers, 0.0, pipeline_config['length'], 
        t_in.reshape(-1, 1), t_out.reshape(-1, 1)
    )
    
    # Compute thermodynamic density for every segment at every time step
    rho_1d = compute_density(rho_interp, P_grid.ravel(), T_grid.ravel())
    rho_grid = rho_1d.reshape(n, N_SEG)
    
    # Integrate mass across all spatial segments
    M_total = np.sum(rho_grid * (PIPE_AREA * dx), axis=1)
    delta_M_th = M_total - M_total[0]
    
    if callback: callback("Fitting calibrated model...")

    model = fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)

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
            "Calibrated Mean k_c"
        ]
    )

    clr_dcs = '#00e5ff'
    clr_cal = '#69f0ae'
    clr_th  = 'rgba(255,255,255,0.25)'

    num_dates = dates

    # Top panel: Linepack comparison
    fig.add_trace(go.Scatter(x=num_dates, y=delta_M_th/1e3, mode='lines', name='ΔM (Theoretical)', line=dict(color=clr_th, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=num_dates, y=delta_M_dcs/1e3, mode='lines', name='ΔM (DCS, raw)', line=dict(color=clr_dcs, width=1, dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=num_dates, y=model['prediction']/1e3, mode='lines', name=f"Calibrated (R²={model['r2']:.3f})", line=dict(color=clr_cal, width=2.6)), row=1, col=1)

    # Middle panel: Residuals
    fig.add_trace(go.Scatter(x=num_dates, y=(delta_M_th - model['prediction'])/1e3, mode='lines', name='Residual', line=dict(color=clr_cal, width=1.4)), row=2, col=1)
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1, row=2, col=1)

    # Bottom panel: k_c over time
    fig.add_trace(go.Scatter(
        x=num_dates,
        y=np.full_like(time_hours, float(model['kc_mean']), dtype=float),
        mode='lines',
        name='k_c (mean)',
        line=dict(color=clr_cal, width=2)
    ), row=3, col=1)

    fig.update_layout(
        title=dict(text="GEO Calibration — Calibrated k<sub>c</sub>(t) & Drift", x=0.5, font=dict(size=20, family='monospace', color='white')),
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
    fig.update_yaxes(title_text='k<sub>c</sub> (mean)', row=3, col=1, **ax)

    output_html = str(Path(npz_path).parent / "geo_kc_calibration_result.html")
    plot(fig, filename=output_html, auto_open=False, config=dict(displayModeBar=True, displaylogo=False), include_plotlyjs=True)

    models['html_path'] = output_html

    if callback: callback("Done.")
    return models

if __name__ == "__main__":
    # Standalone execution
    from pathlib import Path
    SCRIPT_DIR = Path(__file__).resolve().parent
    df = pd.read_csv(SCRIPT_DIR.parent / "data" / "TRANSIENT.csv", parse_dates=['DATE'])
    df.columns = df.columns.str.strip()
    pipeline_config = {'length': 450000.0, 'diameter': 1.2192}
    npz_path = SCRIPT_DIR.parent / "lookup_tables" / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
    models = run_geo_calibration_gui(df, pipeline_config, str(npz_path))
    m = models['calibrated']
    print(f"Calibration finished. Calibrated k_c_mean={m['kc_mean']:.3f}, drift_kg_per_h={m['drift_kg_per_h']:.2f}, R2={m['r2']:.4f}")

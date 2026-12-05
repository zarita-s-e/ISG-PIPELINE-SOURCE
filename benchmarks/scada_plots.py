"""
Publication / Article-Grade Visualization & Styling Suite for the PipeTwin-450
SCADA Ground-Truth Accuracy Benchmark (`data/scada_transient_317h.csv`).

Design language:
- Journal-ready typography (clean sans-serif + STIX LaTeX math, crisp panel
  labels `(a)`, `(b)`, `(c)`, `(d)` in bold top-left).
- Okabe-Ito colorblind-safe scientific palette paired with neutral slate/charcoal
  for SCADA ground truth.
- Top & right spines removed, subtle inward/outward ticks, muted major gridlines,
  300-DPI raster PNG + publication vector PDF export (`save_pdf=True`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Okabe-Ito colorblind-safe journal palette
PALETTE: Dict[str, str] = {
    "scada": "#111827",       # Deep Charcoal (ground truth)
    "uncal": "#94a3b8",       # Slate Gray (uncalibrated baseline)
    "shipped": "#D55E00",     # Vermilion (shipped simulation_config.json)
    "geocal": "#E69F00",      # Amber (archived geo_kc_calibration)
    "pde_opt": "#0072B2",     # Royal Blue (PDE-calibrated joint optimum)
    "pde_dyn": "#009E73",     # Bluish Green / Teal (PDE-calibrated + dynamic T)
    "accent": "#CC79A7",      # Reddish Purple
    "band95": "#93c5fd",      # Soft sky blue (95% MC UQ)
    "band90": "#3b82f6",      # Medium blue (90% MC UQ)
    "pack": "#10b981",        # Emerald (linepack packing)
    "draft": "#ef4444",       # Crimson (linepack drafting)
    "tol": "#64748b",         # Muted slate (engineering tolerance band)
}


def apply_journal_style(font_scale: float = 1.0) -> None:
    """Configure Matplotlib rcParams for IEEE / Elsevier / Nature article styling."""
    # Reset first to clear `engine/plotting.py`'s import-time Seaborn dark-theme side effect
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
            "axes.labelweight": "normal",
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
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "legend.framealpha": 0.94,
            "legend.fontsize": 8.0 * font_scale,
            "lines.linewidth": 1.6,
            "lines.antialiased": True,
        }
    )


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.08, y: float = 1.06) -> None:
    ax.text(
        x, y, f"({letter})",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        va="bottom",
        ha="left",
    )


def _save_fig(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    save_pdf: bool = True,
    close: bool = True,
) -> Path:
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if save_pdf:
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    if close:
        plt.close(fig)
    return png_path


def _format_date_axis(ax: plt.Axes, is_datetime: bool = True) -> None:
    if is_datetime:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", rotation=0)


def _scada_x_axis(scada: Dict[str, Any]):
    if scada.get("dates") is not None:
        return scada["dates"], True, "Date (UTC, Hourly SCADA Sampling)"
    return scada["t_hours"], False, "Elapsed Time [h] (Hourly SCADA Sampling)"


# ---------------------------------------------------------------------------
# Figure 1: Synchronized 15.46-Day SCADA vs. Digital Twin Time-Series Overview
# ---------------------------------------------------------------------------

def plot_fig01_scada_timeseries(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    scada = results["scada"]
    dates, is_dt, x_label = _scada_x_axis(scada)
    tr = results["trajectories"]
    uq = results["uncertainty"]
    ab = {r["model"]: r for r in results["ablation_table"]}

    fig, axes = plt.subplots(
        3, 1, figsize=(12.5, 9.2), sharex=True,
        gridspec_kw={"height_ratios": [0.85, 1.15, 1.15], "hspace": 0.16},
    )

    # (a) Boundary Mass Flows & Net Packing/Drafting Imbalance
    ax = axes[0]
    _panel_tag(ax, "a", x=-0.06, y=1.04)
    q_in = scada["Q_in"]
    q_out = scada["Q_out"]
    ax.plot(dates, q_in, color=PALETTE["pde_opt"], lw=1.6, label=r"Inlet Flow $\dot{m}_{\mathrm{in}}$ (SCADA)")
    ax.plot(dates, q_out, color=PALETTE["shipped"], lw=1.6, ls="--", label=r"Outlet Flow $\dot{m}_{\mathrm{out}}$ (SCADA)")
    ax.fill_between(dates, q_out, q_in, where=(q_in >= q_out), color=PALETTE["pack"], alpha=0.16, interpolate=True, label=r"Packing ($\dot{m}_{\mathrm{in}} > \dot{m}_{\mathrm{out}}$)")
    ax.fill_between(dates, q_out, q_in, where=(q_in < q_out), color=PALETTE["draft"], alpha=0.18, interpolate=True, label=r"Drafting ($\dot{m}_{\mathrm{in}} < \dot{m}_{\mathrm{out}}$)")
    ax.set_ylabel(r"Mass Flow [$\mathrm{kg\,s^{-1}}$]")
    ax.set_title("15.46-Day PipeTwin-450 Field Transient: SCADA Truth vs. Physics Digital Twin")
    ax.legend(ncol=4, loc="lower left", frameon=True)

    # Annotate minimum supply event
    idx_min_q = int(np.argmin(q_in))
    x_min_q = dates.iloc[idx_min_q] if hasattr(dates, "iloc") else dates[idx_min_q]
    x_txt_q = dates.iloc[min(idx_min_q + 22, len(q_in) - 1)] if hasattr(dates, "iloc") else dates[min(idx_min_q + 22, len(q_in) - 1)]
    ax.annotate(
        f"Supply drop\n({q_in[idx_min_q]:.1f} kg/s)",
        xy=(x_min_q, q_in[idx_min_q]),
        xytext=(x_txt_q, q_in[idx_min_q] + 10.0),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
        fontsize=8.2, fontweight="bold", color="#991b1b",
    )

    # (b) Inlet Pressure
    ax = axes[1]
    _panel_tag(ax, "b", x=-0.06, y=1.04)
    ax.fill_between(dates, uq["inlet"]["q025"], uq["inlet"]["q975"], color=PALETTE["band95"], alpha=0.38, label=f"95% MC Sensor UQ Band (Cov={uq['inlet']['coverage_95_pct']:.1f}%)")
    ax.plot(dates, tr["M0_Uncalibrated"]["P_inlet_barg"], color=PALETTE["uncal"], lw=1.2, ls=":", label=f"M0 Uncalibrated (RMSE={ab['M0_Uncalibrated']['inlet_rmse_barg']:.2f} barg)")
    ax.plot(dates, tr["M1_Shipped_Legacy_Config"]["P_inlet_barg"], color=PALETTE["shipped"], lw=1.45, ls="-.", label=f"M1 Shipped Config (RMSE={ab['M1_Shipped_Legacy_Config']['inlet_rmse_barg']:.2f} barg)")
    ax.plot(dates, tr["M5_PDE_Calibrated_ConstT"]["P_inlet_barg"], color=PALETTE["pde_opt"], lw=1.9, label=f"M5 PDE-Calibrated (RMSE={ab['M5_PDE_Calibrated_ConstT']['inlet_rmse_barg']:.3f} barg, $R^2$={ab['M5_PDE_Calibrated_ConstT']['inlet_r2']:.4f})")
    ax.plot(dates, scada["P_in_barg"], color=PALETTE["scada"], lw=1.5, ls="-", alpha=0.92, label="SCADA Ground Truth (Inlet)")
    ax.set_ylabel("Inlet Pressure [barg]")
    ax.set_ylim(scada["P_in_barg"].min() - 2.2, max(scada["P_in_barg"].max(), tr["M0_Uncalibrated"]["P_inlet_barg"].max()) + 1.2)
    ax.legend(ncol=2, loc="upper center", fontsize=7.8)

    # (c) Outlet Pressure
    ax = axes[2]
    _panel_tag(ax, "c", x=-0.06, y=1.04)
    ax.fill_between(dates, uq["outlet"]["q025"], uq["outlet"]["q975"], color=PALETTE["band95"], alpha=0.38, label=f"95% MC Sensor UQ Band (Cov={uq['outlet']['coverage_95_pct']:.1f}%)")
    ax.plot(dates, tr["M0_Uncalibrated"]["P_outlet_barg"], color=PALETTE["uncal"], lw=1.2, ls=":", label=f"M0 Uncalibrated (RMSE={ab['M0_Uncalibrated']['outlet_rmse_barg']:.2f} barg)")
    ax.plot(dates, tr["M1_Shipped_Legacy_Config"]["P_outlet_barg"], color=PALETTE["shipped"], lw=1.45, ls="-.", label=f"M1 Shipped Config (RMSE={ab['M1_Shipped_Legacy_Config']['outlet_rmse_barg']:.2f} barg)")
    ax.plot(dates, tr["M5_PDE_Calibrated_ConstT"]["P_outlet_barg"], color=PALETTE["pde_opt"], lw=1.9, label=f"M5 PDE-Calibrated (RMSE={ab['M5_PDE_Calibrated_ConstT']['outlet_rmse_barg']:.3f} barg, $R^2$={ab['M5_PDE_Calibrated_ConstT']['outlet_r2']:.4f})")
    ax.plot(dates, scada["P_out_barg"], color=PALETTE["scada"], lw=1.5, ls="-", alpha=0.92, label="SCADA Ground Truth (Outlet)")
    ax.set_ylabel("Outlet Pressure [barg]")
    ax.set_xlabel(x_label)
    ax.set_ylim(scada["P_out_barg"].min() - 2.2, max(scada["P_out_barg"].max(), tr["M0_Uncalibrated"]["P_outlet_barg"].max()) + 1.2)
    ax.legend(ncol=2, loc="upper center", fontsize=7.8)
    _format_date_axis(ax, is_datetime=is_dt)

    return _save_fig(fig, out_dir, "fig01_scada_timeseries_overview", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 2: 4-Panel Residual & Hydraulic Drop Diagnostics
# ---------------------------------------------------------------------------

def plot_fig02_residual_diagnostics(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    scada = results["scada"]
    dates, is_dt, _ = _scada_x_axis(scada)
    tr = results["trajectories"]
    ab = {r["model"]: r for r in results["ablation_table"]}

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), gridspec_kw={"hspace": 0.30, "wspace": 0.24})

    # (a) Time-series pressure residuals (Shipped vs PDE-Calibrated)
    ax = axes[0, 0]
    _panel_tag(ax, "a")
    ax.axhspan(-0.5, 0.5, color="#e2e8f0", alpha=0.65, label=r"$\pm 0.50\ \mathrm{barg}$ engineering band")
    ax.axhline(0.0, color="#0f172a", lw=0.9)
    ax.plot(dates, tr["M1_Shipped_Legacy_Config"]["err_inlet_barg"], color=PALETTE["shipped"], lw=1.3, alpha=0.85, label="M1 Shipped — Inlet")
    ax.plot(dates, tr["M1_Shipped_Legacy_Config"]["err_outlet_barg"], color=PALETTE["geocal"], lw=1.1, ls="--", alpha=0.85, label="M1 Shipped — Outlet")
    ax.plot(dates, tr["M5_PDE_Calibrated_ConstT"]["err_inlet_barg"], color=PALETTE["pde_opt"], lw=1.6, label="M5 PDE-Cal — Inlet")
    ax.plot(dates, tr["M5_PDE_Calibrated_ConstT"]["err_outlet_barg"], color=PALETTE["pde_dyn"], lw=1.4, ls="--", label="M5 PDE-Cal — Outlet")
    ax.set_ylabel(r"Pressure Residual $P_{\mathrm{sim}} - P_{\mathrm{SCADA}}$ [barg]")
    ax.set_title("Temporal Pressure Residuals (Shipped vs. PDE-Calibrated)")
    _format_date_axis(ax, is_datetime=is_dt)
    ax.legend(ncol=2, fontsize=7.5, loc="upper right")

    # (b) Differential Pressure ΔP = P_in - P_out (Friction + Elevation Fidelity)
    ax = axes[0, 1]
    _panel_tag(ax, "b")
    ax.plot(dates, scada["dP_barg"], color=PALETTE["scada"], lw=1.6, label=r"SCADA $\Delta P = P_{\mathrm{in}} - P_{\mathrm{out}}$")
    ax.plot(dates, tr["M1_Shipped_Legacy_Config"]["dP_barg"], color=PALETTE["shipped"], lw=1.2, ls=":", alpha=0.85, label=f"M1 Shipped (1h lag; RMSE={ab['M1_Shipped_Legacy_Config']['dp_rmse_barg']:.3f} barg)")
    ax.plot(dates, tr["M5_PDE_Calibrated_ConstT"]["dP_barg"], color=PALETTE["pde_opt"], lw=1.55, label=f"M5 PDE-Cal (RMSE={ab['M5_PDE_Calibrated_ConstT']['dp_rmse_barg']:.3f} barg)")
    ax.set_ylabel(r"Differential Pressure $\Delta P$ [barg]")
    ax.set_title("Hydraulic Drop Verification (Friction + 289 m Elevation)")
    _format_date_axis(ax, is_datetime=is_dt)
    ax.legend(fontsize=7.8, loc="upper right")

    # (c) Residual Distribution Histogram + KDE
    ax = axes[1, 0]
    _panel_tag(ax, "c")
    e_ship = np.concatenate([tr["M1_Shipped_Legacy_Config"]["err_inlet_barg"], tr["M1_Shipped_Legacy_Config"]["err_outlet_barg"]])
    e_opt = np.concatenate([tr["M5_PDE_Calibrated_ConstT"]["err_inlet_barg"], tr["M5_PDE_Calibrated_ConstT"]["err_outlet_barg"]])
    xs = np.linspace(min(e_ship.min(), e_opt.min()) - 0.3, max(e_ship.max(), e_opt.max()) + 0.3, 300)
    ax.hist(e_ship, bins=28, density=True, color=PALETTE["shipped"], alpha=0.25, edgecolor=PALETTE["shipped"], lw=0.6)
    ax.plot(xs, stats.gaussian_kde(e_ship)(xs), color=PALETTE["shipped"], lw=2.0, label=f"M1 Shipped ($\\mu={np.mean(e_ship):+.2f},\\ \\sigma={np.std(e_ship):.2f}$ barg)")
    ax.hist(e_opt, bins=28, density=True, color=PALETTE["pde_opt"], alpha=0.35, edgecolor=PALETTE["pde_opt"], lw=0.6)
    ax.plot(xs, stats.gaussian_kde(e_opt)(xs), color=PALETTE["pde_opt"], lw=2.2, label=f"M5 PDE-Cal ($\\mu={np.mean(e_opt):+.3f},\\ \\sigma={np.std(e_opt):.2f}$ barg)")
    ax.axvline(0.0, color="#0f172a", lw=1.0, ls="--")
    ax.set_xlabel(r"Combined Station Residual $P_{\mathrm{sim}} - P_{\mathrm{SCADA}}$ [barg]")
    ax.set_ylabel("Probability Density")
    ax.set_title("Error Density Collapse Under Joint PDE Calibration")
    ax.legend(fontsize=8.0, loc="upper right")

    # (d) Residual vs Operating Pressure (Capacitance Slope Diagnosis)
    ax = axes[1, 1]
    _panel_tag(ax, "d")
    p_sc_mean = 0.5 * (scada["P_in_barg"] + scada["P_out_barg"])
    e_ship_m = 0.5 * (tr["M1_Shipped_Legacy_Config"]["err_inlet_barg"] + tr["M1_Shipped_Legacy_Config"]["err_outlet_barg"])
    e_opt_m = 0.5 * (tr["M5_PDE_Calibrated_ConstT"]["err_inlet_barg"] + tr["M5_PDE_Calibrated_ConstT"]["err_outlet_barg"])
    ax.scatter(p_sc_mean, e_ship_m, s=16, alpha=0.55, color=PALETTE["shipped"], label="M1 Shipped ($k_c=1.0$)")
    ax.scatter(p_sc_mean, e_opt_m, s=16, alpha=0.65, color=PALETTE["pde_opt"], label=f"M5 PDE-Cal ($k_c={results['optimal_const_T']['kc_multiplier']:.3f}$)")
    # Linear trendlines
    px = np.linspace(p_sc_mean.min(), p_sc_mean.max(), 100)
    s1, i1 = np.polyfit(p_sc_mean, e_ship_m, 1)
    s2, i2 = np.polyfit(p_sc_mean, e_opt_m, 1)
    ax.plot(px, s1 * px + i1, color="#9a3412", lw=2.0, ls="--", label=f"Shipped slope = {s1:+.3f} bar/bar")
    ax.plot(px, s2 * px + i2, color="#0c4a6e", lw=2.0, label=f"PDE-Cal slope = {s2:+.3f} bar/bar")
    ax.axhline(0.0, color="#0f172a", lw=0.9)
    ax.set_xlabel("Mean SCADA Pipeline Pressure [barg]")
    ax.set_ylabel("Mean Station Residual [barg]")
    ax.set_title("Capacitance-Error Slope Removal vs. Operating Pressure")
    ax.legend(fontsize=7.6, loc="lower left")

    return _save_fig(fig, out_dir, "fig02_residual_diagnostics", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 3: 2x2 Parity & Bland-Altman Agreement Plots (Inlet & Outlet)
# ---------------------------------------------------------------------------

def plot_fig03_parity_and_bland_altman(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    scada = results["scada"]
    tr = results["trajectories"]["M5_PDE_Calibrated_ConstT"]
    ab_opt = next(r for r in results["ablation_table"] if r["model"] == "M5_PDE_Calibrated_ConstT")
    t_h = scada["t_hours"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2), gridspec_kw={"hspace": 0.28, "wspace": 0.25})
    stations = [
        ("Inlet", scada["P_in_barg"], tr["P_inlet_barg"], ab_opt["inlet_rmse_barg"], ab_opt["inlet_r2"], ab_opt["inlet_kge"], ab_opt["inlet_bias_barg"]),
        ("Outlet", scada["P_out_barg"], tr["P_outlet_barg"], ab_opt["outlet_rmse_barg"], ab_opt["outlet_r2"], ab_opt["outlet_kge"], ab_opt["outlet_bias_barg"]),
    ]

    for row_idx, (st_name, y_true, y_pred, rmse_v, r2_v, kge_v, bias_v) in enumerate(stations):
        # Left: Parity plot colored by elapsed time
        ax = axes[row_idx, 0]
        _panel_tag(ax, "ac"[row_idx])
        sc = ax.scatter(y_true, y_pred, c=t_h, cmap="viridis", s=20, alpha=0.85, edgecolors="none")
        lo = min(y_true.min(), y_pred.min()) - 0.8
        hi = max(y_true.max(), y_pred.max()) + 0.8
        xx = np.linspace(lo, hi, 100)
        ax.plot(xx, xx, color="#0f172a", lw=1.3, label="Identity ($y = x$)")
        ax.fill_between(xx, xx - 0.5, xx + 0.5, color="#cbd5e1", alpha=0.35, label=r"$\pm 0.5$ barg band")
        ax.plot(xx, xx + 1.0, color="#94a3b8", lw=0.9, ls="--", label=r"$\pm 1.0$ barg band")
        ax.plot(xx, xx - 1.0, color="#94a3b8", lw=0.9, ls="--")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"SCADA Ground Truth {st_name} Pressure [barg]")
        ax.set_ylabel(f"Simulated {st_name} Pressure [barg]")
        ax.set_title(f"{st_name} Parity Plot (M5 PDE-Calibrated)")
        txt = f"RMSE = {rmse_v:.3f} barg\n$R^2$ = {r2_v:.4f}\nKGE = {kge_v:.4f}\nBias = {bias_v:+.3f} barg"
        ax.text(0.05, 0.94, txt, transform=ax.transAxes, va="top", ha="left",
                fontsize=8.3, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94a3b8", alpha=0.95))
        ax.legend(fontsize=7.5, loc="lower right")
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("Elapsed Time [h]", fontsize=8)

        # Right: Bland-Altman Agreement Plot
        ax = axes[row_idx, 1]
        _panel_tag(ax, "bd"[row_idx])
        mean_val = 0.5 * (y_true + y_pred)
        diff_val = y_pred - y_true
        md = float(np.mean(diff_val))
        sd = float(np.std(diff_val, ddof=1))
        loa_hi = md + 1.96 * sd
        loa_lo = md - 1.96 * sd
        ax.scatter(mean_val, diff_val, c=t_h, cmap="viridis", s=20, alpha=0.85, edgecolors="none")
        ax.axhline(md, color=PALETTE["pde_opt"], lw=1.6, label=f"Mean Bias = {md:+.3f} barg")
        ax.axhline(loa_hi, color=PALETTE["shipped"], lw=1.3, ls="--", label=f"+1.96 SD = {loa_hi:+.3f} barg")
        ax.axhline(loa_lo, color=PALETTE["shipped"], lw=1.3, ls="--", label=f"−1.96 SD = {loa_lo:+.3f} barg")
        ax.axhspan(loa_lo, loa_hi, color="#fee2e2", alpha=0.22)
        ax.axhline(0.0, color="#0f172a", lw=0.8, ls=":")
        ax.set_xlabel(f"Mean of SCADA & Simulated {st_name} Pressure [barg]")
        ax.set_ylabel(r"Difference $P_{\mathrm{sim}} - P_{\mathrm{SCADA}}$ [barg]")
        ax.set_title(f"{st_name} Bland–Altman Agreement (95% LoA)")
        ax.legend(fontsize=7.8, loc="upper right")

    return _save_fig(fig, out_dir, "fig03_parity_and_bland_altman", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 4: 7-Model Ablation & Solver-Fidelity Parity
# ---------------------------------------------------------------------------

def plot_fig04_ablation_and_solver_fidelity(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    df_ab = pd.DataFrame(results["ablation_table"])
    df_sp = pd.DataFrame(results["solver_parity_table"])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28})

    # (a) Progressive Physics Ablation RMSE (Inlet, Outlet, ΔP)
    ax = axes[0]
    _panel_tag(ax, "a", x=-0.10, y=1.04)
    y = np.arange(len(df_ab))
    h = 0.26
    ax.barh(y + h, df_ab["inlet_rmse_barg"], height=h, color=PALETTE["pde_opt"], label="Inlet P RMSE [barg]")
    ax.barh(y,     df_ab["outlet_rmse_barg"], height=h, color=PALETTE["pde_dyn"], label="Outlet P RMSE [barg]")
    ax.barh(y - h, df_ab["dp_rmse_barg"],  height=h, color=PALETTE["geocal"],  label=r"Differential $\Delta P$ RMSE [barg]")
    for yi, rk, rh in zip(y, df_ab["inlet_rmse_barg"], df_ab["outlet_rmse_barg"]):
        ax.text(max(rk, rh) + 0.06, yi + 0.05, f"{0.5*(rk+rh):.3f}", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
    short_labels = [
        "M0: Uncalibrated\n(no drift, $k_c=1$)",
        "M1: Shipped Config\n(1h ramp lag, inlet drift)",
        "M2: Zero-Lag BC\n(inlet drift, $k_c=1$)",
        "M3: Archived GeoCal\n(split drift, $k_c=0.991$)",
        "M4: Dynamic SCADA $T(t)$\n(split drift, $k_c=0.991$)",
        "M5: Decoupled SS+PDE\n(SS-locked $\\epsilon$, $k_c^*,\\varepsilon^*$)",
        "M6: SS+PDE + Dyn $T(t)$\n(SS-locked $\\epsilon$, $k_c^*,\\varepsilon^*$)",
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE vs. 371-Hour SCADA Ground Truth [barg] (lower is better)")
    ax.set_title("Progressive Physics & Calibration Ablation")
    ax.set_xlim(0, df_ab["outlet_rmse_barg"].max() * 1.18)
    ax.legend(loc="lower right", fontsize=8.0)

    # (b) Solver-Fidelity Parity against SCADA & DOP853
    ax = axes[1]
    _panel_tag(ax, "b", x=-0.10, y=1.04)
    x_s = np.arange(len(df_sp))
    ax.bar(x_s - 0.18, df_sp["inlet_rmse_barg"], width=0.34, color=PALETTE["pde_opt"], label="Inlet SCADA RMSE [barg]")
    ax.bar(x_s + 0.18, df_sp["outlet_rmse_barg"], width=0.34, color=PALETTE["pde_dyn"], label="Outlet SCADA RMSE [barg]")
    ax.set_xticks(x_s)
    ax.set_xticklabels([s.replace(" (", "\n(") for s in df_sp["solver"]], rotation=22, ha="right", fontsize=7.6)
    ax.set_ylabel("SCADA RMSE [barg]")
    ax.set_ylim(0, max(df_sp["inlet_rmse_barg"].max(), df_sp["outlet_rmse_barg"].max()) * 1.38)
    ax.set_title("Solver Fidelity Parity (Zero Accuracy Loss Under 78x–10,621x Speedup)")
    for xi, (rk, dpa) in enumerate(zip(df_sp["inlet_rmse_barg"], df_sp["max_num_diff_vs_dop853_Pa"])):
        ax.text(xi, rk + 0.018, r"$\Delta_{\mathrm{num}}=$" + f"\n{dpa:.2f} Pa", ha="center", va="bottom", fontsize=7.5, color="#334155")
    ax.legend(loc="upper right", fontsize=7.8)

    return _save_fig(fig, out_dir, "fig04_ablation_and_solver_fidelity", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 5: Full-PDE 2D Calibration Loss Landscape RMSE(k_c, eps_drift)
# ---------------------------------------------------------------------------

def plot_fig05_pde_calibration_landscape(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    ls = results["landscape"]
    kc_g = ls["kc_grid"]
    eps_g = ls["eps_grid"]
    Z = ls["rmse_mean_2d"]
    opt = ls["optimal_params"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), gridspec_kw={"wspace": 0.28})

    # (a) 2D Contour Surface of Mean Station RMSE(kc, eps)
    ax = axes[0]
    _panel_tag(ax, "a")
    EPS, KC = np.meshgrid(eps_g, kc_g)
    levels = np.linspace(Z.min(), min(Z.max(), 1.8), 22)
    cf = ax.contourf(EPS, KC, Z, levels=levels, cmap="viridis_r", extend="max")
    cs = ax.contour(EPS, KC, Z, levels=[0.25, 0.30, 0.40, 0.60, 1.00, 1.40], colors="white", linewidths=0.8, alpha=0.85)
    ax.clabel(cs, fmt="%.2f", fontsize=7.5, inline=True)

    # Mark reference points
    ax.scatter([1.4527], [1.000], s=110, marker="s", color=PALETTE["shipped"], edgecolors="white", lw=1.2, zorder=6, label="Shipped Config ($1.453, 1.000$)")
    ax.scatter([1.4527], [0.9909], s=100, marker="^", color=PALETTE["geocal"], edgecolors="black", lw=0.9, zorder=6, label="Archived GeoCal ($1.453, 0.991$)")
    ax.scatter([opt["eps_drift_kg_s"]], [opt["kc_multiplier"]], s=180, marker="*", color="#ef4444", edgecolors="white", lw=1.1, zorder=7,
               label=f"PDE Optimum ({opt['eps_drift_kg_s']:.3f}, {opt['kc_multiplier']:.3f})")

    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Mean Station SCADA RMSE [barg]", fontsize=8.5)
    ax.set_xlabel(r"Flow Meter Drift Correction $\varepsilon_{\mathrm{drift}}$ [$\mathrm{kg\,s^{-1}}$]")
    ax.set_ylabel(r"Effective Linepack Capacitance Multiplier $k_c$ [$-$]")
    ax.set_title(f"Full-PDE 371-Hour Loss Landscape ({ls['n_grid_evals']} Trajectories in {ls['sweep_wall_s']:.1f}s)")
    ax.legend(fontsize=7.6, loc="upper right")

    # (b) 1D Cross-Section Slices through Global Optimum
    ax = axes[1]
    _panel_tag(ax, "b")
    i_best, j_best = np.unravel_index(int(np.argmin(Z)), Z.shape)
    ax.plot(eps_g, Z[i_best, :], color=PALETTE["pde_opt"], lw=2.2, marker="o", ms=4.5, label=f"Slice at $k_c={kc_g[i_best]:.3f}$ (vs. $\\varepsilon_{{\\mathrm{{drift}}}}$)")
    ax.axvline(1.4527, color=PALETTE["shipped"], ls="--", lw=1.2, label="Static OLS $\\varepsilon = 1.453$ kg/s")
    ax.axvline(opt["eps_drift_kg_s"], color="#ef4444", ls=":", lw=1.5, label=f"PDE Optimal $\\varepsilon^* = {opt['eps_drift_kg_s']:.3f}$ kg/s")
    ax.set_xlabel(r"Drift Correction $\varepsilon_{\mathrm{drift}}$ [$\mathrm{kg\,s^{-1}}$]")
    ax.set_ylabel("Mean Station SCADA RMSE [barg]")
    ax.set_title("1-D Parameter Identifiability Slice (Sharp Convex Minimum)")
    ax.legend(fontsize=7.8, loc="upper right")

    # Inset: kc slice positioned cleanly in upper-center white space
    ins = ax.inset_axes([0.50, 0.42, 0.46, 0.34])
    ins.set_facecolor("white")
    ins.plot(kc_g, Z[:, j_best], color=PALETTE["pde_dyn"], lw=1.8, marker="s", ms=3.5)
    ins.axvline(opt["kc_multiplier"], color="#ef4444", ls=":", lw=1.2)
    ins.set_xlabel("$k_c$", fontsize=7.5)
    ins.set_ylabel("RMSE", fontsize=7.5)
    ins.set_title(f"Slice at $\\varepsilon={eps_g[j_best]:.2f}$ kg/s", fontsize=7.8)
    ins.tick_params(labelsize=7)

    return _save_fig(fig, out_dir, "fig05_pde_calibration_landscape", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 6: Spatiotemporal Hovmöller P(x,t) & m(x,t) + Elevation Profile
# ---------------------------------------------------------------------------

def plot_fig06_spatiotemporal_hovmoller(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    scada = results["scada"]
    case = results["cases"]["M5_PDE_Calibrated_ConstT"]
    tr = results["trajectories"]["M5_PDE_Calibrated_ConstT"]

    x_km = case.elevation_x / 1000.0
    x_seg_km = 0.5 * (x_km[:-1] + x_km[1:])
    t_days = scada["t_hours"] / 24.0

    fig = plt.figure(figsize=(13.2, 8.2))
    gs = gridspec.GridSpec(3, 2, height_ratios=[0.55, 1.35, 1.35], width_ratios=[1.0, 0.03], hspace=0.22, wspace=0.04)

    # Top: Pipeline Elevation Profile (Inlet 462m -> Outlet 751m)
    ax_z = fig.add_subplot(gs[0, 0])
    _panel_tag(ax_z, "a", x=-0.06, y=1.05)
    ax_z.fill_between(x_km, case.elevation_z.min() - 20, case.elevation_z, color="#94a3b8", alpha=0.28)
    ax_z.plot(x_km, case.elevation_z, color="#334155", lw=1.8)
    ax_z.set_xlim(0, x_km[-1])
    ax_z.set_ylabel("Elev. [m]")
    ax_z.set_title("PipeTwin-450 450.1 km Elevation Profile & Spatiotemporal Transient Wave Fields (M5 PDE-Calibrated)")
    ax_z.text(8, 495, "Inlet (462 m)", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax_z.text(x_km[-1] - 95, 705, "Outlet (751 m, +289 m climb)", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax_z.tick_params(labelbottom=False)

    # Middle: Pressure Hovmöller P(x, t)
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_z)
    _panel_tag(ax_p, "b", x=-0.06, y=1.03)
    im_p = ax_p.pcolormesh(x_km, t_days, tr["P_barg_2d"], shading="auto", cmap="cividis")
    ax_p.set_ylabel("Elapsed Time [days]")
    ax_p.tick_params(labelbottom=False)
    cax_p = fig.add_subplot(gs[1, 1])
    cb_p = fig.colorbar(im_p, cax=cax_p)
    cb_p.set_label("Pressure $P(x, t)$ [barg]", fontsize=8.5)

    # Bottom: Mass Flow Hovmöller m(x, t)
    ax_m = fig.add_subplot(gs[2, 0], sharex=ax_z)
    _panel_tag(ax_m, "c", x=-0.06, y=1.03)
    im_m = ax_m.pcolormesh(x_seg_km, t_days, tr["m_2d"], shading="auto", cmap="RdBu_r", vmin=50.0, vmax=155.0)
    ax_m.set_xlabel("Axial Distance from Inlet $x$ [km]")
    ax_m.set_ylabel("Elapsed Time [days]")
    cax_m = fig.add_subplot(gs[2, 1])
    cb_m = fig.colorbar(im_m, cax=cax_m)
    cb_m.set_label(r"Mass Flow $\dot{m}(x, t)$ [$\mathrm{kg\,s^{-1}}$]", fontsize=8.5)

    return _save_fig(fig, out_dir, "fig06_spatiotemporal_hovmoller", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 7: Regime-Stratified Accuracy & Spatial Mesh Endpoint Volume Effect
# ---------------------------------------------------------------------------

def plot_fig07_regime_and_grid_analysis(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    df_reg = pd.DataFrame(results["regime_table"])
    df_grd = pd.DataFrame(results["grid_sensitivity_table"])

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"wspace": 0.28})

    # (a) Regime-Stratified RMSE comparison
    ax = axes[0]
    _panel_tag(ax, "a")
    reg_order = sorted(df_reg["regime"].unique())
    x = np.arange(len(reg_order))
    w = 0.25
    models_plot = [
        ("M1_Shipped_Legacy_Config", "M1 Shipped Config", PALETTE["shipped"]),
        ("M3_Archived_GeoCal_Split", "M3 Archived GeoCal", PALETTE["geocal"]),
        ("M5_PDE_Calibrated_ConstT", "M5 PDE-Calibrated", PALETTE["pde_opt"]),
    ]
    for idx, (m_key, lbl, col) in enumerate(models_plot):
        sub = df_reg[df_reg["model"] == m_key].set_index("regime").loc[reg_order]
        vals = 0.5 * (sub["inlet_rmse_barg"].to_numpy() + sub["outlet_rmse_barg"].to_numpy())
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl)
    short_reg = [r.replace(" (", "\n(") for r in reg_order]
    ax.set_xticks(x)
    ax.set_xticklabels(short_reg, fontsize=7.8)
    ax.set_ylabel("Mean Station RMSE [barg]")
    ax.set_title("Accuracy Across Operational Regimes")
    ax.legend(fontsize=8.0, loc="upper right")

    # (b) Spatial Grid Convergence & N/(N-1) Endpoint Volume Factor
    ax = axes[1]
    _panel_tag(ax, "b")
    ax.plot(df_grd["n_nodes"], df_grd["inlet_rmse_barg"], color=PALETTE["pde_opt"], marker="o", lw=2.0, label="Inlet RMSE [barg]")
    ax.plot(df_grd["n_nodes"], df_grd["outlet_rmse_barg"], color=PALETTE["pde_dyn"], marker="s", lw=2.0, ls="--", label="Outlet RMSE [barg]")
    ax.plot(df_grd["n_nodes"], df_grd["dp_rmse_barg"], color=PALETTE["geocal"], marker="^", lw=1.8, ls=":", label=r"$\Delta P$ RMSE [barg]")
    ax.set_xlabel("Number of Spatial Pressure Nodes $N$")
    ax.set_ylabel("SCADA RMSE [barg]")
    ax.set_title(r"Spatial Mesh Convergence & Staggered Volume Factor $N/(N-1)$")
    ax.set_xticks(df_grd["n_nodes"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(df_grd["n_nodes"], (df_grd["endpoint_vol_factor_N_over_Nm1"] - 1.0) * 100.0,
             color=PALETTE["accent"], marker="D", lw=1.6, ls="-.", label=r"Endpoint Volume Excess $(N/(N-1)-1)$ [%]")
    ax2.set_ylabel("Staggered Endpoint Volume Excess [%]", color=PALETTE["accent"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["accent"])
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="center right")

    return _save_fig(fig, out_dir, "fig07_regime_and_grid_analysis", save_pdf=save_pdf)


# ---------------------------------------------------------------------------
# Figure 8: Monte Carlo Sensor Uncertainty Envelope & Empirical Calibration
# ---------------------------------------------------------------------------

def plot_fig08_uncertainty_quantification(
    results: Dict[str, Any], out_dir: Path, save_pdf: bool = True
) -> Path:
    apply_journal_style()
    scada = results["scada"]
    dates, is_dt, x_label = _scada_x_axis(scada)
    uq = results["uncertainty"]

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 7.4), sharex=True, gridspec_kw={"hspace": 0.16})

    for idx, (st_key, st_label, truth) in enumerate([
        ("inlet", "Inlet Pressure [barg]", scada["P_in_barg"]),
        ("outlet", "Outlet Pressure [barg]", scada["P_out_barg"]),
    ]):
        ax = axes[idx]
        _panel_tag(ax, "ab"[idx], x=-0.06, y=1.04)
        st = uq[st_key]
        ax.fill_between(dates, st["q025"], st["q975"], color=PALETTE["band95"], alpha=0.45,
                        label=f"95% Predictive Interval (Mean Width = {st['mean_width_95_barg']:.2f} barg, Coverage = {st['coverage_95_pct']:.1f}%)")
        ax.fill_between(dates, st["q05"], st["q95"], color=PALETTE["band90"], alpha=0.25,
                        label=f"90% Predictive Interval (Coverage = {st['coverage_90_pct']:.1f}%)")
        ax.plot(dates, st["q50"], color=PALETTE["pde_opt"], lw=1.7, label="Ensemble Median (M5 PDE-Calibrated)")
        ax.plot(dates, truth, color=PALETTE["scada"], lw=1.35, label="SCADA Ground Truth")
        outside = (truth < st["q025"]) | (truth > st["q975"])
        if np.any(outside):
            ax.scatter(dates[outside], truth[outside], color=PALETTE["shipped"], s=18, zorder=5, label=f"Outside 95% Band ({int(outside.sum())}/{len(truth)} h)")
        ax.set_ylabel(st_label)
        ax.legend(ncol=2, fontsize=7.8, loc="lower left")

    axes[0].set_title(
        f"Monte Carlo Sensor Uncertainty Propagation ($B = {uq['n_samples']}$ Full 371-Hour PDE Rollouts via `{uq['backend']}` in {uq['wall_s']:.2f}s)"
    )
    axes[1].set_xlabel(x_label)
    _format_date_axis(axes[1], is_datetime=is_dt)

    return _save_fig(fig, out_dir, "fig08_uncertainty_quantification", save_pdf=save_pdf)


def generate_all_scada_figures(
    results: Dict[str, Any],
    output_dir: str | Path,
    save_pdf: bool = True,
) -> List[Path]:
    """Generate all 8 article-grade figures (`PNG` 300-DPI + vector `PDF`)."""
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    return [
        plot_fig01_scada_timeseries(results, out_p, save_pdf=save_pdf),
        plot_fig02_residual_diagnostics(results, out_p, save_pdf=save_pdf),
        plot_fig03_parity_and_bland_altman(results, out_p, save_pdf=save_pdf),
        plot_fig04_ablation_and_solver_fidelity(results, out_p, save_pdf=save_pdf),
        plot_fig05_pde_calibration_landscape(results, out_p, save_pdf=save_pdf),
        plot_fig06_spatiotemporal_hovmoller(results, out_p, save_pdf=save_pdf),
        plot_fig07_regime_and_grid_analysis(results, out_p, save_pdf=save_pdf),
        plot_fig08_uncertainty_quantification(results, out_p, save_pdf=save_pdf),
    ]

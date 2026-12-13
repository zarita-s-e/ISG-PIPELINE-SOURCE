#!/usr/bin/env python3
"""Generate Surrogate-vs-Raw-SCADA benchmark plots, parity plots, and JSON bundle for PI-LSTM & PI-GRU."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
KAGGLE_LIB_DIR: Path = REPO_ROOT / "kaggle" / "lib"
if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

from benchmarks.cpu_solvers import solve_numba_rk4  # noqa: E402
from benchmarks.scada_accuracy import build_scada_case  # noqa: E402
from pipetwin_train.calibration_bench.calibrators import (  # noqa: E402
    DEFAULT_PRIOR_COV_DIAG,
    build_calibrator,
)
from pipetwin_train.calibration_bench.runner import load_frozen_surrogate  # noqa: E402
from pipetwin_train.data_loader import (  # noqa: E402
    THETA_PRIOR_MEAN,
    PipelineNormalizer,
    discover_projection_assets,
)
from pipetwin_train.physics import DSTIReconstructor, TorchPVTTable  # noqa: E402
from pipetwin_train.scada_online_bench import (  # noqa: E402
    DEFAULT_HORIZONS_H,
    OFFLINE_PDE_THETA_REF,
    _compute_regression_metrics,
    _eval_origins_list,
    _json_sanitize,
    _surrogate_predict,
    compute_lookback_excitation,
    load_scada_371h_series,
    slice_causal_window,
)


def _round_list(arr: Sequence[float], ndigits: int = 4) -> List[Any]:
    out: List[Any] = []
    for v in arr:
        fv = float(v)
        out.append(round(fv, ndigits) if math.isfinite(fv) else None)
    return out


def _extract_raw_scada_predictions(
    model: torch.nn.Module,
    normalizer: PipelineNormalizer,
    pvt_table: TorchPVTTable,
    device: torch.device,
    scada_data: Mapping[str, Any],
    *,
    method_id: str,
    recal_stride_h: int = 12,
    settled_min_t0: int = 60,
) -> Dict[str, Any]:
    """Run strictly causal cold-start rollout and collect exact Surrogate vs. Raw SCADA pairs."""
    x_full = scada_data["X_full"]
    u_full = scada_data["U_full"]
    p_full = scada_data["P_full"].astype(np.float64)  # Raw SCADA [P_in_bar, P_out_bar]
    n_rows = int(scada_data["n_rows"])

    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov0_np = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))
    is_static_prior = method_id == "uncalibrated_prior"

    calibrator = None
    if not is_static_prior:
        calibrator = build_calibrator(
            method_id, model, normalizer, device, pvt_table=pvt_table, window_hours=48
        )
        calibrator.reset(prior_np, cov0_np)

    theta_curr = prior_np.copy()
    did_cold = False

    recal_origins = set(range(12 + int(recal_stride_h), n_rows - 1, int(recal_stride_h)))
    eval_168_origins = set(_eval_origins_list(n_rows=n_rows, stride_h=12))

    # 1h-ahead causal predictions aligned to target hour t = 13 .. 370
    t_1h: List[int] = []
    p_in_1h: List[float] = []
    p_out_1h: List[float] = []

    # 24h-ahead settled predictions (at lead step h=24, i.e., target t0 + 24, for t0 >= settled_min_t0)
    t_24h_target: List[int] = []
    p_in_24h_pred: List[float] = []
    p_out_24h_pred: List[float] = []
    p_in_24h_raw: List[float] = []
    p_out_24h_raw: List[float] = []

    # 168h-ahead settled predictions (all steps in rolling 168h windows for t0 >= settled_min_t0)
    p_in_168_pred: List[float] = []
    p_out_168_pred: List[float] = []
    p_in_168_raw: List[float] = []
    p_out_168_raw: List[float] = []

    # Multi-horizon accumulators for settled origins t0 >= settled_min_t0
    hz_pred: Dict[int, List[np.ndarray]] = {h: [] for h in DEFAULT_HORIZONS_H}
    hz_true: Dict[int, List[np.ndarray]] = {h: [] for h in DEFAULT_HORIZONS_H}

    for t_now in range(12, n_rows - 1):
        if (calibrator is not None) and (t_now in recal_origins):
            t_anc = max(12, t_now - 48)
            w_eff = t_now - t_anc
            win_a = slice_causal_window(x_full, u_full, p_full, t_anc, w_eff)
            a_tau = compute_lookback_excitation(p_full, t_anc - 12, t_now)
            res = calibrator.update(
                torch.from_numpy(win_a["X_hist"]),
                torch.from_numpy(win_a["P_0_ends"]),
                torch.from_numpy(win_a["U_fut"]),
                torch.from_numpy(win_a["P_true"]),
                float(a_tau),
                is_cold_start=(not did_cold),
            )
            did_cold = True
            theta_curr = np.asarray(res.theta_hat, dtype=np.float64).reshape(3)

        rem_h = (n_rows - 1) - t_now
        is_168 = t_now in eval_168_origins
        h_run = min(168, rem_h) if is_168 else min(24, rem_h)
        win_now = slice_causal_window(x_full, u_full, p_full, t_now, h_run)
        preds, _ = _surrogate_predict(
            model,
            normalizer,
            device,
            win_now["X_hist"],
            win_now["P_0_ends"],
            win_now["U_fut"],
            theta_curr,
            full_outputs=False,
        )
        p_pred = np.asarray(preds["P_ends_fut"], dtype=np.float64)
        p_true = np.asarray(win_now["P_true"], dtype=np.float64)

        t_next = t_now + 1
        t_1h.append(int(t_next))
        p_in_1h.append(float(p_pred[0, 0]))
        p_out_1h.append(float(p_pred[0, 1]))

        if t_now >= settled_min_t0:
            for h in DEFAULT_HORIZONS_H:
                if p_pred.shape[0] >= h:
                    hz_pred[h].append(p_pred[h - 1])
                    hz_true[h].append(p_true[h - 1])

            if p_pred.shape[0] >= 24:
                t_24h_target.append(int(t_now + 24))
                p_in_24h_pred.append(float(p_pred[23, 0]))
                p_out_24h_pred.append(float(p_pred[23, 1]))
                p_in_24h_raw.append(float(p_true[23, 0]))
                p_out_24h_raw.append(float(p_true[23, 1]))

            if is_168 and p_pred.shape[0] == 168:
                p_in_168_pred.extend(p_pred[:, 0].tolist())
                p_out_168_pred.extend(p_pred[:, 1].tolist())
                p_in_168_raw.extend(p_true[:, 0].tolist())
                p_out_168_raw.extend(p_true[:, 1].tolist())

    t_1h_arr = np.asarray(t_1h, dtype=np.int64)
    p1_pred = np.column_stack([p_in_1h, p_out_1h])
    p1_raw = p_full[t_1h_arr]
    set_mask = t_1h_arr >= (settled_min_t0 + 1)

    p24_pred = np.column_stack([p_in_24h_pred, p_out_24h_pred])
    p24_raw = np.column_stack([p_in_24h_raw, p_out_24h_raw])

    p168_pred = np.column_stack([p_in_168_pred, p_out_168_pred])
    p168_raw = np.column_stack([p_in_168_raw, p_out_168_raw])

    def _pack_metrics(pp: np.ndarray, pt: np.ndarray) -> Dict[str, Any]:
        return {
            "overall": _compute_regression_metrics(pp, pt),
            "inlet": _compute_regression_metrics(pp[:, 0], pt[:, 0]),
            "outlet": _compute_regression_metrics(pp[:, 1], pt[:, 1]),
            "dP": _compute_regression_metrics(pp[:, 0] - pp[:, 1], pt[:, 0] - pt[:, 1]),
        }

    horizons_settled: Dict[str, Any] = {}
    for h in DEFAULT_HORIZONS_H:
        pp_h = np.asarray(hz_pred[h], dtype=np.float64)
        pt_h = np.asarray(hz_true[h], dtype=np.float64)
        horizons_settled[f"h_{h:03d}"] = _pack_metrics(pp_h, pt_h)

    return {
        "t_1h": t_1h,
        "p_in_1h": _round_list(p_in_1h, 4),
        "p_out_1h": _round_list(p_out_1h, 4),
        "t_24h_target": t_24h_target,
        "p_in_24h_pred": _round_list(p_in_24h_pred, 4),
        "p_out_24h_pred": _round_list(p_out_24h_pred, 4),
        "p_in_24h_raw": _round_list(p_in_24h_raw, 4),
        "p_out_24h_raw": _round_list(p_out_24h_raw, 4),
        "p_in_168_pred": _round_list(p_in_168_pred, 4),
        "p_out_168_pred": _round_list(p_out_168_pred, 4),
        "p_in_168_raw": _round_list(p_in_168_raw, 4),
        "p_out_168_raw": _round_list(p_out_168_raw, 4),
        "metrics_vs_raw_scada": {
            "live_1h_all": _pack_metrics(p1_pred, p1_raw),
            "live_1h_settled": _pack_metrics(p1_pred[set_mask], p1_raw[set_mask]),
            "lead_24h_settled": _pack_metrics(p24_pred, p24_raw),
            "rolling_168h_settled": _pack_metrics(p168_pred, p168_raw),
            "horizons_settled": horizons_settled,
        },
    }


# ======================================================================
# Unified fig_bench05 ISO-216 A4 Publication Design System
# ======================================================================
A4_W, A4_H = 8.27, 11.69  # ISO 216 A4 Portrait (210 x 297 mm)

# Strictly consistent 3-color + neutral slate grammar (from fig_bench05, zero green):
#   Black (#000000)         = 1-D FVM PDE / Ground Truth / Primary Reference
#   Royal Cobalt (#005BBB)  = PI-GRU (and Inlet Station on single-model parity panels)
#   Vivid Crimson (#CC3311) = PI-LSTM (and Outlet Station on single-model parity panels)
#   Cool Slate (#475569)    = Settled Gate (60h), Cold Prior, Secondary Neutral Curves
C_PDE = "#000000"
C_SCADA = "#000000"
C_GRU = "#005BBB"
C_LSTM = "#CC3311"
C_GATE = "#475569"
C_MUTED = "#64748B"
C_SPINE = "#1E293B"
C_GRID = "#E2E8F0"
C_BORDER = "#CBD5E1"
C_LEGEND_EDGE = "#94A3B8"
C_BAND_LIGHT = "#F1F5F9"
C_BAND_MID = "#E2E8F0"

_CALLOUT_BBOX: Dict[str, Any] = dict(
    boxstyle="round,pad=0.28",
    facecolor="white",
    edgecolor=C_BORDER,
    lw=0.75,
    alpha=0.96,
)


def _apply_bench_style() -> None:
    """Apply the unified fig_bench05 ISO-216 A4 publication rcParams."""
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": C_SPINE,
            "axes.linewidth": 0.9,
            "font.size": 8.0,
            "axes.titlesize": 8.7,
            "axes.labelsize": 7.9,
            "legend.fontsize": 6.6,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "axes.grid": True,
            "grid.color": C_GRID,
            "grid.alpha": 0.9,
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
        }
    )


def _style_open_axes(ax: plt.Axes) -> None:
    """Apply fig_bench05 clean open-frame axes (no top/right spines)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _style_twin_axes(
    ax_l: plt.Axes,
    ax_r: plt.Axes,
    *,
    ylabel_r: str,
    right_color: str = C_PDE,
    ylim_r: Tuple[float, float] | None = None,
) -> None:
    """Apply fig_bench05 dual-axis styling (open top spine, crisp right spine & bold label)."""
    ax_l.set_zorder(ax_r.get_zorder() + 1)
    ax_l.patch.set_visible(False)
    ax_r.grid(False)
    ax_l.spines["top"].set_visible(False)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(right_color)
    ax_r.spines["right"].set_linewidth(1.0)
    ax_r.set_ylabel(ylabel_r, color=right_color, fontweight="bold")
    ax_r.tick_params(axis="y", colors=right_color)
    if ylim_r is not None:
        ax_r.set_ylim(*ylim_r)


def _add_master_legend(
    fig: plt.Figure,
    handles: Sequence[Any],
    *,
    ncol: int,
    y: float = 0.949,
    fontsize: float = 6.6,
    handlelength: float = 1.9,
    columnspacing: float = 0.95,
) -> None:
    """Place a single fig_bench05-style shared master legend directly below the suptitle."""
    fig.legend(
        handles=list(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        fontsize=fontsize,
        frameon=True,
        facecolor="white",
        edgecolor=C_LEGEND_EDGE,
        framealpha=0.98,
        handlelength=handlelength,
        columnspacing=columnspacing,
        borderpad=0.35,
    )


def _draw_parity_panel(
    ax: plt.Axes,
    x_in: np.ndarray,
    y_in: np.ndarray,
    x_out: np.ndarray,
    y_out: np.ndarray,
    *,
    title: str,
    stats: Mapping[str, Any],
    band_bar: float = 0.25,
    xlabel: str = "Raw SCADA Measured Pressure (bar abs)",
    ylabel: str = "Predicted Pressure (bar abs)",
    inlet_label: str = "Inlet Station",
    outlet_label: str = "Outlet Station",
    alpha: float = 0.78,
    ms: float = 14.0,
    show_legend: bool = False,
) -> None:
    all_x = np.concatenate([x_in, x_out])
    all_y = np.concatenate([y_in, y_out])
    lo = float(min(np.min(all_x), np.min(all_y)))
    hi = float(max(np.max(all_x), np.max(all_y)))
    pad = max(0.35, 0.05 * (hi - lo))
    grid = np.linspace(lo - pad, hi + pad, 100)

    ax.fill_between(
        grid,
        grid - 2.0 * band_bar,
        grid + 2.0 * band_bar,
        color=C_BAND_MID,
        alpha=0.60,
        label=f"±{2.0 * band_bar:.2f} bar",
        zorder=1,
    )
    ax.fill_between(
        grid,
        grid - band_bar,
        grid + band_bar,
        color=C_BORDER,
        alpha=0.68,
        label=f"±{band_bar:.2f} bar",
        zorder=2,
    )
    ax.plot(grid, grid, color=C_PDE, lw=1.25, ls="--", label="1:1 Identity", zorder=3)

    ax.scatter(
        x_in,
        y_in,
        s=ms,
        alpha=alpha,
        marker="o",
        color=C_GRU,
        edgecolors="white",
        linewidths=0.35,
        label=inlet_label,
        zorder=4,
    )
    ax.scatter(
        x_out,
        y_out,
        s=ms,
        alpha=alpha,
        marker="D",
        color=C_LSTM,
        edgecolors="white",
        linewidths=0.35,
        label=outlet_label,
        zorder=5,
    )

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontweight="bold", fontsize=8.5, pad=6)
    ax.set_xlabel(xlabel, fontsize=7.8, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=7.8, fontweight="bold")
    _style_open_axes(ax)

    box_txt = (
        f"RMSE = {stats['rmse']:.4f} bar\n"
        f"MAE  = {stats['mae']:.4f} bar\n"
        f"Bias = {stats['bias']:+.4f} bar\n"
        f"P95  = {stats['p95']:.4f} bar\n"
        f"R²   = {stats['r2']:.5f} (n={int(stats['n'])})"
    )
    ax.text(
        0.035,
        0.96,
        box_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.3,
        family="monospace",
        bbox=_CALLOUT_BBOX,
        zorder=14,
    )
    if show_legend:
        ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.96, edgecolor=C_BORDER)


def _plot_clean_hist(
    ax: plt.Axes,
    bins: np.ndarray,
    data: np.ndarray,
    *,
    color: str,
    label: str,
    ls: str = "-",
    fill_alpha: float = 0.12,
    lw: float = 1.65,
    zorder: int = 3,
) -> None:
    """Draw a smooth Gaussian KDE density curve with subtle light fill (no bars)."""
    from scipy.stats import gaussian_kde

    arr = np.asarray(data, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    xs = np.linspace(float(bins[0]), float(bins[-1]), 300)
    kde = gaussian_kde(arr)
    ys = kde(xs)
    if fill_alpha > 0.0:
        ax.fill_between(xs, 0.0, ys, color=color, alpha=fill_alpha, zorder=zorder - 0.5)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, label=label, zorder=zorder)


def _render_figures(bundle: Mapping[str, Any], fig_dir: Path) -> Dict[str, str]:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig_dir.mkdir(parents=True, exist_ok=True)
    _apply_bench_style()

    sc = bundle["scada_raw"]
    t_all = np.asarray(sc["t_h"], dtype=np.float64)
    p_in_raw = np.asarray(sc["p_in_bar"], dtype=np.float64)
    p_out_raw = np.asarray(sc["p_out_bar"], dtype=np.float64)
    q_in_raw = np.asarray(sc["q_in_raw"], dtype=np.float64)
    q_out_raw = np.asarray(sc["q_out_raw"], dtype=np.float64)
    dp_raw = p_in_raw - p_out_raw

    pde = bundle["pde_continuous"]
    p_in_pde = np.asarray(pde["p_in_bar"], dtype=np.float64)
    p_out_pde = np.asarray(pde["p_out_bar"], dtype=np.float64)
    dp_pde = p_in_pde - p_out_pde

    gru_i = bundle["models"]["PI-GRU"]["M6_iukf"]
    lstm_i = bundle["models"]["PI-LSTM"]["M6_iukf"]
    gru_h = bundle["models"]["PI-GRU"]["M6_huber"]
    lstm_h = bundle["models"]["PI-LSTM"]["M6_huber"]
    gru_u = bundle["models"]["PI-GRU"]["uncalibrated_prior"]

    t_1h = np.asarray(gru_i["t_1h"], dtype=np.int64)
    set_mask = t_1h >= 61
    pde_set_idx = np.arange(61, p_in_raw.shape[0])

    dp_gru = np.asarray(gru_i["p_in_1h"]) - np.asarray(gru_i["p_out_1h"])
    dp_lstm = np.asarray(lstm_i["p_in_1h"]) - np.asarray(lstm_i["p_out_1h"])
    res_in_gru = np.asarray(gru_i["p_in_1h"]) - p_in_raw[t_1h]
    res_out_gru = np.asarray(gru_i["p_out_1h"]) - p_out_raw[t_1h]
    res_dp_gru = dp_gru - dp_raw[t_1h]
    res_in_lstm = np.asarray(lstm_i["p_in_1h"]) - p_in_raw[t_1h]
    res_out_lstm = np.asarray(lstm_i["p_out_1h"]) - p_out_raw[t_1h]
    res_dp_lstm = dp_lstm - dp_raw[t_1h]
    res_in_pde = p_in_pde - p_in_raw
    res_out_pde = p_out_pde - p_out_raw
    res_dp_pde = dp_pde - dp_raw

    # ------------------------------------------------------------------
    # Fig Bench-01 (A4 Portrait): Pressures + Mass Flows (Rows 1-3) & Residual Distributions (Row 4)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(A4_W, A4_H))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.02, 1.02, 1.02, 1.08], hspace=0.44, wspace=0.28)
    fig.suptitle(
        "Surrogates (PI-GRU & PI-LSTM M6_iukf, 1h Causal) & 1-D FVM PDE\n"
        "vs. Raw SCADA Pressures, Boundary Mass Flows & Settled Residual Densities",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )
    master_handles_01 = [
        Line2D([0], [0], color=C_SCADA, lw=2.0, ls="-", label="Raw SCADA (Actual)"),
        Line2D([0], [0], color=C_PDE, lw=1.45, ls="--", marker="s", ms=3.4, markeredgecolor="white", markeredgewidth=0.4, label="1-D FVM PDE (Cont.)"),
        Line2D([0], [0], color=C_GRU, lw=1.65, ls="-", marker="o", ms=3.8, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU (M6_iukf, 1h)"),
        Line2D([0], [0], color=C_LSTM, lw=1.65, ls="-", marker="D", ms=3.6, markeredgecolor="white", markeredgewidth=0.4, label="PI-LSTM (M6_iukf, 1h)"),
        Line2D([0], [0], color=C_MUTED, lw=1.1, ls="-", label="SCADA Mass Flow Q (Right)"),
    ]
    _add_master_legend(fig, master_handles_01, ncol=5, y=0.949, fontsize=6.45, columnspacing=0.85)

    # Panel A: Inlet P + Inlet Mass Flow Q_in
    ax0 = fig.add_subplot(gs[0, :])
    ax0_q = ax0.twinx()
    _style_twin_axes(ax0, ax0_q, ylabel_r="Inlet Q_in (kg/s)", right_color=C_GATE, ylim_r=(30.0, 170.0))
    ax0_q.fill_between(t_all, 30.0, q_in_raw, color=C_GRID, alpha=0.45, zorder=0)
    ax0_q.plot(t_all, q_in_raw, color=C_MUTED, lw=0.95, alpha=0.80, zorder=1)

    ax0.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax0.plot(t_all, p_in_raw, color=C_SCADA, lw=1.95, zorder=3)
    ax0.plot(
        t_1h, gru_i["p_in_1h"], color=C_GRU, lw=1.35, ls="-",
        marker="o", ms=3.1, markevery=(0, 24), markeredgecolor="white", markeredgewidth=0.4, zorder=5,
    )
    ax0.plot(
        t_1h, lstm_i["p_in_1h"], color=C_LSTM, lw=1.25, ls="-",
        marker="D", ms=2.9, markevery=(12, 24), markeredgecolor="white", markeredgewidth=0.4, zorder=6,
    )
    ax0.plot(
        t_all, p_in_pde, color=C_PDE, lw=1.15, ls="--",
        marker="s", ms=2.8, markevery=(6, 36), markeredgecolor="white", markeredgewidth=0.4, zorder=7,
    )
    ax0.text(63.5, 70.6, "Settled Gate (t ≥ 60h)", fontsize=6.2, color=C_GATE, va="top", ha="left", fontweight="bold")
    ax0.set_ylabel("Inlet P (bar abs)", fontweight="bold")
    ax0.set_xlim(0.0, 370.0)
    ax0.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax0.set_title("A. Inlet Station Pressure & Raw SCADA Inlet Mass Flow (Q_in)", fontweight="bold", pad=6)

    # Panel B: Outlet P + Outlet Mass Flow Q_out
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    ax1_q = ax1.twinx()
    _style_twin_axes(ax1, ax1_q, ylabel_r="Outlet Q_out (kg/s)", right_color=C_GATE, ylim_r=(104.0, 124.0))
    ax1_q.fill_between(t_all, 104.0, q_out_raw, color=C_GRID, alpha=0.45, zorder=0)
    ax1_q.plot(t_all, q_out_raw, color=C_MUTED, lw=0.95, alpha=0.80, zorder=1)

    ax1.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax1.plot(t_all, p_out_raw, color=C_SCADA, lw=1.95, zorder=3)
    ax1.plot(
        t_1h, gru_i["p_out_1h"], color=C_GRU, lw=1.35, ls="-",
        marker="o", ms=3.1, markevery=(0, 24), markeredgecolor="white", markeredgewidth=0.4, zorder=5,
    )
    ax1.plot(
        t_1h, lstm_i["p_out_1h"], color=C_LSTM, lw=1.25, ls="-",
        marker="D", ms=2.9, markevery=(12, 24), markeredgecolor="white", markeredgewidth=0.4, zorder=6,
    )
    ax1.plot(
        t_all, p_out_pde, color=C_PDE, lw=1.15, ls="--",
        marker="s", ms=2.8, markevery=(6, 36), markeredgecolor="white", markeredgewidth=0.4, zorder=7,
    )
    ax1.set_ylabel("Outlet P (bar abs)", fontweight="bold")
    ax1.set_title("B. Outlet Station Pressure & Raw SCADA Outlet Mass Flow (Q_out)", fontweight="bold", pad=6)

    # Panel C: Delta P + Inlet & Outlet Mass Flows
    ax2 = fig.add_subplot(gs[2, :], sharex=ax0)
    ax2_q = ax2.twinx()
    _style_twin_axes(ax2, ax2_q, ylabel_r="Mass Flow Q_in / Q_out (kg/s)", right_color=C_GATE, ylim_r=(30.0, 170.0))
    ax2_q.plot(t_all, q_in_raw, color=C_MUTED, lw=0.95, alpha=0.75, zorder=1)
    ax2_q.plot(t_all, q_out_raw, color=C_GATE, lw=0.95, ls=":", alpha=0.82, zorder=1)

    ax2.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax2.plot(t_all, dp_raw, color=C_SCADA, lw=1.85, zorder=3)
    ax2.plot(
        t_1h, dp_gru, color=C_GRU, lw=1.35, ls="-",
        marker="o", ms=3.1, markevery=(0, 24), markeredgecolor="white", markeredgewidth=0.4, zorder=5,
    )
    ax2.plot(
        t_1h, dp_lstm, color=C_LSTM, lw=1.25, ls="-",
        marker="D", ms=2.9, markevery=(12, 24), markeredgecolor="white", markeredgewidth=0.4, zorder=6,
    )
    ax2.plot(
        t_all, dp_pde, color=C_PDE, lw=1.15, ls="--",
        marker="s", ms=2.8, markevery=(6, 36), markeredgecolor="white", markeredgewidth=0.4, zorder=7,
    )
    ax2.text(
        0.012,
        0.06,
        "Right Axis: Q_in (solid slate) · Q_out (dotted slate)",
        transform=ax2.transAxes,
        va="bottom",
        ha="left",
        fontsize=5.8,
        color=C_GATE,
        bbox=_CALLOUT_BBOX,
        zorder=14,
    )
    ax2.set_ylabel("ΔP = P_in − P_out (bar)", fontweight="bold")
    ax2.set_xlabel("Online Deployment Time t (hours)", fontweight="bold")
    ax2.set_title("C. Trunkline Pressure Drop ΔP & Boundary Mass Flows (Q_in, Q_out)", fontweight="bold", pad=6)

    # Row 4 (Panels D1, D2, D3): Settled 1h Residual Distributions Directly vs. Raw SCADA
    dist_specs = [
        (
            gs[3, 0],
            "D1. Inlet P Residuals",
            res_in_gru[set_mask],
            res_in_lstm[set_mask],
            res_in_pde[pde_set_idx],
            "Inlet Err (bar)",
            (-0.45, 0.45),
        ),
        (
            gs[3, 1],
            "D2. Outlet P Residuals",
            res_out_gru[set_mask],
            res_out_lstm[set_mask],
            res_out_pde[pde_set_idx],
            "Outlet Err (bar)",
            (-0.35, 0.35),
        ),
        (
            gs[3, 2],
            "D3. Trunkline ΔP Residuals",
            res_dp_gru[set_mask],
            res_dp_lstm[set_mask],
            res_dp_pde[pde_set_idx],
            "ΔP Err (bar)",
            (-0.50, 0.50),
        ),
    ]
    for col_i, (slot, title, eg, el, ep, xlbl, xlim) in enumerate(dist_specs):
        axd = fig.add_subplot(slot)
        bins = np.linspace(xlim[0], xlim[1], 180)
        axd.axvspan(-0.25, 0.25, color=C_BAND_LIGHT, alpha=0.90, zorder=0)
        axd.axvline(0.0, color=C_GATE, lw=1.0, ls=":", zorder=2)
        _plot_clean_hist(axd, bins, ep, color=C_PDE, ls="--", fill_alpha=0.10, lw=1.65, label="", zorder=4)
        _plot_clean_hist(axd, bins, eg, color=C_GRU, ls="-", fill_alpha=0.07, lw=1.65, label="", zorder=5)
        _plot_clean_hist(axd, bins, el, color=C_LSTM, ls="-", fill_alpha=0.07, lw=1.65, label="", zorder=6)
        kde_txt = (
            "Model     μ      σ\n"
            f"GRU  {np.mean(eg):+.3f}  {np.std(eg):.3f}\n"
            f"LSTM {np.mean(el):+.3f}  {np.std(el):.3f}\n"
            f"PDE  {np.mean(ep):+.3f}  {np.std(ep):.3f}"
        )
        axd.text(
            0.03,
            0.96,
            kde_txt,
            transform=axd.transAxes,
            va="top",
            ha="left",
            fontsize=5.35,
            family="monospace",
            bbox=_CALLOUT_BBOX,
            zorder=14,
        )
        axd.set_xlim(xlim)
        axd.set_ylim(0.0, axd.get_ylim()[1] * 1.46)
        axd.set_xlabel(xlbl, fontsize=7.6, fontweight="bold")
        if col_i == 0:
            axd.set_ylabel("Smooth Density (KDE)", fontsize=7.8, fontweight="bold")
        axd.set_title(title, fontweight="bold", fontsize=8.4, pad=6)
        _style_open_axes(axd)

    fig.subplots_adjust(left=0.095, right=0.905, top=0.902, bottom=0.048)
    p1 = fig_dir / "fig_bench01_surrogates_vs_raw_scada_traces.png"
    fig.savefig(p1, dpi=300, facecolor="white")
    fig.savefig(p1.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig Bench-02 (A4 Portrait, 3x2): Parity Plots Strictly Against Raw SCADA
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(A4_W, A4_H))
    fig.suptitle(
        "Parity Plots: Predicted Endpoint Pressures & ΔP Directly vs. Raw SCADA\n"
        "Settled Deployment (t ≥ 61h) · 1h Live, 24h Lead, 1-D FVM PDE & Trunkline ΔP",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )
    master_handles_02 = [
        Line2D([0], [0], color=C_PDE, lw=1.35, ls="--", label="1:1 Identity"),
        Patch(facecolor=C_BORDER, alpha=0.72, edgecolor="none", label="±0.25 bar Band"),
        Patch(facecolor=C_BAND_MID, alpha=0.65, edgecolor="none", label="±0.50 bar Band"),
        Line2D([0], [0], color="none", marker="o", ms=5.0, markerfacecolor=C_GRU, markeredgecolor="white", markeredgewidth=0.45, label="Inlet Station (A–E)"),
        Line2D([0], [0], color="none", marker="D", ms=4.8, markerfacecolor=C_LSTM, markeredgecolor="white", markeredgewidth=0.45, label="Outlet Station (A–E)"),
    ]
    _add_master_legend(fig, master_handles_02, ncol=5, y=0.949, fontsize=6.5, columnspacing=0.90)

    _draw_parity_panel(
        axes[0, 0],
        p_in_raw[t_1h[set_mask]],
        np.asarray(gru_i["p_in_1h"])[set_mask],
        p_out_raw[t_1h[set_mask]],
        np.asarray(gru_i["p_out_1h"])[set_mask],
        title="A. PI-GRU (M6_iukf · 1h) vs. Raw SCADA",
        stats=gru_i["metrics_vs_raw_scada"]["live_1h_settled"]["overall"],
        band_bar=0.25,
    )
    _draw_parity_panel(
        axes[0, 1],
        p_in_raw[t_1h[set_mask]],
        np.asarray(lstm_i["p_in_1h"])[set_mask],
        p_out_raw[t_1h[set_mask]],
        np.asarray(lstm_i["p_out_1h"])[set_mask],
        title="B. PI-LSTM (M6_iukf · 1h) vs. Raw SCADA",
        stats=lstm_i["metrics_vs_raw_scada"]["live_1h_settled"]["overall"],
        band_bar=0.25,
    )
    _draw_parity_panel(
        axes[1, 0],
        np.asarray(gru_i["p_in_24h_raw"]),
        np.asarray(gru_i["p_in_24h_pred"]),
        np.asarray(gru_i["p_out_24h_raw"]),
        np.asarray(gru_i["p_out_24h_pred"]),
        title="C. PI-GRU (M6_iukf · 24h Lead) vs. Raw SCADA",
        stats=gru_i["metrics_vs_raw_scada"]["lead_24h_settled"]["overall"],
        band_bar=0.25,
    )
    _draw_parity_panel(
        axes[1, 1],
        np.asarray(lstm_i["p_in_24h_raw"]),
        np.asarray(lstm_i["p_in_24h_pred"]),
        np.asarray(lstm_i["p_out_24h_raw"]),
        np.asarray(lstm_i["p_out_24h_pred"]),
        title="D. PI-LSTM (M6_iukf · 24h Lead) vs. Raw SCADA",
        stats=lstm_i["metrics_vs_raw_scada"]["lead_24h_settled"]["overall"],
        band_bar=0.25,
    )
    _draw_parity_panel(
        axes[2, 0],
        p_in_raw[pde_set_idx],
        p_in_pde[pde_set_idx],
        p_out_raw[pde_set_idx],
        p_out_pde[pde_set_idx],
        title="E. 1-D FVM PDE (Continuous) vs. Raw SCADA",
        stats=pde["metrics_vs_raw_scada_settled"]["overall"],
        band_bar=0.25,
    )

    # Panel F: Delta P Parity (PI-GRU vs PI-LSTM vs Raw SCADA Delta P, 1h settled)
    ax_dp = axes[2, 1]
    dp_raw_s = dp_raw[t_1h[set_mask]]
    dp_gru_s = dp_gru[set_mask]
    dp_lstm_s = dp_lstm[set_mask]
    lo = float(min(np.min(dp_raw_s), np.min(dp_gru_s), np.min(dp_lstm_s)))
    hi = float(max(np.max(dp_raw_s), np.max(dp_gru_s), np.max(dp_lstm_s)))
    pad = max(0.25, 0.06 * (hi - lo))
    grid = np.linspace(lo - pad, hi + pad, 100)
    ax_dp.fill_between(grid, grid - 0.50, grid + 0.50, color=C_BAND_MID, alpha=0.60, zorder=1)
    ax_dp.fill_between(grid, grid - 0.25, grid + 0.25, color=C_BORDER, alpha=0.68, zorder=2)
    ax_dp.plot(grid, grid, color=C_PDE, lw=1.25, ls="--", zorder=3)
    ax_dp.scatter(dp_raw_s, dp_gru_s, s=14, alpha=0.76, marker="o", color=C_GRU, edgecolors="white", linewidths=0.35, label="PI-GRU (M6_iukf)", zorder=4)
    ax_dp.scatter(dp_raw_s, dp_lstm_s, s=14, alpha=0.76, marker="D", color=C_LSTM, edgecolors="white", linewidths=0.35, label="PI-LSTM (M6_iukf)", zorder=5)
    ax_dp.set_xlim(lo - pad, hi + pad)
    ax_dp.set_ylim(lo - pad, hi + pad)
    ax_dp.set_aspect("equal", adjustable="box")
    ax_dp.set_title("F. Trunkline ΔP Parity (1h Settled) vs. Raw SCADA", fontweight="bold", fontsize=8.5, pad=6)
    ax_dp.set_xlabel("Raw SCADA ΔP = P_in − P_out (bar)", fontsize=7.8, fontweight="bold")
    ax_dp.set_ylabel("Predicted ΔP (bar)", fontsize=7.8, fontweight="bold")
    _style_open_axes(ax_dp)
    sg = gru_i["metrics_vs_raw_scada"]["live_1h_settled"]["dP"]
    sl = lstm_i["metrics_vs_raw_scada"]["live_1h_settled"]["dP"]
    ax_dp.text(
        0.035,
        0.96,
        (
            f"PI-GRU  ΔP: RMSE={sg['rmse']:.4f} | R²={sg['r2']:.4f}\n"
            f"PI-LSTM ΔP: RMSE={sl['rmse']:.4f} | R²={sl['r2']:.4f}\n"
            f"Bias: GRU {sg['bias']:+.4f} | LSTM {sl['bias']:+.4f}"
        ),
        transform=ax_dp.transAxes,
        va="top",
        ha="left",
        fontsize=6.0,
        family="monospace",
        bbox=_CALLOUT_BBOX,
        zorder=14,
    )
    ax_dp.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.96, edgecolor=C_BORDER)

    fig.subplots_adjust(left=0.095, right=0.965, top=0.902, bottom=0.048, hspace=0.30, wspace=0.22)
    p2 = fig_dir / "fig_bench02_parity_plots_vs_raw_scada.png"
    fig.savefig(p2, dpi=300, facecolor="white")
    fig.savefig(p2.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig Bench-03 (A4 Portrait, 3x1): Head-to-Head Benchmark Summary Strictly vs. Raw SCADA
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(A4_W, A4_H))
    fig.suptitle(
        "Head-to-Head Benchmark Strictly Against Raw SCADA Pressure Telemetry\n"
        "Settled Deployment (t ≥ 61h) · Multi-Horizon RMSE, Endpoint Breakdown & 1h Residual Density",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )
    # Ordered column-major for ncol=3: Col 1 = Baselines, Col 2 = PI-GRU, Col 3 = PI-LSTM
    master_handles_03 = [
        Line2D([0], [0], color=C_PDE, lw=1.9, ls="-", marker="s", ms=4.2, markeredgecolor="white", markeredgewidth=0.45, label="1-D FVM PDE (Cont.)"),
        Line2D([0], [0], color=C_GATE, lw=1.55, ls="-.", marker="v", ms=4.2, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU (Cold Prior)"),
        Line2D([0], [0], color=C_GRU, lw=1.9, ls="-", marker="o", ms=4.4, markeredgecolor="white", markeredgewidth=0.45, label="PI-GRU (M6_iukf)"),
        Line2D([0], [0], color=C_GRU, lw=1.55, ls="--", marker="o", ms=4.2, markerfacecolor="white", markeredgewidth=1.05, label="PI-GRU (M6_huber)"),
        Line2D([0], [0], color=C_LSTM, lw=1.9, ls="-", marker="D", ms=4.2, markeredgecolor="white", markeredgewidth=0.45, label="PI-LSTM (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.55, ls="--", marker="D", ms=4.0, markerfacecolor="white", markeredgewidth=1.05, label="PI-LSTM (M6_huber)"),
    ]
    _add_master_legend(fig, master_handles_03, ncol=3, y=0.952, fontsize=6.7, columnspacing=1.35)

    # Panel A: Multi-Horizon RMSE Curve vs Raw SCADA
    ax = axes[0]
    hs = list(DEFAULT_HORIZONS_H)
    for mh in (1, 24, 168):
        ax.axvline(mh, color=C_BORDER, ls=":", lw=0.9, zorder=1)
    pde_set_rmse = pde["metrics_vs_raw_scada_settled"]["overall"]["rmse"]
    ax.axhline(pde_set_rmse, color=C_PDE, ls="-", lw=1.8, zorder=3)
    ax.plot(
        [1, 24, 48, 72, 120, 168],
        [pde_set_rmse] * 6,
        color=C_PDE,
        ls="none",
        marker="s",
        ms=3.6,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=4,
    )

    series_03a = (
        ("Cold Prior", gru_u, C_GATE, "-.", "v", False, 1.55, 4.2, 4),
        ("GRU M6_iukf", gru_i, C_GRU, "-", "o", False, 1.90, 4.4, 6),
        ("GRU M6_huber", gru_h, C_GRU, "--", "o", True, 1.55, 4.2, 5),
        ("LSTM M6_iukf", lstm_i, C_LSTM, "-", "D", False, 1.90, 4.2, 7),
        ("LSTM M6_huber", lstm_h, C_LSTM, "--", "D", True, 1.55, 4.0, 6),
    )
    vals_03a: Dict[str, List[float]] = {}
    for key, obj, col, ls, mk, hollow, lw, ms, zo in series_03a:
        ys = [obj["metrics_vs_raw_scada"]["horizons_settled"][f"h_{h:03d}"]["overall"]["rmse"] for h in hs]
        vals_03a[key] = ys
        mk_kw = (
            dict(markerfacecolor="white", markeredgewidth=1.05)
            if hollow
            else dict(markeredgecolor="white", markeredgewidth=0.45)
        )
        ax.plot(hs, ys, color=col, ls=ls, marker=mk, ms=ms, lw=lw, zorder=zo, **mk_kw)

    i24 = hs.index(24)
    tbl_03a = (
        "Settled Lead RMSE (bar)\n"
        "Model          1h    24h   168h\n"
        f"PDE Cont.   {pde_set_rmse:.3f}  {pde_set_rmse:.3f}  {pde_set_rmse:.3f}\n"
        f"LSTM iUKF   {vals_03a['LSTM M6_iukf'][0]:.3f}  {vals_03a['LSTM M6_iukf'][i24]:.3f}  {vals_03a['LSTM M6_iukf'][-1]:.3f}\n"
        f"LSTM Huber  {vals_03a['LSTM M6_huber'][0]:.3f}  {vals_03a['LSTM M6_huber'][i24]:.3f}  {vals_03a['LSTM M6_huber'][-1]:.3f}\n"
        f"GRU  iUKF   {vals_03a['GRU M6_iukf'][0]:.3f}  {vals_03a['GRU M6_iukf'][i24]:.3f}  {vals_03a['GRU M6_iukf'][-1]:.3f}\n"
        f"GRU  Huber  {vals_03a['GRU M6_huber'][0]:.3f}  {vals_03a['GRU M6_huber'][i24]:.3f}  {vals_03a['GRU M6_huber'][-1]:.3f}\n"
        f"Cold Prior  {vals_03a['Cold Prior'][0]:.3f}  {vals_03a['Cold Prior'][i24]:.3f}  {vals_03a['Cold Prior'][-1]:.3f}"
    )
    ax.text(
        0.02,
        0.96,
        tbl_03a,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        family="monospace",
        bbox=_CALLOUT_BBOX,
        zorder=14,
    )
    ax.annotate(
        f"1-D FVM PDE Cont. ({pde_set_rmse:.4f} bar)",
        xy=(142.0, pde_set_rmse),
        xytext=(142.0, 0.24),
        fontsize=6.2,
        fontweight="bold",
        color=C_PDE,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C_PDE, lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_PDE, lw=0.95, shrinkA=2, shrinkB=3),
        zorder=15,
    )
    ax.set_xticks([1, 24, 48, 72, 120, 168])
    ax.set_xticklabels(["1h", "24h", "48h", "72h", "120h", "168h"])
    ax.set_xlim(-5.0, 176.0)
    ax.set_ylim(0.0, max(vals_03a["Cold Prior"]) * 1.12)
    ax.set_xlabel("Forecast Lead Horizon h (hours)", fontweight="bold")
    ax.set_ylabel("Pressure RMSE vs. Raw SCADA (bar)", fontweight="bold")
    ax.set_title("A. Multi-Horizon Endpoint Pressure RMSE vs. Raw SCADA", fontweight="bold", pad=6)
    _style_open_axes(ax)

    # Panel B: Endpoint & Horizon Breakdown Curves (1h, 24h & 168h Settled vs Raw SCADA)
    ax = axes[1]
    cats = ["1h Inlet P", "1h Outlet P", "1h ΔP", "24h Overall", "168h Overall"]
    x = np.arange(len(cats))
    v_gru = [
        gru_i["metrics_vs_raw_scada"]["live_1h_settled"]["inlet"]["rmse"],
        gru_i["metrics_vs_raw_scada"]["live_1h_settled"]["outlet"]["rmse"],
        gru_i["metrics_vs_raw_scada"]["live_1h_settled"]["dP"]["rmse"],
        gru_i["metrics_vs_raw_scada"]["lead_24h_settled"]["overall"]["rmse"],
        gru_i["metrics_vs_raw_scada"]["rolling_168h_settled"]["overall"]["rmse"],
    ]
    v_lstm = [
        lstm_i["metrics_vs_raw_scada"]["live_1h_settled"]["inlet"]["rmse"],
        lstm_i["metrics_vs_raw_scada"]["live_1h_settled"]["outlet"]["rmse"],
        lstm_i["metrics_vs_raw_scada"]["live_1h_settled"]["dP"]["rmse"],
        lstm_i["metrics_vs_raw_scada"]["lead_24h_settled"]["overall"]["rmse"],
        lstm_i["metrics_vs_raw_scada"]["rolling_168h_settled"]["overall"]["rmse"],
    ]
    v_pde = [
        pde["metrics_vs_raw_scada_settled"]["inlet"]["rmse"],
        pde["metrics_vs_raw_scada_settled"]["outlet"]["rmse"],
        pde["metrics_vs_raw_scada_settled"]["dP"]["rmse"],
        pde["metrics_vs_raw_scada_settled"]["overall"]["rmse"],
        pde["metrics_vs_raw_scada_settled"]["overall"]["rmse"],
    ]
    ax.plot(x, v_pde, color=C_PDE, lw=1.8, ls="-", marker="s", ms=4.6, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
    ax.plot(x, v_gru, color=C_GRU, lw=1.95, ls="-", marker="o", ms=5.0, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax.plot(x, v_lstm, color=C_LSTM, lw=1.95, ls="-", marker="D", ms=4.7, markeredgecolor="white", markeredgewidth=0.5, zorder=6)

    # Clean fig_bench05-style monospace summary table (eliminates colliding per-point labels)
    tbl_03b = (
        "Settled RMSE Breakdown (bar)\n"
        "Metric         LSTM    GRU    PDE\n"
        f"1h Inlet P    {v_lstm[0]:.3f}  {v_gru[0]:.3f}  {v_pde[0]:.3f}\n"
        f"1h Outlet P   {v_lstm[1]:.3f}  {v_gru[1]:.3f}  {v_pde[1]:.3f}\n"
        f"1h ΔP         {v_lstm[2]:.3f}  {v_gru[2]:.3f}  {v_pde[2]:.3f}\n"
        f"24h Overall   {v_lstm[3]:.3f}  {v_gru[3]:.3f}  {v_pde[3]:.3f}\n"
        f"168h Roll     {v_lstm[4]:.3f}  {v_gru[4]:.3f}  {v_pde[4]:.3f}"
    )
    ax.text(
        0.02,
        0.96,
        tbl_03b,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.0,
        family="monospace",
        bbox=_CALLOUT_BBOX,
        zorder=14,
    )
    # Well-separated right-endpoint callouts at 168h Overall
    for val, col, dy in ((v_gru[4], C_GRU, 0.006), (v_lstm[4], C_LSTM, -0.008), (v_pde[4], C_PDE, 0.006)):
        ax.text(
            4.08,
            val + dy,
            f"{val:.3f} bar",
            ha="left",
            va="center",
            fontsize=6.6,
            color=col,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.90),
            zorder=12,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontweight="bold")
    ax.set_xlim(-0.30, 4.58)
    ax.set_ylim(0.0, max(v_gru + v_lstm) * 1.24)
    ax.set_ylabel("Pressure RMSE vs. Raw SCADA (bar)", fontweight="bold")
    ax.set_title("B. Endpoint & Horizon Breakdown Directly vs. Raw SCADA", fontweight="bold", pad=6)
    _style_open_axes(ax)

    # Panel C: Residual Distribution (Pred - Raw SCADA, 1h settled)
    ax = axes[2]
    e_gru = np.concatenate([res_in_gru[set_mask], res_out_gru[set_mask]])
    e_lstm = np.concatenate([res_in_lstm[set_mask], res_out_lstm[set_mask]])
    e_pde = np.concatenate([res_in_pde[pde_set_idx], res_out_pde[pde_set_idx]])
    bins = np.linspace(-0.45, 0.45, 240)
    ax.axvspan(-0.25, 0.25, color=C_BAND_LIGHT, alpha=0.90, zorder=0)
    ax.axvline(0.0, color=C_GATE, lw=1.0, ls=":", zorder=2)
    _plot_clean_hist(ax, bins, e_pde, color=C_PDE, ls="-", fill_alpha=0.11, lw=1.80, label="", zorder=4)
    _plot_clean_hist(ax, bins, e_gru, color=C_GRU, ls="-", fill_alpha=0.06, lw=1.75, label="", zorder=5)
    _plot_clean_hist(ax, bins, e_lstm, color=C_LSTM, ls="-", fill_alpha=0.06, lw=1.75, label="", zorder=6)

    kde_03c = (
        "Settled 1h Overall Residual (bar)\n"
        f"PDE       : μ={np.mean(e_pde):+.4f} · σ={np.std(e_pde):.4f}\n"
        f"PI-GRU M6 : μ={np.mean(e_gru):+.4f} · σ={np.std(e_gru):.4f}\n"
        f"PI-LSTM M6: μ={np.mean(e_lstm):+.4f} · σ={np.std(e_lstm):.4f}"
    )
    ax.text(
        0.02,
        0.96,
        kde_03c,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.1,
        family="monospace",
        bbox=_CALLOUT_BBOX,
        zorder=14,
    )
    ax.text(
        0.24,
        ax.get_ylim()[1] * 1.15,
        "±0.25 bar band",
        ha="right",
        va="top",
        fontsize=6.2,
        color=C_MUTED,
        fontweight="bold",
        zorder=10,
    )
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.24)
    ax.set_xlabel("Pressure Residual: Pred − Raw SCADA (bar)", fontweight="bold")
    ax.set_ylabel("Smooth Density (KDE)", fontweight="bold")
    ax.set_title("C. Settled 1h Overall Endpoint Residual Density (KDE) vs. Raw SCADA", fontweight="bold", pad=6)
    _style_open_axes(ax)

    fig.subplots_adjust(left=0.095, right=0.955, top=0.878, bottom=0.048, hspace=0.36)
    p3 = fig_dir / "fig_bench03_rmse_benchmark_vs_raw_scada.png"
    fig.savefig(p3, dpi=300, facecolor="white")
    fig.savefig(p3.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    return {
        "fig_bench01_surrogates_vs_raw_scada_traces": str(p1),
        "fig_bench02_parity_plots_vs_raw_scada": str(p2),
        "fig_bench03_rmse_benchmark_vs_raw_scada": str(p3),
    }


def _trailing_rms_1d(vals: np.ndarray, window: int = 12) -> np.ndarray:
    """Causal trailing RMS over finite entries of `vals`."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    for i in range(arr.shape[0]):
        seg = arr[max(0, i - window + 1) : i + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[i] = float(np.sqrt(np.mean(fin * fin)))
    return out


def _trailing_mean_1d(vals: np.ndarray, window: int = 12) -> np.ndarray:
    """Causal trailing mean over finite entries of `vals` (for trailing MAPE %)."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    for i in range(arr.shape[0]):
        seg = arr[max(0, i - window + 1) : i + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[i] = float(np.mean(fin))
    return out


def _render_param_linepack_overlay_figure(
    ts_bundle: Mapping[str, Any],
    fig_dir: Path,
) -> Path:
    """Render ISO 216 A4 portrait overlay of conditioned parameters vs. Linepack MAPE (%) & deployment RMSE."""
    from matplotlib.lines import Line2D

    fig_dir.mkdir(parents=True, exist_ok=True)
    _apply_bench_style()

    gru = ts_bundle["models"]["PI-GRU"]
    lstm = ts_bundle["models"]["PI-LSTM"]
    ref = ts_bundle["pde_reference"]
    lp_pde = np.asarray(ts_bundle["scada"]["lp_pde_t"], dtype=np.float64)

    t_param = np.asarray(gru["M6_iukf"]["param_timeline"]["t_h"], dtype=np.float64)
    t_1h = np.asarray(gru["M6_iukf"]["hourly_1h"]["t_h"], dtype=np.int64)
    t_24 = np.asarray(gru["M6_iukf"]["horizon_24h"]["t0_h"], dtype=np.float64)
    t_168 = np.asarray(gru["M6_iukf"]["rolling_168h"]["t0_h"], dtype=np.float64)

    # Exact 1h APE (%) -> 12h causal trailing Linepack MAPE (%)
    lp_ape_gru = (
        np.asarray(gru["M6_iukf"]["hourly_1h"]["lp_1h_ape_pct"], dtype=np.float64)
        if "lp_1h_ape_pct" in gru["M6_iukf"]["hourly_1h"]
        else np.abs(np.asarray(gru["M6_iukf"]["hourly_1h"]["lp_1h_err_t"], dtype=np.float64)) / lp_pde[t_1h] * 100.0
    )
    lp_ape_lstm = (
        np.asarray(lstm["M6_iukf"]["hourly_1h"]["lp_1h_ape_pct"], dtype=np.float64)
        if "lp_1h_ape_pct" in lstm["M6_iukf"]["hourly_1h"]
        else np.abs(np.asarray(lstm["M6_iukf"]["hourly_1h"]["lp_1h_err_t"], dtype=np.float64)) / lp_pde[t_1h] * 100.0
    )
    lp_mape_gru = _trailing_mean_1d(lp_ape_gru, window=12)
    lp_mape_lstm = _trailing_mean_1d(lp_ape_lstm, window=12)

    # Exact 168h rolling Linepack MAPE (%)
    lp168_mape_gru = np.asarray(gru["M6_iukf"]["rolling_168h"]["lp_168h_mape_pct"], dtype=np.float64)
    lp168_mape_lstm = np.asarray(lstm["M6_iukf"]["rolling_168h"]["lp_168h_mape_pct"], dtype=np.float64)
    p168_lstm = np.asarray(lstm["M6_iukf"]["rolling_168h"]["p_168h_rmse"], dtype=np.float64)
    p24_lstm = np.asarray(lstm["M6_iukf"]["horizon_24h"]["p_24h_rmse"], dtype=np.float64)

    fig, axes = plt.subplots(4, 1, figsize=(A4_W, A4_H), sharex=True)
    fig.suptitle(
        "Conditioned Physical Parameters vs. Linepack MAPE (%) & Deployment Stability\n"
        "Left Axis: Online M6_iukf Parameters (Blue/Red) · Right Axis: Error Curves (Black/Slate · 371h SCADA)",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )

    master_handles_04 = [
        Line2D([0], [0], color=C_PDE, lw=1.35, ls=":", label="PDE Ref (θ*)"),
        Line2D([0], [0], color=C_GRU, lw=1.9, ls="-", marker="o", ms=4.2, markeredgecolor="white", markeredgewidth=0.45, label="PI-GRU Param (Left)"),
        Line2D([0], [0], color=C_LSTM, lw=1.9, ls="-", marker="D", ms=4.0, markeredgecolor="white", markeredgewidth=0.45, label="PI-LSTM Param (Left)"),
        Line2D([0], [0], color=C_PDE, lw=1.45, ls="-", marker="s", ms=3.4, markeredgecolor="white", markeredgewidth=0.4, label="PI-LSTM Error (Right)"),
        Line2D([0], [0], color=C_GATE, lw=1.25, ls="-.", marker="^", ms=3.4, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU / 24h Error (Right)"),
    ]
    _add_master_legend(fig, master_handles_04, ncol=5, y=0.949, fontsize=6.25, columnspacing=0.75)

    def _ref_pill(ax_p: plt.Axes, text: str, *, loc_x: float = 0.988, loc_y: float = 0.94, ha: str = "right") -> None:
        ax_p.text(
            loc_x,
            loc_y,
            text,
            transform=ax_p.transAxes,
            va="top",
            ha=ha,
            fontsize=5.85,
            family="monospace",
            bbox=_CALLOUT_BBOX,
            zorder=14,
        )

    # Panel A: k_c(t) + 1h Linepack MAPE (%) (12h Trailing Mean)
    ax = axes[0]
    ax_r = ax.twinx()
    _style_twin_axes(ax, ax_r, ylabel_r="1h Linepack MAPE (%)", right_color=C_PDE, ylim_r=(0.0, 12.5))
    ax_r.fill_between(t_1h, 0.0, lp_mape_lstm, color=C_GRID, alpha=0.50, zorder=0)
    ax_r.plot(t_1h, lp_mape_lstm, color=C_PDE, lw=1.35, ls="-", zorder=2)
    ax_r.plot(t_1h, lp_mape_gru, color=C_GATE, lw=1.15, ls="-.", zorder=2)

    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax.axhline(ref["k_c"], color=C_PDE, lw=1.25, ls=":", zorder=3)
    ax.plot(t_param, gru["M6_iukf"]["param_timeline"]["k_c"], color=C_GRU, lw=1.95, ls="-", marker="o", ms=3.6, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    ax.plot(t_param, lstm["M6_iukf"]["param_timeline"]["k_c"], color=C_LSTM, lw=1.70, ls="-", marker="D", ms=3.3, markeredgecolor="white", markeredgewidth=0.45, zorder=6)
    ax.set_ylabel("Capacitance k_c", fontweight="bold")
    ax.set_ylim(0.835, 1.008)
    ax.set_xlim(0.0, 372.0)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_title("A. Capacitance Factor k_c(t) vs. 1h Linepack MAPE (12h Trailing Mean)", fontweight="bold", pad=6)
    ax.text(63.5, 0.999, "Settled Gate (t ≥ 60h)", fontsize=6.1, color=C_GATE, va="top", fontweight="bold")
    _ref_pill(ax, f"PDE Ref k_c = {ref['k_c']:.4f}")

    # Panel B: eps_drift(t) + 168h Rolling Linepack MAPE (%)
    ax = axes[1]
    ax_r = ax.twinx()
    _style_twin_axes(ax, ax_r, ylabel_r="168h Linepack MAPE (%)", right_color=C_PDE, ylim_r=(0.0, 12.5))
    ax_r.fill_between(t_168, 0.0, lp168_mape_lstm, color=C_GRID, alpha=0.50, zorder=0)
    ax_r.plot(t_168, lp168_mape_lstm, color=C_PDE, lw=1.40, ls="-", marker="s", ms=3.0, markeredgecolor="white", markeredgewidth=0.4, zorder=2)
    ax_r.plot(t_168, lp168_mape_gru, color=C_GATE, lw=1.20, ls="-.", marker="^", ms=3.0, markeredgecolor="white", markeredgewidth=0.4, zorder=2)

    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax.axhline(ref["eps_drift_kg_s"], color=C_PDE, lw=1.25, ls=":", zorder=3)
    ax.plot(t_param, gru["M6_iukf"]["param_timeline"]["eps_drift"], color=C_GRU, lw=1.95, ls="-", marker="o", ms=3.6, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    ax.plot(t_param, lstm["M6_iukf"]["param_timeline"]["eps_drift"], color=C_LSTM, lw=1.70, ls="-", marker="D", ms=3.3, markeredgecolor="white", markeredgewidth=0.45, zorder=6)
    ax.set_ylabel("Inlet Drift (kg/s)", fontweight="bold")
    ax.set_ylim(0.55, 2.65)
    ax.set_title("B. Inlet Meter Drift ε_drift(t) vs. Rolling 168h (7-Day) Linepack MAPE", fontweight="bold", pad=6)
    _ref_pill(ax, f"PDE Ref ε_drift = {ref['eps_drift_kg_s']:.3f} kg/s")

    # Panel C: alpha_eps(t) + 1h Linepack MAPE (%) (12h Trailing Mean)
    ax = axes[2]
    ax_r = ax.twinx()
    _style_twin_axes(ax, ax_r, ylabel_r="1h Linepack MAPE (%)", right_color=C_PDE, ylim_r=(0.0, 12.5))
    ax_r.fill_between(t_1h, 0.0, lp_mape_lstm, color=C_GRID, alpha=0.50, zorder=0)
    ax_r.plot(t_1h, lp_mape_lstm, color=C_PDE, lw=1.35, ls="-", zorder=2)
    ax_r.plot(t_1h, lp_mape_gru, color=C_GATE, lw=1.15, ls="-.", zorder=2)

    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax.axhline(ref["alpha_eps"], color=C_PDE, lw=1.25, ls=":", zorder=3)
    ax.plot(t_param, gru["M6_iukf"]["param_timeline"]["alpha_eps"], color=C_GRU, lw=1.95, ls="-", marker="o", ms=3.6, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    ax.plot(t_param, lstm["M6_iukf"]["param_timeline"]["alpha_eps"], color=C_LSTM, lw=1.70, ls="-", marker="D", ms=3.3, markeredgecolor="white", markeredgewidth=0.45, zorder=6)
    ax.set_ylabel("Roughness α_ε", fontweight="bold")
    ax.set_ylim(0.90, 1.21)
    ax.set_title("C. Effective Roughness Multiplier α_ε(t) vs. 1h Linepack MAPE (12h Trailing Mean)", fontweight="bold", pad=6)
    _ref_pill(ax, f"PDE Ref α_ε = {ref['alpha_eps']:.4f}")

    # Panel D: Deployment-Time Stability (Joint ||Delta theta|| vs. 168h & 24h Pressure RMSE curves)
    ax = axes[3]
    ax_r = ax.twinx()
    _style_twin_axes(ax, ax_r, ylabel_r="Pressure RMSE (bar)", right_color=C_PDE, ylim_r=(0.0, 1.60))
    ax_r.fill_between(t_168, 0.0, p168_lstm, color=C_GRID, alpha=0.55, zorder=0)
    ax_r.plot(t_168, p168_lstm, color=C_PDE, lw=1.40, ls="-", marker="s", ms=3.0, markeredgecolor="white", markeredgewidth=0.4, zorder=2)
    ax_r.plot(t_24, p24_lstm, color=C_GATE, lw=1.15, ls="-.", zorder=2)

    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=2)
    ax.plot(t_param, gru["M6_iukf"]["param_timeline"]["norm_theta_err"], color=C_GRU, lw=1.95, ls="-", marker="o", ms=3.6, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    ax.plot(t_param, lstm["M6_iukf"]["param_timeline"]["norm_theta_err"], color=C_LSTM, lw=1.70, ls="-", marker="D", ms=3.3, markeredgecolor="white", markeredgewidth=0.45, zorder=6)
    ax.set_ylabel("Norm. Error ||Δθ||_2", fontweight="bold")
    ax.set_xlabel("Online Deployment Time t (hours)", fontweight="bold")
    ax.set_ylim(0.0, 0.62)
    ax.set_title("D. Deployment-Time Stability: Parameter Convergence ||Δθ(t)||_2 vs. 24h & 168h Pressure RMSE", fontweight="bold", pad=6)
    _ref_pill(ax, "Right Axis: — LSTM 168h P RMSE · -·- LSTM 24h P RMSE")

    fig.subplots_adjust(left=0.095, right=0.905, top=0.902, bottom=0.048, hspace=0.34)
    p4 = fig_dir / "fig_bench04_params_overlay_linepack_mape.png"
    fig.savefig(p4, dpi=300, facecolor="white")
    fig.savefig(p4.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return p4


def _compute_rmse_mape(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    """Compute exact RMSE (bar) and MAPE (%) on finite pairs."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(t) & (np.abs(t) > 1.0e-9)
    if not np.any(mask):
        return float("nan"), float("nan")
    err = p[mask] - t[mask]
    rmse = float(np.sqrt(np.mean(err * err)))
    mape = float(np.mean(np.abs(err) / np.abs(t[mask])) * 100.0)
    return rmse, mape


def _extract_pressure_mape_and_mass_conservation_bundle(
    *,
    proj_dir: Path,
    pvt_path: Path,
    scada_csv: Path,
    gru_ckpt: Path,
    lstm_ckpt: Path,
    ts_bundle: Mapping[str, Any],
    parity_bundle: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute exact Raw-SCADA 1h/24h/168h RMSE & MAPE plus barotropic FVM mass conservation."""
    from pipetwin_train.models import unwrap_model

    device = torch.device("cpu")
    assets = discover_projection_assets(projection_dir=proj_dir, pvt_path=pvt_path)
    norm = PipelineNormalizer.from_json(assets["normalization_path"]).to(device)
    dsti = DSTIReconstructor(assets["modal_basis_path"], verbose=False).to(device)
    pvt = TorchPVTTable(assets["pvt_path"]).to(device)

    scada = load_scada_371h_series(scada_csv, quad_mode="trapezoidal")
    raw = scada["raw"]
    X_full, U_full, P_full = scada["X_full"], scada["U_full"], scada["P_full"]
    n_rows = int(scada["n_rows"])

    alpha_ref, kc_ref, eps_ref = OFFLINE_PDE_THETA_REF
    case = build_scada_case(
        raw,
        name="PDE_Calibrated_Inlet_371h",
        eps_drift=eps_ref,
        drift_policy="inlet",
        kc_multiplier=kc_ref,
        roughness_multiplier=alpha_ref,
        dynamic_temp=True,
        legacy_1h_lag=False,
        p_in_init_barg=float(raw["P_in_barg"][0]),
        p_out_init_barg=float(raw["P_out_barg"][0]),
    )
    res = solve_numba_rk4(case, dt=14.0)
    p_pde_nodes = torch.tensor(res["P"][:n_rows] / 1.0e5, dtype=torch.float32)
    p_pde_ends = np.column_stack([res["P"][:n_rows, 0], res["P"][:n_rows, -1]]) / 1.0e5
    t_in_all = torch.tensor(raw["T_in_C"][:n_rows] + 273.15, dtype=torch.float32)
    t_out_all = torch.tensor(raw["T_out_C"][:n_rows] + 273.15, dtype=torch.float32)
    t_nodes_all = pvt.compute_nodal_temperature(t_in_all, t_out_all)
    lp_pde_all_t = (pvt.compute_linepack_eos(p_pde_nodes, t_in_all, t_out_all, kc_ref).numpy() / 1000.0).astype(np.float64)
    mean_inv_t = float(np.mean(lp_pde_all_t[60:]))

    # PDE settled vs Raw SCADA
    pde_rmse_settled, pde_mape_settled = _compute_rmse_mape(p_pde_ends[61:], P_full[61:])
    pde_err_settled = (p_pde_ends[61:] - P_full[61:]).ravel()
    pde_ape_h = np.mean(np.abs(p_pde_ends - P_full) / np.abs(P_full) * 100.0, axis=1)
    pde_sq_h = np.mean((p_pde_ends - P_full) ** 2, axis=1)
    pde_mape_trail12 = _trailing_mean_1d(pde_ape_h, window=12)
    pde_rmse_trail12 = np.sqrt(_trailing_mean_1d(pde_sq_h, window=12))

    def _baro_residual_th(
        p_nodes_bar: torch.Tensor,
        t_nodes_k: torch.Tensor,
        kc_val: float,
        u_fut_slice: np.ndarray,
        eps_val: float,
    ) -> np.ndarray:
        """Exact barotropic FVM continuity residual [t/h] matching PhysicsInformedLoss.L_mass."""
        p_mid_pa = 0.5 * (p_nodes_bar[1:] + p_nodes_bar[:-1]) * 1.0e5
        t_mid_k = 0.5 * (t_nodes_k[1:] + t_nodes_k[:-1])
        _, drho_dp = pvt.lookup(p_mid_pa, t_mid_k)
        v_kc = pvt.half_cell_volumes(float(kc_val))
        dp_pa = (p_nodes_bar[1:] - p_nodes_bar[:-1]) * 1.0e5
        dm_dt_kg_s = (torch.sum(v_kc * drho_dp * dp_pa, dim=-1) / 3600.0).numpy().astype(np.float64)
        net_q_kg_s = (u_fut_slice[1:, 0] - float(eps_val)) - u_fut_slice[1:, 2]
        return (dm_dt_kg_s - net_q_kg_s) * 3.6  # t/h

    horizons_h = [1, 6, 12, 24, 48, 72, 120, 168]
    settled_origins_24 = list(range(60, n_rows - 24, 1))
    settled_origins_168 = list(range(60, n_rows - 168, 12))
    if (n_rows - 169) not in settled_origins_168:
        settled_origins_168.append(n_rows - 169)  # 202
    all_origins_168 = list(range(12, n_rows - 168, 12))
    if (n_rows - 169) not in all_origins_168:
        all_origins_168.append(n_rows - 169)
    all_origins_24 = list(range(12, n_rows - 24, 1))

    # Actual matched-horizon & matched-window 1-D FVM PDE errors vs. Raw SCADA
    pde_h_rmse: List[float] = []
    pde_h_mape: List[float] = []
    for h in horizons_h:
        if h == 1:
            idx_h = list(range(61, n_rows))
        elif h <= 24:
            idx_h = [t0 + h for t0 in settled_origins_24]
        else:
            idx_h = [t0 + h for t0 in settled_origins_168]
        rh, mh = _compute_rmse_mape(p_pde_ends[idx_h], P_full[idx_h])
        pde_h_rmse.append(rh)
        pde_h_mape.append(mh)

    pde_roll168_set_p = np.stack([p_pde_ends[t0 + 1 : t0 + 169] for t0 in settled_origins_168], axis=0)
    pde_roll168_set_t = np.stack([P_full[t0 + 1 : t0 + 169] for t0 in settled_origins_168], axis=0)
    pde_roll168_rmse, pde_roll168_mape = _compute_rmse_mape(pde_roll168_set_p, pde_roll168_set_t)
    pde_err_168_roll_set = (pde_roll168_set_p - pde_roll168_set_t).ravel()

    pde_rmse_168_by_t0: List[float] = []
    pde_mape_168_by_t0: List[float] = []
    for t0 in all_origins_168:
        rw, mw = _compute_rmse_mape(p_pde_ends[t0 + 1 : t0 + 169], P_full[t0 + 1 : t0 + 169])
        pde_rmse_168_by_t0.append(rw)
        pde_mape_168_by_t0.append(mw)

    # PDE barotropic mass conservation across the same settled 168h windows
    pde_r_wins = np.array(
        [
            _baro_residual_th(
                p_pde_nodes[t0 + 1 : t0 + 169],
                t_nodes_all[t0 + 1 : t0 + 169],
                kc_ref,
                U_full[t0 + 1 : t0 + 169],
                eps_ref,
            )
            for t0 in settled_origins_168
        ],
        dtype=np.float64,
    )
    pde_cum_wins = np.cumsum(pde_r_wins, axis=1)

    def _pack_mass_cons(r_wins_th: np.ndarray) -> Dict[str, Any]:
        cum_t = np.cumsum(r_wins_th, axis=1)
        rms_h = np.sqrt(np.mean(r_wins_th ** 2, axis=0))
        med_abs_h = np.median(np.abs(r_wins_th), axis=0)
        p90_abs_h = np.percentile(np.abs(r_wins_th), 90, axis=0)
        cum_rms_h = np.sqrt(np.mean(cum_t ** 2, axis=0))
        cum_mean_abs_h = np.mean(np.abs(cum_t), axis=0)
        cum_p90_abs_h = np.percentile(np.abs(cum_t), 90, axis=0)
        cum_signed_mean_h = np.mean(cum_t, axis=0)
        return {
            "lead_h": list(range(1, r_wins_th.shape[1] + 1)),
            "hourly_rms_th": float(np.sqrt(np.mean(r_wins_th ** 2))),
            "hourly_rms_kg_s": float(np.sqrt(np.mean((r_wins_th / 3.6) ** 2))),
            "hourly_median_abs_th": float(np.median(np.abs(r_wins_th))),
            "hourly_mean_bias_th": float(np.mean(r_wins_th)),
            "mean_max_abs_cum_t": float(np.mean(np.max(np.abs(cum_t), axis=1))),
            "mean_max_abs_cum_pct_inv": float(np.mean(np.max(np.abs(cum_t), axis=1)) / mean_inv_t * 100.0),
            "final_168h_mean_abs_cum_t": float(np.mean(np.abs(cum_t[:, -1]))),
            "final_168h_mean_abs_cum_pct_inv": float(np.mean(np.abs(cum_t[:, -1])) / mean_inv_t * 100.0),
            "hourly_rms_by_h_th": _round_list(rms_h, 4),
            "hourly_med_abs_by_h_th": _round_list(med_abs_h, 4),
            "hourly_p90_abs_by_h_th": _round_list(p90_abs_h, 4),
            "cum_rms_by_h_t": _round_list(cum_rms_h, 3),
            "cum_mean_abs_by_h_t": _round_list(cum_mean_abs_h, 3),
            "cum_p90_abs_by_h_t": _round_list(cum_p90_abs_h, 3),
            "cum_signed_mean_by_h_t": _round_list(cum_signed_mean_h, 3),
        }

    models_mc: Dict[str, Any] = {}
    for arch, ckpt in (("PI-GRU", gru_ckpt), ("PI-LSTM", lstm_ckpt)):
        model, _ = load_frozen_surrogate(ckpt, norm, dsti, pvt, device)
        raw_model = unwrap_model(model)
        ptl = ts_bundle["models"][arch]["M6_iukf"]["param_timeline"]
        t_param = np.asarray(ptl["t_h"], dtype=np.int64)

        def _theta_iukf(t0: int) -> Tuple[float, float, float]:
            idx = max(0, min(int(np.searchsorted(t_param, t0, side="right") - 1), len(t_param) - 1))
            return float(ptl["alpha_eps"][idx]), float(ptl["k_c"][idx]), float(ptl["eps_drift"][idx])

        def _theta_oracle(_t0: int) -> Tuple[float, float, float]:
            return float(alpha_ref), float(kc_ref), float(eps_ref)

        for variant_key, is_oracle in ((arch, False), (f"{arch}-Oracle", True)):
            theta_fn = _theta_oracle if is_oracle else _theta_iukf

            # 1. Exact 1h live predictions (t0 = 12..369 -> t_target = 13..370)
            if not is_oracle:
                pb_m = parity_bundle["models"][arch]["M6_iukf"]
                t_1h = np.asarray(pb_m["t_1h"], dtype=np.int64)
                p_1h_pred = np.column_stack(
                    [np.asarray(pb_m["p_in_1h"], dtype=np.float64), np.asarray(pb_m["p_out_1h"], dtype=np.float64)]
                )
            else:
                t_1h_list: List[int] = []
                p_1h_rows: List[np.ndarray] = []
                th_or = torch.tensor([[alpha_ref, kc_ref, eps_ref]], dtype=torch.float32)
                th_or_n = norm.norm_theta(th_or)
                with torch.no_grad():
                    for t0 in range(12, n_rows - 1):
                        win1 = slice_causal_window(X_full, U_full, P_full, t0=t0, horizon=1)
                        xh_n = norm.norm_x_hist(torch.from_numpy(win1["X_hist"]).float().unsqueeze(0))
                        p0_t = torch.from_numpy(win1["P_0_ends"]).float().unsqueeze(0)
                        uf_n = norm.norm_u_fut(torch.from_numpy(win1["U_fut"]).float().unsqueeze(0))
                        p1 = raw_model.forward_p_ends(xh_n, p0_t, uf_n, th_or_n)[0, 0].detach().cpu().numpy().astype(np.float64)
                        t_1h_list.append(int(t0 + 1))
                        p_1h_rows.append(p1)
                t_1h = np.asarray(t_1h_list, dtype=np.int64)
                p_1h_pred = np.stack(p_1h_rows, axis=0)

            p_1h_raw = P_full[t_1h]
            mask_1h_set = t_1h >= 61
            rmse_1h, mape_1h = _compute_rmse_mape(p_1h_pred[mask_1h_set], p_1h_raw[mask_1h_set])
            err_1h_set = (p_1h_pred[mask_1h_set] - p_1h_raw[mask_1h_set]).ravel()

            ape_1h_step = np.mean(np.abs(p_1h_pred - p_1h_raw) / np.abs(p_1h_raw) * 100.0, axis=1)
            sq_1h_step = np.mean((p_1h_pred - p_1h_raw) ** 2, axis=1)
            mape_1h_trail12 = _trailing_mean_1d(ape_1h_step, window=12)
            rmse_1h_trail12 = np.sqrt(_trailing_mean_1d(sq_1h_step, window=12))

            # 2. Exact 24h rolling/lead across all origins t0=12..346
            t0_24_list: List[int] = []
            rmse_24_roll_t: List[float] = []
            mape_24_roll_t: List[float] = []
            err_24_lead_set_list: List[np.ndarray] = []
            lead_h_preds: Dict[int, List[np.ndarray]] = {h: [] for h in horizons_h}
            lead_h_trues: Dict[int, List[np.ndarray]] = {h: [] for h in horizons_h}

            with torch.no_grad():
                for t0 in all_origins_24:
                    a_v, kc_v, eps_v = theta_fn(t0)
                    th = torch.tensor([[a_v, kc_v, eps_v]], dtype=torch.float32)
                    win = slice_causal_window(X_full, U_full, P_full, t0=t0, horizon=24)
                    xh_n = norm.norm_x_hist(torch.from_numpy(win["X_hist"]).float().unsqueeze(0))
                    p0_t = torch.from_numpy(win["P_0_ends"]).float().unsqueeze(0)
                    uf_n = norm.norm_u_fut(torch.from_numpy(win["U_fut"]).float().unsqueeze(0))
                    th_n = norm.norm_theta(th)
                    p_ends_24 = raw_model.forward_p_ends(xh_n, p0_t, uf_n, th_n)[0].detach().cpu().numpy().astype(np.float64)
                    p_true_24 = P_full[t0 + 1 : t0 + 25]
                    r24, m24 = _compute_rmse_mape(p_ends_24, p_true_24)
                    t0_24_list.append(int(t0))
                    rmse_24_roll_t.append(r24)
                    mape_24_roll_t.append(m24)
                    if t0 >= 60:
                        err_24_lead_set_list.append((p_ends_24[-1] - p_true_24[-1]).ravel())
                        for h in (1, 6, 12, 24):
                            lead_h_preds[h].append(p_ends_24[h - 1])
                            lead_h_trues[h].append(p_true_24[h - 1])

                # 3. Exact 168h rollouts across all origins t0=12..202 (plus barotropic mass conservation on settled t0>=60)
                t0_168_list: List[int] = []
                rmse_168_roll_t: List[float] = []
                mape_168_roll_t: List[float] = []
                p168_set_preds: List[np.ndarray] = []
                p168_set_trues: List[np.ndarray] = []
                r_mass_wins: List[np.ndarray] = []

                for t0 in all_origins_168:
                    a_v, kc_v, eps_v = theta_fn(t0)
                    th = torch.tensor([[a_v, kc_v, eps_v]], dtype=torch.float32)
                    win = slice_causal_window(X_full, U_full, P_full, t0=t0, horizon=168)
                    xh_n = norm.norm_x_hist(torch.from_numpy(win["X_hist"]).float().unsqueeze(0))
                    p0_t = torch.from_numpy(win["P_0_ends"]).float().unsqueeze(0)
                    uf_n = norm.norm_u_fut(torch.from_numpy(win["U_fut"]).float().unsqueeze(0))
                    th_n = norm.norm_theta(th)
                    preds = raw_model(xh_n, p0_t, uf_n, th_n)
                    p_ends_168 = preds["P_ends_fut"][0].detach().cpu().numpy().astype(np.float64)
                    p_true_168 = P_full[t0 + 1 : t0 + 169]
                    r168, m168 = _compute_rmse_mape(p_ends_168, p_true_168)
                    t0_168_list.append(int(t0))
                    rmse_168_roll_t.append(r168)
                    mape_168_roll_t.append(m168)

                    if t0 >= 60:
                        p168_set_preds.append(p_ends_168)
                        p168_set_trues.append(p_true_168)
                        for h in (48, 72, 120, 168):
                            lead_h_preds[h].append(p_ends_168[h - 1])
                            lead_h_trues[h].append(p_true_168[h - 1])
                        p_nodes_pred = preds["P_nodes_fut"][0].detach().cpu()
                        u_f = np.asarray(win["U_fut"], dtype=np.float64)
                        t_nod = pvt.compute_nodal_temperature(
                            torch.tensor(u_f[:, 1], dtype=torch.float32),
                            torch.tensor(u_f[:, 3], dtype=torch.float32),
                        )
                        r_mass_wins.append(_baro_residual_th(p_nodes_pred, t_nod, kc_v, u_f, eps_v))

            # Aggregate settled horizon RMSE & MAPE
            h_rmse: List[float] = []
            h_mape: List[float] = []
            for h in horizons_h:
                if h == 1:
                    h_rmse.append(rmse_1h)
                    h_mape.append(mape_1h)
                else:
                    rp, mp = _compute_rmse_mape(np.stack(lead_h_preds[h], axis=0), np.stack(lead_h_trues[h], axis=0))
                    h_rmse.append(rp)
                    h_mape.append(mp)

            p168_set_preds_arr = np.stack(p168_set_preds, axis=0)
            p168_set_trues_arr = np.stack(p168_set_trues, axis=0)
            rmse_168_roll_set, mape_168_roll_set = _compute_rmse_mape(p168_set_preds_arr, p168_set_trues_arr)
            err_24_lead_set = np.concatenate(err_24_lead_set_list)
            err_168_roll_set = (p168_set_preds_arr - p168_set_trues_arr).ravel()
            err_168_lead_set = (p168_set_preds_arr[:, -1, :] - p168_set_trues_arr[:, -1, :]).ravel()

            models_mc[variant_key] = {
                "horizons_h": horizons_h,
                "horizon_lead_rmse_bar": _round_list(h_rmse, 4),
                "horizon_lead_mape_pct": _round_list(h_mape, 4),
                "settled_summary": {
                    "lead_1h_rmse_bar": round(rmse_1h, 4),
                    "lead_1h_mape_pct": round(mape_1h, 4),
                    "lead_24h_rmse_bar": round(h_rmse[horizons_h.index(24)], 4),
                    "lead_24h_mape_pct": round(h_mape[horizons_h.index(24)], 4),
                    "roll_168h_rmse_bar": round(rmse_168_roll_set, 4),
                    "roll_168h_mape_pct": round(mape_168_roll_set, 4),
                    "lead_168h_rmse_bar": round(h_rmse[horizons_h.index(168)], 4),
                    "lead_168h_mape_pct": round(h_mape[horizons_h.index(168)], 4),
                },
                "residuals_bar_settled": {
                    "lead_1h": _round_list(err_1h_set, 4),
                    "lead_24h": _round_list(err_24_lead_set, 4),
                    "roll_168h": _round_list(err_168_roll_set, 4),
                    "lead_168h": _round_list(err_168_lead_set, 4),
                },
                "deployment_timeline": {
                    "t_1h": [int(x) for x in t_1h],
                    "rmse_1h_trail12_bar": _round_list(rmse_1h_trail12, 4),
                    "mape_1h_trail12_pct": _round_list(mape_1h_trail12, 4),
                    "t0_24h": t0_24_list,
                    "rmse_24h_roll_bar": _round_list(rmse_24_roll_t, 4),
                    "mape_24h_roll_pct": _round_list(mape_24_roll_t, 4),
                    "t0_168h": t0_168_list,
                    "rmse_168h_roll_bar": _round_list(rmse_168_roll_t, 4),
                    "mape_168h_roll_pct": _round_list(mape_168_roll_t, 4),
                },
                "mass_conservation_168h_settled": _pack_mass_cons(np.array(r_mass_wins, dtype=np.float64)),
            }

    return {
        "schema_version": "sml-scada-371h-pressure-mape-mass-cons-v1.1",
        "ground_truth_pressure": "Raw SCADA INLET P & OUTLET P (data/scada_transient_317h.csv, +1.01325 bar)",
        "mass_conservation_operator": "Barotropic FVM step continuity: sum_i V_i(k_c) * (drho/dP)_mid * dP_i / dt - (Q_in - eps_drift - Q_out)",
        "settled_mean_inventory_t": round(mean_inv_t, 2),
        "n_settled_168h_windows": len(settled_origins_168),
        "pde_continuous": {
            "settled_rmse_bar": round(pde_rmse_settled, 4),
            "settled_mape_pct": round(pde_mape_settled, 4),
            "horizons_h": horizons_h,
            "horizon_lead_rmse_bar": _round_list(pde_h_rmse, 4),
            "horizon_lead_mape_pct": _round_list(pde_h_mape, 4),
            "roll_168h_rmse_bar": round(pde_roll168_rmse, 4),
            "roll_168h_mape_pct": round(pde_roll168_mape, 4),
            "residuals_bar_settled": _round_list(pde_err_settled, 4),
            "residuals_168h_roll_bar_settled": _round_list(pde_err_168_roll_set, 4),
            "t_h": [int(x) for x in range(n_rows)],
            "rmse_trail12_bar": _round_list(pde_rmse_trail12, 4),
            "mape_trail12_pct": _round_list(pde_mape_trail12, 4),
            "t0_168h": [int(x) for x in all_origins_168],
            "rmse_168h_roll_bar": _round_list(pde_rmse_168_by_t0, 4),
            "mape_168h_roll_pct": _round_list(pde_mape_168_by_t0, 4),
            "mass_conservation_168h_settled": _pack_mass_cons(pde_r_wins),
        },
        "models": models_mc,
    }


def _render_pressure_mape_and_mass_conservation_figure(
    mc_bundle: Mapping[str, Any],
    fig_dir: Path,
) -> Path:
    """Render ISO 216 A4 portrait figure with 100% consistent 5-curve color/linestyle grammar across all 6 panels."""
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    fig_dir.mkdir(parents=True, exist_ok=True)
    _apply_bench_style()

    fig = plt.figure(figsize=(A4_W, A4_H))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1.05, 1.05, 0.98, 0.98], hspace=0.40, wspace=0.25)

    fig.suptitle(
        "Raw SCADA Pressure Residuals (1h · 24h · 168h in RMSE & MAPE) and Mass Conservation\n"
        "1-D FVM PDE vs. Online (M6_iukf, Solid) & Oracle (θ*, Dashed) PI-GRU / PI-LSTM Surrogates",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )

    # Single shared master 5-item legend right below suptitle (identical across all 6 panels A–F)
    master_handles = [
        Line2D([0], [0], color=C_PDE, lw=1.9, ls="-", marker="s", ms=4.2, markeredgecolor="white", markeredgewidth=0.4, label="1-D FVM PDE (Actual)"),
        Line2D([0], [0], color=C_GRU, lw=1.9, ls="-", marker="o", ms=4.4, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU (M6_iukf)"),
        Line2D([0], [0], color=C_GRU, lw=1.6, ls="--", marker="o", ms=4.2, markerfacecolor="white", markeredgewidth=1.1, label="PI-GRU (Oracle θ*)"),
        Line2D([0], [0], color=C_LSTM, lw=1.9, ls="-", marker="D", ms=4.2, markeredgecolor="white", markeredgewidth=0.4, label="PI-LSTM (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.6, ls="--", marker="D", ms=4.0, markerfacecolor="white", markeredgewidth=1.1, label="PI-LSTM (Oracle θ*)"),
    ]
    _add_master_legend(fig, master_handles, ncol=5, y=0.949, fontsize=6.6, columnspacing=0.95)

    pde = mc_bundle["pde_continuous"]
    gru = mc_bundle["models"]["PI-GRU"]
    lstm = mc_bundle["models"]["PI-LSTM"]
    gru_or = mc_bundle["models"]["PI-GRU-Oracle"]
    lstm_or = mc_bundle["models"]["PI-LSTM-Oracle"]
    mean_inv_t = float(mc_bundle["settled_mean_inventory_t"])
    n_win = int(mc_bundle["n_settled_168h_windows"])

    hs = np.asarray(gru["horizons_h"], dtype=np.float64)
    pde_rmse = np.asarray(pde["horizon_lead_rmse_bar"], dtype=np.float64)
    pde_mape = np.asarray(pde["horizon_lead_mape_pct"], dtype=np.float64)
    gru_rmse = np.asarray(gru["horizon_lead_rmse_bar"], dtype=np.float64)
    lstm_rmse = np.asarray(lstm["horizon_lead_rmse_bar"], dtype=np.float64)
    gru_or_rmse = np.asarray(gru_or["horizon_lead_rmse_bar"], dtype=np.float64)
    lstm_or_rmse = np.asarray(lstm_or["horizon_lead_rmse_bar"], dtype=np.float64)

    gru_mape = np.asarray(gru["horizon_lead_mape_pct"], dtype=np.float64)
    lstm_mape = np.asarray(lstm["horizon_lead_mape_pct"], dtype=np.float64)
    gru_or_mape = np.asarray(gru_or["horizon_lead_mape_pct"], dtype=np.float64)
    lstm_or_mape = np.asarray(lstm_or["horizon_lead_mape_pct"], dtype=np.float64)

    # ── Panel A (Row 0, Col 0): Settled Horizon Pressure RMSE (bar) vs. Raw SCADA ──
    axA = fig.add_subplot(gs[0, 0])
    for mh in (1, 24, 168):
        axA.axvline(mh, color="#CBD5E1", ls=":", lw=0.9, zorder=1)
    axA.plot(hs, pde_rmse, color=C_PDE, lw=1.75, ls="-", marker="s", ms=3.5, markeredgecolor="white", markeredgewidth=0.45, zorder=4)
    axA.plot(hs, gru_rmse, color=C_GRU, lw=1.9, ls="-", marker="o", ms=4.0, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    axA.plot(hs, gru_or_rmse, color=C_GRU, lw=1.55, ls="--", marker="o", ms=3.8, markerfacecolor="white", markeredgewidth=1.05, zorder=5)
    axA.plot(hs, lstm_rmse, color=C_LSTM, lw=1.9, ls="-", marker="D", ms=3.8, markeredgecolor="white", markeredgewidth=0.45, zorder=6)
    axA.plot(hs, lstm_or_rmse, color=C_LSTM, lw=1.55, ls="--", marker="D", ms=3.6, markerfacecolor="white", markeredgewidth=1.05, zorder=6)

    table_a = (
        "Settled RMSE vs. Raw SCADA (bar)\n"
        "Horizon   LSTM  L-Or   GRU  G-Or   PDE\n"
        f"1h Lead  {lstm['settled_summary']['lead_1h_rmse_bar']:.3f} {lstm_or['settled_summary']['lead_1h_rmse_bar']:.3f} {gru['settled_summary']['lead_1h_rmse_bar']:.3f} {gru_or['settled_summary']['lead_1h_rmse_bar']:.3f} {pde_rmse[0]:.3f}\n"
        f"24h Lead {lstm['settled_summary']['lead_24h_rmse_bar']:.3f} {lstm_or['settled_summary']['lead_24h_rmse_bar']:.3f} {gru['settled_summary']['lead_24h_rmse_bar']:.3f} {gru_or['settled_summary']['lead_24h_rmse_bar']:.3f} {pde_rmse[3]:.3f}\n"
        f"168h Rol {lstm['settled_summary']['roll_168h_rmse_bar']:.3f} {lstm_or['settled_summary']['roll_168h_rmse_bar']:.3f} {gru['settled_summary']['roll_168h_rmse_bar']:.3f} {gru_or['settled_summary']['roll_168h_rmse_bar']:.3f} {pde['roll_168h_rmse_bar']:.3f}\n"
        f"168h Led {lstm['settled_summary']['lead_168h_rmse_bar']:.3f} {lstm_or['settled_summary']['lead_168h_rmse_bar']:.3f} {gru['settled_summary']['lead_168h_rmse_bar']:.3f} {gru_or['settled_summary']['lead_168h_rmse_bar']:.3f} {pde_rmse[-1]:.3f}"
    )
    axA.text(
        0.025,
        0.96,
        table_a,
        transform=axA.transAxes,
        va="top",
        ha="left",
        fontsize=5.45,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96),
        zorder=14,
    )
    axA.set_xticks([1, 24, 48, 72, 120, 168])
    axA.set_xlim(-6.0, 178.0)
    axA.set_ylim(0.0, float(max(np.max(gru_rmse), np.max(lstm_rmse)) * 1.24))
    axA.set_xlabel("Forecast Lead Horizon h (hours)", fontweight="bold")
    axA.set_ylabel("Pressure RMSE vs. Raw SCADA (bar)", fontweight="bold")
    axA.set_title("A. Settled Pressure RMSE (bar) vs. Raw SCADA", fontweight="bold", pad=6)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # ── Panel B (Row 0, Col 1): Settled Horizon Pressure MAPE (%) vs. Raw SCADA ──
    axB = fig.add_subplot(gs[0, 1])
    for mh in (1, 24, 168):
        axB.axvline(mh, color="#CBD5E1", ls=":", lw=0.9, zorder=1)
    axB.plot(hs, pde_mape, color=C_PDE, lw=1.75, ls="-", marker="s", ms=3.5, markeredgecolor="white", markeredgewidth=0.45, zorder=4)
    axB.plot(hs, gru_mape, color=C_GRU, lw=1.9, ls="-", marker="o", ms=4.0, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    axB.plot(hs, gru_or_mape, color=C_GRU, lw=1.55, ls="--", marker="o", ms=3.8, markerfacecolor="white", markeredgewidth=1.05, zorder=5)
    axB.plot(hs, lstm_mape, color=C_LSTM, lw=1.9, ls="-", marker="D", ms=3.8, markeredgecolor="white", markeredgewidth=0.45, zorder=6)
    axB.plot(hs, lstm_or_mape, color=C_LSTM, lw=1.55, ls="--", marker="D", ms=3.6, markerfacecolor="white", markeredgewidth=1.05, zorder=6)

    table_b = (
        "Settled MAPE vs. Raw SCADA (%)\n"
        "Horizon   LSTM  L-Or   GRU  G-Or   PDE\n"
        f"1h Lead  {lstm['settled_summary']['lead_1h_mape_pct']:.3f} {lstm_or['settled_summary']['lead_1h_mape_pct']:.3f} {gru['settled_summary']['lead_1h_mape_pct']:.3f} {gru_or['settled_summary']['lead_1h_mape_pct']:.3f} {pde_mape[0]:.3f}\n"
        f"24h Lead {lstm['settled_summary']['lead_24h_mape_pct']:.3f} {lstm_or['settled_summary']['lead_24h_mape_pct']:.3f} {gru['settled_summary']['lead_24h_mape_pct']:.3f} {gru_or['settled_summary']['lead_24h_mape_pct']:.3f} {pde_mape[3]:.3f}\n"
        f"168h Rol {lstm['settled_summary']['roll_168h_mape_pct']:.3f} {lstm_or['settled_summary']['roll_168h_mape_pct']:.3f} {gru['settled_summary']['roll_168h_mape_pct']:.3f} {gru_or['settled_summary']['roll_168h_mape_pct']:.3f} {pde['roll_168h_mape_pct']:.3f}\n"
        f"168h Led {lstm['settled_summary']['lead_168h_mape_pct']:.3f} {lstm_or['settled_summary']['lead_168h_mape_pct']:.3f} {gru['settled_summary']['lead_168h_mape_pct']:.3f} {gru_or['settled_summary']['lead_168h_mape_pct']:.3f} {pde_mape[-1]:.3f}"
    )
    axB.text(
        0.025,
        0.96,
        table_b,
        transform=axB.transAxes,
        va="top",
        ha="left",
        fontsize=5.45,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96),
        zorder=14,
    )
    axB.set_xticks([1, 24, 48, 72, 120, 168])
    axB.set_xlim(-6.0, 178.0)
    axB.set_ylim(0.0, float(max(np.max(gru_mape), np.max(lstm_mape)) * 1.24))
    axB.set_xlabel("Forecast Lead Horizon h (hours)", fontweight="bold")
    axB.set_ylabel("Pressure MAPE vs. Raw SCADA (%)", fontweight="bold")
    axB.set_title("B. Settled Pressure MAPE (%) vs. Raw SCADA", fontweight="bold", pad=6)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # ── Panel C (Row 1, Col 0): Decluttered 168h (7-Day) Pressure Residual Density (KDE, 5 curves only) ──
    axC = fig.add_subplot(gs[1, 0])
    bins_kde = np.linspace(-1.25, 1.25, 320)
    axC.axvline(0.0, color=C_GATE, lw=1.0, ls=":", zorder=1)
    r_pde_168 = np.asarray(pde["residuals_168h_roll_bar_settled"], dtype=np.float64)
    r_gru_m6 = np.asarray(gru["residuals_bar_settled"]["roll_168h"], dtype=np.float64)
    r_gru_or = np.asarray(gru_or["residuals_bar_settled"]["roll_168h"], dtype=np.float64)
    r_lstm_m6 = np.asarray(lstm["residuals_bar_settled"]["roll_168h"], dtype=np.float64)
    r_lstm_or = np.asarray(lstm_or["residuals_bar_settled"]["roll_168h"], dtype=np.float64)

    _plot_clean_hist(axC, bins_kde, r_pde_168, color=C_PDE, label="", ls="-", fill_alpha=0.11, lw=1.80, zorder=4)
    _plot_clean_hist(axC, bins_kde, r_gru_m6, color=C_GRU, label="", ls="-", fill_alpha=0.05, lw=1.75, zorder=5)
    _plot_clean_hist(axC, bins_kde, r_gru_or, color=C_GRU, label="", ls="--", fill_alpha=0.0, lw=1.45, zorder=6)
    _plot_clean_hist(axC, bins_kde, r_lstm_m6, color=C_LSTM, label="", ls="-", fill_alpha=0.05, lw=1.75, zorder=7)
    _plot_clean_hist(axC, bins_kde, r_lstm_or, color=C_LSTM, label="", ls="--", fill_alpha=0.0, lw=1.45, zorder=8)

    kde_box = (
        "168h Residual σ (bar)\n"
        f"PDE       : {np.std(r_pde_168):.3f}\n"
        f"LSTM Or/M6: {np.std(r_lstm_or):.3f} / {np.std(r_lstm_m6):.3f}\n"
        f"GRU  Or/M6: {np.std(r_gru_or):.3f} / {np.std(r_gru_m6):.3f}"
    )
    axC.text(
        0.025,
        0.96,
        kde_box,
        transform=axC.transAxes,
        va="top",
        ha="left",
        fontsize=5.55,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96),
        zorder=14,
    )
    axC.set_xlim(-1.15, 1.15)
    axC.set_xlabel("168h Rolling Residual (Pred − Raw SCADA, bar)", fontweight="bold")
    axC.set_ylabel("Smooth Density (KDE)", fontweight="bold")
    axC.set_title("C. Settled 168h Pressure Residual Density (KDE)", fontweight="bold", pad=6)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    # ── Panel D (Row 1, Col 1): Decluttered Deployment-Time 168h Rolling MAPE (%) (5 matched curves only) ──
    axD = fig.add_subplot(gs[1, 1])
    axD.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    t0_168 = np.asarray(pde["t0_168h"], dtype=np.float64)
    axD.plot(t0_168, np.asarray(pde["mape_168h_roll_pct"], dtype=np.float64), color=C_PDE, lw=1.75, ls="-", marker="s", ms=3.2, markeredgecolor="white", markeredgewidth=0.4, zorder=4)
    axD.plot(np.asarray(gru["deployment_timeline"]["t0_168h"], dtype=np.float64), np.asarray(gru["deployment_timeline"]["mape_168h_roll_pct"], dtype=np.float64), color=C_GRU, lw=1.85, ls="-", marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.4, zorder=5)
    axD.plot(np.asarray(gru_or["deployment_timeline"]["t0_168h"], dtype=np.float64), np.asarray(gru_or["deployment_timeline"]["mape_168h_roll_pct"], dtype=np.float64), color=C_GRU, lw=1.50, ls="--", marker="o", ms=3.4, markerfacecolor="white", markeredgewidth=1.0, zorder=5)
    axD.plot(np.asarray(lstm["deployment_timeline"]["t0_168h"], dtype=np.float64), np.asarray(lstm["deployment_timeline"]["mape_168h_roll_pct"], dtype=np.float64), color=C_LSTM, lw=1.85, ls="-", marker="D", ms=3.4, markeredgecolor="white", markeredgewidth=0.4, zorder=7)
    axD.plot(np.asarray(lstm_or["deployment_timeline"]["t0_168h"], dtype=np.float64), np.asarray(lstm_or["deployment_timeline"]["mape_168h_roll_pct"], dtype=np.float64), color=C_LSTM, lw=1.50, ls="--", marker="D", ms=3.3, markerfacecolor="white", markeredgewidth=1.0, zorder=6)

    axD.text(63.5, 1.52, "Settled Gate\n(t0 ≥ 60h)", fontsize=6.0, color=C_GATE, va="top", ha="left", fontweight="bold")
    axD.text(
        0.975,
        0.95,
        "Matched [t0+1..t0+168h] windows\nM6_iukf converges to Oracle\n& PDE floor after t0 ≈ 156h",
        transform=axD.transAxes,
        va="top",
        ha="right",
        fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96),
        zorder=14,
    )
    axD.set_xlim(6.0, 210.0)
    axD.set_xticks([12, 36, 60, 84, 108, 132, 156, 180, 202])
    axD.set_ylim(0.0, 2.22)
    axD.set_xlabel("Forecast Origin t0 (hours; each window = 168h)", fontweight="bold")
    axD.set_ylabel("168h Rolling MAPE vs. Raw SCADA (%)", fontweight="bold")
    axD.set_title("D. Deployment-Time 168h Rolling MAPE (%) vs. t0", fontweight="bold", pad=6)
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)

    # ── Panel E (Row 2, Full-Width): Hourly Barotropic Mass Conservation Residual (t/h & kg/s) ──
    axE = fig.add_subplot(gs[2, :])
    axE_r = axE.twinx()
    axE.set_zorder(axE_r.get_zorder() + 1)
    axE.patch.set_visible(False)
    axE_r.grid(False)
    axE.spines["top"].set_visible(False)
    axE_r.spines["top"].set_visible(False)
    axE_r.spines["right"].set_color(C_PDE)
    axE_r.spines["right"].set_linewidth(1.0)

    mc_pde = pde["mass_conservation_168h_settled"]
    mc_gru = gru["mass_conservation_168h_settled"]
    mc_lstm = lstm["mass_conservation_168h_settled"]
    mc_gru_or = gru_or["mass_conservation_168h_settled"]
    mc_lstm_or = lstm_or["mass_conservation_168h_settled"]
    h_mc = np.asarray(mc_pde["lead_h"], dtype=np.float64)

    gru_r_rms = np.asarray(mc_gru["hourly_rms_by_h_th"], dtype=np.float64)
    lstm_r_rms = np.asarray(mc_lstm["hourly_rms_by_h_th"], dtype=np.float64)
    gru_or_r_rms = np.asarray(mc_gru_or["hourly_rms_by_h_th"], dtype=np.float64)
    lstm_or_r_rms = np.asarray(mc_lstm_or["hourly_rms_by_h_th"], dtype=np.float64)
    pde_r_rms = np.asarray(mc_pde["hourly_rms_by_h_th"], dtype=np.float64)

    axE.axhline(0.0, color="#CBD5E1", lw=0.8, ls="-", zorder=1)
    axE.plot(
        h_mc,
        pde_r_rms,
        color=C_PDE,
        lw=2.0,
        ls="-",
        marker="s",
        ms=3.8,
        markevery=12,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=9,
    )
    axE.plot(h_mc, gru_r_rms, color=C_GRU, lw=1.65, ls="-", zorder=5)
    axE.plot(h_mc, gru_or_r_rms, color=C_GRU, lw=1.25, ls="--", alpha=0.85, zorder=4)
    axE.plot(h_mc, lstm_r_rms, color=C_LSTM, lw=1.65, ls="-", zorder=7)
    axE.plot(h_mc, lstm_or_r_rms, color=C_LSTM, lw=1.25, ls="--", alpha=0.85, zorder=6)

    ylim_e = float(max(np.max(gru_r_rms), np.max(lstm_r_rms), np.max(gru_or_r_rms), np.max(lstm_or_r_rms)) * 1.22)
    ylo_e = -0.08 * ylim_e
    axE.set_xlim(1.0, 167.0)
    axE.set_ylim(ylo_e, ylim_e)
    axE_r.set_ylim(ylo_e / 3.6, ylim_e / 3.6)
    axE.set_yticks([t for t in [0, 5, 10, 15, 20, 25] if t <= ylim_e])
    axE_r.set_yticks([t for t in [0, 1, 2, 3, 4, 5, 6, 7] if t <= ylim_e / 3.6])
    axE.set_xticks([1, 24, 48, 72, 96, 120, 144, 167])
    axE.annotate(
        f"1-D FVM PDE ({mc_pde['hourly_rms_th']:.3f} t/h)",
        xy=(108.0, float(pde_r_rms[107])),
        xytext=(108.0, 12.2),
        fontsize=6.2,
        fontweight="bold",
        color=C_PDE,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C_PDE, lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_PDE, lw=0.95, shrinkA=2, shrinkB=3),
        zorder=15,
    )
    axE.set_ylabel("Hourly Continuity RMS (t/h)", fontweight="bold")
    axE_r.set_ylabel("Flow Imbalance (kg/s)", color=C_PDE, fontweight="bold")
    axE_r.tick_params(axis="y", colors=C_PDE)
    axE.set_title(
        f"E. Hourly Barotropic Mass Conservation Residual r_mass(h) Over 168h Horizon (W={n_win} Settled Rollouts)",
        fontweight="bold",
        pad=6,
    )
    axE.text(
        0.99,
        0.95,
        (
            f"Hourly RMS (t/h | kg/s) — PDE: {mc_pde['hourly_rms_th']:.3f} | {mc_pde['hourly_rms_kg_s']:.3f}  ·  "
            f"LSTM M6/Or: {mc_lstm['hourly_rms_th']:.2f}/{mc_lstm_or['hourly_rms_th']:.2f} ({mc_lstm['hourly_rms_kg_s']:.2f}/{mc_lstm_or['hourly_rms_kg_s']:.2f})  ·  "
            f"GRU M6/Or: {mc_gru['hourly_rms_th']:.2f}/{mc_gru_or['hourly_rms_th']:.2f} ({mc_gru['hourly_rms_kg_s']:.2f}/{mc_gru_or['hourly_rms_kg_s']:.2f})"
        ),
        transform=axE.transAxes,
        va="top",
        ha="right",
        fontsize=5.85,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96),
        zorder=14,
    )

    # ── Panel F (Row 3, Full-Width): Cumulative Mass Conservation Closure (tonnes & % Inventory) ──
    axF = fig.add_subplot(gs[3, :])
    axF_r = axF.twinx()
    axF.set_zorder(axF_r.get_zorder() + 1)
    axF.patch.set_visible(False)
    axF_r.grid(False)
    axF.spines["top"].set_visible(False)
    axF_r.spines["top"].set_visible(False)
    axF_r.spines["right"].set_color(C_PDE)
    axF_r.spines["right"].set_linewidth(1.0)

    pde_cum_rms = np.asarray(mc_pde["cum_rms_by_h_t"], dtype=np.float64)
    lstm_cum_rms = np.asarray(mc_lstm["cum_rms_by_h_t"], dtype=np.float64)
    gru_cum_rms = np.asarray(mc_gru["cum_rms_by_h_t"], dtype=np.float64)
    lstm_or_cum_rms = np.asarray(mc_lstm_or["cum_rms_by_h_t"], dtype=np.float64)
    gru_or_cum_rms = np.asarray(mc_gru_or["cum_rms_by_h_t"], dtype=np.float64)

    axF.axhline(0.0, color="#CBD5E1", lw=0.8, ls="-", zorder=1)
    axF.plot(
        h_mc,
        pde_cum_rms,
        color=C_PDE,
        lw=2.0,
        ls="-",
        marker="s",
        ms=3.8,
        markevery=12,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=9,
    )
    axF.plot(h_mc, gru_cum_rms, color=C_GRU, lw=1.70, ls="-", zorder=5)
    axF.plot(h_mc, gru_or_cum_rms, color=C_GRU, lw=1.35, ls="--", alpha=0.85, zorder=4)
    axF.plot(h_mc, lstm_cum_rms, color=C_LSTM, lw=1.70, ls="-", zorder=7)
    axF.plot(h_mc, lstm_or_cum_rms, color=C_LSTM, lw=1.35, ls="--", alpha=0.85, zorder=6)

    ylim_f = float(max(np.max(gru_cum_rms), np.max(lstm_cum_rms), np.max(gru_or_cum_rms), np.max(lstm_or_cum_rms)) * 1.24)
    ylo_f = -0.08 * ylim_f
    axF.set_xlim(1.0, 167.0)
    axF.set_ylim(ylo_f, ylim_f)
    axF_r.set_ylim(ylo_f / mean_inv_t * 100.0, ylim_f / mean_inv_t * 100.0)
    axF.set_yticks([t for t in [0, 5, 10, 15, 20, 25, 30, 35, 40] if t <= ylim_f])
    axF_r.set_yticks([t for t in [0.00, 0.04, 0.08, 0.12, 0.16] if t <= ylim_f / mean_inv_t * 100.0 + 1e-6])
    axF.set_xticks([1, 24, 48, 72, 96, 120, 144, 167])
    axF.annotate(
        f"1-D FVM PDE (Max {mc_pde['mean_max_abs_cum_t']:.2f} t · {mc_pde['mean_max_abs_cum_pct_inv']:.4f}%)",
        xy=(114.0, float(pde_cum_rms[113])),
        xytext=(114.0, 5.5),
        fontsize=6.2,
        fontweight="bold",
        color=C_PDE,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C_PDE, lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_PDE, lw=0.95, shrinkA=2, shrinkB=3),
        zorder=15,
    )
    axF.set_xlabel("Forecast Horizon Hour h Within Settled 168h (7-Day) Rollout", fontweight="bold")
    axF.set_ylabel("Cumulative Mass RMS (tonnes)", fontweight="bold")
    axF_r.set_ylabel("% of Linepack Inventory", color=C_PDE, fontweight="bold")
    axF_r.tick_params(axis="y", colors=C_PDE)
    axF.set_title(
        f"F. Cumulative Mass Balance Closure RMS |∫ r_mass dt| Over 168h (Settled Mean Inventory = {mean_inv_t:,.0f} t)",
        fontweight="bold",
        pad=6,
    )
    axF.text(
        0.012,
        0.94,
        (
            f"168h Mean |C| (% inv) — PDE: {mc_pde['final_168h_mean_abs_cum_t']:.2f} t ({mc_pde['final_168h_mean_abs_cum_pct_inv']:.4f}%)  ·  "
            f"GRU M6/Or: {mc_gru['final_168h_mean_abs_cum_t']:.1f}/{mc_gru_or['final_168h_mean_abs_cum_t']:.1f} t ({mc_gru['final_168h_mean_abs_cum_pct_inv']:.2f}%/{mc_gru_or['final_168h_mean_abs_cum_pct_inv']:.2f}%)  ·  "
            f"LSTM M6/Or: {mc_lstm['final_168h_mean_abs_cum_t']:.1f}/{mc_lstm_or['final_168h_mean_abs_cum_t']:.1f} t ({mc_lstm['final_168h_mean_abs_cum_pct_inv']:.2f}%/{mc_lstm_or['final_168h_mean_abs_cum_pct_inv']:.2f}%)"
        ),
        transform=axF.transAxes,
        va="top",
        ha="left",
        fontsize=5.75,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96),
        zorder=14,
    )

    fig.subplots_adjust(left=0.095, right=0.905, top=0.902, bottom=0.046)
    p5 = fig_dir / "fig_bench05_pressure_rmse_mape_and_mass_conservation.png"
    fig.savefig(p5, dpi=300, facecolor="white")
    fig.savefig(p5.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return p5


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Re-render PNG figures directly from saved parity_and_bench_bundle.json + SCADA CSV.",
    )
    parser.add_argument(
        "--bench05-only",
        action="store_true",
        help="Compute/update mass_conservation_and_mape_bundle.json and render fig_bench05 only.",
    )
    args = parser.parse_args(argv)

    proj_dir = Path("data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada")
    pvt_path = Path("dist_kaggle/prod8k_scada/gerg2008_pvt_50x50_33ec2b8c.npz")
    scada_csv = Path("data/scada_transient_317h.csv")
    gru_ckpt = Path("data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-gru-v2-3/runs/checkpoint_best.pt")
    lstm_ckpt = Path("data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-lstm-v2-3/runs/checkpoint_best.pt")
    out_dir = Path("data/projections_prod/eval_runs/scada_371h_online_comparison_pi_lstm_vs_pi_gru")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_p = out_dir / "parity_and_bench_bundle.json"
    ts_bundle_p = out_dir / "timeseries_bundle.json"
    mc_bundle_p = out_dir / "mass_conservation_and_mape_bundle.json"

    if args.bench05_only:
        if args.replot_only and mc_bundle_p.is_file():
            mc_b = json.loads(mc_bundle_p.read_text(encoding="utf-8"))
        else:
            ts_b = json.loads(ts_bundle_p.read_text(encoding="utf-8"))
            pb = json.loads(bundle_p.read_text(encoding="utf-8"))
            mc_b = _extract_pressure_mape_and_mass_conservation_bundle(
                proj_dir=proj_dir,
                pvt_path=pvt_path,
                scada_csv=scada_csv,
                gru_ckpt=gru_ckpt,
                lstm_ckpt=lstm_ckpt,
                ts_bundle=ts_b,
                parity_bundle=pb,
            )
            mc_bundle_p.write_text(json.dumps(_json_sanitize(mc_b), separators=(",", ":")), encoding="utf-8")
            print(f"[SAVED] {mc_bundle_p} ({mc_bundle_p.stat().st_size / 1024:.1f} KiB)")
        p5 = _render_pressure_mape_and_mass_conservation_figure(mc_b, out_dir / "figures")
        print(f"  fig_bench05_pressure_rmse_mape_and_mass_conservation: {p5}")
        return 0

    if args.replot_only and bundle_p.is_file():
        bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        if "q_in_raw" not in bundle["scada_raw"] or "q_out_raw" not in bundle["scada_raw"]:
            scada_data = load_scada_371h_series(scada_csv, quad_mode="trapezoidal")
            bundle["scada_raw"]["q_in_raw"] = _round_list(scada_data["raw"]["Q_in"], 3)
            bundle["scada_raw"]["q_out_raw"] = _round_list(scada_data["raw"]["Q_out"], 3)
        figs = _render_figures(bundle, out_dir / "figures")
        if ts_bundle_p.is_file():
            ts_b = json.loads(ts_bundle_p.read_text(encoding="utf-8"))
            p4 = _render_param_linepack_overlay_figure(ts_b, out_dir / "figures")
            figs["fig_bench04_params_overlay_linepack_mape"] = str(p4)
        if mc_bundle_p.is_file():
            mc_b = json.loads(mc_bundle_p.read_text(encoding="utf-8"))
            p5 = _render_pressure_mape_and_mass_conservation_figure(mc_b, out_dir / "figures")
            figs["fig_bench05_pressure_rmse_mape_and_mass_conservation"] = str(p5)
        bundle["exported_figures"] = figs
        bundle_p.write_text(json.dumps(_json_sanitize(bundle), separators=(",", ":")), encoding="utf-8")
        print(f"[REPLOT SAVED] {bundle_p} ({bundle_p.stat().st_size / 1024:.1f} KiB)")
        for k, v in figs.items():
            print(f"  {k}: {v}")
        return 0

    device = torch.device("cpu")
    assets = discover_projection_assets(projection_dir=proj_dir, pvt_path=pvt_path)
    norm = PipelineNormalizer.from_json(assets["normalization_path"]).to(device)
    dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
    pvt = TorchPVTTable(assets["pvt_path"]).to(device)

    scada_data = load_scada_371h_series(scada_csv, quad_mode="trapezoidal")
    raw = scada_data["raw"]
    n_rows = int(scada_data["n_rows"])
    p_raw_ends = scada_data["P_full"].astype(np.float64)

    alpha_ref, kc_ref, eps_ref = OFFLINE_PDE_THETA_REF
    case_cal = build_scada_case(
        raw,
        name="PDE_Calibrated_Inlet_371h",
        eps_drift=eps_ref,
        drift_policy="inlet",
        kc_multiplier=kc_ref,
        roughness_multiplier=alpha_ref,
        dynamic_temp=True,
        legacy_1h_lag=False,
        p_in_init_barg=float(raw["P_in_barg"][0]),
        p_out_init_barg=float(raw["P_out_barg"][0]),
    )
    res_cal = solve_numba_rk4(case_cal, dt=14.0)
    p_pde_ends = np.column_stack([res_cal["P"][:n_rows, 0], res_cal["P"][:n_rows, -1]]) / 1.0e5

    def _pack_pde(pp: np.ndarray, pt: np.ndarray) -> Dict[str, Any]:
        return {
            "overall": _compute_regression_metrics(pp, pt),
            "inlet": _compute_regression_metrics(pp[:, 0], pt[:, 0]),
            "outlet": _compute_regression_metrics(pp[:, 1], pt[:, 1]),
            "dP": _compute_regression_metrics(pp[:, 0] - pp[:, 1], pt[:, 0] - pt[:, 1]),
        }

    models_out: Dict[str, Any] = {}
    for m_label, ckpt_p in (("PI-GRU", gru_ckpt), ("PI-LSTM", lstm_ckpt)):
        model, _ = load_frozen_surrogate(ckpt_p, norm, dsti, pvt, device)
        m_res: Dict[str, Any] = {}
        for m_id in ("M6_iukf", "M6_huber", "uncalibrated_prior"):
            print(f"[PARITY EXTRACT] {m_label} / {m_id}...", flush=True)
            m_res[m_id] = _extract_raw_scada_predictions(
                model,
                norm,
                pvt,
                device,
                scada_data,
                method_id=m_id,
                recal_stride_h=12,
                settled_min_t0=60,
            )
        models_out[m_label] = m_res

    bundle: Dict[str, Any] = {
        "schema_version": "sml-scada-371h-parity-bench-v1.0",
        "ground_truth_source": "data/scada_transient_317h.csv (Raw SCADA INLET P & OUTLET P converted via +1.01325 bar)",
        "scada_raw": {
            "t_h": [int(round(x)) for x in scada_data["t_hours"]],
            "p_in_bar": _round_list(p_raw_ends[:, 0], 4),
            "p_out_bar": _round_list(p_raw_ends[:, 1], 4),
            "q_in_raw": _round_list(raw["Q_in"], 3),
            "q_out_raw": _round_list(raw["Q_out"], 3),
        },
        "pde_continuous": {
            "p_in_bar": _round_list(p_pde_ends[:, 0], 4),
            "p_out_bar": _round_list(p_pde_ends[:, 1], 4),
            "metrics_vs_raw_scada_all": _pack_pde(p_pde_ends, p_raw_ends),
            "metrics_vs_raw_scada_settled": _pack_pde(p_pde_ends[61:], p_raw_ends[61:]),
        },
        "models": models_out,
    }

    figs = _render_figures(bundle, out_dir / "figures")
    bundle["exported_figures"] = figs
    bundle_p.write_text(json.dumps(_json_sanitize(bundle), separators=(",", ":")), encoding="utf-8")
    print(f"[SAVED] {bundle_p} ({bundle_p.stat().st_size / 1024:.1f} KiB)")
    for k, v in figs.items():
        print(f"  {k}: {v}")

    print("\n=== VERIFIED METRICS STRICTLY VS. RAW SCADA (Settled t >= 61h) ===")
    for arch in ("PI-GRU", "PI-LSTM"):
        for mid in ("M6_iukf", "M6_huber", "uncalibrated_prior"):
            m = models_out[arch][mid]["metrics_vs_raw_scada"]
            l1 = m["live_1h_settled"]["overall"]
            l24 = m["lead_24h_settled"]["overall"]
            l168 = m["rolling_168h_settled"]["overall"]
            dp1 = m["live_1h_settled"]["dP"]
            print(
                f"  {arch:7s} {mid:18s} | 1h RMSE={l1['rmse']:.4f} (R2={l1['r2']:.5f}, Bias={l1['bias']:+.4f}) "
                f"| 1h dP={dp1['rmse']:.4f} | 24h Lead={l24['rmse']:.4f} (R2={l24['r2']:.5f}) "
                f"| 168h Roll={l168['rmse']:.4f}"
            )
    pm = bundle["pde_continuous"]["metrics_vs_raw_scada_settled"]["overall"]
    print(f"  1-D FVM PDE Continuous    | 371h Settled RMSE={pm['rmse']:.4f} (R2={pm['r2']:.5f}, Bias={pm['bias']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

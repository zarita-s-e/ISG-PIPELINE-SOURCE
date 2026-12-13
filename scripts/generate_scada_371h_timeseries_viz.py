#!/usr/bin/env python3
"""Extract detailed hourly/rolling timeseries for PI-GRU v2.3 & PI-LSTM v2.3 and render 300-DPI plots."""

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
from benchmarks.scada_accuracy import build_scada_case, compute_linepack_tonnes  # noqa: E402
from pipetwin_train.calibration_bench.calibrators import (  # noqa: E402
    DEFAULT_PRIOR_COV_DIAG,
    build_calibrator,
)
from pipetwin_train.calibration_bench.runner import load_frozen_surrogate  # noqa: E402
from pipetwin_train.data_loader import (  # noqa: E402
    THETA_PRIOR_MEAN,
    THETA_PRIOR_STD,
    PipelineNormalizer,
    discover_projection_assets,
)
from pipetwin_train.physics import DSTIReconstructor, TorchPVTTable  # noqa: E402
from pipetwin_train.scada_online_bench import (  # noqa: E402
    OFFLINE_PDE_THETA_REF,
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


def _trailing_rms(err_sq: np.ndarray, window: int = 12) -> np.ndarray:
    """Causal trailing RMS over valid finite entries up to length `window`."""
    out = np.full(err_sq.shape[0], np.nan, dtype=np.float64)
    for i in range(err_sq.shape[0]):
        s = max(0, i - window + 1)
        seg = err_sq[s : i + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[i] = float(np.sqrt(np.mean(fin)))
    return out


def _run_detailed_model_timeseries(
    model: torch.nn.Module,
    normalizer: PipelineNormalizer,
    pvt_table: TorchPVTTable,
    device: torch.device,
    scada_data: Mapping[str, Any],
    m_pde_seg: np.ndarray,
    lp_pde_t: np.ndarray,
    *,
    method_id: str,
    recal_stride_h: int = 12,
) -> Dict[str, Any]:
    x_full = scada_data["X_full"]
    u_full = scada_data["U_full"]
    p_full = scada_data["P_full"]
    n_rows = int(scada_data["n_rows"])

    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    oracle_np = np.asarray(OFFLINE_PDE_THETA_REF, dtype=np.float64)
    prior_std = np.asarray(THETA_PRIOR_STD, dtype=np.float64)
    cov0_np = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    is_static_prior = method_id == "uncalibrated_prior"
    is_static_oracle = method_id == "oracle_pde_theta"

    calibrator = None
    if not (is_static_prior or is_static_oracle):
        calibrator = build_calibrator(
            method_id, model, normalizer, device, pvt_table=pvt_table, window_hours=48
        )
        calibrator.reset(prior_np, cov0_np)

    theta_curr = oracle_np.copy() if is_static_oracle else prior_np.copy()
    theta_std_curr = (
        np.zeros(3, dtype=np.float64)
        if (is_static_prior or is_static_oracle)
        else np.sqrt(np.diag(cov0_np))
    )
    did_cold = False

    recal_origins = set(range(12 + int(recal_stride_h), n_rows - 1, int(recal_stride_h)))
    eval_168_origins = set(_eval_origins_list(n_rows=n_rows, stride_h=12))

    # Include cold-start point at t=12h in parameter timeline
    param_t: List[int] = [12]
    alpha_hat: List[float] = [float(theta_curr[0])]
    kc_hat: List[float] = [float(theta_curr[1])]
    drift_hat: List[float] = [float(theta_curr[2])]
    alpha_std: List[float] = [float(theta_std_curr[0])]
    kc_std: List[float] = [float(theta_std_curr[1])]
    drift_std: List[float] = [float(theta_std_curr[2])]

    # Hourly arrays indexed by target time t = 13 .. 370 (for 1h-ahead) or origin t0
    t_1h: List[int] = []
    p_1h_sq_err: List[float] = []
    p_1h_rmse: List[float] = []
    lp_1h_hat: List[float] = []
    lp_1h_err: List[float] = []
    q_in_corr_1h: List[float] = []
    mflow_seg_1h_rmse: List[float] = []

    t_24h: List[int] = []
    p_24h_rmse: List[float] = []

    t_168h: List[int] = []
    p_168h_rmse: List[float] = []
    lp_168h_rmse: List[float] = []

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
            cov_m = np.asarray(res.theta_cov, dtype=np.float64).reshape(3, 3)
            theta_std_curr = np.sqrt(np.maximum(np.diag(cov_m), 0.0))

            param_t.append(int(t_now))
            alpha_hat.append(float(theta_curr[0]))
            kc_hat.append(float(theta_curr[1]))
            drift_hat.append(float(theta_curr[2]))
            alpha_std.append(float(theta_std_curr[0]))
            kc_std.append(float(theta_std_curr[1]))
            drift_std.append(float(theta_std_curr[2]))

        rem_h = (n_rows - 1) - t_now
        is_168 = t_now in eval_168_origins
        h_run = 168 if is_168 else min(24, rem_h)
        win_now = slice_causal_window(x_full, u_full, p_full, t_now, h_run)
        preds, _ = _surrogate_predict(
            model,
            normalizer,
            device,
            win_now["X_hist"],
            win_now["P_0_ends"],
            win_now["U_fut"],
            theta_curr,
            full_outputs=True,
        )
        p_pred = preds["P_ends_fut"]
        p_true = win_now["P_true"].astype(np.float64)
        lp_pred = preds["linepack_kg"].ravel() / 1000.0
        df_seg = preds["delta_F_seg"]  # (H, 39)

        # Target hour t_next = t_now + 1
        t_next = t_now + 1
        t_1h.append(int(t_next))
        sq_1h = float(np.mean((p_pred[0] - p_true[0]) ** 2))
        p_1h_sq_err.append(sq_1h)
        p_1h_rmse.append(float(math.sqrt(sq_1h)))
        lp_1h_hat.append(float(lp_pred[0]))
        lp_1h_err.append(float(lp_pred[0] - lp_pde_t[t_next]))

        # Reconstruct 39-segment internal mass flow: F_seg_hat = 0.5 * (m_in_corr + m_out) + delta_F_seg
        m_in_obs_next = float(win_now["U_fut"][0, 0])
        m_out_next = float(win_now["U_fut"][0, 2])
        m_in_corr_next = m_in_obs_next - float(theta_curr[2])
        q_in_corr_1h.append(m_in_corr_next)
        f_seg_hat_next = 0.5 * (m_in_corr_next + m_out_next) + df_seg[0]
        mflow_seg_1h_rmse.append(
            float(np.sqrt(np.mean((f_seg_hat_next - m_pde_seg[t_next]) ** 2)))
        )

        if h_run >= 24:
            t_24h.append(int(t_now))
            p_24h_rmse.append(float(np.sqrt(np.mean((p_pred[:24] - p_true[:24]) ** 2))))

        if is_168:
            t_168h.append(int(t_now))
            p_168h_rmse.append(float(np.sqrt(np.mean((p_pred - p_true) ** 2))))
            lp_168h_rmse.append(
                float(np.sqrt(np.mean((lp_pred - lp_pde_t[t_now + 1 : t_now + 169]) ** 2)))
            )

    a_arr = np.asarray(alpha_hat, dtype=np.float64)
    k_arr = np.asarray(kc_hat, dtype=np.float64)
    d_arr = np.asarray(drift_hat, dtype=np.float64)
    da = np.abs(a_arr - oracle_np[0])
    dk = np.abs(k_arr - oracle_np[1])
    dd = np.abs(d_arr - oracle_np[2])
    norm_err = np.sqrt(
        ((da / prior_std[0]) ** 2 + (dk / prior_std[1]) ** 2 + (dd / prior_std[2]) ** 2)
        / 3.0
    )
    p_1h_roll12 = _trailing_rms(np.asarray(p_1h_sq_err, dtype=np.float64), window=12)

    return {
        "param_timeline": {
            "t_h": param_t,
            "alpha_eps": _round_list(a_arr, 5),
            "k_c": _round_list(k_arr, 5),
            "eps_drift": _round_list(d_arr, 4),
            "alpha_std": _round_list(alpha_std, 5),
            "kc_std": _round_list(kc_std, 5),
            "drift_std": _round_list(drift_std, 4),
            "err_alpha": _round_list(da, 5),
            "err_kc": _round_list(dk, 5),
            "err_drift": _round_list(dd, 4),
            "norm_theta_err": _round_list(norm_err, 4),
        },
        "hourly_1h": {
            "t_h": t_1h,
            "p_1h_rmse": _round_list(p_1h_rmse, 4),
            "p_1h_roll12_rmse": _round_list(p_1h_roll12, 4),
            "lp_1h_hat_t": _round_list(lp_1h_hat, 2),
            "lp_1h_err_t": _round_list(lp_1h_err, 2),
            "q_in_corr_kg_s": _round_list(q_in_corr_1h, 3),
            "mflow_seg_1h_rmse": _round_list(mflow_seg_1h_rmse, 3),
        },
        "horizon_24h": {
            "t0_h": t_24h,
            "p_24h_rmse": _round_list(p_24h_rmse, 4),
        },
        "rolling_168h": {
            "t0_h": t_168h,
            "p_168h_rmse": _round_list(p_168h_rmse, 4),
            "lp_168h_rmse_t": _round_list(lp_168h_rmse, 2),
        },
    }


def _render_timeseries_figures(bundle: Mapping[str, Any], fig_dir: Path) -> Dict[str, str]:
    from matplotlib.lines import Line2D
    from pipetwin_train.plot_style import (
        A4_H_FULL,
        A4_W,
        C_BORDER,
        C_GATE,
        C_GRID,
        C_GRU,
        C_LSTM,
        C_MUTED,
        C_PDE,
        CALLOUT_BBOX,
        add_master_legend,
        apply_fig5_style,
        save_a4_figure,
        style_open_axes,
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    apply_fig5_style()

    gru = bundle["models"]["PI-GRU"]
    lstm = bundle["models"]["PI-LSTM"]
    ref = bundle["pde_reference"]
    prior = bundle["cold_prior"]

    # ------------------------------------------------------------------
    # Figure TS-01 (A4 Portrait, 4x2): Parameter Evolution & Convergence
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(4, 2, figsize=(A4_W, A4_H_FULL), sharex=True)
    fig.suptitle(
        "Cold-Start Parameter Evolution & Convergence Over Time (371h SCADA)\n"
        "PI-GRU vs. PI-LSTM · Online M6_iukf (Solid, ±2σ) & M6_huber (Dashed)",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )
    master_ts01 = [
        Line2D([0], [0], color=C_PDE, lw=1.35, ls=":", label="PDE Ref (θ*)"),
        Line2D([0], [0], color=C_GATE, lw=1.15, ls="-.", label="Cold Prior"),
        Line2D([0], [0], color=C_GRU, lw=1.8, ls="-", marker="o", ms=3.8, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU (M6_iukf)"),
        Line2D([0], [0], color=C_GRU, lw=1.4, ls="--", label="PI-GRU (M6_huber)"),
        Line2D([0], [0], color=C_LSTM, lw=1.8, ls="-", marker="D", ms=3.6, markeredgecolor="white", markeredgewidth=0.4, label="PI-LSTM (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.4, ls="--", label="PI-LSTM (M6_huber)"),
    ]
    add_master_legend(fig, master_ts01, ncol=3, y=0.952, fontsize=6.6, columnspacing=1.25)

    param_specs = [
        ("alpha_eps", "err_alpha", "Roughness α_ε", ref["alpha_eps"], prior["alpha_eps"], "|α_ε − α*|", f"Ref {ref['alpha_eps']:.4f}"),
        ("k_c", "err_kc", "Capacitance k_c", ref["k_c"], prior["k_c"], "|k_c − k_c*|", f"Ref {ref['k_c']:.4f}"),
        ("eps_drift", "err_drift", "Inlet Drift (kg/s)", ref["eps_drift_kg_s"], prior["eps_drift_kg_s"], "|ε − ε*| (kg/s)", f"Ref {ref['eps_drift_kg_s']:.3f}"),
    ]

    for row_idx, (key, err_key, y_lbl, r_val, p_val, err_lbl, ref_txt) in enumerate(param_specs):
        ax_l = axes[row_idx, 0]
        ax_r = axes[row_idx, 1]

        ax_l.axvline(60.0, color=C_GATE, ls="--", lw=0.9, alpha=0.8, zorder=1)
        ax_r.axvline(60.0, color=C_GATE, ls="--", lw=0.9, alpha=0.8, zorder=1)

        for m_lbl, m_dict, col, mk in (("PI-GRU", gru, C_GRU, "o"), ("PI-LSTM", lstm, C_LSTM, "D")):
            pt_i = m_dict["M6_iukf"]["param_timeline"]
            pt_h = m_dict["M6_huber"]["param_timeline"]
            t_arr = np.asarray(pt_i["t_h"], dtype=np.float64)
            v_i = np.asarray(pt_i[key], dtype=np.float64)
            v_h = np.asarray(pt_h[key], dtype=np.float64)
            std_key = {"alpha_eps": "alpha_std", "k_c": "kc_std", "eps_drift": "drift_std"}[key]
            s_i = np.asarray(pt_i[std_key], dtype=np.float64)

            ax_l.fill_between(t_arr, v_i - 2.0 * s_i, v_i + 2.0 * s_i, color=col, alpha=0.10, zorder=2)
            ax_l.plot(t_arr, v_i, color=col, lw=1.65, marker=mk, ms=2.8, markeredgecolor="white", markeredgewidth=0.35, zorder=5)
            ax_l.plot(t_arr, v_h, color=col, lw=1.20, ls="--", zorder=4)

            ax_r.plot(t_arr, pt_i[err_key], color=col, lw=1.65, marker=mk, ms=2.8, markeredgecolor="white", markeredgewidth=0.35, zorder=5)
            ax_r.plot(t_arr, pt_h[err_key], color=col, lw=1.20, ls="--", zorder=4)

        ax_l.axhline(r_val, color=C_PDE, ls=":", lw=1.25, zorder=3)
        ax_l.axhline(p_val, color=C_GATE, ls="-.", lw=0.95, zorder=2)
        ax_l.text(0.98, 0.94, ref_txt, transform=ax_l.transAxes, va="top", ha="right", fontsize=5.6, family="monospace", bbox=CALLOUT_BBOX, zorder=10)
        ax_l.set_ylabel(y_lbl, fontweight="bold")
        ax_r.set_ylabel(err_lbl, fontweight="bold")
        ax_r.set_ylim(bottom=0.0)
        ax_l.set_xlim(0.0, 372.0)
        ax_l.set_xticks([0, 60, 120, 180, 240, 300, 360])
        if row_idx == 0:
            ax_l.set_title("A. Parameter Evolution (Solid = IUKF ±2σ, Dashed = Huber)", fontweight="bold", pad=6)
            ax_r.set_title("B. Absolute Parameter Error |θ(t) − θ*|", fontweight="bold", pad=6)
        style_open_axes(ax_l)
        style_open_axes(ax_r)

    # Row 3: Posterior Uncertainty & Joint Normalized Parameter Error
    ax_bl = axes[3, 0]
    ax_br = axes[3, 1]
    ax_bl.axvline(60.0, color=C_GATE, ls="--", lw=0.9, alpha=0.8, zorder=1)
    ax_br.axvline(60.0, color=C_GATE, ls="--", lw=0.9, alpha=0.8, zorder=1)
    for m_lbl, m_dict, col, mk in (("PI-GRU", gru, C_GRU, "o"), ("PI-LSTM", lstm, C_LSTM, "D")):
        pt_i = m_dict["M6_iukf"]["param_timeline"]
        pt_h = m_dict["M6_huber"]["param_timeline"]
        t_arr = np.asarray(pt_i["t_h"], dtype=np.float64)
        ax_bl.plot(t_arr, pt_i["drift_std"], color=col, lw=1.6, marker=mk, ms=2.8, markeredgecolor="white", markeredgewidth=0.35, zorder=5)
        ax_bl.plot(t_arr, np.asarray(pt_i["kc_std"]) * 10.0, color=col, lw=1.2, ls="--", zorder=4)
        ax_br.plot(t_arr, pt_i["norm_theta_err"], color=col, lw=1.65, marker=mk, ms=2.8, markeredgecolor="white", markeredgewidth=0.35, zorder=5)
        ax_br.plot(t_arr, pt_h["norm_theta_err"], color=col, lw=1.2, ls="--", zorder=4)
    ax_bl.text(
        0.98, 0.94, "Solid: σ(ε_drift) · Dashed: 10×σ(k_c)",
        transform=ax_bl.transAxes, va="top", ha="right", fontsize=5.6, family="monospace", bbox=CALLOUT_BBOX, zorder=10,
    )
    ax_bl.set_ylabel("Posterior Uncertainty σ", fontweight="bold")
    ax_bl.set_xlabel("Online Deployment Time t (hours)", fontweight="bold")
    ax_bl.set_ylim(bottom=0.0)
    ax_bl.set_title("C. Posterior Uncertainty Shrinkage", fontweight="bold", pad=6)
    ax_br.set_ylabel("Norm. Error ||θ − θ*|| / σ_prior", fontweight="bold")
    ax_br.set_xlabel("Online Deployment Time t (hours)", fontweight="bold")
    ax_br.set_ylim(bottom=0.0)
    ax_br.set_title("D. Joint Normalized Error ||Δθ(t)||_2", fontweight="bold", pad=6)
    style_open_axes(ax_bl)
    style_open_axes(ax_br)

    fig.subplots_adjust(left=0.095, right=0.965, top=0.878, bottom=0.048, hspace=0.30, wspace=0.28)
    p1 = save_a4_figure(fig, fig_dir / "fig_ts01_parameter_evolution_and_convergence.png")

    # ------------------------------------------------------------------
    # Figure TS-02 (A4 Portrait, 4x1): Mass Flow, 39-Seg Flow RMSE & Linepack
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(4, 1, figsize=(A4_W, A4_H_FULL), sharex=True)
    fig.suptitle(
        "Mass Flow, 39-Segment Internal Flow RMSE & GERG-2008 Linepack Evolution\n"
        "1-D FVM PDE vs. Online (M6_iukf, Solid) & Oracle (θ*, Dashed) Surrogates (371h SCADA)",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )
    master_ts02 = [
        Line2D([0], [0], color=C_PDE, lw=1.9, ls="-", label="1-D FVM PDE (Truth)"),
        Line2D([0], [0], color=C_GRU, lw=1.7, ls="-", label="PI-GRU (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.7, ls="-", label="PI-LSTM (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.4, ls="--", label="PI-LSTM (Oracle θ*)"),
        Line2D([0], [0], color=C_GATE, lw=1.25, ls="-.", label="Uncal. Prior / Outlet Q"),
    ]
    add_master_legend(fig, master_ts02, ncol=5, y=0.949, fontsize=6.45, columnspacing=0.80)

    t_all = np.asarray(bundle["scada"]["t_h"], dtype=np.float64)
    t_1h = np.asarray(gru["M6_iukf"]["hourly_1h"]["t_h"], dtype=np.float64)

    ax = axes[0]
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    ax.plot(t_all, bundle["scada"]["q_in_raw"], color=C_BORDER, lw=1.25, zorder=2)
    ax.plot(t_all, bundle["scada"]["q_in_pde_true"], color=C_PDE, ls="-", lw=1.55, zorder=3)
    ax.plot(t_1h, gru["M6_iukf"]["hourly_1h"]["q_in_corr_kg_s"], color=C_GRU, lw=1.25, alpha=0.92, zorder=4)
    ax.plot(t_1h, lstm["M6_iukf"]["hourly_1h"]["q_in_corr_kg_s"], color=C_LSTM, lw=1.15, alpha=0.90, zorder=5)
    ax.plot(t_all, bundle["scada"]["q_out"], color=C_GATE, lw=1.35, ls="-.", zorder=4)
    ax.text(0.012, 0.06, "Gray: Raw Q_in · Black: PDE True Q_in · Slate dash-dot: Outlet Q_out", transform=ax.transAxes, va="bottom", ha="left", fontsize=5.8, color=C_GATE, bbox=CALLOUT_BBOX, zorder=10)
    ax.set_ylabel("Mass Flow (kg/s)", fontweight="bold")
    ax.set_xlim(0.0, 372.0)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_title("A. Boundary Mass Flow & Online Drift-Corrected Inlet Flow", fontweight="bold", pad=6)
    style_open_axes(ax)

    ax = axes[1]
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    ax.plot(t_1h, gru["uncalibrated_prior"]["hourly_1h"]["mflow_seg_1h_rmse"], color=C_GATE, lw=1.05, ls="-.", alpha=0.75, zorder=2)
    ax.plot(t_1h, gru["M6_iukf"]["hourly_1h"]["mflow_seg_1h_rmse"], color=C_GRU, lw=1.45, zorder=4)
    ax.plot(t_1h, lstm["M6_iukf"]["hourly_1h"]["mflow_seg_1h_rmse"], color=C_LSTM, lw=1.35, zorder=5)
    ax.plot(t_1h, lstm["oracle_pde_theta"]["hourly_1h"]["mflow_seg_1h_rmse"], color=C_LSTM, lw=1.15, ls="--", alpha=0.85, zorder=3)
    ax.text(63.5, ax.get_ylim()[1] * 0.92, "Settled Gate (t ≥ 60h)", fontsize=6.0, color=C_GATE, va="top", fontweight="bold")
    ax.set_ylabel("39-Seg Flow RMSE (kg/s)", fontweight="bold")
    ax.set_ylim(bottom=0.0)
    ax.set_title("B. 39-Segment Internal Mass Flow RMSE vs. 1-D FVM PDE", fontweight="bold", pad=6)
    style_open_axes(ax)

    ax = axes[2]
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    ax.plot(t_all, bundle["scada"]["lp_pde_t"], color=C_PDE, lw=1.9, zorder=4)
    ax.plot(t_1h, gru["M6_iukf"]["hourly_1h"]["lp_1h_hat_t"], color=C_GRU, lw=1.35, zorder=5)
    ax.plot(t_1h, lstm["M6_iukf"]["hourly_1h"]["lp_1h_hat_t"], color=C_LSTM, lw=1.35, zorder=6)
    ax.plot(t_1h, lstm["oracle_pde_theta"]["hourly_1h"]["lp_1h_hat_t"], color=C_LSTM, lw=1.20, ls="--", alpha=0.85, zorder=5)
    ax.set_ylabel("Linepack (tonnes)", fontweight="bold")
    ax.set_title("C. GERG-2008 EOS Total Pipeline Linepack Evolution", fontweight="bold", pad=6)
    style_open_axes(ax)

    ax = axes[3]
    ax.axhline(0.0, color=C_PDE, lw=1.0, zorder=2)
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    ax.plot(t_1h, gru["uncalibrated_prior"]["hourly_1h"]["lp_1h_err_t"], color=C_GATE, lw=1.05, ls="-.", alpha=0.75, zorder=2)
    ax.plot(t_1h, gru["M6_iukf"]["hourly_1h"]["lp_1h_err_t"], color=C_GRU, lw=1.45, zorder=4)
    ax.plot(t_1h, lstm["M6_iukf"]["hourly_1h"]["lp_1h_err_t"], color=C_LSTM, lw=1.40, zorder=5)
    ax.plot(t_1h, lstm["oracle_pde_theta"]["hourly_1h"]["lp_1h_err_t"], color=C_LSTM, lw=1.20, ls="--", alpha=0.85, zorder=6)
    ax.set_ylabel("LP Error (tonnes)", fontweight="bold")
    ax.set_xlabel("Online Deployment Time t (hours)", fontweight="bold")
    ax.set_title("D. 1h-Ahead Linepack Inventory Error (Surrogate − PDE Truth)", fontweight="bold", pad=6)
    style_open_axes(ax)

    fig.subplots_adjust(left=0.095, right=0.960, top=0.902, bottom=0.048, hspace=0.34)
    p2 = save_a4_figure(fig, fig_dir / "fig_ts02_massflow_and_linepack_timeseries.png")

    # ------------------------------------------------------------------
    # Figure TS-03 (A4 Portrait, 3x1): Pressure RMSE Timeseries (1h, 24h, 168h)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(A4_W, A4_H_FULL), sharex=True)
    fig.suptitle(
        "Endpoint Pressure RMSE Timeseries Across Lead Horizons (1h, 24h & 168h)\n"
        "PI-GRU vs. PI-LSTM · Online M6_iukf (Solid), Oracle θ* (Dashed) & Cold Prior (371h SCADA)",
        fontweight="bold",
        fontsize=9.3,
        y=0.986,
    )
    master_ts03 = [
        Line2D([0], [0], color=C_PDE, lw=1.7, ls="-", label="1-D FVM PDE (Cont.)"),
        Line2D([0], [0], color=C_GATE, lw=1.35, ls="-.", marker="v", ms=3.8, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU (Cold Prior)"),
        Line2D([0], [0], color=C_GRU, lw=1.8, ls="-", marker="o", ms=4.0, markeredgecolor="white", markeredgewidth=0.4, label="PI-GRU (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.8, ls="-", marker="D", ms=3.8, markeredgecolor="white", markeredgewidth=0.4, label="PI-LSTM (M6_iukf)"),
        Line2D([0], [0], color=C_LSTM, lw=1.45, ls="--", marker="D", ms=3.6, markerfacecolor="white", markeredgewidth=1.0, label="PI-LSTM (Oracle θ*)"),
        Line2D([0], [0], color=C_MUTED, lw=1.35, ls=":", marker="^", ms=3.6, markeredgecolor="white", markeredgewidth=0.4, label="PI-LSTM (M6_huber)"),
    ]
    add_master_legend(fig, master_ts03, ncol=3, y=0.952, fontsize=6.6, columnspacing=1.20)

    ax = axes[0]
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    ax.plot(t_1h, gru["uncalibrated_prior"]["hourly_1h"]["p_1h_roll12_rmse"], color=C_GATE, lw=1.15, ls="-.", alpha=0.80, zorder=2)
    ax.plot(t_1h, gru["M6_iukf"]["hourly_1h"]["p_1h_roll12_rmse"], color=C_GRU, lw=1.65, zorder=4)
    ax.plot(t_1h, lstm["M6_iukf"]["hourly_1h"]["p_1h_roll12_rmse"], color=C_LSTM, lw=1.60, zorder=5)
    ax.plot(t_1h, lstm["oracle_pde_theta"]["hourly_1h"]["p_1h_roll12_rmse"], color=C_LSTM, lw=1.25, ls="--", alpha=0.85, zorder=6)
    ax.text(63.5, ax.get_ylim()[1] * 0.94, "Settled Gate (t ≥ 60h)", fontsize=6.2, color=C_GATE, va="top", fontweight="bold")
    ax.set_ylabel("1h-Ahead RMSE (bar)", fontweight="bold")
    ax.set_xlim(0.0, 372.0)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_ylim(bottom=0.0)
    ax.set_title("A. Live 1h-Ahead Pressure RMSE (12h Causal Trailing RMS)", fontweight="bold", pad=6)
    style_open_axes(ax)

    ax = axes[1]
    t_24 = np.asarray(gru["M6_iukf"]["horizon_24h"]["t0_h"], dtype=np.float64)
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    ax.plot(t_24, gru["uncalibrated_prior"]["horizon_24h"]["p_24h_rmse"], color=C_GATE, lw=1.15, ls="-.", alpha=0.80, zorder=2)
    ax.plot(t_24, gru["M6_iukf"]["horizon_24h"]["p_24h_rmse"], color=C_GRU, lw=1.55, zorder=4)
    ax.plot(t_24, lstm["M6_iukf"]["horizon_24h"]["p_24h_rmse"], color=C_LSTM, lw=1.50, zorder=5)
    ax.plot(t_24, lstm["oracle_pde_theta"]["horizon_24h"]["p_24h_rmse"], color=C_LSTM, lw=1.25, ls="--", alpha=0.85, zorder=6)
    ax.set_ylabel("24h Forecast RMSE (bar)", fontweight="bold")
    ax.set_ylim(bottom=0.0)
    ax.set_title("B. Rolling 24h-Ahead Endpoint Pressure RMSE vs. Origin t0", fontweight="bold", pad=6)
    style_open_axes(ax)

    ax = axes[2]
    t_168 = np.asarray(gru["M6_iukf"]["rolling_168h"]["t0_h"], dtype=np.float64)
    ax.axvline(60.0, color=C_GATE, ls="--", lw=1.0, zorder=1)
    pde_168 = float(bundle["pde_continuous_168h_settled_rmse"])
    ax.axhline(pde_168, color=C_PDE, ls="-", lw=1.7, zorder=3)
    ax.plot(t_168, gru["uncalibrated_prior"]["rolling_168h"]["p_168h_rmse"], color=C_GATE, marker="v", ms=3.8, markeredgecolor="white", markeredgewidth=0.4, lw=1.35, ls="-.", zorder=3)
    ax.plot(t_168, gru["M6_iukf"]["rolling_168h"]["p_168h_rmse"], color=C_GRU, marker="o", ms=4.0, markeredgecolor="white", markeredgewidth=0.45, lw=1.8, zorder=5)
    ax.plot(t_168, lstm["M6_iukf"]["rolling_168h"]["p_168h_rmse"], color=C_LSTM, marker="D", ms=3.8, markeredgecolor="white", markeredgewidth=0.45, lw=1.8, zorder=6)
    ax.plot(t_168, lstm["M6_huber"]["rolling_168h"]["p_168h_rmse"], color=C_MUTED, marker="^", ms=3.8, markeredgecolor="white", markeredgewidth=0.4, lw=1.35, ls=":", zorder=4)
    ax.plot(t_168, lstm["oracle_pde_theta"]["rolling_168h"]["p_168h_rmse"], color=C_LSTM, marker="D", ms=3.6, markerfacecolor="white", markeredgewidth=1.05, lw=1.45, ls="--", zorder=7)
    ax.annotate(
        f"1-D FVM PDE Cont. ({pde_168:.3f} bar)",
        xy=(260.0, pde_168),
        xytext=(260.0, 0.34),
        fontsize=6.2,
        fontweight="bold",
        color=C_PDE,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C_PDE, lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_PDE, lw=0.95, shrinkA=2, shrinkB=3),
        zorder=15,
    )
    ax.set_ylabel("168h Forecast RMSE (bar)", fontweight="bold")
    ax.set_xlabel("Forecast Origin t0 / Deployment Time t (hours)", fontweight="bold")
    ax.set_ylim(bottom=0.0)
    ax.set_title("C. Rolling 168h-Ahead Endpoint Pressure RMSE vs. Origin t0", fontweight="bold", pad=6)
    style_open_axes(ax)

    fig.subplots_adjust(left=0.095, right=0.960, top=0.878, bottom=0.048, hspace=0.34)
    p3 = save_a4_figure(fig, fig_dir / "fig_ts03_pressure_rmse_timeseries.png")

    return {
        "fig_ts01_parameter_evolution_and_convergence": str(p1),
        "fig_ts02_massflow_and_linepack_timeseries": str(p2),
        "fig_ts03_pressure_rmse_timeseries": str(p3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Re-render fig_ts01..03 directly from saved timeseries_bundle.json.",
    )
    args = parser.parse_args(argv)

    proj_dir = Path("data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada")
    pvt_path = Path("dist_kaggle/prod8k_scada/gerg2008_pvt_50x50_33ec2b8c.npz")
    scada_csv = Path("data/scada_transient_317h.csv")
    gru_ckpt = Path("data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-gru-v2-3/runs/checkpoint_best.pt")
    lstm_ckpt = Path("data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-lstm-v2-3/runs/checkpoint_best.pt")
    out_dir = Path("data/projections_prod/eval_runs/scada_371h_online_comparison_pi_lstm_vs_pi_gru")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_p = out_dir / "timeseries_bundle.json"

    if args.replot_only and bundle_p.is_file():
        bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        figs = _render_timeseries_figures(bundle, out_dir / "figures")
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
    m_pde_seg = np.asarray(res_cal["m"][:n_rows], dtype=np.float64)
    p_pde_ends = np.column_stack([res_cal["P"][:n_rows, 0], res_cal["P"][:n_rows, -1]]) / 1.0e5
    p_true_ends = scada_data["P_full"].astype(np.float64)
    lp_pde_t = float(case_cal.kc_multiplier) * compute_linepack_tonnes(
        res_cal["P"][:n_rows],
        case_cal.T_in_sched[:n_rows],
        case_cal.T_out_sched[:n_rows],
        case_cal,
    )

    # Continuous PDE 168h settled RMSE
    pde_cont_sq = []
    for t0 in _eval_origins_list(n_rows=n_rows, stride_h=12):
        if t0 >= 60:
            pde_cont_sq.append(np.mean((p_pde_ends[t0 + 1 : t0 + 169] - p_true_ends[t0 + 1 : t0 + 169]) ** 2))
    pde_cont_rmse = float(np.sqrt(np.mean(pde_cont_sq)))

    models_out: Dict[str, Any] = {}
    for m_label, ckpt_p in (("PI-GRU", gru_ckpt), ("PI-LSTM", lstm_ckpt)):
        model, _ = load_frozen_surrogate(ckpt_p, norm, dsti, pvt, device)
        m_res: Dict[str, Any] = {}
        for m_id in ("M6_iukf", "M6_huber", "uncalibrated_prior", "oracle_pde_theta"):
            print(f"[EXTRACT] {m_label} / {m_id}...", flush=True)
            m_res[m_id] = _run_detailed_model_timeseries(
                model,
                norm,
                pvt,
                device,
                scada_data,
                m_pde_seg,
                lp_pde_t,
                method_id=m_id,
                recal_stride_h=12,
            )
        models_out[m_label] = m_res

    bundle: Dict[str, Any] = {
        "schema_version": "sml-scada-371h-timeseries-v1.0",
        "pde_reference": {
            "alpha_eps": OFFLINE_PDE_THETA_REF[0],
            "k_c": OFFLINE_PDE_THETA_REF[1],
            "eps_drift_kg_s": OFFLINE_PDE_THETA_REF[2],
        },
        "cold_prior": {
            "alpha_eps": THETA_PRIOR_MEAN[0],
            "k_c": THETA_PRIOR_MEAN[1],
            "eps_drift_kg_s": THETA_PRIOR_MEAN[2],
        },
        "pde_continuous_168h_settled_rmse": round(pde_cont_rmse, 4),
        "scada": {
            "t_h": [int(round(x)) for x in scada_data["t_hours"]],
            "q_in_raw": _round_list(raw["Q_in"], 3),
            "q_in_pde_true": _round_list(raw["Q_in"] - eps_ref, 3),
            "q_out": _round_list(raw["Q_out"], 3),
            "lp_pde_t": _round_list(lp_pde_t, 2),
        },
        "models": models_out,
    }

    figs = _render_timeseries_figures(bundle, out_dir / "figures")
    bundle["exported_figures"] = figs
    bundle_p = out_dir / "timeseries_bundle.json"
    bundle_p.write_text(json.dumps(_json_sanitize(bundle), separators=(",", ":")), encoding="utf-8")
    print(f"[SAVED] {bundle_p} ({bundle_p.stat().st_size / 1024:.1f} KiB)")
    for k, v in figs.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pure Plotly visualization factories for Model Benchmarking & Diagnostics.

Zero Streamlit dependency. Every function returns a ``plotly.graph_objects.Figure``
styled with the cohesive Nature / ASME / Tufte white academic publication aesthetic
defined in :mod:`eda_studio.plots`. Visual encodings always pair color with
distinct line dashes, marker symbols, pattern fills, or direct text labels.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .plots import (
    ACADEMIC_AMBER,
    ACADEMIC_AXIS,
    ACADEMIC_CRIMSON,
    ACADEMIC_FONT_FAMILY,
    ACADEMIC_GOLD,
    ACADEMIC_GRID,
    ACADEMIC_INDIGO,
    ACADEMIC_NAVY,
    ACADEMIC_OLIVE,
    ACADEMIC_PLUM,
    ACADEMIC_SLATE,
    ACADEMIC_STEEL,
    ACADEMIC_TEAL,
    ACADEMIC_TEXT,
    BASELINE_STYLES,
    COLOR_PALETTE,
    EVENT_FAMILY_ORDER,
    HUMAN_EVENT_FAMILY_LABELS,
    HUMAN_SPLIT_LABELS,
    REGIME_LABELS,
    SPLIT_ORDER,
    _apply_common_layout,
    _axis_ref,
    _hex_to_rgba,
    _hline_shape,
    _human_group_label,
    _vline_shape,
    human_label,
)


# ==============================================================================
# Canonical Architecture, Calibrator & Metric Style Registries
# ==============================================================================

SCADA_P_NOISE_BAR: float = 0.030

ARCH_STYLE: Dict[str, Dict[str, Any]] = {
    "pi_gru": {
        "color": ACADEMIC_NAVY,
        "dash": "solid",
        "symbol": "circle",
        "label": "PI-GRU",
        "pattern": "",
    },
    "pi_lstm": {
        "color": ACADEMIC_TEAL,
        "dash": "dash",
        "symbol": "square",
        "label": "PI-LSTM",
        "pattern": "/",
    },
    "fno_film": {
        "color": ACADEMIC_AMBER,
        "dash": "dot",
        "symbol": "diamond",
        "label": "FNO-FiLM",
        "pattern": "x",
    },
    "transformer": {
        "color": ACADEMIC_CRIMSON,
        "dash": "dashdot",
        "symbol": "triangle-up",
        "label": "Transformer",
        "pattern": ".",
    },
}

_BASELINE_SYMBOLS: Dict[str, str] = {
    "persistence": "x",
    "causal_steady_weymouth": "cross",
    "damped_linear_extrap": "triangle-down",
}

_METHOD_STYLES: Dict[str, Dict[str, Any]] = {
    "M0": {"color": ACADEMIC_SLATE, "dash": "dot", "symbol": "x", "label": "M0 (L-BFGS)"},
    "M1": {"color": ACADEMIC_INDIGO, "dash": "dashdot", "symbol": "triangle-down", "label": "M1 (L-BFGS Unc.)"},
    "M2": {"color": ACADEMIC_STEEL, "dash": "dash", "symbol": "square", "label": "M2 (LM Batched)"},
    "M3": {"color": ACADEMIC_OLIVE, "dash": "dot", "symbol": "diamond", "label": "M3 (LM Fisher)"},
    "M4": {"color": ACADEMIC_PLUM, "dash": "dashdot", "symbol": "pentagon", "label": "M4 (LM Ext.)"},
    "M5": {"color": ACADEMIC_AMBER, "dash": "dash", "symbol": "triangle-up", "label": "M5 (LM Huber)"},
    "M6": {"color": ACADEMIC_GOLD, "dash": "dot", "symbol": "circle-open", "label": "M6 (UKF)"},
    "M6_huber": {"color": ACADEMIC_TEAL, "dash": "solid", "symbol": "circle", "label": "M6_huber (UKF Huber)"},
    "M6_iukf": {"color": ACADEMIC_NAVY, "dash": "solid", "symbol": "star", "label": "M6_iukf (Iterated UKF)"},
    "M7": {"color": ACADEMIC_CRIMSON, "dash": "longdash", "symbol": "cross", "label": "M7 (Hybrid LM)"},
}

_FALLBACK_COLORS: Tuple[str, ...] = (
    ACADEMIC_INDIGO,
    ACADEMIC_STEEL,
    ACADEMIC_OLIVE,
    ACADEMIC_PLUM,
    ACADEMIC_GOLD,
    *COLOR_PALETTE,
)
_FALLBACK_DASHES: Tuple[str, ...] = ("solid", "dash", "dot", "dashdot", "longdash")
_FALLBACK_SYMBOLS: Tuple[str, ...] = (
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "triangle-down",
    "cross",
    "x",
    "pentagon",
)
_FALLBACK_PATTERNS: Tuple[str, ...] = ("", "/", "\\", "x", ".", "-")

_ABLATION_METRIC_LABELS: Dict[str, str] = {
    "test_overall_rmse_bar": "Test Overall RMSE (bar)",
    "test_steady_rmse_bar": "Test Steady RMSE (bar)",
    "ood_corner_rmse_bar": "OOD Corner RMSE (bar)",
    "test_linepack_rmse_t": "Test Linepack RMSE (t)",
    "eta_alpha": "Roughness Sensitivity η_α",
    "eta_drift": "Drift Sensitivity η_drift",
    "eta_drift_168h": "168 h Drift Sensitivity η_drift",
    "kc_calm_leakage": "k_c Calm-Period Leakage",
    "cusum_far_30d": "CUSUM Clean FAR (/30d)",
    "stuck_temp_tpr": "Stuck-T Fault TPR",
    "warm_p50_ms": "Warm Cal. p50 (ms)",
    "test_cal_alpha_mae": "Test α_ε MAE",
    "test_cal_drift_mae": "Test ε_drift MAE (kg/s)",
}

_METRIC_LABELS: Dict[str, str] = {
    "overall_rmse_bar": "Overall Pressure RMSE (bar)",
    "rmse_bar": "Pressure RMSE (bar)",
    "mae_bar": "Pressure MAE (bar)",
    "p95_bar": "95th-Percentile |Error| (bar)",
    "p99_bar": "99th-Percentile |Error| (bar)",
    "mode_interior_rmse_bar": "38-Mode Interior RMSE (bar)",
    "steady_state_rmse_bar": "Steady-State Pressure RMSE (bar)",
    "mild_transient_rmse_bar": "Mild-Transient Pressure RMSE (bar)",
    "heavy_transient_rmse_bar": "Heavy-Transient Pressure RMSE (bar)",
    "linepack_rmse_t": "Linepack RMSE (t)",
    "linepack_rel_rmse_pct": "Relative Linepack RMSE (%)",
    "mass_continuity_res_kg_s": "Mass Continuity Residual (kg/s)",
    "rmse_cal_bar": "Calibration-Phase RMSE (bar)",
    "rmse_settled_bar": "Settled-Phase RMSE (bar)",
    "alpha_mae": "Roughness Multiplier α_ε MAE (−)",
    "kc_mae": "Capacitance Factor k_c MAE (−)",
    "drift_mae": "Inlet Meter Drift ε_drift MAE (kg/s)",
    "infer_168h_p50_ms": "168 h Forward Inference p50 (ms)",
    "m6_iukf_warm_p50_ms": "M6_iukf Warm Calibration p50 (ms)",
    "warm_p50_ms": "Warm Calibration p50 (ms)",
    "checkpoint_mib": "Checkpoint Size (MiB)",
    "peak_vram_mib": "Peak GPU VRAM (MiB)",
}

_LOSS_COMPONENT_STYLES: Dict[str, Dict[str, str]] = {
    "L_data": {"color": ACADEMIC_NAVY, "dash": "solid", "label": "L_data (Boundary)"},
    "L_modal": {"color": ACADEMIC_TEAL, "dash": "dash", "label": "L_modal (38-Mode Interior)"},
    "L_eos": {"color": ACADEMIC_AMBER, "dash": "dot", "label": "L_eos (GERG-2008 Linepack)"},
    "L_mass": {"color": ACADEMIC_CRIMSON, "dash": "dashdot", "label": "L_mass (Continuity)"},
    "L_grad": {"color": ACADEMIC_INDIGO, "dash": "longdash", "label": "L_grad (Drift Sensitivity)"},
}

_M6_IUKF_RE = re.compile(r"^(.*?)_m6_iukf(?:[_\-].*)?$")


# ==============================================================================
# Shared Internal Style & Data Helpers
# ==============================================================================


def _resolve_model_style(model_name: str, idx: int = 0) -> Dict[str, Any]:
    """Return canonical visual style (color, dash, symbol, label, pattern) for a model."""
    raw = str(model_name)
    low = raw.strip().lower()

    if low in BASELINE_STYLES:
        b = BASELINE_STYLES[low]
        return {
            "color": b["color"],
            "dash": b.get("dash", "dot"),
            "symbol": _BASELINE_SYMBOLS.get(low, "x"),
            "label": b.get("label", raw),
            "pattern": "/",
        }

    m = _M6_IUKF_RE.match(low)
    if m:
        base_name = m.group(1)
        base_style = _resolve_model_style(base_name, idx=idx)
        return {
            "color": base_style["color"],
            "dash": "longdash",
            "symbol": "star",
            "label": f"{base_style['label']} + M6_iukf",
            "pattern": "\\",
        }

    if low in ARCH_STYLE:
        return dict(ARCH_STYLE[low])

    det_idx = idx if idx > 0 else sum(ord(ch) for ch in low)
    return {
        "color": _FALLBACK_COLORS[det_idx % len(_FALLBACK_COLORS)],
        "dash": _FALLBACK_DASHES[det_idx % len(_FALLBACK_DASHES)],
        "symbol": _FALLBACK_SYMBOLS[det_idx % len(_FALLBACK_SYMBOLS)],
        "label": human_label(raw),
        "pattern": _FALLBACK_PATTERNS[det_idx % len(_FALLBACK_PATTERNS)],
    }


def _resolve_method_style(method_id: str, idx: int = 0) -> Dict[str, Any]:
    """Return canonical style for a calibration solver ID (M0..M7)."""
    key = str(method_id).strip()
    if key in _METHOD_STYLES:
        return dict(_METHOD_STYLES[key])
    for k, st in _METHOD_STYLES.items():
        if k.lower() == key.lower():
            return dict(st)
    return {
        "color": _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)],
        "dash": _FALLBACK_DASHES[idx % len(_FALLBACK_DASHES)],
        "symbol": _FALLBACK_SYMBOLS[idx % len(_FALLBACK_SYMBOLS)],
        "label": key,
    }


def _empty_figure(
    message: str,
    height: int = 360,
    *,
    title: Optional[str] = None,
) -> go.Figure:
    """Return a clean white Tufte-framed figure with a centered explanatory message."""
    fig = go.Figure()
    fig.add_annotation(
        text=str(message),
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=ACADEMIC_SLATE, family=ACADEMIC_FONT_FAMILY),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, range=[0.0, 1.0])
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, range=[0.0, 1.0])
    return _apply_common_layout(fig, title=title, height=height, show_legend=False)


def _sf(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        vf = float(val)
        return vf if math.isfinite(vf) else default
    except (TypeError, ValueError):
        return default


def _human_metric_label(metric: str) -> str:
    if metric in _METRIC_LABELS:
        return _METRIC_LABELS[metric]
    if metric in _ABLATION_METRIC_LABELS:
        return _ABLATION_METRIC_LABELS[metric]
    return human_label(metric)


def _human_split(split: str) -> str:
    if split in HUMAN_SPLIT_LABELS:
        return HUMAN_SPLIT_LABELS[split]
    if split == "test_cal_80":
        return "Test Cal-80"
    return _human_group_label(split)


def _ordered_splits(splits: Iterable[str]) -> List[str]:
    uniq = list(dict.fromkeys(str(s) for s in splits))
    ordered = [s for s in SPLIT_ORDER if s in uniq]
    return ordered + [s for s in uniq if s not in ordered]


def _ordered_event_families(fams: Iterable[str]) -> List[str]:
    uniq = list(dict.fromkeys(str(f) for f in fams))
    ordered = [f for f in EVENT_FAMILY_ORDER if f in uniq]
    return ordered + [f for f in uniq if f not in ordered]


def _lookup_window(
    mapping: Optional[Mapping[Any, Mapping[str, Any]]],
    sid: str,
    t0_s: Union[int, float],
) -> Optional[Mapping[str, Any]]:
    """Look up a ``(scenario_id, t0_s)`` record tolerating int/float/str key variants."""
    if not mapping:
        return None
    for candidate in (
        (sid, t0_s),
        (str(sid), int(round(float(t0_s)))),
        (str(sid), float(t0_s)),
        (sid, int(round(float(t0_s)))),
    ):
        rec = mapping.get(candidate)
        if rec is not None:
            return rec
    return None


def _extract_p0_val(rec: Optional[Mapping[str, Any]], x_col: int, p_col: int) -> float:
    if rec is None:
        return float("nan")
    p0 = rec.get("P_0_ends")
    if p0 is not None:
        arr = np.asarray(p0, dtype=np.float64).reshape(-1)
        if p_col < arr.size and np.isfinite(arr[p_col]):
            return float(arr[p_col])
    xh = rec.get("X_hist")
    if xh is not None:
        arr_h = np.asarray(xh, dtype=np.float64)
        if arr_h.ndim == 2 and arr_h.shape[0] >= 1 and x_col < arr_h.shape[1]:
            return float(arr_h[-1, x_col])
    return float("nan")


def _legend_once(seen: Set[str], group: str) -> bool:
    if group in seen:
        return False
    seen.add(group)
    return True


def _add_t0_vline(fig: go.Figure, axis_idx: int) -> None:
    fig.add_shape(
        _vline_shape(
            0.0,
            xref=_axis_ref("x", axis_idx),
            yref=_axis_ref("y", axis_idx, domain=True),
            color=ACADEMIC_AXIS,
            width=1.2,
            dash="dashdot",
        )
    )


def _add_noise_band_traces(
    fig: go.Figure,
    tau: np.ndarray,
    center: np.ndarray,
    *,
    row: int,
    col: int,
    seen_legend: Set[str],
    half_width: float = SCADA_P_NOISE_BAR,
) -> None:
    """Render a symmetric ±0.030 bar SCADA pressure noise band around ``center``."""
    upper = center + half_width
    lower = center - half_width
    show_leg = _legend_once(seen_legend, "scada_noise_band")
    fig.add_trace(
        go.Scatter(
            x=tau,
            y=upper,
            mode="lines",
            line=dict(width=0.0),
            hoverinfo="skip",
            showlegend=False,
            legendgroup="scada_noise_band",
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=tau,
            y=lower,
            mode="lines",
            line=dict(width=0.0),
            fill="tonexty",
            fillcolor=_hex_to_rgba(ACADEMIC_SLATE, 0.14),
            name=f"SCADA ±{half_width:.3f} bar",
            legendgroup="scada_noise_band",
            showlegend=show_leg,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )


def _add_panel_box_annotation(
    fig: go.Figure,
    axis_idx: int,
    text: str,
) -> None:
    if not text:
        return
    fig.add_annotation(
        text=text,
        xref=_axis_ref("x", axis_idx, domain=True),
        yref=_axis_ref("y", axis_idx, domain=True),
        x=0.98,
        y=0.96,
        xanchor="right",
        yanchor="top",
        showarrow=False,
        align="right",
        bgcolor="rgba(255, 255, 255, 0.90)",
        bordercolor=ACADEMIC_GRID,
        borderwidth=1,
        borderpad=4,
        font=dict(size=9.5, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
    )


def _resolve_df_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    lower_map = {str(col).lower(): str(col) for col in df.columns}
    for c in candidates:
        hit = lower_map.get(c.lower())
        if hit is not None:
            return hit
    return None


def _active_stations_spec(stations: str) -> List[Tuple[str, int, int]]:
    st = str(stations or "both").strip().lower()
    if st in ("inlet", "in", "p_in"):
        return [("Inlet", 0, 0)]
    if st in ("outlet", "out", "p_out"):
        return [("Outlet", 3, 1)]
    return [("Inlet", 0, 0), ("Outlet", 3, 1)]


# ==============================================================================
# 1. Multi-Event Time-Series Forecast & Residual Comparison
# ==============================================================================


def _render_pressure_cell(
    fig: go.Figure,
    *,
    row: int,
    col: int,
    axis_idx: int,
    st_name: str,
    x_hist_col: int,
    p_end_col: int,
    scada_rec: Optional[Mapping[str, Any]],
    clean_rec: Optional[Mapping[str, Any]],
    sid: str,
    t0_s: Union[int, float],
    predictions: Mapping[str, Mapping[Any, Mapping[str, Any]]],
    models: Sequence[str],
    x_limits: Tuple[float, float],
    is_residual: bool,
    subtract_dp0: bool,
    show_scada_hist: bool,
    show_clean_hist: bool,
    show_noise_band: bool,
    show_markers: bool,
    show_annotations: bool,
    seen_legend: Set[str],
) -> None:
    """Populate a single pressure or residual panel inside ``plot_multi_event_timeseries``."""
    p0_scada = _extract_p0_val(scada_rec, x_hist_col, p_end_col)
    p0_clean = _extract_p0_val(clean_rec, x_hist_col, p_end_col) if clean_rec is not None else p0_scada
    dp0 = (p0_scada - p0_clean) if (np.isfinite(p0_scada) and np.isfinite(p0_clean)) else 0.0

    ref_rec = clean_rec if (clean_rec is not None and clean_rec.get("P_ends_fut") is not None) else scada_rec
    p_true_fut: Optional[np.ndarray] = None
    if ref_rec is not None and ref_rec.get("P_ends_fut") is not None:
        pf = np.asarray(ref_rec["P_ends_fut"], dtype=np.float64)
        if pf.ndim == 2 and p_end_col < pf.shape[1]:
            p_true_fut = pf[:, p_end_col]

    # History traces (only meaningful on non-residual panels unless clean & scada both exist)
    if not is_residual:
        if show_scada_hist and scada_rec is not None and scada_rec.get("X_hist") is not None:
            xh_s = np.asarray(scada_rec["X_hist"], dtype=np.float64)
            if xh_s.ndim == 2 and x_hist_col < xh_s.shape[1]:
                tau_h = np.arange(-(xh_s.shape[0] - 1), 1, dtype=np.float64)
                fig.add_trace(
                    go.Scatter(
                        x=tau_h,
                        y=xh_s[:, x_hist_col],
                        mode="lines+markers",
                        name="SCADA History",
                        legendgroup="scada_hist",
                        showlegend=_legend_once(seen_legend, "scada_hist"),
                        line=dict(color=ACADEMIC_SLATE, width=1.6, dash="dot"),
                        marker=dict(size=4, color=ACADEMIC_SLATE, symbol="circle-open"),
                        hovertemplate="τ=%{x:.0f} h<br>SCADA: %{y:.3f} bar<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

        if show_clean_hist and clean_rec is not None and clean_rec.get("X_hist") is not None:
            xh_c = np.asarray(clean_rec["X_hist"], dtype=np.float64)
            if xh_c.ndim == 2 and x_hist_col < xh_c.shape[1]:
                tau_h = np.arange(-(xh_c.shape[0] - 1), 1, dtype=np.float64)
                fig.add_trace(
                    go.Scatter(
                        x=tau_h,
                        y=xh_c[:, x_hist_col],
                        mode="lines",
                        name="Clean Truth",
                        legendgroup="clean_truth",
                        showlegend=_legend_once(seen_legend, "clean_truth"),
                        line=dict(color=ACADEMIC_TEXT, width=2.2, dash="solid"),
                        hovertemplate="τ=%{x:.0f} h<br>Clean Truth: %{y:.3f} bar<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

        if p_true_fut is not None:
            tau_f0 = np.arange(0, p_true_fut.size + 1, dtype=np.float64)
            p0_anchor = p0_clean if np.isfinite(p0_clean) else p_true_fut[0]
            y_true0 = np.concatenate([[p0_anchor], p_true_fut])
            if show_noise_band:
                _add_noise_band_traces(
                    fig, tau_f0, y_true0, row=row, col=col, seen_legend=seen_legend
                )
            fig.add_trace(
                go.Scatter(
                    x=tau_f0,
                    y=y_true0,
                    mode="lines",
                    name="Clean Truth",
                    legendgroup="clean_truth",
                    showlegend=_legend_once(seen_legend, "clean_truth"),
                    line=dict(color=ACADEMIC_TEXT, width=2.2, dash="solid"),
                    hovertemplate="τ=%{x:.0f} h<br>Truth: %{y:.3f} bar<extra></extra>",
                ),
                row=row,
                col=col,
            )
    else:
        # Residual mode: 0.0 baseline & optional ±0.030 bar band
        x_band = np.array([max(0.0, x_limits[0]), max(1.0, x_limits[1])], dtype=np.float64)
        if show_noise_band:
            _add_noise_band_traces(
                fig, x_band, np.zeros_like(x_band), row=row, col=col, seen_legend=seen_legend
            )
        fig.add_shape(
            _hline_shape(
                0.0,
                xref=_axis_ref("x", axis_idx, domain=True),
                yref=_axis_ref("y", axis_idx),
                color=ACADEMIC_TEXT,
                width=1.1,
                dash="solid",
            )
        )
        if (not subtract_dp0) and np.isfinite(dp0) and abs(dp0) > 1e-9:
            fig.add_shape(
                _hline_shape(
                    dp0,
                    xref=_axis_ref("x", axis_idx, domain=True),
                    yref=_axis_ref("y", axis_idx),
                    color=ACADEMIC_SLATE,
                    width=1.1,
                    dash="dot",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[0.0],
                    y=[dp0],
                    mode="markers",
                    name="ΔP₀ = P_scada(0) − P_clean(0)",
                    legendgroup="dp0_marker",
                    showlegend=_legend_once(seen_legend, "dp0_marker"),
                    marker=dict(
                        symbol="diamond",
                        size=9,
                        color=ACADEMIC_SLATE,
                        line=dict(width=1.2, color=ACADEMIC_TEXT),
                    ),
                    hovertemplate=f"{st_name} ΔP₀: {dp0:+.4f} bar<extra></extra>",
                ),
                row=row,
                col=col,
            )

    # Model predictions
    rmse_notes: List[str] = []
    marker_step = 6 if (x_limits[1] - x_limits[0]) > 48 else 1
    for m_idx, model_name in enumerate(models):
        pred_map = predictions.get(model_name, {})
        pred_rec = _lookup_window(pred_map, sid, t0_s)
        if pred_rec is None or pred_rec.get("P_ends_pred") is None:
            continue
        p_arr = np.asarray(pred_rec["P_ends_pred"], dtype=np.float64)
        if p_arr.ndim != 2 or p_end_col >= p_arr.shape[1]:
            continue
        p_pred = p_arr[:, p_end_col]
        tau_f0 = np.arange(0, p_pred.size + 1, dtype=np.float64)

        style = _resolve_model_style(model_name, idx=m_idx)
        shift = dp0 if subtract_dp0 else 0.0

        if is_residual:
            if p_true_fut is None:
                continue
            n_cmp = min(p_pred.size, p_true_fut.size)
            res_fut = p_pred[:n_cmp] - p_true_fut[:n_cmp] - shift
            res_0 = (p0_scada - p0_clean - shift) if (np.isfinite(p0_scada) and np.isfinite(p0_clean)) else 0.0
            y_plot = np.concatenate([[res_0], res_fut])
            tau_plot = np.arange(0, n_cmp + 1, dtype=np.float64)
            rmse_val = float(np.sqrt(np.nanmean(res_fut ** 2)))
        else:
            p0_anchor = p0_clean if subtract_dp0 else p0_scada
            if not np.isfinite(p0_anchor):
                p0_anchor = float(p_pred[0] - shift)
            y_plot = np.concatenate([[p0_anchor], p_pred - shift])
            tau_plot = tau_f0
            if p_true_fut is not None:
                n_cmp = min(p_pred.size, p_true_fut.size)
                rmse_val = float(np.sqrt(np.nanmean((p_pred[:n_cmp] - shift - p_true_fut[:n_cmp]) ** 2)))
            else:
                rmse_val = float("nan")

        if np.isfinite(rmse_val):
            rmse_notes.append(f"{style['label']}: {rmse_val:.3f}")

        if show_markers:
            # Show markers every marker_step hours via None-masked marker size or trace mode
            sizes = [6 if (int(t) % marker_step == 0) else 0 for t in tau_plot]
            mode = "lines+markers"
            marker_cfg: Optional[Dict[str, Any]] = dict(
                symbol=style["symbol"],
                size=sizes,
                color=style["color"],
                line=dict(width=0.8, color="#FFFFFF"),
            )
        else:
            mode = "lines"
            marker_cfg = None

        fig.add_trace(
            go.Scatter(
                x=tau_plot,
                y=y_plot,
                mode=mode,
                name=style["label"],
                legendgroup=f"model_{model_name}",
                showlegend=_legend_once(seen_legend, f"model_{model_name}"),
                line=dict(color=style["color"], width=2.0, dash=style["dash"]),
                marker=marker_cfg,
                hovertemplate=(
                    f"<b>{style['label']}</b> ({st_name})<br>"
                    "τ = %{x:.0f} h | "
                    + ("ΔP = %{y:+.4f} bar" if is_residual else "P = %{y:.3f} bar")
                    + "<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

    _add_t0_vline(fig, axis_idx)
    fig.update_xaxes(range=[float(x_limits[0]), float(x_limits[1])], row=row, col=col)

    if show_annotations:
        lines: List[str] = []
        if np.isfinite(dp0):
            lines.append(f"ΔP₀={dp0:+.3f} bar" + (" (sub)" if subtract_dp0 else ""))
        if rmse_notes:
            lines.append("RMSE (bar): " + " | ".join(rmse_notes[:2]))
            if len(rmse_notes) > 2:
                lines.append(" | ".join(rmse_notes[2:4]))
        _add_panel_box_annotation(fig, axis_idx, "<br>".join(lines))


def plot_multi_event_timeseries(
    selected_windows: Sequence[Tuple[str, str, Union[int, float]]],
    scada_truth: Mapping[Any, Mapping[str, Any]],
    clean_truth: Optional[Mapping[Any, Mapping[str, Any]]],
    predictions: Mapping[str, Mapping[Any, Mapping[str, Any]]],
    *,
    models: Sequence[str],
    stations: str = "both",
    view_mode: str = "full_and_zoom",
    tau_range: Tuple[float, float] = (-12.0, 168.0),
    zoom_range: Tuple[float, float] = (-6.0, 24.0),
    subtract_dp0: bool = False,
    show_scada_hist: bool = True,
    show_clean_hist: bool = True,
    show_noise_band: bool = True,
    show_markers: bool = False,
    show_annotations: bool = True,
) -> go.Figure:
    """Plot 1–6 representative event windows across stations, zoom scales, or residuals."""
    windows = list(selected_windows)[:6]
    if not windows:
        return _empty_figure("Select one or more event windows to inspect forecasts.")

    active_stations = _active_stations_spec(stations)
    vmode = str(view_mode or "full_and_zoom").strip().lower()

    col_specs: List[Tuple[str, int, int, Tuple[float, float], bool, str]] = []
    if vmode == "full_and_zoom":
        for st_name, x_col, p_col in active_stations:
            col_specs.append(
                (
                    st_name,
                    x_col,
                    p_col,
                    tau_range,
                    False,
                    f"{st_name} — Full [{tau_range[0]:.0f}, {tau_range[1]:.0f}] h",
                )
            )
            col_specs.append(
                (
                    st_name,
                    x_col,
                    p_col,
                    zoom_range,
                    False,
                    f"{st_name} — Near-t₀ Zoom [{zoom_range[0]:.0f}, {zoom_range[1]:.0f}] h",
                )
            )
    elif vmode == "residuals":
        res_x_max = max(1.0, float(tau_range[1]))
        if tau_range[1] <= zoom_range[1] and zoom_range[1] > 0:
            res_x_max = float(zoom_range[1])
        res_range = (max(0.0, float(tau_range[0])), res_x_max)
        for st_name, x_col, p_col in active_stations:
            col_specs.append(
                (
                    st_name,
                    x_col,
                    p_col,
                    res_range,
                    True,
                    f"{st_name} — Forecast Residual ΔP (bar)",
                )
            )
    else:
        # "single_horizon"
        for st_name, x_col, p_col in active_stations:
            col_specs.append(
                (
                    st_name,
                    x_col,
                    p_col,
                    tau_range,
                    False,
                    f"{st_name} — Forecast [{tau_range[0]:.0f}, {tau_range[1]:.0f}] h",
                )
            )

    n_rows = len(windows)
    n_cols = len(col_specs)
    subtitles = [spec[5] for spec in col_specs] + [""] * max(0, (n_rows - 1) * n_cols)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        shared_xaxes=False,
        vertical_spacing=min(0.11, 0.24 / max(n_rows, 1)),
        horizontal_spacing=0.055 if n_cols > 2 else 0.075,
        subplot_titles=subtitles,
    )

    seen_legend: Set[str] = set()
    for r_idx, (ev_fam, sid, t0_s) in enumerate(windows, start=1):
        scada_rec = _lookup_window(scada_truth, str(sid), t0_s)
        clean_rec = _lookup_window(clean_truth, str(sid), t0_s) if clean_truth else None

        for c_idx, (st_name, x_col, p_col, x_lims, is_res, _) in enumerate(col_specs, start=1):
            axis_idx = (r_idx - 1) * n_cols + c_idx
            _render_pressure_cell(
                fig,
                row=r_idx,
                col=c_idx,
                axis_idx=axis_idx,
                st_name=st_name,
                x_hist_col=x_col,
                p_end_col=p_col,
                scada_rec=scada_rec,
                clean_rec=clean_rec,
                sid=str(sid),
                t0_s=t0_s,
                predictions=predictions,
                models=models,
                x_limits=x_lims,
                is_residual=is_res,
                subtract_dp0=subtract_dp0,
                show_scada_hist=show_scada_hist,
                show_clean_hist=show_clean_hist,
                show_noise_band=show_noise_band,
                show_markers=show_markers,
                show_annotations=show_annotations,
                seen_legend=seen_legend,
            )

        t0_h = float(t0_s) / 3600.0
        fam_lbl = HUMAN_EVENT_FAMILY_LABELS.get(str(ev_fam), human_label(str(ev_fam)))
        unit_lbl = "ΔP (bar)" if vmode == "residuals" else "P (bar abs)"
        fig.update_yaxes(
            title_text=f"<b>{fam_lbl}</b><br>{sid} (t₀={t0_h:.0f}h)<br>{unit_lbl}",
            row=r_idx,
            col=1,
        )

    for c_idx in range(1, n_cols + 1):
        fig.update_xaxes(title_text="Lead Time τ (h)", row=n_rows, col=c_idx)

    mode_title = {
        "full_and_zoom": "Full & Near-t₀ Zoom Pressure Forecasts",
        "single_horizon": "Multi-Event Boundary Pressure Forecasts",
        "residuals": "Multi-Event Forecast Residuals (P_pred − P_true)",
    }.get(vmode, "Multi-Event Forecast Comparison")
    dp0_tag = " [ΔP₀ Subtracted]" if subtract_dp0 else ""
    height = max(380, 240 * n_rows + 110)
    return _apply_common_layout(
        fig,
        title=f"{mode_title}{dp0_tag}",
        height=height,
        has_subplot_titles=True,
        legend_rows=2 if len(models) > 2 else 1,
        margin={"l": 92, "r": 28},
    )


# ==============================================================================
# 2. Single-Window Synchronized Deep-Dive
# ==============================================================================


def plot_single_window_deep_dive(
    key: Tuple[str, Any],
    event_family: str,
    scada_rec: Optional[Mapping[str, Any]],
    clean_rec: Optional[Mapping[str, Any]],
    model_preds: Mapping[str, Mapping[str, Any]],
    *,
    models: Sequence[str],
    tau_range: Tuple[float, float] = (-12.0, 168.0),
    subtract_dp0: bool = False,
    show_flow_controls: bool = True,
    show_noise_band: bool = True,
) -> go.Figure:
    """Plot a synchronized multi-row deep-dive for one forecast window."""
    if scada_rec is None and clean_rec is None:
        return _empty_figure(f"No ground-truth tensor data available for window {key}.")

    ref_rec = clean_rec if (clean_rec is not None and clean_rec.get("P_ends_fut") is not None) else scada_rec
    n_rows = 3 if show_flow_controls else 2
    subtitles = [
        "1A. Inlet Pressure P_in (bar abs)",
        "1B. Outlet Pressure P_out (bar abs)",
        "2A. Inlet Residual ΔP_in (bar)",
        "2B. Outlet Residual ΔP_out (bar)",
    ]
    if show_flow_controls:
        subtitles.extend(
            [
                "3A. Boundary Mass Flows m_in / m_out (kg/s)",
                "3B. Total Pipeline Linepack (t)",
            ]
        )

    row_heights = [0.38, 0.30, 0.32] if show_flow_controls else [0.56, 0.44]
    fig = make_subplots(
        rows=n_rows,
        cols=2,
        shared_xaxes=True,
        vertical_spacing=0.075,
        horizontal_spacing=0.075,
        row_heights=row_heights,
        subplot_titles=subtitles,
    )

    seen_legend: Set[str] = set()
    # Adapt predictions mapping to plot helper shape
    sid, t0_s = str(key[0]), key[1]
    preds_by_model = {m: {(sid, t0_s): rec} for m, rec in model_preds.items() if rec}

    for col_i, (st_name, x_col, p_col) in enumerate((("Inlet", 0, 0), ("Outlet", 3, 1)), start=1):
        # Row 1: Pressure
        _render_pressure_cell(
            fig,
            row=1,
            col=col_i,
            axis_idx=col_i,
            st_name=st_name,
            x_hist_col=x_col,
            p_end_col=p_col,
            scada_rec=scada_rec,
            clean_rec=clean_rec,
            sid=sid,
            t0_s=t0_s,
            predictions=preds_by_model,
            models=models,
            x_limits=tau_range,
            is_residual=False,
            subtract_dp0=subtract_dp0,
            show_scada_hist=True,
            show_clean_hist=True,
            show_noise_band=show_noise_band,
            show_markers=False,
            show_annotations=True,
            seen_legend=seen_legend,
        )
        # Row 2: Residuals
        _render_pressure_cell(
            fig,
            row=2,
            col=col_i,
            axis_idx=2 + col_i,
            st_name=st_name,
            x_hist_col=x_col,
            p_end_col=p_col,
            scada_rec=scada_rec,
            clean_rec=clean_rec,
            sid=sid,
            t0_s=t0_s,
            predictions=preds_by_model,
            models=models,
            x_limits=tau_range,
            is_residual=True,
            subtract_dp0=subtract_dp0,
            show_scada_hist=False,
            show_clean_hist=False,
            show_noise_band=show_noise_band,
            show_markers=False,
            show_annotations=True,
            seen_legend=seen_legend,
        )

    fig.update_yaxes(title_text="P_in (bar abs)", row=1, col=1)
    fig.update_yaxes(title_text="P_out (bar abs)", row=1, col=2)
    fig.update_yaxes(title_text="ΔP_in (bar)", row=2, col=1)
    fig.update_yaxes(title_text="ΔP_out (bar)", row=2, col=2)

    if show_flow_controls:
        hist_src = scada_rec if scada_rec is not None else clean_rec
        u_src = ref_rec if (ref_rec is not None and ref_rec.get("U_fut") is not None) else scada_rec
        xh = np.asarray(hist_src["X_hist"], dtype=np.float64) if (hist_src and hist_src.get("X_hist") is not None) else None
        uf = np.asarray(u_src["U_fut"], dtype=np.float64) if (u_src and u_src.get("U_fut") is not None) else None

        # 3A: Boundary Mass Flows
        for f_label, x_idx, u_idx, f_color, f_dash in (
            ("Inlet Flow m_in", 1, 0, ACADEMIC_NAVY, "solid"),
            ("Outlet Flow m_out", 4, 1, ACADEMIC_TEAL, "dash"),
        ):
            xs: List[np.ndarray] = []
            ys: List[np.ndarray] = []
            if xh is not None and xh.ndim == 2 and x_idx < xh.shape[1]:
                xs.append(np.arange(-(xh.shape[0] - 1), 1, dtype=np.float64))
                ys.append(xh[:, x_idx])
            if uf is not None and uf.ndim == 2 and u_idx < uf.shape[1]:
                xs.append(np.arange(1, uf.shape[0] + 1, dtype=np.float64))
                ys.append(uf[:, u_idx])
            if xs:
                fig.add_trace(
                    go.Scatter(
                        x=np.concatenate(xs),
                        y=np.concatenate(ys),
                        mode="lines",
                        name=f_label,
                        legendgroup=f"flow_{x_idx}",
                        showlegend=_legend_once(seen_legend, f"flow_{x_idx}"),
                        line=dict(color=f_color, width=2.0, dash=f_dash),
                        hovertemplate=f"{f_label}: %{{y:.2f}} kg/s<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
        _add_t0_vline(fig, 5)
        fig.update_yaxes(title_text="Mass Flow (kg/s)", row=3, col=1)

        # 3B: Pipeline Linepack (t)
        lp_true_src = clean_rec if (clean_rec is not None and clean_rec.get("linepack_kg") is not None) else scada_rec
        has_any_lp = False
        if lp_true_src is not None and lp_true_src.get("linepack_kg") is not None:
            lp_true_t = np.asarray(lp_true_src["linepack_kg"], dtype=np.float64).reshape(-1) / 1000.0
            if np.any(np.isfinite(lp_true_t)):
                has_any_lp = True
                fig.add_trace(
                    go.Scatter(
                        x=np.arange(1, lp_true_t.size + 1, dtype=np.float64),
                        y=lp_true_t,
                        mode="lines",
                        name="Clean Truth Linepack",
                        legendgroup="lp_true",
                        showlegend=_legend_once(seen_legend, "lp_true"),
                        line=dict(color=ACADEMIC_TEXT, width=2.2, dash="solid"),
                        hovertemplate="τ=%{x:.0f} h<br>True Linepack: %{y:,.1f} t<extra></extra>",
                    ),
                    row=3,
                    col=2,
                )

        for m_idx, model_name in enumerate(models):
            rec_m = model_preds.get(model_name)
            if not rec_m or rec_m.get("linepack_pred_kg") is None:
                continue
            lp_pred_t = np.asarray(rec_m["linepack_pred_kg"], dtype=np.float64).reshape(-1) / 1000.0
            if not np.any(np.isfinite(lp_pred_t)):
                continue
            has_any_lp = True
            st = _resolve_model_style(model_name, idx=m_idx)
            fig.add_trace(
                go.Scatter(
                    x=np.arange(1, lp_pred_t.size + 1, dtype=np.float64),
                    y=lp_pred_t,
                    mode="lines",
                    name=st["label"],
                    legendgroup=f"model_{model_name}",
                    showlegend=_legend_once(seen_legend, f"model_{model_name}"),
                    line=dict(color=st["color"], width=2.0, dash=st["dash"]),
                    hovertemplate=f"<b>{st['label']}</b><br>τ=%{{x:.0f}} h | %{{y:,.1f}} t<extra></extra>",
                ),
                row=3,
                col=2,
            )
        if not has_any_lp:
            _add_panel_box_annotation(fig, 6, "Linepack series not available")
        _add_t0_vline(fig, 6)
        fig.update_yaxes(title_text="Linepack (t)", row=3, col=2)

    for c_i in (1, 2):
        fig.update_xaxes(range=[float(tau_range[0]), float(tau_range[1])], row=n_rows, col=c_i)
        fig.update_xaxes(title_text="Lead Time τ (h)", row=n_rows, col=c_i)

    t0_h = float(t0_s) / 3600.0
    fam_lbl = HUMAN_EVENT_FAMILY_LABELS.get(str(event_family), human_label(str(event_family)))
    wc = str((ref_rec or {}).get("window_class") or "")
    wc_txt = f" · {human_label(wc)}" if wc else ""
    dp0_txt = " [ΔP₀ Subtracted]" if subtract_dp0 else ""
    return _apply_common_layout(
        fig,
        title=f"Window Deep-Dive — {fam_lbl} · {sid} (t₀ = {t0_h:.0f} h{wc_txt}){dp0_txt}",
        height=820 if show_flow_controls else 600,
        has_subplot_titles=True,
        legend_rows=2,
        extra_layout={"hovermode": "x unified"},
    )


# ==============================================================================
# 3. Near-t0 Whip RMSE Curves
# ==============================================================================


def plot_t0_whip_rmse_curves(
    whip_agg: Mapping[str, Any],
    *,
    models: Sequence[str],
    horizon_h: int = 24,
    noise_mode: str = "both",
    stations: str = "both",
    show_noise_floor: bool = True,
    y_log: bool = False,
) -> go.Figure:
    """Plot horizon-step RMSE(τ) near t₀ comparing Raw SCADA vs. ΔP₀-Subtracted error."""
    by_model = whip_agg.get("by_model", whip_agg) if whip_agg else {}
    if not by_model or not models:
        return _empty_figure("No near-t₀ whip RMSE curves available.")

    active_stations = _active_stations_spec(stations)
    nmode = str(noise_mode or "both").strip().lower()
    h_cap = max(1, int(horizon_h))

    subtitles = [f"{st_name} Pressure RMSE(τ)" for st_name, _, _ in active_stations]
    fig = make_subplots(
        rows=1,
        cols=len(active_stations),
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=subtitles,
    )

    seen_legend: Set[str] = set()
    any_trace = False
    for m_idx, model_name in enumerate(models):
        rec = by_model.get(model_name)
        if not rec:
            continue
        style = _resolve_model_style(model_name, idx=m_idx)

        for col_i, (st_name, _, _) in enumerate(active_stations, start=1):
            st_key = "in" if st_name == "Inlet" else "out"
            raw_arr = rec.get(f"rmse_{st_key}_raw")
            dep_arr = rec.get(f"rmse_{st_key}_dep0")

            modes_to_plot: List[Tuple[str, Any, str, str, float]] = []
            if nmode in ("both", "raw") and raw_arr is not None:
                modes_to_plot.append(("Raw", raw_arr, style["dash"], "raw", 2.2))
            if nmode in ("both", "dep0") and dep_arr is not None:
                dep_dash = "dot" if style["dash"] != "dot" else "dash"
                modes_to_plot.append(("ΔP₀-Subtracted", dep_arr, dep_dash, "dep0", 1.8))

            for tag, arr_raw, dash, tag_key, width in modes_to_plot:
                arr = np.asarray(arr_raw, dtype=np.float64).reshape(-1)
                if arr.size == 0:
                    continue
                tau_full = rec.get("tau_h") or whip_agg.get("tau_h")
                if tau_full is not None and len(tau_full) == arr.size:
                    tau = np.asarray(tau_full, dtype=np.float64)
                else:
                    tau = np.arange(1, arr.size + 1, dtype=np.float64)
                mask = tau <= float(h_cap)
                if not np.any(mask):
                    continue
                any_trace = True
                leg_grp = f"{model_name}_{tag_key}"
                disp = f"{style['label']} ({tag})" if nmode == "both" else style["label"]
                fig.add_trace(
                    go.Scatter(
                        x=tau[mask],
                        y=arr[mask],
                        mode="lines+markers",
                        name=disp,
                        legendgroup=leg_grp,
                        showlegend=_legend_once(seen_legend, leg_grp),
                        line=dict(color=style["color"], width=width, dash=dash),
                        marker=dict(
                            symbol=style["symbol"] if tag_key == "raw" else "circle-open",
                            size=6 if tag_key == "raw" else 5,
                            color=style["color"],
                        ),
                        hovertemplate=(
                            f"<b>{disp}</b> ({st_name})<br>"
                            "τ = %{x:.0f} h | RMSE = %{y:.4f} bar<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=col_i,
                )

    if not any_trace:
        return _empty_figure("No near-t₀ whip RMSE curves matched the selected models/mode.")

    if show_noise_floor:
        for col_i in range(1, len(active_stations) + 1):
            fig.add_shape(
                _hline_shape(
                    SCADA_P_NOISE_BAR,
                    xref=_axis_ref("x", col_i, domain=True),
                    yref=_axis_ref("y", col_i),
                    color=ACADEMIC_SLATE,
                    width=1.4,
                    dash="dash",
                )
            )
            fig.add_annotation(
                text=f"SCADA σ_P = {SCADA_P_NOISE_BAR:.3f} bar",
                xref=_axis_ref("x", col_i, domain=True),
                yref=_axis_ref("y", col_i),
                x=0.98,
                y=SCADA_P_NOISE_BAR,
                xanchor="right",
                yanchor="bottom",
                showarrow=False,
                font=dict(size=10, color=ACADEMIC_SLATE, family=ACADEMIC_FONT_FAMILY),
                bgcolor="rgba(255, 255, 255, 0.85)",
            )

    for col_i in range(1, len(active_stations) + 1):
        fig.update_xaxes(title_text=f"Forecast Lead Time τ (1..{h_cap} h)", row=1, col=col_i)
        if y_log:
            fig.update_yaxes(type="log", row=1, col=col_i)
    fig.update_yaxes(title_text="Pressure RMSE (bar)", row=1, col=1)

    return _apply_common_layout(
        fig,
        title=f"Near-t₀ Whip Diagnostics — Horizon RMSE(τ) up to {h_cap} h",
        height=490,
        has_subplot_titles=True,
        legend_rows=2 if (nmode == "both" and len(models) > 2) else 1,
    )


# ==============================================================================
# 4. Event-Family × Horizon Error Matrix
# ==============================================================================


def _resolve_event_horizon_col(df: pd.DataFrame, horizon_col: str, st_suffix: str) -> Optional[str]:
    h = str(horizon_col or "h1").strip().lower()
    if h == "h1_dep0":
        cands = [f"h1_{st_suffix}_dep0", f"h1_dep0_{st_suffix}", "h1_dep0"]
    else:
        cands = [f"{h}_{st_suffix}", h]
    return _resolve_df_col(df, cands)


def plot_event_family_horizon_matrix(
    by_event_df: Optional[pd.DataFrame],
    *,
    models: Sequence[str],
    horizon_col: str = "h1",
    station: str = "both",
    chart_mode: str = "grouped_bar",
) -> go.Figure:
    """Plot per-event-family horizon RMSE as grouped bars or an annotated heatmap."""
    if by_event_df is None or by_event_df.empty or not models:
        return _empty_figure("No per-event-family horizon error data available.")

    model_col = _resolve_df_col(by_event_df, ("model_name", "model", "arch"))
    fam_col = _resolve_df_col(by_event_df, ("event_family", "family"))
    if model_col is None or fam_col is None:
        return _empty_figure("Event-family table is missing required model/event_family columns.")

    sub = by_event_df[by_event_df[model_col].astype(str).isin([str(m) for m in models])].copy()
    if sub.empty:
        return _empty_figure("No rows match the selected models in the event-family matrix.")

    active_stations = _active_stations_spec(station)
    resolved_cols: List[Tuple[str, str]] = []
    for st_name, _, _ in active_stations:
        st_sfx = "in" if st_name == "Inlet" else "out"
        col_name = _resolve_event_horizon_col(sub, horizon_col, st_sfx)
        if col_name is not None:
            resolved_cols.append((st_name, col_name))

    if not resolved_cols:
        return _empty_figure(
            f"Columns for '{horizon_col}' are unavailable (ΔP₀-subtracted metrics require clean truth)."
        )

    ordered_fams = _ordered_event_families(sub[fam_col].astype(str).tolist())
    disp_fams = [HUMAN_EVENT_FAMILY_LABELS.get(f, human_label(f)) for f in ordered_fams]
    cmode = str(chart_mode or "grouped_bar").strip().lower()
    h_lbl = {"h1": "1 h", "h6": "6 h", "h24": "24 h", "full": "Full 168 h", "h1_dep0": "1 h (ΔP₀-Sub)"}.get(
        str(horizon_col).lower(), str(horizon_col)
    )

    if cmode == "heatmap":
        n_cols = len(resolved_cols)
        fig = make_subplots(
            rows=1,
            cols=n_cols,
            shared_yaxes=True,
            horizontal_spacing=0.08,
            subplot_titles=[f"{st} — {h_lbl} RMSE (bar)" for st, _ in resolved_cols],
        )
        m_labels = [_resolve_model_style(m, idx=i)["label"] for i, m in enumerate(models)]
        all_vals: List[float] = []
        z_mats: List[np.ndarray] = []
        for _, cname in resolved_cols:
            mat = np.full((len(ordered_fams), len(models)), np.nan, dtype=np.float64)
            for fi, fam in enumerate(ordered_fams):
                for mi, mod in enumerate(models):
                    hit = sub[(sub[fam_col].astype(str) == fam) & (sub[model_col].astype(str) == str(mod))]
                    if not hit.empty:
                        val = _sf(hit.iloc[0][cname])
                        mat[fi, mi] = val
                        if np.isfinite(val):
                            all_vals.append(val)
            z_mats.append(mat)

        zmin = float(min(all_vals)) if all_vals else 0.0
        zmax = float(max(all_vals)) if all_vals else 1.0
        colorscale = [[0.0, "#F8FAFC"], [0.35, "#BAE6FD"], [0.7, "#0369A1"], [1.0, "#1B365D"]]

        for c_i, ((st_name, _), z_mat) in enumerate(zip(resolved_cols, z_mats), start=1):
            text_mat = [
                [f"{v:.3f}" if np.isfinite(v) else "—" for v in row_vals]
                for row_vals in z_mat
            ]
            fig.add_trace(
                go.Heatmap(
                    z=z_mat,
                    x=m_labels,
                    y=disp_fams,
                    text=text_mat,
                    texttemplate="%{text}",
                    textfont=dict(size=11, family=ACADEMIC_FONT_FAMILY),
                    colorscale=colorscale,
                    zmin=zmin,
                    zmax=zmax,
                    showscale=(c_i == n_cols),
                    colorbar=dict(title="RMSE (bar)") if c_i == n_cols else None,
                    hovertemplate=(
                        f"<b>{st_name}</b><br>"
                        "Event: %{y}<br>Model: %{x}<br>RMSE: %{z:.4f} bar<extra></extra>"
                    ),
                ),
                row=1,
                col=c_i,
            )
            fig.update_yaxes(autorange="reversed", row=1, col=c_i)
        return _apply_common_layout(
            fig,
            title=f"Event-Family × Model Pressure RMSE Heatmap ({h_lbl})",
            height=max(420, 48 * len(ordered_fams) + 150),
            show_legend=False,
            has_subplot_titles=True,
            margin={"l": 180},
        )

    # Grouped bar mode
    n_cols = len(resolved_cols)
    fig = make_subplots(
        rows=1,
        cols=n_cols,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=[f"{st_name} — {h_lbl}" for st_name, _ in resolved_cols],
    )
    seen_legend: Set[str] = set()
    for c_i, (st_name, cname) in enumerate(resolved_cols, start=1):
        for m_idx, mod in enumerate(models):
            st = _resolve_model_style(mod, idx=m_idx)
            y_vals: List[float] = []
            for fam in ordered_fams:
                hit = sub[(sub[fam_col].astype(str) == fam) & (sub[model_col].astype(str) == str(mod))]
                y_vals.append(_sf(hit.iloc[0][cname]) if not hit.empty else float("nan"))
            fig.add_trace(
                go.Bar(
                    x=disp_fams,
                    y=y_vals,
                    name=st["label"],
                    legendgroup=f"model_{mod}",
                    showlegend=_legend_once(seen_legend, f"model_{mod}"),
                    marker=dict(
                        color=st["color"],
                        pattern=dict(shape=st.get("pattern", ""), solidity=0.25),
                        line=dict(color="#FFFFFF", width=0.6),
                    ),
                    hovertemplate=(
                        f"<b>{st['label']}</b> ({st_name})<br>"
                        "%{x}<br>RMSE: %{y:.4f} bar<extra></extra>"
                    ),
                ),
                row=1,
                col=c_i,
            )
        fig.update_xaxes(tickangle=-25, row=1, col=c_i)

    fig.update_yaxes(title_text=f"Pressure RMSE — {h_lbl} (bar)", row=1, col=1)
    return _apply_common_layout(
        fig,
        title=f"Event-Family Horizon Pressure RMSE ({h_lbl})",
        height=500,
        has_subplot_titles=True,
        extra_layout={"barmode": "group"},
    )


# ==============================================================================
# 5. Five-Split & Regime Generalization Comparison
# ==============================================================================


def _lookup_split_metric(
    leaderboard_df: Optional[pd.DataFrame],
    scorecard: Optional[Mapping[str, Any]],
    arch: str,
    split: str,
    metric: str,
    regime: str = "overall",
) -> float:
    # 1. Check scorecard["architectures"][arch]["five_split"][split][regime]
    if scorecard:
        arch_d = (scorecard.get("architectures") or {}).get(arch) or {}
        fs_sp = (arch_d.get("five_split") or {}).get(split) or {}
        reg_d = fs_sp.get(regime) or {}
        if reg_d:
            if metric in reg_d:
                return _sf(reg_d.get(metric))
            if metric in ("overall_rmse_bar", f"{regime}_rmse_bar"):
                return _sf(reg_d.get("rmse_bar"))
            if metric == "linepack_rel_rmse_pct" and "linepack_rel_rmse" in reg_d:
                v = _sf(reg_d.get("linepack_rel_rmse"))
                return v * 100.0 if np.isfinite(v) else float("nan")

    # 2. Check leaderboard_df (forward_oracle rows)
    if leaderboard_df is not None and not leaderboard_df.empty:
        sub = leaderboard_df[
            (leaderboard_df["arch"].astype(str) == str(arch))
            & (leaderboard_df["split"].astype(str) == str(split))
        ]
        if "method_id" in sub.columns:
            fwd = sub[sub["method_id"].astype(str) == "forward_oracle"]
            if not fwd.empty:
                sub = fwd
        if not sub.empty:
            row = sub.iloc[0]
            if regime != "overall" and metric in ("overall_rmse_bar", "rmse_bar"):
                reg_col = f"{regime}_rmse_bar"
                if reg_col in row.index:
                    return _sf(row.get(reg_col))
            if metric in row.index:
                return _sf(row.get(metric))
    return float("nan")


def _lookup_baseline_metric(
    scorecard: Optional[Mapping[str, Any]],
    baseline_name: str,
    split: str,
    metric: str,
    regime: str = "overall",
) -> float:
    if not scorecard:
        return float("nan")
    sp_d = (scorecard.get("baselines") or {}).get(split) or {}
    b_map = sp_d.get("baselines") or {}
    b_d = b_map.get(baseline_name) or {}
    reg_d = b_d.get(regime) or {}
    if not reg_d:
        return float("nan")
    if metric in reg_d:
        return _sf(reg_d.get(metric))
    if metric in ("overall_rmse_bar", "rmse_bar", f"{regime}_rmse_bar"):
        return _sf(reg_d.get("rmse_bar"))
    return float("nan")


def plot_five_split_comparison(
    leaderboard_df: Optional[pd.DataFrame],
    scorecard: Optional[Mapping[str, Any]],
    *,
    archs: Sequence[str],
    splits: Sequence[str],
    metric: str = "overall_rmse_bar",
    regime: str = "overall",
    chart_mode: str = "grouped_bar",
    include_baselines: bool = True,
    y_log: bool = False,
) -> go.Figure:
    """Compare architectures (and optional causal baselines) across splits or regimes."""
    if not archs or not splits or ((leaderboard_df is None or leaderboard_df.empty) and not scorecard):
        return _empty_figure("No multi-split benchmark data available.")

    ordered_sp = _ordered_splits(splits)
    disp_sp = [_human_split(s) for s in ordered_sp]
    cmode = str(chart_mode or "grouped_bar").strip().lower()
    metric_lbl = _human_metric_label(metric)
    reg_lbl = REGIME_LABELS.get(regime, human_label(regime))

    # Discover available baselines across selected splits
    baseline_keys: List[str] = []
    if include_baselines and scorecard:
        for bname in ("causal_steady_weymouth", "persistence", "damped_linear_extrap"):
            if any(np.isfinite(_lookup_baseline_metric(scorecard, bname, sp, metric, regime)) for sp in ordered_sp):
                baseline_keys.append(bname)

    if cmode == "regime_breakdown":
        active_sp = ordered_sp[0]
        regimes = ("steady_state", "mild_transient", "heavy_transient")
        reg_labels = [REGIME_LABELS.get(r, human_label(r)) for r in regimes]
        fig = go.Figure()
        any_val = False

        for idx, arch in enumerate(archs):
            st = _resolve_model_style(arch, idx=idx)
            vals = [_lookup_split_metric(leaderboard_df, scorecard, arch, active_sp, metric, r) for r in regimes]
            if any(np.isfinite(v) for v in vals):
                any_val = True
            fig.add_trace(
                go.Bar(
                    x=reg_labels,
                    y=vals,
                    name=st["label"],
                    marker=dict(
                        color=st["color"],
                        pattern=dict(shape=st.get("pattern", ""), solidity=0.25),
                        line=dict(color="#FFFFFF", width=0.6),
                    ),
                    hovertemplate=f"<b>{st['label']}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
                )
            )
        for b_idx, bname in enumerate(baseline_keys):
            bst = _resolve_model_style(bname, idx=b_idx)
            vals = [_lookup_baseline_metric(scorecard, bname, active_sp, metric, r) for r in regimes]
            if any(np.isfinite(v) for v in vals):
                any_val = True
                fig.add_trace(
                    go.Bar(
                        x=reg_labels,
                        y=vals,
                        name=bst["label"],
                        marker=dict(
                            color=bst["color"],
                            opacity=0.65,
                            pattern=dict(shape="/", solidity=0.35),
                            line=dict(color="#FFFFFF", width=0.6),
                        ),
                        hovertemplate=f"<b>{bst['label']}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
                    )
                )
        if not any_val:
            return _empty_figure(f"No regime breakdown metrics available for {_human_split(active_sp)}.")
        if y_log:
            fig.update_yaxes(type="log")
        fig.update_xaxes(title_text="Dynamic Window Regime")
        fig.update_yaxes(title_text=metric_lbl)
        return _apply_common_layout(
            fig,
            title=f"Regime Breakdown ({_human_split(active_sp)}) — {metric_lbl}",
            height=480,
            extra_layout={"barmode": "group"},
        )

    if cmode == "radar":
        fig = go.Figure()
        # Collect full architecture pool so relative skill (Best / Model) stays invariant to subset selection
        pool_archs: List[str] = []
        if scorecard and isinstance(scorecard.get("architectures"), Mapping):
            pool_archs.extend(str(a) for a in scorecard["architectures"].keys())
        if leaderboard_df is not None and not leaderboard_df.empty and "arch" in leaderboard_df.columns:
            pool_archs.extend(str(a) for a in leaderboard_df["arch"].dropna().unique().tolist())
        pool_archs.extend(str(a) for a in archs)
        pool_archs = list(dict.fromkeys(pool_archs))

        best_vals: List[float] = []
        wey_vals: List[float] = []
        fallback_refs: List[float] = []
        for sp in ordered_sp:
            p_vals = [_lookup_split_metric(leaderboard_df, scorecard, a, sp, metric, regime) for a in pool_archs]
            pos_vals = [float(v) for v in p_vals if np.isfinite(v) and v > 0.0]
            best_vals.append(min(pos_vals) if pos_vals else float("nan"))

            w_val = _lookup_baseline_metric(scorecard, "causal_steady_weymouth", sp, metric, regime)
            wey_vals.append(float(w_val) if (np.isfinite(w_val) and w_val > 0.0) else float("nan"))
            if np.isfinite(w_val) and w_val > 0.0:
                fallback_refs.append(float(w_val))
            else:
                fallback_refs.append(1.25 * max(pos_vals) if pos_vals else 1.0)

        use_relative_best = len(pool_archs) >= 2 and any(np.isfinite(b) and b > 0.0 for b in best_vals)
        theta_closed = disp_sp + [disp_sp[0]]
        any_val = False
        all_scores: List[float] = []

        for idx, arch in enumerate(archs):
            st = _resolve_model_style(arch, idx=idx)
            raw_vals = [_lookup_split_metric(leaderboard_df, scorecard, arch, sp, metric, regime) for sp in ordered_sp]
            if any(np.isfinite(v) for v in raw_vals):
                any_val = True

            if use_relative_best:
                scores = [
                    min(1.0, b / max(float(v), 1e-12)) if (np.isfinite(v) and np.isfinite(b) and b > 0.0) else 0.0
                    for v, b in zip(raw_vals, best_vals)
                ]
                skill_lbl = "Relative Skill (Best/Model)"
            else:
                scores = [
                    max(0.0, 1.0 - (float(v) / r)) if (np.isfinite(v) and r > 0.0) else 0.0
                    for v, r in zip(raw_vals, fallback_refs)
                ]
                skill_lbl = "Skill vs Ref"

            all_scores.extend(scores)
            pct_vs_wey = [
                (1.0 - (float(v) / w)) * 100.0 if (np.isfinite(v) and np.isfinite(w) and w > 0.0) else float("nan")
                for v, w in zip(raw_vals, wey_vals)
            ]
            has_wey = any(np.isfinite(p) for p in pct_vs_wey)
            cd_rows = list(zip(raw_vals + [raw_vals[0]], pct_vs_wey + [pct_vs_wey[0]]))
            hover = (
                f"<b>{st['label']}</b><br>%{{theta}}<br>"
                f"{skill_lbl}: %{{r:.3f}}<br>{metric_lbl}: %{{customdata[0]:.4f}}"
                + ("<br>vs Weymouth: %{customdata[1]:.1f}%" if has_wey else "")
                + "<extra></extra>"
            )
            fig.add_trace(
                go.Scatterpolar(
                    r=scores + [scores[0]],
                    theta=theta_closed,
                    fill="toself",
                    fillcolor=_hex_to_rgba(st["color"], 0.08),
                    mode="lines+markers",
                    name=st["label"],
                    line=dict(color=st["color"], width=2.2, dash=st["dash"]),
                    marker=dict(symbol=st["symbol"], size=7, color=st["color"]),
                    customdata=cd_rows,
                    hovertemplate=hover,
                )
            )
        if not any_val:
            return _empty_figure("No valid multi-split metrics available for radar view.")

        if use_relative_best:
            radar_title = f"Relative Skill Radar ({reg_lbl}) — Best / Model ({metric_lbl}, 1.0 = Best)"
            r_min, r_max = 0.0, 1.06
            tick_vals = [0.25, 0.50, 0.75, 1.00]
        else:
            min_s = min((s for s in all_scores if np.isfinite(s)), default=0.0)
            r_min = max(0.0, round(min_s - 0.05, 2))
            r_max = 1.02
            radar_title = f"Multi-Split Generalization Skill Radar ({reg_lbl}) — 1 − Err / Ref"
            tick_vals = None

        radial_cfg: Dict[str, Any] = dict(visible=True, range=[r_min, r_max], gridcolor=ACADEMIC_GRID, tickfont=dict(size=10))
        if tick_vals is not None:
            radial_cfg["tickvals"] = tick_vals
            radial_cfg["ticktext"] = [f"{t:.2f}" for t in tick_vals]

        return _apply_common_layout(
            fig,
            title=radar_title,
            height=520,
            extra_layout={
                "polar": dict(
                    bgcolor="#FFFFFF",
                    radialaxis=radial_cfg,
                    angularaxis=dict(gridcolor=ACADEMIC_GRID, tickfont=dict(size=11)),
                )
            },
        )

    # Default: "grouped_bar"
    fig = go.Figure()
    any_val = False
    for idx, arch in enumerate(archs):
        st = _resolve_model_style(arch, idx=idx)
        vals = [_lookup_split_metric(leaderboard_df, scorecard, arch, sp, metric, regime) for sp in ordered_sp]
        if any(np.isfinite(v) for v in vals):
            any_val = True
        fig.add_trace(
            go.Bar(
                x=disp_sp,
                y=vals,
                name=st["label"],
                marker=dict(
                    color=st["color"],
                    pattern=dict(shape=st.get("pattern", ""), solidity=0.25),
                    line=dict(color="#FFFFFF", width=0.6),
                ),
                hovertemplate=f"<b>{st['label']}</b> ({reg_lbl})<br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )

    for b_idx, bname in enumerate(baseline_keys):
        bst = _resolve_model_style(bname, idx=b_idx)
        vals = [_lookup_baseline_metric(scorecard, bname, sp, metric, regime) for sp in ordered_sp]
        if any(np.isfinite(v) for v in vals):
            any_val = True
            fig.add_trace(
                go.Bar(
                    x=disp_sp,
                    y=vals,
                    name=bst["label"],
                    marker=dict(
                        color=bst["color"],
                        opacity=0.65,
                        pattern=dict(shape="/", solidity=0.35),
                        line=dict(color="#FFFFFF", width=0.6),
                    ),
                    hovertemplate=f"<b>{bst['label']}</b> ({reg_lbl})<br>%{{x}}: %{{y:.4f}}<extra></extra>",
                )
            )

    if not any_val:
        return _empty_figure("No matching split metrics found for the selected architectures.")

    if y_log:
        fig.update_yaxes(type="log")
    fig.update_xaxes(title_text="Evaluation Split")
    fig.update_yaxes(title_text=metric_lbl)
    return _apply_common_layout(
        fig,
        title=f"Five-Split Generalization ({reg_lbl}) — {metric_lbl}",
        height=500,
        extra_layout={"barmode": "group"},
    )


# ==============================================================================
# 6. Training Convergence & Loss-Component Diagnostics
# ==============================================================================


def _prepare_history_df(
    hist: Mapping[str, Any],
    epoch_range: Optional[Tuple[int, int]],
) -> pd.DataFrame:
    df = hist.get("epochs_df")
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if epoch_range is not None and "epoch" in out.columns:
        e_lo, e_hi = int(epoch_range[0]), int(epoch_range[1])
        out = out[(out["epoch"] >= e_lo) & (out["epoch"] <= e_hi)]
    return out


def _resolve_x_series(df: pd.DataFrame, x_axis: str) -> Tuple[np.ndarray, str]:
    xa = str(x_axis or "epoch").strip().lower()
    if xa != "epoch":
        col = _resolve_df_col(df, ("cum_wall_min", "wall_time_min", "wall_time_s", "wall_s", "ep_wall_s"))
        if col is not None:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if col == "ep_wall_s":
                arr = np.nancumsum(np.nan_to_num(arr, nan=0.0)) / 60.0
                return arr, "Cumulative Wall Time (min)"
            lbl = "Cumulative Wall Time (min)" if "min" in col else "Wall Time (s)"
            return arr, lbl
    ep_col = _resolve_df_col(df, ("epoch",))
    if ep_col is not None:
        return pd.to_numeric(df[ep_col], errors="coerce").to_numpy(dtype=np.float64), "Epoch"
    return np.arange(1, len(df) + 1, dtype=np.float64), "Epoch"


def plot_training_convergence(
    histories: Mapping[str, Mapping[str, Any]],
    *,
    run_ids: Sequence[str],
    metric: str = "j_hpo",
    x_axis: str = "epoch",
    epoch_range: Optional[Tuple[int, int]] = None,
    y_log: bool = False,
    show_best_marker: bool = True,
) -> go.Figure:
    """Plot Stage-B training convergence curves, regime RMSEs, LR, or physics loss shares."""
    valid_runs: List[Tuple[str, Mapping[str, Any], pd.DataFrame]] = []
    for rid in run_ids:
        h = histories.get(rid)
        if not h:
            continue
        df = _prepare_history_df(h, epoch_range)
        if not df.empty:
            valid_runs.append((str(rid), h, df))

    if not valid_runs:
        return _empty_figure("No training epoch history available for the selected runs.")

    m_key = str(metric or "j_hpo").strip().lower()

    if m_key == "val_regimes":
        regimes = (
            ("Steady State", ("val_steady_rmse_bar", "val_steady_state_rmse_bar", "steady_state_rmse_bar")),
            ("Mild Transient", ("val_mild_rmse_bar", "val_mild_transient_rmse_bar", "mild_transient_rmse_bar")),
            ("Heavy Transient", ("val_heavy_rmse_bar", "val_heavy_transient_rmse_bar", "heavy_transient_rmse_bar")),
        )
        fig = make_subplots(
            rows=1,
            cols=3,
            shared_yaxes=True,
            horizontal_spacing=0.055,
            subplot_titles=[r[0] for r in regimes],
        )
        seen_legend: Set[str] = set()
        any_trace = False
        for r_idx, (rid, h, df) in enumerate(valid_runs):
            arch = str(h.get("arch") or rid)
            st = _resolve_model_style(arch, idx=r_idx)
            disp_name = st["label"] if len(valid_runs) <= 4 else f"{st['label']} ({rid[:18]})"
            x_vals, x_lbl = _resolve_x_series(df, x_axis)
            best_ep = int(h.get("best_epoch") or 0)
            for c_i, (reg_lbl, cands) in enumerate(regimes, start=1):
                y_col = _resolve_df_col(df, cands)
                if y_col is None:
                    continue
                y_vals = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
                any_trace = True
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="lines",
                        name=disp_name,
                        legendgroup=rid,
                        showlegend=_legend_once(seen_legend, rid),
                        line=dict(color=st["color"], width=2.0, dash=st["dash"]),
                        hovertemplate=f"<b>{disp_name}</b> ({reg_lbl})<br>{x_lbl}=%{{x:.1f}} | RMSE=%{{y:.4f}} bar<extra></extra>",
                    ),
                    row=1,
                    col=c_i,
                )
                if show_best_marker and best_ep > 0 and "epoch" in df.columns:
                    b_hit = df[df["epoch"] == best_ep]
                    if not b_hit.empty:
                        bx, _ = _resolve_x_series(b_hit, x_axis)
                        by = _sf(b_hit.iloc[0][y_col])
                        if np.isfinite(by):
                            fig.add_trace(
                                go.Scatter(
                                    x=[float(bx[0])],
                                    y=[by],
                                    mode="markers",
                                    name=f"{disp_name} Best (ep {best_ep})",
                                    legendgroup=f"{rid}_best",
                                    showlegend=False,
                                    marker=dict(
                                        symbol="star",
                                        size=11,
                                        color=st["color"],
                                        line=dict(width=1.2, color="#FFFFFF"),
                                    ),
                                    hovertemplate=f"<b>Best Epoch {best_ep}</b><br>RMSE: {by:.4f} bar<extra></extra>",
                                ),
                                row=1,
                                col=c_i,
                            )
            for c_i in (1, 2, 3):
                fig.update_xaxes(title_text=x_lbl, row=1, col=c_i)
                if y_log:
                    fig.update_yaxes(type="log", row=1, col=c_i)
        if not any_trace:
            return _empty_figure("Validation regime columns are unavailable in the selected histories.")
        fig.update_yaxes(title_text="Validation Pressure RMSE (bar)", row=1, col=1)
        return _apply_common_layout(
            fig,
            title="Stage-B Validation Convergence by Dynamic Regime",
            height=480,
            has_subplot_titles=True,
        )

    if m_key == "loss_components":
        comps = ("L_data", "L_modal", "L_eos", "L_mass", "L_grad")
        if len(valid_runs) == 1:
            rid, h, df = valid_runs[0]
            x_vals, x_lbl = _resolve_x_series(df, x_axis)
            fig = go.Figure()
            any_trace = False
            for cname in comps:
                y_col = _resolve_df_col(df, (cname, f"train_{cname}"))
                if y_col is None:
                    continue
                y_vals = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
                if not np.any(np.isfinite(y_vals)):
                    continue
                any_trace = True
                cst = _LOSS_COMPONENT_STYLES[cname]
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="lines",
                        name=cst["label"],
                        line=dict(color=cst["color"], width=2.0, dash=cst["dash"]),
                        hovertemplate=f"<b>{cst['label']}</b><br>{x_lbl}=%{{x:.1f}} | Loss=%{{y:.4e}}<extra></extra>",
                    )
                )
            if not any_trace:
                return _empty_figure("Physics loss components are unavailable in this training history.")
            if y_log:
                fig.update_yaxes(type="log")
            fig.update_xaxes(title_text=x_lbl)
            fig.update_yaxes(title_text="Training Loss Component")
            arch_lbl = _resolve_model_style(str(h.get("arch") or rid))["label"]
            return _apply_common_layout(
                fig,
                title=f"Stage-B Physics Loss Decomposition — {arch_lbl}",
                height=490,
            )

        # Multiple runs -> 2x3 grid (one panel per loss component)
        fig = make_subplots(
            rows=2,
            cols=3,
            shared_xaxes=False,
            vertical_spacing=0.14,
            horizontal_spacing=0.07,
            subplot_titles=[_LOSS_COMPONENT_STYLES[c]["label"] for c in comps] + [""],
        )
        seen_legend: Set[str] = set()
        any_trace = False
        for c_idx, cname in enumerate(comps):
            row_i = 1 + (c_idx // 3)
            col_i = 1 + (c_idx % 3)
            for r_idx, (rid, h, df) in enumerate(valid_runs):
                y_col = _resolve_df_col(df, (cname, f"train_{cname}"))
                if y_col is None:
                    continue
                x_vals, x_lbl = _resolve_x_series(df, x_axis)
                y_vals = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
                if not np.any(np.isfinite(y_vals)):
                    continue
                any_trace = True
                st = _resolve_model_style(str(h.get("arch") or rid), idx=r_idx)
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="lines",
                        name=st["label"],
                        legendgroup=rid,
                        showlegend=_legend_once(seen_legend, rid),
                        line=dict(color=st["color"], width=1.9, dash=st["dash"]),
                    ),
                    row=row_i,
                    col=col_i,
                )
            fig.update_xaxes(title_text="Epoch" if x_axis == "epoch" else "Wall Time", row=row_i, col=col_i)
            if y_log:
                fig.update_yaxes(type="log", row=row_i, col=col_i)
        if not any_trace:
            return _empty_figure("Physics loss components are unavailable in the selected histories.")
        return _apply_common_layout(
            fig,
            title="Stage-B Physics Loss Decomposition Across Runs",
            height=640,
            has_subplot_titles=True,
        )

    # Single-series convergence curves: j_hpo, val_overall_rmse_bar, val_linepack_rmse_t, lr
    col_map: Dict[str, Tuple[Tuple[str, ...], str]] = {
        "j_hpo": (("j_hpo", "val_j_hpo"), "Composite Objective J_HPO (−)"),
        "val_overall_rmse_bar": (("val_overall_rmse_bar", "val_rmse_bar", "overall_rmse_bar"), "Validation Pressure RMSE (bar)"),
        "val_linepack_rmse_t": (("val_linepack_rmse_t", "linepack_rmse_t"), "Validation Linepack RMSE (t)"),
        "lr": (("lr", "learning_rate"), "Learning Rate"),
    }
    cands, y_lbl = col_map.get(m_key, ((metric,), _human_metric_label(metric)))

    fig = go.Figure()
    any_trace = False
    x_lbl_final = "Epoch"
    for r_idx, (rid, h, df) in enumerate(valid_runs):
        y_col = _resolve_df_col(df, cands)
        if y_col is None:
            continue
        x_vals, x_lbl_final = _resolve_x_series(df, x_axis)
        y_vals = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.any(np.isfinite(y_vals)):
            continue
        any_trace = True
        st = _resolve_model_style(str(h.get("arch") or rid), idx=r_idx)
        disp = st["label"] if len(valid_runs) <= 4 else f"{st['label']} ({rid[:18]})"
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=disp,
                legendgroup=rid,
                line=dict(color=st["color"], width=2.2, dash=st["dash"]),
                hovertemplate=f"<b>{disp}</b><br>{x_lbl_final}=%{{x:.1f}} | %{{y:.4g}}<extra></extra>",
            )
        )
        best_ep = int(h.get("best_epoch") or 0)
        if show_best_marker and m_key != "lr" and best_ep > 0 and "epoch" in df.columns:
            b_hit = df[df["epoch"] == best_ep]
            if not b_hit.empty:
                bx, _ = _resolve_x_series(b_hit, x_axis)
                by = _sf(b_hit.iloc[0][y_col])
                if np.isfinite(by):
                    best_j = _sf(h.get("best_j_hpo"))
                    j_txt = f" | best J_HPO={best_j:.4f}" if np.isfinite(best_j) else ""
                    fig.add_trace(
                        go.Scatter(
                            x=[float(bx[0])],
                            y=[by],
                            mode="markers+text",
                            text=[f"ep {best_ep}"],
                            textposition="top center",
                            textfont=dict(size=10, color=st["color"], family=ACADEMIC_FONT_FAMILY),
                            name=f"{disp} Best",
                            legendgroup=rid,
                            showlegend=False,
                            marker=dict(
                                symbol="star",
                                size=12,
                                color=st["color"],
                                line=dict(width=1.2, color="#FFFFFF"),
                            ),
                            hovertemplate=f"<b>{disp} Best (ep {best_ep})</b><br>Value: {by:.4f}{j_txt}<extra></extra>",
                        )
                    )

    if not any_trace:
        return _empty_figure(f"Metric '{metric}' is unavailable in the selected training histories.")

    if y_log:
        fig.update_yaxes(type="log")
    fig.update_xaxes(title_text=x_lbl_final)
    fig.update_yaxes(title_text=y_lbl)
    return _apply_common_layout(
        fig,
        title=f"Stage-B Training Convergence — {y_lbl}",
        height=490,
    )


# ==============================================================================
# 7. Horizon Decay & Axial Node Pressure Profile
# ==============================================================================


def plot_horizon_and_axial_error(
    scorecard: Optional[Mapping[str, Any]],
    *,
    archs: Sequence[str],
    split: str = "test",
    tau_max: int = 168,
    y_log: bool = False,
    show_axial: bool = True,
) -> go.Figure:
    """Plot horizon-wise RMSE(τ) and 40-node axial pressure RMSE profiles."""
    if not scorecard or not archs:
        return _empty_figure("No scorecard horizon or axial profile data available.")

    arch_map = scorecard.get("architectures") or {}
    n_cols = 2 if show_axial else 1
    subtitles = (
        [f"A. Horizon-Wise Pressure RMSE ({_human_split(split)})", "B. Axial Profile — 40 Nodes (Heavy Solid vs. Steady Dashed)"]
        if show_axial
        else [f"Horizon-Wise Pressure RMSE ({_human_split(split)})"]
    )
    fig = make_subplots(
        rows=1,
        cols=n_cols,
        shared_yaxes=False,
        horizontal_spacing=0.08,
        subplot_titles=subtitles,
    )

    seen_legend: Set[str] = set()
    any_trace = False
    for idx, arch in enumerate(archs):
        ad = arch_map.get(arch) or {}
        if not ad:
            continue
        st = _resolve_model_style(arch, idx=idx)

        # Panel A: horizon_rmse
        hr = ad.get("horizon_rmse") or {}
        by_sp = (hr.get("by_split") or {}).get(split) or {}
        tau_raw = by_sp.get("tau_h") or hr.get("tau_h")
        rmse_raw = by_sp.get("rmse_bar") or hr.get("overall_rmse_bar")
        if tau_raw is not None and rmse_raw is not None:
            tau = np.asarray(tau_raw, dtype=np.float64)
            rmse = np.asarray(rmse_raw, dtype=np.float64)
            mask = tau <= float(tau_max)
            if np.any(mask):
                any_trace = True
                fig.add_trace(
                    go.Scatter(
                        x=tau[mask],
                        y=rmse[mask],
                        mode="lines+markers",
                        name=st["label"],
                        legendgroup=f"arch_{arch}",
                        showlegend=_legend_once(seen_legend, f"arch_{arch}"),
                        line=dict(color=st["color"], width=2.2, dash=st["dash"]),
                        marker=dict(symbol=st["symbol"], size=7, color=st["color"]),
                        hovertemplate=f"<b>{st['label']}</b><br>τ=%{{x:.0f}} h | RMSE=%{{y:.4f}} bar<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

        # Panel B: axial_profile
        if show_axial:
            ax_d = ad.get("axial_profile") or {}
            x_km = ax_d.get("x_km")
            if x_km is not None:
                xk = np.asarray(x_km, dtype=np.float64)
                hv = (ax_d.get("heavy_transient") or {}).get("rmse_by_node_bar")
                ss = (ax_d.get("steady_state") or {}).get("rmse_by_node_bar")
                if hv is not None:
                    any_trace = True
                    hv_arr = np.asarray(hv, dtype=np.float64)
                    fig.add_trace(
                        go.Scatter(
                            x=xk[: hv_arr.size],
                            y=hv_arr,
                            mode="lines",
                            name=f"{st['label']} (Heavy)",
                            legendgroup=f"arch_{arch}",
                            showlegend=False,
                            line=dict(color=st["color"], width=2.2, dash="solid"),
                            hovertemplate=f"<b>{st['label']} (Heavy)</b><br>x=%{{x:.1f}} km | RMSE=%{{y:.4f}} bar<extra></extra>",
                        ),
                        row=1,
                        col=2,
                    )
                if ss is not None:
                    any_trace = True
                    ss_arr = np.asarray(ss, dtype=np.float64)
                    fig.add_trace(
                        go.Scatter(
                            x=xk[: ss_arr.size],
                            y=ss_arr,
                            mode="lines",
                            name=f"{st['label']} (Steady)",
                            legendgroup=f"arch_{arch}",
                            showlegend=False,
                            line=dict(color=st["color"], width=1.6, dash="dash"),
                            opacity=0.80,
                            hovertemplate=f"<b>{st['label']} (Steady)</b><br>x=%{{x:.1f}} km | RMSE=%{{y:.4f}} bar<extra></extra>",
                        ),
                        row=1,
                        col=2,
                    )

    if not any_trace:
        return _empty_figure("No horizon or axial error data available for the selected architectures.")

    fig.update_xaxes(title_text=f"Forecast Lead Time τ (h, ≤ {tau_max} h)", row=1, col=1)
    fig.update_yaxes(title_text="Pressure RMSE (bar)", row=1, col=1)
    if y_log:
        fig.update_yaxes(type="log", row=1, col=1)
    if show_axial:
        fig.update_xaxes(title_text="Axial Distance x (km)", row=1, col=2)
        fig.update_yaxes(title_text="Node Pressure RMSE (bar)", row=1, col=2)
        if y_log:
            fig.update_yaxes(type="log", row=1, col=2)

    return _apply_common_layout(
        fig,
        title=f"Horizon Decay & Axial Spatial Profile ({_human_split(split)})",
        height=490,
        has_subplot_titles=True,
    )


# ==============================================================================
# 8. v2.1 → v2.2 → v2.3 Ablation & Drift-Fidelity Profile
# ==============================================================================


def plot_ablation_and_drift_fidelity(
    scorecard: Optional[Mapping[str, Any]],
    *,
    archs: Sequence[str],
    ablation_metrics: Sequence[str] = (
        "test_overall_rmse_bar",
        "ood_corner_rmse_bar",
        "eta_drift_168h",
        "cusum_far_30d",
    ),
    show_drift_profile: bool = True,
) -> go.Figure:
    """Plot v2.1→v2.2→v2.3 remediation ablation and drift-sensitivity horizon profile."""
    if not scorecard:
        return _empty_figure("No scorecard ablation or drift-fidelity data available.")

    ab_map = scorecard.get("ablation_v2_1_to_v2_3") or {}
    arch_map = scorecard.get("architectures") or {}
    if not ab_map and not arch_map:
        return _empty_figure("Scorecard contains neither ablation nor drift-profile data.")

    n_cols = 2 if show_drift_profile else 1
    subtitles = (
        ["A. v2.1 → v2.2 → v2.3 Remediation Progression (Normalized to Max)", "B. 168 h Drift Sensitivity Profile η_drift(τ)"]
        if show_drift_profile
        else ["v2.1 → v2.2 → v2.3 Remediation Progression (Normalized to Max)"]
    )
    fig = make_subplots(
        rows=1,
        cols=n_cols,
        horizontal_spacing=0.09,
        subplot_titles=subtitles,
    )

    any_trace = False
    versions = [("v2.1", ACADEMIC_SLATE, "/"), ("v2.2", ACADEMIC_AMBER, "."), ("v2.3", ACADEMIC_NAVY, "")]
    m_list = list(ablation_metrics)
    if ab_map and m_list:
        m_labels = [_ABLATION_METRIC_LABELS.get(m, human_label(m)) for m in m_list]
        # Compute per-metric scale factor so multi-scale metrics render legibly side by side
        scales: Dict[str, float] = {}
        for m in m_list:
            raws = [abs(_sf((ab_map.get(vk) or {}).get(m))) for vk, _, _ in versions]
            fin = [v for v in raws if np.isfinite(v) and v > 0.0]
            scales[m] = max(fin) if fin else 1.0

        for vk, vcol, vpat in versions:
            vd = ab_map.get(vk)
            if not vd:
                continue
            any_trace = True
            raw_vals = [_sf(vd.get(m)) for m in m_list]
            norm_vals = [
                (rv / scales[m]) if np.isfinite(rv) else float("nan")
                for rv, m in zip(raw_vals, m_list)
            ]
            txt_vals = [f"{rv:.3g}" if np.isfinite(rv) else "—" for rv in raw_vals]
            fig.add_trace(
                go.Bar(
                    x=m_labels,
                    y=norm_vals,
                    text=txt_vals,
                    textposition="outside",
                    textfont=dict(size=9.5, color=ACADEMIC_TEXT),
                    name=str(vd.get("label") or f"PI-GRU {vk}"),
                    legendgroup=f"ab_{vk}",
                    marker=dict(
                        color=vcol,
                        pattern=dict(shape=vpat, solidity=0.25),
                        line=dict(color="#FFFFFF", width=0.6),
                    ),
                    customdata=raw_vals,
                    hovertemplate=(
                        f"<b>{vd.get('label', vk)}</b><br>"
                        "%{x}<br>Raw Value: %{customdata:.4g}<br>Normalized: %{y:.2f}×<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )
        fig.update_xaxes(tickangle=-18, row=1, col=1)
        fig.update_yaxes(title_text="Relative Magnitude (Normalized per Metric)", range=[0.0, 1.18], row=1, col=1)

    if show_drift_profile:
        # Target ±10% band around 1.0
        fig.add_shape(
            dict(
                type="rect",
                xref=_axis_ref("x", n_cols, domain=True),
                yref=_axis_ref("y", n_cols),
                x0=0.0,
                x1=1.0,
                y0=0.90,
                y1=1.10,
                fillcolor=_hex_to_rgba(ACADEMIC_OLIVE, 0.09),
                line=dict(width=0),
                layer="below",
            )
        )
        fig.add_shape(
            _hline_shape(
                1.0,
                xref=_axis_ref("x", n_cols, domain=True),
                yref=_axis_ref("y", n_cols),
                color=ACADEMIC_OLIVE,
                width=1.4,
                dash="dash",
            )
        )

        # v2.2 reference curve
        v22_prof = ((ab_map.get("v2.2") or {}).get("drift_horizon_profile")) or {}
        if v22_prof.get("tau_h") and v22_prof.get("surr_dP_ddrift") and v22_prof.get("phys_dP_ddrift"):
            tau22 = np.asarray(v22_prof["tau_h"], dtype=np.float64)
            surr22 = np.asarray(v22_prof["surr_dP_ddrift"], dtype=np.float64)
            phys22 = np.asarray(v22_prof["phys_dP_ddrift"], dtype=np.float64)
            ratio22 = np.divide(surr22, phys22, out=np.full_like(surr22, np.nan), where=np.abs(phys22) > 1e-12)
            any_trace = True
            fig.add_trace(
                go.Scatter(
                    x=tau22,
                    y=ratio22,
                    mode="lines+markers",
                    name="PI-GRU v2.2 (Ref)",
                    line=dict(color=ACADEMIC_SLATE, width=1.8, dash="dot"),
                    marker=dict(symbol="x", size=6, color=ACADEMIC_SLATE),
                    hovertemplate="<b>PI-GRU v2.2</b><br>τ=%{x:.0f} h | η_drift=%{y:.3f}<extra></extra>",
                ),
                row=1,
                col=n_cols,
            )

        for idx, arch in enumerate(archs):
            ad = arch_map.get(arch) or {}
            prof = ((ad.get("diagnostics") or {}).get("drift_horizon_profile")) or {}
            tau_raw = prof.get("tau_h")
            if not tau_raw:
                continue
            tau = np.asarray(tau_raw, dtype=np.float64)
            if prof.get("ratio") is not None:
                eta = np.asarray(prof["ratio"], dtype=np.float64)
            elif prof.get("surr_dP_ddrift") is not None and prof.get("phys_dP_ddrift") is not None:
                s_arr = np.asarray(prof["surr_dP_ddrift"], dtype=np.float64)
                p_arr = np.asarray(prof["phys_dP_ddrift"], dtype=np.float64)
                eta = np.divide(s_arr, p_arr, out=np.full_like(s_arr, np.nan), where=np.abs(p_arr) > 1e-12)
            else:
                continue
            any_trace = True
            st = _resolve_model_style(arch, idx=idx)
            fig.add_trace(
                go.Scatter(
                    x=tau,
                    y=eta,
                    mode="lines+markers",
                    name=f"{st['label']} (v2.3)",
                    line=dict(color=st["color"], width=2.2, dash=st["dash"]),
                    marker=dict(symbol=st["symbol"], size=7, color=st["color"]),
                    hovertemplate=f"<b>{st['label']}</b><br>τ=%{{x:.0f}} h | η_drift=%{{y:.3f}}<extra></extra>",
                ),
                row=1,
                col=n_cols,
            )

        fig.update_xaxes(title_text="Forecast Lead Time τ (h)", row=1, col=n_cols)
        fig.update_yaxes(title_text="Drift Sensitivity Ratio η_drift(τ)", row=1, col=n_cols)

    if not any_trace:
        return _empty_figure("No ablation or drift-horizon profile records available.")

    return _apply_common_layout(
        fig,
        title="Physics-Informed Remediation Ablation (v2.1 → v2.3) & Drift Fidelity",
        height=500,
        has_subplot_titles=True,
        extra_layout={"barmode": "group"},
    )


# ==============================================================================
# 9. Calibration Pareto Frontier & Origin-Settling Convergence
# ==============================================================================


def _pareto_frontier_indices(xs: Sequence[float], ys: Sequence[float]) -> List[int]:
    pts = [(i, x, y) for i, (x, y) in enumerate(zip(xs, ys)) if np.isfinite(x) and np.isfinite(y)]
    pts.sort(key=lambda t: (t[1], t[2]))
    frontier: List[int] = []
    best_y = float("inf")
    for idx, _, y in pts:
        if y <= best_y:
            frontier.append(idx)
            best_y = y
    return frontier


def _extract_crlb_lines(
    decision_report: Optional[Mapping[str, Any]],
    scorecard: Optional[Mapping[str, Any]],
    suite: str,
    settling_param: str,
) -> Tuple[Optional[float], Optional[float]]:
    param_map = {"alpha_mae": "alpha_eps", "kc_mae": "k_c", "drift_mae": "eps_drift_kg_s"}
    p_key = param_map.get(settling_param)
    if p_key is None:
        return None, None

    if decision_report:
        d4 = (decision_report.get("d4_crlb_reference") or {}).get(suite) or {}
        horizons = d4.get("horizons") or {}
        h_d = horizons.get("48h") or horizons.get("96h") or horizons.get("168h") or (
            next(iter(horizons.values())) if horizons else {}
        )
        if h_d:
            c_med = _sf((h_d.get("crlb_median") or {}).get(p_key))
            c_ar1 = _sf((h_d.get("crlb_ar1_adjusted_median") or {}).get(p_key))
            return (c_med if np.isfinite(c_med) else None), (c_ar1 if np.isfinite(c_ar1) else None)

    if scorecard:
        for ad in (scorecard.get("architectures") or {}).values():
            c48 = ((ad.get("diagnostics") or {}).get("crlb_48h") or {})
            if c48:
                c_med = _sf((c48.get("crlb_median") or {}).get(p_key))
                c_ar1 = _sf((c48.get("crlb_ar1_adjusted_median") or {}).get(p_key))
                if np.isfinite(c_med) or np.isfinite(c_ar1):
                    return (c_med if np.isfinite(c_med) else None), (c_ar1 if np.isfinite(c_ar1) else None)
    return None, None


def plot_calibration_pareto_and_settling(
    cal_df: Optional[pd.DataFrame],
    scorecard: Optional[Mapping[str, Any]],
    decision_report: Optional[Mapping[str, Any]],
    *,
    source_mode: str = "wave1b_10methods",
    suite: str = "test_cal_80",
    archs: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
    y_metric: str = "rmse_settled_bar",
    settling_param: str = "alpha_mae",
    x_log: bool = True,
) -> go.Figure:
    """Plot Calibration Accuracy-vs-Latency Pareto Frontier and Origin Settling t₀=12..72 h."""
    smode = str(source_mode or "wave1b_10methods").strip().lower()
    y_lbl = _human_metric_label(y_metric)
    s_lbl = _human_metric_label(settling_param)

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.09,
        subplot_titles=[
            f"A. Calibration Pareto ({_human_split(suite)})",
            f"B. Origin Settling Convergence — {s_lbl}",
        ],
    )
    any_trace = False

    if smode == "wave3_multi_arch":
        if not scorecard:
            return _empty_figure("Master scorecard is required for Wave 3 multi-architecture calibration view.")
        arch_map = scorecard.get("architectures") or {}
        use_archs = list(archs) if archs else list(arch_map.keys())
        seen_legend: Set[str] = set()
        pxs: List[float] = []
        pys: List[float] = []

        for idx, arch in enumerate(use_archs):
            ad = arch_map.get(arch) or {}
            st = _resolve_model_style(arch, idx=idx)
            arena = [r for r in (ad.get("calibration_arena") or []) if str(r.get("split")) == suite]
            if methods is not None:
                mset = {str(m) for m in methods}
                arena = [r for r in arena if str(r.get("method_id")) in mset]

            for r in arena:
                mid = str(r.get("method_id") or "")
                xm = _sf(r.get("warm_p50_ms"))
                yv = _sf(r.get(y_metric))
                if not (np.isfinite(xm) and np.isfinite(yv)):
                    continue
                any_trace = True
                pxs.append(xm)
                pys.append(yv)
                mst = _resolve_method_style(mid)
                fig.add_trace(
                    go.Scatter(
                        x=[xm],
                        y=[yv],
                        mode="markers+text",
                        text=[f"{st['label']}·{mid}"],
                        textposition="top center",
                        textfont=dict(size=9.5, color=st["color"], family=ACADEMIC_FONT_FAMILY),
                        name=st["label"],
                        legendgroup=f"arch_{arch}",
                        showlegend=_legend_once(seen_legend, f"arch_{arch}"),
                        marker=dict(
                            symbol=mst["symbol"],
                            size=11 if mid == "M6_iukf" else 9,
                            color=st["color"],
                            line=dict(width=1.2, color="#FFFFFF"),
                        ),
                        hovertemplate=(
                            f"<b>{st['label']} · {mid}</b><br>"
                            f"Warm p50: %{{x:.2f}} ms<br>{y_lbl}: %{{y:.4f}}<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=1,
                )

            # Panel B: origin_settling
            os_d = ad.get("origin_settling") or {}
            # Prefer suite-specific _origin_settling_summary from M6_iukf if suite != test_cal_80
            m6_row = next((r for r in arena if str(r.get("method_id")) == "M6_iukf"), None)
            if m6_row and isinstance(m6_row.get("_origin_settling_summary"), Mapping):
                os_map = m6_row["_origin_settling_summary"]
                t0s = sorted(int(k) for k in os_map.keys())
                p_key = "rmse" if (settling_param == "rmse_bar" and "rmse" in os_map[str(t0s[0])]) else settling_param
                y_set = [_sf(os_map[str(t)].get(p_key)) for t in t0s]
            elif os_d and os_d.get("t0_h"):
                t0s = [int(t) for t in os_d["t0_h"]]
                y_set = [_sf(v) for v in (os_d.get(settling_param) or [])]
            else:
                t0s, y_set = [], []

            if t0s and len(y_set) == len(t0s) and any(np.isfinite(v) for v in y_set):
                any_trace = True
                fig.add_trace(
                    go.Scatter(
                        x=t0s,
                        y=y_set,
                        mode="lines+markers",
                        name=st["label"],
                        legendgroup=f"arch_{arch}",
                        showlegend=_legend_once(seen_legend, f"arch_{arch}"),
                        line=dict(color=st["color"], width=2.2, dash=st["dash"]),
                        marker=dict(symbol=st["symbol"], size=7, color=st["color"]),
                        hovertemplate=f"<b>{st['label']}</b><br>t₀=%{{x}} h | {s_lbl}=%{{y:.4f}}<extra></extra>",
                    ),
                    row=1,
                    col=2,
                )

        if pxs:
            f_idx = _pareto_frontier_indices(pxs, pys)
            if len(f_idx) >= 2:
                fig.add_trace(
                    go.Scatter(
                        x=[pxs[i] for i in f_idx],
                        y=[pys[i] for i in f_idx],
                        mode="lines",
                        name="Pareto Frontier",
                        line=dict(color=ACADEMIC_AXIS, width=1.4, dash="dot"),
                        hoverinfo="skip",
                    ),
                    row=1,
                    col=1,
                )
    else:
        # wave1b_10methods
        if cal_df is not None and not cal_df.empty:
            sub = cal_df[cal_df["split"].astype(str) == suite].copy() if "split" in cal_df.columns else cal_df.copy()
            if methods is not None and "method_id" in sub.columns:
                sub = sub[sub["method_id"].astype(str).isin([str(m) for m in methods])]
            pxs_m: List[float] = []
            pys_m: List[float] = []
            for m_idx, (_, row) in enumerate(sub.iterrows()):
                mid = str(row.get("method_id") or "")
                xm = _sf(row.get("warm_p50_ms"))
                yv = _sf(row.get(y_metric))
                if not (np.isfinite(xm) and np.isfinite(yv)):
                    continue
                any_trace = True
                pxs_m.append(xm)
                pys_m.append(yv)
                mst = _resolve_method_style(mid, idx=m_idx)
                fig.add_trace(
                    go.Scatter(
                        x=[xm],
                        y=[yv],
                        mode="markers+text",
                        text=[mid],
                        textposition="top center",
                        textfont=dict(size=10, color=mst["color"], family=ACADEMIC_FONT_FAMILY),
                        name=mst["label"],
                        legendgroup=f"method_{mid}",
                        marker=dict(
                            symbol=mst["symbol"],
                            size=11 if mid == "M6_iukf" else 9,
                            color=mst["color"],
                            line=dict(width=1.2, color="#FFFFFF"),
                        ),
                        hovertemplate=(
                            f"<b>{mst['label']}</b><br>"
                            f"Warm p50: %{{x:.2f}} ms<br>{y_lbl}: %{{y:.4f}}<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=1,
                )
            if len(pxs_m) >= 2:
                f_idx = _pareto_frontier_indices(pxs_m, pys_m)
                if len(f_idx) >= 2:
                    fig.add_trace(
                        go.Scatter(
                            x=[pxs_m[i] for i in f_idx],
                            y=[pys_m[i] for i in f_idx],
                            mode="lines",
                            name="Pareto Frontier",
                            line=dict(color=ACADEMIC_AXIS, width=1.4, dash="dot"),
                            hoverinfo="skip",
                        ),
                        row=1,
                        col=1,
                    )

        # Panel B: Origin settling from decision_report
        if decision_report:
            os_sum = decision_report.get("origin_settling_summary") or {}
            by_m = os_sum.get("by_method") or {}
            method_list = list(methods) if methods else list(by_m.keys())
            if by_m and method_list:
                for m_idx, mid in enumerate(method_list):
                    sp_map = (by_m.get(mid) or {}).get(suite) or {}
                    if not sp_map:
                        continue
                    t0s = sorted(int(k) for k in sp_map.keys())
                    p_key = "rmse" if (settling_param == "rmse_bar" and "rmse" in sp_map[str(t0s[0])]) else settling_param
                    y_set = [_sf(sp_map[str(t)].get(p_key)) for t in t0s]
                    if not any(np.isfinite(v) for v in y_set):
                        continue
                    any_trace = True
                    mst = _resolve_method_style(mid, idx=m_idx)
                    fig.add_trace(
                        go.Scatter(
                            x=t0s,
                            y=y_set,
                            mode="lines+markers",
                            name=mst["label"],
                            legendgroup=f"method_{mid}",
                            showlegend=False,
                            line=dict(color=mst["color"], width=2.0, dash=mst["dash"]),
                            marker=dict(symbol=mst["symbol"], size=7, color=mst["color"]),
                            hovertemplate=f"<b>{mst['label']}</b><br>t₀=%{{x}} h | {s_lbl}=%{{y:.4f}}<extra></extra>",
                        ),
                        row=1,
                        col=2,
                    )
            elif suite in os_sum:
                sp_map = os_sum[suite]
                t0s = sorted(int(k) for k in sp_map.keys())
                p_key = "rmse" if (settling_param == "rmse_bar" and "rmse" in sp_map[str(t0s[0])]) else settling_param
                y_set = [_sf(sp_map[str(t)].get(p_key)) for t in t0s]
                if any(np.isfinite(v) for v in y_set):
                    any_trace = True
                    fig.add_trace(
                        go.Scatter(
                            x=t0s,
                            y=y_set,
                            mode="lines+markers",
                            name="Winning Method",
                            line=dict(color=ACADEMIC_NAVY, width=2.2),
                            marker=dict(symbol="star", size=9, color=ACADEMIC_NAVY),
                        ),
                        row=1,
                        col=2,
                    )

    if not any_trace:
        return _empty_figure("No calibration Pareto or origin-settling data available.")

    # D-4 CRLB theoretical floor lines on Panel B
    crlb_med, crlb_ar1 = _extract_crlb_lines(decision_report, scorecard, suite, settling_param)
    if crlb_med is not None:
        fig.add_shape(
            _hline_shape(
                crlb_med,
                xref=_axis_ref("x", 2, domain=True),
                yref=_axis_ref("y", 2),
                color=ACADEMIC_OLIVE,
                width=1.4,
                dash="dash",
            )
        )
        fig.add_annotation(
            text=f"D-4 CRLB (48h) = {crlb_med:.4f}",
            xref=_axis_ref("x", 2, domain=True),
            yref=_axis_ref("y", 2),
            x=0.98,
            y=crlb_med,
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            font=dict(size=9.5, color=ACADEMIC_OLIVE, family=ACADEMIC_FONT_FAMILY),
            bgcolor="rgba(255, 255, 255, 0.85)",
        )
    if crlb_ar1 is not None:
        fig.add_shape(
            _hline_shape(
                crlb_ar1,
                xref=_axis_ref("x", 2, domain=True),
                yref=_axis_ref("y", 2),
                color=ACADEMIC_AMBER,
                width=1.2,
                dash="dot",
            )
        )

    if x_log:
        fig.update_xaxes(type="log", row=1, col=1)
    fig.update_xaxes(title_text="Warm Calibration Latency p50 (ms)", row=1, col=1)
    fig.update_yaxes(title_text=y_lbl, row=1, col=1)
    fig.update_xaxes(title_text="Assimilation Horizon / Origin t₀ (h)", row=1, col=2)
    fig.update_yaxes(title_text=s_lbl, row=1, col=2)

    mode_title = "Wave 3 Multi-Arch Calibration Arena" if smode == "wave3_multi_arch" else "Wave 1B 10-Method Calibration Arena"
    return _apply_common_layout(
        fig,
        title=f"{mode_title} — Pareto Frontier & Origin Settling ({_human_split(suite)})",
        height=510,
        has_subplot_titles=True,
        legend_rows=2,
    )


# ==============================================================================
# 10. Dual-CUSUM FDI Detection & Computational Budget
# ==============================================================================


def plot_fdi_cusum_and_compute(
    scorecard: Optional[Mapping[str, Any]],
    leaderboard_df: Optional[pd.DataFrame],
    *,
    archs: Sequence[str],
    compute_metric: str = "infer_168h_p50_ms",
) -> go.Figure:
    """Plot Dual-CUSUM FDI fault detection / false-alarm metrics and compute footprint."""
    if not archs or (not scorecard and (leaderboard_df is None or leaderboard_df.empty)):
        return _empty_figure("No FDI or computational benchmark data available.")

    arch_map = (scorecard or {}).get("architectures") or {}
    c_lbl = _human_metric_label(compute_metric)
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=[
            "A. Dual-Timescale CUSUM FDI (FAR/30d & Fault TPR)",
            f"B. Compute Footprint — {c_lbl}",
        ],
    )

    fdi_cats = ["Clean FAR (/30d)", "Step Bias TPR", "Stuck P TPR", "Stuck T TPR"]
    any_trace = False
    max_fdi_y = 1.0

    for idx, arch in enumerate(archs):
        ad = arch_map.get(arch) or {}
        st = _resolve_model_style(arch, idx=idx)
        fdi = ad.get("fdi") or {}
        faults = fdi.get("faults") or {}

        far = _sf(fdi.get("far_per_30_days"))
        tpr_bias = _sf((faults.get("step_meter_bias") or {}).get("tpr"))
        tpr_p = _sf((faults.get("stuck_pressure") or {}).get("tpr"))
        tpr_t = _sf((faults.get("stuck_temperature") or {}).get("tpr"))

        # Fallback to leaderboard_df test forward_oracle row
        if leaderboard_df is not None and not leaderboard_df.empty:
            sub_lb = leaderboard_df[
                (leaderboard_df["arch"].astype(str) == str(arch))
                & (leaderboard_df["split"].astype(str) == "test")
            ]
            if "method_id" in sub_lb.columns:
                fwd_lb = sub_lb[sub_lb["method_id"].astype(str) == "forward_oracle"]
                if not fwd_lb.empty:
                    sub_lb = fwd_lb
            if not sub_lb.empty:
                r0 = sub_lb.iloc[0]
                if not np.isfinite(far):
                    far = _sf(r0.get("cusum_far_30d"))
                if not np.isfinite(tpr_bias):
                    tpr_bias = _sf(r0.get("cusum_step_bias_tpr"))
                if not np.isfinite(tpr_p):
                    tpr_p = _sf(r0.get("cusum_stuck_p_tpr"))
                if not np.isfinite(tpr_t):
                    tpr_t = _sf(r0.get("cusum_stuck_t_tpr"))

        fdi_vals = [far, tpr_bias, tpr_p, tpr_t]
        for v in fdi_vals:
            if np.isfinite(v):
                any_trace = True
                max_fdi_y = max(max_fdi_y, v)

        fig.add_trace(
            go.Bar(
                x=fdi_cats,
                y=fdi_vals,
                text=[f"{v:.2f}" if np.isfinite(v) else "—" for v in fdi_vals],
                textposition="outside",
                textfont=dict(size=9.5, color=ACADEMIC_TEXT),
                name=st["label"],
                legendgroup=f"arch_{arch}",
                marker=dict(
                    color=st["color"],
                    pattern=dict(shape=st.get("pattern", ""), solidity=0.25),
                    line=dict(color="#FFFFFF", width=0.6),
                ),
                hovertemplate=f"<b>{st['label']}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Panel B: Compute horizontal bar
    comp_labels: List[str] = []
    comp_vals: List[float] = []
    comp_colors: List[str] = []
    comp_patterns: List[str] = []

    for idx, arch in enumerate(archs):
        ad = arch_map.get(arch) or {}
        st = _resolve_model_style(arch, idx=idx)
        comp = ad.get("compute") or {}
        val = _sf(comp.get(compute_metric))
        if not np.isfinite(val) and leaderboard_df is not None and not leaderboard_df.empty:
            sub_lb = leaderboard_df[leaderboard_df["arch"].astype(str) == str(arch)]
            if "method_id" in sub_lb.columns:
                target_mid = "M6_iukf" if "warm" in compute_metric else "forward_oracle"
                m_sub = sub_lb[sub_lb["method_id"].astype(str) == target_mid]
                if not m_sub.empty:
                    sub_lb = m_sub
            if not sub_lb.empty:
                col_c = "warm_p50_ms" if compute_metric == "m6_iukf_warm_p50_ms" else compute_metric
                val = _sf(sub_lb.iloc[0].get(col_c))
        if np.isfinite(val):
            any_trace = True
            comp_labels.append(st["label"])
            comp_vals.append(val)
            comp_colors.append(st["color"])
            comp_patterns.append(st.get("pattern", ""))

    if comp_labels:
        fig.add_trace(
            go.Bar(
                y=comp_labels,
                x=comp_vals,
                orientation="h",
                text=[f"{v:.2f}" for v in comp_vals],
                textposition="outside",
                textfont=dict(size=10, color=ACADEMIC_TEXT),
                showlegend=False,
                marker=dict(
                    color=comp_colors,
                    pattern=dict(shape=comp_patterns, solidity=0.25),
                    line=dict(color="#FFFFFF", width=0.6),
                ),
                hovertemplate=f"<b>%{{y}}</b><br>{c_lbl}: %{{x:.3f}}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=2)
        max_x = max(comp_vals) if comp_vals else 1.0
        fig.update_xaxes(title_text=c_lbl, range=[0.0, max_x * 1.22], row=1, col=2)

    if not any_trace:
        return _empty_figure("No FDI or compute metrics available for the selected architectures.")

    fig.update_yaxes(title_text="Rate / Score", range=[0.0, max(1.14, max_fdi_y * 1.15)], row=1, col=1)
    fig.update_xaxes(title_text="Dual-CUSUM Evaluation Metric", row=1, col=1)

    return _apply_common_layout(
        fig,
        title=f"Dual-Timescale CUSUM FDI & Computational Footprint ({c_lbl})",
        height=490,
        has_subplot_titles=True,
        extra_layout={"barmode": "group"},
    )

"""Pure Plotly interactive visualization builders for EDA Studio Page 3.

Zero Streamlit dependency and zero static export routines. Every builder returns
a clean, interactive ``plotly.graph_objects.Figure`` tailored for the "Online
deployment simulation" page, accompanied by takeaway-focused plain-text ``alt``
helpers for accessible Streamlit rendering.

Visual & scientific design contract:
- Strictly zero green anywhere:
    - 1-D FVM PDE & Raw SCADA: Crisp Black (``#000000``)
    - PI-GRU: Vibrant Royal Cobalt Blue (``#005BBB``)
    - PI-LSTM: Vivid Crimson Red (``#CC3311``)
    - Settled gate (60h) & secondary neutral annotations: Cool Slate Gray
      (``#475569``) with light shading (``#E2E8F0``)
- Unified linestyle & marker grammar across every chart:
    - Solid = Online ``M6_iukf`` and ``1-D FVM PDE``, filled markers
      (``circle`` for PI-GRU, ``diamond`` for PI-LSTM, ``square`` for PDE)
    - Dashed = ``Oracle θ*``, open white-center markers
      (``circle-open`` / ``diamond-open``)
- Pure curves only (``go.Scatter``): zero bar traces and zero stepped
  histograms (residual distributions use smooth ``scipy.stats.gaussian_kde``
  density curves).
- Strict scientific metrics: pressure residuals strictly vs. Raw SCADA in both
  RMSE (bar) and MAPE (%) with actual matched-horizon 1-D FVM PDE errors;
  linepack errors strictly in MAPE (%); barotropic FVM continuity residuals in
  ``t/h`` & ``kg/s`` (hourly) and ``tonnes`` & ``% of inventory`` (cumulative)
  with a lifted ``y=0`` lower margin and periodic square markers on the Black
  PDE baseline.
"""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

if TYPE_CHECKING:
    from .online_deployment_io import (
        DeploymentSnapshot,
        LiveRolloutResult,
        OnlineDeploymentBundlePack,
    )


# ==============================================================================
# Strict Zero-Green Palette, Typography & Unified Linestyle Grammar
# ==============================================================================

PLOTLY_TEMPLATE: str = "plotly_white"
FONT_FAMILY: str = '"Source Sans 3", "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif'

COLOR_BG: str = "#FFFFFF"
COLOR_TEXT: str = "#1E293B"
COLOR_AXIS: str = "#334155"
COLOR_GRID: str = "#E2E8F0"

COLOR_PDE: str = "#000000"
COLOR_SCADA: str = "#000000"
COLOR_PI_GRU: str = "#005BBB"
COLOR_PI_LSTM: str = "#CC3311"
COLOR_GATE: str = "#475569"
COLOR_SLATE_MUTED: str = "#64748B"
COLOR_SLATE_LIGHT: str = "#94A3B8"
COLOR_SHADE_LIGHT: str = "#E2E8F0"
COLOR_SHADE_BAND: str = "#CBD5E1"
COLOR_SHADE_FAINT: str = "#F1F5F9"

SETTLED_GATE_H: int = 60
DEFAULT_MEAN_INVENTORY_T: float = 21501.11

MODEL_SERIES_STYLES: Dict[str, Dict[str, Any]] = {
    "1-D FVM PDE": {
        "color": COLOR_PDE,
        "dash": "solid",
        "symbol": "square",
        "open_marker": False,
        "label": "1-D FVM PDE (Actual)",
        "short": "PDE",
    },
    "PI-GRU": {
        "color": COLOR_PI_GRU,
        "dash": "solid",
        "symbol": "circle",
        "open_marker": False,
        "label": "PI-GRU (M6_iukf)",
        "short": "GRU M6",
    },
    "PI-GRU-Oracle": {
        "color": COLOR_PI_GRU,
        "dash": "dash",
        "symbol": "circle-open",
        "open_marker": True,
        "label": "PI-GRU (Oracle θ*)",
        "short": "GRU Or",
    },
    "PI-LSTM": {
        "color": COLOR_PI_LSTM,
        "dash": "solid",
        "symbol": "diamond",
        "open_marker": False,
        "label": "PI-LSTM (M6_iukf)",
        "short": "LSTM M6",
    },
    "PI-LSTM-Oracle": {
        "color": COLOR_PI_LSTM,
        "dash": "dash",
        "symbol": "diamond-open",
        "open_marker": True,
        "label": "PI-LSTM (Oracle θ*)",
        "short": "LSTM Or",
    },
}

ALL_FIVE_MODELS: Tuple[str, ...] = (
    "1-D FVM PDE",
    "PI-GRU",
    "PI-GRU-Oracle",
    "PI-LSTM",
    "PI-LSTM-Oracle",
)


# ==============================================================================
# Shared Internal Helpers (Zero Green, Pure Curves)
# ==============================================================================


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    c = str(hex_color).strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return f"rgba(71, 85, 105, {alpha:.3f})"
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


def _norm_arch(arch: str) -> str:
    tok = str(arch or "").strip().lower().replace("_", "-")
    if "gru" in tok:
        return "PI-GRU"
    if "lstm" in tok:
        return "PI-LSTM"
    return str(arch).strip()


def _resolve_archs(archs: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not archs:
        return ("PI-GRU", "PI-LSTM")
    out: List[str] = []
    for a in archs:
        na = _norm_arch(a)
        if na in ("PI-GRU", "PI-LSTM") and na not in out:
            out.append(na)
    return tuple(out) if out else ("PI-GRU", "PI-LSTM")


def _active_model_keys(
    archs: Optional[Sequence[str]],
    *,
    include_oracle: bool = True,
    include_pde: bool = True,
) -> List[str]:
    sel = _resolve_archs(archs)
    keys: List[str] = []
    if include_pde:
        keys.append("1-D FVM PDE")
    for a in sel:
        keys.append(a)
        if include_oracle:
            keys.append(f"{a}-Oracle")
    return keys


def _marker_dict(
    style: Mapping[str, Any],
    *,
    size: Union[float, Sequence[float]] = 7.0,
) -> Dict[str, Any]:
    if style.get("open_marker"):
        return dict(
            symbol=style["symbol"],
            size=size,
            color=style["color"],
            line=dict(width=1.7, color=style["color"]),
        )
    return dict(
        symbol=style["symbol"],
        size=size,
        color=style["color"],
        line=dict(width=0.9, color=COLOR_BG),
    )


def _periodic_marker_sizes(n: int, step: int = 12, size: float = 6.5) -> List[float]:
    if n <= 0:
        return []
    step_i = max(1, int(step))
    return [float(size) if (i % step_i == 0 or i == n - 1) else 0.0 for i in range(n)]


def _legend_once(seen: Set[str], key: str) -> bool:
    if key in seen:
        return False
    seen.add(key)
    return True


def _axis_ref(prefix: str, idx: int, *, domain: bool = False) -> str:
    base = prefix if idx == 1 else f"{prefix}{idx}"
    return f"{base} domain" if domain else base


def _sf(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _to_f64(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty((0,), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _trailing_mean_1d(vals: Sequence[float], window: int = 12) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    w = max(1, int(window))
    for i in range(arr.shape[0]):
        seg = arr[max(0, i - w + 1) : i + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[i] = float(np.mean(fin))
    return out


def _extract_bundle_dict(obj: Any, attr_name: str) -> Mapping[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, attr_name):
        sub = getattr(obj, attr_name)
        return sub if isinstance(sub, Mapping) else {}
    return obj if isinstance(obj, Mapping) else {}


def _smooth_kde_curve(
    samples: np.ndarray,
    x_min: float,
    x_max: float,
    n_grid: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a smooth Gaussian KDE curve over ``[x_min, x_max]`` (never a histogram)."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    xs = np.linspace(float(x_min), float(x_max), int(n_grid))
    if arr.size == 0:
        return xs, np.zeros_like(xs)
    std_v = float(np.std(arr))
    if arr.size < 2 or std_v < 1.0e-10:
        mu = float(np.mean(arr))
        bw = max(0.015, 0.02 * (x_max - x_min))
        ys = np.exp(-0.5 * ((xs - mu) / bw) ** 2) / (bw * math.sqrt(2.0 * math.pi))
        return xs, ys
    try:
        kde = gaussian_kde(arr)
        ys = kde(xs)
    except Exception:
        mu = float(np.mean(arr))
        bw = max(std_v, 0.02 * (x_max - x_min))
        ys = np.exp(-0.5 * ((xs - mu) / bw) ** 2) / (bw * math.sqrt(2.0 * math.pi))
    return xs, np.asarray(ys, dtype=np.float64)


def _compute_regression_stats(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(t)
    if not np.any(mask):
        return {
            "n": 0.0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "bias": float("nan"),
            "p95": float("nan"),
            "r2": float("nan"),
        }
    err = p[mask] - t[mask]
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((t[mask] - np.mean(t[mask])) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1.0e-12 else float("nan")
    return {
        "n": float(err.size),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "p95": float(np.percentile(np.abs(err), 95)),
        "r2": r2,
    }


def _apply_online_layout(
    fig: go.Figure,
    *,
    title: Optional[str] = None,
    height: int = 520,
    margin: Optional[Dict[str, int]] = None,
    show_legend: bool = True,
    legend_rows: int = 1,
    has_subplot_titles: bool = True,
    hovermode: str = "closest",
) -> go.Figure:
    """Apply cohesive clean white academic styling matching EDA Studio (zero green)."""
    extra_leg_px = 26 * max(legend_rows, 1) if show_legend else 0
    sub_px = 24 if has_subplot_titles else 0
    title_px = 34 if title else 12
    default_top = title_px + extra_leg_px + sub_px + 14

    computed_margin = dict(l=68, r=68, t=default_top, b=54)
    if margin:
        computed_margin.update(margin)
        if title and show_legend and "t" in margin:
            computed_margin["t"] = max(int(margin["t"]), default_top)

    plot_h = max(height - computed_margin["t"] - computed_margin["b"], 180)
    legend_y = 1.0 + ((sub_px + 8.0) / plot_h)

    def _style_axis(ax: Any) -> None:
        if ax.showline is None:
            ax.showline = True
        if ax.linecolor is None:
            ax.linecolor = COLOR_AXIS
        if ax.linewidth is None:
            ax.linewidth = 1.0
        if ax.mirror is None:
            ax.mirror = False
        if ax.ticks is None:
            ax.ticks = "outside"
        if ax.ticklen is None:
            ax.ticklen = 4
        if ax.tickwidth is None:
            ax.tickwidth = 1.0
        if ax.tickcolor is None:
            ax.tickcolor = (
                ax.tickfont.color
                if (ax.tickfont and ax.tickfont.color)
                else COLOR_AXIS
            )
        if ax.showgrid is None:
            ax.showgrid = True
        if ax.gridcolor is None:
            ax.gridcolor = COLOR_GRID
        if ax.gridwidth is None:
            ax.gridwidth = 0.75
        if ax.zeroline is None:
            ax.zeroline = False

        tf_color = (
            ax.tickfont.color if (ax.tickfont and ax.tickfont.color) else COLOR_AXIS
        )
        tf_size = ax.tickfont.size if (ax.tickfont and ax.tickfont.size) else 11
        ax.tickfont = dict(color=tf_color, size=tf_size, family=FONT_FAMILY)

        t_color = (
            ax.title.font.color
            if (ax.title and ax.title.font and ax.title.font.color)
            else COLOR_TEXT
        )
        t_size = (
            ax.title.font.size
            if (ax.title and ax.title.font and ax.title.font.size)
            else 11.5
        )
        t_standoff = (
            ax.title.standoff if (ax.title and ax.title.standoff is not None) else 8
        )
        ax.title = dict(
            text=ax.title.text if ax.title else None,
            standoff=t_standoff,
            font=dict(color=t_color, size=t_size, family=FONT_FAMILY),
        )

    fig.for_each_xaxis(_style_axis)
    fig.for_each_yaxis(_style_axis)

    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            if (
                getattr(ann, "xref", None) == "paper"
                and getattr(ann, "yref", None) == "paper"
                and getattr(ann, "yanchor", None) == "bottom"
                and getattr(ann, "showarrow", True) is False
            ):
                if getattr(ann.font, "color", None) is None:
                    ann.font = dict(size=12.5, color=COLOR_TEXT, family=FONT_FAMILY)

    clean_template = go.layout.Template(
        layout=go.Layout(
            colorway=[
                COLOR_PDE,
                COLOR_PI_GRU,
                COLOR_PI_LSTM,
                COLOR_GATE,
                COLOR_SLATE_MUTED,
            ],
            paper_bgcolor=COLOR_BG,
            plot_bgcolor=COLOR_BG,
        )
    )

    fig.update_layout(
        template=clean_template,
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        title=(
            dict(
                text=title,
                x=0.01,
                xanchor="left",
                y=0.985,
                yref="container",
                yanchor="top",
                font=dict(size=14.5, color=COLOR_TEXT, family=FONT_FAMILY),
            )
            if title
            else None
        ),
        height=int(height),
        margin=computed_margin,
        font=dict(family=FONT_FAMILY, size=11.5, color=COLOR_TEXT),
        showlegend=show_legend,
        hovermode=hovermode,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor=COLOR_SHADE_BAND,
            borderwidth=0.75,
            font=dict(size=10.8, color=COLOR_TEXT, family=FONT_FAMILY),
            itemsizing="constant",
            tracegroupgap=8,
        ),
        hoverlabel=dict(
            bgcolor=COLOR_BG,
            bordercolor=COLOR_AXIS,
            font=dict(size=11.2, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
    )
    return fig


def _empty_figure(message: str, *, title: Optional[str] = None, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=str(message),
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=COLOR_GATE, family=FONT_FAMILY),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, range=[0.0, 1.0])
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, range=[0.0, 1.0])
    return _apply_online_layout(
        fig,
        title=title,
        height=height,
        show_legend=False,
        has_subplot_titles=False,
    )


def _add_infobox(
    fig: go.Figure,
    *,
    xref: str,
    yref: str,
    x: float,
    y: float,
    text: str,
    xanchor: str = "left",
    yanchor: str = "top",
    align: str = "left",
    font_size: float = 9.5,
    monospace: bool = True,
) -> None:
    fig.add_annotation(
        text=text,
        xref=xref,
        yref=yref,
        x=float(x),
        y=float(y),
        xanchor=xanchor,
        yanchor=yanchor,
        align=align,
        showarrow=False,
        bgcolor="rgba(255, 255, 255, 0.95)",
        bordercolor=COLOR_SHADE_BAND,
        borderwidth=1.0,
        borderpad=4,
        font=dict(
            size=font_size,
            color=COLOR_TEXT,
            family="monospace" if monospace else FONT_FAMILY,
        ),
    )


def _add_secondary_sync_trace(
    fig: go.Figure,
    x_anchor: float,
    y_anchor: float,
    *,
    row: int,
    col: int,
) -> None:
    """Invisible single-point trace so Plotly renders synchronized secondary y-axis ticks."""
    fig.add_trace(
        go.Scatter(
            x=[float(x_anchor)],
            y=[float(y_anchor)],
            mode="markers",
            marker=dict(size=0.1, opacity=0.0, color=COLOR_BG),
            opacity=0.0,
            hoverinfo="skip",
            showlegend=False,
        ),
        row=row,
        col=col,
        secondary_y=True,
    )


# ==============================================================================
# 1. Telemetry & Live Causal Deployment Simulation Figure (Guided by fig_bench01)
# ==============================================================================


def build_telemetry_and_live_sim_figure(
    bundle_pack: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    snapshot: DeploymentSnapshot,
    *,
    show_pde: bool = True,
    show_1h_history: bool = True,
    show_future_truth: bool = True,
    zoom_around_cursor: bool = False,
    height: int = 1040,
) -> go.Figure:
    """Build 4-row interactive telemetry & live causal rollout figure.

    Rows:
    1. Inlet station pressure (bar abs) + Inlet mass flow Q_in (kg/s)
    2. Outlet station pressure (bar abs) + Outlet mass flow Q_out (kg/s)
    3. Trunkline pressure drop ΔP = P_in − P_out (bar) + Q_in / Q_out (kg/s)
    4. Station temperatures: Inlet T_in (K, left) & Outlet T_out (K, right)

    Highlights the causal lookback window ``[t0-12..t0]``, deployment cursor
    ``t0``, settled gate ``60h``, and active forecast trajectory vs. Raw SCADA
    and 1-D FVM PDE.
    """
    scada_df = getattr(bundle_pack, "scada_df", None)
    if scada_df is None or not isinstance(scada_df, pd.DataFrame) or scada_df.empty:
        return _empty_figure(
            "Raw SCADA telemetry is unavailable for live deployment simulation.",
            title="Live causal deployment simulation vs. Raw SCADA",
        )

    t_all = scada_df["t_h"].to_numpy(dtype=np.float64)
    p_in_all = scada_df["p_in_bar"].to_numpy(dtype=np.float64)
    p_out_all = scada_df["p_out_bar"].to_numpy(dtype=np.float64)
    dp_all = scada_df["dp_bar"].to_numpy(dtype=np.float64)
    q_in_all = scada_df["q_in_kg_s"].to_numpy(dtype=np.float64)
    q_out_all = scada_df["q_out_kg_s"].to_numpy(dtype=np.float64)
    t_in_k_all = scada_df["t_in_k"].to_numpy(dtype=np.float64)
    t_out_k_all = scada_df["t_out_k"].to_numpy(dtype=np.float64)
    t_in_c_all = (
        scada_df["t_in_c"].to_numpy(dtype=np.float64)
        if "t_in_c" in scada_df.columns
        else (t_in_k_all - 273.15)
    )
    t_out_c_all = (
        scada_df["t_out_c"].to_numpy(dtype=np.float64)
        if "t_out_c" in scada_df.columns
        else (t_out_k_all - 273.15)
    )

    p_in_pde = (
        scada_df["p_in_pde_bar"].to_numpy(dtype=np.float64)
        if "p_in_pde_bar" in scada_df.columns
        else np.full_like(p_in_all, np.nan)
    )
    p_out_pde = (
        scada_df["p_out_pde_bar"].to_numpy(dtype=np.float64)
        if "p_out_pde_bar" in scada_df.columns
        else np.full_like(p_out_all, np.nan)
    )
    dp_pde = p_in_pde - p_out_pde

    t0 = int(snapshot.t0_h)
    eff_h = int(snapshot.effective_horizon_h)
    lb_start, lb_end = snapshot.lookback_range_h
    fc_start, fc_end = snapshot.forecast_range_h
    archs = _resolve_archs(snapshot.archs)
    regime = str(snapshot.regime or "M6_iukf")

    regime_tag = {
        "M6_iukf": "M6_iukf",
        "oracle": "Oracle θ*",
        "custom": "Custom θ",
    }.get(regime, regime)

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.062,
        row_heights=[0.27, 0.27, 0.26, 0.20],
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
        ],
        subplot_titles=(
            "A. Inlet station pressure & Raw SCADA inlet mass flow (Q_in)",
            "B. Outlet station pressure & Raw SCADA outlet mass flow (Q_out)",
            "C. Trunkline pressure drop ΔP = P_in − P_out & boundary mass flows",
            "D. Station gas temperatures: Inlet T_in & Outlet T_out",
        ),
    )

    seen_legend: Set[str] = set()
    t_vis_mask = np.ones_like(t_all, dtype=bool) if show_future_truth else (t_all <= float(t0))

    # Helper to render one pressure row (Rows 1, 2, 3)
    def _add_pressure_row(
        row_idx: int,
        y_raw: np.ndarray,
        y_pde: np.ndarray,
        series_key: str,
        fc_col_prefix: str,
        y_title: str,
    ) -> None:
        # 1. Raw SCADA pressure (crisp Black)
        fig.add_trace(
            go.Scatter(
                x=t_all[t_vis_mask],
                y=y_raw[t_vis_mask],
                mode="lines",
                name="Raw SCADA",
                legendgroup="raw_scada",
                showlegend=_legend_once(seen_legend, "raw_scada"),
                line=dict(color=COLOR_SCADA, width=2.0, dash="solid"),
                hovertemplate=f"t = %{{x:.0f}} h<br>Raw SCADA {y_title}: %{{y:.3f}}<extra></extra>",
            ),
            row=row_idx,
            col=1,
            secondary_y=False,
        )

        # 2. 1-D FVM PDE continuous baseline (Black solid + periodic square markers)
        if show_pde and np.any(np.isfinite(y_pde)):
            pde_x = t_all[t_vis_mask]
            pde_y = y_pde[t_vis_mask]
            pde_sizes = _periodic_marker_sizes(pde_x.size, step=18, size=5.4)
            fig.add_trace(
                go.Scatter(
                    x=pde_x,
                    y=pde_y,
                    mode="lines+markers",
                    name="1-D FVM PDE (Actual)",
                    legendgroup="pde_actual",
                    showlegend=_legend_once(seen_legend, "pde_actual"),
                    line=dict(color=COLOR_PDE, width=1.25, dash="solid"),
                    marker=dict(
                        symbol="square",
                        size=pde_sizes,
                        color=COLOR_PDE,
                        line=dict(width=0.7, color=COLOR_BG),
                    ),
                    opacity=0.82,
                    hovertemplate=f"t = %{{x:.0f}} h<br>1-D FVM PDE: %{{y:.3f}}<extra></extra>",
                ),
                row=row_idx,
                col=1,
                secondary_y=False,
            )

        # 3. Causal 1h online history trace up to t0 (thin subtle curve)
        if show_1h_history and snapshot.live_1h_traces:
            for a in archs:
                tr = snapshot.live_1h_traces.get(a)
                if not tr or tr["t_h"].size == 0:
                    continue
                st = MODEL_SERIES_STYLES[a]
                fig.add_trace(
                    go.Scatter(
                        x=tr["t_h"],
                        y=tr[series_key],
                        mode="lines",
                        name=f"{a} causal 1h history (≤ t₀)",
                        legendgroup=f"hist1h_{a}",
                        showlegend=_legend_once(seen_legend, f"hist1h_{a}"),
                        line=dict(color=st["color"], width=1.25, dash="solid"),
                        opacity=0.52,
                        hovertemplate=(
                            f"<b>{a} 1h causal</b><br>t = %{{x:.0f}} h | %{{y:.3f}} bar<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                    secondary_y=False,
                )

        # 4. Active live rollout trajectory over [t0, t0+1 .. t0+eff_h] anchored at P(t0)
        if eff_h > 0 and isinstance(snapshot.forecast_df, pd.DataFrame) and not snapshot.forecast_df.empty:
            t_fc = snapshot.forecast_df["t_h"].to_numpy(dtype=np.float64)
            t_fc_anc = np.concatenate([[float(t0)], t_fc])
            y0_anc = float(y_raw[min(t0, y_raw.size - 1)])

            for a in archs:
                slug = "pi_gru" if a == "PI-GRU" else "pi_lstm"
                col_name = f"{fc_col_prefix}_{slug}_bar"
                if col_name not in snapshot.forecast_df.columns:
                    continue
                y_fc = snapshot.forecast_df[col_name].to_numpy(dtype=np.float64)
                if not np.any(np.isfinite(y_fc)):
                    continue
                y_fc_anc = np.concatenate([[y0_anc], y_fc])

                if regime == "oracle":
                    st = MODEL_SERIES_STYLES[f"{a}-Oracle"]
                    dash_fc = "dash"
                elif regime == "custom":
                    st = dict(MODEL_SERIES_STYLES[a])
                    dash_fc = "dashdot"
                else:
                    st = MODEL_SERIES_STYLES[a]
                    dash_fc = "solid"

                m_step = 1 if eff_h <= 24 else 12
                m_sizes = _periodic_marker_sizes(t_fc_anc.size, step=m_step, size=6.8)
                fig.add_trace(
                    go.Scatter(
                        x=t_fc_anc,
                        y=y_fc_anc,
                        mode="lines+markers",
                        name=f"{a} ({regime_tag} · {eff_h}h forecast)",
                        legendgroup=f"fc_{a}_{regime}",
                        showlegend=_legend_once(seen_legend, f"fc_{a}_{regime}"),
                        line=dict(color=st["color"], width=2.6, dash=dash_fc),
                        marker=_marker_dict(st, size=m_sizes),
                        hovertemplate=(
                            f"<b>{a} ({regime_tag})</b><br>"
                            "t = %{x:.0f} h<br>"
                            f"{y_title}: %{{y:.3f}} bar<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                    secondary_y=False,
                )

    # Row 1: Inlet P + Q_in
    fig.add_trace(
        go.Scatter(
            x=t_all,
            y=q_in_all,
            mode="lines",
            name="Raw SCADA Q_in (right)",
            legendgroup="q_in",
            showlegend=_legend_once(seen_legend, "q_in"),
            line=dict(color=COLOR_SLATE_MUTED, width=1.1, dash="solid"),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(COLOR_SLATE_LIGHT, 0.13),
            hovertemplate="t = %{x:.0f} h<br>Inlet Q_in: %{y:.2f} kg/s<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    _add_pressure_row(1, p_in_all, p_in_pde, "p_in_bar", "p_in", "Inlet P (bar abs)")

    # Row 2: Outlet P + Q_out
    fig.add_trace(
        go.Scatter(
            x=t_all,
            y=q_out_all,
            mode="lines",
            name="Raw SCADA Q_out (right)",
            legendgroup="q_out",
            showlegend=_legend_once(seen_legend, "q_out"),
            line=dict(color=COLOR_GATE, width=1.1, dash="dot"),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(COLOR_SLATE_LIGHT, 0.11),
            hovertemplate="t = %{x:.0f} h<br>Outlet Q_out: %{y:.2f} kg/s<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    _add_pressure_row(2, p_out_all, p_out_pde, "p_out_bar", "p_out", "Outlet P (bar abs)")

    # Row 3: Delta P + Q_in / Q_out
    fig.add_trace(
        go.Scatter(
            x=t_all,
            y=q_in_all,
            mode="lines",
            name="Raw SCADA Q_in (right)",
            legendgroup="q_in",
            showlegend=False,
            line=dict(color=COLOR_SLATE_MUTED, width=1.05, dash="solid"),
            opacity=0.72,
            hovertemplate="t = %{x:.0f} h<br>Inlet Q_in: %{y:.2f} kg/s<extra></extra>",
        ),
        row=3,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=t_all,
            y=q_out_all,
            mode="lines",
            name="Raw SCADA Q_out (right)",
            legendgroup="q_out",
            showlegend=False,
            line=dict(color=COLOR_GATE, width=1.05, dash="dot"),
            opacity=0.78,
            hovertemplate="t = %{x:.0f} h<br>Outlet Q_out: %{y:.2f} kg/s<extra></extra>",
        ),
        row=3,
        col=1,
        secondary_y=True,
    )
    _add_pressure_row(3, dp_all, dp_pde, "dp_bar", "dp", "ΔP (bar)")

    # Row 4: Inlet T_in (left, Black solid) & Outlet T_out (right, Slate dashed)
    fig.add_trace(
        go.Scatter(
            x=t_all,
            y=t_in_k_all,
            customdata=t_in_c_all,
            mode="lines",
            name="Inlet T_in (K, left)",
            legendgroup="t_in",
            showlegend=_legend_once(seen_legend, "t_in"),
            line=dict(color=COLOR_SCADA, width=1.8, dash="solid"),
            hovertemplate="t = %{x:.0f} h<br>Inlet T_in: %{y:.2f} K (%{customdata:.1f} °C)<extra></extra>",
        ),
        row=4,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_all,
            y=t_out_k_all,
            customdata=t_out_c_all,
            mode="lines",
            name="Outlet T_out (K, right)",
            legendgroup="t_out",
            showlegend=_legend_once(seen_legend, "t_out"),
            line=dict(color=COLOR_GATE, width=1.7, dash="dash"),
            hovertemplate="t = %{x:.0f} h<br>Outlet T_out: %{y:.2f} K (%{customdata:.1f} °C)<extra></extra>",
        ),
        row=4,
        col=1,
        secondary_y=True,
    )

    # Shaded causal lookback [t0-12..t0], forecast span [t0..t0+h], cursor t0, and Settled Gate 60h
    for r_i in range(1, 5):
        if lb_end > lb_start:
            fig.add_vrect(
                x0=float(lb_start),
                x1=float(lb_end),
                fillcolor=_hex_to_rgba(COLOR_GATE, 0.14),
                line_width=0,
                layer="below",
                row=r_i,
                col=1,
            )
        if eff_h > 0 and fc_end >= fc_start:
            fig.add_vrect(
                x0=float(t0),
                x1=float(fc_end),
                fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.42),
                line_width=0,
                layer="below",
                row=r_i,
                col=1,
            )
        fig.add_vline(
            x=float(SETTLED_GATE_H),
            line=dict(color=COLOR_GATE, width=1.15, dash="dash"),
            row=r_i,
            col=1,
        )
        fig.add_vline(
            x=float(t0),
            line=dict(color=COLOR_SCADA, width=1.8, dash="dashdot"),
            row=r_i,
            col=1,
        )

    # Top-panel landmark labels
    fig.add_annotation(
        x=float(SETTLED_GATE_H),
        y=1.0,
        xref="x",
        yref="y domain",
        text="Settled gate (60h)",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        xshift=4,
        yshift=-3,
        font=dict(size=9.5, color=COLOR_GATE, family=FONT_FAMILY),
        bgcolor="rgba(255,255,255,0.88)",
    )
    fig.add_annotation(
        x=float(t0),
        y=1.0,
        xref="x",
        yref="y domain",
        text=f"Cursor t₀={t0}h (lookback [{lb_start}..{lb_end}h])",
        showarrow=False,
        xanchor="left" if t0 < 245 else "right",
        yanchor="top",
        xshift=5 if t0 < 245 else -5,
        yshift=-22,
        font=dict(size=9.5, color=COLOR_SCADA, family=FONT_FAMILY),
        bgcolor="rgba(255,255,255,0.92)",
        bordercolor=COLOR_SCADA,
        borderwidth=0.75,
        borderpad=2.5,
    )

    # Axis labels & clean ranges
    x_lo = 0.0
    x_hi = float(np.nanmax(t_all)) if t_all.size > 0 else 370.0
    if zoom_around_cursor:
        x_lo = max(0.0, float(lb_start) - 12.0)
        x_hi = min(x_hi, float(t0 + max(eff_h, 24)) + 12.0)

    fig.update_xaxes(range=[x_lo, x_hi])
    fig.update_xaxes(title_text="Deployment time t (hours)", row=4, col=1)

    fig.update_yaxes(title_text="Inlet P (bar abs)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Inlet Q_in (kg/s)",
        range=[30.0, 170.0],
        showgrid=False,
        tickfont=dict(color=COLOR_SLATE_MUTED),
        title_font=dict(color=COLOR_SLATE_MUTED),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Outlet P (bar abs)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Outlet Q_out (kg/s)",
        range=[104.0, 124.0],
        showgrid=False,
        tickfont=dict(color=COLOR_GATE),
        title_font=dict(color=COLOR_GATE),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="ΔP (bar)", row=3, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Mass flow Q (kg/s)",
        range=[30.0, 170.0],
        showgrid=False,
        tickfont=dict(color=COLOR_SLATE_MUTED),
        title_font=dict(color=COLOR_SLATE_MUTED),
        row=3,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Inlet T_in (K)", row=4, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Outlet T_out (K)",
        showgrid=False,
        tickfont=dict(color=COLOR_GATE),
        title_font=dict(color=COLOR_GATE),
        row=4,
        col=1,
        secondary_y=True,
    )

    return _apply_online_layout(
        fig,
        title=f"Online telemetry & causal {eff_h}h forecast at t₀ = {t0}h ({regime_tag}) vs. Raw SCADA",
        height=height,
        show_legend=True,
        legend_rows=2,
        has_subplot_titles=True,
        hovermode="x unified",
    )


# ==============================================================================
# 2. Settled Horizon Pressure RMSE (bar) & MAPE (%) Figure (fig_bench05 A & B)
# ==============================================================================


def build_horizon_rmse_mape_figure(
    bundle_pack_or_mc: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    *,
    archs: Optional[Sequence[str]] = None,
    include_oracle: bool = True,
    include_pde: bool = True,
    active_horizon_h: Optional[int] = None,
    height: int = 490,
) -> go.Figure:
    """Build side-by-side Settled Pressure RMSE (bar) and MAPE (%) across 1h..168h."""
    mc = _extract_bundle_dict(bundle_pack_or_mc, "mass_cons_bundle")
    pde = mc.get("pde_continuous") if isinstance(mc, Mapping) else None
    models = mc.get("models") if isinstance(mc, Mapping) else None
    if not isinstance(models, Mapping) or not models:
        return _empty_figure(
            "Mass conservation & horizon MAPE benchmark bundle is unavailable.",
            title="Settled multi-horizon pressure RMSE & MAPE vs. Raw SCADA",
        )

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.09,
        subplot_titles=(
            "A. Settled pressure RMSE (bar) vs. Raw SCADA",
            "B. Settled pressure MAPE (%) vs. Raw SCADA",
        ),
    )

    active_keys = _active_model_keys(
        archs, include_oracle=include_oracle, include_pde=include_pde
    )
    max_rmse = 0.0
    max_mape = 0.0

    # Landmark vertical dotted lines at 1h, 24h, 168h
    for col_i in (1, 2):
        for mh in (1, 24, 168):
            is_active = active_horizon_h is not None and int(active_horizon_h) == mh
            fig.add_vline(
                x=float(mh),
                line=dict(
                    color=COLOR_GATE if is_active else COLOR_SHADE_BAND,
                    width=1.5 if is_active else 1.0,
                    dash="dash" if is_active else "dot",
                ),
                row=1,
                col=col_i,
            )

    for mk in active_keys:
        if mk == "1-D FVM PDE":
            if not isinstance(pde, Mapping):
                continue
            hs = _to_f64(pde.get("horizons_h"))
            ys_rmse = _to_f64(pde.get("horizon_lead_rmse_bar"))
            ys_mape = _to_f64(pde.get("horizon_lead_mape_pct"))
        else:
            mdoc = models.get(mk)
            if not isinstance(mdoc, Mapping):
                continue
            hs = _to_f64(mdoc.get("horizons_h"))
            ys_rmse = _to_f64(mdoc.get("horizon_lead_rmse_bar"))
            ys_mape = _to_f64(mdoc.get("horizon_lead_mape_pct"))

        if hs.size == 0 or ys_rmse.size != hs.size or ys_mape.size != hs.size:
            continue

        max_rmse = max(max_rmse, float(np.nanmax(ys_rmse)))
        max_mape = max(max_mape, float(np.nanmax(ys_mape)))

        st = MODEL_SERIES_STYLES[mk]
        lw = 1.75 if st["open_marker"] else 2.2
        ms = 7.0 if st["open_marker"] else 7.4

        fig.add_trace(
            go.Scatter(
                x=hs,
                y=ys_rmse,
                customdata=ys_mape,
                mode="lines+markers",
                name=st["label"],
                legendgroup=mk,
                showlegend=True,
                line=dict(color=st["color"], width=lw, dash=st["dash"]),
                marker=_marker_dict(st, size=ms),
                hovertemplate=(
                    f"<b>{st['label']}</b><br>"
                    "Lead h = %{x:.0f} h<br>"
                    "RMSE = %{y:.4f} bar<br>"
                    "MAPE = %{customdata:.4f}%<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=hs,
                y=ys_mape,
                customdata=ys_rmse,
                mode="lines+markers",
                name=st["label"],
                legendgroup=mk,
                showlegend=False,
                line=dict(color=st["color"], width=lw, dash=st["dash"]),
                marker=_marker_dict(st, size=ms),
                hovertemplate=(
                    f"<b>{st['label']}</b><br>"
                    "Lead h = %{x:.0f} h<br>"
                    "MAPE = %{y:.4f}%<br>"
                    "RMSE = %{customdata:.4f} bar<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    # Compact settled summary callouts (matching fig_bench05 Panels A & B)
    if (
        isinstance(pde, Mapping)
        and "PI-LSTM" in models
        and "PI-GRU" in models
        and "PI-LSTM-Oracle" in models
        and "PI-GRU-Oracle" in models
    ):
        lstm_s = models["PI-LSTM"]["settled_summary"]
        lstm_or_s = models["PI-LSTM-Oracle"]["settled_summary"]
        gru_s = models["PI-GRU"]["settled_summary"]
        gru_or_s = models["PI-GRU-Oracle"]["settled_summary"]
        pde_r = _to_f64(pde.get("horizon_lead_rmse_bar"))
        pde_m = _to_f64(pde.get("horizon_lead_mape_pct"))
        if pde_r.size >= 4 and pde_m.size >= 4:
            box_a = (
                "<b>Settled RMSE (bar)</b><br>"
                "Horiz    LSTM  L-Or   GRU  G-Or   PDE<br>"
                f"1h Led  {lstm_s['lead_1h_rmse_bar']:.3f} {lstm_or_s['lead_1h_rmse_bar']:.3f} "
                f"{gru_s['lead_1h_rmse_bar']:.3f} {gru_or_s['lead_1h_rmse_bar']:.3f} {pde_r[0]:.3f}<br>"
                f"24h Led {lstm_s['lead_24h_rmse_bar']:.3f} {lstm_or_s['lead_24h_rmse_bar']:.3f} "
                f"{gru_s['lead_24h_rmse_bar']:.3f} {gru_or_s['lead_24h_rmse_bar']:.3f} {pde_r[3]:.3f}<br>"
                f"168 Rol {lstm_s['roll_168h_rmse_bar']:.3f} {lstm_or_s['roll_168h_rmse_bar']:.3f} "
                f"{gru_s['roll_168h_rmse_bar']:.3f} {gru_or_s['roll_168h_rmse_bar']:.3f} {_sf(pde.get('roll_168h_rmse_bar')):.3f}<br>"
                f"168 Led {lstm_s['lead_168h_rmse_bar']:.3f} {lstm_or_s['lead_168h_rmse_bar']:.3f} "
                f"{gru_s['lead_168h_rmse_bar']:.3f} {gru_or_s['lead_168h_rmse_bar']:.3f} {pde_r[-1]:.3f}"
            )
            box_b = (
                "<b>Settled MAPE (%)</b><br>"
                "Horiz    LSTM  L-Or   GRU  G-Or   PDE<br>"
                f"1h Led  {lstm_s['lead_1h_mape_pct']:.3f} {lstm_or_s['lead_1h_mape_pct']:.3f} "
                f"{gru_s['lead_1h_mape_pct']:.3f} {gru_or_s['lead_1h_mape_pct']:.3f} {pde_m[0]:.3f}<br>"
                f"24h Led {lstm_s['lead_24h_mape_pct']:.3f} {lstm_or_s['lead_24h_mape_pct']:.3f} "
                f"{gru_s['lead_24h_mape_pct']:.3f} {gru_or_s['lead_24h_mape_pct']:.3f} {pde_m[3]:.3f}<br>"
                f"168 Rol {lstm_s['roll_168h_mape_pct']:.3f} {lstm_or_s['roll_168h_mape_pct']:.3f} "
                f"{gru_s['roll_168h_mape_pct']:.3f} {gru_or_s['roll_168h_mape_pct']:.3f} {_sf(pde.get('roll_168h_mape_pct')):.3f}<br>"
                f"168 Led {lstm_s['lead_168h_mape_pct']:.3f} {lstm_or_s['lead_168h_mape_pct']:.3f} "
                f"{gru_s['lead_168h_mape_pct']:.3f} {gru_or_s['lead_168h_mape_pct']:.3f} {pde_m[-1]:.3f}"
            )
            _add_infobox(fig, xref="x domain", yref="y domain", x=0.02, y=0.97, text=box_a, font_size=8.8)
            _add_infobox(fig, xref="x2 domain", yref="y2 domain", x=0.02, y=0.97, text=box_b, font_size=8.8)

    for col_i in (1, 2):
        fig.update_xaxes(
            title_text="Forecast lead horizon h (hours)",
            tickvals=[1, 24, 48, 72, 120, 168],
            range=[-6.0, 178.0],
            row=1,
            col=col_i,
        )
    fig.update_yaxes(
        title_text="Pressure RMSE vs. Raw SCADA (bar)",
        range=[0.0, max(0.20, max_rmse * 1.24)],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Pressure MAPE vs. Raw SCADA (%)",
        range=[0.0, max(0.25, max_mape * 1.24)],
        row=1,
        col=2,
    )

    return _apply_online_layout(
        fig,
        title="Settled multi-horizon pressure RMSE & MAPE vs. Raw SCADA (1-D PDE, M6_iukf solid, Oracle θ* dashed)",
        height=height,
        margin=dict(l=64, r=28),
        show_legend=True,
        legend_rows=1,
        has_subplot_titles=True,
        hovermode="x unified",
    )


# ==============================================================================
# 3. Residual KDE & Deployment-Time 168h Rolling MAPE Figure (fig_bench05 C & D)
# ==============================================================================


def build_residual_kde_and_deployment_mape_figure(
    bundle_pack_or_mc: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    *,
    archs: Optional[Sequence[str]] = None,
    include_oracle: bool = True,
    include_pde: bool = True,
    residual_horizon: str = "roll_168h",
    cursor_t0_h: Optional[int] = None,
    height: int = 490,
) -> go.Figure:
    """Build decluttered 5-curve Settled Residual KDE (bar) + Deployment-Time 168h Rolling MAPE (%)."""
    mc = _extract_bundle_dict(bundle_pack_or_mc, "mass_cons_bundle")
    pde = mc.get("pde_continuous") if isinstance(mc, Mapping) else None
    models = mc.get("models") if isinstance(mc, Mapping) else None
    if not isinstance(models, Mapping) or not models:
        return _empty_figure(
            "Residual distribution and deployment MAPE bundle is unavailable.",
            title="Settled pressure residual KDE & deployment-time 168h rolling MAPE",
        )

    res_key = str(residual_horizon or "roll_168h").strip()
    if res_key not in ("lead_1h", "lead_24h", "roll_168h", "lead_168h"):
        res_key = "roll_168h"

    res_title_map = {
        "lead_1h": "1h lead",
        "lead_24h": "24h lead",
        "roll_168h": "168h rolling",
        "lead_168h": "168h lead",
    }
    xlim_kde = (-0.50, 0.50) if res_key in ("lead_1h", "lead_24h") else (-1.15, 1.15)
    grid_lo, grid_hi = (xlim_kde[0] - 0.10, xlim_kde[1] + 0.10)

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.09,
        subplot_titles=(
            f"A. Settled {res_title_map[res_key]} pressure residual density (Gaussian KDE)",
            "B. Deployment-time 168h rolling MAPE (%) vs. origin t₀",
        ),
    )

    active_keys = _active_model_keys(
        archs, include_oracle=include_oracle, include_pde=include_pde
    )

    # Panel A landmarks: ±0.25 bar neutral band + zero line
    fig.add_vrect(
        x0=-0.25,
        x1=0.25,
        fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.45),
        line_width=0,
        layer="below",
        row=1,
        col=1,
    )
    fig.add_vline(
        x=0.0,
        line=dict(color=COLOR_GATE, width=1.1, dash="dot"),
        row=1,
        col=1,
    )

    # Panel B landmarks: pre-settled shading + Settled Gate (60h) + optional live cursor
    fig.add_vrect(
        x0=6.0,
        x1=float(SETTLED_GATE_H),
        fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.42),
        line_width=0,
        layer="below",
        row=1,
        col=2,
    )
    fig.add_vline(
        x=float(SETTLED_GATE_H),
        line=dict(color=COLOR_GATE, width=1.25, dash="dash"),
        row=1,
        col=2,
    )
    if cursor_t0_h is not None and 12 <= int(cursor_t0_h) <= 202:
        fig.add_vline(
            x=float(cursor_t0_h),
            line=dict(color=COLOR_SCADA, width=1.6, dash="dashdot"),
            row=1,
            col=2,
        )

    sigma_lines: List[str] = [f"<b>{res_title_map[res_key]} residual σ (bar)</b>"]
    max_kde_y = 0.0
    max_mape_y = 0.0
    seen_legend: Set[str] = set()

    for mk in active_keys:
        st = MODEL_SERIES_STYLES[mk]
        is_oracle = bool(st["open_marker"])

        # --- Panel A: Smooth Gaussian KDE curve ---
        if mk == "1-D FVM PDE":
            if not isinstance(pde, Mapping):
                continue
            r_raw = (
                pde.get("residuals_bar_settled")
                if res_key in ("lead_1h", "lead_24h")
                else pde.get("residuals_168h_roll_bar_settled")
            )
            samples = _to_f64(r_raw)
            t0_arr = _to_f64(pde.get("t0_168h"))
            mape_arr = _to_f64(pde.get("mape_168h_roll_pct"))
        else:
            mdoc = models.get(mk)
            if not isinstance(mdoc, Mapping):
                continue
            samples = _to_f64((mdoc.get("residuals_bar_settled") or {}).get(res_key))
            dtl = mdoc.get("deployment_timeline") or {}
            t0_arr = _to_f64(dtl.get("t0_168h"))
            mape_arr = _to_f64(dtl.get("mape_168h_roll_pct"))

        if samples.size > 0:
            xs, ys = _smooth_kde_curve(samples, grid_lo, grid_hi, n_grid=300)
            max_kde_y = max(max_kde_y, float(np.nanmax(ys)))
            mu_v = float(np.nanmean(samples))
            sd_v = float(np.nanstd(samples))
            sigma_lines.append(f"{st['short']:7s}: σ={sd_v:.3f} (μ={mu_v:+.3f})")

            fill_mode = None
            fill_col = None
            if mk == "1-D FVM PDE":
                fill_mode = "tozeroy"
                fill_col = _hex_to_rgba(COLOR_PDE, 0.09)
            elif not is_oracle:
                fill_mode = "tozeroy"
                fill_col = _hex_to_rgba(st["color"], 0.06)

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=st["label"],
                    legendgroup=mk,
                    showlegend=_legend_once(seen_legend, mk),
                    line=dict(
                        color=st["color"],
                        width=1.65 if is_oracle else 2.2,
                        dash=st["dash"],
                    ),
                    fill=fill_mode,
                    fillcolor=fill_col,
                    hovertemplate=(
                        f"<b>{st['label']}</b><br>"
                        "Residual = %{x:+.3f} bar<br>"
                        "KDE density = %{y:.3f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

        # --- Panel B: Deployment-time 168h rolling MAPE (%) vs. t0 ---
        if t0_arr.size > 0 and mape_arr.size == t0_arr.size:
            max_mape_y = max(max_mape_y, float(np.nanmax(mape_arr)))
            fig.add_trace(
                go.Scatter(
                    x=t0_arr,
                    y=mape_arr,
                    mode="lines+markers",
                    name=st["label"],
                    legendgroup=mk,
                    showlegend=_legend_once(seen_legend, mk),
                    line=dict(
                        color=st["color"],
                        width=1.65 if is_oracle else 2.15,
                        dash=st["dash"],
                    ),
                    marker=_marker_dict(st, size=6.2 if is_oracle else 6.6),
                    hovertemplate=(
                        f"<b>{st['label']}</b><br>"
                        "Origin t₀ = %{x:.0f} h<br>"
                        "168h rolling MAPE = %{y:.4f}%<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )

    if len(sigma_lines) > 1:
        _add_infobox(
            fig,
            xref="x domain",
            yref="y domain",
            x=0.02,
            y=0.97,
            text="<br>".join(sigma_lines),
            font_size=8.9,
        )

    fig.add_annotation(
        x=float(SETTLED_GATE_H) + 3.0,
        y=max(1.52, max_mape_y * 0.72),
        xref="x2",
        yref="y2",
        text="Settled gate<br>(t₀ ≥ 60h)",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(size=9.5, color=COLOR_GATE, family=FONT_FAMILY),
        bgcolor="rgba(255,255,255,0.88)",
    )
    _add_infobox(
        fig,
        xref="x2 domain",
        yref="y2 domain",
        x=0.98,
        y=0.97,
        xanchor="right",
        align="right",
        text=(
            "Matched [t₀+1..t₀+168h] windows<br>"
            "M6_iukf converges to Oracle θ*<br>"
            "& 1-D PDE floor after t₀ ≈ 156h"
        ),
        font_size=9.0,
        monospace=False,
    )

    fig.update_xaxes(
        title_text=f"{res_title_map[res_key].capitalize()} residual (Pred − Raw SCADA, bar)",
        range=[xlim_kde[0], xlim_kde[1]],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Smooth density (KDE)",
        range=[0.0, max(0.5, max_kde_y * 1.18)],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Forecast origin t₀ (hours; each window = 168h)",
        tickvals=[12, 36, 60, 84, 108, 132, 156, 180, 202],
        range=[6.0, 210.0],
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title_text="168h rolling MAPE vs. Raw SCADA (%)",
        range=[0.0, max(2.22, max_mape_y * 1.15)],
        row=1,
        col=2,
    )

    return _apply_online_layout(
        fig,
        title="Settled residual density (KDE) & deployment-time 168h rolling MAPE vs. Raw SCADA",
        height=height,
        margin=dict(l=64, r=28),
        show_legend=True,
        legend_rows=1,
        has_subplot_titles=True,
        hovermode="closest",
    )


# ==============================================================================
# 4. Interactive 1:1 Parity Grid Figure (Guided by fig_bench02)
# ==============================================================================


def _add_parity_bands_and_identity(
    fig: go.Figure,
    lo: float,
    hi: float,
    *,
    band_bar: float,
    row: int,
    col: int,
    seen_legend: Set[str],
) -> None:
    g = np.array([lo, hi], dtype=np.float64)
    outer = 2.0 * float(band_bar)
    inner = float(band_bar)

    # Outer ±0.50 bar band (closed polygon)
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([g, g[::-1]]),
            y=np.concatenate([g - outer, (g + outer)[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.55),
            line=dict(width=0.0),
            mode="lines",
            name=f"±{outer:.2f} bar band",
            legendgroup="band_outer",
            showlegend=_legend_once(seen_legend, "band_outer"),
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    # Inner ±0.25 bar band (closed polygon)
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([g, g[::-1]]),
            y=np.concatenate([g - inner, (g + inner)[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(COLOR_SHADE_BAND, 0.52),
            line=dict(width=0.0),
            mode="lines",
            name=f"±{inner:.2f} bar band",
            legendgroup="band_inner",
            showlegend=_legend_once(seen_legend, "band_inner"),
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    # 1:1 Identity line (crisp Black dashed)
    fig.add_trace(
        go.Scatter(
            x=g,
            y=g,
            mode="lines",
            name="1:1 identity",
            legendgroup="identity",
            showlegend=_legend_once(seen_legend, "identity"),
            line=dict(color=COLOR_SCADA, width=1.4, dash="dash"),
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )


def build_parity_grid_figure(
    bundle_pack_or_parity: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    *,
    archs: Optional[Sequence[str]] = None,
    horizons: Sequence[str] = ("1h", "24h", "168h"),
    include_pde: bool = True,
    include_dp_panel: bool = True,
    band_bar: float = 0.25,
    height: Optional[int] = None,
) -> go.Figure:
    """Build interactive 1:1 parity grid vs. Raw SCADA (1h, 24h, 168h, 1-D PDE, ΔP)."""
    pb = _extract_bundle_dict(bundle_pack_or_parity, "parity_bundle")
    sc = pb.get("scada_raw") if isinstance(pb, Mapping) else None
    pde = pb.get("pde_continuous") if isinstance(pb, Mapping) else None
    models = pb.get("models") if isinstance(pb, Mapping) else None
    if not isinstance(sc, Mapping) or not isinstance(models, Mapping):
        return _empty_figure(
            "Parity benchmark bundle is unavailable.",
            title="1:1 parity plots vs. Raw SCADA pressure telemetry",
        )

    sel_archs = _resolve_archs(archs)
    p_in_raw = _to_f64(sc.get("p_in_bar"))
    p_out_raw = _to_f64(sc.get("p_out_bar"))
    dp_raw = p_in_raw - p_out_raw

    panel_specs: List[Dict[str, Any]] = []
    hz_norm = [str(h).strip().lower() for h in (horizons or ("1h", "24h", "168h"))]

    for hz in hz_norm:
        for a in sel_archs:
            m_doc = (models.get(a) or {}).get("M6_iukf")
            if not isinstance(m_doc, Mapping):
                continue
            m_metrics = m_doc.get("metrics_vs_raw_scada") or {}
            if hz in ("1h", "live_1h"):
                t_1h = np.asarray(m_doc.get("t_1h") or [], dtype=np.int64)
                mask = t_1h >= (SETTLED_GATE_H + 1)
                if not np.any(mask):
                    continue
                x_in = p_in_raw[t_1h[mask]]
                y_in = _to_f64(m_doc.get("p_in_1h"))[mask]
                x_out = p_out_raw[t_1h[mask]]
                y_out = _to_f64(m_doc.get("p_out_1h"))[mask]
                stats = (m_metrics.get("live_1h_settled") or {}).get("overall")
                panel_specs.append(
                    {
                        "kind": "endpoints",
                        "title": f"{a} (M6_iukf · 1h live) vs. Raw SCADA",
                        "x_in": x_in,
                        "y_in": y_in,
                        "x_out": x_out,
                        "y_out": y_out,
                        "stats": stats,
                    }
                )
            elif hz in ("24h", "lead_24h"):
                x_in = _to_f64(m_doc.get("p_in_24h_raw"))
                y_in = _to_f64(m_doc.get("p_in_24h_pred"))
                x_out = _to_f64(m_doc.get("p_out_24h_raw"))
                y_out = _to_f64(m_doc.get("p_out_24h_pred"))
                if x_in.size == 0:
                    continue
                stats = (m_metrics.get("lead_24h_settled") or {}).get("overall")
                panel_specs.append(
                    {
                        "kind": "endpoints",
                        "title": f"{a} (M6_iukf · 24h lead) vs. Raw SCADA",
                        "x_in": x_in,
                        "y_in": y_in,
                        "x_out": x_out,
                        "y_out": y_out,
                        "stats": stats,
                    }
                )
            elif hz in ("168h", "roll_168h", "rolling_168h"):
                x_in = _to_f64(m_doc.get("p_in_168_raw"))
                y_in = _to_f64(m_doc.get("p_in_168_pred"))
                x_out = _to_f64(m_doc.get("p_out_168_raw"))
                y_out = _to_f64(m_doc.get("p_out_168_pred"))
                if x_in.size == 0:
                    continue
                stats = (m_metrics.get("rolling_168h_settled") or {}).get("overall")
                panel_specs.append(
                    {
                        "kind": "endpoints",
                        "title": f"{a} (M6_iukf · 168h rolling) vs. Raw SCADA",
                        "x_in": x_in,
                        "y_in": y_in,
                        "x_out": x_out,
                        "y_out": y_out,
                        "stats": stats,
                    }
                )

    if include_pde and isinstance(pde, Mapping):
        p_in_pde = _to_f64(pde.get("p_in_bar"))
        p_out_pde = _to_f64(pde.get("p_out_bar"))
        if p_in_pde.size > (SETTLED_GATE_H + 1) and p_in_raw.size >= p_in_pde.size:
            idx = np.arange(SETTLED_GATE_H + 1, p_in_pde.size)
            panel_specs.append(
                {
                    "kind": "endpoints",
                    "title": "1-D FVM PDE (Continuous) vs. Raw SCADA",
                    "x_in": p_in_raw[idx],
                    "y_in": p_in_pde[idx],
                    "x_out": p_out_raw[idx],
                    "y_out": p_out_pde[idx],
                    "stats": (pde.get("metrics_vs_raw_scada_settled") or {}).get("overall"),
                }
            )

    if include_dp_panel and sel_archs:
        dp_series: List[Tuple[str, np.ndarray, np.ndarray, Optional[Mapping[str, Any]]]] = []
        for a in sel_archs:
            m_doc = (models.get(a) or {}).get("M6_iukf")
            if not isinstance(m_doc, Mapping) or not m_doc.get("t_1h"):
                continue
            t_1h = np.asarray(m_doc["t_1h"], dtype=np.int64)
            mask = t_1h >= (SETTLED_GATE_H + 1)
            if not np.any(mask):
                continue
            dp_pred = _to_f64(m_doc["p_in_1h"])[mask] - _to_f64(m_doc["p_out_1h"])[mask]
            dp_obs = dp_raw[t_1h[mask]]
            dp_stats = ((m_doc.get("metrics_vs_raw_scada") or {}).get("live_1h_settled") or {}).get("dP")
            dp_series.append((a, dp_obs, dp_pred, dp_stats))
        if dp_series:
            panel_specs.append(
                {
                    "kind": "dp",
                    "title": "Trunkline ΔP parity (1h settled) vs. Raw SCADA",
                    "series": dp_series,
                }
            )

    if not panel_specs:
        return _empty_figure(
            "No parity series matched the selected architectures and horizons.",
            title="1:1 parity plots vs. Raw SCADA pressure telemetry",
        )

    n_panels = len(panel_specs)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(math.ceil(n_panels / float(n_cols)))
    panel_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    subtitles = [f"{panel_letters[i]}. {spec['title']}" for i, spec in enumerate(panel_specs)]
    while len(subtitles) < n_rows * n_cols:
        subtitles.append("")

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        horizontal_spacing=0.085,
        vertical_spacing=min(0.11, 0.24 / max(n_rows, 1)),
        subplot_titles=subtitles,
    )

    seen_legend: Set[str] = set()
    for p_idx, spec in enumerate(panel_specs):
        r_i = (p_idx // n_cols) + 1
        c_i = (p_idx % n_cols) + 1
        axis_idx = (r_i - 1) * n_cols + c_i

        if spec["kind"] == "endpoints":
            x_in, y_in = spec["x_in"], spec["y_in"]
            x_out, y_out = spec["x_out"], spec["y_out"]
            all_v = np.concatenate([x_in, y_in, x_out, y_out])
            fin_v = all_v[np.isfinite(all_v)]
            lo = float(np.min(fin_v))
            hi = float(np.max(fin_v))
            pad = max(0.35, 0.05 * (hi - lo))
            lo_b, hi_b = lo - pad, hi + pad

            _add_parity_bands_and_identity(
                fig, lo_b, hi_b, band_bar=band_bar, row=r_i, col=c_i, seen_legend=seen_legend
            )

            fig.add_trace(
                go.Scatter(
                    x=x_in,
                    y=y_in,
                    customdata=y_in - x_in,
                    mode="markers",
                    name="Inlet station",
                    legendgroup="inlet_station",
                    showlegend=_legend_once(seen_legend, "inlet_station"),
                    marker=dict(
                        symbol="circle",
                        size=5.4,
                        color=COLOR_PI_GRU,
                        opacity=0.68,
                        line=dict(width=0.45, color=COLOR_BG),
                    ),
                    hovertemplate=(
                        "<b>Inlet station</b><br>"
                        "Raw SCADA: %{x:.3f} bar<br>"
                        "Predicted: %{y:.3f} bar<br>"
                        "Residual: %{customdata:+.4f} bar<extra></extra>"
                    ),
                ),
                row=r_i,
                col=c_i,
            )
            fig.add_trace(
                go.Scatter(
                    x=x_out,
                    y=y_out,
                    customdata=y_out - x_out,
                    mode="markers",
                    name="Outlet station",
                    legendgroup="outlet_station",
                    showlegend=_legend_once(seen_legend, "outlet_station"),
                    marker=dict(
                        symbol="diamond",
                        size=5.4,
                        color=COLOR_PI_LSTM,
                        opacity=0.68,
                        line=dict(width=0.45, color=COLOR_BG),
                    ),
                    hovertemplate=(
                        "<b>Outlet station</b><br>"
                        "Raw SCADA: %{x:.3f} bar<br>"
                        "Predicted: %{y:.3f} bar<br>"
                        "Residual: %{customdata:+.4f} bar<extra></extra>"
                    ),
                ),
                row=r_i,
                col=c_i,
            )

            stats = spec.get("stats")
            if not isinstance(stats, Mapping):
                stats = _compute_regression_stats(
                    np.concatenate([y_in, y_out]), np.concatenate([x_in, x_out])
                )
            box_txt = (
                f"RMSE = {_sf(stats.get('rmse')):.4f} bar<br>"
                f"MAE  = {_sf(stats.get('mae')):.4f} bar<br>"
                f"Bias = {_sf(stats.get('bias')):+.4f} bar<br>"
                f"P95  = {_sf(stats.get('p95')):.4f} bar<br>"
                f"R²   = {_sf(stats.get('r2')):.5f} (n={int(_sf(stats.get('n'), 0.0))})"
            )
            _add_infobox(
                fig,
                xref=_axis_ref("x", axis_idx, domain=True),
                yref=_axis_ref("y", axis_idx, domain=True),
                x=0.03,
                y=0.97,
                text=box_txt,
                font_size=8.8,
            )

            fig.update_xaxes(
                title_text="Raw SCADA pressure (bar abs)",
                range=[lo_b, hi_b],
                row=r_i,
                col=c_i,
            )
            fig.update_yaxes(
                title_text="Predicted pressure (bar abs)",
                range=[lo_b, hi_b],
                scaleanchor=_axis_ref("x", axis_idx),
                scaleratio=1.0,
                row=r_i,
                col=c_i,
            )

        else:
            # Trunkline ΔP parity panel
            all_vals: List[np.ndarray] = []
            for _, obs, pred, _ in spec["series"]:
                all_vals.extend([obs, pred])
            fin_v = np.concatenate(all_vals)
            fin_v = fin_v[np.isfinite(fin_v)]
            lo = float(np.min(fin_v))
            hi = float(np.max(fin_v))
            pad = max(0.25, 0.06 * (hi - lo))
            lo_b, hi_b = lo - pad, hi + pad

            _add_parity_bands_and_identity(
                fig, lo_b, hi_b, band_bar=band_bar, row=r_i, col=c_i, seen_legend=seen_legend
            )

            dp_box_lines: List[str] = []
            for arch_name, dp_obs, dp_pred, dp_st in spec["series"]:
                st = MODEL_SERIES_STYLES[arch_name]
                fig.add_trace(
                    go.Scatter(
                        x=dp_obs,
                        y=dp_pred,
                        customdata=dp_pred - dp_obs,
                        mode="markers",
                        name=f"{st['label']} (ΔP)",
                        legendgroup=f"dp_{arch_name}",
                        showlegend=_legend_once(seen_legend, f"dp_{arch_name}"),
                        marker=dict(
                            symbol=st["symbol"],
                            size=5.6,
                            color=st["color"],
                            opacity=0.68,
                            line=dict(width=0.45, color=COLOR_BG),
                        ),
                        hovertemplate=(
                            f"<b>{st['label']} ΔP</b><br>"
                            "Raw SCADA ΔP: %{x:.3f} bar<br>"
                            "Predicted ΔP: %{y:.3f} bar<br>"
                            "Residual: %{customdata:+.4f} bar<extra></extra>"
                        ),
                    ),
                    row=r_i,
                    col=c_i,
                )
                stat_d = (
                    dp_st if isinstance(dp_st, Mapping) else _compute_regression_stats(dp_pred, dp_obs)
                )
                dp_box_lines.append(
                    f"{arch_name:7s} ΔP: RMSE={_sf(stat_d.get('rmse')):.4f} | "
                    f"R²={_sf(stat_d.get('r2')):.4f} | Bias={_sf(stat_d.get('bias')):+.4f}"
                )

            _add_infobox(
                fig,
                xref=_axis_ref("x", axis_idx, domain=True),
                yref=_axis_ref("y", axis_idx, domain=True),
                x=0.03,
                y=0.97,
                text="<br>".join(dp_box_lines),
                font_size=8.6,
            )
            fig.update_xaxes(
                title_text="Raw SCADA ΔP = P_in − P_out (bar)",
                range=[lo_b, hi_b],
                row=r_i,
                col=c_i,
            )
            fig.update_yaxes(
                title_text="Predicted ΔP (bar)",
                range=[lo_b, hi_b],
                scaleanchor=_axis_ref("x", axis_idx),
                scaleratio=1.0,
                row=r_i,
                col=c_i,
            )

    fig_height = int(height) if height is not None else max(430, 355 * n_rows + 90)
    return _apply_online_layout(
        fig,
        title="1:1 parity plots vs. Raw SCADA pressure telemetry (settled deployment t ≥ 61h)",
        height=fig_height,
        margin=dict(l=64, r=32),
        show_legend=True,
        legend_rows=1,
        has_subplot_titles=True,
        hovermode="closest",
    )


# ==============================================================================
# 5. Parameter Convergence & Linepack MAPE (%) Overlay Figure (fig_bench04)
# ==============================================================================


def build_param_convergence_and_linepack_mape_figure(
    bundle_pack_or_ts: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    *,
    archs: Optional[Sequence[str]] = None,
    cursor_t0_h: Optional[int] = None,
    custom_theta: Optional[Mapping[str, float]] = None,
    show_uncertainty_bands: bool = False,
    height: int = 1040,
) -> go.Figure:
    """Build 4-row parameter convergence figure overlaid with Linepack MAPE (%) & RMSE stability.

    Left axis (Cobalt Blue PI-GRU, Crimson Red PI-LSTM, Black dotted PDE Ref):
    - Row 1: Capacitance factor ``k_c(t)``
    - Row 2: Inlet meter drift ``ε_drift(t)`` (kg/s)
    - Row 3: Effective roughness multiplier ``α_ε(t)``
    - Row 4: Normalized joint error ``||Δθ(t)||_2``

    Right axis (Black solid / Cool Slate dash-dot with light `#E2E8F0` shading):
    - Rows 1 & 3: 1h Linepack MAPE (%) (12h causal trailing mean)
    - Row 2: Rolling 168h (7-day) Linepack MAPE (%)
    - Row 4: 168h & 24h Pressure RMSE (bar) deployment-time stability
    """
    ts = _extract_bundle_dict(bundle_pack_or_ts, "timeseries_bundle")
    models = ts.get("models") if isinstance(ts, Mapping) else None
    ref = ts.get("pde_reference") if isinstance(ts, Mapping) else None
    sc_ts = ts.get("scada") if isinstance(ts, Mapping) else None
    if not isinstance(models, Mapping) or not models:
        return _empty_figure(
            "Online parameter convergence & linepack MAPE bundle is unavailable.",
            title="Online parameter convergence vs. linepack MAPE (%) & stability",
        )

    sel_archs = [a for a in _resolve_archs(archs) if a in models and "M6_iukf" in (models.get(a) or {})]
    if not sel_archs:
        return _empty_figure(
            "Selected architectures are missing from timeseries_bundle.json.",
            title="Online parameter convergence vs. linepack MAPE (%) & stability",
        )

    ref_alpha = _sf((ref or {}).get("alpha_eps"), 1.000137)
    ref_kc = _sf((ref or {}).get("k_c"), 0.921482)
    ref_drift = _sf((ref or {}).get("eps_drift_kg_s"), 1.605457)
    lp_pde_all = _to_f64((sc_ts or {}).get("lp_pde_t"))

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.068,
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
        ],
        subplot_titles=(
            "A. Capacitance factor k_c(t) vs. 1h linepack MAPE (%, 12h trailing mean)",
            "B. Inlet meter drift ε_drift(t) vs. rolling 168h (7-day) linepack MAPE (%)",
            "C. Effective roughness multiplier α_ε(t) vs. 1h linepack MAPE (%, 12h trailing mean)",
            "D. Joint parameter convergence ||Δθ(t)||_2 vs. 24h & 168h pressure RMSE (bar)",
        ),
    )

    # Extract per-arch M6_iukf series
    m6_data: Dict[str, Dict[str, Any]] = {}
    for a in sel_archs:
        m6 = models[a]["M6_iukf"]
        ptl = m6["param_timeline"]
        h1 = m6["hourly_1h"]
        h24 = m6["horizon_24h"]
        r168 = m6["rolling_168h"]

        t_1h = np.asarray(h1["t_h"], dtype=np.int64)
        if "lp_1h_ape_pct" in h1 and h1["lp_1h_ape_pct"]:
            lp_ape = _to_f64(h1["lp_1h_ape_pct"])
        elif lp_pde_all.size > int(np.max(t_1h)):
            lp_ape = np.abs(_to_f64(h1["lp_1h_err_t"])) / lp_pde_all[t_1h] * 100.0
        else:
            lp_ape = np.full(t_1h.size, np.nan)

        m6_data[a] = {
            "t_param": _to_f64(ptl["t_h"]),
            "k_c": _to_f64(ptl["k_c"]),
            "kc_std": _to_f64(ptl.get("kc_std")),
            "eps_drift": _to_f64(ptl["eps_drift"]),
            "drift_std": _to_f64(ptl.get("drift_std")),
            "alpha_eps": _to_f64(ptl["alpha_eps"]),
            "alpha_std": _to_f64(ptl.get("alpha_std")),
            "norm_theta_err": _to_f64(ptl["norm_theta_err"]),
            "t_1h": t_1h.astype(np.float64),
            "lp_1h_mape": _trailing_mean_1d(lp_ape, window=12),
            "t_168": _to_f64(r168["t0_h"]),
            "lp_168_mape": _to_f64(r168.get("lp_168h_mape_pct")),
            "p_168_rmse": _to_f64(r168.get("p_168h_rmse")),
            "t_24": _to_f64(h24["t0_h"]),
            "p_24_rmse": _to_f64(h24.get("p_24h_rmse")),
        }

    # Primary right-axis architecture (prefer PI-LSTM when available to match fig_bench04)
    primary_r = "PI-LSTM" if "PI-LSTM" in m6_data else sel_archs[0]
    secondary_r = [a for a in sel_archs if a != primary_r]
    seen_legend: Set[str] = set()

    def _add_1h_lp_mape_right(row_idx: int) -> None:
        pr = m6_data[primary_r]
        fig.add_trace(
            go.Scatter(
                x=pr["t_1h"],
                y=pr["lp_1h_mape"],
                mode="lines",
                name=f"{primary_r} 1h LP MAPE (right)",
                legendgroup=f"lp1h_{primary_r}",
                showlegend=_legend_once(seen_legend, f"lp1h_{primary_r}"),
                line=dict(color=COLOR_PDE, width=1.45, dash="solid"),
                fill="tozeroy",
                fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.50),
                hovertemplate=(
                    f"<b>{primary_r} 1h LP MAPE</b><br>t = %{{x:.0f}} h | %{{y:.3f}}%<extra></extra>"
                ),
            ),
            row=row_idx,
            col=1,
            secondary_y=True,
        )
        for alt in secondary_r:
            ad = m6_data[alt]
            fig.add_trace(
                go.Scatter(
                    x=ad["t_1h"],
                    y=ad["lp_1h_mape"],
                    mode="lines",
                    name=f"{alt} 1h LP MAPE (right)",
                    legendgroup=f"lp1h_{alt}",
                    showlegend=_legend_once(seen_legend, f"lp1h_{alt}"),
                    line=dict(color=COLOR_GATE, width=1.35, dash="dashdot"),
                    hovertemplate=(
                        f"<b>{alt} 1h LP MAPE</b><br>t = %{{x:.0f}} h | %{{y:.3f}}%<extra></extra>"
                    ),
                ),
                row=row_idx,
                col=1,
                secondary_y=True,
            )

    def _add_param_traces(
        row_idx: int,
        field_key: str,
        std_key: Optional[str],
        unit_str: str,
        ref_val: Optional[float],
        custom_key: Optional[str],
    ) -> None:
        if ref_val is not None and math.isfinite(ref_val):
            fig.add_hline(
                y=float(ref_val),
                line=dict(color=COLOR_PDE, width=1.35, dash="dot"),
                row=row_idx,
                col=1,
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    name="1-D FVM PDE reference θ*",
                    legendgroup="pde_ref_theta",
                    showlegend=_legend_once(seen_legend, "pde_ref_theta"),
                    line=dict(color=COLOR_PDE, width=1.5, dash="dot"),
                ),
                row=row_idx,
                col=1,
                secondary_y=False,
            )

        for a in sel_archs:
            ad = m6_data[a]
            st = MODEL_SERIES_STYLES[a]
            tp = ad["t_param"]
            yp = ad[field_key]

            if show_uncertainty_bands and std_key and ad[std_key].size == yp.size:
                sd = ad[std_key]
                fig.add_trace(
                    go.Scatter(
                        x=np.concatenate([tp, tp[::-1]]),
                        y=np.concatenate([yp + sd, (yp - sd)[::-1]]),
                        fill="toself",
                        fillcolor=_hex_to_rgba(st["color"], 0.11),
                        line=dict(width=0.0),
                        mode="lines",
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row_idx,
                    col=1,
                    secondary_y=False,
                )

            fig.add_trace(
                go.Scatter(
                    x=tp,
                    y=yp,
                    mode="lines+markers",
                    name=st["label"],
                    legendgroup=f"param_{a}",
                    showlegend=_legend_once(seen_legend, f"param_{a}"),
                    line=dict(color=st["color"], width=2.2, dash="solid"),
                    marker=_marker_dict(st, size=6.2),
                    hovertemplate=(
                        f"<b>{st['label']}</b><br>"
                        "t = %{x:.0f} h<br>"
                        f"{field_key} = %{{y:.4f}}{unit_str}<extra></extra>"
                    ),
                ),
                row=row_idx,
                col=1,
                secondary_y=False,
            )

        if custom_theta and custom_key and custom_key in custom_theta:
            cv = _sf(custom_theta.get(custom_key))
            if math.isfinite(cv):
                cx = float(cursor_t0_h) if cursor_t0_h is not None else 180.0
                fig.add_trace(
                    go.Scatter(
                        x=[cx],
                        y=[cv],
                        mode="markers",
                        name="Custom what-if θ",
                        legendgroup="custom_theta",
                        showlegend=_legend_once(seen_legend, "custom_theta"),
                        marker=dict(
                            symbol="star",
                            size=11,
                            color=COLOR_SCADA,
                            line=dict(width=1.0, color=COLOR_BG),
                        ),
                        hovertemplate=(
                            f"<b>Custom what-if</b><br>t₀ = {cx:.0f} h<br>"
                            f"{custom_key} = {cv:.4f}{unit_str}<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                    secondary_y=False,
                )

    # Row 1: k_c(t) + 1h LP MAPE
    _add_1h_lp_mape_right(1)
    _add_param_traces(1, "k_c", "kc_std", "", ref_kc, "k_c")

    # Row 2: eps_drift(t) + 168h Rolling LP MAPE
    pr = m6_data[primary_r]
    fig.add_trace(
        go.Scatter(
            x=pr["t_168"],
            y=pr["lp_168_mape"],
            mode="lines+markers",
            name=f"{primary_r} 168h LP MAPE (right)",
            legendgroup=f"lp168_{primary_r}",
            showlegend=_legend_once(seen_legend, f"lp168_{primary_r}"),
            line=dict(color=COLOR_PDE, width=1.5, dash="solid"),
            marker=dict(symbol="square", size=5.2, color=COLOR_PDE),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.50),
            hovertemplate=(
                f"<b>{primary_r} 168h LP MAPE</b><br>t₀ = %{{x:.0f}} h | %{{y:.3f}}%<extra></extra>"
            ),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    for alt in secondary_r:
        ad = m6_data[alt]
        fig.add_trace(
            go.Scatter(
                x=ad["t_168"],
                y=ad["lp_168_mape"],
                mode="lines+markers",
                name=f"{alt} 168h LP MAPE (right)",
                legendgroup=f"lp168_{alt}",
                showlegend=_legend_once(seen_legend, f"lp168_{alt}"),
                line=dict(color=COLOR_GATE, width=1.4, dash="dashdot"),
                marker=dict(symbol="triangle-up", size=5.4, color=COLOR_GATE),
                hovertemplate=(
                    f"<b>{alt} 168h LP MAPE</b><br>t₀ = %{{x:.0f}} h | %{{y:.3f}}%<extra></extra>"
                ),
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
    _add_param_traces(2, "eps_drift", "drift_std", " kg/s", ref_drift, "eps_drift_kg_s")

    # Row 3: alpha_eps(t) + 1h LP MAPE
    _add_1h_lp_mape_right(3)
    _add_param_traces(3, "alpha_eps", "alpha_std", "", ref_alpha, "alpha_eps")

    # Row 4: ||Delta theta||_2 + 168h & 24h Pressure RMSE
    fig.add_trace(
        go.Scatter(
            x=pr["t_168"],
            y=pr["p_168_rmse"],
            mode="lines+markers",
            name=f"{primary_r} 168h P RMSE (right)",
            legendgroup="p168_rmse_right",
            showlegend=_legend_once(seen_legend, "p168_rmse_right"),
            line=dict(color=COLOR_PDE, width=1.5, dash="solid"),
            marker=dict(symbol="square", size=5.2, color=COLOR_PDE),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(COLOR_SHADE_LIGHT, 0.50),
            hovertemplate=(
                f"<b>{primary_r} 168h P RMSE</b><br>t₀ = %{{x:.0f}} h | %{{y:.4f}} bar<extra></extra>"
            ),
        ),
        row=4,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=pr["t_24"],
            y=pr["p_24_rmse"],
            mode="lines",
            name=f"{primary_r} 24h P RMSE (right)",
            legendgroup="p24_rmse_right",
            showlegend=_legend_once(seen_legend, "p24_rmse_right"),
            line=dict(color=COLOR_GATE, width=1.3, dash="dashdot"),
            hovertemplate=(
                f"<b>{primary_r} 24h P RMSE</b><br>t₀ = %{{x:.0f}} h | %{{y:.4f}} bar<extra></extra>"
            ),
        ),
        row=4,
        col=1,
        secondary_y=True,
    )
    _add_param_traces(4, "norm_theta_err", None, "", None, None)

    # Settled gate (60h) + optional cursor line across all 4 rows
    for r_i in range(1, 5):
        fig.add_vline(
            x=float(SETTLED_GATE_H),
            line=dict(color=COLOR_GATE, width=1.2, dash="dash"),
            row=r_i,
            col=1,
        )
        if cursor_t0_h is not None:
            fig.add_vline(
                x=float(cursor_t0_h),
                line=dict(color=COLOR_SCADA, width=1.6, dash="dashdot"),
                row=r_i,
                col=1,
            )

    fig.add_annotation(
        x=float(SETTLED_GATE_H) + 3.0,
        y=0.995,
        xref="x",
        yref="y",
        text="Settled gate (60h)",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(size=9.5, color=COLOR_GATE, family=FONT_FAMILY),
        bgcolor="rgba(255,255,255,0.88)",
    )

    fig.update_xaxes(range=[0.0, 372.0])
    fig.update_xaxes(title_text="Online deployment time t (hours)", row=4, col=1)

    fig.update_yaxes(title_text="Capacitance k_c", range=[0.835, 1.005], row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="1h linepack MAPE (%)",
        range=[0.0, 12.5],
        showgrid=False,
        tickfont=dict(color=COLOR_PDE),
        title_font=dict(color=COLOR_PDE),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Inlet drift ε_drift (kg/s)", range=[0.55, 2.60], row=2, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="168h linepack MAPE (%)",
        range=[0.0, 12.5],
        showgrid=False,
        tickfont=dict(color=COLOR_PDE),
        title_font=dict(color=COLOR_PDE),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Roughness α_ε", range=[0.90, 1.20], row=3, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="1h linepack MAPE (%)",
        range=[0.0, 12.5],
        showgrid=False,
        tickfont=dict(color=COLOR_PDE),
        title_font=dict(color=COLOR_PDE),
        row=3,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Norm. error ||Δθ||_2", range=[0.0, 0.62], row=4, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Pressure RMSE (bar)",
        range=[0.0, 1.60],
        showgrid=False,
        tickfont=dict(color=COLOR_PDE),
        title_font=dict(color=COLOR_PDE),
        row=4,
        col=1,
        secondary_y=True,
    )

    return _apply_online_layout(
        fig,
        title="Conditioned physical parameters vs. linepack MAPE (%) & deployment-time stability",
        height=height,
        show_legend=True,
        legend_rows=2,
        has_subplot_titles=True,
        hovermode="x unified",
    )


# ==============================================================================
# 6. Barotropic Mass Conservation Figure (Guided by fig_bench05 E & F)
# ==============================================================================


def build_mass_conservation_figure(
    bundle_pack_or_mc: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    *,
    archs: Optional[Sequence[str]] = None,
    include_oracle: bool = True,
    include_pde: bool = True,
    live_rollouts: Optional[Mapping[str, LiveRolloutResult]] = None,
    height: int = 760,
) -> go.Figure:
    """Build 2-row barotropic FVM mass conservation figure (hourly & cumulative closure).

    Row 1: Hourly continuity RMS ``r_mass(h)`` in ``t/h`` (left) & ``kg/s`` (right)
    Row 2: Cumulative closure RMS ``|∫ r_mass dt|`` in ``tonnes`` (left) &
           ``% of settled inventory`` (right)

    Enforces a lifted ``y=0`` lower margin (``-8%`` of ymax), periodic square
    markers on the Black 1-D FVM PDE line, direct arrow callouts, and an
    optional overlay of live/custom rollout barotropic residuals.
    """
    mc = _extract_bundle_dict(bundle_pack_or_mc, "mass_cons_bundle")
    pde = mc.get("pde_continuous") if isinstance(mc, Mapping) else None
    models = mc.get("models") if isinstance(mc, Mapping) else None
    if not isinstance(models, Mapping) or not models:
        return _empty_figure(
            "Barotropic mass conservation benchmark bundle is unavailable.",
            title="Barotropic FVM mass conservation: 1-D PDE vs. surrogates",
        )

    mean_inv_t = _sf(mc.get("settled_mean_inventory_t"), DEFAULT_MEAN_INVENTORY_T)
    n_win = int(_sf(mc.get("n_settled_168h_windows"), 13.0))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": True}],
        ],
        subplot_titles=(
            f"A. Hourly barotropic continuity RMS r_mass(h) over 168h horizon (W={n_win} settled rollouts)",
            f"B. Cumulative mass balance closure RMS |∫ r_mass dt| over 168h (settled mean inventory = {mean_inv_t:,.0f} t)",
        ),
    )

    active_keys = _active_model_keys(
        archs, include_oracle=include_oracle, include_pde=include_pde
    )

    # Zero reference line on both panels
    for r_i in (1, 2):
        fig.add_hline(
            y=0.0,
            line=dict(color=COLOR_SHADE_BAND, width=1.0, dash="solid"),
            row=r_i,
            col=1,
            secondary_y=False,
        )

    max_hr = 0.0
    max_cum = 0.0
    pde_mc_stat: Optional[Mapping[str, Any]] = None
    pde_h_arr = np.empty((0,), dtype=np.float64)
    pde_hr_arr = np.empty((0,), dtype=np.float64)
    pde_cum_arr = np.empty((0,), dtype=np.float64)

    for mk in active_keys:
        if mk == "1-D FVM PDE":
            if not isinstance(pde, Mapping):
                continue
            mc_stat = pde.get("mass_conservation_168h_settled")
            pde_mc_stat = mc_stat if isinstance(mc_stat, Mapping) else None
        else:
            mdoc = models.get(mk)
            if not isinstance(mdoc, Mapping):
                continue
            mc_stat = mdoc.get("mass_conservation_168h_settled")

        if not isinstance(mc_stat, Mapping):
            continue

        h_arr = _to_f64(mc_stat.get("lead_h"))
        hr_arr = _to_f64(mc_stat.get("hourly_rms_by_h_th"))
        cum_arr = _to_f64(mc_stat.get("cum_rms_by_h_t"))
        if h_arr.size == 0 or hr_arr.size != h_arr.size or cum_arr.size != h_arr.size:
            continue

        max_hr = max(max_hr, float(np.nanmax(hr_arr)))
        max_cum = max(max_cum, float(np.nanmax(cum_arr)))

        st = MODEL_SERIES_STYLES[mk]
        is_pde = mk == "1-D FVM PDE"
        is_oracle = bool(st["open_marker"])

        if is_pde:
            pde_h_arr = h_arr
            pde_hr_arr = hr_arr
            pde_cum_arr = cum_arr
            mode_tr = "lines+markers"
            m_cfg: Optional[Dict[str, Any]] = _marker_dict(
                st, size=_periodic_marker_sizes(h_arr.size, step=12, size=6.6)
            )
            lw = 2.4
            op = 1.0
        else:
            mode_tr = "lines"
            m_cfg = None
            lw = 1.55 if is_oracle else 2.1
            op = 0.88 if is_oracle else 1.0

        fig.add_trace(
            go.Scatter(
                x=h_arr,
                y=hr_arr,
                customdata=hr_arr / 3.6,
                mode=mode_tr,
                name=st["label"],
                legendgroup=mk,
                showlegend=True,
                line=dict(color=st["color"], width=lw, dash=st["dash"]),
                marker=m_cfg,
                opacity=op,
                hovertemplate=(
                    f"<b>{st['label']}</b><br>"
                    "Lead h = %{x:.0f} h<br>"
                    "Hourly RMS = %{y:.3f} t/h (%{customdata:.3f} kg/s)<extra></extra>"
                ),
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=h_arr,
                y=cum_arr,
                customdata=(cum_arr / max(mean_inv_t, 1.0)) * 100.0,
                mode=mode_tr,
                name=st["label"],
                legendgroup=mk,
                showlegend=False,
                line=dict(color=st["color"], width=lw, dash=st["dash"]),
                marker=m_cfg,
                opacity=op,
                hovertemplate=(
                    f"<b>{st['label']}</b><br>"
                    "Lead h = %{x:.0f} h<br>"
                    "Cumulative RMS = %{y:.3f} t (%{customdata:.4f}% inv)<extra></extra>"
                ),
            ),
            row=2,
            col=1,
            secondary_y=False,
        )

    # Optional live-rollout barotropic mass conservation overlay
    if live_rollouts:
        for arch_k, lr in live_rollouts.items():
            if lr is None or not getattr(lr, "ok", False):
                continue
            lh = _to_f64(getattr(lr, "lead_mc_h", None))
            rm_th = np.abs(_to_f64(getattr(lr, "r_mass_th", None)))
            cm_t = np.abs(_to_f64(getattr(lr, "cum_mass_t", None)))
            if lh.size == 0 or rm_th.size != lh.size or cm_t.size != lh.size:
                continue

            max_hr = max(max_hr, float(np.nanmax(rm_th)))
            max_cum = max(max_cum, float(np.nanmax(cm_t)))
            na = _norm_arch(arch_k)
            st = MODEL_SERIES_STYLES.get(na, MODEL_SERIES_STYLES["PI-GRU"])
            reg_str = str(getattr(lr, "regime", "live"))
            t0_str = int(getattr(lr, "t0_h", 0))
            live_lbl = f"Live {na} ({reg_str}, t₀={t0_str}h)"
            m_step = 1 if lh.size <= 24 else 12
            m_sizes = _periodic_marker_sizes(lh.size, step=m_step, size=5.8)

            fig.add_trace(
                go.Scatter(
                    x=lh,
                    y=rm_th,
                    customdata=rm_th / 3.6,
                    mode="lines+markers",
                    name=live_lbl,
                    legendgroup=f"live_mc_{na}",
                    showlegend=True,
                    line=dict(color=st["color"], width=1.8, dash="dot"),
                    marker=_marker_dict(st, size=m_sizes),
                    hovertemplate=(
                        f"<b>{live_lbl}</b><br>"
                        "Lead h = %{x:.0f} h<br>"
                        "|r_mass| = %{y:.3f} t/h (%{customdata:.3f} kg/s)<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=lh,
                    y=cm_t,
                    customdata=(cm_t / max(mean_inv_t, 1.0)) * 100.0,
                    mode="lines+markers",
                    name=live_lbl,
                    legendgroup=f"live_mc_{na}",
                    showlegend=False,
                    line=dict(color=st["color"], width=1.8, dash="dot"),
                    marker=_marker_dict(st, size=m_sizes),
                    hovertemplate=(
                        f"<b>{live_lbl}</b><br>"
                        "Lead h = %{x:.0f} h<br>"
                        "|Cumulative| = %{y:.3f} t (%{customdata:.4f}% inv)<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
                secondary_y=False,
            )

    # Lifted y=0 lower margin (-8% of ymax) so Black PDE baseline stands unmistakably clear
    ylim_e = max(5.0, max_hr * 1.24)
    ylo_e = -0.08 * ylim_e
    ylim_f = max(5.0, max_cum * 1.24)
    ylo_f = -0.08 * ylim_f

    # Sync secondary y-axes (kg/s and % of inventory) with invisible anchor traces
    _add_secondary_sync_trace(fig, 1.0, 0.0, row=1, col=1)
    _add_secondary_sync_trace(fig, 1.0, 0.0, row=2, col=1)

    # Direct arrow callouts pointing to the crisp Black PDE baseline
    if pde_mc_stat is not None and pde_h_arr.size > 0:
        idx_e = min(107, pde_hr_arr.size - 1)
        idx_f = min(113, pde_cum_arr.size - 1)
        fig.add_annotation(
            x=float(pde_h_arr[idx_e]),
            y=float(pde_hr_arr[idx_e]),
            xref="x",
            yref="y",
            ax=float(pde_h_arr[idx_e]),
            ay=float(min(ylim_e * 0.56, max(ylim_e * 0.34, 10.0))),
            axref="x",
            ayref="y",
            text=(
                f"<b>1-D FVM PDE</b> ({_sf(pde_mc_stat.get('hourly_rms_th')):.3f} t/h · "
                f"{_sf(pde_mc_stat.get('hourly_rms_kg_s')):.3f} kg/s)"
            ),
            showarrow=True,
            arrowhead=2,
            arrowsize=1.0,
            arrowwidth=1.4,
            arrowcolor=COLOR_PDE,
            bgcolor=COLOR_BG,
            bordercolor=COLOR_PDE,
            borderwidth=1.0,
            borderpad=3.5,
            font=dict(size=9.5, color=COLOR_PDE, family=FONT_FAMILY),
        )
        fig.add_annotation(
            x=float(pde_h_arr[idx_f]),
            y=float(pde_cum_arr[idx_f]),
            xref="x2",
            yref="y3",
            ax=float(pde_h_arr[idx_f]),
            ay=float(min(ylim_f * 0.40, max(ylim_f * 0.22, 6.0))),
            axref="x2",
            ayref="y3",
            text=(
                f"<b>1-D FVM PDE</b> (Max {_sf(pde_mc_stat.get('mean_max_abs_cum_t')):.2f} t · "
                f"{_sf(pde_mc_stat.get('mean_max_abs_cum_pct_inv')):.4f}%)"
            ),
            showarrow=True,
            arrowhead=2,
            arrowsize=1.0,
            arrowwidth=1.4,
            arrowcolor=COLOR_PDE,
            bgcolor=COLOR_BG,
            bordercolor=COLOR_PDE,
            borderwidth=1.0,
            borderpad=3.5,
            font=dict(size=9.5, color=COLOR_PDE, family=FONT_FAMILY),
        )

    # Compact summary callout ribbons (matching fig_bench05 Panels E & F)
    if (
        pde_mc_stat is not None
        and "PI-GRU" in models
        and "PI-GRU-Oracle" in models
        and "PI-LSTM" in models
        and "PI-LSTM-Oracle" in models
    ):
        mc_g = models["PI-GRU"]["mass_conservation_168h_settled"]
        mc_go = models["PI-GRU-Oracle"]["mass_conservation_168h_settled"]
        mc_l = models["PI-LSTM"]["mass_conservation_168h_settled"]
        mc_lo = models["PI-LSTM-Oracle"]["mass_conservation_168h_settled"]
        _add_infobox(
            fig,
            xref="x domain",
            yref="y domain",
            x=0.99,
            y=0.96,
            xanchor="right",
            align="right",
            text=(
                f"Hourly RMS (t/h | kg/s) — PDE: {pde_mc_stat['hourly_rms_th']:.3f} | "
                f"{pde_mc_stat['hourly_rms_kg_s']:.3f}  ·  "
                f"LSTM M6/Or: {mc_l['hourly_rms_th']:.2f}/{mc_lo['hourly_rms_th']:.2f} "
                f"({mc_l['hourly_rms_kg_s']:.2f}/{mc_lo['hourly_rms_kg_s']:.2f})  ·  "
                f"GRU M6/Or: {mc_g['hourly_rms_th']:.2f}/{mc_go['hourly_rms_th']:.2f} "
                f"({mc_g['hourly_rms_kg_s']:.2f}/{mc_go['hourly_rms_kg_s']:.2f})"
            ),
            font_size=9.0,
            monospace=False,
        )
        _add_infobox(
            fig,
            xref="x2 domain",
            yref="y3 domain",
            x=0.015,
            y=0.96,
            xanchor="left",
            align="left",
            text=(
                f"168h Mean |C| (% inv) — PDE: {pde_mc_stat['final_168h_mean_abs_cum_t']:.2f} t "
                f"({pde_mc_stat['final_168h_mean_abs_cum_pct_inv']:.4f}%)  ·  "
                f"GRU M6/Or: {mc_g['final_168h_mean_abs_cum_t']:.1f}/{mc_go['final_168h_mean_abs_cum_t']:.1f} t "
                f"({mc_g['final_168h_mean_abs_cum_pct_inv']:.2f}%/{mc_go['final_168h_mean_abs_cum_pct_inv']:.2f}%)  ·  "
                f"LSTM M6/Or: {mc_l['final_168h_mean_abs_cum_t']:.1f}/{mc_lo['final_168h_mean_abs_cum_t']:.1f} t "
                f"({mc_l['final_168h_mean_abs_cum_pct_inv']:.2f}%/{mc_lo['final_168h_mean_abs_cum_pct_inv']:.2f}%)"
            ),
            font_size=9.0,
            monospace=False,
        )

    fig.update_xaxes(range=[1.0, 167.0], tickvals=[1, 24, 48, 72, 96, 120, 144, 167])
    fig.update_xaxes(
        title_text="Forecast horizon hour h within settled 168h (7-day) rollout",
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text="Hourly continuity RMS (t/h)",
        range=[ylo_e, ylim_e],
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Flow imbalance (kg/s)",
        range=[ylo_e / 3.6, ylim_e / 3.6],
        showgrid=False,
        tickfont=dict(color=COLOR_PDE),
        title_font=dict(color=COLOR_PDE),
        row=1,
        col=1,
        secondary_y=True,
    )

    fig.update_yaxes(
        title_text="Cumulative mass RMS (tonnes)",
        range=[ylo_f, ylim_f],
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="% of linepack inventory",
        range=[(ylo_f / max(mean_inv_t, 1.0)) * 100.0, (ylim_f / max(mean_inv_t, 1.0)) * 100.0],
        showgrid=False,
        tickfont=dict(color=COLOR_PDE),
        title_font=dict(color=COLOR_PDE),
        row=2,
        col=1,
        secondary_y=True,
    )

    return _apply_online_layout(
        fig,
        title="Barotropic FVM mass conservation: 1-D PDE vs. online (M6_iukf) & oracle (θ*) surrogates",
        height=height,
        show_legend=True,
        legend_rows=2 if live_rollouts else 1,
        has_subplot_titles=True,
        hovermode="x unified",
    )


# ==============================================================================
# Accessible Plain-Text Takeaway Helpers (for Streamlit alt= keyword)
# ==============================================================================


def build_telemetry_alt_text(snapshot: DeploymentSnapshot) -> str:
    """Return a concise plain-text takeaway for ``st.plotly_chart(..., alt=...)``."""
    t0 = int(snapshot.t0_h)
    eff_h = int(snapshot.effective_horizon_h)
    regime = str(snapshot.regime or "M6_iukf")
    archs_txt = " and ".join(_resolve_archs(snapshot.archs))
    parts: List[str] = []
    per_arch = (snapshot.live_kpis or {}).get("per_arch") or {}
    for a in _resolve_archs(snapshot.archs):
        r = _sf((per_arch.get(a) or {}).get("window_rmse_bar"))
        if math.isfinite(r):
            parts.append(f"{a} {r:.3f} bar RMSE")
    kpi_note = (f" achieving {', '.join(parts)} against Raw SCADA" if parts else "")
    return (
        f"Inlet and outlet pressures, pressure drop, mass flows, and gas temperatures across 371 hours "
        f"with a {eff_h}-hour causal {regime} forecast for {archs_txt} launched from hour {t0}{kpi_note}."
    )


def build_horizon_rmse_mape_alt_text(
    bundle_pack_or_mc: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
) -> str:
    """Return a plain-text takeaway for the settled multi-horizon RMSE and MAPE figure."""
    mc = _extract_bundle_dict(bundle_pack_or_mc, "mass_cons_bundle")
    models = (mc.get("models") or {}) if isinstance(mc, Mapping) else {}
    lstm_1h = _sf(((models.get("PI-LSTM") or {}).get("settled_summary") or {}).get("lead_1h_rmse_bar"))
    gru_1h = _sf(((models.get("PI-GRU") or {}).get("settled_summary") or {}).get("lead_1h_rmse_bar"))
    lstm_or_168 = _sf(
        ((models.get("PI-LSTM-Oracle") or {}).get("settled_summary") or {}).get("roll_168h_mape_pct")
    )
    if math.isfinite(lstm_1h) and math.isfinite(gru_1h) and math.isfinite(lstm_or_168):
        return (
            f"Settled pressure RMSE and MAPE from 1 to 168 hours against Raw SCADA; "
            f"1-hour M6_iukf RMSE is {lstm_1h:.3f} bar for PI-LSTM and {gru_1h:.3f} bar for PI-GRU, "
            f"while Oracle surrogates stay near {lstm_or_168:.2f}% MAPE through 168 hours."
        )
    return (
        "Settled pressure RMSE in bar and MAPE in percent across 1 to 168 hour lead horizons "
        "comparing 1-D FVM PDE with online M6_iukf and Oracle PI-GRU and PI-LSTM surrogates."
    )


def build_residual_kde_and_deployment_mape_alt_text(
    bundle_pack_or_mc: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
) -> str:
    """Return a plain-text takeaway for the residual KDE and deployment-time MAPE figure."""
    mc = _extract_bundle_dict(bundle_pack_or_mc, "mass_cons_bundle")
    pde = (mc.get("pde_continuous") or {}) if isinstance(mc, Mapping) else {}
    pde_mape = _sf(pde.get("roll_168h_mape_pct"))
    if math.isfinite(pde_mape):
        return (
            f"Smooth Gaussian KDE residual densities centered near zero and deployment-time 168-hour rolling MAPE "
            f"showing online M6_iukf surrogates converging toward the Oracle and 1-D FVM PDE floor of {pde_mape:.2f}% after hour 156."
        )
    return (
        "Smooth Gaussian KDE residual densities and deployment-time 168-hour rolling MAPE versus forecast origin, "
        "showing online M6_iukf convergence toward Oracle and 1-D FVM PDE after the 60-hour settled gate."
    )


def build_parity_grid_alt_text(
    bundle_pack_or_parity: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
) -> str:
    """Return a plain-text takeaway for the 1:1 parity grid figure."""
    pb = _extract_bundle_dict(bundle_pack_or_parity, "parity_bundle")
    models = (pb.get("models") or {}) if isinstance(pb, Mapping) else {}
    gru_r2 = _sf(
        ((((models.get("PI-GRU") or {}).get("M6_iukf") or {}).get("metrics_vs_raw_scada") or {})
         .get("live_1h_settled") or {})
        .get("overall", {})
        .get("r2")
    )
    if math.isfinite(gru_r2):
        return (
            f"Predicted versus Raw SCADA inlet, outlet, and pressure-drop parity across 1-hour, 24-hour, 168-hour, "
            f"and 1-D FVM PDE baselines, clustering tightly along the 1:1 line within 0.25 bar with 1-hour R-squared of {gru_r2:.4f}."
        )
    return (
        "Predicted versus Raw SCADA inlet, outlet, and trunkline pressure-drop parity across 1-hour, 24-hour, "
        "168-hour, and 1-D FVM PDE baselines within 0.25 and 0.50 bar bands."
    )


def build_param_convergence_alt_text(
    bundle_pack_or_ts: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
) -> str:
    """Return a plain-text takeaway for the parameter convergence and linepack MAPE figure."""
    ts = _extract_bundle_dict(bundle_pack_or_ts, "timeseries_bundle")
    ref = (ts.get("pde_reference") or {}) if isinstance(ts, Mapping) else {}
    kc_ref = _sf(ref.get("k_c"), 0.9215)
    drift_ref = _sf(ref.get("eps_drift_kg_s"), 1.605)
    return (
        f"Online M6_iukf trajectories for capacitance factor converging toward {kc_ref:.4f}, inlet meter drift "
        f"toward {drift_ref:.3f} kg/s, roughness multiplier, and joint parameter error overlaid with 1-hour and "
        f"168-hour linepack MAPE in percent and deployment pressure RMSE."
    )


def build_mass_conservation_alt_text(
    bundle_pack_or_mc: Union[OnlineDeploymentBundlePack, Mapping[str, Any]],
    live_rollouts: Optional[Mapping[str, LiveRolloutResult]] = None,
) -> str:
    """Return a plain-text takeaway for the barotropic mass conservation figure."""
    mc = _extract_bundle_dict(bundle_pack_or_mc, "mass_cons_bundle")
    pde_mc = ((mc.get("pde_continuous") or {}).get("mass_conservation_168h_settled") or {}) if isinstance(mc, Mapping) else {}
    pde_hr = _sf(pde_mc.get("hourly_rms_th"), 0.015)
    pde_cum = _sf(pde_mc.get("mean_max_abs_cum_t"), 0.21)
    inv_t = _sf(mc.get("settled_mean_inventory_t"), DEFAULT_MEAN_INVENTORY_T)
    live_note = " with active live rollout mass residuals overlaid" if live_rollouts else ""
    return (
        f"Hourly barotropic continuity RMS and cumulative 168-hour mass balance closure{live_note}; "
        f"1-D FVM PDE holds {pde_hr:.3f} t/h and {pde_cum:.2f} tonnes max closure while PI-GRU and PI-LSTM "
        f"surrogates remain under 0.13% of the {inv_t:,.0f}-tonne settled linepack inventory."
    )


__all__ = [
    "ALL_FIVE_MODELS",
    "COLOR_AXIS",
    "COLOR_BG",
    "COLOR_GATE",
    "COLOR_GRID",
    "COLOR_PDE",
    "COLOR_PI_GRU",
    "COLOR_PI_LSTM",
    "COLOR_SCADA",
    "COLOR_SHADE_BAND",
    "COLOR_SHADE_FAINT",
    "COLOR_SHADE_LIGHT",
    "COLOR_SLATE_LIGHT",
    "COLOR_SLATE_MUTED",
    "COLOR_TEXT",
    "MODEL_SERIES_STYLES",
    "SETTLED_GATE_H",
    "build_horizon_rmse_mape_alt_text",
    "build_horizon_rmse_mape_figure",
    "build_mass_conservation_alt_text",
    "build_mass_conservation_figure",
    "build_param_convergence_alt_text",
    "build_param_convergence_and_linepack_mape_figure",
    "build_parity_grid_alt_text",
    "build_parity_grid_figure",
    "build_residual_kde_and_deployment_mape_alt_text",
    "build_residual_kde_and_deployment_mape_figure",
    "build_telemetry_alt_text",
    "build_telemetry_and_live_sim_figure",
]

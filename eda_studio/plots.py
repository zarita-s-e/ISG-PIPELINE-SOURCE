"""Pure Plotly visualization engine for PipePool Studio (SPEC-EDA-V1.0).

Every function is a pure factory returning a ``plotly.graph_objects.Figure`` with
ZERO Streamlit dependency. Styled with a cohesive academic publication aesthetic
(Nature / ASME / Tufte): pure white backgrounds, crisp dark axis frames, outward
ticks, subtle gridlines, restrained colorblind-safe palette, and human-readable
engineering labels with SI units in parentheses.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import pyarrow as pa

from .diagnostics import (
    A_TAU_ACTIVE_MIN,
    A_TAU_HEAVY_MIN,
    A_TAU_STEADY_MAX,
    BAROTROPIC_CLOSURE_LIMIT_REL,
    BASELINE_NAMES,
    DEFAULT_P_OUT_STEADY_FLOOR_BAR,
    DIURNAL_BREATHING_LIMIT_REL,
    HRM_TRIP_PRESSURE_BAR_ABS,
    MIN_CELL_ACCEPTANCE_FLOOR,
    MIN_VARIANCE_FLOOR,
    ODD_TARGETS,
    PIPELINE_LENGTH_KM,
    build_normalization_table,
    compute_ab_scada_diff,
    compute_choke_boundary_curve,
    compute_dst1_progressive_truncation,
    compute_event_family_acceptance,
    compute_excitation_energy_buckets,
    compute_hovmoller_fields,
    compute_mhe_gramian_ellipses,
    compute_modal_spectrum,
    compute_quintile_acceptance_matrix,
    compute_train_odd_containment,
    compute_trajectory_conservation_diagnostics,
    detect_deadband_plateaus,
    extract_iso_5259_scorecard,
    extract_spatial_profile_snapshot,
    parse_baseline_scorecard,
    reconstruct_truncated_pressure_profile,
    resolve_manifest_column,
)


# ==============================================================================
# Academic Publication Visual Style, Palettes & Human-Readable Label Registry
# ==============================================================================

PLOTLY_TEMPLATE: str = "plotly_white"
pio.templates.default = PLOTLY_TEMPLATE

ACADEMIC_FONT_FAMILY: str = (
    '"Source Sans 3", "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif'
)
ACADEMIC_BG: str = "#FFFFFF"
ACADEMIC_TEXT: str = "#1E293B"
ACADEMIC_AXIS: str = "#334155"
ACADEMIC_GRID: str = "#E5E7EB"

ACADEMIC_NAVY: str = "#1B365D"
ACADEMIC_TEAL: str = "#0F766E"
ACADEMIC_AMBER: str = "#B45309"
ACADEMIC_CRIMSON: str = "#9F1239"
ACADEMIC_INDIGO: str = "#3730A3"
ACADEMIC_SLATE: str = "#64748B"
ACADEMIC_STEEL: str = "#0369A1"
ACADEMIC_OLIVE: str = "#3F6212"
ACADEMIC_PLUM: str = "#6B21A8"
ACADEMIC_GOLD: str = "#D97706"

COLOR_PALETTE: Tuple[str, ...] = (
    ACADEMIC_NAVY,     # deep Oxford navy
    ACADEMIC_TEAL,     # muted teal
    ACADEMIC_AMBER,    # amber-ochre
    ACADEMIC_CRIMSON,  # burgundy/crimson
    ACADEMIC_INDIGO,   # indigo
    ACADEMIC_SLATE,    # warm slate
    ACADEMIC_STEEL,    # muted steel blue
    ACADEMIC_OLIVE,    # muted forest olive
    ACADEMIC_PLUM,     # muted plum
)

SPLIT_ORDER: Tuple[str, ...] = (
    "train",
    "val",
    "test",
    "ood_v4_0_amplitude",
    "ood_v4_0_corner_mhe",
    "ood_v4_0_functional_zeroshot",
)

EVENT_FAMILY_ORDER: Tuple[str, ...] = (
    "step_change",
    "ramp_transition",
    "packing_unpacking",
    "maintenance_intervention",
    "compressor_trip_recovery",
    "diurnal_demand_swing",
    "ood_amplitude",
    "ood_corner_mhe",
    "ood_functional",
)

SPLIT_COLORS: Dict[str, str] = {
    "train": ACADEMIC_NAVY,
    "val": ACADEMIC_TEAL,
    "test": ACADEMIC_AMBER,
    "ood_v4_0_amplitude": ACADEMIC_CRIMSON,
    "ood_v4_0_corner_mhe": ACADEMIC_INDIGO,
    "ood_v4_0_functional_zeroshot": ACADEMIC_SLATE,
}

EVENT_FAMILY_COLORS: Dict[str, str] = {
    "step_change": ACADEMIC_NAVY,
    "ramp_transition": ACADEMIC_TEAL,
    "packing_unpacking": ACADEMIC_CRIMSON,
    "maintenance_intervention": ACADEMIC_INDIGO,
    "compressor_trip_recovery": ACADEMIC_AMBER,
    "diurnal_demand_swing": ACADEMIC_OLIVE,
    "ood_amplitude": "#BE123C",
    "ood_corner_mhe": ACADEMIC_PLUM,
    "ood_functional": ACADEMIC_SLATE,
}

BASELINE_STYLES: Dict[str, Dict[str, Any]] = {
    "persistence": {"color": ACADEMIC_SLATE, "dash": "dot", "label": "Persistence"},
    "causal_steady_weymouth": {
        "color": ACADEMIC_AMBER,
        "dash": "solid",
        "label": "Causal Steady Weymouth",
    },
    "damped_linear_extrap": {
        "color": ACADEMIC_TEAL,
        "dash": "dash",
        "label": "Damped Linear Extrapolation",
    },
}

NORM_GROUP_COLORS: Dict[str, str] = {
    "inputs": ACADEMIC_NAVY,
    "targets": ACADEMIC_AMBER,
    "modal_psi": ACADEMIC_TEAL,
    "delta_F_seg": ACADEMIC_INDIGO,
    "linepack": ACADEMIC_CRIMSON,
    "other": ACADEMIC_SLATE,
}

NORM_GROUP_LABELS: Dict[str, str] = {
    "inputs": "Inputs",
    "targets": "Targets",
    "linepack": "Linepack",
    "modal_psi": "Spatial Modes",
    "delta_F_seg": "Segment Flow Deviations",
    "other": "Other",
}

REGIME_COLORS: Dict[str, str] = {
    "steady_state": ACADEMIC_NAVY,
    "mild_transient": ACADEMIC_AMBER,
    "heavy_transient": ACADEMIC_CRIMSON,
}

REGIME_LABELS: Dict[str, str] = {
    "steady_state": "Steady State",
    "mild_transient": "Mild Transient",
    "heavy_transient": "Heavy Transient",
}

HUMAN_PARAM_LABELS: Dict[str, str] = {
    "alpha_eps": "Wall Roughness Multiplier (−)",
    "k_c": "Hydraulic Capacitance Factor (−)",
    "lhs_eps_drift_prior_kg_s": "Inlet Meter Drift Prior (kg/s)",
    "p_anchor_bar": "Inlet Anchor Pressure (bar abs)",
    "m_ss_kg_s": "Steady-State Mass Flow (kg/s)",
    "dT_season_K": "Seasonal Temperature Shift (K)",
    "alpha_T_diurnal": "Diurnal Temperature Amplitude (−)",
    "eps_baro": "Barotropic Mass Conservation Error (%)",
    "eps_breath": "Thermal Breathing Deviation (%)",
    "p_out_steady_bar": "Steady Outlet Pressure (bar abs)",
    "m_steady_ref_kg": "Steady Reference Linepack (kg)",
    "min_p_bar": "Minimum Pipeline Pressure (bar abs)",
    "max_p_bar": "Maximum Pipeline Pressure (bar abs)",
    "runtime_s": "Solver Wall-Clock Runtime (s)",
    # Canonical aliases & auxiliary manifest fields
    "M_steady_0_kg": "Steady Reference Linepack (kg)",
    "eps_drift_kg_s": "Inlet Meter Drift (kg/s)",
    "m_max_feasible_kg_s": "Maximum Feasible Mass Flow (kg/s)",
    "T_in_base_K": "Base Inlet Temperature (K)",
    "T_out_base_K": "Base Outlet Temperature (K)",
    "min_f_kg_s": "Minimum Mass Flow (kg/s)",
    "max_f_kg_s": "Maximum Mass Flow (kg/s)",
    "max_abs_dm_post_prefix_kg_s": "Peak Post-Prefix Flow Change (kg/s)",
    "event_family": "Event Family",
    "split": "Dataset Split",
    "ode_method": "ODE Integration Method",
    "thermal_regime": "Thermal Regime",
    "history_pattern": "History Pattern",
}

HUMAN_EVENT_FAMILY_LABELS: Dict[str, str] = {
    "step_change": "Step Change",
    "ramp_transition": "Ramp Transition",
    "packing_unpacking": "Packing / Unpacking",
    "maintenance_intervention": "Maintenance Intervention",
    "compressor_trip_recovery": "Compressor Trip & Recovery",
    "diurnal_demand_swing": "Diurnal Demand Swing",
    "ood_amplitude": "OOD: Extreme Amplitude",
    "ood_corner_mhe": "OOD: Corner Parameters",
    "ood_functional": "OOD: Functional Zero-Shot",
}

HUMAN_SPLIT_LABELS: Dict[str, str] = {
    "train": "Train",
    "val": "Validation",
    "test": "Test",
    "ood_v4_0_amplitude": "OOD (Amplitude)",
    "ood_v4_0_corner_mhe": "OOD (Corner MHE)",
    "ood_v4_0_functional_zeroshot": "OOD (Zero-Shot)",
}

# Backwards-compatible alias retained for any downstream callers importing AXIS_LABELS
AXIS_LABELS: Dict[str, str] = HUMAN_PARAM_LABELS

# Columns stored on disk as dimensionless ratios [0, 1] whose human-readable display unit is percent (%)
_RATIO_TO_PCT_COLUMNS = frozenset({"eps_baro", "eps_breath"})

SAMPLING_GRID_COLUMNS: Tuple[str, ...] = (
    "alpha_eps",
    "k_c",
    "lhs_eps_drift_prior_kg_s",
    "p_anchor_bar",
    "m_ss_kg_s",
    "dT_season_K",
    "alpha_T_diurnal",
    "p_out_steady_bar",
)

_ODD_TARGET_ANNOTATIONS: Dict[str, str] = {
    "alpha_eps": "Field target: 1.00",
    "k_c": "Field target: 0.9215",
    "lhs_eps_drift_prior_kg_s": "Field target: +1.55 kg/s",
}


def human_label(col: str) -> str:
    """Return a clean human-readable label (with SI/engineering units) for any manifest column or category."""
    key = str(col)
    if key in HUMAN_PARAM_LABELS:
        return HUMAN_PARAM_LABELS[key]
    if key in HUMAN_EVENT_FAMILY_LABELS:
        return HUMAN_EVENT_FAMILY_LABELS[key]
    if key in HUMAN_SPLIT_LABELS:
        return HUMAN_SPLIT_LABELS[key]
    if key in REGIME_LABELS:
        return REGIME_LABELS[key]
    if key.isupper() and "_" not in key:
        return key
    return key.replace("_", " ").strip().title()


def _pretty_label(col: str) -> str:
    return human_label(col)


def _human_group_label(val: str) -> str:
    s = str(val)
    if s in HUMAN_SPLIT_LABELS:
        return HUMAN_SPLIT_LABELS[s]
    if s in HUMAN_EVENT_FAMILY_LABELS:
        return HUMAN_EVENT_FAMILY_LABELS[s]
    if s in REGIME_LABELS:
        return REGIME_LABELS[s]
    if s.isupper() and "_" not in s:
        return s
    return s.replace("_", " ").strip().title()


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    c = hex_color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return f"rgba(27, 54, 93, {alpha:.3f})"
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


def _fmt_pct_html(val_pct: float) -> str:
    """Format a percentage value cleanly using scientific HTML superscripts for micro-percentages."""
    if not np.isfinite(val_pct):
        return "N/A"
    av = abs(float(val_pct))
    if av == 0.0:
        return "0%"
    if av >= 0.1:
        return f"{val_pct:.2f}%"
    if av >= 0.01:
        return f"{val_pct:.3f}%"
    exp = int(math.floor(math.log10(av)))
    mant = val_pct / (10.0 ** exp)
    exp_str = f"−{abs(exp)}" if exp < 0 else str(exp)
    return f"{mant:.2f}×10<sup>{exp_str}</sup>%"


def _to_mass_error_pct(series: pd.Series) -> np.ndarray:
    """Convert manifest `eps_baro`/`eps_breath` (dimensionless ratio on disk) to percent (%)."""
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64) * 100.0


def _extract_display_values(df: pd.DataFrame, col: str) -> np.ndarray:
    """Extract numeric values for `col`, scaling dimensionless ratio error columns (`eps_*`) to `%`."""
    resolved = resolve_manifest_column(df, col)
    vals = pd.to_numeric(df[resolved], errors="coerce").to_numpy(dtype=np.float64)
    if col in _RATIO_TO_PCT_COLUMNS or resolved in _RATIO_TO_PCT_COLUMNS:
        return vals * 100.0
    return vals


def _ordered_groups(values: Sequence[str], group_by: str) -> List[str]:
    unique_vals = list(dict.fromkeys(str(v) for v in values))
    if group_by == "split":
        order = [v for v in SPLIT_ORDER if v in unique_vals]
        return order + [v for v in unique_vals if v not in order]
    if group_by == "event_family":
        order = [v for v in EVENT_FAMILY_ORDER if v in unique_vals]
        return order + [v for v in unique_vals if v not in order]
    return unique_vals


def _color_for_key(key: str, idx: int, lookup: Optional[Mapping[str, str]] = None) -> str:
    if lookup and key in lookup:
        return lookup[key]
    return COLOR_PALETTE[idx % len(COLOR_PALETTE)]


def _axis_ref(prefix: str, idx: int, *, domain: bool = False) -> str:
    base = prefix if idx == 1 else f"{prefix}{idx}"
    return f"{base} domain" if domain else base


def _vrect_shape(
    x0: float,
    x1: float,
    *,
    xref: str = "x",
    yref: str = "y domain",
    fillcolor: str = "rgba(15, 118, 110, 0.08)",
    line_width: float = 0.0,
) -> Dict[str, Any]:
    return {
        "type": "rect",
        "xref": xref,
        "yref": yref,
        "x0": float(x0),
        "x1": float(x1),
        "y0": 0.0,
        "y1": 1.0,
        "fillcolor": fillcolor,
        "line": {"width": float(line_width)},
        "layer": "below",
    }


def _hline_shape(
    y: float,
    *,
    xref: str = "x domain",
    yref: str = "y",
    color: str = ACADEMIC_CRIMSON,
    width: float = 1.5,
    dash: str = "dash",
) -> Dict[str, Any]:
    return {
        "type": "line",
        "xref": xref,
        "yref": yref,
        "x0": 0.0,
        "x1": 1.0,
        "y0": float(y),
        "y1": float(y),
        "line": {"color": color, "width": float(width), "dash": dash},
    }


def _vline_shape(
    x: float,
    *,
    xref: str = "x",
    yref: str = "y domain",
    color: str = ACADEMIC_AXIS,
    width: float = 1.8,
    dash: str = "solid",
) -> Dict[str, Any]:
    return {
        "type": "line",
        "xref": xref,
        "yref": yref,
        "x0": float(x),
        "x1": float(x),
        "y0": 0.0,
        "y1": 1.0,
        "line": {"color": color, "width": float(width), "dash": dash},
    }


def _apply_common_layout(
    fig: go.Figure,
    *,
    title: Optional[str] = None,
    height: int = 560,
    margin: Optional[Dict[str, int]] = None,
    extra_layout: Optional[Dict[str, Any]] = None,
    show_legend: Optional[bool] = None,
    has_subplot_titles: bool = False,
    legend_rows: int = 1,
) -> go.Figure:
    """Apply consistent academic publication styling (Nature / ASME / Tufte) to any Plotly figure."""
    is_heatmap_only = bool(fig.data) and all(isinstance(tr, go.Heatmap) for tr in fig.data)

    # Detect whether any trace will render in the legend
    if show_legend is None:
        any_legend = any(
            getattr(tr, "showlegend", None) is not False and not isinstance(tr, go.Heatmap)
            for tr in fig.data
        )
    else:
        any_legend = bool(show_legend)

    # Auto-detect subplot titles from existing annotations if not explicitly flagged
    if not has_subplot_titles and fig.layout.annotations:
        for ann in fig.layout.annotations:
            if getattr(ann, "xref", None) == "paper" and getattr(ann, "yref", None) == "paper":
                if getattr(ann, "yanchor", None) == "bottom" and float(getattr(ann, "y", 0.0)) >= 0.95:
                    has_subplot_titles = True
                    break

    # Compute generous non-overlapping top margin & legend offset in paper coordinates
    extra_leg_px = 26 * max(legend_rows, 1) if any_legend else 0
    sub_px = 24 if has_subplot_titles else 0
    title_px = 34 if title else 12
    default_top = title_px + extra_leg_px + sub_px + 12

    computed_margin = dict(l=68, r=36, t=default_top, b=56)
    if margin:
        computed_margin.update(margin)
        if title and any_legend and "t" in margin:
            computed_margin["t"] = max(int(margin["t"]), default_top)

    plot_h = max(height - computed_margin["t"] - computed_margin["b"], 180)
    legend_y = 1.0 + ((sub_px + 8.0) / plot_h)

    # Apply crisp Tufte / ASME axis defaults without clobbering per-axis overrides
    def _style_axis(ax: Any) -> None:
        if ax.showline is None:
            ax.showline = True
        if ax.linecolor is None:
            ax.linecolor = ACADEMIC_AXIS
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
            ax.tickcolor = ax.tickfont.color if (ax.tickfont and ax.tickfont.color) else ACADEMIC_AXIS
        if ax.showgrid is None:
            ax.showgrid = not is_heatmap_only
        if ax.gridcolor is None:
            ax.gridcolor = ACADEMIC_GRID
        if ax.gridwidth is None:
            ax.gridwidth = 0.75
        if ax.zeroline is None:
            ax.zeroline = False

        tf_color = ax.tickfont.color if (ax.tickfont and ax.tickfont.color) else ACADEMIC_AXIS
        tf_size = ax.tickfont.size if (ax.tickfont and ax.tickfont.size) else 11
        ax.tickfont = dict(color=tf_color, size=tf_size, family=ACADEMIC_FONT_FAMILY)

        t_color = (
            ax.title.font.color
            if (ax.title and ax.title.font and ax.title.font.color)
            else ACADEMIC_TEXT
        )
        t_size = (
            ax.title.font.size
            if (ax.title and ax.title.font and ax.title.font.size)
            else 12
        )
        t_standoff = ax.title.standoff if (ax.title and ax.title.standoff is not None) else 10
        ax.title = dict(
            text=ax.title.text if ax.title else None,
            standoff=t_standoff,
            font=dict(color=t_color, size=t_size, family=ACADEMIC_FONT_FAMILY),
        )

    fig.for_each_xaxis(_style_axis)
    fig.for_each_yaxis(_style_axis)

    # Refine default subplot title annotations created by make_subplots (size 16 -> crisp 12.5)
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            if (
                getattr(ann, "xref", None) == "paper"
                and getattr(ann, "yref", None) == "paper"
                and getattr(ann, "yanchor", None) == "bottom"
                and getattr(ann, "showarrow", True) is False
            ):
                if getattr(ann.font, "color", None) is None:
                    ann.font = dict(
                        size=12.5,
                        color=ACADEMIC_TEXT,
                        family=ACADEMIC_FONT_FAMILY,
                    )

    layout_kwargs: Dict[str, Any] = dict(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=ACADEMIC_BG,
        plot_bgcolor=ACADEMIC_BG,
        title=(
            dict(
                text=title,
                x=0.01,
                xanchor="left",
                y=0.985,
                yref="container",
                yanchor="top",
                font=dict(size=15, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            )
            if title
            else None
        ),
        height=height,
        margin=computed_margin,
        font=dict(family=ACADEMIC_FONT_FAMILY, size=12, color=ACADEMIC_TEXT),
        showlegend=any_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255, 255, 255, 0.90)",
            borderwidth=0,
            font=dict(size=11, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            itemsizing="constant",
            tracegroupgap=8,
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=ACADEMIC_AXIS,
            font=dict(size=11.5, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
        ),
    )
    if extra_layout:
        layout_kwargs.update(extra_layout)
    fig.update_layout(**layout_kwargs)
    return fig


# ==============================================================================
# Publication-Grade Mass Conservation & Sampling Distribution Factories
# ==============================================================================


def plot_mass_conservation_overview(
    manifest_df: pd.DataFrame,
    *,
    group_by: str = "event_family",
    baro_limit_pct: float = 0.05,
    breath_limit_pct: float = 2.50,
    title: Optional[str] = None,
) -> go.Figure:
    """Two-column publication distribution of Barotropic Mass Error (%) and Thermal Breathing (%).

    Reads on-disk dimensionless ratios ``eps_baro`` and ``eps_breath`` from ``manifest_df``,
    converts both to percent (``* 100.0``), and plots grouped box-and-strip distributions
    against the physical conservation tolerances (0.05% barotropic, 2.50% thermal breathing).
    """
    df = manifest_df.copy() if manifest_df is not None else pd.DataFrame()

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=(
            "Barotropic Mass Conservation Error |M<sub>baro</sub> − M<sub>flow</sub>| / M<sub>0</sub> (%)",
            "Thermal Breathing Deviation |M<sub>EOS</sub> − M<sub>flow</sub>| / M<sub>0</sub> (%)",
        ),
    )

    if df.empty or "eps_baro" not in df.columns or "eps_breath" not in df.columns:
        fig.add_annotation(
            text="No mass conservation diagnostics available in the active manifest",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig,
            title=title or "Pipeline Mass Conservation Overview",
            height=480,
            show_legend=False,
            has_subplot_titles=True,
        )

    baro_all_pct = _to_mass_error_pct(df["eps_baro"])
    breath_all_pct = _to_mass_error_pct(df["eps_breath"])
    valid_baro = baro_all_pct[np.isfinite(baro_all_pct)]
    valid_breath = breath_all_pct[np.isfinite(breath_all_pct)]

    # Decide log scale for barotropic error when data sits orders of magnitude below tolerance
    pos_baro = valid_baro[valid_baro > 0.0]
    use_log_baro = bool(
        pos_baro.size > 0
        and (
            float(np.max(pos_baro)) < float(baro_limit_pct) * 0.25
            or float(np.max(pos_baro)) / max(float(np.min(pos_baro)), 1e-15) > 50.0
        )
    )
    log_floor_baro = float(np.min(pos_baro)) * 0.2 if pos_baro.size > 0 else 1e-10

    if group_by in df.columns:
        raw_groups = df[group_by].astype(str)
    elif "event_family" in df.columns:
        group_by = "event_family"
        raw_groups = df["event_family"].astype(str)
    else:
        raw_groups = pd.Series("all", index=df.index)

    palette_lookup = (
        EVENT_FAMILY_COLORS
        if group_by == "event_family"
        else SPLIT_COLORS
        if group_by == "split"
        else None
    )
    ordered_grps = _ordered_groups(raw_groups.tolist(), group_by)

    shapes: List[Dict[str, Any]] = []
    extra_annots: List[Dict[str, Any]] = []
    baro_grp_meds: List[Tuple[str, float, float]] = []
    breath_grp_meds: List[Tuple[str, float, float]] = []

    for idx, raw_grp in enumerate(ordered_grps):
        mask = raw_groups == raw_grp
        sub = df.loc[mask]
        if sub.empty:
            continue
        disp_name = _human_group_label(raw_grp)
        color = _color_for_key(raw_grp, idx, palette_lookup)

        b_pct = _to_mass_error_pct(sub["eps_baro"])
        br_pct = _to_mass_error_pct(sub["eps_breath"])
        b_plot = np.where(b_pct > 0.0, b_pct, log_floor_baro) if use_log_baro else b_pct

        sids = (
            sub["scenario_id"].astype(str).to_numpy()
            if "scenario_id" in sub.columns
            else np.arange(len(sub)).astype(str)
        )
        splits_h = (
            sub["split"].astype(str).map(_human_group_label).to_numpy()
            if "split" in sub.columns
            else np.full(len(sub), "")
        )
        fams_h = (
            sub["event_family"].astype(str).map(_human_group_label).to_numpy()
            if "event_family" in sub.columns
            else np.full(len(sub), disp_name)
        )
        cdata = np.column_stack((sids, splits_h, fams_h, b_pct, br_pct))

        # Left panel: Barotropic conservation error
        fig.add_trace(
            go.Box(
                x=np.full(len(sub), disp_name, dtype=object),
                y=b_plot,
                name=disp_name,
                legendgroup=raw_grp,
                showlegend=False,
                boxpoints="all",
                jitter=0.35,
                pointpos=0.0,
                width=0.52,
                whiskerwidth=0.55,
                line=dict(color=color, width=1.6),
                fillcolor=_hex_to_rgba(color, 0.14),
                marker=dict(
                    size=4.8,
                    color=color,
                    opacity=0.70,
                    line=dict(width=0.4, color="#FFFFFF"),
                ),
                customdata=cdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Event Family: %{customdata[2]} | Split: %{customdata[1]}<br>"
                    "Barotropic Error: %{customdata[3]:.3e}%<br>"
                    "Thermal Breathing: %{customdata[4]:.2f}%<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        # Right panel: Thermal breathing deviation
        fig.add_trace(
            go.Box(
                x=np.full(len(sub), disp_name, dtype=object),
                y=br_pct,
                name=disp_name,
                legendgroup=raw_grp,
                showlegend=False,
                boxpoints="all",
                jitter=0.35,
                pointpos=0.0,
                width=0.52,
                whiskerwidth=0.55,
                line=dict(color=color, width=1.6),
                fillcolor=_hex_to_rgba(color, 0.14),
                marker=dict(
                    size=4.8,
                    color=color,
                    opacity=0.70,
                    line=dict(width=0.4, color="#FFFFFF"),
                ),
                customdata=cdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Event Family: %{customdata[2]} | Split: %{customdata[1]}<br>"
                    "Thermal Breathing: %{customdata[4]:.2f}%<br>"
                    "Barotropic Error: %{customdata[3]:.3e}%<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

        b_fin = b_pct[np.isfinite(b_pct)]
        br_fin = br_pct[np.isfinite(br_pct)]
        if b_fin.size > 0:
            baro_grp_meds.append((disp_name, float(np.median(b_fin)), float(np.max(b_plot[np.isfinite(b_plot)]))))
        if br_fin.size > 0:
            breath_grp_meds.append((disp_name, float(np.median(br_fin)), float(np.max(br_fin))))

    # Physical tolerance horizontal lines + overall median lines
    shapes.append(
        _hline_shape(
            float(baro_limit_pct),
            xref="x domain",
            yref="y",
            color=ACADEMIC_CRIMSON,
            width=1.6,
            dash="dash",
        )
    )
    shapes.append(
        _hline_shape(
            float(breath_limit_pct),
            xref="x2 domain",
            yref="y2",
            color=ACADEMIC_CRIMSON,
            width=1.6,
            dash="dash",
        )
    )

    overall_baro_med = float(np.median(valid_baro)) if valid_baro.size > 0 else np.nan
    overall_baro_max = float(np.max(valid_baro)) if valid_baro.size > 0 else np.nan
    overall_breath_med = float(np.median(valid_breath)) if valid_breath.size > 0 else np.nan
    overall_breath_max = float(np.max(valid_breath)) if valid_breath.size > 0 else np.nan

    if np.isfinite(overall_baro_med) and (not use_log_baro or overall_baro_med > 0.0):
        shapes.append(
            _hline_shape(
                overall_baro_med,
                xref="x domain",
                yref="y",
                color=ACADEMIC_SLATE,
                width=1.1,
                dash="dot",
            )
        )
    if np.isfinite(overall_breath_med):
        shapes.append(
            _hline_shape(
                overall_breath_med,
                xref="x2 domain",
                yref="y2",
                color=ACADEMIC_SLATE,
                width=1.1,
                dash="dot",
            )
        )

    # Tolerance label annotations (on log axis, Plotly annotation y is log10(val))
    baro_tol_y = math.log10(max(float(baro_limit_pct), 1e-12)) if use_log_baro else float(baro_limit_pct)
    extra_annots.append(
        dict(
            x=0.99,
            y=baro_tol_y,
            xref="x domain",
            yref="y",
            text=f"Physical Tolerance ({baro_limit_pct:.2f}%)",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=10.5, color=ACADEMIC_CRIMSON, family=ACADEMIC_FONT_FAMILY),
        )
    )
    extra_annots.append(
        dict(
            x=0.99,
            y=float(breath_limit_pct),
            xref="x2 domain",
            yref="y2",
            text=f"Physical Tolerance ({breath_limit_pct:.2f}%)",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=10.5, color=ACADEMIC_CRIMSON, family=ACADEMIC_FONT_FAMILY),
        )
    )

    # Concise overall median / max summary badges at top-left of each subplot
    if np.isfinite(overall_baro_med):
        extra_annots.append(
            dict(
                x=0.015,
                y=0.97,
                xref="x domain",
                yref="y domain",
                text=f"Median: {_fmt_pct_html(overall_baro_med)}  |  Max: {_fmt_pct_html(overall_baro_max)}",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255, 255, 255, 0.90)",
                bordercolor=ACADEMIC_GRID,
                borderwidth=1,
                borderpad=4,
                font=dict(size=10.5, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            )
        )
    if np.isfinite(overall_breath_med):
        extra_annots.append(
            dict(
                x=0.015,
                y=0.97,
                xref="x2 domain",
                yref="y2 domain",
                text=f"Median: {_fmt_pct_html(overall_breath_med)}  |  Max: {_fmt_pct_html(overall_breath_max)}",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255, 255, 255, 0.90)",
                bordercolor=ACADEMIC_GRID,
                borderwidth=1,
                borderpad=4,
                font=dict(size=10.5, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            )
        )

    # Per-group concise median labels neatly positioned above each group's upper whisker
    if len(ordered_grps) <= 9:
        for disp_name, med_v, max_v in breath_grp_meds:
            extra_annots.append(
                dict(
                    x=disp_name,
                    y=max_v + 0.09,
                    xref="x2",
                    yref="y2",
                    text=f"{med_v:.2f}%",
                    showarrow=False,
                    yanchor="bottom",
                    font=dict(size=9.5, color=ACADEMIC_AXIS, family=ACADEMIC_FONT_FAMILY),
                )
            )
        for disp_name, med_v, max_v in baro_grp_meds:
            y_pos = (
                math.log10(max(max_v, 1e-12)) + 0.16
                if use_log_baro
                else max_v + max(float(baro_limit_pct) * 0.03, 1e-5)
            )
            extra_annots.append(
                dict(
                    x=disp_name,
                    y=y_pos,
                    xref="x",
                    yref="y",
                    text=_fmt_pct_html(med_v),
                    showarrow=False,
                    yanchor="bottom",
                    font=dict(size=9.0, color=ACADEMIC_AXIS, family=ACADEMIC_FONT_FAMILY),
                )
            )

    # Configure axes cleanly
    y_baro_cfg: Dict[str, Any] = {
        "title": {"text": "Barotropic Mass Conservation Error (%)"},
    }
    if use_log_baro:
        lo_exp = math.floor(math.log10(max(float(np.min(pos_baro)), 1e-12))) - 0.5
        hi_exp = max(
            math.log10(max(float(baro_limit_pct), 1e-12)) + 0.75,
            math.log10(max(float(np.max(pos_baro)), 1e-12)) + 0.65,
        )
        y_baro_cfg.update(
            {
                "type": "log",
                "range": [lo_exp, hi_exp],
                "exponentformat": "power",
                "dtick": 1,
            }
        )
    else:
        hi_lin = max(float(baro_limit_pct) * 1.25, float(np.max(valid_baro)) * 1.25 if valid_baro.size else 0.1)
        y_baro_cfg["range"] = [0.0, hi_lin]

    y_breath_hi = max(
        float(breath_limit_pct) * 1.18,
        float(np.max(valid_breath)) * 1.22 if valid_breath.size else 3.0,
    )

    grp_label = human_label(group_by)
    fig.update_xaxes(title_text=grp_label, tickangle=-26, row=1, col=1)
    fig.update_xaxes(title_text=grp_label, tickangle=-26, row=1, col=2)
    fig.update_yaxes(**y_baro_cfg, row=1, col=1)
    fig.update_yaxes(
        title_text="Thermal Breathing Deviation (%)",
        range=[0.0, y_breath_hi],
        row=1,
        col=2,
    )

    existing_annots = [a.to_plotly_json() for a in fig.layout.annotations] if fig.layout.annotations else []
    default_title = f"Mass Conservation Error Overview by {grp_label} (N = {len(df)})"
    return _apply_common_layout(
        fig,
        title=title or default_title,
        height=510,
        margin=dict(l=72, r=36, t=82, b=116),
        extra_layout={
            "shapes": shapes,
            "annotations": existing_annots + extra_annots,
        },
        show_legend=False,
        has_subplot_titles=True,
    )


def plot_mass_error_vs_operating_point(
    manifest_df: pd.DataFrame,
    *,
    x_col: str = "m_ss_kg_s",
    error_metric: str = "eps_baro",
    color_by: str = "event_family",
    selected_scenario_id: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Interactive scatter of mass conservation error (%) vs. chosen operating parameter.

    Sets ``customdata[:, 0] == scenario_id`` on all point traces for Plotly click-to-inspect.
    """
    df = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    x_resolved = resolve_manifest_column(df, x_col)
    y_resolved = resolve_manifest_column(df, error_metric)

    fig = go.Figure()
    if df.empty or x_resolved not in df.columns or y_resolved not in df.columns:
        fig.add_annotation(
            text=f"No data available for {human_label(error_metric)} vs. {human_label(x_col)}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig,
            title=title or f"{human_label(error_metric)} vs. {human_label(x_col)}",
            height=480,
            show_legend=False,
        )

    is_baro = error_metric == "eps_baro" or y_resolved == "eps_baro"
    is_breath = error_metric == "eps_breath" or y_resolved == "eps_breath"
    tol_pct: Optional[float] = (
        BAROTROPIC_CLOSURE_LIMIT_REL * 100.0
        if is_baro
        else DIURNAL_BREATHING_LIMIT_REL * 100.0
        if is_breath
        else None
    )

    y_all = _extract_display_values(df, error_metric)
    y_fin = y_all[np.isfinite(y_all)]
    pos_y = y_fin[y_fin > 0.0]
    use_log_y = bool(
        is_baro
        and pos_y.size > 0
        and (
            (tol_pct is not None and float(np.max(pos_y)) < tol_pct * 0.25)
            or float(np.max(pos_y)) / max(float(np.min(pos_y)), 1e-15) > 50.0
        )
    )
    log_floor = float(np.min(pos_y)) * 0.2 if pos_y.size > 0 else 1e-10

    if color_by in df.columns:
        grp_series = df[color_by].astype(str)
    elif "event_family" in df.columns:
        color_by = "event_family"
        grp_series = df["event_family"].astype(str)
    else:
        grp_series = pd.Series("all", index=df.index)

    palette_lookup = (
        EVENT_FAMILY_COLORS
        if color_by == "event_family"
        else SPLIT_COLORS
        if color_by == "split"
        else None
    )
    ordered_grps = _ordered_groups(grp_series.tolist(), color_by)

    scatter_cls = go.Scatter if len(df) <= 2000 else go.Scattergl
    x_label = human_label(x_col)
    y_label = human_label(error_metric)
    y_fmt = "%{y:.3e}%" if is_baro else "%{y:.2f}%" if is_breath else "%{y:.4g}"

    for idx, raw_grp in enumerate(ordered_grps):
        mask = grp_series == raw_grp
        sub = df.loc[mask]
        if sub.empty:
            continue
        disp_name = _human_group_label(raw_grp)
        color = _color_for_key(raw_grp, idx, palette_lookup)

        x_vals = _extract_display_values(sub, x_col)
        y_vals = _extract_display_values(sub, error_metric)
        y_plot = np.where(y_vals > 0.0, y_vals, log_floor) if use_log_y else y_vals

        sids = (
            sub["scenario_id"].astype(str).to_numpy()
            if "scenario_id" in sub.columns
            else np.arange(len(sub)).astype(str)
        )
        splits_h = (
            sub["split"].astype(str).map(_human_group_label).to_numpy()
            if "split" in sub.columns
            else np.full(len(sub), "")
        )
        fams_h = (
            sub["event_family"].astype(str).map(_human_group_label).to_numpy()
            if "event_family" in sub.columns
            else np.full(len(sub), "")
        )
        # Contract: customdata[:, 0] == scenario_id
        cdata = np.column_stack((sids, splits_h, fams_h))

        fig.add_trace(
            scatter_cls(
                x=x_vals,
                y=y_plot,
                mode="markers",
                name=disp_name,
                legendgroup=raw_grp,
                marker=dict(
                    size=8.5,
                    color=color,
                    opacity=0.82,
                    line=dict(width=0.7, color="#FFFFFF"),
                ),
                customdata=cdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"{x_label}: %{{x:.4g}}<br>"
                    f"{y_label}: {y_fmt}<br>"
                    "Split: %{customdata[1]} | Event Family: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    # Highlight globally selected scenario_id
    if selected_scenario_id and "scenario_id" in df.columns:
        sel = df[df["scenario_id"].astype(str) == str(selected_scenario_id)]
        if not sel.empty:
            sx = _extract_display_values(sel, x_col)
            sy = _extract_display_values(sel, error_metric)
            sy_plot = np.where(sy > 0.0, sy, log_floor) if use_log_y else sy
            fig.add_trace(
                go.Scatter(
                    x=sx,
                    y=sy_plot,
                    mode="markers",
                    name=f"Selected ({selected_scenario_id})",
                    marker=dict(
                        symbol="star",
                        size=15,
                        color="#F59E0B",
                        line=dict(width=1.5, color=ACADEMIC_TEXT),
                    ),
                    customdata=sel[["scenario_id"]].astype(str).to_numpy(),
                    hovertemplate=(
                        "<b>Selected: %{customdata[0]}</b><br>"
                        f"{x_label}: %{{x:.4g}}<br>"
                        f"{y_label}: {y_fmt}<extra></extra>"
                    ),
                )
            )

    shapes: List[Dict[str, Any]] = []
    extra_annots: List[Dict[str, Any]] = []

    if tol_pct is not None:
        shapes.append(
            _hline_shape(
                float(tol_pct),
                xref="x domain",
                yref="y",
                color=ACADEMIC_CRIMSON,
                width=1.7,
                dash="dash",
            )
        )
        tol_annot_y = math.log10(max(float(tol_pct), 1e-12)) if use_log_y else float(tol_pct)
        extra_annots.append(
            dict(
                x=0.99,
                y=tol_annot_y,
                xref="x domain",
                yref="y",
                text=f"Physical Tolerance ({tol_pct:.2f}%)",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(size=10.5, color=ACADEMIC_CRIMSON, family=ACADEMIC_FONT_FAMILY),
            )
        )

    # Optional subtle vertical reference if x_col has a calibrated field target
    target_x = ODD_TARGETS.get(x_col, ODD_TARGETS.get(x_resolved))
    if target_x is not None:
        shapes.append(
            _vline_shape(
                float(target_x),
                xref="x",
                yref="y domain",
                color=ACADEMIC_SLATE,
                width=1.2,
                dash="dot",
            )
        )
        extra_annots.append(
            dict(
                x=float(target_x),
                y=0.98,
                xref="x",
                yref="y domain",
                text=f"Field Target ({target_x:g})",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(size=10.0, color=ACADEMIC_SLATE, family=ACADEMIC_FONT_FAMILY),
            )
        )

    y_axis_cfg: Dict[str, Any] = {"title_text": y_label}
    if use_log_y:
        lo_exp = math.floor(math.log10(max(float(np.min(pos_y)), 1e-12))) - 0.5
        hi_exp = max(
            math.log10(max(float(tol_pct or 0.05), 1e-12)) + 0.65,
            math.log10(max(float(np.max(pos_y)), 1e-12)) + 0.55,
        )
        y_axis_cfg.update(
            {
                "type": "log",
                "range": [lo_exp, hi_exp],
                "exponentformat": "power",
                "dtick": 1,
            }
        )
    elif tol_pct is not None and y_fin.size > 0:
        y_axis_cfg["range"] = [0.0, max(float(tol_pct) * 1.15, float(np.max(y_fin)) * 1.18)]

    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(**y_axis_cfg)

    n_leg = len(ordered_grps) + (1 if selected_scenario_id else 0)
    default_title = f"{y_label} vs. {x_label}"
    return _apply_common_layout(
        fig,
        title=title or default_title,
        height=490,
        extra_layout={"shapes": shapes, "annotations": extra_annots},
        legend_rows=2 if n_leg > 6 else 1,
    )


def plot_sampling_distributions_grid(
    manifest_df: pd.DataFrame,
    *,
    color_by: str = "split",
    exclude_ood: bool = False,
    title: Optional[str] = None,
) -> go.Figure:
    """Clean 2×4 small-multiples grid of all 7 sampled physical parameters + steady outlet pressure.

    Overlays semi-transparent grouped histograms colored by ``color_by`` and marks the three
    calibrated field targets (wall roughness 1.00, capacitance 0.9215, meter drift +1.55 kg/s).
    """
    df = manifest_df.copy() if manifest_df is not None else pd.DataFrame()

    if exclude_ood and not df.empty:
        if "is_ood" in df.columns:
            df = df[~df["is_ood"].astype(bool)].copy()
        else:
            ood_mask = pd.Series(False, index=df.index)
            if "split" in df.columns:
                ood_mask |= df["split"].astype(str).str.lower().str.startswith("ood")
            if "event_family" in df.columns:
                ood_mask |= df["event_family"].astype(str).str.lower().str.startswith("ood")
            df = df[~ood_mask].copy()

    subtitles = tuple(human_label(col) for col in SAMPLING_GRID_COLUMNS)
    fig = make_subplots(
        rows=2,
        cols=4,
        horizontal_spacing=0.065,
        vertical_spacing=0.18,
        subplot_titles=subtitles,
    )

    if df.empty:
        fig.add_annotation(
            text="No scenarios match the current filter criteria",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig,
            title=title or "Parameter Sampling Distributions",
            height=600,
            show_legend=False,
            has_subplot_titles=True,
        )

    if color_by in df.columns:
        grp_series = df[color_by].astype(str)
    elif "split" in df.columns:
        color_by = "split"
        grp_series = df["split"].astype(str)
    else:
        grp_series = pd.Series("all", index=df.index)

    palette_lookup = (
        SPLIT_COLORS
        if color_by == "split"
        else EVENT_FAMILY_COLORS
        if color_by == "event_family"
        else None
    )
    ordered_grps = _ordered_groups(grp_series.tolist(), color_by)

    shapes: List[Dict[str, Any]] = []
    extra_annots: List[Dict[str, Any]] = []
    any_target_drawn = False

    for panel_idx, col in enumerate(SAMPLING_GRID_COLUMNS):
        row_i = (panel_idx // 4) + 1
        col_i = (panel_idx % 4) + 1
        axis_idx = panel_idx + 1
        resolved = resolve_manifest_column(df, col)

        if resolved not in df.columns:
            extra_annots.append(
                dict(
                    x=0.5,
                    y=0.5,
                    xref=_axis_ref("x", axis_idx, domain=True),
                    yref=_axis_ref("y", axis_idx, domain=True),
                    text="Unavailable",
                    showarrow=False,
                    font=dict(size=11, color=ACADEMIC_SLATE),
                )
            )
            continue

        all_vals = pd.to_numeric(df[resolved], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if all_vals.size >= 2 and float(np.max(all_vals)) > float(np.min(all_vals)):
            v_min = float(np.min(all_vals))
            v_max = float(np.max(all_vals))
            bin_size = (v_max - v_min) / 16.0
            xbins_cfg: Optional[Dict[str, float]] = dict(
                start=v_min, end=v_max + 1e-9 * (v_max - v_min), size=bin_size
            )
        else:
            xbins_cfg = None

        for g_idx, raw_grp in enumerate(ordered_grps):
            sub = df.loc[grp_series == raw_grp]
            if sub.empty:
                continue
            vals = pd.to_numeric(sub[resolved], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                continue
            disp_name = _human_group_label(raw_grp)
            color = _color_for_key(raw_grp, g_idx, palette_lookup)

            hist_kwargs: Dict[str, Any] = dict(
                x=vals,
                name=disp_name,
                legendgroup=raw_grp,
                showlegend=(panel_idx == 0),
                opacity=0.60,
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.5)),
                hovertemplate=(
                    f"<b>{disp_name}</b><br>"
                    f"{human_label(col)}: %{{x:.4g}}<br>"
                    "Count: %{y}<extra></extra>"
                ),
            )
            if xbins_cfg is not None:
                hist_kwargs["xbins"] = xbins_cfg
            else:
                hist_kwargs["nbinsx"] = 14

            fig.add_trace(go.Histogram(**hist_kwargs), row=row_i, col=col_i)

        # Calibrated field target vertical dashed marker
        target_val = ODD_TARGETS.get(col)
        if target_val is not None:
            any_target_drawn = True
            shapes.append(
                _vline_shape(
                    float(target_val),
                    xref=_axis_ref("x", axis_idx),
                    yref=_axis_ref("y", axis_idx, domain=True),
                    color=ACADEMIC_CRIMSON,
                    width=1.8,
                    dash="dash",
                )
            )
            extra_annots.append(
                dict(
                    x=float(target_val),
                    y=0.98,
                    xref=_axis_ref("x", axis_idx),
                    yref=_axis_ref("y", axis_idx, domain=True),
                    text=_ODD_TARGET_ANNOTATIONS.get(col, f"Target: {target_val:g}"),
                    showarrow=False,
                    xanchor="left",
                    yanchor="top",
                    bgcolor="rgba(255, 255, 255, 0.85)",
                    borderpad=2,
                    font=dict(size=9.5, color=ACADEMIC_CRIMSON, family=ACADEMIC_FONT_FAMILY),
                )
            )

        if col_i == 1:
            fig.update_yaxes(title_text="Scenario Count", row=row_i, col=col_i)

    # Legend entry for calibrated field target dashed line
    if any_target_drawn:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name="Calibrated Field Target",
                line=dict(color=ACADEMIC_CRIMSON, width=1.8, dash="dash"),
                showlegend=True,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    existing_annots = [a.to_plotly_json() for a in fig.layout.annotations] if fig.layout.annotations else []
    scope_txt = "Main Pool Only (Excl. OOD)" if exclude_ood else "Full Pool (Incl. OOD Packs)"
    n_leg = len(ordered_grps) + (1 if any_target_drawn else 0)
    return _apply_common_layout(
        fig,
        title=title or f"Physical Parameter Sampling Distributions — {scope_txt} (N = {len(df)})",
        height=620,
        margin=dict(l=64, r=28, t=108, b=48),
        extra_layout={
            "barmode": "overlay",
            "shapes": shapes,
            "annotations": existing_annots + extra_annots,
        },
        has_subplot_titles=True,
        legend_rows=2 if n_leg > 6 else 1,
    )


def plot_split_and_family_breakdown(
    manifest_df: pd.DataFrame,
    *,
    title: Optional[str] = None,
) -> go.Figure:
    """Horizontal stacked bar chart of scenario counts across event families broken down by split."""
    df = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    fig = go.Figure()

    if df.empty or "event_family" not in df.columns:
        fig.add_annotation(
            text="No event-family breakdown available in the active manifest",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig,
            title=title or "Scenario Breakdown by Event Family and Split",
            height=440,
            show_legend=False,
        )

    splits_col = df["split"].astype(str) if "split" in df.columns else pd.Series("train", index=df.index)
    fams_col = df["event_family"].astype(str)

    ctab = pd.crosstab(fams_col, splits_col)
    present_splits = _ordered_groups(ctab.columns.tolist(), "split")
    ctab = ctab.reindex(columns=present_splits, fill_value=0)
    totals = ctab.sum(axis=1)

    # Order main families first (by descending count, then canonical order), OOD families below
    is_ood_fam = pd.Series(
        [str(f).lower().startswith("ood") for f in ctab.index],
        index=ctab.index,
    )
    order_df = pd.DataFrame(
        {
            "is_ood": is_ood_fam.astype(int),
            "neg_total": -totals.astype(int),
            "canon": [
                EVENT_FAMILY_ORDER.index(f) if f in EVENT_FAMILY_ORDER else 999
                for f in ctab.index
            ],
        },
        index=ctab.index,
    ).sort_values(["is_ood", "neg_total", "canon"])

    # Reverse for horizontal Plotly bars so the top-ranked family renders at the top
    ordered_fams = list(order_df.index)[::-1]
    y_labels = [_human_group_label(f) for f in ordered_fams]
    max_total = max(int(totals.max()), 1)

    for s_idx, sp in enumerate(present_splits):
        counts = [int(ctab.loc[f, sp]) for f in ordered_fams]
        if sum(counts) == 0:
            continue
        sp_label = _human_group_label(sp)
        color = _color_for_key(sp, s_idx, SPLIT_COLORS)
        text_labels = [
            str(c) if (c > 0 and c >= max(1, int(0.05 * max_total))) else ""
            for c in counts
        ]
        fig.add_trace(
            go.Bar(
                y=y_labels,
                x=counts,
                orientation="h",
                name=sp_label,
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.8)),
                text=text_labels,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=10.5, color="#FFFFFF", family=ACADEMIC_FONT_FAMILY),
                customdata=[int(totals.loc[f]) for f in ordered_fams],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"Split: {sp_label}<br>"
                    "Scenarios: %{x} (of %{customdata} total)<extra></extra>"
                ),
            )
        )

    # Crisp right-side total count labels
    total_vals = [int(totals.loc[f]) for f in ordered_fams]
    fig.add_trace(
        go.Scatter(
            x=[v + max(0.35, max_total * 0.025) for v in total_vals],
            y=y_labels,
            mode="text",
            text=[f"{v}" for v in total_vals],
            textposition="middle right",
            textfont=dict(size=11, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_xaxes(
        title_text="Number of Accepted Scenarios",
        range=[0.0, float(max_total) * 1.18],
    )
    fig.update_yaxes(title_text="", showgrid=False)

    height = max(390, 42 * len(ordered_fams) + 125)
    return _apply_common_layout(
        fig,
        title=title or f"Scenario Composition Across Event Families and Splits (N = {len(df)})",
        height=height,
        margin=dict(l=200, r=42, t=92, b=54),
        extra_layout={"barmode": "stack", "bargap": 0.24},
        legend_rows=2 if len(present_splits) > 5 else 1,
    )


# ==============================================================================
# Module 1: Pool Overview, 7D Hypercube (Omega) & Split Hygiene
# ==============================================================================


def plot_omega_scatter(
    manifest_df: pd.DataFrame,
    x_col: str = "alpha_eps",
    y_col: str = "p_anchor_bar",
    *,
    color_by: str = "split",
    rejection_df: Optional[pd.DataFrame] = None,
    odd_targets: Optional[Mapping[str, float]] = None,
    train_containment: Optional[Mapping[str, Mapping[str, Any]]] = None,
    selected_scenario_id: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """2D parameter-space scatter with marginal histograms, calibrated field crosshairs & rejected overlay."""
    df = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    x_resolved = resolve_manifest_column(df, x_col)
    y_resolved = resolve_manifest_column(df, y_col)
    x_lbl = human_label(x_col)
    y_lbl = human_label(y_col)

    fig = make_subplots(
        rows=2,
        cols=2,
        column_widths=[0.82, 0.18],
        row_heights=[0.18, 0.82],
        vertical_spacing=0.025,
        horizontal_spacing=0.025,
        shared_xaxes=True,
        shared_yaxes=True,
    )

    if df.empty or x_resolved not in df.columns or y_resolved not in df.columns:
        fig.add_annotation(
            text=f"No data available for {x_lbl} vs. {y_lbl}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or f"Parameter Space Explorer: {x_lbl} vs. {y_lbl}", height=560
        )

    # Resolve color grouping column (handle ode_method absent in v4.1 manifests)
    if color_by in df.columns:
        group_series = df[color_by].astype(str)
    elif color_by == "ode_method":
        group_series = pd.Series("BDF", index=df.index, dtype="object")
    else:
        group_series = df["split"].astype(str) if "split" in df.columns else pd.Series("all", index=df.index)

    palette_lookup = (
        SPLIT_COLORS
        if color_by == "split"
        else EVENT_FAMILY_COLORS
        if color_by == "event_family"
        else None
    )

    groups = _ordered_groups(group_series.tolist(), color_by)
    scatter_cls = go.Scatter if len(df) <= 2000 else go.Scattergl

    for idx, grp_val in enumerate(groups):
        mask = group_series == grp_val
        sub = df.loc[mask]
        x_vals = _extract_display_values(sub, x_col)
        y_vals = _extract_display_values(sub, y_col)
        sids = (
            sub["scenario_id"].astype(str).to_numpy()
            if "scenario_id" in sub.columns
            else np.arange(len(sub)).astype(str)
        )
        splits = (
            sub["split"].astype(str).map(_human_group_label).to_numpy()
            if "split" in sub.columns
            else np.full(len(sub), "")
        )
        fams = (
            sub["event_family"].astype(str).map(_human_group_label).to_numpy()
            if "event_family" in sub.columns
            else np.full(len(sub), "")
        )
        customdata = np.column_stack((sids, splits, fams))
        color = _color_for_key(str(grp_val), idx, palette_lookup)
        disp_grp = _human_group_label(grp_val)

        fig.add_trace(
            scatter_cls(
                x=x_vals,
                y=y_vals,
                mode="markers",
                name=disp_grp,
                legendgroup=str(grp_val),
                marker=dict(size=8, color=color, opacity=0.82, line=dict(width=0.6, color="#FFFFFF")),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"{x_lbl}: %{{x:.4g}}<br>"
                    f"{y_lbl}: %{{y:.4g}}<br>"
                    "Split: %{customdata[1]} | Event Family: %{customdata[2]}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
        # Top marginal histogram (X)
        fig.add_trace(
            go.Histogram(
                x=x_vals,
                name=disp_grp,
                legendgroup=str(grp_val),
                showlegend=False,
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.4)),
                opacity=0.55,
                nbinsx=22,
            ),
            row=1,
            col=1,
        )
        # Right marginal histogram (Y)
        fig.add_trace(
            go.Histogram(
                y=y_vals,
                name=disp_grp,
                legendgroup=str(grp_val),
                showlegend=False,
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.4)),
                opacity=0.55,
                nbinsy=22,
            ),
            row=2,
            col=2,
        )

    # Gate B.3 [q05, q95] train containment box/bands
    targets = dict(ODD_TARGETS) if odd_targets is None else dict(odd_targets)
    cont = (
        dict(train_containment)
        if train_containment is not None
        else compute_train_odd_containment(
            df, odd_targets={x_col: targets.get(x_col, 0.0), y_col: targets.get(y_col, 0.0)}
        )
    )
    x_cont = cont.get(x_col) or cont.get(x_resolved)
    y_cont = cont.get(y_col) or cont.get(y_resolved)
    x_scale = 100.0 if (x_col in _RATIO_TO_PCT_COLUMNS or x_resolved in _RATIO_TO_PCT_COLUMNS) else 1.0
    y_scale = 100.0 if (y_col in _RATIO_TO_PCT_COLUMNS or y_resolved in _RATIO_TO_PCT_COLUMNS) else 1.0

    if x_cont and y_cont:
        fig.add_shape(
            type="rect",
            x0=x_cont["q05"] * x_scale,
            x1=x_cont["q95"] * x_scale,
            y0=y_cont["q05"] * y_scale,
            y1=y_cont["q95"] * y_scale,
            line=dict(color=ACADEMIC_NAVY, width=1.4, dash="dot"),
            fillcolor="rgba(27, 54, 93, 0.05)",
            row=2,
            col=1,
        )
    elif x_cont:
        fig.add_vrect(
            x0=x_cont["q05"] * x_scale,
            x1=x_cont["q95"] * x_scale,
            fillcolor="rgba(27, 54, 93, 0.05)",
            line_width=1,
            line_dash="dot",
            line_color=ACADEMIC_NAVY,
            row=2,
            col=1,
        )
    elif y_cont:
        fig.add_hrect(
            y0=y_cont["q05"] * y_scale,
            y1=y_cont["q95"] * y_scale,
            fillcolor="rgba(27, 54, 93, 0.05)",
            line_width=1,
            line_dash="dot",
            line_color=ACADEMIC_NAVY,
            row=2,
            col=1,
        )

    # Calibrated field target crosshairs [1.00, 0.9215, +1.55]
    tx = targets.get(x_col, targets.get(x_resolved))
    ty = targets.get(y_col, targets.get(y_resolved))
    if tx is not None:
        fig.add_vline(
            x=float(tx) * x_scale,
            line=dict(color=ACADEMIC_CRIMSON, width=1.5, dash="dash"),
            row=2,
            col=1,
        )
    if ty is not None:
        fig.add_hline(
            y=float(ty) * y_scale,
            line=dict(color=ACADEMIC_CRIMSON, width=1.5, dash="dash"),
            row=2,
            col=1,
        )
    if tx is not None and ty is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(tx) * x_scale],
                y=[float(ty) * y_scale],
                mode="markers",
                name="Calibrated Field Target",
                marker=dict(
                    symbol="diamond",
                    size=11,
                    color=ACADEMIC_CRIMSON,
                    line=dict(width=1.4, color="#FFFFFF"),
                ),
                hovertemplate=(
                    "<b>Calibrated Field Target</b><br>"
                    f"{x_lbl}: {float(tx) * x_scale:.4g}<br>"
                    f"{y_lbl}: {float(ty) * y_scale:.4g}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

    # Rejected draws overlay
    if rejection_df is not None and not rejection_df.empty:
        rx_col = resolve_manifest_column(rejection_df, x_col)
        ry_col = resolve_manifest_column(rejection_df, y_col)
        if rx_col in rejection_df.columns and ry_col in rejection_df.columns:
            reasons = (
                rejection_df["reason_code"].astype(str)
                if "reason_code" in rejection_df.columns
                else pd.Series("REJECTED", index=rejection_df.index)
            )
            for reason in sorted(reasons.unique().tolist()):
                rsub = rejection_df.loc[reasons == reason]
                reason_lbl = reason.replace("_", " ").title()
                fig.add_trace(
                    scatter_cls(
                        x=_extract_display_values(rsub, x_col),
                        y=_extract_display_values(rsub, y_col),
                        mode="markers",
                        name=f"Rejected ({reason_lbl})",
                        marker=dict(symbol="x", size=9.5, color=ACADEMIC_CRIMSON, line=dict(width=1.8)),
                        hovertemplate=(
                            f"<b>Rejected ({reason_lbl})</b><br>"
                            f"{x_lbl}: %{{x:.4g}}<br>{y_lbl}: %{{y:.4g}}<extra></extra>"
                        ),
                    ),
                    row=2,
                    col=1,
                )

    # Highlight globally selected scenario_id
    if selected_scenario_id and "scenario_id" in df.columns:
        sel = df[df["scenario_id"].astype(str) == str(selected_scenario_id)]
        if not sel.empty:
            fig.add_trace(
                go.Scatter(
                    x=_extract_display_values(sel, x_col),
                    y=_extract_display_values(sel, y_col),
                    mode="markers",
                    name=f"Selected ({selected_scenario_id})",
                    marker=dict(
                        symbol="star",
                        size=15,
                        color="#F59E0B",
                        line=dict(width=1.5, color=ACADEMIC_TEXT),
                    ),
                    customdata=sel[["scenario_id"]].astype(str).to_numpy(),
                    hovertemplate=(
                        f"<b>Selected: {selected_scenario_id}</b><br>"
                        f"{x_lbl}: %{{x:.4g}}<br>{y_lbl}: %{{y:.4g}}<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=x_lbl, row=2, col=1)
    fig.update_yaxes(title_text=y_lbl, row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Count", row=2, col=2)

    n_leg = len(groups) + (1 if selected_scenario_id else 0) + (1 if (tx is not None and ty is not None) else 0)
    return _apply_common_layout(
        fig,
        title=title or f"Parameter Space Explorer: {x_lbl} vs. {y_lbl}",
        height=600,
        legend_rows=2 if n_leg > 5 else 1,
    )


def plot_quintile_acceptance_heatmap(
    quintile_result_or_manifest: Union[Mapping[str, Any], pd.DataFrame],
    rejection_df: Optional[pd.DataFrame] = None,
    *,
    min_cell_floor: float = MIN_CELL_ACCEPTANCE_FLOOR,
    title: Optional[str] = None,
) -> go.Figure:
    """Render Gate A.1 5×5 (Wall Roughness × Anchor Pressure quintile) acceptance heatmap."""
    if isinstance(quintile_result_or_manifest, pd.DataFrame):
        qres = compute_quintile_acceptance_matrix(
            quintile_result_or_manifest, rejection_df, min_cell_floor=min_cell_floor
        )
    else:
        qres = dict(quintile_result_or_manifest)

    rate_mat = np.asarray(qres["rate_matrix"], dtype=np.float64)
    acc_mat = np.asarray(qres["accepted_matrix"], dtype=np.int64)
    tot_mat = np.asarray(qres["total_matrix"], dtype=np.int64)
    x_labels = list(qres["p_anchor_labels"])
    y_labels = list(qres["alpha_labels"])

    text_mat: List[List[str]] = []
    hover_mat: List[List[str]] = []
    for i in range(rate_mat.shape[0]):
        t_row: List[str] = []
        h_row: List[str] = []
        for j in range(rate_mat.shape[1]):
            if tot_mat[i, j] == 0 or not np.isfinite(rate_mat[i, j]):
                t_row.append("—")
                h_row.append(
                    f"Roughness Quintile: {y_labels[i]}<br>"
                    f"Anchor Pressure Quintile: {x_labels[j]}<br>Empty cell (0/0)"
                )
            else:
                pct = 100.0 * rate_mat[i, j]
                t_row.append(f"{pct:.0f}%<br>({acc_mat[i, j]}/{tot_mat[i, j]})")
                h_row.append(
                    f"Roughness Quintile: {y_labels[i]}<br>"
                    f"Anchor Pressure Quintile: {x_labels[j]}<br>"
                    f"Acceptance: {pct:.1f}% ({acc_mat[i, j]}/{tot_mat[i, j]})"
                )
        text_mat.append(t_row)
        hover_mat.append(h_row)

    colorscale = [
        [0.0, ACADEMIC_CRIMSON],
        [0.68, ACADEMIC_AMBER],
        [float(min_cell_floor), "#E2E8F0"],
        [0.92, "#5EEAD4"],
        [1.0, ACADEMIC_TEAL],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=rate_mat,
            x=x_labels,
            y=y_labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=11, family=ACADEMIC_FONT_FAMILY),
            customdata=hover_mat,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=colorscale,
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Acceptance", tickformat=".0%"),
        )
    )
    fig.update_xaxes(title_text="Inlet Anchor Pressure Quintile (bar abs)")
    fig.update_yaxes(title_text="Wall Roughness Multiplier Quintile (−)")
    overall = float(qres.get("overall_acceptance", 0.0)) * 100.0
    min_c = float(qres.get("min_cell_acceptance", 0.0)) * 100.0
    return _apply_common_layout(
        fig,
        title=title
        or f"Conditional Acceptance Heatmap (Overall {overall:.1f}%, Min Cell {min_c:.1f}%)",
        height=450,
        show_legend=False,
    )


def plot_event_family_acceptance(
    family_df_or_manifest: pd.DataFrame,
    rejection_df: Optional[pd.DataFrame] = None,
    *,
    min_acceptance_floor: float = MIN_CELL_ACCEPTANCE_FLOOR,
    title: Optional[str] = None,
) -> go.Figure:
    """Render Gate A.1 acceptance-rate bars per event family with 80% floor line."""
    if {"event_family", "acceptance_rate", "accepted", "total"}.issubset(
        family_df_or_manifest.columns
    ):
        fdf = family_df_or_manifest.copy()
    else:
        fdf = compute_event_family_acceptance(
            family_df_or_manifest, rejection_df, min_acceptance_floor=min_acceptance_floor
        )

    fig = go.Figure()
    if fdf.empty:
        fig.add_annotation(
            text="No event families available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or "Event Family Acceptance", height=420, show_legend=False
        )

    rates = fdf["acceptance_rate"].to_numpy(dtype=np.float64) * 100.0
    colors = [
        ACADEMIC_TEAL if r >= min_acceptance_floor * 100.0 else ACADEMIC_CRIMSON for r in rates
    ]
    labels = [
        f"{r:.1f}% ({int(a)}/{int(t)})"
        for r, a, t in zip(rates, fdf["accepted"], fdf["total"])
    ]
    x_disp = [_human_group_label(f) for f in fdf["event_family"].astype(str).tolist()]

    fig.add_trace(
        go.Bar(
            x=x_disp,
            y=rates,
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.8)),
            text=labels,
            textposition="outside",
            textfont=dict(size=10.5, color=ACADEMIC_TEXT),
            hovertemplate="<b>%{x}</b><br>Acceptance Rate: %{text}<extra></extra>",
        )
    )
    fig.add_hline(
        y=float(min_acceptance_floor) * 100.0,
        line=dict(color=ACADEMIC_CRIMSON, width=1.6, dash="dash"),
        annotation_text=f"Minimum Acceptance Floor ({min_acceptance_floor * 100:.0f}%)",
        annotation_position="bottom right",
        annotation_font=dict(size=10.5, color=ACADEMIC_CRIMSON),
    )
    fig.update_yaxes(title_text="Acceptance Rate (%)", range=[0.0, 114.0])
    fig.update_xaxes(title_text="Event Family", tickangle=-22)
    return _apply_common_layout(
        fig,
        title=title or "Event Family Acceptance Summary",
        height=450,
        margin=dict(l=68, r=32, t=66, b=98),
        show_legend=False,
    )


def plot_choke_boundary_scatter(
    manifest_df: pd.DataFrame,
    *,
    rejection_df: Optional[pd.DataFrame] = None,
    choke_df: Optional[pd.DataFrame] = None,
    color_by: str = "alpha_eps",
    p_out_steady_floor_bar: float = DEFAULT_P_OUT_STEADY_FLOOR_BAR,
    selected_scenario_id: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Plot Steady-State Flow vs. Anchor Pressure feasibility scatter with 38 bar choke curves."""
    df = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    curves = (
        choke_df.copy()
        if choke_df is not None
        else compute_choke_boundary_curve(p_out_steady_floor_bar=p_out_steady_floor_bar)
    )

    fig = go.Figure()

    if not df.empty and {"m_ss_kg_s", "p_anchor_bar"}.issubset(df.columns):
        sids = (
            df["scenario_id"].astype(str).to_numpy()
            if "scenario_id" in df.columns
            else np.arange(len(df)).astype(str)
        )
        splits = (
            df["split"].astype(str).map(_human_group_label).to_numpy()
            if "split" in df.columns
            else np.full(len(df), "")
        )
        alphas = df["alpha_eps"].to_numpy(dtype=np.float64) if "alpha_eps" in df.columns else np.ones(len(df))
        customdata = np.column_stack((sids, splits, np.round(alphas, 3)))
        scatter_cls = go.Scatter if len(df) <= 2000 else go.Scattergl

        if color_by == "alpha_eps" and "alpha_eps" in df.columns:
            fig.add_trace(
                scatter_cls(
                    x=df["m_ss_kg_s"].to_numpy(dtype=np.float64),
                    y=df["p_anchor_bar"].to_numpy(dtype=np.float64),
                    mode="markers",
                    name="Accepted Scenarios",
                    marker=dict(
                        size=8,
                        color=alphas,
                        colorscale="Cividis",
                        showscale=True,
                        colorbar=dict(title="Roughness (−)", x=1.02),
                        opacity=0.86,
                        line=dict(width=0.5, color="#FFFFFF"),
                    ),
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Steady Mass Flow: %{x:.2f} kg/s<br>"
                        "Anchor Pressure: %{y:.2f} bar abs<br>"
                        "Split: %{customdata[1]} | Roughness Multiplier: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
        else:
            col = color_by if color_by in df.columns else "split"
            palette_lookup = SPLIT_COLORS if col == "split" else EVENT_FAMILY_COLORS if col == "event_family" else None
            for idx, grp_val in enumerate(_ordered_groups(df[col].astype(str).tolist(), col)):
                sub = df[df[col].astype(str) == grp_val]
                c_sub = np.column_stack(
                    (
                        sub["scenario_id"].astype(str).to_numpy(),
                        sub["split"].astype(str).map(_human_group_label).to_numpy()
                        if "split" in sub.columns
                        else np.full(len(sub), ""),
                    )
                )
                fig.add_trace(
                    scatter_cls(
                        x=sub["m_ss_kg_s"].to_numpy(dtype=np.float64),
                        y=sub["p_anchor_bar"].to_numpy(dtype=np.float64),
                        mode="markers",
                        name=_human_group_label(grp_val),
                        marker=dict(
                            size=8,
                            color=_color_for_key(grp_val, idx, palette_lookup),
                            opacity=0.84,
                            line=dict(width=0.5, color="#FFFFFF"),
                        ),
                        customdata=c_sub,
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            "Steady Mass Flow: %{x:.2f} kg/s<br>"
                            "Anchor Pressure: %{y:.2f} bar abs<extra></extra>"
                        ),
                    )
                )

    # Analytical choke boundary curves (P_out_steady == 38.0 bar)
    curve_colors = [ACADEMIC_TEAL, ACADEMIC_NAVY, ACADEMIC_CRIMSON]
    curve_dashes = ["dot", "solid", "dash"]
    if not curves.empty:
        for idx, alpha_val in enumerate(sorted(curves["alpha_eps"].unique().tolist())):
            sub_c = curves[curves["alpha_eps"] == alpha_val].sort_values("p_anchor_bar")
            fig.add_trace(
                go.Scatter(
                    x=sub_c["m_max_feasible_kg_s"].to_numpy(dtype=np.float64),
                    y=sub_c["p_anchor_bar"].to_numpy(dtype=np.float64),
                    mode="lines",
                    name=f"Choke Limit (P<sub>out</sub>={p_out_steady_floor_bar:.0f} bar, α={alpha_val:.2f})",
                    line=dict(
                        color=curve_colors[idx % len(curve_colors)],
                        width=2.2,
                        dash=curve_dashes[idx % len(curve_dashes)],
                    ),
                    hovertemplate=(
                        f"Hydraulic Choke (Roughness α={alpha_val:.2f})<br>"
                        "Max Feasible Flow: %{x:.2f} kg/s<br>"
                        "Anchor Pressure: %{y:.2f} bar abs<extra></extra>"
                    ),
                )
            )

    # Rejected draws overlay
    if (
        rejection_df is not None
        and not rejection_df.empty
        and {"m_ss_kg_s", "p_anchor_bar"}.issubset(rejection_df.columns)
    ):
        reasons = (
            rejection_df["reason_code"].astype(str)
            if "reason_code" in rejection_df.columns
            else pd.Series("REJECTED", index=rejection_df.index)
        )
        for reason in sorted(reasons.unique().tolist()):
            rsub = rejection_df.loc[reasons == reason]
            reason_lbl = reason.replace("_", " ").title()
            fig.add_trace(
                go.Scatter(
                    x=rsub["m_ss_kg_s"].to_numpy(dtype=np.float64),
                    y=rsub["p_anchor_bar"].to_numpy(dtype=np.float64),
                    mode="markers",
                    name=f"Rejected ({reason_lbl})",
                    marker=dict(symbol="x", size=9.5, color=ACADEMIC_CRIMSON, line=dict(width=1.8)),
                )
            )

    if selected_scenario_id and not df.empty and "scenario_id" in df.columns:
        sel = df[df["scenario_id"].astype(str) == str(selected_scenario_id)]
        if not sel.empty:
            fig.add_trace(
                go.Scatter(
                    x=sel["m_ss_kg_s"].to_numpy(dtype=np.float64),
                    y=sel["p_anchor_bar"].to_numpy(dtype=np.float64),
                    mode="markers",
                    name=f"Selected ({selected_scenario_id})",
                    marker=dict(
                        symbol="star",
                        size=15,
                        color="#F59E0B",
                        line=dict(width=1.5, color=ACADEMIC_TEXT),
                    ),
                    customdata=sel[["scenario_id"]].astype(str).to_numpy(),
                )
            )

    fig.update_xaxes(title_text=human_label("m_ss_kg_s"))
    fig.update_yaxes(title_text=human_label("p_anchor_bar"))
    return _apply_common_layout(
        fig,
        title=title
        or f"Hydraulic Choke Feasibility Boundary (Outlet Floor = {p_out_steady_floor_bar:.1f} bar abs)",
        height=530,
        margin=dict(l=68, r=84 if color_by == "alpha_eps" else 36, t=96, b=56),
        legend_rows=2,
    )


# ==============================================================================
# Module 2: 240h Spatiotemporal Trajectory & Conservation Inspector
# ==============================================================================


def plot_trajectory_4panel(
    traj: Union[Mapping[str, Any], pa.Table],
    *,
    scenario_id: Optional[str] = None,
    show_residual_inset: bool = True,
    trip_pressure_bar_abs: float = HRM_TRIP_PRESSURE_BAR_ABS,
    title: Optional[str] = None,
) -> go.Figure:
    """4-panel synchronized 240 h trajectory inspector with dual-scale mass conservation residuals.

    Panel 4 displays pipeline linepack inventory (tonnes) alongside legible barotropic mass
    conservation error (%) and thermal breathing residual (%) — using an independent dual-axis
    scale on the residual panel so micro-percent barotropic residuals (~10⁻⁵%) and thermal
    breathing (~1–2%) are simultaneously resolved without squashing.
    """
    diag = compute_trajectory_conservation_diagnostics(traj)
    t_h = diag["t_h"]

    baro_pct = np.asarray(diag["baro_residual_pct"], dtype=np.float64)
    eos_pct = np.asarray(diag["eos_residual_pct"], dtype=np.float64)
    max_baro_pct = float(diag["max_abs_baro_pct"])
    max_eos_pct = float(diag["max_abs_eos_pct"])

    if show_residual_inset:
        n_rows = 5
        row_heights = [0.23, 0.21, 0.16, 0.20, 0.20]
        specs = [
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
        ]
        subtitles = (
            "1. Boundary Pressures & Spatial Envelope (bar abs)",
            "2. Station Mass Flows — Instantaneous vs. Step-Averaged Quadrature (kg/s)",
            "3. Gas Temperature Dynamics (K)",
            "4a. Pipeline Linepack Inventory — EOS vs. Barotropic vs. Boundary Integral (tonnes)",
            "4b. Mass Conservation Residuals — Barotropic Error (Left) vs. Thermal Breathing (Right) (%)",
        )
        height = 1040
    else:
        n_rows = 4
        row_heights = [0.28, 0.26, 0.19, 0.27]
        specs = [
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
        ]
        subtitles = (
            "1. Boundary Pressures & Spatial Envelope (bar abs)",
            "2. Station Mass Flows — Instantaneous vs. Step-Averaged Quadrature (kg/s)",
            "3. Gas Temperature Dynamics (K)",
            "4. Pipeline Linepack Inventory (tonnes) & Mass Conservation Residual (%)",
        )
        height = 880

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.052,
        row_heights=row_heights,
        subplot_titles=subtitles,
        specs=specs,
    )

    # Panel 1: Pressures + Spatial Ribbon + HRM Trip Pressure Line
    fig.add_trace(
        go.Scatter(
            x=t_h,
            y=diag["P_max_bar"],
            mode="lines",
            line=dict(width=0),
            name="Spatial Maximum Pressure",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_h,
            y=diag["P_min_bar"],
            mode="lines",
            fill="tonexty",
            fillcolor=_hex_to_rgba(ACADEMIC_NAVY, 0.10),
            line=dict(width=0),
            name="Spatial Pressure Envelope",
            hovertemplate="Spatial Min Pressure: %{y:.2f} bar abs<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["P_in_bar"],
            mode="lines",
            name="Inlet Pressure (KBA)",
            line=dict(color=ACADEMIC_NAVY, width=2.0),
            hovertemplate="Inlet Pressure: %{y:.2f} bar abs<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["P_out_bar"],
            mode="lines",
            name="Outlet Pressure (HRM)",
            line=dict(color=ACADEMIC_AMBER, width=2.0),
            hovertemplate="Outlet Pressure: %{y:.2f} bar abs<extra></extra>",
        ),
        row=1,
        col=1,
    )

    shapes: List[Dict[str, Any]] = []
    extra_annots: List[Dict[str, Any]] = []
    shapes.append(
        _hline_shape(
            float(trip_pressure_bar_abs),
            xref="x domain",
            yref="y",
            color=ACADEMIC_CRIMSON,
            width=1.4,
            dash="dash",
        )
    )
    extra_annots.append(
        dict(
            x=0.995,
            y=float(trip_pressure_bar_abs),
            xref="x domain",
            yref="y",
            text=f"Outlet Trip Limit ({trip_pressure_bar_abs:.2f} bar abs)",
            showarrow=False,
            xanchor="right",
            yanchor="top",
            font=dict(size=10, color=ACADEMIC_CRIMSON, family=ACADEMIC_FONT_FAMILY),
        )
    )

    # Panel 2: Instantaneous vs. 16-pt Gauss-Legendre Interval Mean Mass Flows
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["m_in_inst_kg_s"],
            mode="lines",
            name="Inlet Flow (Instantaneous)",
            line=dict(color=ACADEMIC_NAVY, width=1.2, dash="dot"),
            hovertemplate="Inlet Flow (Inst.): %{y:.2f} kg/s<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["m_in_quad_kg_s"],
            mode="lines",
            name="Inlet Flow (Interval Mean)",
            line=dict(color=ACADEMIC_NAVY, width=2.0, shape="vh"),
            hovertemplate="Inlet Flow (Mean): %{y:.2f} kg/s<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["m_out_inst_kg_s"],
            mode="lines",
            name="Outlet Flow (Instantaneous)",
            line=dict(color=ACADEMIC_AMBER, width=1.2, dash="dot"),
            hovertemplate="Outlet Flow (Inst.): %{y:.2f} kg/s<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["m_out_quad_kg_s"],
            mode="lines",
            name="Outlet Flow (Interval Mean)",
            line=dict(color=ACADEMIC_AMBER, width=2.0, shape="vh"),
            hovertemplate="Outlet Flow (Mean): %{y:.2f} kg/s<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Panel 3: Two-Scale Thermal Dynamics
    fig.add_trace(
        go.Scatter(
            x=t_h,
            y=diag["T_max_K"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_h,
            y=diag["T_min_K"],
            mode="lines",
            fill="tonexty",
            fillcolor=_hex_to_rgba(ACADEMIC_TEAL, 0.12),
            line=dict(width=0),
            name="Spatial Temperature Spread",
            hoverinfo="skip",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["T_in_K"],
            mode="lines",
            name="Inlet Temperature (KBA)",
            line=dict(color=ACADEMIC_CRIMSON, width=1.8),
            hovertemplate="Inlet Temperature: %{y:.2f} K<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["T_out_K"],
            mode="lines",
            name="Outlet Temperature (HRM)",
            line=dict(color=ACADEMIC_TEAL, width=1.8),
            hovertemplate="Outlet Temperature: %{y:.2f} K<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # Panel 4: Pipeline Linepack Inventory (tonnes)
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["linepack_eos_tonnes"],
            mode="lines",
            name="Linepack EOS (GERG-2008)",
            line=dict(color=ACADEMIC_NAVY, width=2.0),
            hovertemplate="EOS Linepack: %{y:,.1f} t<extra></extra>",
        ),
        row=4,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["linepack_baro_tonnes"],
            mode="lines",
            name="Linepack Barotropic (Solver)",
            line=dict(color=ACADEMIC_TEAL, width=1.8, dash="dash"),
            hovertemplate="Barotropic Linepack: %{y:,.1f} t<extra></extra>",
        ),
        row=4,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_h,
            y=diag["linepack_flow_tonnes"],
            mode="lines",
            name="Linepack Boundary Integral",
            line=dict(color=ACADEMIC_AMBER, width=1.6, dash="dot"),
            hovertemplate="Boundary Integral Linepack: %{y:,.1f} t<extra></extra>",
        ),
        row=4,
        col=1,
        secondary_y=False,
    )

    if show_residual_inset:
        # Row 5 Dual-Axis: Left = Barotropic Residual (%) auto-scaled; Right = Thermal Breathing (%) vs ±2.50%
        fig.add_trace(
            go.Scattergl(
                x=t_h,
                y=baro_pct,
                mode="lines",
                name="Barotropic Error (Left Axis, %)",
                line=dict(color=ACADEMIC_TEAL, width=1.9),
                hovertemplate="Barotropic Mass Error: %{y:+.3e}%<extra></extra>",
            ),
            row=5,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scattergl(
                x=t_h,
                y=eos_pct,
                mode="lines",
                name="Thermal Breathing (Right Axis, %)",
                line=dict(color=ACADEMIC_INDIGO, width=1.8, dash="dash"),
                hovertemplate="Thermal Breathing Deviation: %{y:+.3f}%<extra></extra>",
            ),
            row=5,
            col=1,
            secondary_y=True,
        )

        # Zero reference line & ±2.50% thermal breathing physical tolerance on secondary y-axis (y6)
        shapes.extend(
            [
                _hline_shape(0.0, xref="x5 domain", yref="y5", color=ACADEMIC_SLATE, width=0.9, dash="dot"),
                _hline_shape(2.50, xref="x5 domain", yref="y6", color=ACADEMIC_CRIMSON, width=1.3, dash="dash"),
                _hline_shape(-2.50, xref="x5 domain", yref="y6", color=ACADEMIC_CRIMSON, width=1.3, dash="dash"),
            ]
        )
        extra_annots.append(
            dict(
                x=0.995,
                y=2.50,
                xref="x5 domain",
                yref="y6",
                text="±2.50% Breathing Limit",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(size=10, color=ACADEMIC_CRIMSON, family=ACADEMIC_FONT_FAMILY),
            )
        )
        extra_annots.append(
            dict(
                x=0.008,
                y=0.96,
                xref="x5 domain",
                yref="y5 domain",
                text=(
                    f"Peak Barotropic: {_fmt_pct_html(max_baro_pct)} (limit 0.05%)  |  "
                    f"Peak Thermal Breathing: {_fmt_pct_html(max_eos_pct)} (limit 2.50%)"
                ),
                showarrow=False,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255, 255, 255, 0.90)",
                bordercolor=ACADEMIC_GRID,
                borderwidth=1,
                borderpad=3,
                font=dict(size=10, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            )
        )
    else:
        # Compact 4-row mode: overlay Thermal Breathing (%) on Panel 4 secondary y-axis + conservation summary badge
        fig.add_trace(
            go.Scattergl(
                x=t_h,
                y=eos_pct,
                mode="lines",
                name="Thermal Breathing Residual (%)",
                line=dict(color=ACADEMIC_INDIGO, width=1.5, dash="dashdot"),
                opacity=0.80,
                hovertemplate="Thermal Breathing: %{y:+.3f}%<extra></extra>",
            ),
            row=4,
            col=1,
            secondary_y=True,
        )
        extra_annots.append(
            dict(
                x=0.008,
                y=0.96,
                xref="x4 domain",
                yref="y4 domain",
                text=(
                    f"Peak Barotropic Error: {_fmt_pct_html(max_baro_pct)} (< 0.05%)  |  "
                    f"Peak Thermal Breathing: {_fmt_pct_html(max_eos_pct)} (< 2.50%)"
                ),
                showarrow=False,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255, 255, 255, 0.92)",
                bordercolor=ACADEMIC_GRID,
                borderwidth=1,
                borderpad=3,
                font=dict(size=10, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
            )
        )

    # Shaded [0, 48 h] steady calibration prefix across all panels
    sp_end = float(diag["steady_prefix_end_h"])
    if sp_end > 0.0:
        for r in range(1, n_rows + 1):
            shapes.append(
                _vrect_shape(
                    0.0,
                    sp_end,
                    xref=_axis_ref("x", r),
                    yref=_axis_ref("y", r, domain=True),
                    fillcolor=_hex_to_rgba(ACADEMIC_TEAL, 0.07),
                )
            )
        extra_annots.append(
            dict(
                x=0.005,
                y=0.98,
                xref="x",
                yref="y domain",
                text=f"Steady Prefix [0, {sp_end:.0f} h]",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(size=10, color=ACADEMIC_TEAL, family=ACADEMIC_FONT_FAMILY),
            )
        )

    # Configure per-panel y-axes cleanly before _apply_common_layout
    fig.update_yaxes(title_text="Pressure (bar abs)", row=1, col=1)
    fig.update_yaxes(title_text="Mass Flow (kg/s)", row=2, col=1)
    fig.update_yaxes(title_text="Temperature (K)", row=3, col=1)
    fig.update_yaxes(title_text="Linepack (tonnes)", row=4, col=1, secondary_y=False)
    fig.update_xaxes(title_text="Simulation Time (h)", row=n_rows, col=1)

    if show_residual_inset:
        baro_span = max(max_baro_pct * 1.45, 1e-6)
        eos_span = max(2.85, max_eos_pct * 1.20)
        fig.update_yaxes(
            title_text="Barotropic Error (%)",
            title_font=dict(color=ACADEMIC_TEAL, size=11.5),
            tickfont=dict(color=ACADEMIC_TEAL, size=10.5),
            exponentformat="power",
            range=[-baro_span, baro_span],
            row=5,
            col=1,
            secondary_y=False,
        )
        fig.update_yaxes(
            title_text="Thermal Breathing (%)",
            title_font=dict(color=ACADEMIC_INDIGO, size=11.5),
            tickfont=dict(color=ACADEMIC_INDIGO, size=10.5),
            range=[-eos_span, eos_span],
            showgrid=False,
            row=5,
            col=1,
            secondary_y=True,
        )
    else:
        eos_span = max(2.85, max_eos_pct * 1.25)
        fig.update_yaxes(
            title_text="Thermal Breathing (%)",
            title_font=dict(color=ACADEMIC_INDIGO, size=11.5),
            tickfont=dict(color=ACADEMIC_INDIGO, size=10.5),
            range=[-eos_span, eos_span],
            showgrid=False,
            row=4,
            col=1,
            secondary_y=True,
        )

    existing_annots = [a.to_plotly_json() for a in fig.layout.annotations] if fig.layout.annotations else []
    sid_txt = f" — {scenario_id}" if scenario_id else ""
    default_title = (
        f"240 h Pipeline Trajectory & Mass Conservation Audit{sid_txt} "
        f"(Barotropic: {_fmt_pct_html(max_baro_pct)}, Thermal Breathing: {_fmt_pct_html(max_eos_pct)})"
    )
    return _apply_common_layout(
        fig,
        title=title or default_title,
        height=height,
        margin=dict(l=76, r=76, t=144, b=54),
        extra_layout={
            "hovermode": "x unified",
            "shapes": shapes,
            "annotations": existing_annots + extra_annots,
        },
        has_subplot_titles=True,
        legend_rows=3,
    )


def plot_hovmoller_heatmap(
    traj: Union[Mapping[str, Any], pa.Table],
    *,
    field: str = "pressure_wave",
    title: Optional[str] = None,
) -> go.Figure:
    """Space-time Hovmöller heatmap for `pressure_wave`, `flow_deviation`, or `temperature`."""
    hov = compute_hovmoller_fields(traj)
    t_h = hov["t_h"]

    field_key = str(field).strip().lower()
    if field_key == "pressure_wave":
        z_mat = hov["pressure_wave_bar"].T  # (40, T)
        y_km = hov["x_nodes_km"]
        cbar_title = "Pressure Residual (bar)"
        cscale = "RdBu_r"
        zmid: Optional[float] = 0.0
        default_title = "Space-Time Evolution: Chord-Subtracted Pressure Wave (bar)"
    elif field_key == "flow_deviation":
        z_mat = hov["flow_deviation_kg_s"].T  # (39, T)
        y_km = hov["x_segments_km"]
        cbar_title = "Flow Deviation (kg/s)"
        cscale = "RdBu_r"
        zmid = 0.0
        default_title = "Space-Time Evolution: Compressible Segment Flow Deviation (kg/s)"
    elif field_key == "temperature":
        z_mat = hov["temperature_K"].T  # (40, T)
        y_km = hov["x_nodes_km"]
        cbar_title = "Gas Temperature (K)"
        cscale = "Cividis"
        zmid = None
        default_title = "Space-Time Evolution: Gas Temperature Profile (K)"
    else:
        raise ValueError(
            f"Unknown Hovmoller field {field!r}. Expected 'pressure_wave', 'flow_deviation', or 'temperature'."
        )

    hm_kwargs: Dict[str, Any] = dict(
        x=t_h,
        y=y_km,
        z=z_mat,
        colorscale=cscale,
        colorbar=dict(
            title=dict(text=cbar_title, font=dict(size=11.5, color=ACADEMIC_TEXT)),
            tickfont=dict(size=10.5, color=ACADEMIC_AXIS),
            thickness=14,
            outlinecolor=ACADEMIC_AXIS,
            outlinewidth=0.6,
        ),
        hovertemplate="Time: %{x:.2f} h<br>Distance: %{y:.1f} km<br>Value: %{z:.4g}<extra></extra>",
    )
    if zmid is not None:
        hm_kwargs["zmid"] = zmid

    fig = go.Figure(data=go.Heatmap(**hm_kwargs))
    fig.update_xaxes(title_text="Simulation Time (h)")
    fig.update_yaxes(title_text="Pipeline Distance (km, KBA 0 → HRM 450.1)")
    return _apply_common_layout(
        fig, title=title or default_title, height=470, show_legend=False
    )


def plot_spatial_profile_snapshot(
    traj: Union[Mapping[str, Any], pa.Table],
    knot_idx: int = 0,
    *,
    elevation_df: Optional[Union[pd.DataFrame, Mapping[str, Any]]] = None,
    trip_pressure_bar_abs: float = HRM_TRIP_PRESSURE_BAR_ABS,
    title: Optional[str] = None,
) -> go.Figure:
    """Synchronized 40-node pressure, 39-segment flow, temperature, and terrain elevation snapshot."""
    snap = extract_spatial_profile_snapshot(traj, knot_idx, elevation_df=elevation_df)
    x_n = snap["x_nodes_km"]
    x_s = snap["x_segments_km"]
    has_elev = snap["z_nodes_m"] is not None

    n_rows = 4 if has_elev else 3
    row_heights = [0.32, 0.26, 0.22, 0.20] if has_elev else [0.38, 0.32, 0.30]
    subtitles = (
        (
            "Pressure Profile vs. Linear Endpoint Chord (bar abs)",
            "Segment Mass Flow Along Pipeline (kg/s)",
            "Gas Temperature Profile (K)",
            "Pipeline Terrain Elevation (m)",
        )
        if has_elev
        else (
            "Pressure Profile vs. Linear Endpoint Chord (bar abs)",
            "Segment Mass Flow Along Pipeline (kg/s)",
            "Gas Temperature Profile (K)",
        )
    )

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.065,
        row_heights=row_heights,
        subplot_titles=subtitles,
    )

    # Row 1: Pressure + Linear Endpoint Chord
    fig.add_trace(
        go.Scatter(
            x=x_n,
            y=snap["P_node_bar"],
            mode="lines+markers",
            name="Nodal Pressure",
            line=dict(color=ACADEMIC_NAVY, width=2.2),
            marker=dict(size=4.5, color=ACADEMIC_NAVY),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_n,
            y=snap["P_chord_bar"],
            mode="lines",
            name="Linear Endpoint Chord",
            line=dict(color=ACADEMIC_SLATE, width=1.4, dash="dash"),
        ),
        row=1,
        col=1,
    )
    shapes: List[Dict[str, Any]] = [
        _hline_shape(
            float(trip_pressure_bar_abs),
            xref="x domain",
            yref="y",
            color=ACADEMIC_CRIMSON,
            width=1.2,
            dash="dot",
        ),
        _hline_shape(
            float(snap["m_bar_kg_s"]),
            xref="x2 domain",
            yref="y2",
            color=ACADEMIC_SLATE,
            width=1.1,
            dash="dot",
        ),
    ]

    # Row 2: Staggered 39-segment Flow + Boundary Flows
    fig.add_trace(
        go.Scatter(
            x=x_s,
            y=snap["F_seg_kg_s"],
            mode="lines+markers",
            name="Segment Mass Flow",
            line=dict(color=ACADEMIC_AMBER, width=2.0),
            marker=dict(size=4.5, color=ACADEMIC_AMBER),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, float(x_n[-1])],
            y=[snap["m_in_inst_kg_s"], snap["m_out_inst_kg_s"]],
            mode="markers",
            name="Inlet / Outlet Flow",
            marker=dict(
                symbol="diamond",
                size=9,
                color=ACADEMIC_NAVY,
                line=dict(width=1.0, color="#FFFFFF"),
            ),
        ),
        row=2,
        col=1,
    )

    # Row 3: Temperature
    fig.add_trace(
        go.Scatter(
            x=x_n,
            y=snap["T_node_K"],
            mode="lines+markers",
            name="Gas Temperature",
            line=dict(color=ACADEMIC_TEAL, width=2.0),
            marker=dict(size=4.5, color=ACADEMIC_TEAL),
        ),
        row=3,
        col=1,
    )

    fig.update_yaxes(title_text="Pressure (bar abs)", row=1, col=1)
    fig.update_yaxes(title_text="Mass Flow (kg/s)", row=2, col=1)
    fig.update_yaxes(title_text="Temperature (K)", row=3, col=1)
    fig.update_xaxes(title_text="Pipeline Distance (km, KBA 0 → HRM 450.1)", row=n_rows, col=1)

    if has_elev:
        z_m = snap["z_nodes_m"]
        fig.add_trace(
            go.Scatter(
                x=x_n,
                y=z_m,
                mode="lines",
                name="Terrain Elevation",
                fill="tozeroy",
                fillcolor=_hex_to_rgba(ACADEMIC_SLATE, 0.18),
                line=dict(color=ACADEMIC_SLATE, width=1.9),
            ),
            row=4,
            col=1,
        )
        fig.update_yaxes(title_text="Elevation (m)", row=4, col=1)

    default_title = (
        f"Spatial Pipeline Profile Snapshot — Time t = {snap['t_h']:.2f} h (Knot {snap['knot_idx']}"
        f"{', Steady Prefix' if snap['is_steady_prefix'] else ''})"
    )
    return _apply_common_layout(
        fig,
        title=title or default_title,
        height=780 if has_elev else 640,
        extra_layout={"hovermode": "x unified", "shapes": shapes},
        has_subplot_titles=True,
        legend_rows=2,
    )


# ==============================================================================
# Module 3: Phase-2 Window, Virtual SCADA H(x) & 38-Mode DST-I Explorer
# ==============================================================================


def plot_window_causal_split(
    window_a: Mapping[str, Any],
    *,
    window_b: Optional[Mapping[str, Any]] = None,
    traj_900s: Optional[Union[Mapping[str, Any], pa.Table]] = None,
    cadence_s: int = 3600,
    diff_summary: Optional[Mapping[str, Any]] = None,
    label_a: str = "Virtual SCADA",
    label_b: str = "Clean Physics",
    title: Optional[str] = None,
) -> go.Figure:
    """Visualize causal forecast window split at τ = 0 h with Virtual SCADA drift & deadband overlays."""
    X_a = np.asarray(window_a["X_hist"], dtype=np.float64)
    if X_a.ndim == 3:
        X_a = X_a[0]
    P0_a = np.asarray(window_a["P_0_ends"], dtype=np.float64).ravel()[:2]
    U_a = np.asarray(window_a["U_fut"], dtype=np.float64)
    if U_a.ndim == 3:
        U_a = U_a[0]
    P_fut = None
    if "P_ends_fut" in window_a and window_a["P_ends_fut"] is not None:
        pf = np.asarray(window_a["P_ends_fut"], dtype=np.float64)
        P_fut = pf[0] if pf.ndim == 3 else pf

    L_H = int(X_a.shape[0])
    L_F = int(U_a.shape[0])
    dt_h = float(cadence_s) / 3600.0
    t_hist_h = (np.arange(L_H, dtype=np.float64) - (L_H - 1)) * dt_h  # [-12, ..., 0]
    t_fut_h = np.arange(1, L_F + 1, dtype=np.float64) * dt_h          # [+1, ..., +168]

    diff = dict(diff_summary) if diff_summary is not None else None
    if diff is None and (window_b is not None or traj_900s is not None):
        diff = compute_ab_scada_diff(
            window_a, window_b=window_b, traj_900s=traj_900s, cadence_s=cadence_s
        )
    X_b = np.asarray(diff["X_hist_b"], dtype=np.float64) if diff is not None else None
    U_b = (
        np.asarray(diff["U_fut_b"], dtype=np.float64)
        if (diff is not None and diff.get("U_fut_b") is not None)
        else None
    )

    db_info = (
        diff["deadband"]["per_window_a"]
        if (diff is not None and isinstance(diff.get("deadband", {}).get("per_window_a"), Mapping))
        else detect_deadband_plateaus(X_a[:, 5], tol_K=0.0)
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.065,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=(
            "1. Boundary Pressures — History Observations vs. Forecast Target (bar abs)",
            "2. Mass Flows & Inlet Meter Drift — Historical vs. Scheduled Boundary Flows (kg/s)",
            "3. Gas Temperatures & Outlet DCS 0.43 K Deadband Quantization (K)",
        ),
    )

    # Panel 1: Pressures
    fig.add_trace(
        go.Scattergl(
            x=t_hist_h,
            y=X_a[:, 0],
            mode="lines+markers",
            name=f"Inlet Pressure History ({label_a})",
            line=dict(color=ACADEMIC_NAVY, width=2.0),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_hist_h,
            y=X_a[:, 3],
            mode="lines+markers",
            name=f"Outlet Pressure History ({label_a})",
            line=dict(color=ACADEMIC_AMBER, width=2.0),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    if X_b is not None:
        fig.add_trace(
            go.Scattergl(
                x=t_hist_h,
                y=X_b[:, 0],
                mode="lines",
                name=f"Inlet Pressure ({label_b})",
                line=dict(color=ACADEMIC_NAVY, width=1.3, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=t_hist_h,
                y=X_b[:, 3],
                mode="lines",
                name=f"Outlet Pressure ({label_b})",
                line=dict(color=ACADEMIC_AMBER, width=1.3, dash="dot"),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=[0.0, 0.0],
            y=[float(P0_a[0]), float(P0_a[1])],
            mode="markers",
            name="Initial State (τ = 0 h)",
            marker=dict(symbol="star", size=11, color=ACADEMIC_TEXT),
        ),
        row=1,
        col=1,
    )
    if P_fut is not None:
        fig.add_trace(
            go.Scattergl(
                x=t_fut_h,
                y=P_fut[:, 0],
                mode="lines",
                name="Inlet Pressure Target",
                line=dict(color=ACADEMIC_NAVY, width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=t_fut_h,
                y=P_fut[:, 1],
                mode="lines",
                name="Outlet Pressure Target",
                line=dict(color=ACADEMIC_AMBER, width=1.8),
            ),
            row=1,
            col=1,
        )

    # Panel 2: Mass Flows & Secular Drift
    fig.add_trace(
        go.Scattergl(
            x=t_hist_h,
            y=X_a[:, 1],
            mode="lines+markers",
            name=f"Inlet Flow Observed ({label_a})",
            line=dict(color=ACADEMIC_NAVY, width=2.0),
            marker=dict(size=5),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_hist_h,
            y=X_a[:, 4],
            mode="lines+markers",
            name=f"Outlet Flow ({label_a})",
            line=dict(color=ACADEMIC_AMBER, width=2.0),
            marker=dict(size=5),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_fut_h,
            y=U_a[:, 0],
            mode="lines",
            name="Inlet Flow Scheduled",
            line=dict(color=ACADEMIC_NAVY, width=1.8),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_fut_h,
            y=U_a[:, 2],
            mode="lines",
            name="Outlet Flow Scheduled",
            line=dict(color=ACADEMIC_AMBER, width=1.8),
        ),
        row=2,
        col=1,
    )
    if X_b is not None:
        fig.add_trace(
            go.Scattergl(
                x=t_hist_h,
                y=X_b[:, 1],
                mode="lines",
                name=f"Inlet Flow ({label_b})",
                line=dict(color=ACADEMIC_STEEL, width=1.5, dash="dash"),
            ),
            row=2,
            col=1,
        )
    if U_b is not None:
        fig.add_trace(
            go.Scattergl(
                x=t_fut_h,
                y=U_b[:, 0],
                mode="lines",
                name=f"Inlet Flow Forecast ({label_b})",
                line=dict(color=ACADEMIC_STEEL, width=1.4, dash="dot"),
            ),
            row=2,
            col=1,
        )

    # Panel 3: Temperatures & 0.43 K HRM Deadband Staircase
    fig.add_trace(
        go.Scatter(
            x=t_hist_h,
            y=X_a[:, 2],
            mode="lines+markers",
            name="Inlet Temperature History",
            line=dict(color=ACADEMIC_CRIMSON, width=1.6),
            marker=dict(size=4),
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_hist_h,
            y=X_a[:, 5],
            mode="lines+markers",
            name=f"Outlet Temperature Deadband ({db_info['n_zero_steps']} flat steps)",
            line=dict(color=ACADEMIC_TEAL, width=2.3, shape="hv"),
            marker=dict(size=5.5),
        ),
        row=3,
        col=1,
    )
    shapes: List[Dict[str, Any]] = [
        _vrect_shape(
            float(t_hist_h[pl["start_idx"]]),
            float(t_hist_h[pl["end_idx"]]),
            xref="x3",
            yref="y3 domain",
            fillcolor=_hex_to_rgba(ACADEMIC_AMBER, 0.16),
        )
        for pl in db_info.get("plateaus", [])
    ]
    if X_b is not None:
        fig.add_trace(
            go.Scatter(
                x=t_hist_h,
                y=X_b[:, 5],
                mode="lines",
                name=f"Outlet Temperature ({label_b})",
                line=dict(color=ACADEMIC_TEXT, width=1.4, dash="dot"),
            ),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Scattergl(
            x=t_fut_h,
            y=U_a[:, 1],
            mode="lines",
            name="Inlet Temperature Scheduled",
            line=dict(color=ACADEMIC_CRIMSON, width=1.5),
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=t_fut_h,
            y=U_a[:, 3],
            mode="lines",
            name="Outlet Temperature Scheduled",
            line=dict(color=ACADEMIC_TEAL, width=1.6, dash="dash"),
        ),
        row=3,
        col=1,
    )

    for r in (1, 2, 3):
        shapes.append(
            _vrect_shape(
                float(t_hist_h[0]),
                0.0,
                xref=_axis_ref("x", r),
                yref=_axis_ref("y", r, domain=True),
                fillcolor=_hex_to_rgba(ACADEMIC_NAVY, 0.05),
            )
        )
        shapes.append(
            _vline_shape(
                0.0,
                xref=_axis_ref("x", r),
                yref=_axis_ref("y", r, domain=True),
                color=ACADEMIC_TEXT,
                width=2.2,
                dash="solid",
            )
        )

    existing_annots = [a.to_plotly_json() for a in fig.layout.annotations] if fig.layout.annotations else []
    existing_annots.append(
        dict(
            x=0.0,
            y=0.98,
            xref="x",
            yref="y domain",
            text="  τ = 0 h (Forecast Origin)",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(size=10, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
        )
    )

    fig.update_yaxes(title_text="Pressure (bar abs)", row=1, col=1)
    fig.update_yaxes(title_text="Mass Flow (kg/s)", row=2, col=1)
    fig.update_yaxes(title_text="Temperature (K)", row=3, col=1)
    fig.update_xaxes(title_text="Relative Forecast Lead Time τ (h)", row=3, col=1)

    drift_note = ""
    if diff is not None and diff.get("empirical_drift_kg_s") is not None:
        m_d = diff.get("manifest_eps_drift_kg_s")
        e_d = diff["empirical_drift_kg_s"]
        drift_note = (
            f" | Empirical Drift: {e_d:+.2f} vs. Prior {m_d:+.2f} kg/s"
            if m_d is not None
            else f" | Empirical Drift: {e_d:+.2f} kg/s"
        )
    sid = str(window_a.get("scenario_id", ""))
    t0_h_str = f"t₀ = {float(window_a['t0_s']) / 3600.0:.0f} h" if window_a.get("t0_s") is not None else ""
    default_title = f"Causal Forecast Window ({sid} {t0_h_str}){drift_note}".strip()
    return _apply_common_layout(
        fig,
        title=title or default_title,
        height=820,
        margin=dict(l=72, r=36, t=144, b=54),
        extra_layout={
            "hovermode": "x unified",
            "shapes": shapes,
            "annotations": existing_annots,
        },
        has_subplot_titles=True,
        legend_rows=3,
    )


def plot_modal_spectrum_and_truncation(
    P_ends_bar: np.ndarray,
    mode_coeffs: np.ndarray,
    *,
    m_keep: int = 8,
    normalization: Optional[Mapping[str, Any]] = None,
    psi_basis: Optional[np.ndarray] = None,
    P_nodes_true_bar: Optional[np.ndarray] = None,
    lead_idx: int = 0,
    lead_h: Optional[float] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """38-mode DST-I spectrum, standardized scores, spatial reconstruction & truncation error curve."""
    ends_arr = np.asarray(P_ends_bar, dtype=np.float64)
    coeffs_arr = np.asarray(mode_coeffs, dtype=np.float64)
    if ends_arr.ndim == 2:
        k = int(np.clip(lead_idx, 0, ends_arr.shape[0] - 1))
        ends_1d = ends_arr[k]
        coeffs_1d = coeffs_arr[k]
    else:
        ends_1d = ends_arr.ravel()[:2]
        coeffs_1d = coeffs_arr.ravel()

    n_modes = int(coeffs_1d.size)
    m_k = int(np.clip(int(m_keep), 1, n_modes))

    spec_df = compute_modal_spectrum(coeffs_1d, normalization=normalization)
    if P_nodes_true_bar is not None:
        p_true = np.asarray(P_nodes_true_bar, dtype=np.float64)
        if p_true.ndim == 2:
            p_true = p_true[int(np.clip(lead_idx, 0, p_true.shape[0] - 1))]
        trunc = compute_dst1_progressive_truncation(P_nodes_bar=p_true, psi_basis=psi_basis)
    else:
        trunc = compute_dst1_progressive_truncation(
            P_ends_bar=ends_1d, mode_coeffs=coeffs_1d, psi_basis=psi_basis
        )

    P_full = trunc["P_ref_bar"]
    P_chord = trunc["P_chord_bar"]
    P_rec = reconstruct_truncated_pressure_profile(
        ends_1d, trunc["mode_coeffs"], m_k, psi_basis=trunc["psi_basis"]
    )
    err_k_max = float(np.max(np.abs(P_rec - P_full)))
    err_k_rmse = float(np.sqrt(np.mean((P_rec - P_full) ** 2)))
    x_km = np.linspace(0.0, PIPELINE_LENGTH_KM, P_full.size, dtype=np.float64)

    has_z = bool(spec_df["z_score"].notna().any())
    subtitles = (
        f"DST-I Spatial Mode Coefficients (Retained 1–{m_k} of {n_modes})",
        "Standardized Modal Scores (σ)" if has_z else "Cumulative Modal Energy Captured (%)",
        f"Spatial Pressure Profile — {m_k} Modes (RMSE = {err_k_rmse:.2e} bar, Max = {err_k_max:.2e} bar)",
        "Progressive Truncation Error Curve (1–38 Modes)",
    )

    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
        subplot_titles=subtitles,
    )

    # (1, 1) Bar stem of 38 modal coefficients
    bar_colors = [ACADEMIC_NAVY if m < m_k else "#CBD5E1" for m in range(n_modes)]
    fig.add_trace(
        go.Bar(
            x=spec_df["mode_idx"],
            y=spec_df["coeff_bar"],
            marker=dict(color=bar_colors),
            name="Modal Coefficient",
            hovertemplate="Mode %{x}<br>Coefficient: %{y:.4e} bar<extra></extra>",
        ),
        row=1,
        col=1,
    )
    shapes: List[Dict[str, Any]] = [
        _vline_shape(m_k - 0.5, xref="x", yref="y domain", color=ACADEMIC_CRIMSON, width=1.6, dash="dash"),
        _hline_shape(1e-12, xref="x4 domain", yref="y4", color=ACADEMIC_TEAL, width=1.2, dash="dash"),
    ]

    # (1, 2) Z-scores or cumulative energy
    if has_z:
        z_colors = [ACADEMIC_AMBER if abs(z) > 2.5 else ACADEMIC_TEAL for z in spec_df["z_score"]]
        fig.add_trace(
            go.Bar(
                x=spec_df["mode_idx"],
                y=spec_df["z_score"],
                marker=dict(color=z_colors),
                name="Standardized Score",
                hovertemplate="Mode %{x}<br>Score: %{y:+.2f} σ<extra></extra>",
            ),
            row=1,
            col=2,
        )
        shapes.append(_hline_shape(2.0, xref="x2 domain", yref="y2", color=ACADEMIC_SLATE, width=1.0, dash="dot"))
        shapes.append(_hline_shape(-2.0, xref="x2 domain", yref="y2", color=ACADEMIC_SLATE, width=1.0, dash="dot"))
    else:
        fig.add_trace(
            go.Scatter(
                x=spec_df["mode_idx"] + 1,
                y=spec_df["cumulative_energy_frac"] * 100.0,
                mode="lines+markers",
                name="Cumulative Energy",
                line=dict(color=ACADEMIC_TEAL, width=2.0),
                marker=dict(size=4),
            ),
            row=1,
            col=2,
        )

    # (2, 1) Spatial Pressure Reconstruction vs Full 38-Mode Truth + Chord
    fig.add_trace(
        go.Scatter(
            x=x_km,
            y=P_full,
            mode="lines",
            name="Full 38-Mode Profile",
            line=dict(color=ACADEMIC_TEXT, width=2.3),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_km,
            y=P_rec,
            mode="lines+markers",
            name=f"Truncated ({m_k} Modes)",
            line=dict(color=ACADEMIC_AMBER, width=2.0, dash="dash"),
            marker=dict(size=4),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_km,
            y=P_chord,
            mode="lines",
            name="Linear Endpoint Chord",
            line=dict(color=ACADEMIC_SLATE, width=1.3, dash="dot"),
        ),
        row=2,
        col=1,
    )

    # (2, 2) Progressive Truncation Curve (log scale, floor at 1e-16 for exact zeros)
    m_vals = trunc["m_keep"]
    rmse_plot = np.maximum(trunc["rmse_bar"], 1e-16)
    max_plot = np.maximum(trunc["max_abs_err_bar"], 1e-16)
    fig.add_trace(
        go.Scatter(
            x=m_vals,
            y=rmse_plot,
            mode="lines+markers",
            name="Nodal RMSE (bar)",
            line=dict(color=ACADEMIC_NAVY, width=2.0),
            marker=dict(size=4),
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=m_vals,
            y=max_plot,
            mode="lines",
            name="Max Nodal Error (bar)",
            line=dict(color=ACADEMIC_CRIMSON, width=1.6, dash="dot"),
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[m_k],
            y=[max(err_k_rmse, 1e-16)],
            mode="markers",
            name=f"Active Cutoff ({m_k} Modes)",
            marker=dict(
                symbol="star",
                size=13,
                color="#F59E0B",
                line=dict(width=1.4, color=ACADEMIC_TEXT),
            ),
        ),
        row=2,
        col=2,
    )

    existing_annots = [a.to_plotly_json() for a in fig.layout.annotations] if fig.layout.annotations else []
    existing_annots.append(
        dict(
            x=0.99,
            y=-12.0,
            xref="x4 domain",
            yref="y4",
            text="Exact Double-Precision Floor (10⁻¹² bar)",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=10, color=ACADEMIC_TEAL, family=ACADEMIC_FONT_FAMILY),
        )
    )

    fig.update_xaxes(title_text="Mode Index (0–37)", row=1, col=1)
    fig.update_yaxes(title_text="Coefficient (bar)", row=1, col=1)
    fig.update_xaxes(title_text="Mode Index" if has_z else "Modes Retained", row=1, col=2)
    if has_z:
        fig.update_yaxes(title_text="Standardized Score (σ)", row=1, col=2)
    else:
        fig.update_yaxes(title_text="Cumulative Energy (%)", range=[0, 103], row=1, col=2)
    fig.update_xaxes(title_text="Pipeline Distance (km)", row=2, col=1)
    fig.update_yaxes(title_text="Pressure (bar abs)", row=2, col=1)
    fig.update_xaxes(title_text="Modes Retained (1–38)", row=2, col=2)
    fig.update_yaxes(title_text="Reconstruction Error (bar)", type="log", exponentformat="power", row=2, col=2)

    lead_txt = f" at Lead τ = +{lead_h:.0f} h" if lead_h is not None else ""
    return _apply_common_layout(
        fig,
        title=title or f"38-Mode DST-I Spatial Compression & Reconstruction{lead_txt}",
        height=740,
        extra_layout={"shapes": shapes, "annotations": existing_annots},
        has_subplot_titles=True,
        legend_rows=2,
    )


def plot_normalization_spectrum(
    normalization_or_df: Union[Mapping[str, Any], pd.DataFrame],
    *,
    variance_floor: float = MIN_VARIANCE_FLOOR,
    highlight_group: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Log-scale standard deviation spectrum across all normalized tensor channels."""
    if isinstance(normalization_or_df, pd.DataFrame):
        ndf = normalization_or_df.copy()
    else:
        ndf = build_normalization_table(
            normalization_or_df, variance_floor=variance_floor, expand_channels=True
        )

    fig = go.Figure()
    if ndf.empty:
        fig.add_annotation(
            text="No normalization statistics available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or "Normalization Spectrum", height=460, show_legend=False
        )

    n_keys = int(ndf["tensor_key"].nunique()) if "tensor_key" in ndf.columns else len(ndf)
    for grp in ["inputs", "targets", "linepack", "modal_psi", "delta_F_seg", "other"]:
        sub = ndf[ndf["group"] == grp]
        if sub.empty:
            continue
        opacity = 1.0 if (highlight_group is None or highlight_group == grp) else 0.25
        fig.add_trace(
            go.Bar(
                x=sub["label"].astype(str).tolist(),
                y=sub["std"].to_numpy(dtype=np.float64),
                name=NORM_GROUP_LABELS.get(grp, grp.title()),
                marker=dict(color=NORM_GROUP_COLORS.get(grp, ACADEMIC_SLATE), opacity=opacity),
                customdata=np.column_stack(
                    (
                        sub["mean"].to_numpy(dtype=np.float64),
                        sub["p01"].to_numpy(dtype=np.float64),
                        sub["p99"].to_numpy(dtype=np.float64),
                        sub["floor_ratio"].to_numpy(dtype=np.float64),
                    )
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Std Dev: %{y:.3e} (%{customdata[3]:.1f}× floor)<br>"
                    "Mean: %{customdata[0]:.4g}<br>"
                    "Range [p01, p99]: [%{customdata[1]:.4g}, %{customdata[2]:.4g}]<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=float(variance_floor),
        line=dict(color=ACADEMIC_CRIMSON, width=1.8, dash="dash"),
        annotation_text=f"Variance Floor ({variance_floor:.1e})",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color=ACADEMIC_CRIMSON),
    )
    fig.update_yaxes(title_text="Training Standard Deviation (log scale)", type="log", exponentformat="power")
    fig.update_xaxes(
        title_text=f"Normalized Tensor Channels ({n_keys} Keys / {len(ndf)} Channels)",
        tickangle=-55,
        tickfont=dict(size=9),
    )
    return _apply_common_layout(
        fig,
        title=title or f"Training-Split Normalization Spectrum ({n_keys} Tensor Keys)",
        height=540,
        margin=dict(l=68, r=32, t=92, b=138),
    )


# ==============================================================================
# Module 4: ISO/IEC 5259-2:2024 Assurance Audit & MHE Identifiability Lab
# ==============================================================================


def plot_iso_5259_safety_margins(
    scorecard_df_or_qa_report: Union[pd.DataFrame, Mapping[str, Any]],
    *,
    title: Optional[str] = None,
) -> go.Figure:
    """Horizontal log-scale safety-margin bar chart across ISO/IEC 5259-2 quality gates."""
    if isinstance(scorecard_df_or_qa_report, pd.DataFrame):
        df = scorecard_df_or_qa_report.copy()
    else:
        df = extract_iso_5259_scorecard(scorecard_df_or_qa_report)

    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No ISO/IEC 5259-2 quality metrics found",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or "ISO/IEC 5259-2 Safety Margins", height=520, show_legend=False
        )

    # Reverse so QM-A0 appears at the top
    df_plot = df.iloc[::-1].reset_index(drop=True)
    y_labels = [
        f"{row['short_id']} ({row['iso_characteristic']})" for _, row in df_plot.iterrows()
    ]
    colors = [ACADEMIC_TEAL if bool(p) else ACADEMIC_CRIMSON for p in df_plot["passed"]]
    margins = np.maximum(df_plot["safety_margin"].to_numpy(dtype=np.float64), 1e-3)

    fig.add_trace(
        go.Bar(
            y=y_labels,
            x=margins,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.6)),
            text=df_plot["margin_label"].astype(str).tolist(),
            textposition="outside",
            textfont=dict(size=10.5, color=ACADEMIC_TEXT),
            customdata=np.column_stack(
                (
                    df_plot["gate"].astype(str).to_numpy(),
                    df_plot["measured_summary"].astype(str).to_numpy(),
                    df_plot["threshold_summary"].astype(str).to_numpy(),
                    np.where(df_plot["passed"].astype(bool), "PASS", "FAIL"),
                )
            ),
            hovertemplate=(
                "<b>%{y} — %{customdata[0]} [%{customdata[3]}]</b><br>"
                "Safety Margin: %{text}<br>"
                "Measured: %{customdata[1]}<br>"
                "Threshold: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_vline(
        x=1.0,
        line=dict(color=ACADEMIC_TEXT, width=1.8, dash="dash"),
        annotation_text="1.0× Pass Threshold",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color=ACADEMIC_TEXT),
    )
    max_x = float(np.max(margins)) * 3.5
    fig.update_xaxes(
        title_text="Safety Margin Ratio (log scale)",
        type="log",
        exponentformat="power",
        range=[np.log10(0.1), np.log10(max(max_x, 20.0))],
    )
    fig.update_yaxes(title_text="", showgrid=False)
    n_pass = int(df["passed"].astype(bool).sum())
    return _apply_common_layout(
        fig,
        title=title
        or f"ISO/IEC 5259-2 Quality Assurance Scorecard ({n_pass}/{len(df)} Gates Passed)",
        height=max(460, 42 * len(df) + 120),
        margin=dict(l=215, r=64, t=66, b=54),
        show_legend=False,
    )


def plot_mhe_excitation_histogram(
    a_tau_or_buckets: Union[np.ndarray, Sequence[float], Mapping[str, Any]],
    *,
    steady_max: float = A_TAU_STEADY_MAX,
    heavy_min: float = A_TAU_HEAVY_MIN,
    title: Optional[str] = None,
) -> go.Figure:
    """Histogram of window excitation energy log10(a(τ)) across steady/mild/heavy regimes."""
    if isinstance(a_tau_or_buckets, Mapping) and "log10_a_tau" in a_tau_or_buckets:
        res = dict(a_tau_or_buckets)
    else:
        res = compute_excitation_energy_buckets(
            np.asarray(a_tau_or_buckets, dtype=np.float64),
            steady_max=steady_max,
            heavy_min=heavy_min,
        )

    fig = go.Figure()
    if int(res.get("n_windows", 0)) == 0:
        fig.add_annotation(
            text="No window excitation data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or "Window Excitation Energy Distribution", height=420, show_legend=False
        )

    log_vals = np.asarray(res["log10_a_tau"], dtype=np.float64)
    regimes = np.asarray(res["regimes"], dtype=object)
    fracs = res["fractions"]

    for reg_name in ("steady_state", "mild_transient", "heavy_transient"):
        sub = log_vals[regimes == reg_name]
        if sub.size == 0:
            continue
        disp = REGIME_LABELS.get(reg_name, reg_name)
        fig.add_trace(
            go.Histogram(
                x=sub,
                name=f"{disp} ({fracs[reg_name] * 100:.1f}%, n = {sub.size})",
                marker=dict(color=REGIME_COLORS[reg_name], line=dict(color="#FFFFFF", width=0.5)),
                opacity=0.80,
                xbins=dict(start=-16.5, end=-4.0, size=0.35),
            )
        )

    fig.add_vline(
        x=float(np.log10(steady_max)),
        line=dict(color=ACADEMIC_NAVY, width=1.6, dash="dash"),
        annotation_text="Steady ≤ 10⁻¹²",
        annotation_position="top left",
        annotation_font=dict(size=10, color=ACADEMIC_NAVY),
    )
    fig.add_vline(
        x=float(np.log10(A_TAU_ACTIVE_MIN)),
        line=dict(color=ACADEMIC_AMBER, width=1.5, dash="dot"),
        annotation_text="Active ≥ 10⁻⁹",
        annotation_position="top",
        annotation_font=dict(size=10, color=ACADEMIC_AMBER),
    )
    fig.add_vline(
        x=float(np.log10(heavy_min)),
        line=dict(color=ACADEMIC_CRIMSON, width=1.6, dash="dash"),
        annotation_text="Heavy ≥ 5×10⁻⁹",
        annotation_position="top right",
        annotation_font=dict(size=10, color=ACADEMIC_CRIMSON),
    )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Log₁₀ Excitation Energy (bar²/s², exact zeros at 10⁻¹⁶)")
    fig.update_yaxes(title_text="Window Count")
    return _apply_common_layout(
        fig,
        title=title
        or (
            f"Window Excitation Spectrum (n = {res['n_windows']}, "
            f"Steady {fracs['steady_state'] * 100:.1f}%, Active {res['frac_active_ge_1e_9'] * 100:.1f}%)"
        ),
        height=460,
    )


def plot_mhe_sensitivity_and_ellipses(
    mhe_result_or_qa_report: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    sigma_p_bar: float = 0.03,
    confidence_level: float = 0.95,
    selected_scenario_id: Optional[str] = None,
    max_cond_limit: float = 500.0,
    title: Optional[str] = None,
) -> go.Figure:
    """Two-panel MHE identifiability lab: singular values + parameter confidence ellipses."""
    if isinstance(mhe_result_or_qa_report, Mapping) and "summary_df" in mhe_result_or_qa_report:
        mhe = dict(mhe_result_or_qa_report)
    elif isinstance(mhe_result_or_qa_report, Mapping) and "pillars" in mhe_result_or_qa_report:
        sc_list = (
            mhe_result_or_qa_report.get("pillars", {})
            .get("pillar_b", {})
            .get("gate_b4_mhe_conditioning", {})
            .get("mhe_sensitivity", {})
            .get("scenarios", [])
        )
        mhe = compute_mhe_gramian_ellipses(
            sc_list, sigma_p_bar=sigma_p_bar, confidence_level=confidence_level
        )
    else:
        mhe = compute_mhe_gramian_ellipses(
            list(mhe_result_or_qa_report),
            sigma_p_bar=sigma_p_bar,
            confidence_level=confidence_level,
        )

    sdf = mhe["summary_df"]
    ellipses = mhe["ellipses"]

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=(
            "Scaled Jacobian Singular Values (σ₁ vs. σ₂)",
            f"{int(round(mhe['confidence_level'] * 100))}% Parameter Uncertainty Ellipses (Δα, Δk<sub>c</sub>)",
        ),
    )

    if sdf.empty:
        fig.add_annotation(
            text="No MHE identifiability scenarios available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig,
            title=title or "MHE Sensitivity & Identifiability",
            height=520,
            show_legend=False,
            has_subplot_titles=True,
        )

    # Panel 1: iso-condition-number diagonal lines
    s1_min = max(float(sdf["sigma_1"].min()) * 0.6, 0.2)
    s1_max = float(sdf["sigma_1"].max()) * 1.4
    s1_line = np.geomspace(s1_min, s1_max, 50)
    for c_val, dash_style, col_line in (
        (10.0, "dot", ACADEMIC_SLATE),
        (100.0, "dash", ACADEMIC_AMBER),
        (float(max_cond_limit), "solid", ACADEMIC_CRIMSON),
    ):
        fig.add_trace(
            go.Scatter(
                x=s1_line,
                y=s1_line / np.sqrt(c_val),
                mode="lines",
                name=f"κ₂ = {c_val:.0f}",
                line=dict(color=col_line, width=1.4, dash=dash_style),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    # Scatter singular values & plot ellipses grouped by event_family
    families = _ordered_groups(sdf["event_family"].astype(str).tolist(), "event_family")
    for idx, fam in enumerate(families):
        sub = sdf[sdf["event_family"].astype(str) == fam]
        color = _color_for_key(fam, idx, EVENT_FAMILY_COLORS)
        disp_fam = _human_group_label(fam)
        customdata = np.column_stack(
            (
                sub["scenario_id"].astype(str).to_numpy(),
                sub["gramian_cond_2"].to_numpy(dtype=np.float64),
                sub["n_active_knots"].to_numpy(dtype=np.int64),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["sigma_1"].to_numpy(dtype=np.float64),
                y=sub["sigma_2"].to_numpy(dtype=np.float64),
                mode="markers",
                name=disp_fam,
                legendgroup=fam,
                marker=dict(size=9.5, color=color, line=dict(width=0.8, color="#FFFFFF")),
                customdata=customdata,
                hovertemplate=(
                    f"<b>%{{customdata[0]}}</b> ({disp_fam})<br>"
                    "σ₁ = %{x:.2f} bar, σ₂ = %{y:.2f} bar<br>"
                    "Condition Number κ₂ = %{customdata[1]:.2f} | Active Knots: %{customdata[2]}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        # Panel 2: Confidence ellipses for each scenario
        for _, row in sub.iterrows():
            sid = str(row["scenario_id"])
            ell = ellipses.get(sid)
            if not ell:
                continue
            is_sel = selected_scenario_id is not None and sid == str(selected_scenario_id)
            fig.add_trace(
                go.Scatter(
                    x=ell["delta_alpha_eps"],
                    y=ell["delta_k_c"],
                    mode="lines",
                    name=sid,
                    legendgroup=fam,
                    showlegend=False,
                    line=dict(
                        color=ACADEMIC_TEXT if is_sel else color,
                        width=2.8 if is_sel else 1.6,
                    ),
                    opacity=1.0 if is_sel else 0.78,
                    hovertemplate=(
                        f"<b>{sid}</b> ({disp_fam})<br>"
                        "Δ Roughness = %{x:+.4f}<br>Δ Capacitance = %{y:+.4f}<br>"
                        f"Condition Number κ₂ = {ell['gramian_cond_2']:.1f}<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )

    if selected_scenario_id and str(selected_scenario_id) in set(sdf["scenario_id"].astype(str)):
        sel = sdf[sdf["scenario_id"].astype(str) == str(selected_scenario_id)]
        fig.add_trace(
            go.Scatter(
                x=sel["sigma_1"].to_numpy(dtype=np.float64),
                y=sel["sigma_2"].to_numpy(dtype=np.float64),
                mode="markers",
                name=f"Selected ({selected_scenario_id})",
                marker=dict(
                    symbol="star",
                    size=15,
                    color="#F59E0B",
                    line=dict(width=1.5, color=ACADEMIC_TEXT),
                ),
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=0.0, line=dict(color="#CBD5E1", width=1.0), row=1, col=2)
    fig.add_vline(x=0.0, line=dict(color="#CBD5E1", width=1.0), row=1, col=2)

    fig.update_xaxes(title_text="Leading Singular Value σ₁ (bar)", type="log", exponentformat="power", row=1, col=1)
    fig.update_yaxes(title_text="Second Singular Value σ₂ (bar)", type="log", exponentformat="power", row=1, col=1)
    fig.update_xaxes(title_text="Roughness Uncertainty Δα (−)", row=1, col=2)
    fig.update_yaxes(title_text="Capacitance Uncertainty Δk<sub>c</sub> (−)", row=1, col=2)

    return _apply_common_layout(
        fig,
        title=title
        or f"MHE Sensitivity Conditioning & Parameter Uncertainty Ellipses (σ<sub>P</sub> = {mhe['sigma_p_bar']:.2f} bar)",
        height=540,
        has_subplot_titles=True,
        legend_rows=2,
    )


# ==============================================================================
# Module 5: Gate C.4 Strictly Causal Reference Baseline Arena
# ==============================================================================


def plot_baseline_scorecard(
    scorecard_df_or_qa_report: Union[pd.DataFrame, Mapping[str, Any]],
    *,
    metric: str = "rmse_bar",
    window_class: str = "overall",
    show_p95_diamonds: bool = True,
    splits: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Grouped bar chart with aligned p95 diamonds across evaluation splits for causal baselines."""
    if isinstance(scorecard_df_or_qa_report, pd.DataFrame):
        df = scorecard_df_or_qa_report.copy()
    else:
        df = parse_baseline_scorecard(scorecard_df_or_qa_report)

    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No causal baseline scorecard data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or "Causal Baseline Scorecard", height=480, show_legend=False
        )

    sub = df[df["window_class"].astype(str) == str(window_class)].copy()
    if splits is not None:
        keep_splits = [str(s) for s in splits]
        sub = sub[sub["split"].astype(str).isin(keep_splits)]
        ordered_splits = [s for s in keep_splits if s in set(sub["split"].astype(str))]
    else:
        ordered_splits = _ordered_groups(sub["split"].astype(str).tolist(), "split")

    if sub.empty or not ordered_splits:
        fig.add_annotation(
            text=f"No baseline records for regime '{human_label(window_class)}'",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=ACADEMIC_SLATE),
        )
        return _apply_common_layout(
            fig, title=title or "Causal Baseline Scorecard", height=480, show_legend=False
        )

    all_present = list(dict.fromkeys(sub["baseline"].astype(str).tolist()))
    present_baselines = [b for b in BASELINE_NAMES if b in all_present] + [
        b for b in all_present if b not in BASELINE_NAMES
    ]
    n_b = max(len(present_baselines), 1)
    group_width = 0.80
    bar_width = group_width / n_b
    x_centers = np.arange(len(ordered_splits), dtype=np.float64)
    disp_splits = [_human_group_label(sp) for sp in ordered_splits]
    metric_lbl = metric.replace("_bar", "").upper()

    extra_palette = (
        ACADEMIC_INDIGO,
        ACADEMIC_TEAL,
        ACADEMIC_CRIMSON,
        ACADEMIC_AMBER,
        ACADEMIC_PLUM,
        ACADEMIC_OLIVE,
        *COLOR_PALETTE,
    )
    extra_idx = 0

    for b_idx, bname in enumerate(present_baselines):
        if bname in BASELINE_STYLES:
            style = BASELINE_STYLES[bname]
        else:
            style = {
                "color": extra_palette[extra_idx % len(extra_palette)],
                "label": str(bname),
            }
            extra_idx += 1
        offset = -0.5 * group_width + (b_idx + 0.5) * bar_width
        x_pos = x_centers + offset

        y_metric: List[float] = []
        y_p95: List[float] = []
        y_mae: List[float] = []
        n_wins: List[int] = []
        for sp in ordered_splits:
            m_row = sub[(sub["split"] == sp) & (sub["baseline"] == bname)]
            if m_row.empty:
                y_metric.append(np.nan)
                y_p95.append(np.nan)
                y_mae.append(np.nan)
                n_wins.append(0)
            else:
                r = m_row.iloc[0]
                y_metric.append(float(r.get(metric, np.nan)))
                y_p95.append(float(r.get("p95_bar", np.nan)))
                y_mae.append(float(r.get("mae_bar", np.nan)))
                n_wins.append(int(r.get("n_windows", 0)))

        fig.add_trace(
            go.Bar(
                x=x_pos,
                y=y_metric,
                width=bar_width * 0.88,
                name=f"{style['label']} ({metric_lbl})",
                legendgroup=bname,
                marker=dict(color=style["color"], opacity=0.88, line=dict(color="#FFFFFF", width=0.6)),
                customdata=np.column_stack((disp_splits, y_mae, y_p95, n_wins)),
                hovertemplate=(
                    f"<b>{style['label']}</b> — %{{customdata[0]}}<br>"
                    f"{metric_lbl}: %{{y:.3f}} bar<br>"
                    "MAE: %{customdata[1]:.3f} bar | p95: %{customdata[2]:.3f} bar<br>"
                    "Windows: %{customdata[3]}<extra></extra>"
                ),
            )
        )
        if show_p95_diamonds:
            fig.add_trace(
                go.Scatter(
                    x=x_pos,
                    y=y_p95,
                    mode="markers",
                    name=f"{style['label']} p95",
                    legendgroup=bname,
                    marker=dict(
                        symbol="diamond",
                        size=9.5,
                        color=style["color"],
                        line=dict(width=1.3, color=ACADEMIC_TEXT),
                    ),
                    customdata=disp_splits,
                    hovertemplate=(
                        f"<b>{style['label']} p95</b> — %{{customdata}}<br>"
                        "95th-Percentile |Error|: %{y:.3f} bar<extra></extra>"
                    ),
                )
            )

    fig.update_xaxes(
        tickmode="array",
        tickvals=x_centers.tolist(),
        ticktext=disp_splits,
        title_text="Evaluation Split",
    )
    fig.update_yaxes(title_text="Pressure Forecast Error (bar)")
    wclass_disp = human_label(window_class)
    return _apply_common_layout(
        fig,
        title=title
        or f"Causal Baseline Scorecard — {metric_lbl} Bars & p95 Markers ({wclass_disp})",
        height=510,
        legend_rows=2 if show_p95_diamonds else 1,
    )


def plot_window_baseline_overlay(
    eval_result: Mapping[str, Any],
    *,
    station: str = "both",
    title: Optional[str] = None,
) -> go.Figure:
    """Plot 168 h pressure forecasts & horizon error curves for baselines + optional surrogate."""
    lead_h = np.asarray(eval_result["lead_h"], dtype=np.float64)
    P_true = eval_result.get("P_ends_true")
    preds: Mapping[str, np.ndarray] = eval_result.get("predictions", {})
    h_errs: Mapping[str, Mapping[str, np.ndarray]] = eval_result.get("horizon_errors", {})
    metrics: Mapping[str, Mapping[str, float]] = eval_result.get("metrics", {})
    phantom = eval_result.get("phantom_drift", {})

    st_mode = str(station).lower()
    if st_mode == "both":
        n_rows = 3
        row_heights = [0.35, 0.35, 0.30]
        subtitles = (
            "1. Inlet Pressure Forecast — KBA (bar abs)",
            "2. Outlet Pressure Forecast — HRM (bar abs)",
            "3. Horizon-Step Mean Absolute Error (bar)",
        )
        station_panels = [(1, 0, "Inlet Pressure"), (2, 1, "Outlet Pressure")]
        err_row = 3
        height = 820
    elif st_mode in ("inlet", "kba", "p_in"):
        n_rows = 2
        row_heights = [0.58, 0.42]
        subtitles = (
            "1. Inlet Pressure Forecast — KBA (bar abs)",
            "2. Horizon-Step Absolute Error (bar)",
        )
        station_panels = [(1, 0, "Inlet Pressure")]
        err_row = 2
        height = 620
    else:
        n_rows = 2
        row_heights = [0.58, 0.42]
        subtitles = (
            "1. Outlet Pressure Forecast — HRM (bar abs)",
            "2. Horizon-Step Absolute Error (bar)",
        )
        station_panels = [(1, 1, "Outlet Pressure")]
        err_row = 2
        height = 620

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.065,
        row_heights=row_heights,
        subplot_titles=subtitles,
    )

    # Ground-truth trajectories
    if P_true is not None:
        pt = np.asarray(P_true, dtype=np.float64)
        for p_idx, (row_i, ch_i, _) in enumerate(station_panels):
            fig.add_trace(
                go.Scattergl(
                    x=lead_h,
                    y=pt[:, ch_i],
                    mode="lines",
                    name="Ground Truth PDE",
                    legendgroup="ground_truth",
                    showlegend=(p_idx == 0),
                    line=dict(color=ACADEMIC_TEXT, width=2.4),
                ),
                row=row_i,
                col=1,
            )

    # Baseline + optional external surrogate overlays
    extra_idx = 0
    for model_name, p_hat in preds.items():
        p_arr = np.asarray(p_hat, dtype=np.float64)
        if model_name in BASELINE_STYLES:
            st = BASELINE_STYLES[model_name]
            color = st["color"]
            dash = st["dash"]
            disp = st["label"]
            width = 2.0
        else:
            color = ACADEMIC_INDIGO if extra_idx == 0 else COLOR_PALETTE[(extra_idx + 4) % len(COLOR_PALETTE)]
            dash = "solid"
            disp = str(model_name)
            width = 2.3
            extra_idx += 1

        rmse_txt = (
            f" (RMSE = {metrics[model_name]['rmse_bar']:.2f} bar)"
            if model_name in metrics and np.isfinite(metrics[model_name].get("rmse_bar", np.nan))
            else ""
        )

        for p_idx, (row_i, ch_i, _) in enumerate(station_panels):
            fig.add_trace(
                go.Scattergl(
                    x=lead_h,
                    y=p_arr[:, ch_i],
                    mode="lines",
                    name=f"{disp}{rmse_txt}",
                    legendgroup=model_name,
                    showlegend=(p_idx == 0),
                    line=dict(color=color, width=width, dash=dash),
                ),
                row=row_i,
                col=1,
            )

        if model_name in h_errs:
            err_key = "mean" if st_mode == "both" else ("p_in" if station_panels[0][1] == 0 else "p_out")
            fig.add_trace(
                go.Scattergl(
                    x=lead_h,
                    y=h_errs[model_name][err_key],
                    mode="lines",
                    name=f"{disp} |Error|",
                    legendgroup=model_name,
                    showlegend=False,
                    line=dict(color=color, width=width, dash=dash),
                ),
                row=err_row,
                col=1,
            )

    # Phantom Linepack Drift Counter annotation
    if phantom and np.isfinite(phantom.get("delta_m_drift_tonnes", np.nan)):
        d_t = float(phantom["delta_m_drift_tonnes"])
        eps_d = float(phantom["eps_drift_kg_s"])
        pct_lp = float(phantom.get("pct_of_nominal_linepack", 0.0))
        fig.add_annotation(
            text=(
                f"168 h Phantom Linepack Drift: {d_t:+.1f} t "
                f"({pct_lp:+.2f}% of nominal linepack, drift = {eps_d:+.2f} kg/s)"
            ),
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.02,
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor=ACADEMIC_AMBER,
            borderwidth=1,
            borderpad=4,
            font=dict(size=10.5, color=ACADEMIC_TEXT, family=ACADEMIC_FONT_FAMILY),
        )

    for row_i, _, ch_lbl in station_panels:
        fig.update_yaxes(title_text=f"{ch_lbl} (bar abs)", row=row_i, col=1)
    fig.update_yaxes(title_text="Absolute Error (bar)", row=err_row, col=1)
    fig.update_xaxes(title_text="Forecast Lead Time τ (h)", row=n_rows, col=1)

    sid = str(eval_result.get("scenario_id", ""))
    wcls = human_label(str(eval_result.get("window_class", ""))) if eval_result.get("window_class") else ""
    t0_s = eval_result.get("t0_s")
    t0_txt = f" t₀ = {t0_s / 3600.0:.0f} h" if t0_s is not None else ""
    wcls_txt = f" ({wcls})" if wcls else ""
    default_title = f"168 h Causal Baseline Forecast Overlay — {sid}{t0_txt}{wcls_txt}".strip()
    return _apply_common_layout(
        fig,
        title=title or default_title,
        height=height,
        extra_layout={"hovermode": "x unified"},
        has_subplot_titles=True,
        legend_rows=2,
    )

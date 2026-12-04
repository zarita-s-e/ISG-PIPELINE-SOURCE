"""View 2: Sampling distributions, 2D parameter coverage & summary statistics."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from eda_studio.diagnostics import DERIVED_MANIFEST_COLUMNS, ODD_TARGETS, OMEGA_COLUMNS
from eda_studio.pages_impl import StudioContext, card_header, handle_scatter_click
from eda_studio.pages_impl.signoff_panels import render_gate_a1_and_rejections_expander
from eda_studio.plots import (
    human_label,
    plot_omega_scatter,
    plot_sampling_distributions_grid,
    plot_split_and_family_breakdown,
)

# (column, display_name, units, scale_factor, field_reference)
_SUMMARY_SPEC: Tuple[Tuple[str, str, str, float, str], ...] = (
    ("alpha_eps", "Roughness multiplier", "×", 1.0, "1.00 ×"),
    ("k_c", "Capacitance factor", "×", 1.0, "0.9215 ×"),
    ("lhs_eps_drift_prior_kg_s", "Meter drift", "kg/s", 1.0, "+1.55 kg/s"),
    ("p_anchor_bar", "Anchor pressure", "bar", 1.0, "—"),
    ("m_ss_kg_s", "Steady mass flow", "kg/s", 1.0, "—"),
    ("dT_season_K", "Seasonal temperature shift", "K", 1.0, "—"),
    ("alpha_T_diurnal", "Diurnal temperature amplitude", "×", 1.0, "—"),
    ("p_out_steady_bar", "Steady outlet pressure", "bar", 1.0, "—"),
    ("min_p_bar", "Minimum outlet pressure", "bar", 1.0, ">= 41.01 bar"),
    ("eps_baro", "Barotropic mass error", "%", 100.0, "< 0.05%"),
    ("eps_breath", "Thermal breathing", "%", 100.0, "< 2.50%"),
)

_SCATTER_COLOR_LABELS: Dict[str, str] = {
    "split": "Dataset split",
    "event_family": "Event family",
    "is_steady_prefix": "Steady prefix regime",
}


def _build_parameter_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for col, label, units, scale, ref in _SUMMARY_SPEC:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64) * scale
        if vals.size == 0:
            continue
        rows.append(
            {
                "parameter": label,
                "units": units,
                "min": float(np.min(vals)),
                "p05": float(np.quantile(vals, 0.05)),
                "median": float(np.median(vals)),
                "p95": float(np.quantile(vals, 0.95)),
                "max": float(np.max(vals)),
                "reference": ref,
            }
        )
    return pd.DataFrame(rows)


def render(ctx: StudioContext) -> None:
    """Render View 2: Marginal distributions grid, 2D explorer, split balance & summary table."""
    all_df = ctx.manifest_bundle["all_manifest_df"]
    rej_df = ctx.manifest_bundle["all_rejection_df"]
    plot_df = ctx.filtered_df if not ctx.filtered_df.empty else all_df
    if plot_df.empty:
        st.warning("No scenarios are available in the selected dataset view.")
        return

    # 1. Full-width 7-parameter + steady outlet pressure distributions grid
    with st.container(border=True):
        controls = card_header(
            "Sampled physical parameter distributions",
            "Seven physical parameters and steady outlet pressure with calibrated field reference lines.",
        )
        dist_color = controls.segmented_control(
            "Group distributions by",
            options=["split", "event_family"],
            default="split",
            required=True,
            format_func=lambda k: "Split" if k == "split" else "Event family",
            key="v2_dist_color",
            label_visibility="collapsed",
        )
        exclude_ood = controls.toggle(
            "Exclude OOD",
            value=False,
            key="v2_exclude_ood",
            help="Show only in-distribution train, validation, and test scenarios",
        )
        fig_grid = plot_sampling_distributions_grid(
            plot_df, color_by=str(dist_color or "split"), exclude_ood=bool(exclude_ood)
        )
        st.plotly_chart(
            fig_grid,
            key="v2_dist_grid",
            width="stretch",
            theme=None,
            alt="Marginal sampling distributions of all seven physical parameters and steady outlet pressure with calibrated field targets",
        )

    # 2. Side-by-side 2D parameter space explorer & split/family balance
    col_left, col_right = st.columns([1.3, 1.0], gap="medium")

    with col_left:
        with st.container(border=True, height="stretch"):
            card_header(
                "Two-dimensional parameter space explorer",
                "Click any scenario point to inspect its trajectory across views.",
            )
            axis_opts = [c for c in (*OMEGA_COLUMNS, *DERIVED_MANIFEST_COLUMNS) if c in plot_df.columns and c != "runtime_s"]
            c1, c2, c3 = st.columns(3, gap="small")
            x_def = "alpha_eps" if "alpha_eps" in axis_opts else axis_opts[0]
            y_def = "p_anchor_bar" if "p_anchor_bar" in axis_opts else axis_opts[min(1, len(axis_opts) - 1)]
            x_col = c1.selectbox("X-axis parameter", options=axis_opts, index=axis_opts.index(x_def), format_func=human_label, key="v2_x_col")
            y_col = c2.selectbox("Y-axis parameter", options=axis_opts, index=axis_opts.index(y_def), format_func=human_label, key="v2_y_col")
            scatter_color = c3.selectbox(
                "Color by",
                options=["split", "event_family", "is_steady_prefix"],
                format_func=lambda k: _SCATTER_COLOR_LABELS.get(k, k),
                key="v2_scatter_color",
            )
            fig_omega = plot_omega_scatter(
                plot_df,
                x_col=str(x_col),
                y_col=str(y_col),
                color_by=str(scatter_color),
                rejection_df=rej_df if not rej_df.empty else None,
                odd_targets=ODD_TARGETS,
                selected_scenario_id=ctx.selected_scenario_id,
            )
            ev = st.plotly_chart(
                fig_omega,
                key="v2_omega_scatter",
                width="stretch",
                theme=None,
                on_select="rerun",
                selection_mode="points",
                alt=f"Joint sampling coverage of {human_label(str(y_col))} versus {human_label(str(x_col))}",
            )
            handle_scatter_click(ev, all_df, ctx.selected_scenario_id)

    with col_right:
        with st.container(border=True, height="stretch"):
            card_header(
                "Split and event-family balance",
                "Scenario counts across transient operating regimes partitioned by dataset split.",
            )
            st.plotly_chart(
                plot_split_and_family_breakdown(plot_df),
                key="v2_split_family",
                width="stretch",
                theme=None,
                alt="Scenario counts across pipeline event families broken down by train, validation, test, and out-of-distribution splits",
            )

    # 3. Sampled parameter summary statistics table
    with st.container(border=True):
        card_header(
            "Parameter summary statistics",
            "Distributional quantiles across the active scenario selection with engineering units.",
        )
        st.dataframe(
            _build_parameter_summary_table(plot_df),
            width="stretch",
            hide_index=True,
            column_config={
                "parameter": st.column_config.TextColumn("Parameter"),
                "units": st.column_config.TextColumn("Units"),
                "min": st.column_config.NumberColumn("Min", format="%.4g"),
                "p05": st.column_config.NumberColumn("5th pct", format="%.4g"),
                "median": st.column_config.NumberColumn("Median", format="%.4g"),
                "p95": st.column_config.NumberColumn("95th pct", format="%.4g"),
                "max": st.column_config.NumberColumn("Max", format="%.4g"),
                "reference": st.column_config.TextColumn("Calibrated reference"),
            },
            alt="Summary statistics (minimum, fifth percentile, median, ninety-fifth percentile, maximum) for sampled pipeline parameters",
        )

    # 4. Gate A.1 5x5 quintile heatmap, train [q05, q95] ODD containment & rejection ledger
    render_gate_a1_and_rejections_expander(ctx)

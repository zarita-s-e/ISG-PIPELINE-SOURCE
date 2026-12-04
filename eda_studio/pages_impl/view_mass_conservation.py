"""View 1: Mass conservation error analysis and plain-English QA gate summary."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from eda_studio.diagnostics import (
    BAROTROPIC_CLOSURE_LIMIT_REL,
    DERIVED_MANIFEST_COLUMNS,
    DIURNAL_BREATHING_LIMIT_REL,
    OMEGA_COLUMNS,
)
from eda_studio.pages_impl import (
    StudioContext,
    card_header,
    format_event_family,
    format_split_label,
    handle_scatter_click,
    short_scenario_id,
)
from eda_studio.pages_impl.signoff_panels import render_qa_and_lineage_panel
from eda_studio.plots import (
    human_label,
    plot_mass_conservation_overview,
    plot_mass_error_vs_operating_point,
)


def _build_top_error_table(df: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    if df.empty or "eps_baro" not in df.columns:
        return pd.DataFrame()
    work = df.assign(_baro_pct=pd.to_numeric(df["eps_baro"], errors="coerce") * 100.0)
    work = work.sort_values("_baro_pct", ascending=False).head(limit)
    breath = (
        pd.to_numeric(work["eps_breath"], errors="coerce") * 100.0
        if "eps_breath" in work.columns
        else pd.Series(float("nan"), index=work.index)
    )
    min_p_col = "min_p_bar" if "min_p_bar" in work.columns else "p_out_steady_bar"
    return pd.DataFrame(
        {
            "scenario_id": [short_scenario_id(s) for s in work["scenario_id"].astype(str)],
            "split": [format_split_label(s) for s in work.get("split", pd.Series("", index=work.index))],
            "event_family": [format_event_family(f) for f in work.get("event_family", pd.Series("", index=work.index))],
            "barotropic_error_pct": work["_baro_pct"].to_numpy(),
            "thermal_breathing_pct": breath.to_numpy(),
            "p_anchor_bar": pd.to_numeric(work.get("p_anchor_bar"), errors="coerce").to_numpy(),
            "m_ss_kg_s": pd.to_numeric(work.get("m_ss_kg_s"), errors="coerce").to_numpy(),
            "min_p_bar": pd.to_numeric(work.get(min_p_col), errors="coerce").to_numpy(),
        }
    )


def render(ctx: StudioContext) -> None:
    """Render View 1: Mass conservation overview, operating-point scatter, top table & QA gates."""
    all_df = ctx.manifest_bundle["all_manifest_df"]
    plot_df = ctx.filtered_df if not ctx.filtered_df.empty else all_df
    if plot_df.empty:
        st.warning("No scenarios are available in the selected dataset view.")
        return

    baro_lim, breath_lim = BAROTROPIC_CLOSURE_LIMIT_REL * 100.0, DIURNAL_BREATHING_LIMIT_REL * 100.0

    with st.container(border=True):
        controls = card_header(
            "Mass conservation error across scenarios",
            f"Barotropic closure ({baro_lim:.2f}% limit) and thermal linepack breathing ({breath_lim:.2f}% limit).",
        )
        group_by = controls.segmented_control(
            "Group distributions by",
            ["event_family", "split"],
            default="event_family",
            required=True,
            format_func=lambda k: "Event family" if k == "event_family" else "Split",
            key="v1_group_by",
            label_visibility="collapsed",
        )
        grp_txt = "event family" if group_by == "event_family" else "dataset split"
        st.plotly_chart(
            plot_mass_conservation_overview(plot_df, group_by=str(group_by or "event_family"), baro_limit_pct=baro_lim, breath_limit_pct=breath_lim),
            key="v1_mass_overview",
            width="stretch",
            theme=None,
            alt=f"Barotropic mass closure error and thermal breathing deviation grouped by {grp_txt} against physical tolerances",
        )

    with st.container(border=True):
        card_header(
            "Mass conservation error versus operating parameter",
            "Click any scenario point to select it globally across all dashboard views.",
        )
        x_opts = [c for c in (*OMEGA_COLUMNS, *DERIVED_MANIFEST_COLUMNS) if c in plot_df.columns and c not in ("eps_baro", "eps_breath", "runtime_s")]
        default_x = "m_ss_kg_s" if "m_ss_kg_s" in x_opts else x_opts[0]
        c1, c2, c3 = st.columns([1.2, 1.5, 1.0], gap="small", vertical_alignment="bottom")
        err_metric = c1.segmented_control(
            "Conservation metric",
            ["eps_baro", "eps_breath"],
            default="eps_baro",
            required=True,
            format_func=lambda k: "Barotropic closure (%)" if k == "eps_baro" else "Thermal breathing (%)",
            key="v1_error_metric",
        )
        x_col = c2.selectbox("Operating parameter (x-axis)", x_opts, index=x_opts.index(default_x), format_func=human_label, key="v1_x_col")
        color_by = c3.segmented_control(
            "Color points by",
            ["event_family", "split"],
            default="event_family",
            required=True,
            format_func=lambda k: "Event family" if k == "event_family" else "Split",
            key="v1_color_by",
        )
        metric_lbl = "Barotropic closure error" if err_metric == "eps_baro" else "Thermal breathing deviation"
        ev = st.plotly_chart(
            plot_mass_error_vs_operating_point(
                plot_df,
                x_col=str(x_col),
                error_metric=str(err_metric or "eps_baro"),
                color_by=str(color_by or "event_family"),
                selected_scenario_id=ctx.selected_scenario_id,
            ),
            key="v1_mass_scatter",
            width="stretch",
            theme=None,
            on_select="rerun",
            selection_mode="points",
            alt=f"{metric_lbl} versus {human_label(str(x_col))} across active pipeline scenarios",
        )
        handle_scatter_click(ev, all_df, ctx.selected_scenario_id)

    with st.container(border=True):
        card_header("Top conservation-error scenarios", "Scenarios ranked by peak barotropic closure error alongside steady operating conditions.")
        st.dataframe(
            _build_top_error_table(plot_df, limit=15),
            width="stretch",
            hide_index=True,
            column_config={
                "scenario_id": st.column_config.TextColumn("Scenario ID"),
                "split": st.column_config.TextColumn("Split"),
                "event_family": st.column_config.TextColumn("Event family"),
                "barotropic_error_pct": st.column_config.NumberColumn("Barotropic error (%)", format="%.5f%%"),
                "thermal_breathing_pct": st.column_config.NumberColumn("Thermal breathing (%)", format="%.2f%%"),
                "p_anchor_bar": st.column_config.NumberColumn("Anchor pressure (bar)", format="%.2f"),
                "m_ss_kg_s": st.column_config.NumberColumn("Steady flow (kg/s)", format="%.1f"),
                "min_p_bar": st.column_config.NumberColumn("Min outlet pressure (bar)", format="%.2f"),
            },
            alt="Top scenarios ranked by peak barotropic mass conservation error with thermal breathing and steady operating parameters",
        )

    exp = st.expander(
        "Dataset quality-assurance gates & locked asset SHA-256 lineage",
        icon=":material/fact_check:",
        expanded=False,
        on_change="rerun",
        key="v1_qa_expander",
    )
    if exp.open:
        with exp:
            render_qa_and_lineage_panel(ctx)

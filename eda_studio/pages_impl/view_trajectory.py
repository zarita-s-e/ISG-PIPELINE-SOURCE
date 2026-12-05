"""View 3: 240 h trajectory time series, parameters, spatial profile & space-time map."""

from __future__ import annotations

from typing import Dict

import streamlit as st

from eda_studio.diagnostics import (
    OUTLET_TRIP_PRESSURE_BAR_ABS,
    compute_trajectory_conservation_diagnostics,
    extract_spatial_profile_snapshot,
)
from eda_studio.pages_impl import (
    StudioContext,
    card_header,
    format_error_pct,
    format_event_family,
    format_split_label,
    get_active_trajectory,
    get_elevation_profile,
    short_scenario_id,
)
from eda_studio.plots import (
    plot_hovmoller_heatmap,
    plot_spatial_profile_snapshot,
    plot_trajectory_4panel,
)

_HOV_FIELDS: Dict[str, str] = {
    "pressure_wave": "Pressure wave (bar)",
    "flow_deviation": "Flow deviation (kg/s)",
    "temperature": "Gas temperature (K)",
}


def _fmt_num(meta_row: Dict[str, object], key: str, fmt: str, suffix: str = "") -> str:
    val = meta_row.get(key)
    if val is None:
        return "—"
    try:
        return f"{format(float(val), fmt)}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def render(ctx: StudioContext) -> None:
    """Render View 3: Parameter summary, 240 h 4-panel time series, spatial profile & Hovmöller."""
    if not ctx.selected_scenario_id:
        st.warning("Select a scenario from the top control bar to inspect its 240 h trajectory.")
        return

    try:
        meta_row, traj = get_active_trajectory(ctx)
    except Exception as exc:
        st.error(f"Could not load trajectory for {ctx.selected_scenario_id}: {exc}")
        return

    diag = compute_trajectory_conservation_diagnostics(traj)
    n_knots = int(diag["n_knots"])
    split_lbl = format_split_label(str(meta_row.get("split", "")))
    fam_lbl = format_event_family(str(meta_row.get("event_family", "")))
    trip_margin = float(diag["min_p_out_bar"]) - OUTLET_TRIP_PRESSURE_BAR_ABS

    # 1. Human-readable scenario parameter summary
    with st.container(border=True):
        badge_box = card_header(
            f"Scenario {short_scenario_id(ctx.selected_scenario_id)} — parameter summary",
            f"{split_lbl} · {fam_lbl} · Full ID: {ctx.selected_scenario_id}",
        )
        baro_ok, breath_ok = bool(diag["passes_baro_gate"]), bool(diag["passes_breath_gate"])
        badge_box.badge(
            "Barotropic pass" if baro_ok else "Barotropic exceed",
            icon=":material/check:" if baro_ok else ":material/warning:",
            color="green" if baro_ok else "red",
        )
        badge_box.badge(
            "Breathing pass" if breath_ok else "Breathing exceed",
            icon=":material/check:" if breath_ok else ":material/warning:",
            color="green" if breath_ok else "red",
        )

        p1, p2, p3 = st.columns(3, gap="medium")
        with p1:
            st.caption("Physical calibration parameters")
            st.table(
                {
                    "Roughness multiplier": _fmt_num(meta_row, "alpha_eps", ".3f", " ×"),
                    "Capacitance factor": _fmt_num(meta_row, "k_c", ".4f", " ×"),
                    "Meter drift": _fmt_num(meta_row, "lhs_eps_drift_prior_kg_s", "+.2f", " kg/s"),
                    "Seasonal ΔT": _fmt_num(meta_row, "dT_season_K", "+.2f", " K"),
                    "Diurnal amplitude": _fmt_num(meta_row, "alpha_T_diurnal", ".2f", " ×"),
                },
                border="horizontal",
                alt="Physical calibration and thermal forcing parameters for the active scenario",
            )
        with p2:
            st.caption("Operating point and regime")
            st.table(
                {
                    "Anchor pressure": _fmt_num(meta_row, "p_anchor_bar", ".2f", " bar"),
                    "Steady mass flow": _fmt_num(meta_row, "m_ss_kg_s", ".1f", " kg/s"),
                    "Steady outlet pressure": _fmt_num(meta_row, "p_out_steady_bar", ".2f", " bar"),
                    "Event family": fam_lbl,
                    "Dataset split": split_lbl,
                },
                border="horizontal",
                alt="Steady operating point, event family, and dataset split for the active scenario",
            )
        with p3:
            st.caption("240 h conservation and safety margins")
            st.table(
                {
                    "Barotropic mass error": f"{format_error_pct(diag['max_abs_baro_pct'])} (limit 0.05%)",
                    "Thermal breathing": f"{diag['max_abs_eos_pct']:.2f}% (limit 2.50%)",
                    "Minimum outlet pressure": f"{diag['min_p_out_bar']:.2f} bar ({trip_margin:+.2f} bar vs. trip)",
                    "Steady prefix duration": f"{diag['steady_prefix_end_h']:.1f} h",
                    "Initial linepack": f"{diag['linepack_eos_tonnes'][0]:,.0f} t",
                },
                border="horizontal",
                alt="240-hour mass conservation residuals, minimum outlet pressure margin, and initial linepack inventory",
            )

    # 2. Synchronized 4-panel 240 h time series
    with st.container(border=True):
        controls = card_header(
            "Synchronized 240 h trajectory and mass conservation",
            "Inlet and outlet pressure, mass flow, gas temperature, linepack inventory, and conservation residuals.",
        )
        show_resid = controls.toggle("Show conservation error (%)", value=True, key="v3_show_residual_inset")
        st.plotly_chart(
            plot_trajectory_4panel(traj, scenario_id=ctx.selected_scenario_id, show_residual_inset=bool(show_resid)),
            key="v3_trajectory_4panel",
            width="stretch",
            theme=None,
            alt="Synchronized 240-hour inlet and outlet pressure, mass flow, gas temperature, linepack, and mass conservation error",
        )

    # 3. Spatial pipeline profile (0-450 km) with 0..240 h time slider
    with st.container(border=True):
        card_header(
            "Spatial pipeline profile (0–450 km)",
            "Pressure, mass flow, gas temperature, and terrain elevation along the Inlet–Outlet trunkline.",
        )
        t_h_arr = diag["t_h"]
        max_h = float(t_h_arr[-1]) if n_knots > 0 else 240.0
        dt_h = float(t_h_arr[1] - t_h_arr[0]) if n_knots > 1 else 0.25
        time_h = st.slider(
            "Inspection time along simulation (hours)", 0.0, max_h, min(120.0, max_h), dt_h, format="%.2f h", key="v3_spatial_time_h"
        )
        knot_k = max(0, min(n_knots - 1, int(round(time_h / max(dt_h, 1e-6)))))
        try:
            elev = get_elevation_profile(ctx)
        except Exception:
            elev = None

        snap = extract_spatial_profile_snapshot(traj, knot_idx=knot_k, elevation_df=elev)
        regime_lbl = "Steady prefix" if snap["is_steady_prefix"] else "Transient"
        st.caption(
            f"t = {snap['t_h']:.2f} h · Pressure: {snap['P_node_bar'][0]:.2f} → {snap['P_node_bar'][-1]:.2f} bar · "
            f"Mass flow: {snap['m_in_inst_kg_s']:.1f} → {snap['m_out_inst_kg_s']:.1f} kg/s · Regime: {regime_lbl}"
        )
        st.plotly_chart(
            plot_spatial_profile_snapshot(traj, knot_idx=knot_k, elevation_df=elev),
            key="v3_spatial_profile",
            width="stretch",
            theme=None,
            alt=f"Spatial distribution of pressure, mass flow, gas temperature, and elevation along 450 km at {snap['t_h']:.2f} hours",
        )

    # 4. Space-time evolution (Hovmöller heatmap)
    with st.container(border=True):
        hov_ctrl = card_header(
            "Space-time evolution across pipeline length",
            "Wave propagation across distance (0–450 km) and time (0–240 h).",
        )
        hov_field = hov_ctrl.segmented_control(
            "Space-time physical field",
            options=list(_HOV_FIELDS.keys()),
            default="pressure_wave",
            required=True,
            format_func=_HOV_FIELDS.__getitem__,
            key="v3_hovmoller_field",
            label_visibility="collapsed",
        )
        chosen = str(hov_field or "pressure_wave")
        st.plotly_chart(
            plot_hovmoller_heatmap(traj, field=chosen),
            key="v3_hovmoller",
            width="stretch",
            theme=None,
            alt=f"Space-time evolution of {_HOV_FIELDS[chosen].lower()} across 450 km and 240 hours",
        )

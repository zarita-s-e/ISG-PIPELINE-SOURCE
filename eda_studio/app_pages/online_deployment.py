"""PipeTwin-450 Online Deployment Simulation — Page 3.

Interactive causal online-deployment workbench on the 371 h Raw SCADA field
telemetry trace, comparing cold-start online IUKF calibration (``M6_iukf``),
Oracle ``θ*``, user-specified custom what-if ``θ``, and the 1-D FVM PDE
baseline across endpoint pressures, linepack MAPE, parameter convergence,
and exact barotropic mass conservation closure.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import streamlit as st

from eda_studio.cli import parse_app_context
from eda_studio.online_deployment_io import (
    COLD_PRIOR_THETA,
    DEPLOYMENT_MILESTONES,
    OFFLINE_PDE_THETA_REF,
    SETTLED_GATE_H,
    SUPPORTED_ARCHS,
    SUPPORTED_HORIZONS_H,
    THETA_SLIDER_SPEC,
    DeploymentSnapshot,
    OnlineDeploymentBundlePack,
    SurrogateRuntimePack,
    build_kpi_summary,
    build_settled_summary_table,
    get_active_theta_at,
    get_deployment_snapshot,
    load_online_deployment_bundles,
    load_surrogate_runtime,
)
from eda_studio.online_deployment_plots import (
    build_horizon_rmse_mape_alt_text,
    build_horizon_rmse_mape_figure,
    build_mass_conservation_alt_text,
    build_mass_conservation_figure,
    build_param_convergence_alt_text,
    build_param_convergence_and_linepack_mape_figure,
    build_parity_grid_alt_text,
    build_parity_grid_figure,
    build_residual_kde_and_deployment_mape_alt_text,
    build_residual_kde_and_deployment_mape_figure,
    build_telemetry_alt_text,
    build_telemetry_and_live_sim_figure,
)
from eda_studio.pages_impl import (
    card_header,
    clear_studio_caches,
    kpi_metric,
    resolve_studio_path,
)

OD_TAB_LABELS: Tuple[str, ...] = (
    ":material/sensors: Telemetry & live simulation",
    ":material/compare: Residuals, parity & horizons",
    ":material/tune: Calibration & linepack MAPE",
    ":material/balance: Mass conservation (PDE vs. surrogates)",
)

_REGIME_LABELS: Dict[str, str] = {
    "M6_iukf": "Online M6_iukf",
    "oracle": "Oracle θ*",
    "custom": "Custom θ what-if",
}

_KDE_HORIZON_LABELS: Dict[str, str] = {
    "roll_168h": "168h rolling",
    "lead_168h": "168h lead",
    "lead_24h": "24h lead",
    "lead_1h": "1h lead",
}


# ---------------------------------------------------------------------------
# Formatting & Session State Synchronization Helpers
# ---------------------------------------------------------------------------


def _sf(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fmt_num(val: Any, fmt: str = "{:.3f}", suffix: str = "") -> str:
    f = _sf(val)
    return f"{fmt.format(f)}{suffix}" if f is not None else "—"


def _format_regime(key: str) -> str:
    return _REGIME_LABELS.get(str(key), str(key))


def _matching_milestone_label(t0_h: int) -> Optional[str]:
    for label, hour in DEPLOYMENT_MILESTONES.items():
        if int(hour) == int(t0_h):
            return label
    return None


def _init_session_state() -> None:
    """Initialize all Page 3 session state keys once in a single deterministic place."""
    if "od_t0_h" not in st.session_state:
        st.session_state["od_t0_h"] = 168
    if "od_stream_cursor_h" not in st.session_state:
        st.session_state["od_stream_cursor_h"] = int(st.session_state["od_t0_h"])
    if "od_stream_just_synced" not in st.session_state:
        st.session_state["od_stream_just_synced"] = True
    if "od_streaming" not in st.session_state:
        st.session_state["od_streaming"] = False
    if "od_stream_step_h" not in st.session_state:
        st.session_state["od_stream_step_h"] = 4
    if "od_horizon_h" not in st.session_state:
        st.session_state["od_horizon_h"] = 168
    if "od_archs" not in st.session_state:
        st.session_state["od_archs"] = list(SUPPORTED_ARCHS)
    if "od_regime" not in st.session_state:
        st.session_state["od_regime"] = "M6_iukf"
    if "od_custom_theta" not in st.session_state:
        st.session_state["od_custom_theta"] = tuple(float(v) for v in OFFLINE_PDE_THETA_REF)
    if "od_milestone_pick" not in st.session_state:
        st.session_state["od_milestone_pick"] = _matching_milestone_label(
            int(st.session_state["od_t0_h"])
        )


def _on_t0_slider_change() -> None:
    t_val = int(st.session_state.get("od_t0_h", 168))
    st.session_state["od_stream_cursor_h"] = t_val
    st.session_state["od_stream_just_synced"] = True
    st.session_state["od_milestone_pick"] = _matching_milestone_label(t_val)


def _on_milestone_pick() -> None:
    picked = st.session_state.get("od_milestone_pick")
    if picked in DEPLOYMENT_MILESTONES:
        target_t = int(DEPLOYMENT_MILESTONES[str(picked)])
        st.session_state["od_t0_h"] = target_t
        st.session_state["od_stream_cursor_h"] = target_t
        st.session_state["od_stream_just_synced"] = True
        st.session_state["od_streaming"] = False


def _on_streaming_toggle() -> None:
    if bool(st.session_state.get("od_streaming", False)):
        st.session_state["od_stream_cursor_h"] = int(st.session_state.get("od_t0_h", 168))
        st.session_state["od_stream_just_synced"] = True
    else:
        cur = max(12, min(370, int(st.session_state.get("od_stream_cursor_h", 168))))
        st.session_state["od_t0_h"] = cur
        st.session_state["od_milestone_pick"] = _matching_milestone_label(cur)


def _clear_online_caches() -> None:
    clear_studio_caches()
    st.cache_data.clear()


# ---------------------------------------------------------------------------
# Top Executive KPI Strip (Equal-Height Cards, Zero Green)
# ---------------------------------------------------------------------------


def _render_top_kpis(
    bundle_pack: OnlineDeploymentBundlePack,
    sel_archs: Sequence[str],
) -> None:
    kpi = build_kpi_summary(bundle_pack, archs=sel_archs)

    h1 = kpi.get("lead_1h_m6") or {}
    h24 = kpi.get("lead_24h_m6") or {}
    r168_m6 = kpi.get("roll_168h_m6") or {}
    r168_or = kpi.get("roll_168h_oracle") or {}
    lp = kpi.get("linepack_mape") or {}
    mc = kpi.get("mass_conservation") or {}

    h1_rmse = _sf(h1.get("rmse_bar"))
    h1_mape = _sf(h1.get("mape_pct"))
    h1_arch = h1.get("best_arch") or ""

    h24_rmse = _sf(h24.get("rmse_bar"))
    h24_mape = _sf(h24.get("mape_pct"))
    h24_arch = h24.get("best_arch") or ""

    r168_rmse = _sf(r168_m6.get("rmse_bar"))
    r168_mape = _sf(r168_m6.get("mape_pct"))
    r168_arch = r168_m6.get("best_arch") or ""
    or168_rmse = _sf(r168_or.get("rmse_bar"))
    or168_mape = _sf(r168_or.get("mape_pct"))

    lp_1h = _sf(lp.get("lp_1h_mape_pct"))
    lp_168h = _sf(lp.get("lp_168h_mape_pct"))
    lp_arch = lp.get("best_arch") or ""

    mc_pct = _sf(mc.get("final_168h_pct_inv"))
    mc_t = _sf(mc.get("final_168h_t"))
    mc_arch = mc.get("best_arch") or ""
    pde_mc_pct = _sf(mc.get("pde_final_168h_pct_inv"))

    with st.grid(5, min_column_width=190, gap="small"):
        kpi_metric(
            "Settled 1h live error",
            f"{h1_rmse:.3f} bar" if h1_rmse is not None else "—",
            delta=(
                f"{h1_mape:.2f}% MAPE · {h1_arch} vs. Raw SCADA"
                if (h1_mape is not None and h1_arch)
                else "Unavailable"
            ),
            delta_color="blue" if h1_rmse is not None else "off",
            icon=":material/bolt:",
            help_text=(
                "Best settled-phase (t0 >= 60 h) 1-hour-ahead boundary pressure RMSE "
                "and MAPE vs. Raw SCADA under causal M6_iukf calibration."
            ),
        )
        kpi_metric(
            "Settled 24h lead error",
            f"{h24_rmse:.3f} bar" if h24_rmse is not None else "—",
            delta=(
                f"{h24_mape:.2f}% MAPE · {h24_arch} vs. Raw SCADA"
                if (h24_mape is not None and h24_arch)
                else "Unavailable"
            ),
            delta_color="blue" if h24_rmse is not None else "off",
            icon=":material/schedule:",
            help_text=(
                "Best settled-phase 24-hour lead boundary pressure RMSE and MAPE "
                "vs. Raw SCADA under causal M6_iukf calibration."
            ),
        )
        kpi_metric(
            "Settled 168h roll error",
            f"{r168_rmse:.3f} bar ({r168_mape:.2f}%)"
            if (r168_rmse is not None and r168_mape is not None)
            else "—",
            delta=(
                f"Oracle θ*: {or168_rmse:.3f} bar ({or168_mape:.2f}%) · {r168_arch}"
                if (or168_rmse is not None and or168_mape is not None)
                else "Unavailable"
            ),
            delta_color="blue" if r168_rmse is not None else "off",
            icon=":material/trending_up:",
            help_text=(
                "Settled 168-hour rolling pressure RMSE and MAPE vs. Raw SCADA "
                "comparing causal online M6_iukf against Oracle θ*."
            ),
        )
        kpi_metric(
            "Settled linepack MAPE",
            f"{lp_1h:.2f}% (1h)" if lp_1h is not None else "—",
            delta=(
                f"168h roll: {lp_168h:.2f}% · {lp_arch}"
                if lp_168h is not None
                else "Unavailable"
            ),
            delta_color="blue" if lp_1h is not None else "off",
            icon=":material/propane_tank:",
            help_text=(
                "Settled GERG-2008 EOS linepack MAPE (%) against the 1-D FVM PDE "
                "reference at 1h live and 168h rolling horizons."
            ),
        )
        kpi_metric(
            "168h barotropic mass closure",
            f"{mc_pct:.3f}% inv" if mc_pct is not None else "—",
            delta=(
                f"{mc_t:.1f} t ({mc_arch}) · PDE {pde_mc_pct:.4f}%"
                if (mc_t is not None and pde_mc_pct is not None)
                else "Unavailable"
            ),
            delta_color="blue" if mc_pct is not None else "off",
            icon=":material/balance:",
            help_text=(
                "Mean cumulative 168h barotropic FVM mass closure error as % of "
                "the 21,501 t mean settled inventory (W=13 rollouts)."
            ),
        )


# ---------------------------------------------------------------------------
# Tab 1: Telemetry & Live Simulation (Isolated @st.fragment for Auto-Advance)
# ---------------------------------------------------------------------------


def _build_param_state_df(snapshot: DeploymentSnapshot) -> pd.DataFrame:
    ref = snapshot.theta_ref
    rows: List[Dict[str, Any]] = [
        {
            "Model / state": "1-D FVM PDE reference (θ*)",
            "Regime": "Offline calibrated",
            "α_ε (friction)": ref.get("alpha_eps"),
            "k_c (capacitance)": ref.get("k_c"),
            "ε_drift (kg/s)": ref.get("eps_drift_kg_s"),
            "||Δθ||₂": 0.0,
            "Last update (h)": None,
        }
    ]
    for arch in snapshot.archs:
        th = snapshot.active_theta.get(arch) or {}
        rows.append(
            {
                "Model / state": arch,
                "Regime": _format_regime(str(th.get("regime", snapshot.regime))),
                "α_ε (friction)": _sf(th.get("alpha_eps")),
                "k_c (capacitance)": _sf(th.get("k_c")),
                "ε_drift (kg/s)": _sf(th.get("eps_drift_kg_s")),
                "||Δθ||₂": _sf(th.get("norm_theta_err")),
                "Last update (h)": th.get("last_update_t_h"),
            }
        )
    return pd.DataFrame(rows)


def _render_live_telemetry_body(
    bundle_pack: OnlineDeploymentBundlePack,
    runtime_pack: SurrogateRuntimePack,
    base_t0_h: int,
    horizon_h: int,
    sel_archs: Tuple[str, ...],
    sel_regime: str,
    custom_theta: Optional[Tuple[float, float, float]],
    stream_on: bool,
    stream_step_h: int,
    proj_dir_str: str,
) -> None:
    if stream_on:
        if bool(st.session_state.get("od_stream_just_synced", True)):
            st.session_state["od_stream_just_synced"] = False
        else:
            next_t = int(st.session_state.get("od_stream_cursor_h", base_t0_h)) + int(stream_step_h)
            if next_t > 370:
                next_t = 12
            st.session_state["od_stream_cursor_h"] = next_t
        active_t0 = max(12, min(370, int(st.session_state.get("od_stream_cursor_h", base_t0_h))))
    else:
        active_t0 = max(12, min(370, int(base_t0_h)))
        st.session_state["od_stream_cursor_h"] = active_t0

    snapshot = get_deployment_snapshot(
        bundle_pack,
        t0_h=active_t0,
        horizon_h=horizon_h,
        archs=sel_archs,
        regime=sel_regime,
        theta_override=custom_theta if sel_regime == "custom" else None,
        include_live_forecast=True,
        runtime_pack=runtime_pack,
        projections_dir=proj_dir_str,
    )

    cur = snapshot.current_telemetry
    phase_lbl = (
        f"Settled phase (t0 >= {SETTLED_GATE_H}h)"
        if snapshot.is_settled
        else f"Cold-start burn-in (t0 < {SETTLED_GATE_H}h)"
    )

    with st.container(border=True):
        controls = card_header(
            f"371h Raw SCADA field telemetry & live causal rollout at t0 = {active_t0} h",
            (
                f"{phase_lbl} · Regime: {cur.get('regime_label', 'Nominal')} · "
                f"Lookback [{snapshot.lookback_range_h[0]}..{snapshot.lookback_range_h[1]} h] · "
                f"Forecast [{snapshot.forecast_range_h[0]}..{snapshot.forecast_range_h[1]} h] "
                f"({snapshot.effective_horizon_h}h effective)"
            ),
        )
        with controls.popover("Display options", icon=":material/tune:"):
            show_pde = st.toggle("Show 1-D FVM PDE baseline", value=True, key="od_plt_pde")
            show_1h_hist = st.toggle(
                "Show 1h live M6_iukf history", value=True, key="od_plt_1h_hist"
            )
            show_fut_truth = st.toggle(
                "Show future Raw SCADA truth", value=True, key="od_plt_fut_truth"
            )
            zoom_cursor = st.toggle(
                "Zoom around cursor t0", value=False, key="od_plt_zoom_cursor"
            )

        if stream_on:
            st.progress(
                min(1.0, max(0.0, (active_t0 - 12) / float(370 - 12))),
                text=f"Live telemetry stream active · t0 = {active_t0} h / 370 h (+{stream_step_h}h / tick)",
            )

        # Compact live cursor telemetry + active forecast error strip
        pde_win_rmse = _sf(snapshot.live_kpis.get("pde_window_rmse_bar"))
        pde_win_mape = _sf(snapshot.live_kpis.get("pde_window_mape_pct"))
        primary_arch = sel_archs[0] if sel_archs else "PI-GRU"
        p_arch_kpi = (snapshot.live_kpis.get("per_arch") or {}).get(primary_arch) or {}
        win_rmse = _sf(p_arch_kpi.get("window_rmse_bar"))
        win_mape = _sf(p_arch_kpi.get("window_mape_pct"))
        win_lp_mape = _sf(p_arch_kpi.get("window_linepack_mape_pct"))
        wall_ms = _sf(p_arch_kpi.get("rollout_wall_ms"))

        with st.grid(4, min_column_width=180, gap="small"):
            kpi_metric(
                f"Inlet / Outlet P at t0 = {active_t0}h",
                f"{_fmt_num(cur.get('p_in_bar'), '{:.2f}')} / {_fmt_num(cur.get('p_out_bar'), '{:.2f}')} bar",
                delta=f"ΔP = {_fmt_num(cur.get('dp_bar'), '{:.2f}', ' bar')} · Q_in {_fmt_num(cur.get('q_in_kg_s'), '{:.1f}', ' kg/s')}",
                delta_color="off",
                icon=":material/compress:",
                help_text="Observed Raw SCADA Inlet and Outlet absolute pressure, pressure drop ΔP, and Inlet mass flow at cursor t0.",
            )
            kpi_metric(
                f"{primary_arch} {snapshot.effective_horizon_h}h window error",
                f"{win_rmse:.3f} bar" if win_rmse is not None else "—",
                delta=(
                    f"{win_mape:.2f}% MAPE · {_format_regime(sel_regime)}"
                    if win_mape is not None
                    else "No future rollout window"
                ),
                delta_color="blue" if win_rmse is not None else "off",
                icon=":material/analytics:",
                help_text="Live causal rollout RMSE and MAPE vs. Raw SCADA over the active forecast window [t0+1..t0+h].",
            )
            kpi_metric(
                f"1-D FVM PDE {snapshot.effective_horizon_h}h error",
                f"{pde_win_rmse:.3f} bar" if pde_win_rmse is not None else "—",
                delta=(
                    f"{pde_win_mape:.2f}% MAPE vs. Raw SCADA"
                    if pde_win_mape is not None
                    else "No future window"
                ),
                delta_color="off",
                icon=":material/functions:",
                help_text="Matched-window 1-D FVM PDE pressure RMSE and MAPE vs. Raw SCADA over [t0+1..t0+h].",
            )
            kpi_metric(
                f"{primary_arch} live linepack MAPE",
                f"{win_lp_mape:.2f}%" if win_lp_mape is not None else "—",
                delta=(
                    f"CPU rollout: {wall_ms:.1f} ms"
                    if wall_ms is not None
                    else f"PDE LP: {_fmt_num(cur.get('lp_pde_t'), '{:,.0f}', ' t')}"
                ),
                delta_color="blue" if win_lp_mape is not None else "off",
                icon=":material/speed:",
                help_text="Live causal rollout GERG-2008 EOS linepack MAPE (%) vs. 1-D FVM PDE and CPU inference wall time.",
            )

        fig_tel = build_telemetry_and_live_sim_figure(
            bundle_pack,
            snapshot,
            show_pde=show_pde,
            show_1h_history=show_1h_hist,
            show_future_truth=show_fut_truth,
            zoom_around_cursor=zoom_cursor,
        )
        st.plotly_chart(
            fig_tel,
            key="od_telemetry_chart",
            width="stretch",
            theme=None,
            alt=build_telemetry_alt_text(snapshot),
        )

    # Live parameter state readout card
    with st.container(border=True):
        card_header(
            f"Live parameter state at t0 = {active_t0} h",
            (
                f"Active {_format_regime(sel_regime)} estimates vs. offline 1-D FVM PDE reference "
                f"(α_ε={OFFLINE_PDE_THETA_REF[0]:.3f}, k_c={OFFLINE_PDE_THETA_REF[1]:.3f}, "
                f"ε_drift={OFFLINE_PDE_THETA_REF[2]:.3f} kg/s) and cold prior "
                f"({COLD_PRIOR_THETA[0]:.2f}, {COLD_PRIOR_THETA[1]:.3f}, {COLD_PRIOR_THETA[2]:.2f} kg/s)."
            ),
        )
        p_th = snapshot.active_theta.get(primary_arch) or {}
        with st.grid(4, min_column_width=170, gap="small"):
            kpi_metric(
                f"{primary_arch} α_ε (friction)",
                _fmt_num(p_th.get("alpha_eps"), "{:.4f}"),
                delta=f"Δ vs. θ*: {_fmt_num(p_th.get('err_alpha'), '{:.4f}')}",
                delta_color="off",
                icon=":material/tune:",
                help_text="Effective Darcy-Weisbach roughness multiplier α_ε active at t0.",
            )
            kpi_metric(
                f"{primary_arch} k_c (capacitance)",
                _fmt_num(p_th.get("k_c"), "{:.4f}"),
                delta=f"Δ vs. θ*: {_fmt_num(p_th.get('err_kc'), '{:.4f}')}",
                delta_color="off",
                icon=":material/tune:",
                help_text="Effective trunkline capacitance / linepack factor k_c active at t0.",
            )
            kpi_metric(
                f"{primary_arch} ε_drift",
                _fmt_num(p_th.get("eps_drift_kg_s"), "{:.3f}", " kg/s"),
                delta=f"Δ vs. θ*: {_fmt_num(p_th.get('err_drift'), '{:.3f}', ' kg/s')}",
                delta_color="off",
                icon=":material/tune:",
                help_text="Mass-flow meter drift bias ε_drift (kg/s) active at t0.",
            )
            kpi_metric(
                f"{primary_arch} ||Δθ(t0)||₂",
                _fmt_num(p_th.get("norm_theta_err"), "{:.3f}"),
                delta=f"Updated at t = {p_th.get('last_update_t_h', active_t0)} h",
                delta_color="blue" if (_sf(p_th.get("norm_theta_err")) or 9.0) < 0.35 else "off",
                icon=":material/straighten:",
                help_text="Normalized dimensionless L2 distance from offline 1-D FVM PDE reference θ*.",
            )

        param_df = _build_param_state_df(snapshot)
        st.dataframe(
            param_df,
            key="od_param_state_table",
            hide_index=True,
            width="stretch",
            column_config={
                "α_ε (friction)": st.column_config.NumberColumn(format="%.4f"),
                "k_c (capacitance)": st.column_config.NumberColumn(format="%.4f"),
                "ε_drift (kg/s)": st.column_config.NumberColumn(format="%.3f"),
                "||Δθ||₂": st.column_config.NumberColumn(format="%.3f"),
                "Last update (h)": st.column_config.NumberColumn(format="%d h"),
            },
            alt=(
                f"Active parameter state table at t0={active_t0}h comparing selected surrogate "
                f"architectures against the offline 1-D FVM PDE reference."
            ),
        )

    # Live telemetry data preview table
    with st.container(border=True):
        tbl_ctrl = card_header(
            "Live telemetry & forecast data preview",
            "Inspect exact SI / bar-abs SCADA observations, 1-D FVM PDE baseline, and live surrogate predictions.",
        )
        slice_choice = str(
            tbl_ctrl.segmented_control(
                "Telemetry slice",
                ["forecast", "lookback", "history"],
                default="forecast",
                required=True,
                format_func=lambda k: {
                    "forecast": f"Forecast [{snapshot.forecast_range_h[0]}..{snapshot.forecast_range_h[1]}h]",
                    "lookback": f"Causal lookback [{snapshot.lookback_range_h[0]}..{snapshot.lookback_range_h[1]}h]",
                    "history": f"History [0..{active_t0}h]",
                }[k],
                key="od_preview_slice",
                label_visibility="collapsed",
            )
            or "lookback"
        )

        if slice_choice == "forecast" and not snapshot.forecast_df.empty:
            show_df = snapshot.forecast_df.copy()
            alt_tbl = (
                f"Live causal forecast table over t={snapshot.forecast_range_h[0]}..{snapshot.forecast_range_h[1]}h "
                f"comparing Raw SCADA, 1-D FVM PDE, and selected surrogates."
            )
        elif slice_choice == "history":
            cols = [
                c
                for c in (
                    "t_h",
                    "p_in_bar",
                    "p_out_bar",
                    "dp_bar",
                    "q_in_kg_s",
                    "q_out_kg_s",
                    "t_in_c",
                    "t_out_c",
                    "p_in_pde_bar",
                    "p_out_pde_bar",
                    "lp_pde_t",
                    "regime",
                )
                if c in snapshot.history_df.columns
            ]
            show_df = snapshot.history_df[cols].tail(72).copy()
            alt_tbl = f"Recent Raw SCADA telemetry history up to t0={active_t0}h (last 72 hourly rows)."
        else:
            cols = [
                c
                for c in (
                    "t_h",
                    "p_in_bar",
                    "p_out_bar",
                    "dp_bar",
                    "q_in_kg_s",
                    "q_out_kg_s",
                    "t_in_c",
                    "t_out_c",
                    "p_in_pde_bar",
                    "p_out_pde_bar",
                    "lp_pde_t",
                    "regime",
                )
                if c in snapshot.lookback_df.columns
            ]
            show_df = snapshot.lookback_df[cols].copy()
            alt_tbl = (
                f"Causal 12-hour lookback telemetry window [{snapshot.lookback_range_h[0]}..{snapshot.lookback_range_h[1]}h] "
                f"entering the surrogate encoder at t0={active_t0}h."
            )

        st.dataframe(
            show_df,
            key="od_telemetry_preview_table",
            hide_index=True,
            width="stretch",
            height=290,
            column_config={
                "t_h": st.column_config.NumberColumn("Time (h)", format="%d"),
                "lead_h": st.column_config.NumberColumn("Lead (h)", format="%d"),
                "p_in_bar": st.column_config.NumberColumn("Inlet P (bar)", format="%.2f"),
                "p_out_bar": st.column_config.NumberColumn("Outlet P (bar)", format="%.2f"),
                "dp_bar": st.column_config.NumberColumn("ΔP (bar)", format="%.2f"),
                "p_in_raw_bar": st.column_config.NumberColumn("Raw Inlet P (bar)", format="%.2f"),
                "p_out_raw_bar": st.column_config.NumberColumn("Raw Outlet P (bar)", format="%.2f"),
                "dp_raw_bar": st.column_config.NumberColumn("Raw ΔP (bar)", format="%.2f"),
                "p_in_pde_bar": st.column_config.NumberColumn("PDE Inlet P (bar)", format="%.2f"),
                "p_out_pde_bar": st.column_config.NumberColumn("PDE Outlet P (bar)", format="%.2f"),
                "dp_pde_bar": st.column_config.NumberColumn("PDE ΔP (bar)", format="%.2f"),
                "p_in_pi_gru_bar": st.column_config.NumberColumn("PI-GRU Inlet P (bar)", format="%.2f"),
                "p_out_pi_gru_bar": st.column_config.NumberColumn("PI-GRU Outlet P (bar)", format="%.2f"),
                "dp_pi_gru_bar": st.column_config.NumberColumn("PI-GRU ΔP (bar)", format="%.2f"),
                "p_in_pi_lstm_bar": st.column_config.NumberColumn("PI-LSTM Inlet P (bar)", format="%.2f"),
                "p_out_pi_lstm_bar": st.column_config.NumberColumn("PI-LSTM Outlet P (bar)", format="%.2f"),
                "dp_pi_lstm_bar": st.column_config.NumberColumn("PI-LSTM ΔP (bar)", format="%.2f"),
                "q_in_kg_s": st.column_config.NumberColumn("Inlet Q (kg/s)", format="%.1f"),
                "q_out_kg_s": st.column_config.NumberColumn("Outlet Q (kg/s)", format="%.1f"),
                "t_in_c": st.column_config.NumberColumn("Inlet T (°C)", format="%.1f"),
                "t_out_c": st.column_config.NumberColumn("Outlet T (°C)", format="%.1f"),
                "t_in_k": st.column_config.NumberColumn("Inlet T (K)", format="%.1f"),
                "t_out_k": st.column_config.NumberColumn("Outlet T (K)", format="%.1f"),
                "lp_pde_t": st.column_config.NumberColumn("PDE LP (t)", format="%.1f"),
                "lp_pi_gru_t": st.column_config.NumberColumn("PI-GRU LP (t)", format="%.1f"),
                "lp_pi_lstm_t": st.column_config.NumberColumn("PI-LSTM LP (t)", format="%.1f"),
                "regime": st.column_config.TextColumn("Operational regime"),
            },
            alt=alt_tbl,
        )

    if snapshot.status_notes:
        with st.expander("Simulation status notes", expanded=False):
            for note in snapshot.status_notes:
                st.caption(f"- {note}")


# ---------------------------------------------------------------------------
# Tab 2: Residuals, Parity & Horizons
# ---------------------------------------------------------------------------


def _render_tab_residuals_parity(
    bundle_pack: OnlineDeploymentBundlePack,
    sel_archs: Tuple[str, ...],
    active_t0: int,
    horizon_h: int,
) -> None:
    if not bundle_pack.has_mass_cons_bundle and not bundle_pack.has_parity_bundle:
        st.info(
            "Precomputed parity and horizon benchmark JSON bundles were not found in the active evaluation directory.",
            title="Benchmark bundles unavailable",
            icon=":material/info:",
        )
        return

    with st.container(border=True):
        ctrl = card_header(
            "Settled multi-horizon pressure RMSE & MAPE vs. Raw SCADA (1h..168h)",
            "Solid lines show causal online M6_iukf and matched-horizon 1-D FVM PDE; dashed lines show Oracle θ*.",
        )
        inc_oracle = bool(ctrl.toggle("Include Oracle θ*", value=True, key="od_t2_oracle"))
        inc_pde = bool(ctrl.toggle("Include 1-D FVM PDE", value=True, key="od_t2_pde"))

        fig_hm = build_horizon_rmse_mape_figure(
            bundle_pack,
            archs=sel_archs,
            include_oracle=inc_oracle,
            include_pde=inc_pde,
            active_horizon_h=horizon_h,
        )
        st.plotly_chart(
            fig_hm,
            key="od_horizon_rmse_mape_chart",
            width="stretch",
            theme=None,
            alt=build_horizon_rmse_mape_alt_text(bundle_pack),
        )

    with st.container(border=True):
        ctrl_kde = card_header(
            "Residual density (KDE) & deployment-time 168h rolling MAPE",
            "Smooth Gaussian KDE pressure residuals vs. Raw SCADA alongside causal 168h rolling MAPE across deployment clock t0.",
        )
        res_h = str(
            ctrl_kde.segmented_control(
                "Residual horizon",
                list(_KDE_HORIZON_LABELS.keys()),
                default="roll_168h",
                required=True,
                format_func=_KDE_HORIZON_LABELS.__getitem__,
                key="od_t2_kde_horizon",
                label_visibility="collapsed",
            )
            or "roll_168h"
        )
        fig_kde = build_residual_kde_and_deployment_mape_figure(
            bundle_pack,
            archs=sel_archs,
            include_oracle=inc_oracle,
            include_pde=inc_pde,
            residual_horizon=res_h,
            cursor_t0_h=active_t0,
        )
        st.plotly_chart(
            fig_kde,
            key="od_residual_kde_chart",
            width="stretch",
            theme=None,
            alt=build_residual_kde_and_deployment_mape_alt_text(bundle_pack),
        )

    with st.container(border=True):
        card_header(
            "1:1 parity plots vs. Raw SCADA (1h live, 24h lead, 168h rolling & 1-D PDE)",
            "Compare predicted vs. observed Raw SCADA Inlet and Outlet pressures with ±0.25 / ±0.50 bar bands.",
        )
        c_hp, c_bd, c_dp = st.columns([2.2, 1.4, 1.0], gap="small", vertical_alignment="bottom")
        par_horizons = tuple(
            c_hp.pills(
                "Parity horizons",
                ["1h", "24h", "168h"],
                default=["1h", "24h", "168h"],
                selection_mode="multi",
                key="od_t2_parity_horizons",
            )
            or ["1h", "24h", "168h"]
        )
        band_bar = float(
            c_bd.segmented_control(
                "Tolerance band",
                [0.25, 0.50],
                default=0.25,
                required=True,
                format_func=lambda v: f"±{v:.2f} bar",
                key="od_t2_parity_band",
            )
            or 0.25
        )
        inc_dp = bool(c_dp.toggle("Include ΔP parity panel", value=True, key="od_t2_parity_dp"))

        fig_par = build_parity_grid_figure(
            bundle_pack,
            archs=sel_archs,
            horizons=par_horizons,
            include_pde=inc_pde,
            include_dp_panel=inc_dp,
            band_bar=band_bar,
        )
        st.plotly_chart(
            fig_par,
            key="od_parity_grid_chart",
            width="stretch",
            theme=None,
            alt=build_parity_grid_alt_text(bundle_pack),
        )

    with st.container(border=True):
        card_header(
            "Exact settled benchmark summary (vs. Raw SCADA & barotropic mass closure)",
            "Unified settled-phase metrics across matched horizons (t0 >= 60 h) for 1-D FVM PDE, online M6_iukf, and Oracle θ*.",
        )
        summary_df = build_settled_summary_table(bundle_pack)
        if summary_df.empty:
            st.info("Settled benchmark summary metrics are unavailable.")
        else:
            st.dataframe(
                summary_df,
                key="od_settled_summary_table",
                hide_index=True,
                width="stretch",
                column_config={
                    "1h RMSE (bar)": st.column_config.NumberColumn(format="%.4f"),
                    "1h MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "24h RMSE (bar)": st.column_config.NumberColumn(format="%.4f"),
                    "24h MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "168h Roll RMSE (bar)": st.column_config.NumberColumn(format="%.4f"),
                    "168h Roll MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "168h Lead RMSE (bar)": st.column_config.NumberColumn(format="%.4f"),
                    "168h Lead MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "1h LP MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "168h LP MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Mass Hourly RMS (t/h)": st.column_config.NumberColumn(format="%.3f"),
                    "Mass Hourly RMS (kg/s)": st.column_config.NumberColumn(format="%.4f"),
                    "Mass 168h |C| (t)": st.column_config.NumberColumn(format="%.2f"),
                    "Mass 168h |C| (% inv)": st.column_config.NumberColumn(format="%.4f%%"),
                },
                alt=(
                    "Exact settled benchmark metrics table comparing 1-D FVM PDE, PI-GRU, and PI-LSTM "
                    "under online M6_iukf and Oracle θ* across 1h, 24h, 168h pressure errors, linepack MAPE, and barotropic mass closure."
                ),
            )


# ---------------------------------------------------------------------------
# Tab 3: Calibration & Linepack MAPE
# ---------------------------------------------------------------------------


def _render_tab_calibration(
    bundle_pack: OnlineDeploymentBundlePack,
    sel_archs: Tuple[str, ...],
    active_t0: int,
    sel_regime: str,
    custom_theta: Optional[Tuple[float, float, float]],
) -> None:
    if not bundle_pack.has_timeseries_bundle:
        st.info(
            "Precomputed `timeseries_bundle.json` was not found in the active evaluation directory.",
            title="Calibration timeline unavailable",
            icon=":material/info:",
        )
        return

    custom_theta_map: Optional[Dict[str, float]] = None
    if sel_regime == "custom" and custom_theta is not None and len(custom_theta) == 3:
        custom_theta_map = {
            "alpha_eps": float(custom_theta[0]),
            "k_c": float(custom_theta[1]),
            "eps_drift_kg_s": float(custom_theta[2]),
        }

    with st.container(border=True):
        ctrl = card_header(
            "Online M6_iukf parameter convergence & linepack MAPE (%)",
            "Evolution of k_c(t), ε_drift(t), α_ε(t), and ||Δθ(t)||₂ overlaid with 1h & 168h Linepack MAPE (%) and pressure RMSE stability.",
        )
        show_unc = bool(
            ctrl.toggle("Show ±1σ IUKF uncertainty", value=False, key="od_t3_show_unc")
        )
        fig_cal = build_param_convergence_and_linepack_mape_figure(
            bundle_pack,
            archs=sel_archs,
            cursor_t0_h=active_t0,
            custom_theta=custom_theta_map,
            show_uncertainty_bands=show_unc,
        )
        st.plotly_chart(
            fig_cal,
            key="od_param_convergence_chart",
            width="stretch",
            theme=None,
            alt=build_param_convergence_alt_text(bundle_pack),
        )

    with st.container(border=True):
        card_header(
            "Parameter convergence milestone checkpoints",
            "Causal online M6_iukf trajectories at key deployment milestones versus the offline 1-D FVM PDE target θ*.",
        )
        checkpoints: List[Tuple[str, int]] = [
            ("Cold start", 12),
            ("Settled gate", SETTLED_GATE_H),
            (f"Active cursor (t0={active_t0}h)", active_t0),
            ("Late converged", 202),
            ("End of trace", 370),
        ]
        rows: List[Dict[str, Any]] = []
        for arch in sel_archs:
            for label, hr in checkpoints:
                th = get_active_theta_at(bundle_pack, arch, hr, regime="M6_iukf")
                rows.append(
                    {
                        "Architecture": arch,
                        "Milestone": label,
                        "t0 (h)": hr,
                        "α_ε": _sf(th.get("alpha_eps")),
                        "k_c": _sf(th.get("k_c")),
                        "ε_drift (kg/s)": _sf(th.get("eps_drift_kg_s")),
                        "||Δθ||₂": _sf(th.get("norm_theta_err")),
                    }
                )
        ref = bundle_pack.pde_reference
        rows.append(
            {
                "Architecture": "1-D FVM PDE",
                "Milestone": "Offline reference θ*",
                "t0 (h)": None,
                "α_ε": _sf(ref.get("alpha_eps")),
                "k_c": _sf(ref.get("k_c")),
                "ε_drift (kg/s)": _sf(ref.get("eps_drift_kg_s")),
                "||Δθ||₂": 0.0,
            }
        )
        st.dataframe(
            pd.DataFrame(rows),
            key="od_calibration_milestones_table",
            hide_index=True,
            width="stretch",
            column_config={
                "t0 (h)": st.column_config.NumberColumn(format="%d h"),
                "α_ε": st.column_config.NumberColumn(format="%.4f"),
                "k_c": st.column_config.NumberColumn(format="%.4f"),
                "ε_drift (kg/s)": st.column_config.NumberColumn(format="%.3f"),
                "||Δθ||₂": st.column_config.NumberColumn(format="%.3f"),
            },
            alt=(
                "Online M6_iukf parameter convergence checkpoint table from cold start (12h) "
                "through settled gate (60h) and late convergence (202h) compared to offline PDE θ*."
            ),
        )


# ---------------------------------------------------------------------------
# Tab 4: Mass Conservation (PDE vs. Surrogates)
# ---------------------------------------------------------------------------


def _render_tab_mass_conservation(
    bundle_pack: OnlineDeploymentBundlePack,
    runtime_pack: SurrogateRuntimePack,
    sel_archs: Tuple[str, ...],
    active_t0: int,
    horizon_h: int,
    sel_regime: str,
    custom_theta: Optional[Tuple[float, float, float]],
    proj_dir_str: str,
) -> None:
    if not bundle_pack.has_mass_cons_bundle:
        st.info(
            "Precomputed `mass_conservation_and_mape_bundle.json` was not found in the active evaluation directory.",
            title="Mass conservation bundle unavailable",
            icon=":material/info:",
        )
        return

    with st.container(border=True):
        ctrl = card_header(
            "Barotropic FVM mass conservation closure (W = 13 settled 168h rollouts)",
            "Hourly continuity residual RMS (t/h, kg/s) and cumulative mass closure (tonnes, % of 21,501 t inventory).",
        )
        mc_inc_oracle = bool(ctrl.toggle("Include Oracle θ*", value=True, key="od_t4_oracle"))
        mc_inc_pde = bool(ctrl.toggle("Include 1-D FVM PDE", value=True, key="od_t4_pde"))
        mc_overlay_live = bool(
            ctrl.toggle(
                "Overlay live rollout",
                value=False,
                key="od_t4_live_overlay",
            )
        )

        live_rollouts = None
        if mc_overlay_live:
            snap_mc = get_deployment_snapshot(
                bundle_pack,
                t0_h=active_t0,
                horizon_h=horizon_h,
                archs=sel_archs,
                regime=sel_regime,
                theta_override=custom_theta if sel_regime == "custom" else None,
                include_live_forecast=True,
                runtime_pack=runtime_pack,
                projections_dir=proj_dir_str,
            )
            live_rollouts = snap_mc.live_rollouts or None

        fig_mc = build_mass_conservation_figure(
            bundle_pack,
            archs=sel_archs,
            include_oracle=mc_inc_oracle,
            include_pde=mc_inc_pde,
            live_rollouts=live_rollouts,
        )
        st.plotly_chart(
            fig_mc,
            key="od_mass_conservation_chart",
            width="stretch",
            theme=None,
            alt=build_mass_conservation_alt_text(bundle_pack, live_rollouts=live_rollouts),
        )

    with st.container(border=True):
        card_header(
            "Barotropic mass conservation summary table",
            f"Evaluated against mean settled trunkline inventory of {bundle_pack.settled_mean_inventory_t:,.1f} tonnes.",
        )
        mc_doc = bundle_pack.mass_cons_bundle
        pde_ms = ((mc_doc.get("pde_continuous") or {}).get("mass_conservation_168h_settled")) or {}
        models_mc = mc_doc.get("models") or {}

        rows: List[Dict[str, Any]] = []
        if pde_ms:
            rows.append(
                {
                    "Model": "1-D FVM PDE (Actual)",
                    "Regime": "Offline calibrated",
                    "Hourly RMS (t/h)": _sf(pde_ms.get("hourly_rms_th")),
                    "Hourly RMS (kg/s)": _sf(pde_ms.get("hourly_rms_kg_s")),
                    "Max |Cum| (t)": _sf(pde_ms.get("mean_max_abs_cum_t")),
                    "Max |Cum| (% inv)": _sf(pde_ms.get("mean_max_abs_cum_pct_inv")),
                    "168h |Cum| (t)": _sf(pde_ms.get("final_168h_mean_abs_cum_t")),
                    "168h |Cum| (% inv)": _sf(pde_ms.get("final_168h_mean_abs_cum_pct_inv")),
                }
            )
        for m_key, arch_lbl, reg_lbl in (
            ("PI-GRU", "PI-GRU", "Online M6_iukf"),
            ("PI-GRU-Oracle", "PI-GRU", "Oracle θ*"),
            ("PI-LSTM", "PI-LSTM", "Online M6_iukf"),
            ("PI-LSTM-Oracle", "PI-LSTM", "Oracle θ*"),
        ):
            if arch_lbl not in sel_archs:
                continue
            ms = (models_mc.get(m_key) or {}).get("mass_conservation_168h_settled") or {}
            if not ms:
                continue
            rows.append(
                {
                    "Model": f"{arch_lbl} ({reg_lbl})",
                    "Regime": reg_lbl,
                    "Hourly RMS (t/h)": _sf(ms.get("hourly_rms_th")),
                    "Hourly RMS (kg/s)": _sf(ms.get("hourly_rms_kg_s")),
                    "Max |Cum| (t)": _sf(ms.get("mean_max_abs_cum_t")),
                    "Max |Cum| (% inv)": _sf(ms.get("mean_max_abs_cum_pct_inv")),
                    "168h |Cum| (t)": _sf(ms.get("final_168h_mean_abs_cum_t")),
                    "168h |Cum| (% inv)": _sf(ms.get("final_168h_mean_abs_cum_pct_inv")),
                }
            )
        if live_rollouts:
            for arch, lr in live_rollouts.items():
                if lr.ok:
                    rows.append(
                        {
                            "Model": f"{arch} live ({_format_regime(lr.regime)}, t0={lr.t0_h}h)",
                            "Regime": f"{lr.effective_horizon_h}h live rollout",
                            "Hourly RMS (t/h)": _sf(lr.metrics.get("mass_hourly_rms_th")),
                            "Hourly RMS (kg/s)": _sf(lr.metrics.get("mass_hourly_rms_kg_s")),
                            "Max |Cum| (t)": _sf(lr.metrics.get("mass_max_abs_cum_t")),
                            "Max |Cum| (% inv)": _sf(lr.metrics.get("mass_max_abs_cum_pct_inv")),
                            "168h |Cum| (t)": _sf(lr.metrics.get("mass_final_abs_cum_t")),
                            "168h |Cum| (% inv)": _sf(lr.metrics.get("mass_final_abs_cum_pct_inv")),
                        }
                    )

        st.dataframe(
            pd.DataFrame(rows),
            key="od_mass_cons_table",
            hide_index=True,
            width="stretch",
            column_config={
                "Hourly RMS (t/h)": st.column_config.NumberColumn(format="%.3f"),
                "Hourly RMS (kg/s)": st.column_config.NumberColumn(format="%.4f"),
                "Max |Cum| (t)": st.column_config.NumberColumn(format="%.2f"),
                "Max |Cum| (% inv)": st.column_config.NumberColumn(format="%.4f%%"),
                "168h |Cum| (t)": st.column_config.NumberColumn(format="%.2f"),
                "168h |Cum| (% inv)": st.column_config.NumberColumn(format="%.4f%%"),
            },
            alt=(
                "Barotropic FVM mass conservation table comparing 1-D FVM PDE, PI-GRU, and PI-LSTM "
                "hourly continuity RMS and cumulative 168h mass closure in tonnes and percent of inventory."
            ),
        )

    with st.container(border=True):
        card_header(
            "Physics note: barotropic continuity operator & barotropic skip",
            "How PipeTwin-450 enforces and audits global mass conservation across the 450 km trunkline.",
        )
        c_eq, c_exp = st.columns([1.15, 1.0], gap="medium")
        with c_eq:
            st.markdown(
                "**1. Exact barotropic FVM continuity residual**\n\n"
                "At every hourly step $h$, the barotropic half-cell FVM operator compares "
                "the GERG-2008 EOS linepack rate of change against net boundary mass inflow "
                "corrected for inlet-policy meter drift $\\varepsilon_{\\text{drift}}$:"
            )
            st.latex(
                r"r_{\text{mass}}(h) = \frac{M_{\text{EOS}}(\mathbf{P}_{h}) - M_{\text{EOS}}(\mathbf{P}_{h-1})}{\Delta t}"
                r" - \left(Q_{\text{in},h} - Q_{\text{out},h} - \varepsilon_{\text{drift}}\right)"
            )
            st.latex(
                r"C(h) = \sum_{k=1}^{h} r_{\text{mass}}(k)\,\Delta t \quad [\text{tonnes}], \qquad"
                r"\epsilon_{\text{inv}}(h) = \frac{|C(h)|}{\overline{M}_{\text{settled}}} \times 100\%"
            )
        with c_exp:
            st.markdown(
                "**2. Why the barotropic skip preserves inventory**\n\n"
                "- **Exact baseline:** The 1-D FVM PDE enforces local cell continuity up to BDF/Radau "
                "integration tolerance (`~0.015 t/h` hourly RMS, `<= 0.21 t` or `< 0.001%` cumulative closure), "
                "visible directly above the lifted `y = 0` axis floor.\n"
                "- **Barotropic skip architecture:** Both `PI-GRU` and `PI-LSTM` anchor their mean pressure "
                "trajectory through a differentiable barotropic integral skip connection conditioned on "
                "$(k_c, \\varepsilon_{\\text{drift}})$, isolating neural learning to spatio-temporal pressure waves "
                "and friction losses.\n"
                "- **Online vs. Oracle closure:** Under causal online `M6_iukf`, residual cumulative mass drift "
                "reflects the finite-sample parameter uncertainty in $\\hat{\\theta}(t_0)$ rather than neural "
                "conservation leakage, tightening smoothly as `M6_iukf` converges past the `60 h` settled gate."
            )


# ---------------------------------------------------------------------------
# Direct Script Execution (Page 3 Body)
# ---------------------------------------------------------------------------

_init_session_state()

raw_ctx = st.session_state.get("_studio_cli_context") or parse_app_context()
proj_dir = resolve_studio_path(raw_ctx.get("projections_dir") or "data/projections_prod")

st.title("PipeTwin-450 online deployment simulation", anchor=False)

bundle_pack = load_online_deployment_bundles(projections_dir=proj_dir)
runtime_pack = load_surrogate_runtime(projections_dir=proj_dir)

if not bundle_pack.is_ready:
    st.error(
        "Raw SCADA telemetry (`data/scada_transient_317h.csv`) could not be loaded. "
        "Verify the repository data path and refresh caches.",
        title="Online deployment telemetry unavailable",
        icon=":material/error:",
    )
    st.button(
        "Refresh caches",
        icon=":material/refresh:",
        key="od_missing_refresh",
        on_click=_clear_online_caches,
    )
else:
    if bundle_pack.missing_artifacts:
        st.warning(
            "Some precomputed 371h benchmark bundles are absent "
            f"({', '.join(bundle_pack.missing_artifacts)}). Live telemetry remains available.",
            title="Partial benchmark artifacts",
            icon=":material/warning:",
        )

    # Deployment Control Bar
    with st.container(border=True):
        r1_c1, r1_c2, r1_c3, r1_c4, r1_c5 = st.columns(
            [1.15, 1.35, 1.95, 0.95, 0.35],
            gap="small",
            vertical_alignment="bottom",
        )
        sel_horizon = int(
            r1_c1.segmented_control(
                "Forecast horizon",
                list(SUPPORTED_HORIZONS_H),
                required=True,
                format_func=lambda h: f"{h}h",
                key="od_horizon_h",
            )
            or 168
        )
        sel_archs_raw = r1_c2.pills(
            "Architectures",
            list(SUPPORTED_ARCHS),
            selection_mode="multi",
            key="od_archs",
        )
        sel_archs: Tuple[str, ...] = tuple(sel_archs_raw) if sel_archs_raw else SUPPORTED_ARCHS
        sel_regime = str(
            r1_c3.segmented_control(
                "Calibration regime",
                ["M6_iukf", "oracle", "custom"],
                required=True,
                format_func=_format_regime,
                key="od_regime",
            )
            or "M6_iukf"
        )
        with r1_c4.popover("Runtime status", icon=":material/info:", width="stretch"):
            st.markdown(f"**SCADA trace rows:** `{bundle_pack.n_rows}` (`0..370 h`)")
            st.markdown(
                f"**Loaded PyTorch CPU surrogates:** "
                f"`{', '.join(runtime_pack.available_archs) if runtime_pack.available_archs else 'None'}`"
            )
            st.markdown(
                f"**Precomputed bundles:** "
                f"Parity `{'OK' if bundle_pack.has_parity_bundle else 'Missing'}` · "
                f"Timeseries `{'OK' if bundle_pack.has_timeseries_bundle else 'Missing'}` · "
                f"Mass/MAPE `{'OK' if bundle_pack.has_mass_cons_bundle else 'Missing'}`"
            )
            st.markdown(
                f"**Offline PDE reference θ*:** "
                f"`α_ε={bundle_pack.pde_reference['alpha_eps']:.6f}`, "
                f"`k_c={bundle_pack.pde_reference['k_c']:.6f}`, "
                f"`ε_drift={bundle_pack.pde_reference['eps_drift_kg_s']:.6f} kg/s`"
            )
            if runtime_pack.errors:
                for err in runtime_pack.errors:
                    st.caption(f"Runtime note: {err}")
        r1_c5.button(
            "",
            icon=":material/refresh:",
            help="Refresh cached SCADA telemetry and benchmark bundles from disk",
            key="od_refresh_caches",
            on_click=_clear_online_caches,
            width="stretch",
        )

        # Row 2: Deployment clock t0 slider + Quick-jump milestones + Play/Pause auto-advance
        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(
            [2.0, 2.3, 0.9, 0.75],
            gap="small",
            vertical_alignment="bottom",
        )
        base_t0_h = int(
            r2_c1.slider(
                "Deployment clock t0 (h)",
                min_value=12,
                max_value=370,
                step=1,
                key="od_t0_h",
                on_change=_on_t0_slider_change,
                help="Strictly causal deployment cursor hour t0 across the 371h Raw SCADA field trace.",
            )
        )
        r2_c2.pills(
            "Milestone presets",
            list(DEPLOYMENT_MILESTONES.keys()),
            selection_mode="single",
            key="od_milestone_pick",
            on_change=_on_milestone_pick,
            help="Jump directly to key online-deployment calibration milestones.",
        )
        stream_on = bool(
            r2_c3.toggle(
                "Play live stream",
                key="od_streaming",
                on_change=_on_streaming_toggle,
                help="Auto-advance the causal deployment clock inside Tab 1 without full-page reruns.",
            )
        )
        stream_step_h = int(
            r2_c4.selectbox(
                "Step / tick",
                [1, 2, 4, 6, 12],
                format_func=lambda s: f"+{s}h",
                key="od_stream_step_h",
                help="Hours advanced per automatic stream tick when Play live stream is enabled.",
            )
        )

    # Custom θ what-if parameter form (only triggers PyTorch rollout on explicit submit)
    applied_custom_theta: Optional[Tuple[float, float, float]] = None
    if sel_regime == "custom":
        cur_a, cur_kc, cur_dr = tuple(
            float(v) for v in st.session_state.get("od_custom_theta", OFFLINE_PDE_THETA_REF)
        )
        a_min, a_max, a_step = THETA_SLIDER_SPEC["alpha_eps"]
        kc_min, kc_max, kc_step = THETA_SLIDER_SPEC["k_c"]
        dr_min, dr_max, dr_step = THETA_SLIDER_SPEC["eps_drift_kg_s"]

        with st.form("od_custom_theta_form", border=True):
            st.markdown("**Custom θ what-if parameters** (submitted on demand to run live PyTorch rollout)")
            st.caption(
                f"Offline PDE θ*: α_ε = {OFFLINE_PDE_THETA_REF[0]:.4f}, "
                f"k_c = {OFFLINE_PDE_THETA_REF[1]:.4f}, "
                f"ε_drift = {OFFLINE_PDE_THETA_REF[2]:.3f} kg/s · "
                f"Cold prior: ({COLD_PRIOR_THETA[0]:.2f}, {COLD_PRIOR_THETA[1]:.3f}, {COLD_PRIOR_THETA[2]:.2f} kg/s)"
            )
            f_c1, f_c2, f_c3, f_c4 = st.columns(
                [1.0, 1.0, 1.0, 0.85], gap="small", vertical_alignment="bottom"
            )
            in_alpha = f_c1.slider(
                "Friction multiplier α_ε",
                min_value=float(a_min),
                max_value=float(a_max),
                value=float(max(a_min, min(a_max, cur_a))),
                step=float(a_step),
                key="od_form_alpha_eps",
            )
            in_kc = f_c2.slider(
                "Capacitance factor k_c",
                min_value=float(kc_min),
                max_value=float(kc_max),
                value=float(max(kc_min, min(kc_max, cur_kc))),
                step=float(kc_step),
                key="od_form_k_c",
            )
            in_drift = f_c3.slider(
                "Meter drift ε_drift (kg/s)",
                min_value=float(dr_min),
                max_value=float(dr_max),
                value=float(max(dr_min, min(dr_max, cur_dr))),
                step=float(dr_step),
                key="od_form_eps_drift",
            )
            submitted = f_c4.form_submit_button(
                "Run custom θ rollout",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            )
            if submitted:
                st.session_state["od_custom_theta"] = (
                    float(in_alpha),
                    float(in_kc),
                    float(in_drift),
                )
        applied_custom_theta = tuple(float(v) for v in st.session_state["od_custom_theta"])

    active_t0_display = (
        int(st.session_state.get("od_stream_cursor_h", base_t0_h)) if stream_on else base_t0_h
    )
    st.caption(
        f"Trace: 371h Raw SCADA (`data/scada_transient_317h.csv`) · "
        f"Clock: t0 = {active_t0_display} h · Horizon: {sel_horizon}h · "
        f"Architectures: {', '.join(sel_archs)} · Regime: {_format_regime(sel_regime)}"
    )

    _render_top_kpis(bundle_pack, sel_archs)

    tabs = st.tabs(OD_TAB_LABELS, on_change="rerun", key="od_tabs")

    if tabs[0].open:
        with tabs[0]:

            @st.fragment(run_every="1.5s" if stream_on else None)
            def _live_telemetry_fragment() -> None:
                _render_live_telemetry_body(
                    bundle_pack=bundle_pack,
                    runtime_pack=runtime_pack,
                    base_t0_h=base_t0_h,
                    horizon_h=sel_horizon,
                    sel_archs=sel_archs,
                    sel_regime=sel_regime,
                    custom_theta=applied_custom_theta,
                    stream_on=stream_on,
                    stream_step_h=stream_step_h,
                    proj_dir_str=str(proj_dir),
                )

            _live_telemetry_fragment()

    if tabs[1].open:
        with tabs[1]:
            _render_tab_residuals_parity(
                bundle_pack=bundle_pack,
                sel_archs=sel_archs,
                active_t0=active_t0_display,
                horizon_h=sel_horizon,
            )

    if tabs[2].open:
        with tabs[2]:
            _render_tab_calibration(
                bundle_pack=bundle_pack,
                sel_archs=sel_archs,
                active_t0=active_t0_display,
                sel_regime=sel_regime,
                custom_theta=applied_custom_theta,
            )

    if tabs[3].open:
        with tabs[3]:
            _render_tab_mass_conservation(
                bundle_pack=bundle_pack,
                runtime_pack=runtime_pack,
                sel_archs=sel_archs,
                active_t0=active_t0_display,
                horizon_h=sel_horizon,
                sel_regime=sel_regime,
                custom_theta=applied_custom_theta,
                proj_dir_str=str(proj_dir),
            )

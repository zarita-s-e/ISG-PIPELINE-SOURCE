"""PipeTwin-450 Pipeline Dataset Explorer — full-width academic dashboard.

Launch via ``pipepool-studio`` or ``./venv/bin/python -m eda_studio.cli``.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import pyarrow as pa
import streamlit as st

from eda_studio.cli import parse_app_context
from eda_studio.diagnostics import (
    BAROTROPIC_CLOSURE_LIMIT_REL,
    DIURNAL_BREATHING_LIMIT_REL,
    OUTLET_TRIP_PRESSURE_BAR_ABS,
    select_quick_jump_presets,
)
from eda_studio.io_layer import ProjectionSummary, ViewSummary
from eda_studio.pages_impl import (
    StudioContext,
    _dir_sig_for_projections,
    _dir_sig_for_views,
    cached_discover_projections,
    cached_discover_views,
    cached_load_projection_artifacts,
    cached_load_view_manifests,
    cached_scenario_label_map,
    clear_studio_caches,
    format_error_pct,
    format_event_family,
    format_split_label,
    kpi_metric,
    projection_artifacts_mtime_sig,
    resolve_studio_path,
    view_manifest_mtime_sig,
)
from eda_studio.pages_impl import (
    view_forecast_windows,
    view_mass_conservation,
    view_sampling_distributions,
    view_trajectory,
)

st.set_page_config(
    page_title="PipeTwin-450 Pipeline Dataset Explorer",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TAB_LABELS: Tuple[str, ...] = (
    ":material/balance: Mass conservation",
    ":material/bar_chart: Sampling distributions",
    ":material/timeline: Trajectory & parameters (240 h)",
    ":material/view_timeline: Forecast windows",
)


def _on_scenario_change() -> None:
    """Clear scatter-click dedup token when scenario changes manually."""
    st.session_state["_last_scatter_token"] = None


def _on_extreme_case_pick(targets: Dict[str, str]) -> None:
    """Jump directly to an extreme scenario and clear restrictive filters."""
    picked = st.session_state.get("ctrl_extreme_cases")
    sid = targets.get(str(picked))
    if sid:
        st.session_state["ctrl_split"] = "all"
        st.session_state["ctrl_family"] = "all"
        st.session_state["ctrl_scenario_id"] = sid
        st.session_state["active_scenario_id"] = sid
        st.session_state["_last_scatter_token"] = None


def _check_runtime_compatibility() -> List[str]:
    """Return runtime compatibility issues when launched outside the repository venv."""
    issues: List[str] = []
    missing_st: List[str] = []
    if not hasattr(st, "grid"):
        missing_st.append("st.grid")
    if not hasattr(st, "menu_button"):
        missing_st.append("st.menu_button")
    try:
        if "on_change" not in inspect.signature(st.tabs).parameters:
            missing_st.append("st.tabs(on_change=...)")
    except (TypeError, ValueError):
        pass
    if missing_st:
        issues.append(
            f"Streamlit {st.__version__} is missing required APIs ({', '.join(missing_st)}); "
            "requires streamlit>=1.68.0."
        )

    try:
        pa_major = int(str(pa.__version__).split(".", 1)[0])
    except ValueError:
        pa_major = 0
    if pa_major and pa_major < 20:
        issues.append(
            f"PyArrow {pa.__version__} cannot read Parquet size-statistics histograms written by "
            "PyArrow 25.x (OSError: Repetition level histogram size mismatch); requires pyarrow>=20.0.0."
        )
    return issues


def _render_runtime_incompatibility(issues: List[str]) -> None:
    """Render a legacy-Streamlit-safe error banner with exact venv launch instructions."""
    st.title("PipeTwin-450 pipeline dataset explorer", anchor=False)
    bullets = "\n".join(f"- {item}" for item in issues)
    body = (
        f"Active interpreter: `{sys.executable}` "
        f"(Python {sys.version.split()[0]}, Streamlit {st.__version__}, PyArrow {pa.__version__}).\n\n"
        f"{bullets}\n\n"
        "Launch EDA Studio with the repository virtual environment instead:"
    )
    try:
        has_title = "title" in inspect.signature(st.error).parameters
    except (TypeError, ValueError):
        has_title = False
    if has_title:
        st.error(body, title="Incompatible Python environment for EDA Studio", icon=":material/error:")
    else:
        st.error(f"Incompatible Python environment for EDA Studio\n\n{body}")
    st.code(
        "./venv/bin/python -m eda_studio.cli \\\n"
        "    --physics-pool-dir data/physics_pool_prod \\\n"
        "    --projections-dir data/projections_prod \\\n"
        "    --default-view pool-v4.1-prod-8k",
        language="bash",
    )


def _apply_refresh_cache() -> None:
    clear_studio_caches()


def _filter_manifest(all_df: pd.DataFrame, split_choice: str, family_choice: str) -> pd.DataFrame:
    if all_df.empty:
        return all_df
    mask = pd.Series(True, index=all_df.index)
    if split_choice == "in_distribution":
        if "is_ood" in all_df.columns:
            mask &= ~all_df["is_ood"].astype(bool)
        elif "split" in all_df.columns:
            mask &= all_df["split"].astype(str).isin(("train", "val", "test"))
    elif split_choice != "all" and "split" in all_df.columns:
        mask &= all_df["split"].astype(str) == split_choice
    if family_choice != "all" and "event_family" in all_df.columns:
        mask &= all_df["event_family"].astype(str) == family_choice
    return all_df.loc[mask].copy()


def _build_extreme_case_options(
    presets: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    specs = (
        ("worst_baro", "Worst Barotropic Closure", "Worst barotropic error"),
        ("max_breath", "Max Diurnal Breathing", "Max thermal breathing"),
        ("lowest_p", "Lowest Suction Pressure", "Lowest outlet pressure"),
    )
    keys: List[str] = []
    labels: Dict[str, str] = {}
    targets: Dict[str, str] = {}
    for code, preset_key, title in specs:
        info = presets.get(preset_key)
        if not info:
            continue
        val = float(info["metric_value"])
        if code == "worst_baro":
            val_txt = format_error_pct(val * 100.0)
        elif code == "max_breath":
            val_txt = f"{val * 100.0:.2f}%"
        else:
            val_txt = f"{val:.2f} bar"
        keys.append(code)
        labels[code] = f"{title} ({val_txt})"
        targets[code] = str(info["scenario_id"])
    return keys, labels, targets


def _render_top_control_bar() -> Optional[StudioContext]:
    raw_ctx = parse_app_context()
    pool_dir = resolve_studio_path(raw_ctx["physics_pool_dir"] or "data/physics_pool")
    proj_dir = resolve_studio_path(raw_ctx["projections_dir"] or "data/projections")
    default_view = raw_ctx.get("default_view")

    st.title("PipeTwin-450 pipeline dataset explorer", anchor=False)

    views: List[ViewSummary] = cached_discover_views(str(pool_dir), _dir_sig_for_views(pool_dir))
    if not views:
        st.error(f"No physics pool views found under {pool_dir / 'views'}.", icon=":material/error:")
        st.button("Refresh cache", icon=":material/refresh:", key="ctrl_refresh_cache", on_click=_apply_refresh_cache)
        return None

    view_ids = [v.view_id for v in views]
    default_idx = view_ids.index(default_view) if (default_view in view_ids) else 0
    if st.session_state.get("ctrl_view_id") not in view_ids:
        st.session_state["ctrl_view_id"] = view_ids[default_idx]

    selected_view_id = str(st.session_state["ctrl_view_id"])
    if st.session_state.get("_loaded_view_id") != selected_view_id:
        st.session_state["_loaded_view_id"] = selected_view_id
        for key in ("ctrl_split", "ctrl_family", "ctrl_scenario_id", "_last_scatter_token"):
            st.session_state.pop(key, None)

    view_summary = next(v for v in views if v.view_id == selected_view_id)
    manifest_sig = view_manifest_mtime_sig(pool_dir, selected_view_id)
    try:
        manifest_bundle = cached_load_view_manifests(str(pool_dir), selected_view_id, manifest_sig)
    except OSError as exc:
        st.error(str(exc), title="Could not read Physics Pool manifest", icon=":material/error:")
        st.button("Refresh cache", icon=":material/refresh:", key="ctrl_refresh_cache", on_click=_apply_refresh_cache)
        return None
    all_df: pd.DataFrame = manifest_bundle["all_manifest_df"]

    projs: List[ProjectionSummary] = cached_discover_projections(
        str(proj_dir), selected_view_id, _dir_sig_for_projections(proj_dir)
    )
    primary_proj: Optional[ProjectionSummary] = (
        next((p for p in projs if p.has_qa_report and "modal_scada" in p.projection_tag), None)
        or next((p for p in projs if p.has_qa_report), None)
        or (projs[0] if projs else None)
    )
    primary_artifacts: Dict[str, Any] = {}
    if primary_proj is not None:
        pdir = primary_proj.projection_dir
        primary_artifacts = cached_load_projection_artifacts(str(pdir), projection_artifacts_mtime_sig(pdir))

    presets = select_quick_jump_presets(all_df, qa_report=primary_artifacts.get("qa_report"))
    extreme_keys, extreme_labels, extreme_targets = _build_extreme_case_options(presets)

    # Resolve any queued cross-view scatter selection before widget instantiation
    pending_sid = st.session_state.pop("_pending_scenario_id", None)
    if pending_sid and not all_df.empty and str(pending_sid) in set(all_df["scenario_id"].astype(str)):
        st.session_state["ctrl_split"] = "all"
        st.session_state["ctrl_family"] = "all"
        st.session_state["ctrl_scenario_id"] = str(pending_sid)

    raw_splits = sorted(all_df["split"].astype(str).unique().tolist()) if "split" in all_df.columns else []
    split_order = ["train", "val", "test"]
    ordered_splits = [s for s in split_order if s in raw_splits] + [s for s in raw_splits if s not in split_order]
    has_ood = any(s not in split_order for s in ordered_splits)
    split_opts = ["all", *(["in_distribution"] if has_ood else []), *ordered_splits]

    raw_families = sorted(all_df["event_family"].astype(str).unique().tolist()) if "event_family" in all_df.columns else []
    family_opts = ["all", *raw_families]

    if st.session_state.get("ctrl_split") not in split_opts:
        st.session_state["ctrl_split"] = "all"
    if st.session_state.get("ctrl_family") not in family_opts:
        st.session_state["ctrl_family"] = "all"

    # Cached readable scenario labels (avoids O(N) Python loop across 8k rows on every rerun)
    label_map = cached_scenario_label_map(str(pool_dir), selected_view_id, manifest_sig, all_df)

    with st.container(border=True):
        c_view, c_split, c_fam, c_scen, c_ext, c_ref = st.columns(
            [1.25, 1.25, 1.35, 2.35, 1.15, 0.35],
            gap="small",
            vertical_alignment="bottom",
        )
        chosen_view = c_view.selectbox("Dataset view", options=view_ids, key="ctrl_view_id")
        if chosen_view != selected_view_id:
            st.rerun()

        sel_split = c_split.selectbox("Split", options=split_opts, format_func=format_split_label, key="ctrl_split")
        sel_family = c_fam.selectbox("Event family", options=family_opts, format_func=format_event_family, key="ctrl_family")

        filtered_df = _filter_manifest(all_df, str(sel_split), str(sel_family))
        filter_empty = filtered_df.empty and not all_df.empty
        scenario_opts = (
            filtered_df["scenario_id"].astype(str).tolist()
            if not filtered_df.empty
            else all_df["scenario_id"].astype(str).tolist()
        )
        if scenario_opts:
            if st.session_state.get("ctrl_scenario_id") not in scenario_opts:
                st.session_state["ctrl_scenario_id"] = scenario_opts[0]
            active_sid = str(
                c_scen.selectbox(
                    "Active scenario",
                    options=scenario_opts,
                    format_func=lambda s: label_map.get(s, s),
                    key="ctrl_scenario_id",
                    on_change=_on_scenario_change,
                )
            )
            st.session_state["active_scenario_id"] = active_sid
        else:
            active_sid = ""
            st.session_state["active_scenario_id"] = ""

        c_ext.menu_button(
            "Extreme cases",
            options=extreme_keys,
            format_func=extreme_labels.__getitem__,
            icon=":material/bolt:",
            help="Jump directly to worst barotropic error, maximum thermal breathing, or lowest outlet pressure",
            key="ctrl_extreme_cases",
            on_click=_on_extreme_case_pick,
            args=(extreme_targets,),
            disabled=not extreme_keys,
            width="stretch",
        )
        c_ref.button(
            "",
            icon=":material/refresh:",
            help="Refresh cached manifests and trajectories from disk",
            key="ctrl_refresh_cache",
            on_click=_apply_refresh_cache,
            width="stretch",
        )

    filter_parts: List[str] = [f"View: {selected_view_id}"]
    if sel_split != "all":
        filter_parts.append(f"Split: {format_split_label(str(sel_split))}")
    if sel_family != "all":
        filter_parts.append(f"Event family: {format_event_family(str(sel_family))}")
    scope_count = len(filtered_df) if not filtered_df.empty else len(all_df)
    filter_parts.append(f"Showing {scope_count:,} of {len(all_df):,} scenarios")
    if active_sid:
        filter_parts.append(f"Active: {label_map.get(active_sid, active_sid)}")
    st.caption(" · ".join(filter_parts))

    if filter_empty:
        st.info("No scenarios match the selected split and event-family combination; showing all scenarios.")

    return StudioContext(
        physics_pool_dir=pool_dir,
        projections_dir=proj_dir,
        view_id=selected_view_id,
        view_summary=view_summary,
        manifest_bundle=manifest_bundle,
        filtered_df=filtered_df,
        selected_scenario_id=active_sid,
        primary_proj=primary_proj,
        primary_artifacts=primary_artifacts,
        primary_catalog=pd.DataFrame(),
        quick_jump_presets=presets,
        available_projs=tuple(projs),
    )


def _render_executive_kpis(ctx: StudioContext) -> None:
    all_df = ctx.manifest_bundle["all_manifest_df"]
    scope_df = ctx.filtered_df if not ctx.filtered_df.empty else all_df
    if scope_df.empty:
        return

    baro_pct = pd.to_numeric(scope_df.get("eps_baro"), errors="coerce").dropna().to_numpy(dtype=np.float64) * 100.0
    breath_pct = pd.to_numeric(scope_df.get("eps_breath"), errors="coerce").dropna().to_numpy(dtype=np.float64) * 100.0
    p_col = "min_p_bar" if "min_p_bar" in scope_df.columns else "p_out_steady_bar"
    min_p_vals = pd.to_numeric(scope_df.get(p_col), errors="coerce").dropna().to_numpy(dtype=np.float64)

    med_baro = float(np.median(baro_pct)) if baro_pct.size else 0.0
    max_baro = float(np.max(baro_pct)) if baro_pct.size else 0.0
    med_breath = float(np.median(breath_pct)) if breath_pct.size else 0.0
    max_breath = float(np.max(breath_pct)) if breath_pct.size else 0.0
    min_p = float(np.min(min_p_vals)) if min_p_vals.size else float("nan")

    baro_limit = BAROTROPIC_CLOSURE_LIMIT_REL * 100.0
    breath_limit = DIURNAL_BREATHING_LIMIT_REL * 100.0
    acc_pct = ctx.view_summary.acceptance_rate * 100.0
    trip_margin = min_p - OUTLET_TRIP_PRESSURE_BAR_ABS

    with st.grid(5, min_column_width=190, gap="small"):
        kpi_metric(
            "Accepted scenarios",
            f"{len(scope_df):,}",
            delta=(
                f"{acc_pct:.1f}% acceptance ({ctx.view_summary.n_main_scenarios} main, {ctx.view_summary.n_ood_scenarios} OOD)"
                if len(scope_df) == len(all_df)
                else f"of {len(all_df):,} total ({acc_pct:.1f}% acceptance)"
            ),
            icon=":material/dataset:",
            help_text="Number of accepted physical simulation scenarios in the active filter selection.",
        )
        kpi_metric(
            "Median barotropic error",
            format_error_pct(med_baro),
            delta=f"Pass (< {baro_limit:.2f}%)" if med_baro < baro_limit else f"Exceeds {baro_limit:.2f}% limit",
            delta_color="green" if med_baro < baro_limit else "red",
            icon=":material/balance:",
            help_text="Median barotropic mass conservation residual |M_baro − M_flow| / M_0 across active scenarios.",
        )
        kpi_metric(
            "Max barotropic error",
            format_error_pct(max_baro),
            delta=f"Pass (< {baro_limit:.2f}%)" if max_baro < baro_limit else f"Exceeds {baro_limit:.2f}% limit",
            delta_color="green" if max_baro < baro_limit else "red",
            icon=":material/verified:",
            help_text="Worst-case peak barotropic mass conservation error across active scenarios.",
        )
        kpi_metric(
            "Median thermal breathing",
            f"{med_breath:.2f}%",
            delta=f"Max {max_breath:.2f}% (limit {breath_limit:.2f}%)",
            delta_color="green" if max_breath < breath_limit else "red",
            icon=":material/thermostat:",
            help_text="Median thermal linepack breathing |M_EOS − M_flow| / M_0 driven by gas temperature variations.",
        )
        kpi_metric(
            "Minimum outlet pressure",
            f"{min_p:.2f} bar" if np.isfinite(min_p) else "—",
            delta=(
                f"{trip_margin:+.2f} bar above 40 barg trip"
                if np.isfinite(trip_margin) and trip_margin >= 0.0
                else (f"{trip_margin:.2f} bar below 40 barg trip" if np.isfinite(trip_margin) else "Unavailable")
            ),
            delta_color="green" if (np.isfinite(trip_margin) and trip_margin >= 0.0) else "orange",
            icon=":material/compress:",
            help_text="Lowest absolute outlet pressure reached at Outlet Station relative to the 40 barg (41.01 bar abs) trip threshold.",
        )


def main() -> None:
    compat_issues = _check_runtime_compatibility()
    if compat_issues:
        _render_runtime_incompatibility(compat_issues)
        return

    ctx = _render_top_control_bar()
    if ctx is None:
        return

    _render_executive_kpis(ctx)

    tabs = st.tabs(TAB_LABELS, on_change="rerun", key="main_tabs")
    if tabs[0].open:
        with tabs[0]:
            view_mass_conservation.render(ctx)
    if tabs[1].open:
        with tabs[1]:
            view_sampling_distributions.render(ctx)
    if tabs[2].open:
        with tabs[2]:
            view_trajectory.render(ctx)
    if tabs[3].open:
        with tabs[3]:
            view_forecast_windows.render(ctx)


if __name__ == "__main__":
    main()

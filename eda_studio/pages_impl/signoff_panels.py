"""Production visual sign-off panels for SPEC-OPS-8K-V1.0 §4.2.

Provides:
- Live ``12/12`` ISO/IEC 5259-2 QA scorecard & ``4/4`` ``assets_lock/`` SHA-256 verification.
- Gate A.1 ``5x5`` ``(alpha_eps, p_anchor_bar)`` quintile acceptance heatmap, ``[q05, q95]``
  train ODD containment check, and ``rejection_ledger.parquet`` / ``rejected_ledger.parquet``
  outlier inspection.
- Projection A vs. Projection B selector (``modal_scada`` vs. ``modal_clean``) for View 4.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from eda_studio.diagnostics import (
    MIN_CELL_ACCEPTANCE_FLOOR,
    compute_ab_scada_diff,
    compute_quintile_acceptance_matrix,
    compute_train_odd_containment,
    extract_iso_5259_scorecard,
)
from eda_studio.io_layer import ProjectionSummary
from eda_studio.pages_impl import (
    StudioContext,
    cached_load_projection_artifacts,
    cached_load_window_catalog,
    cached_verify_lineage_live,
    format_qa_gate_name,
    format_qa_summary_text,
    get_active_trajectory,
    get_scenario_windows,
    kpi_metric,
    lineage_mtime_sig,
    projection_artifacts_mtime_sig,
    projection_shards_mtime_sig,
)
from eda_studio.plots import (
    plot_iso_5259_safety_margins,
    plot_quintile_acceptance_heatmap,
)

_ODD_DISPLAY: Dict[str, Tuple[str, str]] = {
    "alpha_eps": ("Roughness multiplier (α_ε)", "×"),
    "k_c": ("Capacitance factor (k_c)", "×"),
    "lhs_eps_drift_prior_kg_s": ("Inlet flowmeter drift (ε_drift)", "kg/s"),
}

_WINDOW_CLASS_LABELS: Dict[str, str] = {
    "steady_state": "Steady state",
    "mild_transient": "Mild transient",
    "heavy_transient": "Heavy transient",
}

_PHASE1_TRUTH_SENTINEL = "__phase1_truth__"


def _format_window_class(raw: Any) -> str:
    key = str(raw or "")
    return _WINDOW_CLASS_LABELS.get(key, key.replace("_", " ").capitalize() or "Standard")


def render_qa_and_lineage_panel(ctx: StudioContext) -> None:
    """Render 12/12 ISO/IEC 5259-2 gates and live 4/4 assets_lock/ SHA-256 verification."""
    qa_report = ctx.primary_artifacts.get("qa_report")
    proj_dir = ctx.primary_proj.projection_dir if ctx.primary_proj is not None else None

    if qa_report:
        cards = ctx.manifest_bundle.get("dataset_cards") or {}
        sc_df = extract_iso_5259_scorecard(
            qa_report,
            dataset_card=next(iter(cards.values()), None),
            prepare_card=ctx.primary_artifacts.get("prepare_card"),
        )
        n_pass = int(sc_df["passed"].astype(bool).sum()) if not sc_df.empty else 0
        n_tot = int(len(sc_df))
        st.caption(
            f"ISO/IEC 5259-2:2024 production gates: {n_pass} of {n_tot} passed "
            f"({'PASS' if n_tot > 0 and n_pass == n_tot else 'FAIL'})."
        )
        if not sc_df.empty:
            qa_table = pd.DataFrame(
                {
                    "Gate ID": sc_df["short_id"].astype(str),
                    "Check": [format_qa_gate_name(g) for g in sc_df["gate"]],
                    "Status": ["PASS" if bool(p) else "FAIL" for p in sc_df["passed"]],
                    "Measured": [format_qa_summary_text(v) for v in sc_df["measured_summary"]],
                    "Criterion": [format_qa_summary_text(v) for v in sc_df["threshold_summary"]],
                }
            )
            st.dataframe(
                qa_table,
                width="stretch",
                hide_index=True,
                alt="ISO/IEC 5259-2 quality-assurance gate outcomes, measured values, and acceptance criteria",
            )
            st.plotly_chart(
                plot_iso_5259_safety_margins(sc_df),
                key="v1_iso_safety_margins",
                width="stretch",
                theme=None,
                alt="Normalized ISO/IEC 5259-2 gate safety margins showing headroom above the 1.0 pass threshold",
            )

    # Live 4/4 assets_lock/ SHA-256 cryptographic lineage verification
    lineage = cached_verify_lineage_live(
        str(ctx.physics_pool_dir),
        ctx.view_id,
        str(proj_dir) if proj_dir is not None else None,
        lineage_mtime_sig(ctx.physics_pool_dir, ctx.view_id, proj_dir),
    )
    n_ok = int(lineage.get("assets_verified_count", 0))
    n_all = int(lineage.get("assets_total_count", 4))
    sim_info = lineage.get("simulation_config") or {}
    git_live = lineage.get("git_live") or {}

    with st.grid(3, min_column_width=190, gap="small"):
        kpi_metric(
            "Locked engine assets",
            f"{n_ok} / {n_all} MATCH",
            delta="All SHA-256 digests verified" if n_ok == n_all else "Checksum mismatch or missing asset",
            delta_color="green" if n_ok == n_all else "red",
            icon=":material/lock:",
        )
        kpi_metric(
            "Reference config SHA-256",
            str(sim_info.get("status", "UNKNOWN")),
            delta=str(sim_info.get("sha256", ""))[:16] or "Unavailable",
            delta_color="green" if sim_info.get("status") == "MATCH" else "red",
            icon=":material/verified_user:",
        )
        git_dirty = bool(git_live.get("git_dirty", True))
        kpi_metric(
            "Repository git state",
            str(git_live.get("git_sha", "unknown"))[:10],
            delta="Clean tree" if not git_dirty else f"Dirty ({git_live.get('dirty_file_count', 0)} modified)",
            delta_color="green" if not git_dirty else "orange",
            icon=":material/commit:",
        )

    assets = lineage.get("assets") or []
    if assets:
        asset_df = pd.DataFrame(
            [
                {
                    "Asset": str(a.get("asset_key", "")),
                    "Locked file": str(a.get("locked_filename", "")),
                    "Status": str(a.get("status", "")),
                    "SHA-256 (prefix)": str(a.get("actual_sha256", ""))[:16] or "—",
                    "Matches source": "Yes" if bool(a.get("source_matches_lock")) else "No",
                    "Detail": str(a.get("detail", "")),
                }
                for a in assets
            ]
        )
        st.dataframe(
            asset_df,
            width="stretch",
            hide_index=True,
            alt="Live SHA-256 cryptographic verification of the four locked physics engine assets",
        )


def render_gate_a1_and_rejections_expander(ctx: StudioContext) -> None:
    """Render dynamic Gate A.1 5x5 quintile, train [q05, q95] ODD containment & rejection ledger panel."""
    exp = st.expander(
        "Gate A.1 quintile acceptance, train ODD containment & rejection ledger",
        icon=":material/grid_view:",
        expanded=False,
        on_change="rerun",
        key="v2_gate_a1_expander",
    )
    if not exp.open:
        return

    with exp:
        main_df = ctx.manifest_bundle["manifest_df"]
        main_rej_df = ctx.manifest_bundle["rejection_df"]
        all_rej_df = ctx.manifest_bundle["all_rejection_df"]

        q_res = compute_quintile_acceptance_matrix(main_df, main_rej_df)
        rate_mat = np.asarray(q_res["rate_matrix"], dtype=np.float64)
        green_cells = int(np.sum(np.isfinite(rate_mat) & (rate_mat >= MIN_CELL_ACCEPTANCE_FLOOR)))
        pop_cells = int(q_res["n_populated_cells"])
        overall_pct = float(q_res["overall_acceptance"]) * 100.0
        min_cell_pct = float(q_res["min_cell_acceptance"]) * 100.0

        with st.grid(4, min_column_width=180, gap="small"):
            kpi_metric(
                "Quintile cells >= 80%",
                f"{green_cells} / 25",
                delta="PASS (all 25 green)" if green_cells == 25 else f"{pop_cells} populated",
                delta_color="green" if green_cells == 25 else "orange",
                icon=":material/grid_on:",
            )
            kpi_metric(
                "Overall acceptance",
                f"{overall_pct:.2f}%",
                delta="PASS (>= 92%)" if overall_pct >= 92.0 else "Below 92% prod target",
                delta_color="green" if overall_pct >= 92.0 else "orange",
                icon=":material/check_circle:",
            )
            kpi_metric(
                "Min quintile cell",
                f"{min_cell_pct:.1f}%",
                delta="PASS (>= 80%)" if q_res["passes_cell_floor"] else "Below 80% floor",
                delta_color="green" if q_res["passes_cell_floor"] else "red",
                icon=":material/analytics:",
            )
            kpi_metric(
                "Rejected candidates",
                f"{len(all_rej_df):,}",
                delta=f"{q_res['n_rejected']:,} main · {max(0, len(all_rej_df) - q_res['n_rejected']):,} OOD",
                icon=":material/report:",
            )

        st.plotly_chart(
            plot_quintile_acceptance_heatmap(q_res),
            key="v2_quintile_heatmap",
            width="stretch",
            theme=None,
            alt="Five-by-five roughness multiplier versus anchor pressure quintile acceptance heatmap against the 80 percent floor",
        )

        # Train [q05, q95] ODD containment table
        cont = compute_train_odd_containment(main_df)
        if cont:
            st.markdown("**Train split [q05, q95] operational design domain (ODD) containment**")
            odd_rows: List[Dict[str, Any]] = []
            for key, info in cont.items():
                disp_name, units = _ODD_DISPLAY.get(key, (key, ""))
                odd_rows.append(
                    {
                        "Parameter": disp_name,
                        "Units": units,
                        "Train q05": float(info["q05"]),
                        "Field target": float(info["target"]),
                        "Train q95": float(info["q95"]),
                        "Train median": float(info["median"]),
                        "Status": "PASS (contained)" if bool(info["contained"]) else "FAIL (outside)",
                    }
                )
            st.dataframe(
                pd.DataFrame(odd_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Train q05": st.column_config.NumberColumn("Train q05", format="%.4f"),
                    "Field target": st.column_config.NumberColumn("Field target", format="%.4f"),
                    "Train q95": st.column_config.NumberColumn("Train q95", format="%.4f"),
                    "Train median": st.column_config.NumberColumn("Train median", format="%.4f"),
                },
                alt="Train split fifth-to-ninety-fifth percentile containment of calibrated field reference parameters",
            )

        # Rejection ledger inspection
        st.markdown("**Rejection ledger inspection**")
        if all_rej_df.empty:
            st.info("No rejected candidates recorded in rejection_ledger.parquet for this dataset view.")
        else:
            reasons = q_res.get("rejection_reasons") or {}
            if reasons:
                reason_txt = " · ".join(f"{k}: {v:,}" for k, v in reasons.items())
                st.caption(f"Main rejection reasons: {reason_txt}")
            show_cols = [
                c
                for c in (
                    "scenario_id",
                    "campaign_id",
                    "split",
                    "event_family",
                    "reason_code",
                    "alpha_eps",
                    "p_anchor_bar",
                    "m_ss_kg_s",
                    "k_c",
                    "detail",
                )
                if c in all_rej_df.columns
            ]
            preview_df = all_rej_df[show_cols].head(200) if show_cols else all_rej_df.head(200)
            st.dataframe(
                preview_df,
                width="stretch",
                hide_index=True,
                alt="Rejected candidate scenarios and rejection reason codes from the physics pool rejection ledger",
            )


def select_ab_projections_and_windows(
    ctx: StudioContext,
) -> Optional[Dict[str, Any]]:
    """Render Projection A / Projection B selectors and load matched forecast windows for View 4."""
    projs: List[ProjectionSummary] = list(ctx.available_projs) if ctx.available_projs else (
        [ctx.primary_proj] if ctx.primary_proj is not None else []
    )
    if not projs:
        return None

    proj_by_tag = {p.projection_tag: p for p in projs}
    tags = list(proj_by_tag.keys())
    default_a = next((t for t in tags if "modal_scada" in t), ctx.primary_proj.projection_tag if ctx.primary_proj else tags[0])
    if st.session_state.get("v4_proj_a") not in tags:
        st.session_state["v4_proj_a"] = default_a

    # Projection B options: compiled peer projections (defaulting to modal_clean if present) + Phase-1 truth fallback
    clean_tag = next((t for t in tags if "modal_clean" in t), None)
    b_options: List[str] = [*tags, _PHASE1_TRUTH_SENTINEL]
    default_b = clean_tag if (clean_tag is not None and clean_tag != st.session_state["v4_proj_a"]) else _PHASE1_TRUTH_SENTINEL
    if st.session_state.get("v4_proj_b") not in b_options:
        st.session_state["v4_proj_b"] = default_b

    if len(tags) > 1:
        p1, p2 = st.columns(2, gap="small")
        sel_tag_a = str(p1.selectbox("Projection A (primary)", options=tags, key="v4_proj_a"))
        sel_tag_b = str(
            p2.selectbox(
                "Projection B (reference for A/B diff)",
                options=[opt for opt in b_options if opt != sel_tag_a] or [_PHASE1_TRUTH_SENTINEL],
                format_func=lambda t: "Phase-1 coarsened clean truth" if t == _PHASE1_TRUTH_SENTINEL else t,
                key="v4_proj_b",
            )
        )
    else:
        sel_tag_a = tags[0]
        sel_tag_b = _PHASE1_TRUTH_SENTINEL

    proj_a = proj_by_tag[sel_tag_a]
    proj_b = proj_by_tag.get(sel_tag_b) if sel_tag_b != _PHASE1_TRUTH_SENTINEL else None
    arts_a = (
        ctx.primary_artifacts
        if (ctx.primary_proj is not None and proj_a.projection_dir == ctx.primary_proj.projection_dir)
        else cached_load_projection_artifacts(
            str(proj_a.projection_dir), projection_artifacts_mtime_sig(proj_a.projection_dir)
        )
    )

    all_df = ctx.manifest_bundle["all_manifest_df"]
    m = all_df[all_df["scenario_id"].astype(str) == str(ctx.selected_scenario_id)]
    split_tuple = (str(m["split"].iloc[0]),) if (not m.empty and "split" in m.columns) else None

    cat_a = (
        ctx.primary_catalog
        if (
            not ctx.primary_catalog.empty
            and ctx.primary_proj is not None
            and proj_a.projection_dir == ctx.primary_proj.projection_dir
        )
        else cached_load_window_catalog(
            str(proj_a.projection_dir),
            projection_shards_mtime_sig(proj_a.projection_dir, splits=split_tuple),
            splits=split_tuple,
        )
    )
    wins_a = get_scenario_windows(proj_a, ctx.selected_scenario_id, cat_a)
    if not wins_a:
        return {"proj_a": proj_a, "wins_a": []}

    win_a_by_t0 = {int(w["t0_s"]): w for w in wins_a}
    t0_options = sorted(win_a_by_t0.keys())
    if st.session_state.get("v4_window_t0") not in t0_options:
        st.session_state["v4_window_t0"] = t0_options[0]

    sel_t0 = int(
        st.selectbox(
            "Forecast origin time",
            options=t0_options,
            format_func=lambda t0: f"t₀ = {t0 / 3600.0:.0f} h · {_format_window_class(win_a_by_t0[t0].get('window_class'))}",
            key="v4_window_t0",
        )
    )
    win_a = win_a_by_t0[sel_t0]
    cadence_s = int(win_a.get("cadence_s") or proj_a.cadence_s or 3600)

    win_b: Optional[Dict[str, Any]] = None
    traj_900s: Optional[Dict[str, Any]] = None
    if proj_b is not None:
        cat_b = cached_load_window_catalog(
            str(proj_b.projection_dir),
            projection_shards_mtime_sig(proj_b.projection_dir, splits=split_tuple),
            splits=split_tuple,
        )
        wins_b = get_scenario_windows(proj_b, ctx.selected_scenario_id, cat_b)
        win_b = next((w for w in wins_b if int(w["t0_s"]) == sel_t0), None)
    if win_b is None:
        try:
            _, traj_900s = get_active_trajectory(ctx)
        except Exception:
            traj_900s = None

    vcfg = ((arts_a.get("prepare_card") or {}).get("config") or {}).get("virtual_scada") or {}
    diff: Optional[Dict[str, Any]] = None
    if win_b is not None or traj_900s is not None:
        diff = compute_ab_scada_diff(
            win_a,
            window_b=win_b,
            traj_900s=traj_900s if win_b is None else None,
            cadence_s=cadence_s,
            sigma_p_bar=float(vcfg.get("sigma_p_bar", 0.03)),
            sigma_m_kg_s=float(vcfg.get("sigma_m_kg_s", 0.25)),
            sigma_T_K=float(vcfg.get("sigma_T_K", 0.08)),
            outlet_deadband_K=float(vcfg.get("outlet_T_deadband_K", 0.43)),
        )

    return {
        "proj_a": proj_a,
        "arts_a": arts_a,
        "wins_a": wins_a,
        "win_a": win_a,
        "proj_b": proj_b,
        "win_b": win_b,
        "traj_900s": traj_900s,
        "cadence_s": cadence_s,
        "diff": diff,
        "label_a": proj_a.projection_tag if proj_b is not None else "Virtual SCADA observation",
        "label_b": proj_b.projection_tag if proj_b is not None else "Clean physics reference",
    }

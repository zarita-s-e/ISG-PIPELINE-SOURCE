"""PipeTwin-450 Model Benchmarks & Diagnostics — Page 2."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st

from eda_studio.cli import parse_app_context
from eda_studio.io_layer import path_mtime_ns
from eda_studio.model_io import (
    BenchmarkInventory,
    CalibrationBenchBundle,
    FinalBenchmarkBundle,
    find_paired_projections,
)
from eda_studio.pages_impl import (
    _dir_sig_for_views,
    clear_studio_caches,
    kpi_metric,
    resolve_studio_path,
)
from eda_studio.pages_impl import (
    view_model_calibration,
    view_model_fdi_compute,
    view_model_scorecards,
    view_model_timeseries,
)
from eda_studio.pages_impl.model_context import (
    ModelBenchContext,
    cached_discover_benchmark_bundles,
    cached_load_calibration_bundle,
    cached_load_master_leaderboard,
    cached_load_master_scorecard,
    cached_load_pool_event_map,
    cached_load_training_history,
    eval_runs_mtime_sig,
    format_arch_label,
)

MB_TAB_LABELS: Tuple[str, ...] = (
    ":material/ssid_chart: Multi-event timeseries & t0 whip",
    ":material/leaderboard: Scorecards & convergence",
    ":material/tune: Calibration & physics ablation",
    ":material/shield: FDI CUSUM & compute",
)


def _sf(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _discover_archs(
    inventory: BenchmarkInventory,
    scorecard: Dict[str, Any],
    leaderboard: pd.DataFrame,
) -> List[str]:
    archs: List[str] = []
    for cand in scorecard.get("architectures_evaluated") or list((scorecard.get("architectures") or {}).keys()):
        if str(cand) not in archs:
            archs.append(str(cand))
    if not leaderboard.empty and "arch" in leaderboard.columns:
        for cand in leaderboard["arch"].dropna().astype(str).tolist():
            if cand not in archs:
                archs.append(cand)
    for tr in inventory.training_runs:
        if tr.arch and tr.arch != "unknown" and tr.arch not in archs:
            archs.append(tr.arch)
    return archs or ["pi_gru", "pi_lstm", "fno_film", "transformer"]


def _best_split_rmse(
    leaderboard: pd.DataFrame,
    scorecard: Dict[str, Any],
    archs: Tuple[str, ...],
    split: str,
) -> Tuple[Optional[str], Optional[float]]:
    best_arch: Optional[str] = None
    best_val: Optional[float] = None
    if not leaderboard.empty and {"arch", "split", "overall_rmse_bar"}.issubset(leaderboard.columns):
        sub = leaderboard[leaderboard["split"].astype(str) == split]
        if archs:
            sub = sub[sub["arch"].astype(str).isin(archs)]
        if "method_id" in sub.columns:
            fwd = sub[sub["method_id"].astype(str) == "forward_oracle"]
            if not fwd.empty:
                sub = fwd
        for _, row in sub.iterrows():
            v = _sf(row.get("overall_rmse_bar"))
            if v is not None and (best_val is None or v < best_val):
                best_val = v
                best_arch = str(row.get("arch"))
    if best_val is None and scorecard:
        for a in archs:
            ov = (((scorecard.get("architectures") or {}).get(a) or {}).get("five_split") or {}).get(split, {}).get("overall") or {}
            v = _sf(ov.get("rmse_bar"))
            if v is not None and (best_val is None or v < best_val):
                best_val = v
                best_arch = a
    return best_arch, best_val


def _render_kpis(mctx: ModelBenchContext) -> None:
    sc = mctx.master_scorecard or {}
    lb = mctx.master_leaderboard
    cal_data = mctx.cal_bundle_data
    archs = mctx.selected_archs

    # 1. Best Test RMSE & % vs Weymouth
    best_t_arch, best_t_rmse = _best_split_rmse(lb, sc, archs, "test")
    wey_test = _sf(((((sc.get("baselines") or {}).get("test") or {}).get("baselines") or {}).get("causal_steady_weymouth") or {}).get("overall", {}).get("rmse_bar"))
    if best_t_rmse is not None and wey_test and wey_test > 0.0:
        pct_wey = (1.0 - best_t_rmse / wey_test) * 100.0
        t_delta = f"-{pct_wey:.1f}% vs Weymouth ({format_arch_label(best_t_arch or '')})"
    elif best_t_arch:
        t_delta = f"Best: {format_arch_label(best_t_arch)}"
    else:
        t_delta = "Unavailable"

    # 2. Best OOD Corner MHE RMSE
    best_c_arch, best_c_rmse = _best_split_rmse(lb, sc, archs, "ood_v4_0_corner_mhe")
    c_delta = f"Zero-shot: {format_arch_label(best_c_arch)}" if best_c_arch else "Unavailable"

    # 3. Barotropic Drift Fidelity eta_drift(168h)
    ab = sc.get("ablation_v2_1_to_v2_3") or {}
    eta_v22 = _sf((ab.get("v2.2") or {}).get("eta_drift_168h"))
    eta_vals = [
        _sf((((sc.get("architectures") or {}).get(a) or {}).get("diagnostics") or {}).get("eta_drift_168h"))
        for a in archs
    ]
    eta_vals_clean = [v for v in eta_vals if v is not None]
    eta_v23 = max(eta_vals_clean) if eta_vals_clean else _sf((ab.get("v2.3") or {}).get("eta_drift_168h"))
    if eta_v23 is not None and eta_v22 is not None:
        eta_delta = f"{eta_v23 - eta_v22:+.3f} vs v2.2 ({eta_v22:.3f})"
        eta_color = "green" if abs(eta_v23 - 1.0) <= 0.10 else "orange"
    elif eta_v23 is not None:
        eta_delta = "168 h sensitivity ratio (target 1.00)"
        eta_color = "green" if abs(eta_v23 - 1.0) <= 0.10 else "orange"
    else:
        eta_delta, eta_color = "Unavailable", "off"

    # 4. Online Calibration (M6_iukf settled RMSE + warm_p50_ms)
    cal_rmse, cal_ms = None, None
    cal_df = cal_data.get("leaderboard_df")
    if isinstance(cal_df, pd.DataFrame) and not cal_df.empty and "method_id" in cal_df.columns:
        sub_cal = cal_df[cal_df["method_id"].astype(str) == "M6_iukf"]
        if "split" in sub_cal.columns and (sub_cal["split"].astype(str) == "test_cal_80").any():
            sub_cal = sub_cal[sub_cal["split"].astype(str) == "test_cal_80"]
        if not sub_cal.empty:
            cal_rmse = _sf(sub_cal.iloc[0].get("rmse_settled_bar"))
            cal_ms = _sf(sub_cal.iloc[0].get("warm_p50_ms"))
    if cal_rmse is None and not lb.empty and "method_id" in lb.columns:
        sub_lb = lb[(lb["method_id"].astype(str) == "M6_iukf") & (lb["split"].astype(str) == "test_cal_80")]
        if archs:
            sub_lb = sub_lb[sub_lb["arch"].astype(str).isin(archs)]
        if not sub_lb.empty:
            r_best = sub_lb.sort_values("rmse_settled_bar").iloc[0]
            cal_rmse = _sf(r_best.get("rmse_settled_bar"))
            cal_ms = _sf(r_best.get("warm_p50_ms"))

    # 5. Dual-CUSUM FDI (FAR/30d + Stuck-T / Step-Bias TPRs)
    far_30d, sb_tpr, st_tpr = None, None, None
    win_d5 = (cal_data.get("decision_report") or {}).get("winning_calibrator_d5_cusum") or {}
    if win_d5:
        far_30d = _sf(win_d5.get("far_per_30_days"))
        sb_tpr = _sf((win_d5.get("faults") or {}).get("step_meter_bias", {}).get("tpr"))
        st_tpr = _sf((win_d5.get("faults") or {}).get("stuck_temperature", {}).get("tpr"))
    if far_30d is None and best_t_arch:
        fdi_a = ((sc.get("architectures") or {}).get(best_t_arch) or {}).get("fdi") or {}
        far_30d = _sf(fdi_a.get("far_per_30_days"))
        sb_tpr = _sf((fdi_a.get("faults") or {}).get("step_meter_bias", {}).get("tpr"))
        st_tpr = _sf((fdi_a.get("faults") or {}).get("stuck_temperature", {}).get("tpr"))

    with st.grid(5, min_column_width=190, gap="small"):
        kpi_metric(
            "Best Test RMSE",
            f"{best_t_rmse:.4f} bar" if best_t_rmse is not None else "—",
            delta=t_delta,
            delta_color="green" if best_t_rmse is not None else "off",
            icon=":material/speed:",
            help_text="Lowest test-split boundary pressure RMSE across selected neural surrogate architectures.",
        )
        kpi_metric(
            "Best OOD Corner MHE RMSE",
            f"{best_c_rmse:.4f} bar" if best_c_rmse is not None else "—",
            delta=c_delta,
            delta_color="green" if best_c_rmse is not None else "off",
            icon=":material/explore:",
            help_text="Lowest zero-shot pressure RMSE on the extreme OOD Corner MHE parameter pack.",
        )
        kpi_metric(
            "Barotropic drift fidelity",
            f"{eta_v23:.3f}" if eta_v23 is not None else "—",
            delta=eta_delta,
            delta_color=eta_color,
            icon=":material/straighten:",
            help_text="168-hour barotropic drift sensitivity ratio η_drift compared against v2.2 baseline.",
        )
        kpi_metric(
            "Online calibration (M6_iukf)",
            f"{cal_rmse:.4f} bar" if cal_rmse is not None else "—",
            delta=f"{cal_ms:.1f} ms warm p50" if cal_ms is not None else "Unavailable",
            delta_color="green" if cal_rmse is not None else "off",
            icon=":material/tune:",
            help_text="Iterated Huber UKF settled-phase RMSE and warm calibration p50 runtime on Test Cal-80.",
        )
        kpi_metric(
            "Dual-CUSUM FDI",
            f"{far_30d:.2f} /30d" if far_30d is not None else "—",
            delta=(
                f"Stuck-T {st_tpr * 100:.1f}% · Bias {sb_tpr * 100:.1f}%"
                if (st_tpr is not None and sb_tpr is not None)
                else "Unavailable"
            ),
            delta_color="green" if (far_30d is not None and far_30d < 1.0) else "off",
            icon=":material/shield:",
            help_text="Clean 30-day false-alarm rate and Stuck-Temperature / Step-Bias true-positive rates.",
        )


raw_ctx = st.session_state.get("_studio_cli_context") or parse_app_context()
pool_dir = resolve_studio_path(raw_ctx["physics_pool_dir"] or "data/physics_pool")
proj_dir = resolve_studio_path(raw_ctx["projections_dir"] or "data/projections")
default_view = st.session_state.get("ctrl_view_id") or raw_ctx.get("default_view")

st.title("PipeTwin-450 model benchmarks & diagnostics", anchor=False)

eval_sig = eval_runs_mtime_sig(proj_dir)
inventory = cached_discover_benchmark_bundles(str(proj_dir), eval_sig)

if not inventory.final_bundles and not inventory.training_runs and not inventory.calibration_bundles:
    st.info(
        f"No benchmark evaluation bundles, training histories, or calibration runs were found under `{proj_dir / 'eval_runs'}`.\n\n"
        "Pull Kaggle evaluation artifacts (`scripts/pull_kaggle_results.sh`) or run the local benchmark suite "
        "(`scripts/run_final_benchmark_suite.py`) and refresh caches.",
        title="No model benchmark artifacts found",
        icon=":material/info:",
    )
    st.button("Refresh caches", icon=":material/refresh:", key="mb_refresh_cache", on_click=clear_studio_caches)
else:
    final_ids = [b.bundle_id for b in inventory.final_bundles] or ["(None)"]
    cal_ids = [b.bundle_id for b in inventory.calibration_bundles] or ["(None)"]
    if st.session_state.get("mb_final_bundle") not in final_ids:
        st.session_state["mb_final_bundle"] = final_ids[0]
    if st.session_state.get("mb_cal_bundle") not in cal_ids:
        st.session_state["mb_cal_bundle"] = cal_ids[0]

    # Peek selected bundles for architecture discovery
    pre_final: Optional[FinalBenchmarkBundle] = next(
        (b for b in inventory.final_bundles if b.bundle_id == st.session_state["mb_final_bundle"]), None
    )
    pre_sc = cached_load_master_scorecard(str(pre_final.scorecard_path), path_mtime_ns(pre_final.scorecard_path)) if (pre_final and pre_final.scorecard_path) else {}
    pre_lb = cached_load_master_leaderboard(str(pre_final.leaderboard_path), path_mtime_ns(pre_final.leaderboard_path)) if (pre_final and pre_final.leaderboard_path) else pd.DataFrame()
    arch_opts = _discover_archs(inventory, pre_sc, pre_lb)
    cur_archs = st.session_state.get("mb_arch_pills")
    if cur_archs is None:
        st.session_state["mb_arch_pills"] = arch_opts
    else:
        valid_a = [a for a in cur_archs if a in arch_opts]
        if valid_a != list(cur_archs) or not valid_a:
            st.session_state["mb_arch_pills"] = valid_a or arch_opts

    paired = find_paired_projections(proj_dir)
    view_for_meta = str(default_view) if (default_view and (pool_dir / "views" / f"{default_view}.json").is_file()) else None
    extra_meta_p = proj_dir / "eval_runs" / "scenario_meta_prod8k.parquet"
    meta_sig = _dir_sig_for_views(pool_dir) + (
        ((str(extra_meta_p), path_mtime_ns(extra_meta_p)),) if extra_meta_p.is_file() else ()
    )
    scenario_meta = cached_load_pool_event_map(
        str(pool_dir),
        view_for_meta,
        meta_sig,
        extra_meta_str=str(extra_meta_p) if extra_meta_p.is_file() else None,
    )

    with st.container(border=True):
        c_fb, c_cb, c_arch, c_pop, c_ref = st.columns([1.8, 1.5, 2.0, 0.9, 0.35], gap="small", vertical_alignment="bottom")
        sel_fb_id = str(c_fb.selectbox("Final benchmark bundle", final_ids, disabled=not inventory.final_bundles, key="mb_final_bundle"))
        sel_cb_id = str(c_cb.selectbox("Calibration arena bundle", cal_ids, disabled=not inventory.calibration_bundles, key="mb_cal_bundle"))
        sel_archs = tuple(c_arch.pills("Architectures", arch_opts, selection_mode="multi", format_func=format_arch_label, key="mb_arch_pills") or arch_opts)
        with c_pop.popover("Paths & status", icon=":material/tune:", width="stretch"):
            st.markdown(f"**Eval runs root:** `{inventory.eval_runs_root}`")
            st.markdown(f"**Paired `modal_scada`:** `{paired['scada'].name if paired['scada'] else 'Not found'}`")
            st.markdown(f"**Paired `modal_clean`:** `{paired['clean'].name if paired['clean'] else 'Not found'}`")
            st.markdown(f"**Scenario metadata rows:** `{len(scenario_meta):,}`")
            st.markdown(
                f"**Discovered runs:** {len(inventory.final_bundles)} final · "
                f"{len(inventory.training_runs)} training · {len(inventory.calibration_bundles)} calibration"
            )
        c_ref.button("", icon=":material/refresh:", help="Refresh cached benchmark bundles and predictions from disk", key="mb_refresh_cache", on_click=clear_studio_caches, width="stretch")

    active_fb = next((b for b in inventory.final_bundles if b.bundle_id == sel_fb_id), None)
    active_cb: Optional[CalibrationBenchBundle] = next((b for b in inventory.calibration_bundles if b.bundle_id == sel_cb_id), None)
    master_sc = cached_load_master_scorecard(str(active_fb.scorecard_path), path_mtime_ns(active_fb.scorecard_path)) if (active_fb and active_fb.scorecard_path) else {}
    master_lb = cached_load_master_leaderboard(str(active_fb.leaderboard_path), path_mtime_ns(active_fb.leaderboard_path)) if (active_fb and active_fb.leaderboard_path) else pd.DataFrame()
    histories = {
        tr.run_id: cached_load_training_history(str(tr.history_path), path_mtime_ns(tr.history_path))
        for tr in inventory.training_runs
    }
    cal_data = cached_load_calibration_bundle(active_cb, eval_sig) if active_cb is not None else {}

    paired_lbl = (
        "Paired SCADA + Clean truth ready"
        if (paired["scada"] and paired["clean"])
        else ("SCADA projection only" if paired["scada"] else "No paired projections")
    )
    st.caption(
        f"Final bundle: {sel_fb_id} · Training runs: {len(inventory.training_runs)} · "
        f"Calibration: {sel_cb_id} · {paired_lbl}"
    )

    mctx = ModelBenchContext(
        physics_pool_dir=pool_dir,
        projections_dir=proj_dir,
        inventory=inventory,
        active_final_bundle=active_fb,
        active_cal_bundle=active_cb,
        scada_proj_dir=paired["scada"],
        clean_proj_dir=paired["clean"],
        selected_archs=sel_archs,
        master_scorecard=master_sc or None,
        master_leaderboard=master_lb,
        training_histories=histories,
        cal_bundle_data=cal_data,
        scenario_meta=scenario_meta,
    )
    _render_kpis(mctx)

    tabs = st.tabs(MB_TAB_LABELS, on_change="rerun", key="mb_tabs")
    if tabs[0].open:
        with tabs[0]:
            view_model_timeseries.render(mctx)
    if tabs[1].open:
        with tabs[1]:
            view_model_scorecards.render(mctx)
    if tabs[2].open:
        with tabs[2]:
            view_model_calibration.render(mctx)
    if tabs[3].open:
        with tabs[3]:
            view_model_fdi_compute.render(mctx)

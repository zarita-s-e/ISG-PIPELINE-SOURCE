"""Model Benchmarks Tab 1: Multi-event timeseries, single-window deep dive & near-t0 whip."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from eda_studio.io_layer import path_mtime_ns
from eda_studio.model_io import select_event_windows
from eda_studio.model_plots import (
    plot_event_family_horizon_matrix,
    plot_multi_event_timeseries,
    plot_single_window_deep_dive,
    plot_t0_whip_rmse_curves,
)
from eda_studio.pages_impl import (
    _dir_sig_for_views,
    card_header,
    format_event_family,
    format_split_label,
    projection_shards_mtime_sig,
    short_scenario_id,
)
from eda_studio.pages_impl.model_context import (
    ModelBenchContext,
    cached_compute_whip_analytics,
    cached_load_prediction_catalog,
    cached_load_predictions_for_windows,
    cached_load_shard_truth_for_windows,
    format_model_name,
)

_SPLIT_ORDER = ("test", "val", "test_cal_80", "ood_v4_0_amplitude", "ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot")
_STRATEGIES = ["sharpest_near_t0", "worst_rmse", "largest_swing", "largest_dp0_noise", "median_rmse"]


def _sanitize_multi(key: str, options: Sequence[str], fallback: Sequence[str]) -> None:
    cur = st.session_state.get(key)
    if cur is None:
        st.session_state[key] = list(fallback)
    else:
        valid = [v for v in cur if v in options]
        if valid != list(cur) or not valid:
            st.session_state[key] = valid or list(fallback)


def _pick_windows(whip_agg: Mapping[str, Any], sp_df: pd.DataFrame, fams: Sequence[str], strategy: str, rank: int) -> List[Tuple[str, str, int]]:
    rank_df = whip_agg.get("window_ranking_df")
    picked = select_event_windows(rank_df, fams, strategy=strategy, rank_index=max(0, rank - 1)) if isinstance(rank_df, pd.DataFrame) and not rank_df.empty else {}
    out: List[Tuple[str, str, int]] = []
    for fam in fams:
        if fam in picked:
            out.append((fam, picked[fam][0], int(picked[fam][1])))
        else:
            sub = sp_df[sp_df["event_family"].astype(str) == fam]
            if not sub.empty:
                r0 = sub.iloc[min(max(0, rank - 1), len(sub) - 1)]
                out.append((fam, str(r0["scenario_id"]), int(r0["t0_s"])))
    return out[:6]


def _build_timeseries_csv(
    windows: Sequence[Tuple[str, str, int]], scada_truth: Mapping[Any, Any], clean_truth: Mapping[Any, Any],
    preds: Mapping[str, Mapping[Any, Any]], models: Sequence[str],
) -> bytes:
    rows: List[Dict[str, Any]] = []
    for fam, sid, t0_s in windows:
        ref = clean_truth.get((sid, t0_s)) or scada_truth.get((sid, t0_s)) or {}
        p_true = np.asarray(ref["P_ends_fut"], dtype=np.float64) if ref.get("P_ends_fut") is not None else None
        for m in models:
            rec = (preds.get(m) or {}).get((sid, t0_s))
            if not rec or rec.get("P_ends_pred") is None:
                continue
            p_pred = np.asarray(rec["P_ends_pred"], dtype=np.float64)
            for tau in range(1, p_pred.shape[0] + 1):
                t_in = float(p_true[tau - 1, 0]) if (p_true is not None and tau <= p_true.shape[0]) else np.nan
                t_out = float(p_true[tau - 1, 1]) if (p_true is not None and tau <= p_true.shape[0]) else np.nan
                rows.append({"event_family": fam, "scenario_id": sid, "t0_h": t0_s // 3600, "model": m, "tau_h": tau, "p_in_pred_bar": float(p_pred[tau - 1, 0]), "p_out_pred_bar": float(p_pred[tau - 1, 1]), "p_in_true_bar": t_in, "p_out_true_bar": t_out})
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def render(mctx: ModelBenchContext) -> None:
    """Render Tab 1: Multi-event timeseries, single-window deep dive, and near-t0 whip."""
    bundle = mctx.active_final_bundle
    if bundle is None or bundle.predictions_path is None or not bundle.predictions_path.is_file():
        st.info("No `master_predictions.parquet` found in the selected final benchmark bundle.")
        return
    pred_path = bundle.predictions_path
    pred_mtime = path_mtime_ns(pred_path)
    cat_df = cached_load_prediction_catalog(str(pred_path), pred_mtime, _dir_sig_for_views(mctx.physics_pool_dir), _scenario_meta=mctx.scenario_meta)
    if cat_df.empty:
        st.info("Prediction catalog is empty.")
        return

    raw_splits = cat_df["split"].astype(str).unique().tolist()
    split_opts = [s for s in _SPLIT_ORDER if s in raw_splits] + sorted(s for s in raw_splits if s not in _SPLIT_ORDER)
    if st.session_state.get("mb_ts_split") not in split_opts:
        st.session_state["mb_ts_split"] = "test" if "test" in split_opts else split_opts[0]

    with st.container(border=True):
        card_header("Multi-event Inlet & Outlet pressure predictions", "Compare predicted trajectories against Clean Truth and Virtual SCADA history across event families.")
        c_sp, c_mod, c_ev = st.columns([1.0, 2.2, 2.3], gap="small", vertical_alignment="bottom")
        sel_split = str(c_sp.selectbox("Evaluation split", split_opts, format_func=format_split_label, key="mb_ts_split"))
        sp_df = cat_df[cat_df["split"].astype(str) == sel_split]
        avail_models = sorted(sp_df["model_name"].astype(str).unique().tolist())
        def_models = [m for m in avail_models if any(m == a or m.startswith(f"{a}_m6") for a in mctx.selected_archs)] or avail_models[:4]
        _sanitize_multi("mb_ts_models", avail_models, def_models)
        sel_models = list(c_mod.pills("Models", avail_models, selection_mode="multi", format_func=format_model_name, key="mb_ts_models") or def_models)
        avail_fams = sorted(sp_df["event_family"].astype(str).unique().tolist())
        _sanitize_multi("mb_ts_events", avail_fams, avail_fams)
        sel_fams = list(c_ev.pills("Event families", avail_fams, selection_mode="multi", format_func=format_event_family, key="mb_ts_events") or avail_fams)

        c_st, c_vm, c_rg, c_rk, c_opt = st.columns([1.15, 1.45, 1.2, 0.75, 0.95], gap="small", vertical_alignment="bottom")
        stations = str(c_st.segmented_control("Stations", ["both", "inlet", "outlet"], default="both", required=True, format_func=lambda k: {"both": "Both", "inlet": "Inlet", "outlet": "Outlet"}[k], key="mb_ts_stations") or "both")
        view_mode = str(c_vm.segmented_control("Display mode", ["full_and_zoom", "single_horizon", "residuals"], default="full_and_zoom", required=True, format_func=lambda k: {"full_and_zoom": "Full & zoom", "single_horizon": "Single horizon", "residuals": "Residuals"}[k], key="mb_ts_view_mode") or "full_and_zoom")
        strategy = str(c_rg.selectbox("Window ranking", _STRATEGIES, format_func=lambda s: s.replace("_", " ").capitalize(), key="mb_ts_strategy"))
        rank = int(c_rk.number_input("Rank #", min_value=1, max_value=20, value=1, step=1, key="mb_ts_rank"))
        with c_opt.popover("Plot options", icon=":material/tune:", width="stretch"):
            sub_dp0 = st.toggle("Subtract ΔP0 SCADA noise", value=False, key="mb_ts_dep0")
            tau_rng = st.slider("Horizon range (h)", -12, 168, (-12, 168), key="mb_ts_tau_range")
            zoom_rng = st.slider("Near-t0 zoom range (h)", -12, 72, (-6, 24), key="mb_ts_zoom_range")
            show_scada = st.toggle("Show SCADA lookback", value=True, key="mb_ts_scada_hist")
            show_clean = st.toggle("Show clean lookback", value=True, key="mb_ts_clean_hist")
            show_band = st.toggle("Show ±0.030 bar noise band", value=True, key="mb_ts_noise_band")
            show_markers = st.toggle("Show point markers", value=False, key="mb_ts_markers")
            show_ann = st.toggle("Show RMSE badges", value=True, key="mb_ts_ann")

        whip_h = int(st.session_state.get("mb_ts_whip_h", 24))
        scada_str = str(mctx.scada_proj_dir) if mctx.scada_proj_dir else None
        clean_str = str(mctx.clean_proj_dir) if mctx.clean_proj_dir else None
        sig_parts: List[Tuple[str, int]] = [(str(pred_path), pred_mtime)]
        if mctx.scada_proj_dir:
            sig_parts.extend(projection_shards_mtime_sig(mctx.scada_proj_dir, (sel_split,)))
        if mctx.clean_proj_dir:
            sig_parts.extend(projection_shards_mtime_sig(mctx.clean_proj_dir, (sel_split,)))
        whip_agg = cached_compute_whip_analytics(str(pred_path), scada_str, clean_str, tuple(sig_parts), _scenario_meta=mctx.scenario_meta, split=sel_split, models=tuple(sel_models), max_horizon_h=whip_h, event_families=tuple(sel_fams))
        sel_windows = _pick_windows(whip_agg, sp_df, sel_fams, strategy, rank)
        win_keys = tuple((sid, int(t0_s)) for _, sid, t0_s in sel_windows)
        preds_sel = cached_load_predictions_for_windows(str(pred_path), pred_mtime, win_keys, sel_split, tuple(sel_models))
        scada_truth = cached_load_shard_truth_for_windows(scada_str, sel_split, win_keys, projection_shards_mtime_sig(mctx.scada_proj_dir, (sel_split,))) if (mctx.scada_proj_dir and win_keys) else {}
        clean_truth = cached_load_shard_truth_for_windows(clean_str, sel_split, win_keys, projection_shards_mtime_sig(mctx.clean_proj_dir, (sel_split,))) if (mctx.clean_proj_dir and win_keys) else {}

        fig_multi = plot_multi_event_timeseries(sel_windows, scada_truth, clean_truth or None, preds_sel, models=sel_models, stations=stations, view_mode=view_mode, tau_range=(float(tau_rng[0]), float(tau_rng[1])), zoom_range=(float(zoom_rng[0]), float(zoom_rng[1])), subtract_dp0=sub_dp0, show_scada_hist=show_scada, show_clean_hist=show_clean, show_noise_band=show_band, show_markers=show_markers, show_annotations=show_ann)
        st.plotly_chart(fig_multi, key="mb_ts_multi_chart", width="stretch", theme=None, alt=f"Multi-event {format_split_label(sel_split)} Inlet and Outlet pressure forecasts across {len(sel_windows)} event windows")
        st.download_button("Download plotted timeseries CSV", data=_build_timeseries_csv(sel_windows, scada_truth, clean_truth, preds_sel, sel_models), file_name=f"pipetwin_timeseries_{sel_split}.csv", mime="text/csv", icon=":material/download:", key="mb_ts_csv_dl")

    with st.container(border=True):
        card_header("Single-window synchronized deep dive", "Inspect boundary pressures, residuals, mass flows, and total linepack for an individual window.")
        uniq_df = sp_df[sp_df["event_family"].astype(str).isin(sel_fams)][["scenario_id", "t0_s", "event_family"]].drop_duplicates(["scenario_id", "t0_s"])
        prior_map = {(s, t): f for f, s, t in sel_windows}
        win_opts = [(f, s, t) for f, s, t in sel_windows] + [(str(r.event_family), str(r.scenario_id), int(r.t0_s)) for r in uniq_df.head(200).itertuples(index=False) if (str(r.scenario_id), int(r.t0_s)) not in prior_map]
        opt_keys = [f"{s}::{t}" for _, s, t in win_opts]
        opt_meta = {f"{s}::{t}": (f, s, t) for f, s, t in win_opts}
        if opt_keys:
            if st.session_state.get("mb_ts_single_key") not in opt_keys:
                st.session_state["mb_ts_single_key"] = opt_keys[0]
            c_w, c_fl = st.columns([3.0, 1.0], gap="small", vertical_alignment="bottom")
            picked_k = str(c_w.selectbox("Forecast window", opt_keys, format_func=lambda k: f"{format_event_family(opt_meta[k][0])} · {short_scenario_id(opt_meta[k][1])} (t0={opt_meta[k][2]//3600}h)", key="mb_ts_single_key"))
            show_flows = bool(c_fl.toggle("Show flows & linepack", value=True, key="mb_ts_single_flows"))
            fam1, sid1, t0_1 = opt_meta[picked_k]
            k1 = ((sid1, t0_1),)
            p1 = cached_load_predictions_for_windows(str(pred_path), pred_mtime, k1, sel_split, tuple(sel_models))
            s1 = cached_load_shard_truth_for_windows(scada_str, sel_split, k1, projection_shards_mtime_sig(mctx.scada_proj_dir, (sel_split,))) if mctx.scada_proj_dir else {}
            c1 = cached_load_shard_truth_for_windows(clean_str, sel_split, k1, projection_shards_mtime_sig(mctx.clean_proj_dir, (sel_split,))) if mctx.clean_proj_dir else {}
            m_rec1 = {m: (p1.get(m) or {}).get((sid1, t0_1), {}) for m in sel_models}
            st.plotly_chart(plot_single_window_deep_dive((sid1, t0_1), fam1, s1.get((sid1, t0_1)), c1.get((sid1, t0_1)), m_rec1, models=sel_models, tau_range=(float(tau_rng[0]), float(tau_rng[1])), subtract_dp0=sub_dp0, show_flow_controls=show_flows, show_noise_band=show_band), key="mb_ts_single_chart", width="stretch", theme=None, alt=f"Single-window deep dive for {short_scenario_id(sid1)} showing pressures, residuals, mass flows, and linepack")

    with st.container(border=True):
        card_header("Aggregate near-t0 whip diagnostic & event-family matrix", "Quantify early-horizon RMSE(τ) with and without ΔP0 SCADA noise subtraction.")
        c1, c2, c3, c4, c5 = st.columns([1.3, 1.3, 0.7, 1.1, 1.1], gap="small", vertical_alignment="bottom")
        whip_h_val = int(c1.slider("Max lead horizon (h)", 6, 168, 24, key="mb_ts_whip_h"))
        n_mode = str(c2.segmented_control("Noise view", ["both", "raw", "dep0"], default="both", required=True, format_func=lambda k: {"both": "Both", "raw": "Raw", "dep0": "ΔP0-sub"}[k], key="mb_ts_noise_mode") or "both")
        w_log = bool(c3.toggle("Log RMSE", value=False, key="mb_ts_whip_log"))
        ev_hcol = str(c4.selectbox("Event horizon", ["h1", "h6", "h24", "full", "h1_dep0"], key="mb_ts_ev_hcol"))
        ev_mode = str(c5.segmented_control("Matrix style", ["grouped_bar", "heatmap"], default="grouped_bar", required=True, format_func=lambda k: "Grouped bar" if k == "grouped_bar" else "Heatmap", key="mb_ts_ev_mode") or "grouped_bar")
        st.plotly_chart(plot_t0_whip_rmse_curves(whip_agg, models=sel_models, horizon_h=whip_h_val, noise_mode=n_mode, stations=stations, y_log=w_log), key="mb_ts_whip_chart", width="stretch", theme=None, alt=f"Near-t0 horizon RMSE curves up to {whip_h_val} h comparing raw and ΔP0-subtracted pressure error")
        by_ev = whip_agg.get("by_event_df") if isinstance(whip_agg, Mapping) else pd.DataFrame()
        st.plotly_chart(plot_event_family_horizon_matrix(by_ev, models=sel_models, horizon_col=ev_hcol, station=stations, chart_mode=ev_mode), key="mb_ts_ev_chart", width="stretch", theme=None, alt=f"Per-event-family pressure RMSE matrix at horizon {ev_hcol} across selected models")
        if isinstance(by_ev, pd.DataFrame) and not by_ev.empty:
            st.dataframe(by_ev, width="stretch", hide_index=True, alt="Per-event-family and per-model horizon RMSE breakdown table")

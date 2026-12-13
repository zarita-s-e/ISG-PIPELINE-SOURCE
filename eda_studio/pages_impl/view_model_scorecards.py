"""Model Benchmarks Tab 2: Multi-split scorecards, Stage-B convergence & axial profiles."""

from __future__ import annotations

from typing import List

import pandas as pd
import streamlit as st

from eda_studio.model_plots import (
    plot_five_split_comparison,
    plot_horizon_and_axial_error,
    plot_training_convergence,
)
from eda_studio.pages_impl import card_header, format_split_label
from eda_studio.pages_impl.model_context import ModelBenchContext, format_arch_label

_SPLIT_ORDER = ("val", "test", "ood_v4_0_amplitude", "ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot", "test_cal_80")
_LB_METRICS = ["overall_rmse_bar", "mae_bar", "p95_bar", "p99_bar", "linepack_rmse_t", "linepack_rel_rmse_pct"]
_CONV_METRICS = ["j_hpo", "val_overall_rmse_bar", "val_regimes", "val_linepack_rmse_t", "lr", "loss_components"]


def _ordered_splits(splits: List[str]) -> List[str]:
    return [s for s in _SPLIT_ORDER if s in splits] + sorted(s for s in splits if s not in _SPLIT_ORDER)


def render(mctx: ModelBenchContext) -> None:
    """Render Tab 2: Multi-split leaderboard, training convergence, and horizon/axial profiles."""
    lb_df = mctx.master_leaderboard
    sc = mctx.master_scorecard or {}
    archs = list(mctx.selected_archs)

    with st.container(border=True):
        card_header("Multi-split & regime leaderboard", "Compare surrogate architectures and causal physics baselines across ID, OOD, and regime splits.")
        raw_splits: List[str] = []
        if not lb_df.empty and "split" in lb_df.columns:
            raw_splits = lb_df["split"].astype(str).unique().tolist()
        elif sc.get("architectures"):
            raw_splits = list((next(iter(sc["architectures"].values()), {}).get("five_split") or {}).keys())
        avail_splits = _ordered_splits(raw_splits) or ["test"]
        default_splits = [s for s in avail_splits if s != "test_cal_80"] or avail_splits

        c1, c2, c3, c4, c5 = st.columns([1.3, 1.5, 1.8, 0.85, 0.7], gap="small", vertical_alignment="bottom")
        metric = str(c1.selectbox("Leaderboard metric", _LB_METRICS, key="mb_sc_metric"))
        chart_mode = str(c2.segmented_control("Chart mode", ["grouped_bar", "radar", "regime_breakdown"], default="grouped_bar", required=True, format_func=lambda k: {"grouped_bar": "Grouped bar", "radar": "Skill radar", "regime_breakdown": "Regime"}[k], key="mb_sc_mode") or "grouped_bar")
        sel_splits = list(c3.multiselect("Evaluation splits", avail_splits, default=default_splits, format_func=format_split_label, key="mb_sc_splits") or default_splits)
        inc_base = bool(c4.toggle("Causal baselines", value=True, key="mb_sc_baselines"))
        y_log = bool(c5.toggle("Log y-axis", value=False, key="mb_sc_ylog"))

        st.plotly_chart(
            plot_five_split_comparison(lb_df, sc, archs=archs, splits=sel_splits, metric=metric, chart_mode=chart_mode, include_baselines=inc_base, y_log=y_log),
            key="mb_sc_five_split_chart", width="stretch", theme=None,
            alt=f"Multi-split surrogate and baseline comparison for {metric} across {len(sel_splits)} splits",
        )
        if not lb_df.empty:
            disp_df = lb_df.copy()
            if "arch" in disp_df.columns and archs:
                disp_df = disp_df[disp_df["arch"].astype(str).isin(archs)]
            if "split" in disp_df.columns and sel_splits:
                disp_df = disp_df[disp_df["split"].astype(str).isin(sel_splits)]
            keep_cols = [c for c in ("arch_label", "split", "method_id", "overall_rmse_bar", "mae_bar", "p95_bar", "linepack_rmse_t", "eta_drift_168h", "warm_p50_ms") if c in disp_df.columns]
            st.dataframe(disp_df[keep_cols] if keep_cols else disp_df, width="stretch", hide_index=True, alt="Filtered multi-split benchmark leaderboard metrics by architecture, split, and calibration method")
            st.download_button("Download filtered leaderboard CSV", data=disp_df.to_csv(index=False).encode("utf-8"), file_name="pipetwin_leaderboard_filtered.csv", mime="text/csv", icon=":material/download:", key="mb_sc_lb_dl")

    with st.container(border=True):
        card_header("Stage-B training convergence", "Track composite objective J_HPO, validation regime RMSEs, learning rate, and physics loss shares.")
        runs = mctx.inventory.training_runs
        all_run_ids = [r.run_id for r in runs]
        if not all_run_ids or not mctx.training_histories:
            st.info("No Stage-B `metrics_history.json` training runs were discovered under `eval_runs/`.")
        else:
            run_labels = {r.run_id: f"{r.arch_label} · {r.run_id}" for r in runs}
            def_runs = [r.run_id for r in runs if r.arch in archs] or all_run_ids
            max_ep = max((int(h["epochs_df"]["epoch"].max()) for h in mctx.training_histories.values() if isinstance(h.get("epochs_df"), pd.DataFrame) and not h["epochs_df"].empty), default=80)
            r1, r2, r3, r4, r5 = st.columns([2.0, 1.3, 1.1, 1.2, 0.7], gap="small", vertical_alignment="bottom")
            sel_runs = list(r1.multiselect("Training runs", all_run_ids, default=def_runs, format_func=lambda k: run_labels.get(k, k), key="mb_sc_runs") or def_runs)
            conv_metric = str(r2.selectbox("Convergence metric", _CONV_METRICS, key="mb_sc_conv_metric"))
            x_axis = str(r3.segmented_control("X-axis", ["epoch", "cum_wall_min"], default="epoch", required=True, format_func=lambda k: "Epoch" if k == "epoch" else "Wall min", key="mb_sc_conv_x") or "epoch")
            ep_rng = r4.slider("Epoch range", 1, max(2, max_ep), (1, max(2, max_ep)), key="mb_sc_ep_rng")
            conv_log = bool(r5.toggle("Log y-axis", value=False, key="mb_sc_conv_log"))
            st.plotly_chart(
                plot_training_convergence(mctx.training_histories, run_ids=sel_runs, metric=conv_metric, x_axis=x_axis, epoch_range=(int(ep_rng[0]), int(ep_rng[1])), y_log=conv_log),
                key="mb_sc_conv_chart", width="stretch", theme=None,
                alt=f"Stage-B training convergence curves for {conv_metric} across {len(sel_runs)} selected runs",
            )

    with st.container(border=True):
        card_header("Horizon & axial spatial error profiles", "Inspect forecast error growth across lead time τ and axial error along the 40 pipeline nodes.")
        hr_splits = [s for a in archs for s in (((sc.get("architectures") or {}).get(a) or {}).get("horizon_rmse", {}).get("by_split") or {}).keys()]
        hr_opts = _ordered_splits(list(dict.fromkeys(hr_splits))) or ["test"]
        h1, h2, h3, h4 = st.columns([1.4, 1.4, 0.8, 1.1], gap="small", vertical_alignment="bottom")
        hr_split = str(h1.selectbox("Profile split", hr_opts, format_func=format_split_label, key="mb_sc_hr_split"))
        tau_max = int(h2.slider("Max horizon τ (h)", 24, 168, 168, key="mb_sc_tau_max"))
        hr_log = bool(h3.toggle("Log y-axis", value=False, key="mb_sc_hr_log"))
        show_axial = bool(h4.toggle("Show axial spatial profile", value=True, key="mb_sc_show_axial"))
        arch_txt = ", ".join(format_arch_label(a) for a in archs)
        st.plotly_chart(
            plot_horizon_and_axial_error(sc, archs=archs, split=hr_split, tau_max=tau_max, y_log=hr_log, show_axial=show_axial),
            key="mb_sc_horizon_chart", width="stretch", theme=None,
            alt=f"Forecast horizon RMSE up to {tau_max} h and axial 40-node pressure error profile for {arch_txt}",
        )

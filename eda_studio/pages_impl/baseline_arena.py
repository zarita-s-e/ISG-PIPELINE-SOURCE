"""Causal Baseline Arena & Colab GPU `predictions_eval.parquet` Overlay (SPEC-OPS-8K-V1.0 §4.3).

Discovers evaluation prediction tables under ``<projections_dir>/eval_runs/`` (nested
``<run_id>/predictions_eval.parquet`` and flat ``*.parquet`` / ``*.npz``), computes
split x window_class RMSE/MAE/p95 scorecards against ground-truth Phase-2 shards, and
overlays Colab-trained surrogates directly against ``persistence``,
``causal_steady_weymouth``, and ``damped_linear_extrap``.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from eda_studio.diagnostics import (
    BASELINE_NAMES,
    WINDOW_CLASSES,
    evaluate_window_baselines_live,
    merge_baseline_and_surrogate_scorecards,
    parse_baseline_scorecard,
)
from eda_studio.io_layer import EvalRunSummary, ProjectionSummary, path_mtime_ns
from eda_studio.pages_impl import (
    StudioContext,
    _dir_sig_for_eval_runs,
    cached_discover_eval_runs,
    cached_evaluate_eval_scorecard,
    cached_load_eval_predictions,
    format_split_label,
    kpi_metric,
    projection_shards_mtime_sig,
    resolve_studio_path,
)
from eda_studio.plots import (
    human_label,
    plot_baseline_scorecard,
    plot_window_baseline_overlay,
)

_METRIC_LABELS: Dict[str, str] = {
    "rmse_bar": "RMSE (bar)",
    "mae_bar": "MAE (bar)",
    "p95_bar": "95th-pct |error| (bar)",
    "p_in_rmse_bar": "Inlet RMSE (bar)",
    "p_out_rmse_bar": "Outlet RMSE (bar)",
}

_WCLASS_LABELS: Dict[str, str] = {
    "overall": "All regimes (overall)",
    "steady_state": "Steady state",
    "mild_transient": "Mild transient",
    "heavy_transient": "Heavy transient",
}

_STATION_LABELS: Dict[str, str] = {
    "both": "Inlet & outlet",
    "inlet": "Inlet Station",
    "outlet": "Outlet Station",
}


def _collect_active_eval_paths(
    eval_runs: List[EvalRunSummary],
) -> Tuple[List[Path], Optional[Path]]:
    """Render eval_runs multi-selector, optional path input & uploader; return chosen files."""
    chosen_paths: List[Path] = []
    temp_uploaded_path: Optional[Path] = None

    if eval_runs:
        run_by_rel = {r.rel_path: r for r in eval_runs}
        rel_opts = list(run_by_rel.keys())
        cur_sel = st.session_state.get("v5_eval_runs_select")
        if not isinstance(cur_sel, list) or not set(cur_sel).issubset(set(rel_opts)):
            st.session_state["v5_eval_runs_select"] = rel_opts
        selected_rels = st.multiselect(
            "Discovered Colab evaluation runs (eval_runs/)",
            options=rel_opts,
            format_func=lambda rel: (
                f"{run_by_rel[rel].run_id} · {', '.join(run_by_rel[rel].model_names)} "
                f"({run_by_rel[rel].n_rows:,} windows)"
            ),
            key="v5_eval_runs_select",
        )
        chosen_paths.extend(run_by_rel[rel].file_path for rel in selected_rels)
    else:
        st.caption(
            "No prediction files found under eval_runs/ yet. Place Colab runs/<run_id>/predictions_eval.parquet "
            "into <projections_dir>/eval_runs/ or specify a local file below to overlay neural surrogates."
        )

    c_path, c_up = st.columns([1.4, 1.0], gap="small", vertical_alignment="bottom")
    extra_raw = c_path.text_input(
        "Additional predictions_eval.parquet / .npz path (optional)",
        placeholder="e.g. data/projections_prod/eval_runs/gru_run01/predictions_eval.parquet",
        key="v5_custom_eval_path",
    ).strip()
    if extra_raw:
        cand = resolve_studio_path(extra_raw)
        if cand.is_file():
            if cand not in chosen_paths:
                chosen_paths.append(cand)
        else:
            st.warning(f"Prediction file not found: {cand}")

    uploaded = c_up.file_uploader(
        "Upload predictions_eval.parquet or .npz (optional)",
        type=["parquet", "npz"],
        key="v5_eval_uploader",
    )
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix or ".parquet"
        tmp_dir = Path(tempfile.gettempdir()) / "pipepool_studio_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        temp_uploaded_path = tmp_dir / f"uploaded_{Path(uploaded.name).stem}{suffix}"
        raw_bytes = uploaded.getvalue()
        if not temp_uploaded_path.is_file() or temp_uploaded_path.read_bytes() != raw_bytes:
            temp_uploaded_path.write_bytes(raw_bytes)
        chosen_paths.append(temp_uploaded_path)

    return chosen_paths, temp_uploaded_path


def render_baseline_arena_expander(
    ctx: StudioContext,
    active_proj: ProjectionSummary,
    active_arts: Dict[str, Any],
    active_window: Dict[str, Any],
) -> None:
    """Render Tab 5 Causal Baseline Arena & Colab GPU predictions overlay inside a dynamic expander."""
    eval_runs = cached_discover_eval_runs(
        str(ctx.projections_dir), _dir_sig_for_eval_runs(ctx.projections_dir)
    )
    has_eval = len(eval_runs) > 0
    badge_suffix = f" ({len(eval_runs)} Colab run{'s' if len(eval_runs) != 1 else ''} found)" if has_eval else ""
    exp = st.expander(
        f"Causal baseline arena & Colab GPU predictions{badge_suffix}",
        icon=":material/leaderboard:",
        expanded=has_eval,
        on_change="rerun",
        key="v4_baseline_arena_expander",
    )
    if not exp.open:
        return

    with exp:
        chosen_paths, _ = _collect_active_eval_paths(eval_runs)

        # 1. Load Gate C.4 causal baseline scorecard from qa_report.json
        qa_report = active_arts.get("qa_report") or ctx.primary_artifacts.get("qa_report")
        baseline_df = parse_baseline_scorecard(qa_report) if qa_report else pd.DataFrame()

        # 2. Load & score selected Colab predictions_eval.parquet files
        eval_bundle: Optional[Dict[str, Any]] = None
        surrogate_df = pd.DataFrame()
        mhe_summary_df = pd.DataFrame()
        if chosen_paths:
            paths_tuple = tuple(str(p.resolve()) for p in chosen_paths)
            mtimes_tuple = tuple(path_mtime_ns(p) for p in chosen_paths)
            try:
                eval_bundle = cached_load_eval_predictions(paths_tuple, mtimes_tuple)
                sc_res = cached_evaluate_eval_scorecard(
                    paths_tuple,
                    mtimes_tuple,
                    str(active_proj.projection_dir),
                    projection_shards_mtime_sig(active_proj.projection_dir),
                )
                surrogate_df = sc_res["scorecard_df"]
                mhe_summary_df = sc_res["mhe_summary_df"]
                st.caption(
                    f"Loaded {eval_bundle['n_rows']:,} prediction rows across "
                    f"{len(eval_bundle['model_names'])} model(s) "
                    f"({sc_res['matched_rows']:,} matched to {active_proj.projection_tag} shards)."
                )
            except Exception as exc:
                st.error(f"Could not load Colab prediction file(s): {exc}")

        merged_df = merge_baseline_and_surrogate_scorecards(baseline_df, surrogate_df)

        # 3. Cross-split x window_class scorecard comparison (all 5 held-out splits)
        if not merged_df.empty:
            avail_models = list(dict.fromkeys(merged_df["baseline"].astype(str).tolist()))
            avail_splits = list(dict.fromkeys(merged_df["split"].astype(str).tolist()))
            avail_wcls = [
                w for w in ("overall", *WINDOW_CLASSES) if w in set(merged_df["window_class"].astype(str))
            ] or ["overall"]

            c1, c2, c3 = st.columns([1.0, 1.1, 1.8], gap="small", vertical_alignment="bottom")
            sel_metric = str(
                c1.selectbox(
                    "Scorecard metric",
                    options=list(_METRIC_LABELS.keys()),
                    format_func=_METRIC_LABELS.__getitem__,
                    key="v5_metric",
                )
            )
            sel_wcls = str(
                c2.selectbox(
                    "Window regime",
                    options=avail_wcls,
                    format_func=lambda w: _WCLASS_LABELS.get(w, human_label(w)),
                    key="v5_window_class",
                )
            )
            sel_models = c3.multiselect(
                "Models to compare",
                options=avail_models,
                default=avail_models,
                format_func=lambda m: human_label(m) if m in BASELINE_NAMES else m,
                key="v5_models",
            )
            if not sel_models:
                sel_models = avail_models

            plot_df = merged_df[merged_df["baseline"].astype(str).isin(sel_models)].copy()
            st.plotly_chart(
                plot_baseline_scorecard(
                    plot_df,
                    metric=sel_metric,
                    window_class=sel_wcls,
                    splits=avail_splits,
                ),
                key="v5_scorecard_chart",
                width="stretch",
                theme=None,
                alt=(
                    f"Comparison of {_METRIC_LABELS[sel_metric]} across evaluation splits for "
                    f"causal baselines and Colab neural surrogates in {_WCLASS_LABELS.get(sel_wcls, sel_wcls)}"
                ),
            )

            disp_sc = plot_df[plot_df["window_class"].astype(str) == sel_wcls].copy()
            if not disp_sc.empty:
                tbl_df = pd.DataFrame(
                    {
                        "Split": [format_split_label(s) for s in disp_sc["split"]],
                        "Model": [human_label(m) if m in BASELINE_NAMES else str(m) for m in disp_sc["baseline"]],
                        "Type": [
                            "Causal baseline" if str(t) == "causal_baseline" else "Colab surrogate"
                            for t in disp_sc["model_type"]
                        ],
                        "Windows": disp_sc["n_windows"].astype(int),
                        "RMSE (bar)": disp_sc["rmse_bar"].astype(float),
                        "MAE (bar)": disp_sc["mae_bar"].astype(float),
                        "p95 |err| (bar)": disp_sc["p95_bar"].astype(float),
                        "Inlet RMSE (bar)": disp_sc["p_in_rmse_bar"].astype(float),
                        "Outlet RMSE (bar)": disp_sc["p_out_rmse_bar"].astype(float),
                        "Linepack RMSE (t)": disp_sc["linepack_rmse_t"].astype(float),
                    }
                )
                st.dataframe(
                    tbl_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "RMSE (bar)": st.column_config.NumberColumn("RMSE (bar)", format="%.3f"),
                        "MAE (bar)": st.column_config.NumberColumn("MAE (bar)", format="%.3f"),
                        "p95 |err| (bar)": st.column_config.NumberColumn("p95 |err| (bar)", format="%.3f"),
                        "Inlet RMSE (bar)": st.column_config.NumberColumn("Inlet RMSE (bar)", format="%.3f"),
                        "Outlet RMSE (bar)": st.column_config.NumberColumn("Outlet RMSE (bar)", format="%.3f"),
                        "Linepack RMSE (t)": st.column_config.NumberColumn("Linepack RMSE (t)", format="%.1f"),
                    },
                    alt="Split-by-model forecast error scorecard comparing causal baselines and Colab surrogates",
                )

            if not mhe_summary_df.empty:
                st.markdown("**Calibrated MHE parameter recovery (Colab models)**")
                mhe_disp = mhe_summary_df.assign(
                    Split=[format_split_label(s) for s in mhe_summary_df["split"]]
                )[
                    [
                        "Split",
                        "model_name",
                        "n_samples",
                        "alpha_eps_mae",
                        "k_c_mae",
                        "eps_drift_mae_kg_s",
                    ]
                ]
                st.dataframe(
                    mhe_disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "model_name": st.column_config.TextColumn("Model"),
                        "n_samples": st.column_config.NumberColumn("Windows", format="%d"),
                        "alpha_eps_mae": st.column_config.NumberColumn("α_ε MAE", format="%.4f"),
                        "k_c_mae": st.column_config.NumberColumn("k_c MAE", format="%.4f"),
                        "eps_drift_mae_kg_s": st.column_config.NumberColumn("ε_drift MAE (kg/s)", format="%.3f"),
                    },
                    alt="Online moving-horizon estimation parameter recovery MAE across evaluation splits",
                )
        else:
            st.info("No causal baseline scorecard or Colab prediction metrics are available yet.")

        # 4. Live 168 h window trajectory overlay (baselines + matching Colab predictions)
        st.markdown("**Live 168 h forecast overlay on active window**")
        sid = str(active_window.get("scenario_id") or ctx.selected_scenario_id)
        t0_s = int(active_window.get("t0_s", 0))
        extra_preds: Dict[str, Dict[str, Any]] = {}
        if eval_bundle is not None:
            meta_df = eval_bundle["meta_df"]
            p_all = eval_bundle["P_ends_pred"]
            lp_all = eval_bundle["linepack_pred_kg"]
            by_mk = eval_bundle["by_model_key"]
            allowed_set = set(st.session_state.get("v5_models") or eval_bundle["model_names"])
            for m_name in eval_bundle["model_names"]:
                if m_name not in allowed_set:
                    continue
                row_idx = by_mk.get(m_name, {}).get((sid, t0_s))
                if row_idx is None:
                    continue
                pred_entry: Dict[str, Any] = {
                    "model_name": m_name,
                    "P_ends_pred": p_all[row_idx],
                }
                if lp_all is not None and np.any(np.isfinite(lp_all[row_idx])):
                    pred_entry["linepack_pred_kg"] = lp_all[row_idx]
                for h_col in ("alpha_eps_hat", "k_c_hat", "eps_drift_hat"):
                    hv = float(meta_df[h_col].iloc[row_idx])
                    if np.isfinite(hv):
                        pred_entry[h_col] = hv
                extra_preds[m_name] = pred_entry

        station = str(
            st.segmented_control(
                "Overlay station panel",
                options=list(_STATION_LABELS.keys()),
                default="both",
                required=True,
                format_func=_STATION_LABELS.__getitem__,
                key="v5_station",
            )
            or "both"
        )
        cadence_s = float(active_window.get("cadence_s") or active_proj.cadence_s or 3600.0)
        eval_res = evaluate_window_baselines_live(
            active_window,
            cadence_s=cadence_s,
            extra_predictions=extra_preds or None,
        )

        win_metrics = eval_res.get("metrics") or {}
        if win_metrics:
            best_name = min(win_metrics, key=lambda k: float(win_metrics[k].get("rmse_bar", np.inf)))
            with st.grid(min(4, max(2, len(win_metrics))), min_column_width=170, gap="small"):
                for m_name, m_vals in win_metrics.items():
                    disp = human_label(m_name) if m_name in BASELINE_NAMES else m_name
                    lp_t = m_vals.get("linepack_rmse_t")
                    delta_txt = (
                        f"MAE {m_vals['mae_bar']:.3f} bar · LP {lp_t:.1f} t"
                        if (lp_t is not None and np.isfinite(lp_t))
                        else f"MAE {m_vals['mae_bar']:.3f} bar · p95 {m_vals['p95_bar']:.3f} bar"
                    )
                    kpi_metric(
                        disp,
                        f"{m_vals['rmse_bar']:.3f} bar",
                        delta=delta_txt,
                        delta_color="green" if m_name == best_name else "off",
                    )

        st.plotly_chart(
            plot_window_baseline_overlay(eval_res, station=station),
            key="v5_window_overlay",
            width="stretch",
            theme=None,
            alt=(
                f"168-hour pressure forecast overlay comparing ground truth, causal baselines, and "
                f"Colab surrogate models for {sid} at {_STATION_LABELS[station].lower()}"
            ),
        )

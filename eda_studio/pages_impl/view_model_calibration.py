"""Model Benchmarks Tab 3: Physics ablation (v2.1->v2.3) & online calibration Pareto."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from eda_studio.model_plots import (
    plot_ablation_and_drift_fidelity,
    plot_calibration_pareto_and_settling,
)
from eda_studio.pages_impl import card_header, format_split_label
from eda_studio.pages_impl.model_context import ModelBenchContext

_ABLATION_OPTS = [
    "test_overall_rmse_bar",
    "test_steady_rmse_bar",
    "ood_corner_rmse_bar",
    "test_linepack_rmse_t",
    "eta_alpha",
    "eta_drift_168h",
    "kc_calm_leakage",
    "cusum_far_30d",
    "stuck_temp_tpr",
    "warm_p50_ms",
]
_ABLATION_DEFAULTS = ["test_overall_rmse_bar", "ood_corner_rmse_bar", "eta_drift_168h", "cusum_far_30d"]
_SUITES = ["test_cal_80", "ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot"]
_PARETO_METRICS = ["rmse_settled_bar", "deg_settled", "alpha_mae", "kc_mae", "drift_mae"]
_SETTLING_PARAMS = ["alpha_mae", "kc_mae", "drift_mae", "rmse_bar"]


def _wave3_calibration_table(scorecard: Dict[str, Any], suite: str, archs: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    arch_map = scorecard.get("architectures") or {}
    for arch in archs:
        ad = arch_map.get(arch) or {}
        lbl = str(ad.get("arch_label") or arch)
        for rec in ad.get("calibration_arena") or []:
            if str(rec.get("split")) != suite:
                continue
            rows.append({
                "architecture": lbl,
                "method_id": rec.get("method_id"),
                "rmse_settled_bar": rec.get("rmse_settled_bar"),
                "deg_settled": rec.get("deg_settled"),
                "alpha_mae": rec.get("alpha_mae"),
                "kc_mae": rec.get("kc_mae"),
                "drift_mae": rec.get("drift_mae"),
                "warm_p50_ms": rec.get("warm_p50_ms"),
                "convergence_rate_pct": rec.get("convergence_rate_pct"),
            })
    return pd.DataFrame(rows)


def render(mctx: ModelBenchContext) -> None:
    """Render Tab 3: Physics remediation ablation and calibration Pareto/settling arena."""
    sc = mctx.master_scorecard or {}
    archs = list(mctx.selected_archs)

    # Card 1: Physics ablation (v2.1 -> v2.2 -> v2.3) & D-2 barotropic drift fidelity
    with st.container(border=True):
        card_header(
            "Physics remediation ablation (v2.1 -> v2.2 -> v2.3) & D-2 drift fidelity",
            "Track steady-state MSE share, OOD Corner generalization, and 168 h barotropic drift sensitivity η_drift(τ).",
        )
        c1, c2 = st.columns([3.0, 1.2], gap="small", vertical_alignment="bottom")
        ab_sel = list(
            c1.multiselect(
                "Ablation metrics",
                _ABLATION_OPTS,
                default=_ABLATION_DEFAULTS,
                key="mb_cal_ab_metrics",
            )
            or _ABLATION_DEFAULTS
        )
        show_drift = bool(c2.toggle("Show 1..168 h η_drift profile", value=True, key="mb_cal_drift_prof"))
        st.plotly_chart(
            plot_ablation_and_drift_fidelity(
                sc,
                archs=archs,
                ablation_metrics=ab_sel,
                show_drift_profile=show_drift,
            ),
            key="mb_cal_ablation_chart",
            width="stretch",
            theme=None,
            alt="Remediation ablation progression from v2.1 to v2.3 and 168-hour barotropic drift fidelity profile",
        )

    # Card 2: Online calibration Pareto frontier & origin settling (D-4 CRLB)
    with st.container(border=True):
        card_header(
            "Online calibration Pareto frontier & origin settling (D-4 CRLB)",
            "Compare 10 calibration solvers (Wave 1B) and multi-architecture M6_iukf against Cramér-Rao lower bounds.",
        )
        cal_df = mctx.cal_bundle_data.get("leaderboard_df")
        dec_rep = mctx.cal_bundle_data.get("decision_report")

        c1, c2, c3, c4, c5 = st.columns([1.4, 1.3, 1.15, 1.15, 0.85], gap="small", vertical_alignment="bottom")
        source_mode = str(
            c1.segmented_control(
                "Arena source",
                ["wave1b_10methods", "wave3_multi_arch"],
                default="wave1b_10methods",
                required=True,
                format_func=lambda k: "Wave 1B (10 methods)" if k == "wave1b_10methods" else "Wave 3 (Multi-arch)",
                key="mb_cal_source",
            )
            or "wave1b_10methods"
        )
        suite = str(c2.selectbox("Evaluation suite", _SUITES, format_func=format_split_label, key="mb_cal_suite"))
        y_metric = str(c3.selectbox("Pareto Y-metric", _PARETO_METRICS, key="mb_cal_ymetric"))
        settle_param = str(c4.selectbox("Settling parameter", _SETTLING_PARAMS, key="mb_cal_settle_param"))
        x_log = bool(c5.toggle("Log latency axis", value=True, key="mb_cal_xlog"))

        st.plotly_chart(
            plot_calibration_pareto_and_settling(
                cal_df if isinstance(cal_df, pd.DataFrame) else None,
                sc,
                dec_rep if isinstance(dec_rep, dict) else None,
                source_mode=source_mode,
                suite=suite,
                archs=archs,
                y_metric=y_metric,
                settling_param=settle_param,
                x_log=x_log,
            ),
            key="mb_cal_pareto_chart",
            width="stretch",
            theme=None,
            alt=f"Online calibration accuracy versus latency Pareto frontier and origin settling for {settle_param} on {format_split_label(suite)}",
        )

        if source_mode == "wave3_multi_arch":
            tbl_df = _wave3_calibration_table(sc, suite, archs)
        elif isinstance(cal_df, pd.DataFrame) and not cal_df.empty:
            tbl_df = cal_df[cal_df["split"].astype(str) == suite].copy() if "split" in cal_df.columns else cal_df.copy()
            keep = [
                c
                for c in (
                    "method_id",
                    "method_name",
                    "rmse_settled_bar",
                    "deg_settled",
                    "alpha_mae",
                    "kc_mae",
                    "drift_mae",
                    "warm_p50_ms",
                    "convergence_rate_pct",
                )
                if c in tbl_df.columns
            ]
            tbl_df = tbl_df[keep] if keep else tbl_df
        else:
            tbl_df = pd.DataFrame()

        if not tbl_df.empty:
            st.dataframe(
                tbl_df,
                width="stretch",
                hide_index=True,
                alt=f"Calibration solver performance table on {format_split_label(suite)}",
            )

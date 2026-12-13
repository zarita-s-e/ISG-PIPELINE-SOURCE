"""Model Benchmarks Tab 4: Dual-Timescale AR(1)-CUSUM FDI & compute footprint."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from eda_studio.model_plots import plot_fdi_cusum_and_compute
from eda_studio.pages_impl import card_header
from eda_studio.pages_impl.model_context import ModelBenchContext, format_arch_label

_COMPUTE_METRICS = [
    "infer_168h_p50_ms",
    "m6_iukf_warm_p50_ms",
    "checkpoint_mib",
    "peak_vram_mib",
]


def _build_fdi_table(mctx: ModelBenchContext) -> pd.DataFrame:
    sc = mctx.master_scorecard or {}
    arch_map = sc.get("architectures") or {}
    lb = mctx.master_leaderboard
    rows: List[Dict[str, Any]] = []
    for arch in mctx.selected_archs:
        ad = arch_map.get(arch) or {}
        fdi = ad.get("fdi") or {}
        faults = fdi.get("faults") or {}
        sb = faults.get("step_meter_bias") or {}
        sp = faults.get("stuck_pressure") or {}
        st_f = faults.get("stuck_temperature") or {}

        far = fdi.get("far_per_30_days")
        freeze = fdi.get("clean_freeze_rate")
        sb_tpr, sp_tpr, st_tpr = sb.get("tpr"), sp.get("tpr"), st_f.get("tpr")
        if far is None and not lb.empty:
            sub = lb[(lb["arch"].astype(str) == arch) & (lb["split"].astype(str) == "test")]
            if not sub.empty:
                r0 = sub.iloc[0]
                far = r0.get("cusum_far_30d")
                freeze = r0.get("cusum_clean_freeze_pct")
                sb_tpr = sb_tpr if sb_tpr is not None else r0.get("cusum_step_bias_tpr")
                sp_tpr = sp_tpr if sp_tpr is not None else r0.get("cusum_stuck_p_tpr")
                st_tpr = st_tpr if st_tpr is not None else r0.get("cusum_stuck_t_tpr")

        rows.append({
            "architecture": format_arch_label(arch),
            "far_per_30_days": far,
            "clean_freeze_rate": freeze,
            "step_bias_tpr": sb_tpr,
            "step_bias_delay_med_h": sb.get("detection_delay_median_h"),
            "stuck_pressure_tpr": sp_tpr,
            "stuck_pressure_delay_med_h": sp.get("detection_delay_median_h"),
            "stuck_temp_tpr": st_tpr,
            "stuck_temp_delay_med_h": st_f.get("detection_delay_median_h"),
        })
    return pd.DataFrame(rows)


def _build_hparams_table(mctx: ModelBenchContext) -> pd.DataFrame:
    sc = mctx.master_scorecard or {}
    arch_map = sc.get("architectures") or {}
    hist_by_arch = {str(h.get("arch") or ""): h.get("hparams") or {} for h in mctx.training_histories.values()}
    rows: List[Dict[str, Any]] = []
    for arch in mctx.selected_archs:
        ad = arch_map.get(arch) or {}
        hp = dict(ad.get("hparams") or hist_by_arch.get(arch) or {})
        comp = ad.get("compute") or {}
        if not hp and not comp:
            continue
        rows.append({
            "architecture": format_arch_label(arch),
            "hidden_dim": hp.get("hidden_dim"),
            "num_layers": hp.get("num_layers"),
            "learning_rate": hp.get("learning_rate"),
            "batch_size": hp.get("batch_size"),
            "w2_modal": hp.get("w2"),
            "w3_eos": hp.get("w3"),
            "w4_mass": hp.get("w4"),
            "w5_grad": hp.get("w5"),
            "checkpoint_mib": comp.get("checkpoint_mib"),
            "peak_vram_mib": comp.get("peak_vram_mib"),
            "infer_168h_p50_ms": comp.get("infer_168h_p50_ms"),
            "m6_iukf_warm_p50_ms": comp.get("m6_iukf_warm_p50_ms"),
        })
    return pd.DataFrame(rows)


def render(mctx: ModelBenchContext) -> None:
    """Render Tab 4: Dual-CUSUM FDI diagnostics, compute footprint, and hyperparameters."""
    archs = list(mctx.selected_archs)

    with st.container(border=True):
        controls = card_header(
            "Dual-Timescale AR(1)-CUSUM FDI & Compute Footprint",
            "Clean false-alarm rate (/30 d), fault true-positive rates, and GPU inference/calibration latency.",
        )
        comp_metric = str(
            controls.selectbox(
                "Compute metric",
                _COMPUTE_METRICS,
                key="mb_fdi_comp_metric",
                label_visibility="collapsed",
            )
        )
        st.plotly_chart(
            plot_fdi_cusum_and_compute(
                mctx.master_scorecard,
                mctx.master_leaderboard,
                archs=archs,
                compute_metric=comp_metric,
            ),
            key="mb_fdi_chart",
            width="stretch",
            theme=None,
            alt=f"Dual-CUSUM fault detection performance and {comp_metric} compute footprint across architectures",
        )

    with st.container(border=True):
        card_header(
            "Fault detection & Stage-B architecture hyperparameters",
            "Per-fault detection delays alongside Stage-B physics loss weights and model compute specs.",
        )
        fdi_df = _build_fdi_table(mctx)
        if not fdi_df.empty:
            st.dataframe(
                fdi_df,
                width="stretch",
                hide_index=True,
                alt="Dual-CUSUM clean false-alarm rates, fault true-positive rates, and median detection delays by architecture",
            )
        else:
            st.info("No Dual-CUSUM FDI breakdown available for the selected architectures.")

        hp_df = _build_hparams_table(mctx)
        if not hp_df.empty:
            st.dataframe(
                hp_df,
                width="stretch",
                hide_index=True,
                alt="Stage-B architecture hyperparameters, physics loss weights, and inference memory footprint",
            )

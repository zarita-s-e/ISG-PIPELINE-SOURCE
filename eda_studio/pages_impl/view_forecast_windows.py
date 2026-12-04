"""View 4: Compact [-12 h, +168 h] forecast window, A/B projection diff, modal compression & baseline arena."""

from __future__ import annotations

import numpy as np
import streamlit as st

from eda_studio.diagnostics import compute_dst1_progressive_truncation
from eda_studio.pages_impl import StudioContext, card_header, kpi_metric
from eda_studio.pages_impl.baseline_arena import render_baseline_arena_expander
from eda_studio.pages_impl.signoff_panels import select_ab_projections_and_windows
from eda_studio.plots import (
    plot_modal_spectrum_and_truncation,
    plot_window_causal_split,
)


def _fmt_bar(val: float) -> str:
    return f"{val:.4f} bar" if val >= 1e-4 or val == 0.0 else f"{val:.2e} bar"


def render(ctx: StudioContext) -> None:
    """Render View 4: A/B virtual SCADA vs. clean diff, spatial modal truncation & baseline arena."""
    if ctx.primary_proj is None and not ctx.available_projs:
        st.info("No forecast window projection is compiled for this dataset view yet.")
        return

    # 1. Clean physics / Projection B vs. Virtual SCADA Projection A forecast window
    with st.container(border=True):
        card_header(
            "Forecast window: A/B projection diff & virtual SCADA observations",
            "12-hour lookback and 168-hour forecast horizon comparing modal_scada against modal_clean or clean physics.",
        )
        sel = select_ab_projections_and_windows(ctx)
        if sel is None or not sel.get("wins_a"):
            tag = sel["proj_a"].projection_tag if (sel and sel.get("proj_a")) else "active projection"
            st.info(f"Scenario {ctx.selected_scenario_id} has no compiled forecast windows in {tag}.")
            return

        proj_a = sel["proj_a"]
        arts_a = sel["arts_a"]
        win_a = sel["win_a"]
        win_b = sel["win_b"]
        traj_900s = sel["traj_900s"]
        cadence_s = int(sel["cadence_s"])
        diff = sel["diff"]

        if diff is not None:
            ch, db = diff["channel_residuals"], diff["deadband"]
            m_drift = diff.get("manifest_eps_drift_kg_s")
            emp_drift = float(diff["empirical_drift_kg_s"])
            u_bias = diff.get("u_fut_m_in_bias_kg_s")
            with st.grid(4, min_column_width=190, gap="small"):
                kpi_metric(
                    "Inlet flowmeter bias",
                    f"{emp_drift:+.3f} kg/s",
                    delta=f"Prior {m_drift:+.3f} kg/s" if m_drift is not None else "Observed bias",
                )
                kpi_metric(
                    "Sensor noise (P / flow)",
                    f"{ch['P_in']['noise_std']:.3f} bar / {ch['m_in_obs']['noise_std']:.3f} kg/s",
                    delta=f"Target {ch['P_in']['expected_sigma']:.2f} bar / {ch['m_in_obs']['expected_sigma']:.2f} kg/s",
                )
                kpi_metric(
                    "Outlet T deadband (0.43 K)",
                    f"{db['n_zero_steps_a']} flat steps",
                    delta=f"{db['n_plateaus_a']} plateaus (max {db['max_plateau_len_a']} steps)",
                )
                kpi_metric(
                    "Max outlet T offset",
                    f"{db['max_abs_T_out_diff_K']:.2f} K",
                    delta=(
                        f"U_fut Δm_in {u_bias:+.3f} kg/s"
                        if (u_bias is not None and np.isfinite(u_bias))
                        else f"{sel['label_a']} vs. {sel['label_b']}"
                    ),
                )

        st.plotly_chart(
            plot_window_causal_split(
                win_a,
                window_b=win_b,
                traj_900s=traj_900s if win_b is None else None,
                cadence_s=cadence_s,
                diff_summary=diff,
                label_a=str(sel["label_a"]),
                label_b=str(sel["label_b"]),
            ),
            key="v4_causal_split",
            width="stretch",
            theme=None,
            alt="Comparison of virtual SCADA observations and clean reference across the 12-hour lookback and 168-hour forecast horizon",
        )

    # 2. Interactive spatial modal compression preview
    with st.container(border=True):
        card_header(
            "Spatial modal compression preview",
            "Progressive DST-I interior mode reconstruction accuracy along the 40-node pipeline grid.",
        )
        mode_psi = np.asarray(win_a["mode_psi"], dtype=np.float64)
        p_ends_fut = np.asarray(win_a["P_ends_fut"], dtype=np.float64)
        L_F, n_modes = int(mode_psi.shape[0]), int(mode_psi.shape[1])

        s1, s2 = st.columns(2, gap="medium")
        lead_tau = s1.slider("Forecast lead step (hours)", 1, L_F, min(24, L_F), 1, format="+%d h", key="v4_lead_tau")
        m_keep = s2.slider("Retained spatial modes (M)", 1, n_modes, min(8, n_modes), 1, key="v4_m_keep")
        lead_idx, lead_h = lead_tau - 1, lead_tau * (cadence_s / 3600.0)
        psi_basis = (arts_a.get("modal_basis") or {}).get("psi")
        norm = arts_a.get("normalization")

        trunc = compute_dst1_progressive_truncation(
            P_ends_bar=p_ends_fut[lead_idx], mode_coeffs=mode_psi[lead_idx], psi_basis=psi_basis
        )
        idx_m = m_keep - 1
        with st.grid(3, min_column_width=190, gap="small"):
            kpi_metric(
                f"Nodal pressure RMSE (M = {m_keep})",
                _fmt_bar(float(trunc["rmse_bar"][idx_m])),
                delta=f"Full-rank RMSE {_fmt_bar(float(trunc['full_rank_rmse_bar']))}",
            )
            kpi_metric(
                f"Max nodal error (M = {m_keep})",
                _fmt_bar(float(trunc["max_abs_err_bar"][idx_m])),
                delta=f"Forecast lead +{lead_h:.0f} h",
            )
            kpi_metric(
                "Interior modal energy captured",
                f"{trunc['energy_captured_frac'][idx_m] * 100.0:.2f}%",
                delta=f"{m_keep} of {n_modes} DST-I modes",
            )

        st.plotly_chart(
            plot_modal_spectrum_and_truncation(
                p_ends_fut, mode_psi, m_keep=m_keep, normalization=norm, psi_basis=psi_basis, lead_idx=lead_idx, lead_h=lead_h
            ),
            key="v4_modal_trunc",
            width="stretch",
            theme=None,
            alt=f"Spatial pressure reconstruction and modal energy decay retaining {m_keep} of {n_modes} interior modes at +{lead_h:.0f} h",
        )

    # 3. Causal baseline arena & Colab GPU predictions_eval.parquet overlay
    render_baseline_arena_expander(ctx, proj_a, arts_a, win_a)

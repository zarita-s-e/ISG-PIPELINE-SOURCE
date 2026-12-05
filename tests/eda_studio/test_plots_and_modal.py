"""Unit & integration tests for WS-EDA-2 (`eda_studio.diagnostics` and `eda_studio.plots`).

Covers mandatory SPEC-EDA-V1.0 acceptance criteria:
- E-04: `test_dst1_progressive_truncation_curve`
- E-05: `test_ab_projection_deadband_and_drift_diff`
plus every diagnostic engine function and all 15 Plotly figure factories exercised
against the real `pool-v4.1-pilot` Physics Pool and Phase-2 projection on disk.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import time
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import pytest

from data_generation.modal import build_dst1_interior_basis, mode_column_names
from data_generation.observation import VirtualSCADAConfig, derive_rng_obs_from_seed_hex
from data_generation.pool_io import resolve_view, trajectory_table_to_dict
from data_generation.prepare_ml import (
    Phase2ProjectionConfig,
    extract_windows_from_trajectory,
    load_shard_arrays,
)
import eda_studio.diagnostics as diag
import eda_studio.plots as plots


REPO_ROOT = Path(__file__).resolve().parents[2]
PHYSICS_POOL_DIR = REPO_ROOT / "data" / "physics_pool"
PROJECTION_DIR = (
    REPO_ROOT / "data" / "projections" / "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
)
ELEVATION_CSV = REPO_ROOT / "data" / "elevation_profile.csv"
VIEW_ID = "pool-v4.1-pilot"


def _assert_valid_figure(fig: go.Figure, min_traces: int = 1) -> None:
    """Verify a Plotly figure is well-formed, non-empty, and JSON-serializable."""
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= min_traces
    payload = fig.to_json()
    assert isinstance(payload, str) and len(payload) > 50


# ==============================================================================
# Session-scoped real `pool-v4.1-pilot` fixtures (O(1) lazy reads only)
# ==============================================================================


@pytest.fixture(scope="module")
def pilot_view():
    return resolve_view(PHYSICS_POOL_DIR, VIEW_ID)


@pytest.fixture(scope="module")
def pilot_cards() -> Dict[str, Any]:
    qa_report = json.loads((PROJECTION_DIR / "qa_report.json").read_text(encoding="utf-8"))
    normalization = json.loads((PROJECTION_DIR / "normalization.json").read_text(encoding="utf-8"))
    prepare_card = json.loads((PROJECTION_DIR / "prepare_card.json").read_text(encoding="utf-8"))
    dataset_card = json.loads(
        (
            PHYSICS_POOL_DIR / "campaigns" / "cmp_202612_pilot_s128" / "dataset_card.json"
        ).read_text(encoding="utf-8")
    )
    return {
        "qa_report": qa_report,
        "normalization": normalization,
        "prepare_card": prepare_card,
        "dataset_card": dataset_card,
    }


@pytest.fixture(scope="module")
def pilot_elevation_df() -> pd.DataFrame:
    return pd.read_csv(ELEVATION_CSV)


@pytest.fixture(scope="module")
def pilot_single_traj(pilot_view) -> Dict[str, Any]:
    """Read a single 961-knot scenario via O(1) row-group seek (never full shard)."""
    # Prefer a steady-prefix scenario with strong post-prefix excitation
    df = pilot_view.manifest_df
    cand = df[df["is_steady_prefix"].astype(bool)].sort_values(
        "max_abs_dm_post_prefix_kg_s", ascending=False
    )
    row = cand.iloc[0] if not cand.empty else df.iloc[0]
    pf = pq.ParquetFile(row["abs_file_path"])
    rg = pf.read_row_group(int(row["row_group_idx"]))
    assert rg.num_rows == 961
    return {
        "meta": row.to_dict(),
        "table": rg,
        "traj": trajectory_table_to_dict(rg),
    }


@pytest.fixture(scope="module")
def pilot_val_windows() -> Dict[str, np.ndarray]:
    shard = PROJECTION_DIR / "shards" / "val" / "shard_0000.parquet"
    return load_shard_arrays([shard], max_windows=12)


@pytest.fixture(scope="module")
def pilot_ood_func_windows() -> Dict[str, np.ndarray]:
    shard = PROJECTION_DIR / "shards" / "ood_v4_0_functional_zeroshot" / "shard_0000.parquet"
    return load_shard_arrays([shard], max_windows=6)


# ==============================================================================
# Architectural Invariant: Zero Streamlit Imports in diagnostics.py & plots.py
# ==============================================================================


def test_pure_modules_have_zero_streamlit_dependency() -> None:
    for rel in ("eda_studio/diagnostics.py", "eda_studio/plots.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), f"Forbidden streamlit import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("streamlit"), f"Forbidden streamlit import in {rel}"


# ==============================================================================
# Mandatory Acceptance Test E-04: Progressive 1..38 DST-I Truncation Curve
# ==============================================================================


def test_dst1_progressive_truncation_curve(pilot_single_traj, pilot_cards) -> None:
    """SPEC-EDA-V1.0 E-04: Modal error decreases monotonically 1->38 and hits < 1e-12 bar at M=38."""
    psi = diag.get_dst1_basis(40)
    assert psi.shape == (38, 38)
    assert float(np.max(np.abs(psi.T @ psi - np.eye(38)))) < 1e-14

    P_node = pilot_single_traj["traj"]["P_node_bar"]  # (961, 40) float64
    # Test both a dynamic single knot and a multi-knot transient batch
    for sample in (P_node[480], P_node[200:800:10]):
        res = diag.compute_dst1_progressive_truncation(P_nodes_bar=sample, psi_basis=psi)
        m_keep = res["m_keep"]
        rmse = res["rmse_bar"]
        max_err = res["max_abs_err_bar"]

        assert np.array_equal(m_keep, np.arange(1, 39, dtype=np.int32))
        # Monotonic decrease from M_keep = 1 -> 38 (Parseval identity)
        assert res["rmse_monotonic"] is True
        assert np.all(np.diff(rmse) <= 1e-15), f"RMSE not monotonic: max increase {np.max(np.diff(rmse))}"
        assert rmse[0] > rmse[7] > rmse[37]
        # Exact float64 reconstruction (< 1e-12 bar) at M_keep = 38
        assert rmse[-1] < 1e-12, f"Expected RMSE(38) < 1e-12 bar, got {rmse[-1]:.3e}"
        assert max_err[-1] < 1e-12, f"Expected max_err(38) < 1e-12 bar, got {max_err[-1]:.3e}"
        assert res["energy_captured_frac"][-1] == pytest.approx(1.0, abs=1e-12)

    # Interactive slider reconstruction latency check (SLA <= 80 ms)
    t0 = time.perf_counter()
    ends = np.array([P_node[480, 0], P_node[480, -1]], dtype=np.float64)
    coeffs = diag.compute_dst1_progressive_truncation(P_nodes_bar=P_node[480])["mode_coeffs"]
    for m_k in (1, 4, 8, 16, 38):
        rec = diag.reconstruct_truncated_pressure_profile(ends, coeffs, m_k, psi_basis=psi)
        assert rec.shape == (40,)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 80.0

    # Verify Plotly modal spectrum & truncation figure
    fig = plots.plot_modal_spectrum_and_truncation(
        ends,
        coeffs,
        m_keep=8,
        normalization=pilot_cards["normalization"],
        P_nodes_true_bar=P_node[480],
        lead_h=24.0,
    )
    _assert_valid_figure(fig, min_traces=6)


# ==============================================================================
# Mandatory Acceptance Test E-05: A/B Virtual SCADA Drift & Deadband Diff
# ==============================================================================


def test_ab_projection_deadband_and_drift_diff(pilot_view, pilot_val_windows) -> None:
    """SPEC-EDA-V1.0 E-05: A/B SCADA vs Clean recovers drift within 3*sigma_m/sqrt(L_H) & >=1 0.0 K plateau."""
    # Part A: Compiled SCADA vs Clean pair on a real pool-v4.1-pilot trajectory
    row = pilot_view.manifest_df.iloc[0].to_dict()
    pf = pq.ParquetFile(row["abs_file_path"])
    traj_900s = trajectory_table_to_dict(pf.read_row_group(int(row["row_group_idx"])))
    psi = build_dst1_interior_basis(40)

    scada_cfg = Phase2ProjectionConfig(virtual_scada=VirtualSCADAConfig())
    clean_cfg = Phase2ProjectionConfig(
        virtual_scada=VirtualSCADAConfig(
            trajectory_first_order=True,
            apply_inlet_drift=False,
            u_fut_meter_frame=False,
            sigma_p_bar=0.0,
            sigma_m_kg_s=0.0,
            sigma_T_K=0.0,
            enable_outlet_T_deadband=False,
            outlet_T_deadband_K=0.0,
        )
    )
    seed_hex = str(row["seed_hex"])
    win_scada_all = extract_windows_from_trajectory(
        traj_900s, row, psi, scada_cfg, rng_obs=derive_rng_obs_from_seed_hex(seed_hex), stride_h=12.0
    )
    win_clean_all = extract_windows_from_trajectory(
        traj_900s, row, psi, clean_cfg, rng_obs=derive_rng_obs_from_seed_hex(seed_hex), stride_h=12.0
    )

    win_a = {
        "X_hist": win_scada_all["X_hist"][0],
        "P_0_ends": win_scada_all["P_0_ends"][0],
        "U_fut": win_scada_all["U_fut"][0],
        "P_ends_fut": win_scada_all["P_ends_fut"][0],
        "t0_s": int(win_scada_all["t0_s"][0]),
        "eps_drift_kg_s": float(win_scada_all["eps_drift_kg_s"][0]),
        "scenario_id": str(row["scenario_id"]),
    }
    win_b = {
        "X_hist": win_clean_all["X_hist"][0],
        "P_0_ends": win_clean_all["P_0_ends"][0],
        "U_fut": win_clean_all["U_fut"][0],
        "P_ends_fut": win_clean_all["P_ends_fut"][0],
        "t0_s": int(win_clean_all["t0_s"][0]),
    }

    diff_ab = diag.compute_ab_scada_diff(win_a, window_b=win_b)
    L_H = diff_ab["L_H"]
    assert L_H == 13
    expected_bound = 3.0 * 0.25 / np.sqrt(L_H)
    assert diff_ab["drift_3sigma_bound_kg_s"] == pytest.approx(expected_bound, rel=1e-9)
    assert abs(diff_ab["empirical_drift_kg_s"] - diff_ab["manifest_eps_drift_kg_s"]) <= expected_bound
    assert diff_ab["drift_within_3sigma"] is True
    assert diff_ab["u_fut_m_in_bias_kg_s"] == pytest.approx(float(row["lhs_eps_drift_prior_kg_s"]), abs=1e-4)
    assert diff_ab["deadband"]["n_zero_steps_a"] >= 1
    assert diff_ab["deadband"]["n_plateaus_a"] >= 1

    # Part B: Real on-disk SCADA shard window diffed against Phase-1 hourly coarsened truth fallback
    sid_val = str(pilot_val_windows["scenario_id"][0])
    val_row = pilot_view.all_manifest_df[
        pilot_view.all_manifest_df["scenario_id"].astype(str) == sid_val
    ].iloc[0]
    pf_val = pq.ParquetFile(val_row["abs_file_path"])
    traj_val = trajectory_table_to_dict(pf_val.read_row_group(int(val_row["row_group_idx"])))

    win_disk = {
        "X_hist": pilot_val_windows["X_hist"][0],
        "P_0_ends": pilot_val_windows["P_0_ends"][0],
        "U_fut": pilot_val_windows["U_fut"][0],
        "P_ends_fut": pilot_val_windows["P_ends_fut"][0],
        "t0_s": int(pilot_val_windows["t0_s"][0]),
        "eps_drift_kg_s": float(pilot_val_windows["eps_drift_kg_s"][0]),
        "scenario_id": sid_val,
    }
    diff_fallback = diag.compute_ab_scada_diff(win_disk, traj_900s=traj_val)
    assert diff_fallback["reference_source"] == "phase1_coarsened_truth"
    assert diff_fallback["drift_within_3sigma"] is True
    assert diff_fallback["deadband"]["n_zero_steps_a"] >= 1
    assert diff_fallback["deadband"]["n_plateaus_a"] >= 1

    # Verify causal split plot renders cleanly in both modes
    fig_ab = plots.plot_window_causal_split(win_a, window_b=win_b, diff_summary=diff_ab)
    _assert_valid_figure(fig_ab, min_traces=10)
    fig_fb = plots.plot_window_causal_split(win_disk, traj_900s=traj_val)
    _assert_valid_figure(fig_fb, min_traces=10)


# ==============================================================================
# Module 1 Tests: Pool Overview, 7D Omega Hypercube & Split Hygiene
# ==============================================================================


def test_module1_diagnostics_and_plots(pilot_view, pilot_cards) -> None:
    df_all = pilot_view.all_manifest_df
    df_main = pilot_view.manifest_df
    rej_df = pilot_view.rejection_df

    # Train ODD containment
    cont = diag.compute_train_odd_containment(df_main)
    assert set(cont.keys()) == {"alpha_eps", "k_c", "lhs_eps_drift_prior_kg_s"}
    assert all(v["contained"] for v in cont.values())

    # 5x5 quintile acceptance matrix (real empty rejections + synthetic rejection test)
    q_real = diag.compute_quintile_acceptance_matrix(df_main, rej_df)
    assert q_real["rate_matrix"].shape == (5, 5)
    assert q_real["overall_acceptance"] == pytest.approx(1.0)
    assert q_real["passes_cell_floor"] is True

    synth_rej = pd.DataFrame(
        [
            {
                "scenario_id": "synth_rej_0",
                "alpha_eps": 1.55,
                "p_anchor_bar": 49.0,
                "m_ss_kg_s": 134.0,
                "k_c": 0.90,
                "event_family": "step_change",
                "reason_code": "STEADY_CHOKED",
            }
        ]
    )
    q_synth = diag.compute_quintile_acceptance_matrix(df_main, synth_rej)
    assert q_synth["n_rejected"] == 1
    assert q_synth["rejected_matrix"][4, 0] == 1
    assert q_synth["overall_acceptance"] < 1.0

    # Event family acceptance
    fam_df = diag.compute_event_family_acceptance(df_main, synth_rej)
    assert len(fam_df) == 6
    assert fam_df.loc[fam_df["event_family"] == "step_change", "rejected"].iloc[0] == 1

    # Choke boundary curve
    choke_df = diag.compute_choke_boundary_curve(n_points=17)
    assert len(choke_df) == 17 * 3
    high_alpha = choke_df[np.isclose(choke_df["alpha_eps"], 1.60)]
    # At high roughness & low p_anchor=48 bar, hydraulic choke is strictly below 135 kg/s
    assert float(high_alpha.loc[np.isclose(high_alpha["p_anchor_bar"], 48.0), "m_max_feasible_kg_s"].iloc[0]) < 135.0

    # Split hygiene & KS uniformity tests across all 7 Omega coords
    hyg = diag.compute_split_hygiene_summary(df_main)
    assert hyg["passes_steady_floor"] is True
    assert hyg["overall_steady_prefix_pct"] >= 35.0
    assert hyg["min_stratum_steady_prefix_pct"] >= 35.0
    assert len(hyg["ks_table"]) == 7 * 3  # 7 Omega coords x 3 split pairs

    # Quick-jump presets
    presets = diag.select_quick_jump_presets(df_all, pilot_cards["qa_report"])
    assert set(presets.keys()) == {
        "Worst Barotropic Closure",
        "Max Diurnal Breathing",
        "Lowest Suction Pressure",
        "Highest MHE Condition Number",
    }

    # All 4 Module 1 figure factories
    fig_omega = plots.plot_omega_scatter(
        df_all,
        x_col="alpha_eps",
        y_col="k_c",
        color_by="split",
        rejection_df=synth_rej,
        selected_scenario_id=str(df_main["scenario_id"].iloc[0]),
    )
    _assert_valid_figure(fig_omega, min_traces=8)
    # Check ode_method fallback gracefully works even when column absent
    fig_ode = plots.plot_omega_scatter(df_main, x_col="p_anchor_bar", y_col="M_steady_0_kg", color_by="ode_method")
    _assert_valid_figure(fig_ode, min_traces=3)

    fig_q = plots.plot_quintile_acceptance_heatmap(q_synth)
    _assert_valid_figure(fig_q, min_traces=1)

    fig_fam = plots.plot_event_family_acceptance(fam_df)
    _assert_valid_figure(fig_fam, min_traces=1)

    fig_choke = plots.plot_choke_boundary_scatter(
        df_all,
        rejection_df=synth_rej,
        choke_df=choke_df,
        selected_scenario_id=str(df_main["scenario_id"].iloc[0]),
    )
    _assert_valid_figure(fig_choke, min_traces=5)


# ==============================================================================
# Module 2 Tests: 240h Trajectory, Dual Conservation, Hovmoller & Spatial Profile
# ==============================================================================


def test_module2_trajectory_and_spatial_plots(pilot_single_traj, pilot_elevation_df) -> None:
    rg_table = pilot_single_traj["table"]
    sid = str(pilot_single_traj["meta"]["scenario_id"])

    cons = diag.compute_trajectory_conservation_diagnostics(rg_table)
    assert cons["n_knots"] == 961
    assert cons["passes_baro_gate"] is True
    assert cons["passes_breath_gate"] is True
    assert cons["max_abs_baro_pct"] < 0.05
    assert cons["max_abs_eos_pct"] < 2.50

    hov = diag.compute_hovmoller_fields(rg_table)
    assert hov["pressure_wave_bar"].shape == (961, 40)
    assert hov["flow_deviation_kg_s"].shape == (961, 39)
    assert hov["temperature_K"].shape == (961, 40)
    assert np.all(hov["pressure_wave_bar"][:, 0] == 0.0)
    assert np.all(hov["pressure_wave_bar"][:, -1] == 0.0)

    snap = diag.extract_spatial_profile_snapshot(rg_table, 480, elevation_df=pilot_elevation_df)
    assert snap["knot_idx"] == 480
    assert snap["t_h"] == pytest.approx(120.0)
    assert snap["z_nodes_m"].shape == (40,)
    assert snap["z_nodes_m"][0] == pytest.approx(462.0)
    assert snap["z_nodes_m"][-1] == pytest.approx(751.0)

    # All Module 2 figure factories
    fig_4p_inset = plots.plot_trajectory_4panel(rg_table, scenario_id=sid, show_residual_inset=True)
    _assert_valid_figure(fig_4p_inset, min_traces=12)
    assert fig_4p_inset.layout.hovermode == "x unified"

    fig_4p_plain = plots.plot_trajectory_4panel(rg_table, scenario_id=sid, show_residual_inset=False)
    _assert_valid_figure(fig_4p_plain, min_traces=10)

    for fld in ("pressure_wave", "flow_deviation", "temperature"):
        fig_h = plots.plot_hovmoller_heatmap(rg_table, field=fld)
        _assert_valid_figure(fig_h, min_traces=1)

    with pytest.raises(ValueError):
        plots.plot_hovmoller_heatmap(rg_table, field="invalid_field")

    fig_snap = plots.plot_spatial_profile_snapshot(rg_table, knot_idx=480, elevation_df=pilot_elevation_df)
    _assert_valid_figure(fig_snap, min_traces=6)


# ==============================================================================
# Module 3 Tests: Normalization Spectrum & Deadband Edge Cases
# ==============================================================================


def test_module3_normalization_and_modal_plots(pilot_cards, pilot_val_windows) -> None:
    norm = pilot_cards["normalization"]
    ndf_ch = diag.build_normalization_table(norm, expand_channels=True)
    ndf_keys = diag.build_normalization_table(norm, expand_channels=False)
    assert len(ndf_keys) == 84
    assert ndf_ch["tensor_key"].nunique() == 84
    assert bool(ndf_ch["above_floor"].all())

    health = diag.summarize_normalization_health(norm)
    assert health["n_tensor_keys"] == 84
    assert health["n_below_floor"] == 0
    assert health["passes_gate_c3"] is True

    fig_norm = plots.plot_normalization_spectrum(norm)
    _assert_valid_figure(fig_norm, min_traces=5)

    # Modal plot directly from Phase-2 shard window (38 modes)
    m_cols = mode_column_names(38)
    coeffs_0 = np.array([pilot_val_windows[c][0, 24] for c in m_cols], dtype=np.float64)
    p_ends_0 = np.asarray(pilot_val_windows["P_ends_fut"][0, 24], dtype=np.float64)
    fig_mod = plots.plot_modal_spectrum_and_truncation(
        p_ends_0, coeffs_0, m_keep=6, normalization=norm, lead_h=25.0
    )
    _assert_valid_figure(fig_mod, min_traces=6)

    # Deadband plateau detector edge case
    staircase = np.array([290.0, 290.0, 290.0, 290.5, 290.5, 291.0], dtype=np.float64)
    db = diag.detect_deadband_plateaus(staircase, tol_K=0.0)
    assert db["n_zero_steps"] == 3
    assert db["n_plateaus"] == 2
    assert db["max_plateau_len"] == 3


# ==============================================================================
# Module 4 Tests: ISO/IEC 5259-2 Scorecard, Excitation Histogram & MHE Ellipses
# ==============================================================================


def test_module4_assurance_and_mhe_plots(pilot_cards) -> None:
    qa = pilot_cards["qa_report"]

    sc_df = diag.extract_iso_5259_scorecard(
        qa, pilot_cards["dataset_card"], pilot_cards["prepare_card"]
    )
    assert len(sc_df) == 12
    assert sc_df["short_id"].iloc[0] == "QM-A0"
    assert sc_df["short_id"].iloc[-1] == "QM-D2"
    assert bool(sc_df["passed"].all())
    assert bool((sc_df["safety_margin"] >= 1.0).all())

    fig_iso = plots.plot_iso_5259_safety_margins(sc_df)
    _assert_valid_figure(fig_iso, min_traces=1)

    # Excitation energy histogram on real main shards
    a_vals = []
    for sp in ("train", "val", "test"):
        tbl = pq.read_table(PROJECTION_DIR / "shards" / sp / "shard_0000.parquet", columns=["a_tau"])
        a_vals.append(tbl["a_tau"].to_numpy(zero_copy_only=False))
    a_all = np.concatenate(a_vals)
    buckets = diag.compute_excitation_energy_buckets(a_all)
    assert buckets["n_windows"] == 1218
    assert buckets["passes_steady_floor"] is True
    assert buckets["passes_active_floor"] is True
    assert sum(buckets["counts"].values()) == 1218

    fig_exc = plots.plot_mhe_excitation_histogram(buckets)
    _assert_valid_figure(fig_exc, min_traces=3)

    # MHE Gramian ellipses on real 16 stratified scenarios
    mhe_sc = qa["pillars"]["pillar_b"]["gate_b4_mhe_conditioning"]["mhe_sensitivity"]["scenarios"]
    mhe_res = diag.compute_mhe_gramian_ellipses(mhe_sc)
    assert len(mhe_res["summary_df"]) == 16
    top_row = mhe_res["summary_df"].iloc[0]
    assert top_row["event_family"] == "packing_unpacking"
    # Packing/unpacking stretches alpha_eps uncertainty while keeping k_c tightly pinned
    assert top_row["sigma_alpha_1s"] > 10.0 * top_row["sigma_kc_1s"]

    # Also test exact 2x2 J_tilde path
    exact_j = np.array([[10.0, 1.0], [8.0, -2.0], [12.0, 0.5], [9.0, 3.0]], dtype=np.float64)
    mhe_exact = diag.compute_mhe_gramian_ellipses(
        [{"scenario_id": "exact_test", "event_family": "step_change", "J_tilde": exact_j}]
    )
    assert mhe_exact["ellipses"]["exact_test"]["ellipse_source"] == "exact_jacobian"
    assert mhe_exact["ellipses"]["exact_test"]["delta_alpha_eps"].shape == (128,)

    fig_mhe = plots.plot_mhe_sensitivity_and_ellipses(
        mhe_res, selected_scenario_id=str(top_row["scenario_id"])
    )
    _assert_valid_figure(fig_mhe, min_traces=10)


# ==============================================================================
# Module 5 Tests: Gate C.4 Causal Baseline Scorecard, Live Overlay & Drift
# ==============================================================================


def test_module5_baselines_and_surrogate_overlay(pilot_cards, pilot_ood_func_windows) -> None:
    qa = pilot_cards["qa_report"]
    b_df = diag.parse_baseline_scorecard(qa)
    assert len(b_df) == 5 * 3 * 4  # 5 splits x 3 baselines x 4 window classes
    assert set(b_df["baseline"].unique()) == {
        "persistence",
        "causal_steady_weymouth",
        "damped_linear_extrap",
    }

    fig_sc = plots.plot_baseline_scorecard(b_df, metric="rmse_bar", window_class="overall")
    _assert_valid_figure(fig_sc, min_traces=6)  # 3 bars + 3 p95 diamonds

    # Live per-window 168h evaluation on real OOD functional window + synthetic external surrogate
    win0 = {k: v[0] for k, v in pilot_ood_func_windows.items()}
    p_true = np.asarray(win0["P_ends_fut"], dtype=np.float64)
    synth_surrogate = p_true + 0.05  # near-oracle synthetic Part II surrogate

    eval_res = diag.evaluate_window_baselines_live(
        win0,
        cadence_s=3600.0,
        external_pred_p_ends=synth_surrogate,
        external_name="PI-GRU (demo)",
    )
    assert set(eval_res["predictions"].keys()) == {
        "persistence",
        "causal_steady_weymouth",
        "damped_linear_extrap",
        "PI-GRU (demo)",
    }
    assert eval_res["metrics"]["PI-GRU (demo)"]["rmse_bar"] == pytest.approx(0.05, abs=1e-6)
    assert eval_res["phantom_drift"]["delta_m_drift_tonnes"] == pytest.approx(
        float(win0["eps_drift_kg_s"]) * 168.0 * 3600.0 / 1000.0, rel=1e-9
    )

    fig_ov = plots.plot_window_baseline_overlay(eval_res, station="both")
    _assert_valid_figure(fig_ov, min_traces=12)
    assert fig_ov.layout.hovermode == "x unified"

    fig_ov_out = plots.plot_window_baseline_overlay(eval_res, station="outlet")
    _assert_valid_figure(fig_ov_out, min_traces=8)


def test_io_layer_interop_elevation_windows_and_surrogate(tmp_path: Path) -> None:
    """Verify seamless interop between WS-EDA-1 io_layer outputs and WS-EDA-2 diagnostics/plots."""
    from eda_studio import io_layer

    elev_dict = io_layer.load_elevation_profile_csv(physics_pool_dir=PHYSICS_POOL_DIR)
    vm = io_layer.load_view_manifests(PHYSICS_POOL_DIR, VIEW_ID, use_cache=False)
    sid = str(vm["manifest_df"]["scenario_id"].iloc[0])
    _, traj = io_layer.load_scenario_trajectory_by_id(
        PHYSICS_POOL_DIR, VIEW_ID, sid, manifest_df=vm["all_manifest_df"], use_cache=False
    )
    fig_snap = plots.plot_spatial_profile_snapshot(traj, knot_idx=240, elevation_df=elev_dict)
    _assert_valid_figure(fig_snap, min_traces=6)

    wins = io_layer.read_scenario_windows(PROJECTION_DIR, sid, use_cache=False)
    assert len(wins) >= 1
    w0 = wins[0]
    # Stacked mode_psi (L_F, 38) plugs straight into plot_modal_spectrum_and_truncation
    fig_mod = plots.plot_modal_spectrum_and_truncation(
        w0["P_ends_fut"], w0["mode_psi"], m_keep=8, lead_idx=12, lead_h=13.0
    )
    _assert_valid_figure(fig_mod, min_traces=6)

    # External surrogate .npz loaded by io_layer plugs directly into evaluate_window_baselines_live
    surr_path = tmp_path / "surrogate_demo.npz"
    p_true = np.asarray(w0["P_ends_fut"], dtype=np.float64)
    np.savez(
        surr_path,
        scenario_id=np.asarray([sid]),
        t0_s=np.asarray([int(w0["t0_s"])], dtype=np.int64),
        P_ends_pred=(p_true + 0.1)[None, :, :],
        model_name=np.asarray("FNO-Demo"),
    )
    surr_map = io_layer.load_external_surrogate_predictions(surr_path)
    pred_entry = surr_map[(sid, int(w0["t0_s"]))]
    eval_res = diag.evaluate_window_baselines_live(w0, external_pred_p_ends=pred_entry)
    assert "FNO-Demo" in eval_res["predictions"]
    assert eval_res["metrics"]["FNO-Demo"]["rmse_bar"] == pytest.approx(0.1, abs=1e-6)
    _assert_valid_figure(plots.plot_window_baseline_overlay(eval_res), min_traces=12)


# ==============================================================================
# Academic Styling, Human-Readable Labels & 4 New Publication Figure Factories
# ==============================================================================


REQUIRED_HUMAN_PARAM_KEYS = (
    "alpha_eps",
    "k_c",
    "lhs_eps_drift_prior_kg_s",
    "p_anchor_bar",
    "m_ss_kg_s",
    "dT_season_K",
    "alpha_T_diurnal",
    "eps_baro",
    "eps_breath",
    "p_out_steady_bar",
    "m_steady_ref_kg",
    "min_p_bar",
    "max_p_bar",
    "runtime_s",
)


def _assert_academic_style(fig: go.Figure) -> None:
    """Verify Nature/ASME/Tufte academic styling invariants and zero raw snake_case leaks."""
    payload = json.loads(fig.to_json())
    lay = payload["layout"]
    assert lay.get("paper_bgcolor") == "#FFFFFF"
    assert lay.get("plot_bgcolor") == "#FFFFFF"
    assert "Source Sans 3" in str(lay.get("font", {}).get("family", ""))
    assert lay.get("font", {}).get("color") == "#1E293B"

    # At least primary x/y axes have crisp dark lines and outward ticks
    for ax_name in ("xaxis", "yaxis"):
        ax = lay.get(ax_name, {})
        assert ax.get("showline") is True, f"{ax_name} missing showline=True"
        assert ax.get("linecolor") == "#334155", f"{ax_name} linecolor mismatch"
        assert ax.get("ticks") == "outside", f"{ax_name} missing ticks='outside'"

    # Collect visible text labels and confirm no raw manifest snake_case column names leak
    visible_texts = []
    if lay.get("title", {}).get("text"):
        visible_texts.append(str(lay["title"]["text"]))
    for key, val in lay.items():
        if (key.startswith("xaxis") or key.startswith("yaxis")) and isinstance(val, dict):
            tt = val.get("title", {}).get("text")
            if tt:
                visible_texts.append(str(tt))
    for ann in lay.get("annotations", []):
        if ann.get("text"):
            visible_texts.append(str(ann["text"]))
    for tr in payload.get("data", []):
        if tr.get("name"):
            visible_texts.append(str(tr["name"]))

    combined = " || ".join(visible_texts)
    for raw_col in REQUIRED_HUMAN_PARAM_KEYS:
        assert raw_col not in combined, f"Raw snake_case column {raw_col!r} leaked into figure labels"


def test_human_param_labels_and_helper() -> None:
    """Verify HUMAN_PARAM_LABELS registry completeness, SI units in parentheses, and human_label()."""
    for key in REQUIRED_HUMAN_PARAM_KEYS:
        assert key in plots.HUMAN_PARAM_LABELS
        lbl = plots.human_label(key)
        assert lbl == plots.HUMAN_PARAM_LABELS[key]
        assert "(" in lbl and ")" in lbl, f"Expected engineering/SI unit in parentheses for {key}: {lbl}"
        assert key not in lbl

    # Category labels and generic fallback
    assert plots.human_label("compressor_trip_recovery") == "Compressor Trip & Recovery"
    assert plots.human_label("ood_v4_0_functional_zeroshot") == "OOD (Zero-Shot)"
    assert plots.human_label("custom_pipeline_metric") == "Custom Pipeline Metric"


def test_mass_conservation_overview_real_pilot_and_unit_scaling(pilot_view) -> None:
    """Verify on-disk ratio -> percent (%) scaling, tolerance lines, medians, and grouping."""
    df_all = pilot_view.all_manifest_df

    # Confirm on-disk values are dimensionless ratios (eps_baro < 5e-4, eps_breath < 0.025)
    raw_baro = df_all["eps_baro"].to_numpy(dtype=np.float64)
    raw_breath = df_all["eps_breath"].to_numpy(dtype=np.float64)
    assert np.all((raw_baro > 0.0) & (raw_baro < 5.0e-4))
    assert np.all((raw_breath > 1.0e-3) & (raw_breath < 2.5e-2))

    for grp in ("event_family", "split"):
        fig = plots.plot_mass_conservation_overview(
            df_all,
            group_by=grp,
            baro_limit_pct=0.05,
            breath_limit_pct=2.50,
        )
        _assert_valid_figure(fig, min_traces=6)
        _assert_academic_style(fig)

        # Verify exact ratio -> percent (* 100) scaling on left & right subplot traces
        left_y = np.sort(
            np.concatenate([np.asarray(t.y, dtype=np.float64) for t in fig.data if t.yaxis in (None, "y")])
        )
        right_y = np.sort(
            np.concatenate([np.asarray(t.y, dtype=np.float64) for t in fig.data if t.yaxis == "y2"])
        )
        np.testing.assert_allclose(left_y, np.sort(raw_baro * 100.0), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(right_y, np.sort(raw_breath * 100.0), rtol=1e-12, atol=1e-15)
        assert float(np.max(left_y)) < 0.05
        assert 0.5 < float(np.median(right_y)) < 2.50

        # Verify dashed physical tolerance lines (0.05% left, 2.50% right)
        hline_ys = [
            (sh.yref, float(sh.y0))
            for sh in (fig.layout.shapes or [])
            if sh.type == "line" and sh.y0 == sh.y1
        ]
        assert any(yref == "y" and np.isclose(y0, 0.05) for yref, y0 in hline_ys)
        assert any(yref == "y2" and np.isclose(y0, 2.50) for yref, y0 in hline_ys)

        # Verify median annotations present
        annot_texts = [str(a.text) for a in (fig.layout.annotations or [])]
        assert any("Median:" in txt for txt in annot_texts)

    # Graceful empty DataFrame fallback
    fig_empty = plots.plot_mass_conservation_overview(pd.DataFrame())
    assert isinstance(fig_empty, go.Figure)
    _assert_academic_style(fig_empty)


def test_mass_error_vs_operating_point_real_pilot_and_click_contract(pilot_view) -> None:
    """Verify % scaling, tolerance line, selected highlight, and customdata[:, 0] == scenario_id."""
    df_all = pilot_view.all_manifest_df
    valid_sids = set(df_all["scenario_id"].astype(str).tolist())
    sel_sid = str(df_all["scenario_id"].iloc[3])

    for metric, x_col, tol_pct in (
        ("eps_baro", "m_ss_kg_s", 0.05),
        ("eps_breath", "p_anchor_bar", 2.50),
        ("eps_baro", "lhs_eps_drift_prior_kg_s", 0.05),
    ):
        fig = plots.plot_mass_error_vs_operating_point(
            df_all,
            x_col=x_col,
            error_metric=metric,
            color_by="event_family" if metric == "eps_baro" else "split",
            selected_scenario_id=sel_sid,
        )
        _assert_valid_figure(fig, min_traces=4)
        _assert_academic_style(fig)

        # Every scatter trace must carry scenario_id in customdata[:, 0]
        seen_sids = []
        non_sel_ys = []
        sel_found = False
        for tr in fig.data:
            cd = np.asarray(tr.customdata)
            assert cd.ndim == 2 and cd.shape[1] >= 1
            trace_sids = [str(row[0]) for row in cd]
            assert all(s in valid_sids for s in trace_sids)
            if str(tr.name).startswith("Selected"):
                sel_found = True
                assert trace_sids == [sel_sid]
            else:
                seen_sids.extend(trace_sids)
                non_sel_ys.append(np.asarray(tr.y, dtype=np.float64))

        assert sel_found is True
        assert set(seen_sids) == valid_sids
        plotted_y = np.sort(np.concatenate(non_sel_ys))
        expected_y = np.sort(df_all[metric].to_numpy(dtype=np.float64) * 100.0)
        np.testing.assert_allclose(plotted_y, expected_y, rtol=1e-12, atol=1e-15)

        # Horizontal physical tolerance line present
        assert any(
            sh.type == "line" and sh.y0 == sh.y1 and np.isclose(float(sh.y0), tol_pct)
            for sh in (fig.layout.shapes or [])
        )

    # Graceful empty fallback
    fig_empty = plots.plot_mass_error_vs_operating_point(pd.DataFrame())
    assert isinstance(fig_empty, go.Figure)
    _assert_academic_style(fig_empty)


def test_sampling_distributions_grid_real_pilot(pilot_view) -> None:
    """Verify 2x4 grid covers 7 sampled params + p_out_steady_bar, exclude_ood, and field targets."""
    df_all = pilot_view.all_manifest_df

    fig_full = plots.plot_sampling_distributions_grid(df_all, color_by="split", exclude_ood=False)
    _assert_valid_figure(fig_full, min_traces=8)
    _assert_academic_style(fig_full)

    # All 8 human-readable parameter labels appear as subplot titles
    annot_texts = [str(a.text) for a in (fig_full.layout.annotations or [])]
    for col in (
        "alpha_eps",
        "k_c",
        "lhs_eps_drift_prior_kg_s",
        "p_anchor_bar",
        "m_ss_kg_s",
        "dT_season_K",
        "alpha_T_diurnal",
        "p_out_steady_bar",
    ):
        assert plots.human_label(col) in annot_texts

    # 3 vertical dashed calibrated field target markers (1.00, 0.9215, +1.55)
    vlines = [
        float(sh.x0)
        for sh in (fig_full.layout.shapes or [])
        if sh.type == "line" and sh.x0 == sh.x1
    ]
    for expected_target in (1.00, 0.9215, 1.55):
        assert any(np.isclose(x, expected_target, atol=1e-6) for x in vlines)

    # exclude_ood=True filters out all OOD scenarios (158 -> 128)
    fig_main = plots.plot_sampling_distributions_grid(df_all, color_by="split", exclude_ood=True)
    _assert_valid_figure(fig_main, min_traces=8)
    _assert_academic_style(fig_main)
    hist_names_main = [str(t.name) for t in fig_main.data if isinstance(t, go.Histogram)]
    assert all("OOD" not in nm for nm in hist_names_main)
    # Count scenarios in first subplot (xaxis='x')
    first_panel_n = sum(
        len(t.x) for t in fig_main.data if isinstance(t, go.Histogram) and t.xaxis in (None, "x")
    )
    assert first_panel_n == len(pilot_view.manifest_df)

    # Graceful empty fallback
    fig_empty = plots.plot_sampling_distributions_grid(pd.DataFrame())
    assert isinstance(fig_empty, go.Figure)
    _assert_academic_style(fig_empty)


def test_split_and_family_breakdown_real_pilot(pilot_view) -> None:
    """Verify horizontal stacked bar chart counts and human-readable event family labels."""
    df_all = pilot_view.all_manifest_df

    fig = plots.plot_split_and_family_breakdown(df_all)
    _assert_valid_figure(fig, min_traces=4)
    _assert_academic_style(fig)
    assert fig.layout.barmode == "stack"

    bar_traces = [t for t in fig.data if isinstance(t, go.Bar)]
    assert len(bar_traces) >= 4
    assert all(t.orientation == "h" for t in bar_traces)

    # Total stacked bar counts must equal total scenarios in manifest
    total_count = sum(int(np.sum(t.x)) for t in bar_traces)
    assert total_count == len(df_all)

    # Verify per-family sums match exact manifest counts with human-readable y-axis labels
    fam_totals: Dict[str, int] = {}
    for tr in bar_traces:
        for y_lbl, cnt in zip(tr.y, tr.x):
            fam_totals[str(y_lbl)] = fam_totals.get(str(y_lbl), 0) + int(cnt)
    expected_fams = {
        plots.human_label(str(k)): int(v)
        for k, v in df_all["event_family"].value_counts().items()
    }
    assert fam_totals == expected_fams

    # Graceful empty fallback
    fig_empty = plots.plot_split_and_family_breakdown(pd.DataFrame())
    assert isinstance(fig_empty, go.Figure)
    _assert_academic_style(fig_empty)


def test_upgraded_trajectory_4panel_academic_dual_residuals(pilot_single_traj) -> None:
    """Verify upgraded plot_trajectory_4panel displays legible dual-scale conservation residuals (%)."""
    rg_table = pilot_single_traj["table"]
    sid = str(pilot_single_traj["meta"]["scenario_id"])

    fig_inset = plots.plot_trajectory_4panel(rg_table, scenario_id=sid, show_residual_inset=True)
    _assert_valid_figure(fig_inset, min_traces=12)
    _assert_academic_style(fig_inset)
    assert fig_inset.layout.hovermode == "x unified"
    assert "Barotropic Error (%)" in str(fig_inset.layout.yaxis5.title.text)
    assert "Thermal Breathing (%)" in str(fig_inset.layout.yaxis6.title.text)
    assert fig_inset.layout.yaxis6.side == "right"

    fig_compact = plots.plot_trajectory_4panel(rg_table, scenario_id=sid, show_residual_inset=False)
    _assert_valid_figure(fig_compact, min_traces=10)
    _assert_academic_style(fig_compact)
    assert "Thermal Breathing (%)" in str(fig_compact.layout.yaxis5.title.text)
    assert fig_compact.layout.yaxis5.side == "right"



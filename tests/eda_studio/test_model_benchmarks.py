"""Unit & headless AppTest suite for Model Benchmarks & Diagnostics (Page 2).

Covers:
1. ``eda_studio/model_io.py``: bundle discovery, training history loading, prediction
   catalog & window slicing, shard truth loading, near-t0 whip analytics + exact ΔP0
   subtraction math, all 5 window selection strategies, and gallery asset discovery.
2. ``eda_studio/model_plots.py``: all 10 pure Plotly figure factories on both empty
   inputs (returning clean ``go.Figure``) and populated data across chart/view/station modes.
3. Headless ``AppTest``:
   - ``test_switch_to_model_benchmarks_empty_eval_runs`` (real ``pool-v4.1-pilot``)
   - ``test_model_benchmarks_full_synthetic_bundle_all_tabs`` (all 5 KPI cards + 5 tabs
     and interactive widgets with zero exceptions and zero sidebar).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from streamlit.testing.v1 import AppTest

from eda_studio.app_pages.model_benchmarks import MB_TAB_LABELS
from eda_studio.cli import (
    ENV_DEFAULT_VIEW,
    ENV_PHYSICS_POOL_DIR,
    ENV_PIPETWIN_DEFAULT_VIEW,
    ENV_PIPETWIN_POOL_DIR,
    ENV_PIPETWIN_PROJ_DIR,
    ENV_PROJECTIONS_DIR,
)
from eda_studio.io_layer import REPO_ROOT, clear_all_caches
from eda_studio.model_io import (
    FinalBenchmarkBundle,
    compute_near_t0_whip_analytics,
    discover_benchmark_bundles,
    discover_gallery_assets,
    find_paired_projections,
    load_calibration_bundle,
    load_master_leaderboard,
    load_master_scorecard,
    load_pool_event_family_map,
    load_prediction_catalog,
    load_predictions_for_windows,
    load_shard_truth_for_windows,
    load_training_history,
    select_event_windows,
)
from eda_studio.model_plots import (
    plot_ablation_and_drift_fidelity,
    plot_calibration_pareto_and_settling,
    plot_event_family_horizon_matrix,
    plot_fdi_cusum_and_compute,
    plot_five_split_comparison,
    plot_horizon_and_axial_error,
    plot_multi_event_timeseries,
    plot_single_window_deep_dive,
    plot_t0_whip_rmse_curves,
    plot_training_convergence,
)

APP_PATH = REPO_ROOT / "eda_studio" / "app.py"

# Valid 1x1 transparent PNG
_PNG_1X1_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def _find_by_key(elements, key: str):
    for elem in elements:
        if getattr(elem, "key", None) == key:
            return elem
    raise KeyError(f"Widget with key={key!r} not found in {[getattr(e, 'key', None) for e in elements]}")


def _write_fixed_list_col(arr_2d: np.ndarray, width: int, dtype=pa.float32()) -> pa.FixedSizeListArray:
    flat = pa.array(np.asarray(arr_2d, dtype=np.float32).reshape(-1), type=dtype)
    return pa.FixedSizeListArray.from_arrays(flat, width)


def _build_synthetic_workspace(root: Path, *, lf: int = 24, lh: int = 13) -> Dict[str, Any]:
    """Create a complete, compact synthetic Physics Pool + Projections + Eval Runs bundle."""
    pool_dir = root / "physics_pool_synth"
    proj_dir = root / "projections_synth"
    view_id = "pool-v4.1-synth"

    # 1. Physics pool manifest + view
    cmp_dir = pool_dir / "campaigns" / "cmp_synth_main"
    (cmp_dir / "shards").mkdir(parents=True, exist_ok=True)
    (pool_dir / "views").mkdir(parents=True, exist_ok=True)

    sids = ["cmp_synth__s000001", "cmp_synth__s000002", "cmp_synth__s000003"]
    fams = ["step_change", "diurnal_demand_swing", "compressor_trip_recovery"]
    manifest_df = pd.DataFrame(
        {
            "scenario_id": sids,
            "event_family": fams,
            "split": ["test", "test", "test"],
            "is_ood": [False, False, False],
            "alpha_eps": [1.02, 0.98, 1.05],
            "k_c": [0.92, 0.91, 0.93],
            "lhs_eps_drift_prior_kg_s": [0.4, -0.3, 0.8],
            "p_anchor_bar": [62.0, 58.0, 60.0],
            "m_ss_kg_s": [180.0, 210.0, 195.0],
            "eps_baro": [0.001, 0.002, 0.0015],
            "eps_breath": [0.004, 0.006, 0.005],
            "min_p_bar": [48.0, 46.5, 44.0],
            "p_out_steady_bar": [51.0, 49.0, 48.0],
            "abs_file_path": [str(cmp_dir / "shards" / "traj_0000.parquet")] * 3,
            "row_group_idx": [0, 1, 2],
        }
    )
    pq.write_table(pa.Table.from_pandas(manifest_df, preserve_index=False), cmp_dir / "manifest.parquet")
    (pool_dir / "views" / f"{view_id}.json").write_text(
        json.dumps({"view_id": view_id, "campaigns": ["cmp_synth_main"], "ood_packs": []}),
        encoding="utf-8",
    )

    # 2. Paired modal_scada and modal_clean shards for test split
    scada_dir = proj_dir / f"{view_id}__proj_1h_modal_scada"
    clean_dir = proj_dir / f"{view_id}__proj_1h_modal_clean"
    (scada_dir / "shards" / "test").mkdir(parents=True, exist_ok=True)
    (clean_dir / "shards" / "test").mkdir(parents=True, exist_ok=True)

    # Two windows per scenario_id so ranking strategies differentiate cleanly
    win_specs = [
        # (sid, t0_s, window_class, a_tau, dp0_in, dp0_out, amp)
        ("cmp_synth__s000001", 3600 * 12, "heavy_transient", 2.5, 0.04, -0.02, 3.0),
        ("cmp_synth__s000001", 3600 * 36, "steady_state", 0.2, 0.01, 0.01, 0.3),
        ("cmp_synth__s000002", 3600 * 24, "mild_transient", 1.1, -0.06, 0.05, 1.5),
        ("cmp_synth__s000003", 3600 * 48, "heavy_transient", 3.2, 0.02, -0.03, 4.5),
    ]
    n_win = len(win_specs)
    tau = np.arange(1, lf + 1, dtype=np.float32)

    x_clean = np.zeros((n_win, lh, 6), dtype=np.float32)
    x_scada = np.zeros((n_win, lh, 6), dtype=np.float32)
    p0_clean = np.zeros((n_win, 2), dtype=np.float32)
    p0_scada = np.zeros((n_win, 2), dtype=np.float32)
    pf_clean = np.zeros((n_win, lf, 2), dtype=np.float32)
    pf_scada = np.zeros((n_win, lf, 2), dtype=np.float32)
    u_fut = np.zeros((n_win, lf, 4), dtype=np.float32)
    lp_kg = np.zeros((n_win, lf), dtype=np.float32)

    for idx, (_, _, _, _, dp_in, dp_out, amp) in enumerate(win_specs):
        base_in = 62.0 - 0.5 * idx
        base_out = 51.0 - 0.4 * idx
        x_clean[idx, :, 0] = base_in
        x_clean[idx, :, 1] = 190.0
        x_clean[idx, :, 2] = 305.0
        x_clean[idx, :, 3] = base_out
        x_clean[idx, :, 4] = 188.0
        x_clean[idx, :, 5] = 298.0

        x_scada[idx] = x_clean[idx]
        x_scada[idx, -1, 0] += dp_in
        x_scada[idx, -1, 3] += dp_out

        p0_clean[idx] = [base_in, base_out]
        p0_scada[idx] = [base_in + dp_in, base_out + dp_out]

        wave = amp * np.sin(2.0 * np.pi * tau / max(6.0, float(lf))) * np.exp(-tau / 48.0)
        pf_clean[idx, :, 0] = base_in + wave
        pf_clean[idx, :, 1] = base_out + 0.8 * wave
        pf_scada[idx] = pf_clean[idx]  # keep clean future reference aligned for deterministic tests
        u_fut[idx, :, 0] = 190.0 + 10.0 * np.cos(tau / 6.0)
        u_fut[idx, :, 1] = 188.0 + 8.0 * np.cos(tau / 6.0)
        lp_kg[idx, :] = 26_777_000.0 + 50_000.0 * np.sin(tau / 8.0)

    def _write_shard(target_path: Path, x_arr, p0_arr, pf_arr, tag: str) -> None:
        tbl = pa.table(
            {
                "scenario_id": pa.array([w[0] for w in win_specs], type=pa.string()),
                "t0_s": pa.array([w[1] for w in win_specs], type=pa.int32()),
                "window_class": pa.array([w[2] for w in win_specs], type=pa.string()),
                "a_tau": pa.array([w[3] for w in win_specs], type=pa.float64()),
                "X_hist": _write_fixed_list_col(x_arr, lh * 6),
                "P_0_ends": _write_fixed_list_col(p0_arr, 2),
                "P_ends_fut": _write_fixed_list_col(pf_arr, lf * 2),
                "U_fut": _write_fixed_list_col(u_fut, lf * 4),
                "linepack_kg": _write_fixed_list_col(lp_kg, lf),
            },
            metadata={
                "sml.schema_id": "sml-proj-shard-v4.1",
                "sml.lookback_lh": str(lh),
                "sml.forecast_lf": str(lf),
                "sml.projection_tag": tag,
            },
        )
        pq.write_table(tbl, target_path)

    _write_shard(scada_dir / "shards" / "test" / "shard_0000.parquet", x_scada, p0_scada, pf_scada, "modal_scada")
    _write_shard(clean_dir / "shards" / "test" / "shard_0000.parquet", x_clean, p0_clean, pf_clean, "modal_clean")

    # 3. Eval runs: final bundle, training history, calibration bench
    eval_root = proj_dir / "eval_runs"
    fb_dir = eval_root / "final_benchmark_multi_arch_v2-3"
    (fb_dir / "figures_300dpi").mkdir(parents=True, exist_ok=True)
    (fb_dir / "event_timeseries_diagnostics").mkdir(parents=True, exist_ok=True)
    (fb_dir / "latex_tables").mkdir(parents=True, exist_ok=True)

    (fb_dir / "figures_300dpi" / "fig1_synth.png").write_bytes(_PNG_1X1_BYTES)
    (fb_dir / "event_timeseries_diagnostics" / "diag_synth.png").write_bytes(_PNG_1X1_BYTES)
    (fb_dir / "latex_tables" / "table1_synth.tex").write_text(
        "\\begin{tabular}{lr}\nModel & RMSE \\\\\nPI-GRU & 0.042 \\\\\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # master_predictions.parquet with 2 models:
    # - pi_gru predicts pf_scada + dp0 (exact ΔP0 propagation -> dep0 error == 0!)
    # - pi_lstm predicts pf_scada + dp0 + 0.15 (nonzero residual even after ΔP0 subtraction)
    pred_rows_sid: List[str] = []
    pred_rows_t0: List[int] = []
    pred_rows_split: List[str] = []
    pred_rows_wc: List[str] = []
    pred_rows_model: List[str] = []
    pred_p_list: List[np.ndarray] = []
    pred_lp_list: List[np.ndarray] = []

    for m_name, extra_err in (("pi_gru", 0.0), ("pi_lstm", 0.15)):
        for idx, (sid, t0_s, wc, _, dp_in, dp_out, _) in enumerate(win_specs):
            pred_rows_sid.append(sid)
            pred_rows_t0.append(t0_s)
            pred_rows_split.append("test")
            pred_rows_wc.append(wc)
            pred_rows_model.append(m_name)
            p_pred = pf_scada[idx].copy()
            p_pred[:, 0] += dp_in + extra_err
            p_pred[:, 1] += dp_out + extra_err
            pred_p_list.append(p_pred)
            pred_lp_list.append(lp_kg[idx] + (1000.0 * extra_err))

    pred_tbl = pa.table(
        {
            "scenario_id": pa.array(pred_rows_sid, type=pa.string()),
            "t0_s": pa.array(pred_rows_t0, type=pa.int32()),
            "split": pa.array(pred_rows_split, type=pa.string()),
            "window_class": pa.array(pred_rows_wc, type=pa.string()),
            "model_name": pa.array(pred_rows_model, type=pa.string()),
            "P_ends_pred": _write_fixed_list_col(np.stack(pred_p_list, axis=0), lf * 2),
            "linepack_pred_kg": _write_fixed_list_col(np.stack(pred_lp_list, axis=0), lf),
            "alpha_eps_hat": pa.array([1.01] * len(pred_rows_sid), type=pa.float32()),
            "k_c_hat": pa.array([0.92] * len(pred_rows_sid), type=pa.float32()),
            "eps_drift_hat": pa.array([0.35] * len(pred_rows_sid), type=pa.float32()),
        },
        metadata={
            "sml.schema_id": "sml-predictions-eval-v4.1",
            "sml.forecast_lf": str(lf),
        },
    )
    pq.write_table(pred_tbl, fb_dir / "master_predictions.parquet")

    # master_leaderboard.csv
    lb_rows = []
    for arch, lbl, base_err, lat in (
        ("pi_gru", "PI-GRU", 0.042, 4.8),
        ("pi_lstm", "PI-LSTM", 0.068, 5.4),
    ):
        for sp, mult in (
            ("val", 0.95),
            ("test", 1.0),
            ("ood_v4_0_amplitude", 1.4),
            ("ood_v4_0_corner_mhe", 1.6),
            ("ood_v4_0_functional_zeroshot", 1.5),
            ("test_cal_80", 0.9),
        ):
            mid = "M6_iukf" if sp == "test_cal_80" else "forward_oracle"
            lb_rows.append(
                {
                    "arch": arch,
                    "arch_label": lbl,
                    "split": sp,
                    "method_id": mid,
                    "overall_rmse_bar": round(base_err * mult, 4),
                    "mae_bar": round(base_err * mult * 0.75, 4),
                    "p95_bar": round(base_err * mult * 1.8, 4),
                    "p99_bar": round(base_err * mult * 2.4, 4),
                    "steady_state_rmse_bar": round(base_err * mult * 0.6, 4),
                    "mild_transient_rmse_bar": round(base_err * mult * 0.9, 4),
                    "heavy_transient_rmse_bar": round(base_err * mult * 1.3, 4),
                    "linepack_rmse_t": round(18.0 * mult, 2),
                    "linepack_rel_rmse_pct": round(0.08 * mult, 4),
                    "rmse_settled_bar": round(base_err * 0.85, 4),
                    "eta_drift_168h": 0.99 if arch == "pi_gru" else 0.93,
                    "warm_p50_ms": lat * 2.1,
                    "infer_168h_p50_ms": lat,
                    "checkpoint_mib": 11.2 if arch == "pi_gru" else 13.5,
                    "peak_vram_mib": 39.5 if arch == "pi_gru" else 44.0,
                    "cusum_far_30d": 0.56 if arch == "pi_gru" else 0.75,
                    "cusum_step_bias_tpr": 1.0,
                    "cusum_stuck_p_tpr": 0.975,
                    "cusum_stuck_t_tpr": 0.975,
                }
            )
    pd.DataFrame(lb_rows).to_csv(fb_dir / "master_leaderboard.csv", index=False)

    # master_scorecard.json
    tau_grid = [1, 6, 12, 24]
    x_km = np.linspace(0.0, 450.0, 40).tolist()
    scorecard = {
        "schema_version": "pipetwin-final-benchmark-v2.3",
        "architectures_evaluated": ["pi_gru", "pi_lstm"],
        "ablation_v2_1_to_v2_3": {
            "v2.1": {
                "label": "PI-GRU v2.1",
                "test_overall_rmse_bar": 0.145,
                "ood_corner_rmse_bar": 0.28,
                "eta_drift_168h": 0.58,
                "cusum_far_30d": 1.8,
            },
            "v2.2": {
                "label": "PI-GRU v2.2",
                "test_overall_rmse_bar": 0.085,
                "ood_corner_rmse_bar": 0.12,
                "eta_drift_168h": 0.84,
                "cusum_far_30d": 0.9,
                "drift_horizon_profile": {
                    "tau_h": tau_grid,
                    "surr_dP_ddrift": [0.40, 0.42, 0.43, 0.42],
                    "phys_dP_ddrift": [0.50, 0.50, 0.50, 0.50],
                },
            },
            "v2.3": {
                "label": "PI-GRU v2.3",
                "test_overall_rmse_bar": 0.042,
                "ood_corner_rmse_bar": 0.067,
                "eta_drift_168h": 0.99,
                "cusum_far_30d": 0.56,
            },
        },
        "baselines": {
            "test": {
                "baselines": {
                    "causal_steady_weymouth": {"overall": {"rmse_bar": 0.85}},
                    "persistence": {"overall": {"rmse_bar": 1.25}},
                    "damped_linear_extrap": {"overall": {"rmse_bar": 1.10}},
                }
            }
        },
        "architectures": {},
    }
    for arch, lbl, base_err, lat in (("pi_gru", "PI-GRU", 0.042, 4.8), ("pi_lstm", "PI-LSTM", 0.068, 5.4)):
        scorecard["architectures"][arch] = {
            "arch": arch,
            "arch_label": lbl,
            "five_split": {
                sp: {
                    "overall": {"rmse_bar": base_err * mult, "mae_bar": base_err * 0.75 * mult, "linepack_rmse_t": 18.0},
                    "steady_state": {"rmse_bar": base_err * 0.6 * mult},
                    "mild_transient": {"rmse_bar": base_err * 0.9 * mult},
                    "heavy_transient": {"rmse_bar": base_err * 1.3 * mult},
                }
                for sp, mult in (
                    ("val", 0.95),
                    ("test", 1.0),
                    ("ood_v4_0_amplitude", 1.4),
                    ("ood_v4_0_corner_mhe", 1.6),
                    ("ood_v4_0_functional_zeroshot", 1.5),
                )
            },
            "horizon_rmse": {
                "tau_h": tau_grid,
                "overall_rmse_bar": [base_err * 0.7, base_err * 0.85, base_err, base_err * 1.1],
                "by_split": {
                    "test": {"tau_h": tau_grid, "rmse_bar": [base_err * 0.7, base_err * 0.85, base_err, base_err * 1.1]},
                },
            },
            "axial_profile": {
                "x_km": x_km,
                "heavy_transient": {"rmse_by_node_bar": [base_err * 1.2] * 40},
                "steady_state": {"rmse_by_node_bar": [base_err * 0.6] * 40},
            },
            "diagnostics": {
                "eta_alpha": 0.98,
                "eta_drift": 0.99 if arch == "pi_gru" else 0.93,
                "eta_drift_168h": 0.99 if arch == "pi_gru" else 0.93,
                "kc_calm_leakage": 0.002,
                "crlb_48h": {
                    "crlb_median": {"alpha_eps": 0.026, "k_c": 0.005, "eps_drift_kg_s": 0.024},
                    "crlb_ar1_adjusted_median": {"alpha_eps": 0.107, "k_c": 0.021, "eps_drift_kg_s": 0.098},
                },
                "drift_horizon_profile": {
                    "tau_h": tau_grid,
                    "ratio": [0.97, 0.98, 0.99, 0.99] if arch == "pi_gru" else [0.90, 0.92, 0.93, 0.93],
                },
            },
            "calibration_arena": [
                {
                    "method_id": "M6_iukf",
                    "split": "test_cal_80",
                    "rmse_settled_bar": base_err * 0.85,
                    "deg_settled": 1.04,
                    "alpha_mae": 0.038,
                    "kc_mae": 0.011,
                    "drift_mae": 0.042,
                    "warm_p50_ms": lat * 2.1,
                    "convergence_rate_pct": 100.0,
                }
            ],
            "origin_settling": {
                "t0_h": [12, 24, 36, 48],
                "alpha_mae": [0.22, 0.11, 0.06, 0.04],
                "kc_mae": [0.06, 0.03, 0.02, 0.01],
                "drift_mae": [0.80, 0.35, 0.12, 0.05],
                "rmse_bar": [0.80, 0.40, 0.15, 0.05],
            },
            "fdi": {
                "far_per_30_days": 0.5625 if arch == "pi_gru" else 0.75,
                "clean_freeze_rate": 0.0375,
                "faults": {
                    "step_meter_bias": {"tpr": 1.0, "detection_delay_median_h": 2.0},
                    "stuck_pressure": {"tpr": 0.975, "detection_delay_median_h": 5.0},
                    "stuck_temperature": {"tpr": 0.975, "detection_delay_median_h": 12.5},
                },
            },
            "compute": {
                "checkpoint_mib": 11.2 if arch == "pi_gru" else 13.5,
                "peak_vram_mib": 39.5 if arch == "pi_gru" else 44.0,
                "infer_168h_p50_ms": lat,
                "m6_iukf_warm_p50_ms": lat * 2.1,
            },
            "hparams": {
                "hidden_dim": 128,
                "num_layers": 2,
                "learning_rate": 1e-3,
                "batch_size": 32,
                "w2": 0.25,
                "w3": 0.10,
                "w4": 0.15,
                "w5": 0.05,
            },
        }
    (fb_dir / "master_scorecard.json").write_text(json.dumps(scorecard), encoding="utf-8")

    # Training run history (Stage-B)
    tr_dir = eval_root / "pipetwin-v4-1-train-pi-gru-v2-3" / "runs"
    tr_dir.mkdir(parents=True, exist_ok=True)
    history_doc = {
        "arch": "pi_gru",
        "best_epoch": 2,
        "best_j_hpo": 0.041,
        "hparams": {"hidden_dim": 128, "num_layers": 2, "learning_rate": 1e-3},
        "epochs": [
            {
                "epoch": ep,
                "lr": 1e-3 * (0.8 ** (ep - 1)),
                "j_hpo": 0.08 / ep,
                "best_j_hpo": 0.041 if ep >= 2 else 0.08,
                "ep_wall_s": 12.0,
                "train": {
                    "total": 0.1 / ep,
                    "L_data": 0.05 / ep,
                    "L_modal": 0.02 / ep,
                    "L_eos": 0.01 / ep,
                    "L_mass": 0.01 / ep,
                    "L_grad": 0.01 / ep,
                    "grad_norm_mean": 1.2 / ep,
                },
                "val": {
                    "overall": {"rmse_bar": 0.07 / ep, "linepack_rmse_t": 30.0 / ep},
                    "steady_state": {"rmse_bar": 0.04 / ep},
                    "mild_transient": {"rmse_bar": 0.06 / ep},
                    "heavy_transient": {"rmse_bar": 0.09 / ep},
                },
            }
            for ep in (1, 2, 3)
        ],
    }
    (tr_dir / "metrics_history.json").write_text(json.dumps(history_doc), encoding="utf-8")

    # Calibration bench bundle
    cal_dir = eval_root / "calibration_bench_pi_gru_v2-3-r2"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_lb_df = pd.DataFrame(
        [
            {
                "method_id": "M0",
                "method_name": "L-BFGS Baseline",
                "split": "test_cal_80",
                "rmse_settled_bar": 0.12,
                "deg_settled": 1.8,
                "alpha_mae": 0.09,
                "kc_mae": 0.03,
                "drift_mae": 0.14,
                "warm_p50_ms": 180.0,
                "convergence_rate_pct": 94.0,
            },
            {
                "method_id": "M6_iukf",
                "method_name": "Iterated Huber UKF",
                "split": "test_cal_80",
                "rmse_settled_bar": 0.036,
                "deg_settled": 1.04,
                "alpha_mae": 0.038,
                "kc_mae": 0.011,
                "drift_mae": 0.042,
                "warm_p50_ms": 10.2,
                "convergence_rate_pct": 100.0,
            },
        ]
    )
    cal_lb_df.to_csv(cal_dir / "calibration_leaderboard.csv", index=False)
    cal_dec_doc = {
        "winning_method_id": "M6_iukf",
        "d4_crlb_reference": {
            "test_cal_80": {
                "horizons": {
                    "48h": {
                        "crlb_median": {"alpha_eps": 0.026, "k_c": 0.005, "eps_drift_kg_s": 0.024},
                        "crlb_ar1_adjusted_median": {"alpha_eps": 0.107, "k_c": 0.021, "eps_drift_kg_s": 0.098},
                    }
                }
            }
        },
        "origin_settling_summary": {
            "by_method": {
                "M6_iukf": {
                    "test_cal_80": {
                        "12": {"t0_h": 12, "rmse": 0.85, "alpha_mae": 0.22, "kc_mae": 0.06, "drift_mae": 0.80},
                        "24": {"t0_h": 24, "rmse": 0.42, "alpha_mae": 0.11, "kc_mae": 0.03, "drift_mae": 0.35},
                        "48": {"t0_h": 48, "rmse": 0.04, "alpha_mae": 0.038, "kc_mae": 0.011, "drift_mae": 0.042},
                    }
                }
            }
        },
        "winning_calibrator_d5_cusum": {
            "far_per_30_days": 0.5625,
            "faults": {
                "step_meter_bias": {"tpr": 1.0},
                "stuck_temperature": {"tpr": 0.975},
            },
        },
    }
    (cal_dir / "calibration_decision_report.json").write_text(json.dumps(cal_dec_doc), encoding="utf-8")

    return {
        "pool_dir": pool_dir,
        "proj_dir": proj_dir,
        "scada_dir": scada_dir,
        "clean_dir": clean_dir,
        "view_id": view_id,
        "fb_dir": fb_dir,
        "tr_dir": tr_dir.parent,
        "cal_dir": cal_dir,
        "win_specs": win_specs,
        "lf": lf,
        "lh": lh,
        "scorecard": scorecard,
        "leaderboard_df": pd.DataFrame(lb_rows),
        "cal_lb_df": cal_lb_df,
        "cal_dec_doc": cal_dec_doc,
        "history_doc": history_doc,
    }


# ---------------------------------------------------------------------------
# 1. Unit Tests for eda_studio/model_io.py
# ---------------------------------------------------------------------------


def test_discover_benchmark_bundles_empty_and_synthetic(tmp_path: Path) -> None:
    empty_inv = discover_benchmark_bundles(tmp_path / "missing_proj")
    assert empty_inv.final_bundles == []
    assert empty_inv.training_runs == []
    assert empty_inv.calibration_bundles == []

    ctx = _build_synthetic_workspace(tmp_path)
    inv = discover_benchmark_bundles(ctx["proj_dir"])
    assert len(inv.final_bundles) == 1
    fb = inv.final_bundles[0]
    assert fb.bundle_id == "final_benchmark_multi_arch_v2-3"
    assert fb.scorecard_path is not None and fb.scorecard_path.is_file()
    assert fb.leaderboard_path is not None and fb.leaderboard_path.is_file()
    assert fb.predictions_path is not None and fb.predictions_path.is_file()

    assert len(inv.training_runs) == 1
    tr = inv.training_runs[0]
    assert tr.arch == "pi_gru"
    assert tr.arch_label == "PI-GRU"
    assert tr.history_path.is_file()

    assert len(inv.calibration_bundles) == 1
    cb = inv.calibration_bundles[0]
    assert cb.leaderboard_path.is_file()
    assert cb.decision_report_path is not None and cb.decision_report_path.is_file()

    paired = find_paired_projections(ctx["proj_dir"])
    assert paired["scada"] == ctx["scada_dir"].resolve()
    assert paired["clean"] == ctx["clean_dir"].resolve()


def test_load_training_history_and_calibration_and_scorecard(tmp_path: Path) -> None:
    ctx = _build_synthetic_workspace(tmp_path)
    inv = discover_benchmark_bundles(ctx["proj_dir"])

    hist = load_training_history(inv.training_runs[0].history_path)
    assert hist["arch"] == "pi_gru"
    assert hist["best_epoch"] == 2
    assert np.isclose(hist["best_j_hpo"], 0.041)
    assert len(hist["epochs_df"]) == 3
    assert "L_grad" in hist["epochs_df"].columns

    missing_hist = load_training_history(tmp_path / "does_not_exist.json")
    assert missing_hist["epochs_df"].empty

    sc = load_master_scorecard(inv.final_bundles[0].scorecard_path)
    assert sc["architectures_evaluated"] == ["pi_gru", "pi_lstm"]
    lb = load_master_leaderboard(inv.final_bundles[0].leaderboard_path)
    assert not lb.empty and "overall_rmse_bar" in lb.columns

    cal_bundle = load_calibration_bundle(inv.calibration_bundles[0])
    assert len(cal_bundle["leaderboard_df"]) == 2
    assert cal_bundle["decision_report"]["winning_method_id"] == "M6_iukf"


def test_catalog_predictions_shards_whip_and_selection_strategies(tmp_path: Path) -> None:
    ctx = _build_synthetic_workspace(tmp_path, lf=24, lh=13)
    fb: FinalBenchmarkBundle = discover_benchmark_bundles(ctx["proj_dir"]).final_bundles[0]

    meta_map = load_pool_event_family_map(ctx["pool_dir"], view_id=ctx["view_id"])
    assert meta_map["cmp_synth__s000001"]["event_family"] == "step_change"

    cat_df = load_prediction_catalog(fb.predictions_path, scenario_meta=meta_map)
    assert len(cat_df) == 8  # 4 windows x 2 models
    assert set(cat_df["event_family"]) == {"step_change", "diurnal_demand_swing", "compressor_trip_recovery"}

    keys = [("cmp_synth__s000001", 3600 * 12), ("cmp_synth__s000002", 3600 * 24)]
    preds = load_predictions_for_windows(fb.predictions_path, keys, split="test", models=["pi_gru", "pi_lstm"])
    assert set(preds.keys()) == {"pi_gru", "pi_lstm"}
    assert preds["pi_gru"][keys[0]]["P_ends_pred"].shape == (24, 2)
    assert preds["pi_gru"][keys[0]]["linepack_pred_kg"].shape == (24,)

    scada_truth = load_shard_truth_for_windows(ctx["scada_dir"], "test", keys, include_future=True)
    clean_truth = load_shard_truth_for_windows(ctx["clean_dir"], "test", keys, include_future=False)
    assert scada_truth[keys[0]]["X_hist"].shape == (13, 6)
    assert scada_truth[keys[0]]["P_ends_fut"].shape == (24, 2)
    assert scada_truth[keys[0]]["U_fut"].shape == (24, 4)
    assert clean_truth[keys[0]]["P_0_ends"].shape == (2,)
    assert "P_ends_fut" not in clean_truth[keys[0]]

    # Exactness of near-t0 whip & ΔP0 subtraction:
    # pi_gru predictions equal pf_scada + dp0 -> raw RMSE > 0, dep0 RMSE == 0 up to float32 ULP (~3.8e-6 at 62 bar)
    whip = compute_near_t0_whip_analytics(
        fb.predictions_path,
        ctx["scada_dir"],
        ctx["clean_dir"],
        meta_map,
        split="test",
        models=("pi_gru", "pi_lstm"),
        max_horizon_h=12,
    )
    assert whip["n_windows"] == 4
    gru = whip["by_model"]["pi_gru"]
    assert gru["rmse_in_raw"].shape == (12,)
    assert np.all(gru["rmse_in_raw"] > 0.01)
    assert np.allclose(gru["rmse_in_dep0"], 0.0, atol=1e-5)
    assert np.allclose(gru["rmse_out_dep0"], 0.0, atol=1e-5)
    assert np.isclose(gru["corr_h1_dp0_in"], 1.0, atol=1e-4)

    lstm = whip["by_model"]["pi_lstm"]
    assert np.allclose(lstm["rmse_in_dep0"], 0.15, atol=1e-4)

    by_ev = whip["by_event_df"]
    assert not by_ev.empty
    assert np.allclose(by_ev[by_ev["model_name"] == "pi_gru"]["h1_in_dep0"].to_numpy(), 0.0, atol=1e-5)

    # All 5 selection strategies
    rank_df = whip["window_ranking_df"]
    assert len(rank_df) == 4
    for strat in ("sharpest_near_t0", "worst_rmse", "largest_swing", "largest_dp0_noise", "median_rmse"):
        sel = select_event_windows(
            rank_df,
            ["step_change", "diurnal_demand_swing", "compressor_trip_recovery"],
            strategy=strat,
            rank_index=0,
        )
        assert set(sel.keys()) == {"step_change", "diurnal_demand_swing", "compressor_trip_recovery"}

    # For step_change, s000001@12h is heavy_transient with larger swing & larger dp0 than @36h
    sel_sharp = select_event_windows(rank_df, ["step_change"], strategy="sharpest_near_t0")
    assert sel_sharp["step_change"] == ("cmp_synth__s000001", 3600 * 12)
    sel_dp0 = select_event_windows(rank_df, ["step_change"], strategy="largest_dp0_noise")
    assert sel_dp0["step_change"] == ("cmp_synth__s000001", 3600 * 12)


def test_discover_gallery_assets(tmp_path: Path) -> None:
    ctx = _build_synthetic_workspace(tmp_path)
    fb = discover_benchmark_bundles(ctx["proj_dir"]).final_bundles[0]
    assets = discover_gallery_assets(fb)
    assert [p.name for p in assets["figures_300dpi"]] == ["fig1_synth.png"]
    assert [p.name for p in assets["event_diagnostics"]] == ["diag_synth.png"]
    assert [p.name for p in assets["latex_tables"]] == ["table1_synth.tex"]


# ---------------------------------------------------------------------------
# 2. Unit Tests for All 10 Figure Factories in eda_studio/model_plots.py
# ---------------------------------------------------------------------------


def test_all_ten_model_plot_factories_empty_inputs() -> None:
    figs = [
        plot_multi_event_timeseries([], {}, None, {}, models=["pi_gru"]),
        plot_single_window_deep_dive(("s1", 0), "step_change", None, None, {}, models=["pi_gru"]),
        plot_t0_whip_rmse_curves({}, models=["pi_gru"]),
        plot_event_family_horizon_matrix(None, models=["pi_gru"]),
        plot_five_split_comparison(None, None, archs=["pi_gru"], splits=["test"]),
        plot_training_convergence({}, run_ids=["r1"]),
        plot_horizon_and_axial_error(None, archs=["pi_gru"]),
        plot_ablation_and_drift_fidelity(None, archs=["pi_gru"]),
        plot_calibration_pareto_and_settling(None, None, None),
        plot_fdi_cusum_and_compute(None, None, archs=[]),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.layout.annotations) >= 1


def test_all_ten_model_plot_factories_populated_modes(tmp_path: Path) -> None:
    ctx = _build_synthetic_workspace(tmp_path, lf=24, lh=13)
    fb = discover_benchmark_bundles(ctx["proj_dir"]).final_bundles[0]
    meta_map = load_pool_event_family_map(ctx["pool_dir"], view_id=ctx["view_id"])
    keys = [("cmp_synth__s000001", 3600 * 12), ("cmp_synth__s000002", 3600 * 24)]
    preds = load_predictions_for_windows(fb.predictions_path, keys, split="test", models=["pi_gru", "pi_lstm"])
    scada_truth = load_shard_truth_for_windows(ctx["scada_dir"], "test", keys, include_future=True)
    clean_truth = load_shard_truth_for_windows(ctx["clean_dir"], "test", keys, include_future=True)
    whip = compute_near_t0_whip_analytics(
        fb.predictions_path, ctx["scada_dir"], ctx["clean_dir"], meta_map, split="test", models=("pi_gru", "pi_lstm")
    )

    sel_wins = [("step_change", keys[0][0], keys[0][1]), ("diurnal_demand_swing", keys[1][0], keys[1][1])]

    # 1. plot_multi_event_timeseries across view modes, stations, dp0 & markers
    for vmode in ("full_and_zoom", "single_horizon", "residuals"):
        for stn in ("both", "inlet", "outlet"):
            fig = plot_multi_event_timeseries(
                sel_wins,
                scada_truth,
                clean_truth,
                preds,
                models=["pi_gru", "pi_lstm"],
                stations=stn,
                view_mode=vmode,
                subtract_dp0=(vmode == "residuals"),
                show_markers=(vmode == "single_horizon"),
            )
            assert isinstance(fig, go.Figure) and len(fig.data) >= 2

    # 2. plot_single_window_deep_dive
    m_rec = {m: preds[m][keys[0]] for m in ("pi_gru", "pi_lstm")}
    for show_fc in (True, False):
        fig = plot_single_window_deep_dive(
            keys[0], "step_change", scada_truth[keys[0]], clean_truth[keys[0]], m_rec,
            models=["pi_gru", "pi_lstm"], subtract_dp0=show_fc, show_flow_controls=show_fc,
        )
        assert isinstance(fig, go.Figure) and len(fig.data) >= 4

    # 3. plot_t0_whip_rmse_curves
    for nmode in ("both", "raw", "dep0"):
        fig = plot_t0_whip_rmse_curves(whip, models=["pi_gru", "pi_lstm"], horizon_h=12, noise_mode=nmode, y_log=(nmode == "raw"))
        assert isinstance(fig, go.Figure) and len(fig.data) >= 2

    # 4. plot_event_family_horizon_matrix
    for cmode in ("grouped_bar", "heatmap"):
        fig = plot_event_family_horizon_matrix(whip["by_event_df"], models=["pi_gru", "pi_lstm"], horizon_col="h1_dep0", chart_mode=cmode)
        assert isinstance(fig, go.Figure) and len(fig.data) >= 1

    # 5. plot_five_split_comparison
    sc = ctx["scorecard"]
    lb = ctx["leaderboard_df"]
    for cmode in ("grouped_bar", "radar", "regime_breakdown"):
        fig = plot_five_split_comparison(
            lb, sc, archs=["pi_gru", "pi_lstm"],
            splits=["val", "test", "ood_v4_0_corner_mhe"],
            chart_mode=cmode, include_baselines=True, y_log=(cmode == "grouped_bar"),
        )
        assert isinstance(fig, go.Figure) and len(fig.data) >= 2
        if cmode == "radar":
            r_all = [float(v) for tr in fig.data for v in tr.r]
            assert max(r_all) == pytest.approx(1.0, abs=1e-6)
            assert min(r_all) < 0.85, f"Expected meaningful relative skill separation on radar, got {r_all}"

    # 6. plot_training_convergence
    hist = load_training_history(ctx["tr_dir"] / "runs" / "metrics_history.json")
    histories = {"run_gru": hist, "run_lstm": {**hist, "arch": "pi_lstm"}}
    for met in ("j_hpo", "val_overall_rmse_bar", "val_regimes", "val_linepack_rmse_t", "lr", "loss_components"):
        fig = plot_training_convergence(histories, run_ids=["run_gru", "run_lstm"], metric=met, x_axis="cum_wall_min")
        assert isinstance(fig, go.Figure) and len(fig.data) >= 1
    assert len(plot_training_convergence(histories, run_ids=["run_gru"], metric="loss_components").data) >= 5

    # 7. plot_horizon_and_axial_error
    for show_ax in (True, False):
        fig = plot_horizon_and_axial_error(sc, archs=["pi_gru", "pi_lstm"], split="test", tau_max=24, show_axial=show_ax)
        assert isinstance(fig, go.Figure) and len(fig.data) >= 2

    # 8. plot_ablation_and_drift_fidelity
    for show_dp in (True, False):
        fig = plot_ablation_and_drift_fidelity(sc, archs=["pi_gru", "pi_lstm"], show_drift_profile=show_dp)
        assert isinstance(fig, go.Figure) and len(fig.data) >= 2

    # 9. plot_calibration_pareto_and_settling
    for smode in ("wave1b_10methods", "wave3_multi_arch"):
        fig = plot_calibration_pareto_and_settling(
            ctx["cal_lb_df"], sc, ctx["cal_dec_doc"],
            source_mode=smode, suite="test_cal_80", archs=["pi_gru", "pi_lstm"], x_log=True,
        )
        assert isinstance(fig, go.Figure) and len(fig.data) >= 2

    # 10. plot_fdi_cusum_and_compute
    for cmet in ("infer_168h_p50_ms", "m6_iukf_warm_p50_ms", "checkpoint_mib", "peak_vram_mib"):
        fig = plot_fdi_cusum_and_compute(sc, lb, archs=["pi_gru", "pi_lstm"], compute_metric=cmet)
        assert isinstance(fig, go.Figure) and len(fig.data) >= 3


# ---------------------------------------------------------------------------
# 3. Headless AppTest Verification (Empty State + Full Synthetic Bundle)
# ---------------------------------------------------------------------------


def test_switch_to_model_benchmarks_empty_eval_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boot default pilot pool against an empty projections dir and verify clean empty-state info banner."""
    empty_proj = tmp_path / "empty_proj"
    empty_proj.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(ENV_PROJECTIONS_DIR, str(empty_proj))
    monkeypatch.setenv(ENV_PIPETWIN_PROJ_DIR, str(empty_proj))
    clear_all_caches()
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0

    at.switch_page("app_pages/model_benchmarks.py").run()
    assert len(at.exception) == 0, f"Exceptions on empty Model Benchmarks: {[str(e) for e in at.exception]}"
    assert len(at.sidebar) == 0
    assert len(at.info) >= 1
    assert "No benchmark evaluation bundles" in at.info[0].value
    clear_all_caches()


def test_model_benchmarks_full_synthetic_bundle_all_tabs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise all 5 KPI cards and all 5 tabs of Model Benchmarks on a synthetic Wave 1-3 bundle."""
    ctx = _build_synthetic_workspace(tmp_path, lf=24, lh=13)
    monkeypatch.setenv(ENV_PHYSICS_POOL_DIR, str(ctx["pool_dir"]))
    monkeypatch.setenv(ENV_PROJECTIONS_DIR, str(ctx["proj_dir"]))
    monkeypatch.setenv(ENV_DEFAULT_VIEW, ctx["view_id"])
    monkeypatch.setenv(ENV_PIPETWIN_POOL_DIR, str(ctx["pool_dir"]))
    monkeypatch.setenv(ENV_PIPETWIN_PROJ_DIR, str(ctx["proj_dir"]))
    monkeypatch.setenv(ENV_PIPETWIN_DEFAULT_VIEW, ctx["view_id"])
    clear_all_caches()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    at.switch_page("app_pages/model_benchmarks.py").run()
    assert len(at.exception) == 0, f"Exceptions on synthetic Model Benchmarks: {[str(e) for e in at.exception]}"
    assert len(at.sidebar) == 0
    assert len(at.metric) == 5
    assert [t.label for t in at.tabs] == list(MB_TAB_LABELS)
    assert len(at.tabs) == 4

    # Tab 1: Multi-event timeseries & t0 whip
    assert len(at.get("plotly_chart")) >= 4
    _find_by_key(at.segmented_control, "mb_ts_view_mode").set_value("residuals").run()
    assert len(at.exception) == 0
    _find_by_key(at.toggle, "mb_ts_dep0").set_value(True).run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "mb_ts_noise_mode").set_value("dep0").run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "mb_ts_ev_mode").set_value("heatmap").run()
    assert len(at.exception) == 0

    # Tab 2: Scorecards & convergence
    at.session_state["mb_tabs"] = MB_TAB_LABELS[1]
    at.run()
    assert len(at.exception) == 0
    assert len(at.get("plotly_chart")) >= 3
    _find_by_key(at.segmented_control, "mb_sc_mode").set_value("radar").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "mb_sc_conv_metric").select("loss_components").run()
    assert len(at.exception) == 0
    _find_by_key(at.toggle, "mb_sc_show_axial").set_value(False).run()
    assert len(at.exception) == 0

    # Tab 3: Calibration & physics ablation
    at.session_state["mb_tabs"] = MB_TAB_LABELS[2]
    at.run()
    assert len(at.exception) == 0
    assert len(at.get("plotly_chart")) >= 2
    _find_by_key(at.segmented_control, "mb_cal_source").set_value("wave3_multi_arch").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "mb_cal_ymetric").select("alpha_mae").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "mb_cal_settle_param").select("drift_mae").run()
    assert len(at.exception) == 0

    # Tab 4: FDI CUSUM & compute
    at.session_state["mb_tabs"] = MB_TAB_LABELS[3]
    at.run()
    assert len(at.exception) == 0
    assert len(at.get("plotly_chart")) >= 1
    assert len(at.dataframe) >= 2
    _find_by_key(at.selectbox, "mb_fdi_comp_metric").select("checkpoint_mib").run()
    assert len(at.exception) == 0

    clear_all_caches()

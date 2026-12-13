"""Tests for the 371-hour Real-SCADA Cold-Start Simulated Online Deployment Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
KAGGLE_LIB_DIR: Path = REPO_ROOT / "kaggle" / "lib"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

from pipetwin_train.calibration_bench.runner import load_frozen_surrogate
from pipetwin_train.data_loader import PipelineNormalizer, discover_projection_assets
from pipetwin_train.physics import DSTIReconstructor, TorchPVTTable
from pipetwin_train.scada_online_bench import (
    load_scada_371h_series,
    run_scada_371h_online_benchmark,
    simulate_online_deployment,
    slice_causal_window,
)


CKPT_PATH = (
    REPO_ROOT
    / "data"
    / "projections_prod"
    / "eval_runs"
    / "pipetwin-v4-1-train-pi-gru-v2-3"
    / "runs"
    / "checkpoint_best.pt"
)
PROJ_DIR = (
    REPO_ROOT
    / "data"
    / "projections_prod"
    / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada"
)
PVT_PATH = (
    REPO_ROOT / "dist_kaggle" / "prod8k_scada" / "gerg2008_pvt_50x50_33ec2b8c.npz"
)
SCADA_CSV = REPO_ROOT / "data" / "scada_transient_317h.csv"


def _require_prod_assets() -> None:
    for p in (CKPT_PATH, PROJ_DIR / "normalization.json", PVT_PATH, SCADA_CSV):
        if not p.exists():
            pytest.skip(f"Required local production asset missing: {p}")


def test_scada_unit_conversion_and_causal_quadrature(tmp_path: Path) -> None:
    """Verify barg->bar_abs, C->K conversions and strict backward-only quadrature causality."""
    scada = load_scada_371h_series(SCADA_CSV, quad_mode="trapezoidal")
    assert scada["n_rows"] == 371
    assert scada["X_full"].shape == (371, 6)
    assert scada["U_full"].shape == (371, 4)
    assert scada["P_full"].shape == (371, 2)

    raw = scada["raw"]
    assert np.isclose(scada["P_full"][0, 0], raw["P_in_barg"][0] + 1.01325, atol=1e-4)
    assert np.isclose(scada["P_full"][0, 1], raw["P_out_barg"][0] + 1.01325, atol=1e-4)
    assert np.isclose(scada["X_full"][0, 2], raw["T_in_C"][0] + 273.15, atol=1e-3)

    # Perturb CSV rows strictly at t > 60 h and verify X_full[:61], U_full[:61] are invariant
    import pandas as pd

    df = pd.read_csv(SCADA_CSV)
    df.loc[61:, "INLET Q"] = df.loc[61:, "INLET Q"] + 45.0
    df.loc[61:, "INLET P"] = df.loc[61:, "INLET P"] - 15.0
    df.loc[61:, "OUTLET T"] = df.loc[61:, "OUTLET T"] + 12.0
    pert_csv = tmp_path / "scada_perturbed.csv"
    df.to_csv(pert_csv, index=False)

    scada_pert = load_scada_371h_series(pert_csv, quad_mode="trapezoidal")
    np.testing.assert_array_equal(scada["X_full"][:61], scada_pert["X_full"][:61])
    np.testing.assert_array_equal(scada["U_full"][:61], scada_pert["U_full"][:61])
    np.testing.assert_array_equal(scada["P_full"][:61], scada_pert["P_full"][:61])

    # Cold-boot left-padding shape check
    w_pad = slice_causal_window(
        scada["X_full"], scada["U_full"], scada["P_full"], 0, 24, allow_cold_pad=True
    )
    assert w_pad["X_hist"].shape == (13, 6)
    assert w_pad["U_fut"].shape == (24, 4)


def test_strict_causality_future_perturbation_invariance() -> None:
    """Future plant pressure/flow corruption at t > 60h must never alter theta_hat(t <= 60h)."""
    _require_prod_assets()
    device = torch.device("cpu")
    assets = discover_projection_assets(projection_dir=PROJ_DIR, pvt_path=PVT_PATH)
    norm = PipelineNormalizer.from_json(assets["normalization_path"]).to(device)
    dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
    pvt = TorchPVTTable(assets["pvt_path"]).to(device)
    model, _ = load_frozen_surrogate(CKPT_PATH, norm, dsti, pvt, device)

    scada_orig = load_scada_371h_series(SCADA_CSV, quad_mode="trapezoidal")
    scada_pert = {
        **scada_orig,
        "X_full": scada_orig["X_full"].copy(),
        "U_full": scada_orig["U_full"].copy(),
        "P_full": scada_orig["P_full"].copy(),
    }
    # Inject massive corruption strictly after t = 60 h
    scada_pert["P_full"][61:, :] += 18.0
    scada_pert["X_full"][61:, 0] += 18.0
    scada_pert["X_full"][61:, 3] += 18.0
    scada_pert["U_full"][61:, 0] += 50.0

    # Trim horizon loop via n_rows = 62 (clock runs t_now = 12..60) vs full 371 rows
    sim_orig = simulate_online_deployment(
        model, norm, pvt, device, scada_orig, method_id="M6_iukf", recal_stride_h=12, verbose=False
    )
    sim_pert = simulate_online_deployment(
        model, norm, pvt, device, scada_pert, method_id="M6_iukf", recal_stride_h=12, verbose=False
    )

    ev_orig = [e for e in sim_orig["calibration_events"] if e["t_now_h"] <= 60]
    ev_pert = [e for e in sim_pert["calibration_events"] if e["t_now_h"] <= 60]
    assert len(ev_orig) == len(ev_pert) == 4  # t_now = 24, 36, 48, 60
    for eo, ep in zip(ev_orig, ev_pert):
        assert eo["t_now_h"] == ep["t_now_h"]
        assert eo["alpha_eps_hat"] == pytest.approx(ep["alpha_eps_hat"], abs=0.0)
        assert eo["k_c_hat"] == pytest.approx(ep["k_c_hat"], abs=0.0)
        assert eo["eps_drift_hat"] == pytest.approx(ep["eps_drift_hat"], abs=0.0)


def test_scada_371h_online_smoke_e2e(tmp_path: Path) -> None:
    """Run end-to-end smoke benchmark and verify convergence, FDI protection, and artifacts."""
    _require_prod_assets()
    scorecard = run_scada_371h_online_benchmark(
        checkpoint_path=CKPT_PATH,
        projection_dir=PROJ_DIR,
        pvt_path=PVT_PATH,
        scada_csv_path=SCADA_CSV,
        output_dir=tmp_path,
        smoke=True,
        make_plots=True,
        verbose=False,
    )

    uncal_rmse = scorecard["methods"]["uncalibrated_prior"]["rolling_168h"]["settled"]["overall"]["rmse"]
    m6_rmse = scorecard["methods"]["M6_iukf"]["rolling_168h"]["settled"]["overall"]["rmse"]
    orac_rmse = scorecard["methods"]["oracle_pde_theta"]["rolling_168h"]["settled"]["overall"]["rmse"]

    assert np.isfinite(uncal_rmse) and np.isfinite(m6_rmse) and np.isfinite(orac_rmse)
    assert m6_rmse < uncal_rmse * 0.6
    assert orac_rmse < 0.25

    # Step meter bias fault at t=168h must trigger burn-in FDI alarm and prevent drift corruption
    bias_det = scorecard["fdi_audit"]["scenarios"]["step_meter_bias"]["detectors"][
        "real_scada_burnin_calibrated"
    ]
    assert bias_det["alarm_triggered"] is True
    assert bias_det["alarm_t_h"] is not None and bias_det["alarm_t_h"] >= 168
    assert bias_det["max_theta_err_frozen"] < bias_det["max_theta_err_unfrozen"]

    # Check exported files
    for key in ("scorecard_json", "leaderboard_csv", "report_md", "timeline_m6_iukf_csv"):
        assert Path(scorecard["exported_paths"][key]).is_file()
    for fig_path in scorecard["exported_figures"].values():
        assert Path(fig_path).is_file()
        assert Path(fig_path).stat().st_size > 10_000

    loaded_json = json.loads(Path(scorecard["exported_paths"]["scorecard_json"]).read_text())
    assert loaded_json["schema_version"] == "sml-scada-371h-online-v1.0"

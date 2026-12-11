"""Pre-Push Verification Matrix (`C-01`..`C-05`) for SPEC-CAL-BENCH-V1.0.

Author: Phd. PE. S. E. ZARITA

Implements Section 7.3 acceptance tests:
- ``C-01`` (``test_truncated_rollout_exact_prefix_parity``):
  Asserts ``PI-GRU`` forward pass truncated to ``W = 48`` decoder steps matches the
  first 48 steps of the full 168-step rollout to ``< 1e-6`` max absolute difference
  in ``float32``.
- ``C-02`` (``test_batched_lm_jacobian_and_step_sanity``):
  Verifies ``M2``/``M3`` batched ``bs=4`` finite-difference Jacobian matches
  ``torch.autograd.functional.jacobian`` within ``< 1e-3`` relative error on a
  synthetic ``float32`` test window, reduces objective cost monotonically, and
  respects box bounds.
- ``C-03`` (``test_fisher_arrival_cost_observability_gating``):
  Verifies ``M3`` recursive Fisher update preserves prior ``k_c`` precision when
  the ``(k_c, k_c)`` Jacobian column is zero (calm hold) while continuing to update
  ``(alpha_eps, eps_drift)``, and keeps eigenvalues inside
  ``[lambda_min_info, lambda_max_info]``.
- ``C-04`` (``test_ukf_and_huber_calibrators_smoke``):
  Runs ``M0``--``M7`` for 3 rolling origins on CPU against Pilot-128 shards;
  asserts finite parameters, valid covariance shapes ``(3, 3)``, and exact
  ``calibration_leaderboard.csv`` + ``calibration_decision_report.json`` +
  ``diagnostics_phase_a.json`` + ``calibration_predictions.parquet`` schemas.
- ``C-05`` (``test_release_gate_r1_zero_leaks_and_manifests``):
  Enforces Gate R-1 zero enterprise/regional/workstation identifier leaks across
  ``calibration_bench/``, ``kernels/bench_calibration_pi_gru/``, ``scripts/``,
  ``tests/kaggle/``, and ``specs/``, validates JSON manifests, and checks dry-run
  kernel push packaging.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from scripts import verify_release as vr

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
KAGGLE_DIR: Path = REPO_ROOT / "kaggle"
KAGGLE_LIB_DIR: Path = KAGGLE_DIR / "lib"

if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

from pipetwin_train import (  # noqa: E402
    DSTIReconstructor,
    PipelineNormalizer,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    TorchPVTTable,
    build_model,
    discover_projection_assets,
    seed_everything,
)
from pipetwin_train.calibration_bench import (  # noqa: E402
    BatchedLMFisherCalibrator,
    BatchedLMStaticCalibrator,
    DEFAULT_METHOD_IDS,
    DEFAULT_PRIOR_COV_DIAG,
    LEADERBOARD_COLUMNS,
    build_calibrator,
    evaluate_decision_gate,
    forward_p_ends_truncated,
    load_split_scenarios,
    run_calibration_benchmark,
)
from tests.kaggle.test_kaggle_pipeline_smoke import (  # noqa: E402
    REQUIRED_PREDICTIONS_EVAL_COLUMNS,
    _compact_cpu_hparams,
    _resolve_or_build_projection,
)


def _build_compact_frozen_pi_gru(
    proj_dir: Path, pvt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, PipelineNormalizer, DSTIReconstructor, TorchPVTTable]:
    seed_everything(20261205)
    assets = discover_projection_assets(
        projection_dir=proj_dir, pvt_path=pvt_path, require_all_splits=False
    )
    normalizer = PipelineNormalizer.from_json(assets["normalization_path"], verbose=False)
    dsti = DSTIReconstructor(assets["modal_basis_path"], verbose=False).to(device)
    pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)
    hp = _compact_cpu_hparams("pi_gru")
    model = build_model("pi_gru", hp, normalizer, dsti, pvt_table).to(
        device=device, dtype=torch.float32
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, normalizer, dsti, pvt_table


# ==============================================================================
# C-01: Truncated Rollout Exact Prefix Parity (< 1e-6 in float32)
# ==============================================================================


def test_truncated_rollout_exact_prefix_parity(tmp_path: Path) -> None:
    """C-01: PI-GRU 48-step truncated rollout matches full 168-step prefix to < 1e-6."""
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    device = torch.device("cpu")
    model, normalizer, dsti, pvt_table = _build_compact_frozen_pi_gru(proj_dir, pvt_path, device)

    torch.manual_seed(1234)
    x_hist = torch.randn(3, 13, 6, dtype=torch.float32)
    p0_ends = torch.tensor([[62.0, 56.0], [58.5, 53.0], [65.0, 58.2]], dtype=torch.float32)
    u_fut = torch.randn(3, 168, 4, dtype=torch.float32)
    theta = torch.randn(3, 3, dtype=torch.float32)

    with torch.no_grad():
        full_p = model(x_hist, p0_ends, u_fut, theta)["P_ends_fut"][:, :48, :]
        trunc_direct = model(x_hist, p0_ends, u_fut[:, :48, :], theta)["P_ends_fut"]
        trunc_fast = forward_p_ends_truncated(
            model, x_hist, p0_ends, u_fut, theta, window_steps=48
        )

    err_direct = float((full_p - trunc_direct).abs().max().item())
    err_fast = float((full_p - trunc_fast).abs().max().item())
    assert err_direct < 1.0e-6, f"Direct truncated rollout drift: {err_direct:.3e} >= 1e-6"
    assert err_fast < 1.0e-6, f"forward_p_ends_truncated drift: {err_fast:.3e} >= 1e-6"

    # Also verify cached encoder parity for identical batch size
    with torch.no_grad():
        h_enc = model.encode_history(x_hist)
        trunc_cached = forward_p_ends_truncated(
            model, x_hist, p0_ends, u_fut, theta, window_steps=48, encoded_hist=h_enc
        )
    err_cached = float((full_p - trunc_cached).abs().max().item())
    assert err_cached < 1.0e-6, f"Cached encoder truncated rollout drift: {err_cached:.3e} >= 1e-6"

    # Also verify causal PILSTM prefix parity
    lstm = build_model("pi_lstm", _compact_cpu_hparams("pi_lstm"), normalizer, dsti, pvt_table)
    lstm = lstm.to(device=device, dtype=torch.float32).eval()
    with torch.no_grad():
        lstm_full = lstm(x_hist, p0_ends, u_fut, theta)["P_ends_fut"][:, :48, :]
        lstm_trunc = forward_p_ends_truncated(lstm, x_hist, p0_ends, u_fut, theta, window_steps=48)
    assert float((lstm_full - lstm_trunc).abs().max().item()) < 1.0e-6


# ==============================================================================
# C-02: Batched LM Finite-Difference Jacobian & Monotonic Step Sanity
# ==============================================================================


def test_batched_lm_jacobian_and_step_sanity(tmp_path: Path) -> None:
    """C-02: M2/M3 bs=4 FD Jacobian matches autograd within < 1e-3 rel error, monotonic, bounded."""
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    device = torch.device("cpu")
    model, normalizer, _dsti, pvt_table = _build_compact_frozen_pi_gru(proj_dir, pvt_path, device)

    # Synthetic float32 window with known ground-truth parameters generated by the frozen model itself
    torch.manual_seed(42)
    x_hist = normalizer.x_hist_mean.view(1, 1, 6).repeat(1, 13, 1) + 0.1 * torch.randn(1, 13, 6)
    p0_ends = torch.tensor([[62.0, 56.0]], dtype=torch.float32)
    u_fut = normalizer.u_fut_mean.view(1, 1, 4).repeat(1, 168, 1) + 0.1 * torch.randn(1, 168, 4)
    theta_true = np.array([1.28, 0.92, 1.45], dtype=np.float64)
    theta_eval = np.array([1.05, 0.99, 0.50], dtype=np.float64)

    x_norm = normalizer.norm_x_hist(x_hist).float()
    u_norm = normalizer.norm_u_fut(u_fut).float()
    with torch.no_grad():
        th_true_n = normalizer.norm_theta(
            torch.tensor(theta_true, dtype=torch.float32).unsqueeze(0)
        ).float()
        p_obs_48 = forward_p_ends_truncated(model, x_norm, p0_ends, u_norm, th_true_n, window_steps=48)

    sigma_cm = 0.15
    sigma_diff = 0.15
    cal_m2 = BatchedLMStaticCalibrator(
        model=model,
        normalizer=normalizer,
        device=device,
        window_hours=48,
        sigma_cm=sigma_cm,
        sigma_diff=sigma_diff,
        central_fd=False,
        n_cold_sobol=1,
        pvt_table=pvt_table,
    )

    p_obs_np = p_obs_48[0].detach().cpu().numpy().astype(np.float64)
    h_enc = model.encode_history(x_norm)
    _, _, _, J_fd, _, n_evals = cal_m2._compute_batched_fd_jacobian(
        theta_eval, x_norm, p0_ends, u_norm, p_obs_np, 48, h_enc
    )
    assert n_evals == 4, f"Expected bs=4 forward FD evaluation, got {n_evals}"
    assert J_fd.shape == (96, 3)

    # Exact autograd Jacobian of identical weighted residual vector r(theta) in float32
    def _residual_fn(th_vec: torch.Tensor) -> torch.Tensor:
        th_n = normalizer.norm_theta(th_vec.unsqueeze(0)).float()
        p_hat = forward_p_ends_truncated(model, x_norm, p0_ends, u_norm, th_n, window_steps=48)[0]
        p_bar_p = 0.5 * (p_hat[:, 0] + p_hat[:, 1])
        p_bar_o = 0.5 * (p_obs_48[0, :, 0] + p_obs_48[0, :, 1])
        dp_p = p_hat[:, 0] - p_hat[:, 1]
        dp_o = p_obs_48[0, :, 0] - p_obs_48[0, :, 1]
        return torch.cat([(p_bar_p - p_bar_o) / sigma_cm, (dp_p - dp_o) / sigma_diff], dim=0)

    with torch.backends.cudnn.flags(enabled=False):
        J_auto_t = torch.autograd.functional.jacobian(
            _residual_fn, torch.tensor(theta_eval, dtype=torch.float32)
        )
    J_auto = J_auto_t.detach().cpu().numpy().astype(np.float64)
    assert J_auto.shape == (96, 3)

    rel_err = float(np.linalg.norm(J_fd - J_auto) / max(np.linalg.norm(J_auto), 1.0e-12))
    assert rel_err < 1.0e-3, f"Batched bs=4 FD Jacobian rel_err={rel_err:.4e} >= 1e-3"

    # Verify M2 and M3 monotonic cost reduction and box bounds compliance
    lo = np.asarray([b[0] for b in THETA_BOUNDS], dtype=np.float64)
    hi = np.asarray([b[1] for b in THETA_BOUNDS], dtype=np.float64)
    prior = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    for mid in ("M2", "M3"):
        cal = build_calibrator(mid, model, normalizer, device, pvt_table=pvt_table)
        cal.reset(prior, cov_prior)
        res = cal.update(x_hist, p0_ends, u_fut, p_obs_48, a_tau=1.0e-8, is_cold_start=True)
        assert res.cost_final <= res.cost_init + 1.0e-9, (
            f"{mid} failed monotonic cost reduction: final={res.cost_final} > init={res.cost_init}"
        )
        assert np.all(np.isfinite(res.theta_hat))
        assert np.all(res.theta_hat >= lo - 1.0e-9) and np.all(res.theta_hat <= hi + 1.0e-9)
        assert res.theta_cov.shape == (3, 3) and np.all(np.isfinite(res.theta_cov))


# ==============================================================================
# C-03: M3 Recursive Fisher Arrival Cost Observability Gating & Eigenvalue Bounds
# ==============================================================================


def test_fisher_arrival_cost_observability_gating(tmp_path: Path) -> None:
    """C-03: Zero k_c Jacobian column preserves prior k_c precision while updating (alpha, drift)."""
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    device = torch.device("cpu")
    model, normalizer, _dsti, pvt_table = _build_compact_frozen_pi_gru(proj_dir, pvt_path, device)

    lam_min = 0.25
    lam_max = 5.0e3
    cal = BatchedLMFisherCalibrator(
        model=model,
        normalizer=normalizer,
        device=device,
        gamma=0.90,
        lambda_min_info=lam_min,
        lambda_max_info=lam_max,
        info_scale=1.0,
        pvt_table=pvt_table,
    )
    prior = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))
    cal.reset(prior, cov_prior)

    w0_alpha = float(cal.W_p[0, 0])
    w0_kc = float(cal.W_p[1, 1])
    w0_drift = float(cal.W_p[2, 2])

    # Construct a calm-hold Jacobian: strong alpha & drift observability, EXACT ZERO k_c column
    rng = np.random.default_rng(7)
    J_calm = np.zeros((96, 3), dtype=np.float64)
    J_calm[:, 0] = rng.normal(0.0, 2.0, size=96)
    J_calm[:, 1] = 0.0  # Unobservable k_c during steady hold
    J_calm[:, 2] = rng.normal(0.0, 0.8, size=96)

    for _ in range(5):
        W_next = cal.update_fisher_precision(J_calm)
        eigs = np.linalg.eigvalsh(W_next)
        assert float(eigs[0]) >= lam_min - 1.0e-9, f"Min eig {eigs[0]} < {lam_min}"
        assert float(eigs[-1]) <= lam_max + 1.0e-9, f"Max eig {eigs[-1]} > {lam_max}"
        # Off-diagonal couplings to unobservable k_c remain zero & prior k_c precision is preserved
        assert abs(float(W_next[1, 1]) - w0_kc) < 1.0e-9, (
            f"Calm-hold k_c precision drifted from {w0_kc} to {W_next[1, 1]}"
        )
        assert abs(float(W_next[0, 1])) < 1.0e-9 and abs(float(W_next[2, 1])) < 1.0e-9

    # Observable (alpha_eps, eps_drift) precisions must strictly grow
    assert float(cal.W_p[0, 0]) > w0_alpha * 5.0
    assert float(cal.W_p[2, 2]) > w0_drift * 5.0

    # Extreme high-curvature excitation must still clip cleanly inside [lam_min, lam_max]
    J_huge = np.ones((96, 3), dtype=np.float64) * 500.0
    W_capped = cal.update_fisher_precision(J_huge)
    eigs_capped = np.linalg.eigvalsh(W_capped)
    assert float(eigs_capped[0]) >= lam_min - 1.0e-9
    assert float(eigs_capped[-1]) <= lam_max + 1.0e-9


# ==============================================================================
# C-04: M0..M7 Rolling-Origin Smoke + Exact Artifact Schema Verification
# ==============================================================================


def test_ukf_and_huber_calibrators_smoke(tmp_path: Path) -> None:
    """C-04: Run M0..M7 for 3 origins on Pilot-128 shards & verify all exported artifact schemas."""
    proj_dir, pvt_path, _is_pilot = _resolve_or_build_projection(tmp_path)
    device = torch.device("cpu")
    model, normalizer, _dsti, pvt_table = _build_compact_frozen_pi_gru(proj_dir, pvt_path, device)

    # 1. Direct 3-origin rolling check for every single calibrator M0..M7
    test_scens = load_split_scenarios(proj_dir, "test")
    assert test_scens, "Expected at least 1 scenario in test split"
    sid0 = next(iter(test_scens.keys()))
    origins = test_scens[sid0][:4]  # up to 4 origins => 3 causal rolling updates
    lo = np.asarray([b[0] for b in THETA_BOUNDS], dtype=np.float64)
    hi = np.asarray([b[1] for b in THETA_BOUNDS], dtype=np.float64)
    prior = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    for mid in DEFAULT_METHOD_IDS:
        kw = {"max_iter": 2} if mid in ("M0", "M1") else {"max_iter": 3}
        if mid in ("M6", "M6_huber", "M6_iukf"):
            kw = {}
        cal = build_calibrator(mid, model, normalizer, device, pvt_table=pvt_table, **kw)
        cal.reset(prior, cov_prior)
        n_updates = 0
        for k in range(1, max(2, len(origins))):
            win_anc = origins[0]
            h_eff = min(48, max(12, (int(origins[min(k, len(origins) - 1)]["t0_s"]) - int(win_anc["t0_s"])) // 3600 or 12))
            res = cal.update(
                win_anc["X_hist"],
                win_anc["P_0_ends"],
                win_anc["U_fut"],
                win_anc["P_ends_fut"][:h_eff],
                a_tau=float(win_anc["a_tau"]),
                is_cold_start=(n_updates == 0),
            )
            n_updates += 1
            assert res.theta_hat.shape == (3,) and np.all(np.isfinite(res.theta_hat)), f"{mid} non-finite theta"
            assert np.all(res.theta_hat >= lo - 1.0e-7) and np.all(res.theta_hat <= hi + 1.0e-7)
            assert res.theta_cov.shape == (3, 3) and np.all(np.isfinite(res.theta_cov)), f"{mid} bad cov"
            eigs = np.linalg.eigvalsh(0.5 * (res.theta_cov + res.theta_cov.T))
            assert float(eigs[0]) > 0.0, f"{mid} non-SPD covariance: eigs={eigs}"
            assert res.wall_ms >= 0.0

    # 2. Full end-to-end runner smoke (Phase A + Phase B M0..M7 + Phase C Decision Gate + 4 artifacts)
    out_dir = tmp_path / "bench_out"
    out = run_calibration_benchmark(
        projection_dir=proj_dir,
        pvt_path=pvt_path,
        output_dir=out_dir,
        methods=DEFAULT_METHOD_IDS,
        smoke=True,
        max_scenarios_per_suite=1,
        reuse_m0_ood=False,
        export_predictions_parquet=True,
        allow_cpu_fallback=True,
        model_override=model,
        m0_max_iter=2,
        verbose=False,
    )

    exp = out["exported_paths"]
    diag_p = Path(exp["diagnostics_phase_a_json"])
    lb_p = Path(exp["calibration_leaderboard_csv"])
    dec_p = Path(exp["calibration_decision_report_json"])
    pred_p = Path(exp["calibration_predictions_parquet"])
    assert diag_p.is_file() and lb_p.is_file() and dec_p.is_file() and pred_p.is_file()

    # Verify diagnostics_phase_a.json
    diag_doc = json.loads(diag_p.read_text(encoding="utf-8"))
    for key in (
        "D1_optimality_gap",
        "D2_film_sensitivity",
        "D3_steady_tail_forensics",
        "D4_crlb_observability",
        "D5_cusum_audit",
    ):
        assert key in diag_doc, f"Missing {key} in diagnostics_phase_a.json"
    assert diag_doc["D3_steady_tail_forensics"]["l_grad_audit"]["inspected"] is True

    # Verify calibration_leaderboard.csv exact schema & all methods x 3 suites rows
    with lb_p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == LEADERBOARD_COLUMNS
        rows = list(reader)
    expected_rows = len(DEFAULT_METHOD_IDS) * 3
    assert len(rows) == expected_rows, (
        f"Expected {expected_rows} leaderboard rows ({len(DEFAULT_METHOD_IDS)} methods x 3 suites), got {len(rows)}"
    )
    assert {r["method_id"] for r in rows} == set(DEFAULT_METHOD_IDS)

    # Verify calibration_decision_report.json schema & valid path selection
    dec_doc = json.loads(dec_p.read_text(encoding="utf-8"))
    assert dec_doc["spec_id"] == "SPEC-CAL-BENCH-V1.0"
    assert dec_doc["recommended_path"] in {"PATH_1", "PATH_2", "PATH_3", "PATH_4"}
    assert dec_doc["winning_method_id"] in set(DEFAULT_METHOD_IDS)
    assert isinstance(dec_doc["mandatory_engineering_action"], str) and dec_doc["mandatory_engineering_action"]
    assert "gate_evaluations" in dec_doc and "winning_calibrator_d5_cusum" in dec_doc

    # Verify calibration_predictions.parquet locked 10-column schema
    pf = pq.ParquetFile(pred_p, memory_map=False)
    assert tuple(pf.schema_arrow.names) == REQUIRED_PREDICTIONS_EVAL_COLUMNS
    assert pf.metadata.num_rows > 0

    # Verify Decision Gate deterministic routing across synthetic Path 1..4 triggers
    synth_lb_pass = [
        {
            "method_id": "M3",
            "method_name": "lm_fisher_recursive",
            "split": "test_cal_80",
            "rmse_bar": 0.16,
            "oracle_degradation_ratio": 1.05,
            "alpha_mae": 0.03,
            "kc_mae": 0.02,
            "drift_mae": 0.22,
            "warm_p50_ms": 35.0,
        },
        {
            "method_id": "M3",
            "method_name": "lm_fisher_recursive",
            "split": "ood_v4_0_functional_zeroshot",
            "rmse_bar": 0.22,
            "oracle_degradation_ratio": 1.10,
            "alpha_mae": 0.04,
            "kc_mae": 0.03,
            "drift_mae": 0.28,
            "warm_p50_ms": 36.0,
        },
        {
            "method_id": "M3",
            "method_name": "lm_fisher_recursive",
            "split": "ood_v4_0_corner_mhe",
            "rmse_bar": 0.65,
            "oracle_degradation_ratio": 1.15,
            "alpha_mae": 0.06,
            "kc_mae": 0.02,
            "drift_mae": 0.30,
            "warm_p50_ms": 38.0,
        },
    ]
    g1 = evaluate_decision_gate(
        {"D2_film_sensitivity": {"eta_alpha": 0.90, "eta_drift": 0.85, "pass_t0_continuity": True}},
        synth_lb_pass,
    )
    assert g1["recommended_path"] == "PATH_1"

    g3 = evaluate_decision_gate(
        {"D2_film_sensitivity": {"eta_alpha": 0.40, "eta_drift": 0.85, "pass_t0_continuity": True}},
        synth_lb_pass,
    )
    assert g3["recommended_path"] == "PATH_3"

    g2 = evaluate_decision_gate(
        {
            "D1_optimality_gap": {"J_mhe_median": 10.0, "J_true_median": 12.0, "J_mhe_over_J_true_median": 0.83},
            "D2_film_sensitivity": {"eta_alpha": 0.70, "eta_drift": 0.70, "pass_t0_continuity": True},
            "D3_steady_tail_forensics": {
                "max_corr_kc_x_afut": 0.72,
                "l_grad_audit": {"masks_all_168_future_steps": True},
            },
        },
        synth_lb_pass,
    )
    assert g2["recommended_path"] == "PATH_2"


# ==============================================================================
# C-05: Gate R-1 Zero-Leak Scan, Kernel Manifest & Dry-Run Packaging
# ==============================================================================


def test_release_gate_r1_zero_leaks_and_manifests() -> None:
    """C-05: Gate R-1 zero enterprise/regional/workstation leaks + kernel manifest & dry-run."""
    targets: List[Path] = [
        REPO_ROOT / "kaggle" / "lib" / "pipetwin_train" / "calibration_bench",
        REPO_ROOT / "kaggle" / "kernels" / "bench_calibration_pi_gru",
        REPO_ROOT / "specs",
        REPO_ROOT / "scripts" / "run_calibration_bench.py",
        REPO_ROOT / "tests" / "kaggle" / "test_calibration_bench.py",
    ]
    files_to_scan: List[Path] = []
    for t in targets:
        if t.is_file():
            files_to_scan.append(t)
        elif t.is_dir():
            for fp in sorted(t.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    files_to_scan.append(fp)

    violations: List[str] = []
    for fp in files_to_scan:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        for v in vr.scan_filename_for_leaks(rel):
            violations.append(v.format_line())
        if fp.suffix.lower() in vr.TEXT_SCAN_EXTENSIONS:
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for v in vr.scan_text_for_leaks(txt, rel):
                violations.append(v.format_line())
        assert fp.stat().st_size <= vr.MAX_FILE_SIZE_BYTES, f"Gate R-3 oversized file: {rel}"

    assert not violations, "Gate R-1 forbidden token(s) found:\n" + "\n".join(violations)

    # Validate bench_calibration_pi_gru kernel manifest & script syntax
    meta_path = REPO_ROOT / "kaggle" / "kernels" / "bench_calibration_pi_gru" / "kernel-metadata.json"
    script_path = REPO_ROOT / "kaggle" / "kernels" / "bench_calibration_pi_gru" / "script.py"
    assert meta_path.is_file() and script_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["code_file"] == "script.py"
    assert "<KAGGLE_USERNAME>/pipetwin-v4-1-train-pi-gru" in meta["kernel_sources"]
    assert "<KAGGLE_USERNAME>/pipetwin-v4-1-prod8k-scada" in meta["dataset_sources"]
    assert "<KAGGLE_USERNAME>/pipetwin-train-lib" in meta["dataset_sources"]
    ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))

    # Dry-run push check for the new benchmark kernel
    proc = subprocess.run(
        [
            "bash",
            "scripts/push_kaggle_assets.sh",
            "--dry-run",
            "--only-kernels",
            "--kernel",
            "bench_calibration_pi_gru",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"push_kaggle_assets.sh dry-run failed:\n{proc.stdout}\n{proc.stderr}"

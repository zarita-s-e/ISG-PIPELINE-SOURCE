"""Pre-Push Verification Matrix (`R-07`..`R-12`) for SPEC-PIPETWIN-V2.3-FINAL (`pipetwin_train v2.4.0`).

Author: Phd. PE. S. E. ZARITA

Implements Section 5 acceptance tests:
- ``R-07`` (``test_barotropic_mass_skip_exact_eta_drift_and_parity``):
  Across all 4 architectures (``PIGRU``, ``PILSTM``, ``FNOFiLM``,
  ``PipelineTransformer``), verifies ``eta_drift in [0.92, 1.08]`` at BOTH
  ``48 h`` and ``168 h`` (with ``barotropic_mass_skip=True``), ``48``-step
  truncated rollout matches ``168``-step prefix to ``< 1e-6``, and
  ``TorchPVTTable`` compressibility runs strictly in ``float32`` under autocast
  (``torch.amp.autocast("cpu", dtype=torch.bfloat16)``) with zero NaN/Inf.
- ``R-08`` (``test_hist_dp_jitter_and_dropout_train_only``):
  Asserts ``DEFAULT_HIST_FLOW_DROP_PROB == 0.45`` and
  ``DEFAULT_HIST_DP_JITTER_STD == 0.05`` are active in ``.train()`` (modifying
  ``X_hist`` flow channels and ``P_in - P_out``, leaving ``P_0_ends`` and
  temperatures untouched) and strictly a no-op in ``.eval()`` (``0.0`` diff).
- ``R-09`` (``test_m6_iukf_convergence_and_latency``):
  Runs ``M6_iukf`` (``3`` iterations + Haaland warm start) on synthetic corner
  windows with non-nominal roughness & drift; asserts strictly lower
  ``alpha_mae`` than 1-pass ``M6_huber``, ``100%`` convergence, SPD covariance,
  and ``< 150 ms`` CPU latency.
- ``R-10`` (``test_dual_timescale_cusum_low_far_and_temp_tpr``):
  Runs dual-timescale AR(1)-CUSUM (``h = 6.75``) + ``24 h`` EWMA
  (``ewma_lambda = 0.08``, calibrated at ``99.9th`` percentile on clean ``val``
  AR(1) windows) on synthetic AR(1) (``rho_1 = 0.90``) clean data + slow
  ``0.01 bar/h`` drift; asserts ``FAR / 30 days <= 0.40`` and ``TPR >= 98%``.
- ``R-11`` (``test_final_multi_arch_viz_and_latex_export_smoke``):
  Runs ``benchmark_viz.generate_final_benchmark_artifacts`` on mock 4-arch
  artifacts; verifies all 6 ``fig01``..``fig06`` files (``.png`` + ``.pdf``),
  all 5 ``latex_tables/*.tex`` files (``booktabs``), ``master_leaderboard.csv``,
  ``master_scorecard.json``, ``master_predictions.parquet``,
  ``structured_logs/events.jsonl``, ``structured_logs/run_manifest.json``, and
  ``structured_logs/sha256_manifest.txt`` with verified SHA-256 digests.
- ``R-12`` (``test_release_gates_r1_r3_v2_3``):
  Asserts ``pipetwin_train.__version__ == "2.4.0"``, validates
  ``specs/spec_pipetwin_v2_3_final.md`` and ``specs/README.md``, and runs
  Gate R-1 (``0`` leaks) and Gate R-3 (``0`` broken Markdown links, size caps,
  valid notebooks/scripts).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from eda_studio.io_layer import load_eval_predictions_table
from scripts import verify_release as vr

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
KAGGLE_DIR: Path = REPO_ROOT / "kaggle"
KAGGLE_LIB_DIR: Path = KAGGLE_DIR / "lib"

if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

import pipetwin_train  # noqa: E402
from pipetwin_train import (  # noqa: E402
    DEFAULT_BAROTROPIC_MASS_SKIP,
    DEFAULT_HIST_DP_JITTER_STD,
    DEFAULT_HIST_FLOW_DROP_PROB,
    DSTIReconstructor,
    FORECAST_L_F,
    N_INTERIOR_MODES,
    N_NODES,
    N_SEGMENTS,
    PREDICTIONS_EVAL_SCHEMA,
    PipelineNormalizer,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    TorchPVTTable,
    TwoLayerCUSUM,
    benchmark_viz,
    build_calibrator,
    build_model,
    discover_projection_assets,
    forward_p_ends_truncated,
    seed_everything,
)
from pipetwin_train.calibration_bench import (  # noqa: E402
    DEFAULT_PRIOR_COV_DIAG,
    run_d2_film_sensitivity_audit,
)
from pipetwin_train.data_loader import (  # noqa: E402
    PIPELINE_DIAMETER_M,
    PIPELINE_GRAVITY_M_S2,
    PIPELINE_LENGTH_M,
    PIPELINE_ROUGHNESS_M,
)
from tests.kaggle.test_kaggle_pipeline_smoke import (  # noqa: E402
    REQUIRED_PREDICTIONS_EVAL_COLUMNS,
    _compact_cpu_hparams,
    _resolve_or_build_projection,
)

ALL_ARCHS: Tuple[str, ...] = ("pi_gru", "pi_lstm", "fno_film", "transformer")


def _load_core_modules(
    tmp_path: Path,
) -> tuple[Path, Path, PipelineNormalizer, DSTIReconstructor, TorchPVTTable]:
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    assets = discover_projection_assets(
        projection_dir=proj_dir, pvt_path=pvt_path, require_all_splits=False
    )
    normalizer = PipelineNormalizer.from_json(assets["normalization_path"], verbose=False)
    dsti = DSTIReconstructor(assets["modal_basis_path"], verbose=False)
    pvt_table = TorchPVTTable(assets["pvt_path"])
    return proj_dir, pvt_path, normalizer, dsti, pvt_table


# ==============================================================================
# R-07: Exact Analytical Barotropic Mass-Skip (eta_drift, Truncated Parity, f32)
# ==============================================================================


def test_barotropic_mass_skip_exact_eta_drift_and_parity(tmp_path: Path) -> None:
    """R-07: eta_drift in [0.92, 1.08] at 48h & 168h, <1e-6 48h/168h parity, float32 PVT safety."""
    assert DEFAULT_BAROTROPIC_MASS_SKIP is True
    proj_dir, _pvt, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)
    device = torch.device("cpu")

    torch.manual_seed(20261211)
    B = 3
    x_phys = normalizer.x_hist_mean.view(1, 1, 6).repeat(B, 13, 1) + 0.3 * torch.randn(B, 13, 6)
    u_phys = normalizer.u_fut_mean.view(1, 1, 4).repeat(B, FORECAST_L_F, 1) + 0.3 * torch.randn(
        B, FORECAST_L_F, 4
    )
    p0_ends = torch.tensor([[62.0, 56.0], [59.5, 53.2], [65.1, 58.0]], dtype=torch.float32)
    th_phys = torch.tensor(
        [[1.15, 0.95, 0.80], [0.85, 1.05, -0.60], [1.35, 0.90, 1.40]],
        dtype=torch.float32,
    )

    x_norm = normalizer.norm_x_hist(x_phys).float()
    u_norm = normalizer.norm_u_fut(u_phys).float()
    th_norm = normalizer.norm_theta(th_phys).float()

    for arch in ALL_ARCHS:
        seed_everything(20261211)
        hp = _compact_cpu_hparams(arch)
        hp["barotropic_mass_skip"] = True
        hp["hist_flow_drop_prob"] = 0.45
        hp["hist_dp_jitter_std"] = 0.05
        model = build_model(arch, hp, normalizer, dsti, pvt_table).to(device=device, dtype=torch.float32)
        model.eval()
        assert model.barotropic_mass_skip is True

        # 1. Verify D-2 eta_drift in [0.92, 1.08] at BOTH 48 h and 168 h
        d2_48 = run_d2_film_sensitivity_audit(
            model, normalizer, pvt_table, device, proj_dir, n_windows=6, window_hours=48
        )
        eta_48 = float(d2_48["eta_drift"])
        eta_168 = float(d2_48["eta_drift_168h"])
        assert 0.92 <= eta_48 <= 1.08, f"[{arch}] 48h eta_drift={eta_48:.4f} outside [0.92, 1.08]"
        assert 0.92 <= eta_168 <= 1.08, f"[{arch}] 168h eta_drift={eta_168:.4f} outside [0.92, 1.08]"
        assert d2_48["t0_continuity_audit"].get("model_barotropic_mass_skip") is True
        assert "drift_horizon_profile" in d2_48

        # 2. Verify 48-step truncated rollout matches 168-step prefix to < 1e-6
        with torch.no_grad():
            full_out = model(x_norm, p0_ends, u_norm, th_norm)
            full_prefix = full_out["P_ends_fut"][:, :48, :]
            trunc_fast = forward_p_ends_truncated(
                model, x_norm, p0_ends, u_norm, th_norm, window_steps=48
            )
            trunc_fp = model.forward_p_ends(x_norm, p0_ends, u_norm, th_norm, window_steps=48)
            diff_fast = float((full_prefix - trunc_fast).abs().max().item())
            diff_fp = float((full_prefix - trunc_fp).abs().max().item())
        assert diff_fast < 1.0e-6, f"[{arch}] forward_p_ends_truncated prefix diff={diff_fast:.3e}"
        assert diff_fp < 1.0e-6, f"[{arch}] forward_p_ends(window_steps=48) diff={diff_fp:.3e}"

        # 3. Verify TorchPVTTable compressibility inside _compute_barotropic_skip and decoders run
        #    strictly in float32 under AMP autocast (bfloat16 & float16) with zero NaN/Inf and live k_c grad.
        th_req = th_norm.detach().clone().requires_grad_(True)
        for amp_dtype in (torch.bfloat16, torch.float16):
            with torch.amp.autocast("cpu", dtype=amp_dtype):
                dp_baro_amp = model._compute_barotropic_skip(p0_ends, u_norm, th_req)
                feat_dummy = torch.randn(B, FORECAST_L_F, model.feat_dim, dtype=amp_dtype)
                dec_amp = model.decode_p_ends(
                    feat_dummy, p0_ends, th_req, d_p_baro=dp_baro_amp
                )
                out_dec_amp = model._decode_outputs(
                    feat_dummy, p0_ends, th_req, d_p_baro=dp_baro_amp
                )
                if arch != "pi_lstm":
                    # PyTorch CPU oneDNN nn.LSTM does not support fp16/bf16 primitives on CPU;
                    # CUDA cuDNN handles fp16 LSTM in training, while barotropic skip & decoders are tested for all 4.
                    out_full_amp = model(x_norm, p0_ends, u_norm, th_req)
                    assert out_full_amp["P_ends_fut"].dtype == torch.float32
                    assert bool(torch.isfinite(out_full_amp["P_ends_fut"]).all().item())
            assert dp_baro_amp.dtype == torch.float32, f"[{arch}] dP_baro dtype={dp_baro_amp.dtype}"
            assert dec_amp.dtype == torch.float32, f"[{arch}] decode_p_ends dtype={dec_amp.dtype}"
            assert out_dec_amp["P_ends_fut"].dtype == torch.float32
            assert out_dec_amp["P_nodes_fut"].dtype == torch.float32
            assert dp_baro_amp.shape == (B, FORECAST_L_F, 1)
            assert bool(torch.isfinite(dp_baro_amp).all().item()), f"[{arch}] Non-finite dP_baro under {amp_dtype}"
            assert bool(torch.isfinite(dec_amp).all().item())
            assert bool(torch.isfinite(out_dec_amp["P_ends_fut"]).all().item())

        # Verify parity between AMP autocast and clean float32 execution
        with torch.no_grad():
            dp_baro_f32 = model._compute_barotropic_skip(p0_ends, u_norm, th_norm)
        amp_diff = float((dp_baro_amp.detach() - dp_baro_f32).abs().max().item())
        assert amp_diff < 1.0e-5, f"[{arch}] AMP vs float32 dP_baro diff={amp_diff:.3e}"

        # Verify k_c autograd flows cleanly through _compute_barotropic_skip (for L_grad)
        (g_kc,) = torch.autograd.grad(dp_baro_amp.abs().sum(), th_req)
        assert bool(torch.isfinite(g_kc[:, 1]).all().item())
        assert float(g_kc[:, 1].abs().max().item()) > 1.0e-6


# ==============================================================================
# R-08: Train-Only X_hist Flow Dropout (0.45) & dP Jitter (0.05)
# ==============================================================================


def test_hist_dp_jitter_and_dropout_train_only(tmp_path: Path) -> None:
    """R-08: DEFAULT_HIST_FLOW_DROP_PROB=0.45 & DEFAULT_HIST_DP_JITTER_STD=0.05 in train() only."""
    assert DEFAULT_HIST_FLOW_DROP_PROB == pytest.approx(0.45)
    assert DEFAULT_HIST_DP_JITTER_STD == pytest.approx(0.05)

    _proj, _pvt, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)
    seed_everything(20261211)
    hp = _compact_cpu_hparams("pi_gru")
    hp["dropout"] = 0.0
    model = build_model("pi_gru", hp, normalizer, dsti, pvt_table).float()
    assert model.hist_flow_drop_prob == pytest.approx(0.45)
    assert model.hist_dp_jitter_std == pytest.approx(0.05)

    B = 512
    x_phys = normalizer.x_hist_mean.view(1, 1, 6).repeat(B, 13, 1)
    # Enforce clear non-zero dP = P_in - P_out = 6.0 bar and non-zero normalized flows
    x_phys[:, :, 0] = 62.0
    x_phys[:, :, 3] = 56.0
    x_phys[:, :, 1] = normalizer.x_hist_mean[1] + 1.25 * normalizer.x_hist_std[1]
    x_phys[:, :, 4] = normalizer.x_hist_mean[4] + 1.25 * normalizer.x_hist_std[4]
    x_norm = normalizer.norm_x_hist(x_phys).float()

    p0_ends = torch.tensor([[62.0, 56.0]], dtype=torch.float32).repeat(4, 1)
    p0_orig = p0_ends.clone()
    u_norm = torch.randn(4, FORECAST_L_F, 4, dtype=torch.float32)
    th_norm = torch.randn(4, 3, dtype=torch.float32)

    # 1. Strictly no-op in .eval() mode (0.0 diff)
    model.eval()
    with torch.no_grad():
        x_eval_drop = model._apply_hist_flow_dropout(x_norm)
        x_eval_jit = model._apply_hist_dp_jitter(x_norm)
        x_eval_prep = model._prepare_x_hist(x_norm, th_norm[:1].expand(B, -1))
        x_eval_deb = model._debias_x_hist(x_norm, th_norm[:1].expand(B, -1))
        assert float((x_eval_drop - x_norm).abs().max().item()) == 0.0
        assert float((x_eval_jit - x_norm).abs().max().item()) == 0.0
        assert float((x_eval_prep - x_eval_deb).abs().max().item()) == 0.0

        p_e1 = model(x_norm[:4], p0_ends, u_norm, th_norm)["P_ends_fut"]
        p_e2 = model(x_norm[:4], p0_ends, u_norm, th_norm)["P_ends_fut"]
        assert float((p_e1 - p_e2).abs().max().item()) == 0.0

    # 2. Active in .train() mode: dP jitter modifies P_in & P_out symmetrically, keeps flows/T/P_0_ends intact
    model.train()
    torch.manual_seed(4242)
    x_jit = model._apply_hist_dp_jitter(x_norm)
    for ch in (1, 2, 4, 5):
        assert float((x_jit[:, :, ch] - x_norm[:, :, ch]).abs().max().item()) == 0.0, (
            f"dP jitter unexpectedly modified channel {ch}"
        )
    p_in_jit = x_jit[:, :, 0] * normalizer.x_hist_std[0] + normalizer.x_hist_mean[0]
    p_out_jit = x_jit[:, :, 3] * normalizer.x_hist_std[3] + normalizer.x_hist_mean[3]
    dp_jit = p_in_jit - p_out_jit
    p_mean_jit = 0.5 * (p_in_jit + p_out_jit)
    # Jitter must shift dP across samples while preserving P_mean = 59.0 bar
    assert float((dp_jit - 6.0).abs().std().item()) > 0.05
    assert float((p_mean_jit - 59.0).abs().max().item()) < 1.0e-4

    # 3. Active in .train() mode: flow dropout masks channels (1, 4) together at ~0.45
    torch.manual_seed(9090)
    x_drop = model._apply_hist_flow_dropout(x_norm)
    for ch in (0, 2, 3, 5):
        assert float((x_drop[:, :, ch] - x_norm[:, :, ch]).abs().max().item()) == 0.0
    dropped_in = x_drop[:, :, 1].abs().max(dim=1).values == 0.0
    dropped_out = x_drop[:, :, 4].abs().max(dim=1).values == 0.0
    assert torch.equal(dropped_in, dropped_out)
    drop_rate = float(dropped_in.float().mean().item())
    assert 0.35 <= drop_rate <= 0.55, f"Expected ~0.45 flow dropout rate, got {drop_rate:.3f}"

    # Verify forward() in .train() never mutates P_0_ends
    _ = model(x_norm[:4], p0_ends, u_norm, th_norm)
    assert torch.equal(p0_ends, p0_orig)


# ==============================================================================
# R-09: Iterated Huber-UKF (M6_iukf) Convergence, Accuracy & <150 ms CPU Latency
# ==============================================================================


def _haaland_dp_drop_bar(
    m_kg_s: torch.Tensor,
    alpha_eps: float,
    rho_kg_m3: float = 42.0,
    mu_pa_s: float = 1.2e-5,
) -> torch.Tensor:
    """Analytical steady Darcy-Weisbach/Haaland friction + hydrostatic drop [bar]."""
    area = math.pi * (PIPELINE_DIAMETER_M ** 2) / 4.0
    eps_d = alpha_eps * (PIPELINE_ROUGHNESS_M / PIPELINE_DIAMETER_M)
    re = torch.clamp(m_kg_s.abs() * PIPELINE_DIAMETER_M / (area * mu_pa_s), min=4000.0)
    inv_sqrt_f = -1.8 * torch.log10((eps_d / 3.7) ** 1.11 + 6.9 / re)
    f_d = 1.0 / (inv_sqrt_f ** 2)
    dp_fric = (
        f_d
        * (PIPELINE_LENGTH_M / (2.0 * PIPELINE_DIAMETER_M))
        * (m_kg_s * m_kg_s.abs() / (rho_kg_m3 * area * area))
        / 1.0e5
    )
    dp_grav = (rho_kg_m3 * 9.80665 * 289.0) / 1.0e5
    return dp_fric + dp_grav


def test_m6_iukf_convergence_and_latency(tmp_path: Path) -> None:
    """R-09: M6_iukf (3 iters + Haaland warm start) beats M6_huber alpha_mae, 100% conv, SPD, <150ms."""
    _proj, _pvt, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)
    device = torch.device("cpu")
    seed_everything(20261211)

    hp = _compact_cpu_hparams("pi_gru")
    hp["dropout"] = 0.0
    hp["hist_flow_drop_prob"] = 0.0
    hp["hist_dp_jitter_std"] = 0.0
    model = build_model("pi_gru", hp, normalizer, dsti, pvt_table).to(device=device, dtype=torch.float32)

    # Lightly condition the compact model on 4 synthetic Haaland + barotropic corner windows
    # (~15 Adam steps, < 0.3s CPU) so surrogate sensitivities align with physical Haaland & EOS.
    torch.manual_seed(111)
    base_x = normalizer.x_hist_mean.view(1, 1, 6).repeat(4, 13, 1)
    base_u = normalizer.u_fut_mean.view(1, 1, 4).repeat(4, FORECAST_L_F, 1)
    flows = torch.tensor([110.0, 125.0, 135.0, 120.0], dtype=torch.float32).view(4, 1)
    base_x[:, :, 1] = flows
    base_x[:, :, 4] = flows
    base_u[:, :, 0] = flows
    base_u[:, :, 2] = flows
    train_th = torch.tensor(
        [
            [0.75, 0.90, -1.5],
            [1.10, 0.98, 0.5],
            [1.45, 0.92, 1.8],
            [1.70, 1.05, -0.8],
        ],
        dtype=torch.float32,
    )
    p0_train = torch.tensor(
        [[62.0, 58.0], [63.0, 56.5], [64.0, 54.0], [65.0, 55.5]],
        dtype=torch.float32,
    )
    target_p_train = torch.zeros(4, 48, 2, dtype=torch.float32)
    for idx in range(4):
        dp_h = _haaland_dp_drop_bar(base_u[idx : idx + 1, :48, 0], float(train_th[idx, 0]))
        p_in = p0_train[idx, 0].view(1, 1) - 0.008 * float(train_th[idx, 2]) * torch.arange(
            1, 49, dtype=torch.float32
        ).view(1, 48)
        target_p_train[idx, :, 0] = p_in[0]
        target_p_train[idx, :, 1] = p_in[0] - dp_h[0]

    opt = torch.optim.Adam(model.parameters(), lr=5.0e-3)
    model.train()
    x_tr_n = normalizer.norm_x_hist(base_x).float()
    u_tr_n = normalizer.norm_u_fut(base_u).float()
    th_tr_n = normalizer.norm_theta(train_th).float()
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        p_pred = model.forward_p_ends(x_tr_n, p0_train, u_tr_n, th_tr_n, window_steps=48)
        loss = torch.nn.functional.mse_loss(p_pred, target_p_train)
        loss.backward()
        opt.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Evaluate M6_iukf vs M6_huber on 4 corner windows with non-nominal roughness & drift
    corner_thetas = [
        np.array([1.52, 0.89, 1.95], dtype=np.float64),
        np.array([0.78, 1.04, -1.75], dtype=np.float64),
        np.array([1.62, 0.93, 1.40], dtype=np.float64),
        np.array([0.82, 0.91, -1.35], dtype=np.float64),
    ]
    theta_init = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_init = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    cal_huber = build_calibrator(
        "M6_huber", model, normalizer, device, pvt_table=pvt_table, window_hours=48, huber_delta=2.0
    )
    cal_iukf = build_calibrator(
        "M6_iukf", model, normalizer, device, pvt_table=pvt_table, window_hours=48, huber_delta=2.0
    )

    # Warm up CPU kernels and pin single-thread PyTorch pool so OS thread-thrashing
    # does not distort small-tensor latency on multi-core hosts.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x_w = base_x[0:1]
        p0_w = p0_train[0:1]
        u_w = base_u[0:1]
        with torch.no_grad():
            p_w = forward_p_ends_truncated(
                model,
                normalizer.norm_x_hist(x_w).float(),
                p0_w,
                normalizer.norm_u_fut(u_w).float(),
                normalizer.norm_theta(torch.tensor(theta_init, dtype=torch.float32).unsqueeze(0)).float(),
                window_steps=48,
            )
        cal_iukf.reset(theta_init, cov_init)
        _ = cal_iukf.update(x_w, p0_w, u_w, p_w, a_tau=1.0e-7, is_cold_start=True)

        err_huber: List[float] = []
        err_iukf: List[float] = []
        latencies_ms: List[float] = []

        for idx, th_true in enumerate(corner_thetas):
            x_c = normalizer.x_hist_mean.view(1, 1, 6).repeat(1, 13, 1)
            u_c = normalizer.u_fut_mean.view(1, 1, 4).repeat(1, FORECAST_L_F, 1)
            m_val = 128.0 + 4.0 * idx
            x_c[:, :, 1] = m_val
            x_c[:, :, 4] = m_val
            u_c[:, :, 0] = m_val
            u_c[:, :, 2] = m_val
            p0_c = torch.tensor([[64.0, 56.0]], dtype=torch.float32)

            with torch.no_grad():
                p_obs = forward_p_ends_truncated(
                    model,
                    normalizer.norm_x_hist(x_c).float(),
                    p0_c,
                    normalizer.norm_u_fut(u_c).float(),
                    normalizer.norm_theta(torch.tensor(th_true, dtype=torch.float32).unsqueeze(0)).float(),
                    window_steps=48,
                )

            cal_huber.reset(theta_init, cov_init)
            cal_iukf.reset(theta_init, cov_init)
            r_hub = cal_huber.update(x_c, p0_c, u_c, p_obs, a_tau=1.0e-7, is_cold_start=True)
            r_iukf = cal_iukf.update(x_c, p0_c, u_c, p_obs, a_tau=1.0e-7, is_cold_start=True)

            assert r_iukf.converged is True, f"M6_iukf failed to converge on corner {idx}"
            assert 1 <= r_iukf.n_forward_passes <= 3
            eigs = np.linalg.eigvalsh(0.5 * (r_iukf.theta_cov + r_iukf.theta_cov.T))
            assert float(eigs[0]) > 0.0, f"M6_iukf covariance not SPD: {eigs}"
            assert r_iukf.wall_ms < 500.0, f"M6_iukf CPU latency spike={r_iukf.wall_ms:.1f}ms >= 500ms"

            err_huber.append(abs(float(r_hub.theta_hat[0]) - float(th_true[0])))
            err_iukf.append(abs(float(r_iukf.theta_hat[0]) - float(th_true[0])))
            latencies_ms.append(float(r_iukf.wall_ms))
    finally:
        torch.set_num_threads(prev_threads)

    p50_ms = float(np.median(latencies_ms))
    assert p50_ms < 150.0, f"M6_iukf median CPU latency={p50_ms:.1f}ms >= 150ms (all={latencies_ms})"

    alpha_mae_huber = float(np.mean(err_huber))
    alpha_mae_iukf = float(np.mean(err_iukf))
    assert alpha_mae_iukf < alpha_mae_huber, (
        f"Expected M6_iukf alpha_mae ({alpha_mae_iukf:.4f}) < M6_huber ({alpha_mae_huber:.4f})"
    )


# ==============================================================================
# R-10: Dual-Timescale AR(1)-CUSUM (h=6.75) + 24h EWMA Low FAR & Drift TPR
# ==============================================================================


def test_dual_timescale_cusum_low_far_and_temp_tpr() -> None:
    """R-10: AR(1)-CUSUM (h=6.75) + 24h EWMA (lam=0.08, q=0.999) -> FAR/30d<=0.40 & TPR>=98%."""
    rng = np.random.default_rng(20261211)
    rho_true = 0.90
    sigma_eta = 0.02
    n_val = 120
    n_test = 120
    win_h = 48

    def _sim_ar1(n_series: int) -> tuple[List[np.ndarray], List[np.ndarray]]:
        cm_list: List[np.ndarray] = []
        df_list: List[np.ndarray] = []
        stat_std = sigma_eta / math.sqrt(1.0 - rho_true ** 2)
        for _ in range(n_series):
            e_cm = np.empty(win_h, dtype=np.float64)
            e_df = np.empty(win_h, dtype=np.float64)
            e_cm[0] = rng.normal(0.0, stat_std)
            e_df[0] = rng.normal(0.0, stat_std)
            for t in range(1, win_h):
                e_cm[t] = rho_true * e_cm[t - 1] + rng.normal(0.0, sigma_eta)
                e_df[t] = rho_true * e_df[t - 1] + rng.normal(0.0, sigma_eta)
            cm_list.append(e_cm)
            df_list.append(e_df)
        return cm_list, df_list

    val_cm, val_df = _sim_ar1(n_val)
    test_cm, test_df = _sim_ar1(n_test)

    cusum = TwoLayerCUSUM(
        k_slack=0.75,
        h_cm=6.75,
        h_diff=6.75,
        ar1_prewhiten=True,
        enable_ewma=True,
        ewma_lambda=0.08,
        ewma_quantile=0.999,
    ).calibrate(val_cm, val_df, sigma_floor=0.01)

    assert cusum.h_cm == pytest.approx(6.75)
    assert cusum.h_diff == pytest.approx(6.75)
    assert cusum.enable_ewma is True
    assert cusum.ewma_lambda == pytest.approx(0.08)
    assert 0.80 <= cusum.rho_cm <= 0.95
    assert 0.80 <= cusum.rho_diff <= 0.95
    assert float(cusum.ewma_thresh_cm) >= 0.03
    assert float(cusum.ewma_thresh_diff) >= 0.03

    # 1. Clean AR(1) nominal FAR / 30 days <= 0.40
    n_false = 0
    for rc, rd in zip(test_cm, test_df):
        mon = cusum.monitor_sequence(rc, rd)
        assert "ewma_cm_alarm" in mon and "ewma_diff_alarm" in mon
        if mon["freeze_mhe"]:
            n_false += 1
    days_30 = (n_test * win_h) / 720.0
    far_30d = float(n_false) / days_30
    assert far_30d <= 0.40, f"Dual-timescale CUSUM FAR/30d={far_30d:.3f} > 0.40 (n_false={n_false})"

    # 2. Slow 0.01 bar/h temperature-drift ramp starting at step 12 -> TPR >= 98%
    start_step = 12
    n_detected = 0
    for rc, rd in zip(test_cm, test_df):
        rc_drift = rc.copy()
        ramp = np.arange(1, win_h - start_step + 1, dtype=np.float64) * 0.01
        rc_drift[start_step:] = rc_drift[start_step:] + ramp
        mon = cusum.monitor_sequence(rc_drift, rd)
        if mon["freeze_mhe"] and mon["first_alarm_step"] is not None:
            n_detected += 1
    tpr = float(n_detected) / float(n_test)
    assert tpr >= 0.98, f"Expected TPR >= 0.98 on 0.01 bar/h slow drift, got {tpr:.3f}"


# ==============================================================================
# R-11: Final Multi-Arch Visualization, LaTeX Export & SHA-256 Manifest Smoke
# ==============================================================================


def _build_mock_arch_artifacts() -> Dict[str, Dict[str, Any]]:
    """Construct realistic mock 4-arch artifacts across all 6 benchmarking pillars."""
    archs = {
        "pi_gru": ("PI-GRU v2.3", 0.031, 0.028, 0.99, 0.91, 0.041, 0.14, 7.8),
        "pi_lstm": ("PI-LSTM v2.3", 0.034, 0.030, 0.98, 0.89, 0.044, 0.16, 8.9),
        "fno_film": ("FNO-FiLM v2.3", 0.039, 0.035, 1.01, 0.87, 0.049, 0.18, 6.4),
        "transformer": ("PipelineTransformer v2.3", 0.036, 0.032, 0.97, 0.88, 0.046, 0.17, 11.2),
    }
    epochs = list(range(1, 21))
    tau_h = [1, 6, 12, 24, 48, 72, 120, 168]
    origins_h = [12, 24, 36, 48, 60, 72]
    splits = [
        "val",
        "test",
        "ood_v4_0_amplitude",
        "ood_v4_0_corner_mhe",
        "ood_v4_0_functional_zeroshot",
    ]

    artifacts: Dict[str, Dict[str, Any]] = {}
    for idx, (arch, (label, rmse_test, rmse_ss, eta_d, eta_a, alpha_mae, drift_mae, p50_ms)) in enumerate(
        archs.items()
    ):
        split_metrics = {}
        for s_i, sp in enumerate(splits):
            mult = 1.0 + 0.25 * s_i
            split_metrics[sp] = {
                "overall": {
                    "rmse_bar": round(rmse_test * mult, 4),
                    "mae_bar": round(rmse_test * 0.72 * mult, 4),
                    "p95_bar": round(rmse_test * 1.9 * mult, 4),
                    "p99_bar": round(rmse_test * 2.5 * mult, 4),
                    "interior_rmse_bar": round(rmse_test * 1.1 * mult, 4),
                    "linepack_rmse_t": round(48.0 * mult, 2),
                    "linepack_rel_pct": round(0.18 * mult, 3),
                    "mass_continuity_res_kg_s": round(0.12 * mult, 3),
                },
                "steady_state": {"rmse_bar": round(rmse_ss * mult, 4)},
                "mild_transient": {"rmse_bar": round(rmse_test * 1.05 * mult, 4)},
                "heavy_transient": {"rmse_bar": round(rmse_test * 1.35 * mult, 4)},
                "causal_baselines": {
                    "persistence": {"rmse_bar": round(0.95 * mult, 4)},
                    "damped_linear_extrap": {"rmse_bar": round(0.88 * mult, 4)},
                    "causal_steady_weymouth": {"rmse_bar": round(1.22 * mult, 4)},
                },
            }

        artifacts[arch] = {
            "arch": arch,
            "display_name": label,
            "metrics_history": [
                {
                    "epoch": ep,
                    "j_hpo": float(0.45 * math.exp(-0.18 * ep) + 0.02 + 0.002 * idx),
                    "val_rmse_bar": float(0.35 * math.exp(-0.16 * ep) + rmse_test),
                    "linepack_rmse_t": float(220.0 * math.exp(-0.15 * ep) + 48.0 + 4.0 * idx),
                    "train": {
                        "L_data": float(0.25 * math.exp(-0.18 * ep) + 0.015),
                        "L_modal": float(0.05 * math.exp(-0.18 * ep) + 0.003),
                        "L_eos": float(0.10 * math.exp(-0.18 * ep) + 0.005),
                        "L_mass": float(0.08 * math.exp(-0.18 * ep) + 0.004),
                        "L_grad": float(0.03 * math.exp(-0.15 * ep) + 0.002),
                    },
                }
                for ep in epochs
            ],
            "five_split": {
                sp: {k: v for k, v in val.items() if k != "causal_baselines"}
                for sp, val in split_metrics.items()
            },
            "baselines": {
                sp: val["causal_baselines"] for sp, val in split_metrics.items()
            },
            "horizon_rmse": {
                "tau_h": tau_h,
                "overall_rmse_bar": [round(rmse_test * (0.75 + 0.003 * t), 4) for t in tau_h],
            },
            "axial_profile": {
                "x_km": np.linspace(0.0, PIPELINE_LENGTH_M / 1000.0, N_NODES).tolist(),
                "heavy_transient": {
                    "rmse_by_node_bar": [
                        round(rmse_test * (1.05 + 0.25 * math.sin(math.pi * n / 39.0)), 4)
                        for n in range(N_NODES)
                    ]
                },
                "steady_state": {
                    "rmse_by_node_bar": [
                        round(rmse_ss * (0.85 + 0.15 * math.sin(math.pi * n / 39.0)), 4)
                        for n in range(N_NODES)
                    ]
                },
            },
            "phase_a": {
                "D1_optimality_gap": {"J_mhe_over_J_true_median": 0.99 + 0.01 * idx},
                "D2_film_sensitivity": {
                    "eta_alpha": eta_a,
                    "eta_drift": eta_d,
                    "eta_drift_168h": eta_d - 0.01,
                    "kc_calm_step_to_dyn_leakage": 0.018 + 0.004 * idx,
                    "drift_horizon_profile": {
                        "tau_h": [1, 6, 12, 24, 36, 48, 72, 96, 120, 168],
                        "surr_dP_ddrift": [-0.009 * t for t in [1, 6, 12, 24, 36, 48, 72, 96, 120, 168]],
                        "phys_dP_ddrift": [-0.009 * t for t in [1, 6, 12, 24, 36, 48, 72, 96, 120, 168]],
                    },
                },
                "D4_crlb_observability": {
                    "suites": {
                        "test_cal_80": {
                            "horizons": {
                                "48h": {
                                    "crlb_median": {
                                        "alpha_eps": 0.025,
                                        "k_c": 0.018,
                                        "eps_drift_kg_s": 0.11,
                                    }
                                }
                            }
                        }
                    }
                },
            },
            "calibration_arena": [
                {
                    "method_id": mid,
                    "split": sp,
                    "rmse_cal_bar": round((0.052 if mid == "M6_iukf" else 0.075) + 0.003 * idx, 4),
                    "rmse_settled_bar": round((0.044 if mid == "M6_iukf" else 0.068) + 0.003 * idx, 4),
                    "deg_settled": 1.06 if mid == "M6_iukf" else 1.24,
                    "alpha_mae": round(alpha_mae * (1.0 if mid == "M6_iukf" else 1.35), 4),
                    "kc_mae": round(0.024 * (1.0 if mid == "M6_iukf" else 1.25), 4),
                    "drift_mae": round(drift_mae * (1.0 if mid == "M6_iukf" else 1.20), 4),
                    "warm_p50_ms": p50_ms if mid == "M6_iukf" else (240.0 if mid == "M0" else 18.0),
                    "warm_p95_ms": p50_ms * 1.4 if mid == "M6_iukf" else 310.0,
                }
                for mid in ("M0", "M5", "M6_huber", "M6_iukf")
                for sp in ("test_cal_80", "ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot")
            ],
            "origin_settling": {
                "t0_h": origins_h,
                "rmse_bar": [round(0.085 - 0.0005 * t0 + 0.002 * idx, 4) for t0 in origins_h],
                "alpha_mae": [round(alpha_mae * (1.5 - 0.007 * t0), 4) for t0 in origins_h],
                "kc_mae": [round(0.040 - 0.00025 * t0, 4) for t0 in origins_h],
                "drift_mae": [round(drift_mae * (1.4 - 0.006 * t0), 4) for t0 in origins_h],
            },
            "fdi": {
                "far_per_30_days": 0.25 + 0.03 * idx,
                "clean_freeze_rate": 0.015,
                "faults": {
                    "step_meter_bias": {
                        "tpr": 1.0,
                        "detection_delay_median_h": 2.0,
                        "detection_delay_p90_h": 4.0,
                        "frozen_err_l2": 0.04,
                        "unfrozen_err_l2": 0.50,
                    },
                    "stuck_pressure": {
                        "tpr": 1.0,
                        "detection_delay_median_h": 3.0,
                        "detection_delay_p90_h": 5.0,
                        "frozen_err_l2": 0.04,
                        "unfrozen_err_l2": 0.39,
                    },
                    "stuck_temperature": {
                        "tpr": 0.99,
                        "detection_delay_median_h": 14.0,
                        "detection_delay_p90_h": 22.0,
                        "frozen_err_l2": 0.05,
                        "unfrozen_err_l2": 0.32,
                    },
                },
            },
            "compute": {
                "param_count": 385_000 + 45_000 * idx,
                "checkpoint_mib": round(1.8 + 0.4 * idx, 2),
                "peak_vram_mib": round(920.0 + 180.0 * idx, 1),
                "infer_168h_p50_ms": round(1.9 + 0.6 * idx, 2),
                "infer_168h_p95_ms": round(2.6 + 0.8 * idx, 2),
                "m6_iukf_warm_p50_ms": p50_ms,
                "m6_iukf_warm_p95_ms": round(p50_ms * 1.35, 2),
            },
        }
    return artifacts


def test_final_multi_arch_viz_and_latex_export_smoke(tmp_path: Path) -> None:
    """R-11: Verify 6 fig01..06 (PNG+PDF), 5 booktabs .tex, leaderboard, parquet, & SHA-256 logs."""
    mock_artifacts = _build_mock_arch_artifacts()
    out_dir = tmp_path / "final_bench_smoke"

    # Also build valid prediction records matching sml-predictions-eval-v4.1
    p_ends = np.tile(np.array([62.0, 56.0], dtype=np.float32), (FORECAST_L_F, 1)).reshape(-1)
    lp = np.full((FORECAST_L_F,), 26_777_000.0, dtype=np.float32)
    pred_records = [
        {
            "scenario_id": f"mock_{arch}_000",
            "t0_s": 86400,
            "split": "test",
            "window_class": "steady_state",
            "model_name": arch,
            "P_ends_pred": p_ends.tolist(),
            "linepack_pred_kg": lp.tolist(),
            "alpha_eps_hat": 1.15,
            "k_c_hat": 0.97,
            "eps_drift_hat": 0.25,
        }
        for arch in ALL_ARCHS
    ]

    result = benchmark_viz.generate_final_benchmark_artifacts(
        mock_artifacts,
        out_dir,
        prediction_records=pred_records,
    )
    assert isinstance(result, dict)

    # 1. All 6 figures (BOTH .png and .pdf, non-empty)
    fig_dir = out_dir / "figures_300dpi"
    expected_figs = (
        "fig01_training_convergence",
        "fig02_five_split_radar_and_bars",
        "fig03_horizon_and_axial_error",
        "fig04_ablation_v2_1_to_v2_3",
        "fig05_mhe_settling_and_crlb",
        "fig06_cusum_fdi_isolation",
    )
    for stem in expected_figs:
        for ext in (".png", ".pdf"):
            fp = fig_dir / f"{stem}{ext}"
            assert fp.is_file(), f"Missing figure artifact: {fp}"
            assert fp.stat().st_size > 1024, f"Figure artifact appears empty/corrupt: {fp}"

    # 2. All 5 LaTeX booktabs tables
    tex_dir = out_dir / "latex_tables"
    expected_tables = (
        "tab_forward_5split.tex",
        "tab_ablation_v2_1_v2_3.tex",
        "tab_calibration_arena.tex",
        "tab_fdi_cusum.tex",
        "tab_compute_footprint.tex",
    )
    for tname in expected_tables:
        tp = tex_dir / tname
        assert tp.is_file(), f"Missing LaTeX table: {tp}"
        tex_src = tp.read_text(encoding="utf-8")
        assert "\\toprule" in tex_src and "\\midrule" in tex_src and "\\bottomrule" in tex_src, (
            f"LaTeX table {tname} missing booktabs rules"
        )

    # 3. master_leaderboard.csv & master_scorecard.json
    lb_path = out_dir / "master_leaderboard.csv"
    sc_path = out_dir / "master_scorecard.json"
    assert lb_path.is_file() and lb_path.stat().st_size > 0
    assert sc_path.is_file() and sc_path.stat().st_size > 0
    with lb_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 4
    sc_doc = json.loads(sc_path.read_text(encoding="utf-8"))
    assert isinstance(sc_doc, dict)

    # 4. master_predictions.parquet (exact sml-predictions-eval-v4.1 schema + eda_studio Tab 5 loadable)
    pq_path = out_dir / "master_predictions.parquet"
    assert pq_path.is_file()
    pf = pq.ParquetFile(pq_path, memory_map=False)
    assert tuple(pf.schema_arrow.names) == REQUIRED_PREDICTIONS_EVAL_COLUMNS
    assert pf.schema_arrow.equals(PREDICTIONS_EVAL_SCHEMA, check_metadata=True)
    assert pf.metadata.num_rows == len(pred_records)
    tab5_loaded = load_eval_predictions_table(pq_path)
    assert len(tab5_loaded["meta_df"]) == len(pred_records)

    # 5. structured_logs/{events.jsonl, run_manifest.json, sha256_manifest.txt}
    log_dir = out_dir / "structured_logs"
    events_p = log_dir / "events.jsonl"
    manifest_p = log_dir / "run_manifest.json"
    sha_p = log_dir / "sha256_manifest.txt"
    assert events_p.is_file() and manifest_p.is_file() and sha_p.is_file()

    event_lines = [ln for ln in events_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(event_lines) >= 1
    for ln in event_lines:
        rec = json.loads(ln)
        for req_k in ("timestamp_utc", "kernel", "arch", "stage", "metrics"):
            assert req_k in rec, f"Missing key {req_k!r} in events.jsonl record"

    manifest_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest_doc.get("pipetwin_train_version") == "2.4.0"

    sha_lines = [ln for ln in sha_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sha_lines) >= len(expected_figs) * 2 + len(expected_tables) + 3
    recorded_files: Dict[str, str] = {}
    for ln in sha_lines:
        digest, rel_f = ln.split(None, 1)
        rel_f = rel_f.strip()
        target_f = out_dir / rel_f
        assert target_f.is_file(), f"sha256_manifest references missing file: {rel_f}"
        actual = hashlib.sha256(target_f.read_bytes()).hexdigest()
        assert actual == digest, f"SHA-256 mismatch for {rel_f}: {actual} != {digest}"
        recorded_files[rel_f] = digest
    assert "master_leaderboard.csv" in recorded_files
    assert "master_predictions.parquet" in recorded_files


# ==============================================================================
# R-12: Release Gates R-1 (Zero Leaks) & R-3 (0 Broken Links) + Version 2.4.0
# ==============================================================================


def test_release_gates_r1_r3_v2_3() -> None:
    """R-12: pipetwin_train v2.4.0, valid v2.3 specs, Gate R-1 (0 leaks) & Gate R-3 (0 broken links)."""
    assert pipetwin_train.__version__ == "2.4.0"

    spec_v2_3 = REPO_ROOT / "specs" / "spec_pipetwin_v2_3_final.md"
    spec_readme = REPO_ROOT / "specs" / "README.md"
    assert spec_v2_3.is_file() and spec_v2_3.stat().st_size > 1000
    assert spec_readme.is_file()
    readme_txt = spec_readme.read_text(encoding="utf-8")
    assert "spec_pipetwin_v2_3_final.md" in readme_txt
    assert "SPEC-PIPETWIN-V2.3-FINAL" in readme_txt

    tracked_files = vr.get_tracked_files(REPO_ROOT)

    # Gate R-1 zero-leak check across all tracked files
    r1, r1_violations = vr.run_gate_r1(REPO_ROOT, tracked_files=tracked_files)
    assert r1.passed and not r1_violations, "Gate R-1 failed:\n" + "\n".join(r1.details)

    # Scan new/modified v2.3 targets too (even if untracked in working tree)
    extra_targets = [
        REPO_ROOT / "tests" / "kaggle" / "test_v2_3_mass_skip_and_final_bench.py",
        REPO_ROOT / "kaggle" / "lib" / "pipetwin_train",
        REPO_ROOT / "kaggle" / "kernels" / "bench_final_multi_arch",
        REPO_ROOT / "scripts" / "run_final_benchmark_suite.py",
        REPO_ROOT / "specs",
    ]
    extra_violations: List[str] = []
    for target in extra_targets:
        fps = [target] if target.is_file() else sorted(target.rglob("*"))
        for fp in fps:
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            rel = fp.relative_to(REPO_ROOT).as_posix()
            for v in vr.scan_filename_for_leaks(rel):
                extra_violations.append(v.format_line())
            if fp.suffix.lower() in vr.TEXT_SCAN_EXTENSIONS:
                txt = fp.read_text(encoding="utf-8", errors="replace")
                for v in vr.scan_text_for_leaks(txt, rel):
                    extra_violations.append(v.format_line())
            assert fp.stat().st_size <= vr.MAX_FILE_SIZE_BYTES, f"Gate R-3 oversized file: {rel}"
    assert not extra_violations, "Gate R-1 violation(s):\n" + "\n".join(extra_violations)

    # Gate R-3: 0 broken Markdown links, size caps, valid notebooks & GUI exclusions
    scan_md_files = sorted(
        set(tracked_files)
        | {
            "specs/spec_pipetwin_v2_3_final.md",
            "specs/README.md",
        }
    )
    _n_md, _n_links, broken_links = vr.check_markdown_links(REPO_ROOT, scan_md_files)
    assert not broken_links, "Gate R-3 broken Markdown link(s):\n" + "\n".join(broken_links)

    r3 = vr.run_gate_r3(REPO_ROOT, tracked_files=tracked_files, strict=False)
    assert r3.passed, "Gate R-3 failed:\n" + "\n".join(r3.details)

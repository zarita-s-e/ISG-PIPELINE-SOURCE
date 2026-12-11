"""Pre-Push Verification Matrix (`R-01`..`R-06`) for SPEC-SURROGATE-CALIB-V2.2 (`pipetwin_train v2.3.0`).

Author: Phd. PE. S. E. ZARITA

Implements Section 4 acceptance tests:
- ``R-01`` (``test_drift_boundary_debiasing_exact_linearity_and_t0_continuity``):
  Verifies subtracting ``eps_drift`` from ``X_hist`` and ``U_fut`` in ``models.py``
  produces identical outputs to shifting physical ``m_in_obs`` externally
  (``max_abs_diff < 1e-6``), confirms zero gradient flows through the masked FiLM
  drift slot, and verifies non-zero barotropic gradient through ``m_in_corr`` across
  all 4 architectures (``PIGRU``, ``PILSTM``, ``FNOFiLM``, ``PipelineTransformer``).
- ``R-02`` (``test_hist_flow_dropout_train_only_behavior``):
  Asserts ``hist_flow_drop_prob = 0.30`` masks ``X_hist`` flow channels only in
  ``model.train()`` mode and is strictly a no-op in ``model.eval()`` mode.
- ``R-03`` (``test_l_grad_per_timestep_future_calm_mask``):
  Constructs synthetic calm/ramp/active batches, asserts exact ``M_calm`` mask
  indices, finite ``L_grad``, and zero DDP desync when one rank has all-zero ``M_calm``.
- ``R-04`` (``test_m6_huber_ukf_outlier_immunity``):
  Injects a ``2.0 bar`` bias spike into ``20%`` of a ``48 h`` calibration window;
  asserts ``M6_huber`` produces strictly lower parameter error than Gaussian ``M6``
  with ``100%`` convergence and ``< 100 ms`` CPU latency.
- ``R-05`` (``test_ar1_prewhitened_cusum_low_far_and_high_tpr``):
  Runs ``TwoLayerCUSUM`` on synthetic AR(1) (``rho_1 = 0.90``) clean residuals +
  step-bias fault; asserts ``FAR / 30 days <= 0.50`` and ``TPR = 100%``.
- ``R-06`` (``test_release_gates_r1_r3_v2_2``):
  Verifies ``pipetwin_train.__version__ == "2.3.0"``, confirms both spec files are
  git-tracked/staged, and asserts Gate R-1 (``0`` leaks) and Gate R-3 (``0`` broken
  Markdown links, size caps, GUI exclusions) pass cleanly.
"""

from __future__ import annotations

from datetime import timedelta
import json
import math
import os
from pathlib import Path
import socket
import sys
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from scripts import verify_release as vr

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
KAGGLE_DIR: Path = REPO_ROOT / "kaggle"
KAGGLE_LIB_DIR: Path = KAGGLE_DIR / "lib"

if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

import pipetwin_train  # noqa: E402
from pipetwin_train import (  # noqa: E402
    DEFAULT_HIST_FLOW_DROP_PROB,
    DEFAULT_L_GRAD_FLOW_TOL_KG_S,
    DEFAULT_L_GRAD_MASK_MODE,
    DSTIReconstructor,
    PhysicsInformedLoss,
    PipelineNormalizer,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    TorchPVTTable,
    TwoLayerCUSUM,
    build_calibrator,
    build_model,
    compute_future_calm_mask,
    discover_projection_assets,
    forward_p_ends_truncated,
    make_dataloader,
    seed_everything,
)
from pipetwin_train.calibration_bench import (  # noqa: E402
    DEFAULT_PRIOR_COV_DIAG,
    inspect_physics_l_grad_mask,
)
from tests.kaggle.test_kaggle_pipeline_smoke import (  # noqa: E402
    _compact_cpu_hparams,
    _resolve_or_build_projection,
)

ALL_ARCHS = ("pi_gru", "pi_lstm", "fno_film", "transformer")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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
# R-01: Physical Boundary De-Biasing Exact Linearity, t=0 Continuity & Grad Paths
# ==============================================================================


def test_drift_boundary_debiasing_exact_linearity_and_t0_continuity(tmp_path: Path) -> None:
    """R-01: Exact equivalence to external m_in shift (< 1e-6), zero FiLM drift grad, live m_in_corr grad."""
    _proj, _pvt, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)

    torch.manual_seed(20261210)
    B = 3
    x_phys = normalizer.x_hist_mean.view(1, 1, 6).repeat(B, 13, 1) + 0.5 * torch.randn(B, 13, 6)
    u_phys = normalizer.u_fut_mean.view(1, 1, 4).repeat(B, 168, 1) + 0.5 * torch.randn(B, 168, 4)
    # Enforce exact physical t=0 continuity between X_hist[-1, m_in] and U_fut[0, m_in]
    u_phys[:, 0, 0] = x_phys[:, -1, 1]
    p0_ends = torch.tensor([[62.0, 56.0], [59.5, 53.2], [65.1, 58.0]], dtype=torch.float32)

    eps_vals = torch.tensor([1.75, -0.95, 2.40], dtype=torch.float32)
    th_phys = torch.tensor(
        [
            [1.15, 0.95, float(eps_vals[0])],
            [0.85, 1.05, float(eps_vals[1])],
            [1.35, 0.90, float(eps_vals[2])],
        ],
        dtype=torch.float32,
    )
    th_zero_drift = th_phys.clone()
    th_zero_drift[:, 2] = 0.0

    # External physical shift of m_in_obs (X_hist idx 1) and m_in_sched_fut (U_fut idx 0) in float64
    # before float32 normalization so pre-rounding at ~113 kg/s does not confound linearity verification.
    x_phys_ext64 = x_phys.double()
    u_phys_ext64 = u_phys.double()
    x_phys_ext64[:, :, 1] = x_phys_ext64[:, :, 1] - eps_vals.double().view(B, 1)
    u_phys_ext64[:, :, 0] = u_phys_ext64[:, :, 0] - eps_vals.double().view(B, 1)

    x_norm = normalizer.norm_x_hist(x_phys).float()
    u_norm = normalizer.norm_u_fut(u_phys).float()
    th_norm = normalizer.norm_theta(th_phys).float()

    x_norm_ext = (
        (x_phys_ext64 - normalizer.x_hist_mean.double()) / normalizer.x_hist_std.double()
    ).float()
    u_norm_ext = (
        (u_phys_ext64 - normalizer.u_fut_mean.double()) / normalizer.u_fut_std.double()
    ).float()
    th_norm_zero = normalizer.norm_theta(th_zero_drift).float()
    f32_p0_ulp = float(np.spacing(np.float32(p0_ends.abs().max().item())))

    for arch in ALL_ARCHS:
        seed_everything(20261210)
        hp = _compact_cpu_hparams(arch)
        hp["drift_debias_boundary"] = True
        hp["hist_flow_drop_prob"] = 0.30
        model = build_model(arch, hp, normalizer, dsti, pvt_table).float().eval()

        # 1. Exact linearity: internal boundary de-biasing == external physical shift (< 1e-6 on dP & modes, <= 1 f32 ULP at P_0)
        with torch.no_grad():
            d_internal = model.forward_p_ends(x_norm, p0_ends, u_norm, th_norm, return_delta=True)
            d_external = model.forward_p_ends(
                x_norm_ext, p0_ends, u_norm_ext, th_norm_zero, return_delta=True
            )
            full_internal = model(x_norm, p0_ends, u_norm, th_norm)
            full_external = model(x_norm_ext, p0_ends, u_norm_ext, th_norm_zero)
            dp_diff = float((d_internal - d_external).abs().max().item())
            modal_diff = float(
                (full_internal["mode_psi"] - full_external["mode_psi"]).abs().max().item()
            )
            p_diff = float(
                (full_internal["P_ends_fut"] - full_external["P_ends_fut"]).abs().max().item()
            )
        assert dp_diff < 1.0e-6, f"[{arch}] Boundary de-biasing dP_ends linearity diff={dp_diff:.3e} >= 1e-6"
        assert modal_diff < 1.0e-6, f"[{arch}] Boundary de-biasing mode_psi linearity diff={modal_diff:.3e} >= 1e-6"
        assert p_diff <= 1.01 * f32_p0_ulp, (
            f"[{arch}] Boundary de-biasing P_ends_fut diff={p_diff:.3e} exceeds 1 float32 ULP ({f32_p0_ulp:.3e})"
        )

        # 2. Exact t=0 boundary continuity after internal de-biasing
        with torch.no_grad():
            x_deb_phys = normalizer.denorm_x_hist(model._debias_x_hist(x_norm, th_norm))
            u_deb_phys = normalizer.denorm_u_fut(model._debias_u_fut(u_norm, th_norm))
            t0_gap = float((x_deb_phys[:, -1, 1] - u_deb_phys[:, 0, 0]).abs().max().item())
        assert t0_gap < 1.0e-4, f"[{arch}] t=0 de-biased boundary continuity gap={t0_gap:.3e}"

        # 3. Zero gradient through masked FiLM drift slot
        th_req = th_norm.detach().clone().requires_grad_(True)
        th_masked = model._mask_theta_for_film(th_req)
        assert float(th_masked[:, 2].abs().max().item()) == 0.0
        dummy_feat = torch.randn(B, 4, model.feat_dim, dtype=torch.float32)
        film_out = model.out_film(dummy_feat, th_masked)
        (g_film,) = torch.autograd.grad(film_out.sum(), th_req, allow_unused=True)
        assert g_film is not None
        assert float(g_film[:, 2].abs().max().item()) == 0.0, (
            f"[{arch}] Non-zero gradient leaked through masked FiLM drift slot: {g_film[:, 2]}"
        )

        # 4. Non-zero differentiable gradient through m_in_corr for full forward pass
        th_phys_req = th_phys.detach().clone().requires_grad_(True)
        th_n_req = normalizer.norm_theta(th_phys_req).float()
        with torch.backends.cudnn.flags(enabled=False):
            p_out = model(x_norm, p0_ends, u_norm, th_n_req)["P_ends_fut"]
            (g_full,) = torch.autograd.grad(p_out.sum(), th_phys_req)
        drift_grad_norm = float(g_full[:, 2].abs().max().item())
        assert math.isfinite(drift_grad_norm) and drift_grad_norm > 1.0e-6, (
            f"[{arch}] Expected non-zero barotropic gradient through m_in_corr, got {drift_grad_norm}"
        )


# ==============================================================================
# R-02: Training-Only X_hist Flow-Channel Dropout Behavior
# ==============================================================================


def test_hist_flow_dropout_train_only_behavior(tmp_path: Path) -> None:
    """R-02: hist_flow_drop_prob=0.30 masks X_hist flow channels only in train(), strict no-op in eval()."""
    _proj, _pvt, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)

    seed_everything(20261210)
    hp = _compact_cpu_hparams("pi_gru")
    hp["dropout"] = 0.0
    hp["hist_flow_drop_prob"] = 0.30
    model = build_model("pi_gru", hp, normalizer, dsti, pvt_table).float()

    # Non-zero inputs so masking to 0.0 is unambiguously detectable
    B = 512
    x_norm = torch.ones(B, 13, 6, dtype=torch.float32) * 1.25
    p0_ends = torch.tensor([[62.0, 56.0]], dtype=torch.float32).repeat(4, 1)
    u_norm = torch.randn(4, 168, 4, dtype=torch.float32)
    th_norm = torch.randn(4, 3, dtype=torch.float32)

    # 1. Strictly a no-op in eval() mode (0.0 diff across repeated eval calls and vs drop_prob=0)
    model.eval()
    with torch.no_grad():
        x_eval_1 = model._apply_hist_flow_dropout(x_norm)
        assert float((x_eval_1 - x_norm).abs().max().item()) == 0.0
        out_eval_1 = model(x_norm[:4], p0_ends, u_norm, th_norm)["P_ends_fut"]
        out_eval_2 = model(x_norm[:4], p0_ends, u_norm, th_norm)["P_ends_fut"]
        assert float((out_eval_1 - out_eval_2).abs().max().item()) == 0.0

    # 2. In train() mode: masks BOTH flow channels (1, 4) to 0.0 on ~30% of samples; keeps P/T intact
    model.train()
    torch.manual_seed(777)
    x_tr = model._apply_hist_flow_dropout(x_norm)
    # Non-flow channels [0: P_in, 2: T_in, 3: P_out, 5: T_out] must remain untouched
    for ch in (0, 2, 3, 5):
        assert float((x_tr[:, :, ch] - x_norm[:, :, ch]).abs().max().item()) == 0.0, (
            f"Non-flow channel {ch} was unexpectedly modified by hist_flow_dropout"
        )
    dropped_in = (x_tr[:, :, 1].abs().max(dim=1).values == 0.0)
    dropped_out = (x_tr[:, :, 4].abs().max(dim=1).values == 0.0)
    assert torch.equal(dropped_in, dropped_out), "m_in_obs and m_out must be masked together per sample"
    drop_rate = float(dropped_in.float().mean().item())
    assert 0.20 <= drop_rate <= 0.40, f"Expected ~0.30 drop rate across B={B}, got {drop_rate:.3f}"


# ==============================================================================
# R-03: Per-Timestep Causal Future-Calm L_grad Mask & Asymmetric DDP Lockstep
# ==============================================================================


def _r03_ddp_all_zero_calm_worker(
    rank: int,
    world_size: int,
    port: int,
    payload: Dict[str, Any],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=2),
    )
    try:
        seed_everything(20261210)
        device = torch.device("cpu")
        assets = discover_projection_assets(
            projection_dir=payload["projection_dir"],
            pvt_path=payload["pvt_path"],
        )
        normalizer = PipelineNormalizer.from_json(assets["normalization_path"], verbose=False)
        dsti = DSTIReconstructor(assets["modal_basis_path"], verbose=False).to(device)
        pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)

        hp = _compact_cpu_hparams("pi_gru")
        hp["hist_flow_drop_prob"] = 0.0
        base_model = build_model("pi_gru", hp, normalizer, dsti, pvt_table=pvt_table).to(device)
        ddp_model = DDP(
            base_model,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        criterion = PhysicsInformedLoss(
            pvt_table=pvt_table,
            normalizer=normalizer,
            w1=1.0,
            w2=0.44,
            w3=0.08,
            w4=1.0,
            w5=0.10,
            e_start=1,
            e_ramp=1,
            grad_every_n_steps=4,
            max_grad_samples=4,
            l_grad_mask_mode=DEFAULT_L_GRAD_MASK_MODE,
            l_grad_flow_tol_kg_s=DEFAULT_L_GRAD_FLOW_TOL_KG_S,
        )
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1.0e-3)

        loader = make_dataloader(
            assets["projection_dir"],
            "train",
            batch_size=4,
            shuffle=False,
            num_workers=0,
            seed=20261210,
            epoch=0,
        )
        batch = next(iter(loader))
        batch = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        batch["a_tau"] = torch.zeros((4,), dtype=torch.float64)

        # Rank 0: calm lookback a_tau=0 BUT immediate jump at tau=0 => sum(M_calm) == 0!
        # Rank 1: calm lookback a_tau=0 AND calm future for tau < 24 => sum(M_calm) > 0!
        m_in_base = batch["X_hist"][:, :, 1].mean(dim=1, keepdim=True)
        m_out_base = batch["X_hist"][:, :, 4].mean(dim=1, keepdim=True)
        if rank == 0:
            batch["U_fut"][:, :, 0] = m_in_base + 5.0
            batch["U_fut"][:, :, 2] = m_out_base
        else:
            batch["U_fut"][:, :24, 0] = m_in_base
            batch["U_fut"][:, :24, 2] = m_out_base
            batch["U_fut"][:, 24:, 0] = m_in_base + 10.0
            batch["U_fut"][:, 24:, 2] = m_out_base

        optimizer.zero_grad(set_to_none=True)
        preds = ddp_model(
            normalizer.norm_x_hist(batch["X_hist"]),
            batch["P_0_ends"],
            normalizer.norm_u_fut(batch["U_fut"]),
            normalizer.norm_theta(batch["theta"]),
        )
        loss_dict = criterion(
            preds, batch, epoch=2, model=ddp_model, compute_grad_penalty=True, step_idx=0
        )
        l_grad_val = float(loss_dict["L_grad"].detach().item())
        loss_dict["total"].backward()

        all_finite = all(
            (p.grad is not None and bool(torch.isfinite(p.grad).all().item()))
            for p in base_model.parameters()
            if p.requires_grad
        )
        optimizer.step()
        dist.barrier()

        checksum = float(sum(p.detach().float().sum().item() for p in base_model.parameters()))
        (Path(payload["out_dir"]) / f"r03_rank_{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "l_grad": l_grad_val,
                    "all_finite": all_finite,
                    "checksum": checksum,
                }
            ),
            encoding="utf-8",
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_l_grad_per_timestep_future_calm_mask(tmp_path: Path) -> None:
    """R-03: Exact per-timestep M_calm indices, finite L_grad, and zero DDP desync on all-zero rank."""
    proj_dir, pvt_path, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)

    # 1. Programmatic source audit confirms physics.py no longer masks all 168 steps
    l_grad_audit = inspect_physics_l_grad_mask()
    assert l_grad_audit["inspected"] is True
    assert l_grad_audit["has_future_calm_timestep_mask"] is True
    assert l_grad_audit["masks_all_168_future_steps"] is False

    # 2. Exact synthetic 3-sample mask verification:
    #    (a) fully calm lookback + fully calm future -> M_calm = 1 everywhere
    #    (b) calm lookback + future ramp at tau = 24h -> M_calm = 1 for tau < 24, 0 for tau >= 24
    #    (c) active lookback -> M_calm = 0 everywhere
    X_hist = torch.zeros((3, 13, 6), dtype=torch.float32)
    U_fut = torch.zeros((3, 168, 4), dtype=torch.float32)
    X_hist[:, :, 1] = 400.0  # m_in_obs
    X_hist[:, :, 4] = 398.0  # m_out
    U_fut[:, :, 0] = 400.0   # m_in_sched_fut
    U_fut[:, :, 2] = 398.0   # m_out_sched_fut
    # Sample 1: future ramp starting at tau = 24 h (exceeds tol = 0.25 kg/s)
    U_fut[1, 24:, 0] = 400.0 + torch.linspace(0.5, 20.0, 168 - 24)
    a_tau = torch.tensor([0.0, 0.0, 1.0e-6], dtype=torch.float64)
    eps_drift = torch.tensor([1.5, -0.8, 0.4], dtype=torch.float32)

    M_calm = compute_future_calm_mask(
        X_hist, U_fut, a_tau, eps_drift=eps_drift, flow_tol_kg_s=0.25
    )
    assert M_calm.shape == (3, 168)
    assert torch.all(M_calm[0] == 1.0), "Sample 0 (fully calm) must have M_calm == 1 everywhere"
    assert torch.all(M_calm[1, :24] == 1.0), "Sample 1 (ramp @ 24h) must have M_calm == 1 for tau < 24"
    assert torch.all(M_calm[1, 24:] == 0.0), "Sample 1 (ramp @ 24h) must have M_calm == 0 for tau >= 24"
    assert torch.all(M_calm[2] == 0.0), "Sample 2 (active lookback) must have M_calm == 0 everywhere"

    # 3. Verify finite L_grad on real batch & 2-rank CPU gloo DDP with all-zero M_calm on Rank 0
    out_dir = tmp_path / "r03_ddp"
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _find_free_port()
    mp.spawn(
        _r03_ddp_all_zero_calm_worker,
        args=(
            2,
            port,
            {
                "projection_dir": str(proj_dir),
                "pvt_path": str(pvt_path),
                "out_dir": str(out_dir),
            },
        ),
        nprocs=2,
        join=True,
    )
    r0 = json.loads((out_dir / "r03_rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_dir / "r03_rank_1.json").read_text(encoding="utf-8"))
    assert r0["all_finite"] is True and r1["all_finite"] is True
    assert r0["l_grad"] == pytest.approx(0.0, abs=1.0e-12)
    assert r1["l_grad"] > 0.0 and math.isfinite(r1["l_grad"])
    assert r0["checksum"] == pytest.approx(r1["checksum"], rel=1.0e-5)


# ==============================================================================
# R-04: M6_huber UKF Outlier Immunity & Latency (< 100 ms CPU)
# ==============================================================================


def test_m6_huber_ukf_outlier_immunity(tmp_path: Path) -> None:
    """R-04: 2.0 bar bias spike on 20% of 48h window -> M6_huber strictly beats Gaussian M6, <100 ms CPU."""
    _proj, _pvt, normalizer, dsti, pvt_table = _load_core_modules(tmp_path)
    device = torch.device("cpu")

    seed_everything(20261210)
    hp = _compact_cpu_hparams("pi_gru")
    hp["dropout"] = 0.0
    model = build_model("pi_gru", hp, normalizer, dsti, pvt_table).to(device=device, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Synthetic 48 h window generated cleanly at theta_true, then corrupted by +2.0 bar on 20% of steps
    torch.manual_seed(99)
    x_hist = normalizer.x_hist_mean.view(1, 1, 6).repeat(1, 13, 1) + 0.1 * torch.randn(1, 13, 6)
    p0_ends = torch.tensor([[62.0, 56.0]], dtype=torch.float32)
    u_fut = normalizer.u_fut_mean.view(1, 1, 4).repeat(1, 168, 1) + 0.2 * torch.randn(1, 168, 4)

    theta_true = np.array([1.22, 0.96, 1.10], dtype=np.float64)
    theta_init = np.array([1.15, 0.975, 0.85], dtype=np.float64)
    cov_init = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64)) * 0.5

    with torch.no_grad():
        p_clean = forward_p_ends_truncated(
            model,
            normalizer.norm_x_hist(x_hist).float(),
            p0_ends,
            normalizer.norm_u_fut(u_fut).float(),
            normalizer.norm_theta(torch.tensor(theta_true, dtype=torch.float32).unsqueeze(0)).float(),
            window_steps=48,
        )

    # Inject +2.0 bar steady-state bias spike into 20% (10/48) of the 48 h calibration window
    p_spiked = p_clean.clone()
    n_spike = int(round(0.20 * 48))  # 10 hours
    p_spiked[:, 20 : 20 + n_spike, 0] = p_spiked[:, 20 : 20 + n_spike, 0] + 2.0
    p_spiked[:, 20 : 20 + n_spike, 1] = p_spiked[:, 20 : 20 + n_spike, 1] + 2.0

    cal_m6 = build_calibrator("M6", model, normalizer, device, pvt_table=pvt_table, window_hours=48)
    cal_m6_huber = build_calibrator(
        "M6_huber", model, normalizer, device, pvt_table=pvt_table, window_hours=48, huber_delta=2.0
    )

    # Warm-up one dummy call so PyTorch CPU kernel init doesn't distort latency measurement
    cal_m6_huber.reset(theta_init, cov_init)
    _ = cal_m6_huber.update(x_hist, p0_ends, u_fut, p_spiked, a_tau=1.0e-7, is_cold_start=True)

    cal_m6.reset(theta_init, cov_init)
    cal_m6_huber.reset(theta_init, cov_init)

    res_m6 = cal_m6.update(x_hist, p0_ends, u_fut, p_spiked, a_tau=1.0e-7, is_cold_start=True)
    res_huber = cal_m6_huber.update(x_hist, p0_ends, u_fut, p_spiked, a_tau=1.0e-7, is_cold_start=True)

    # Normalized parameter error (scaled by THETA_PRIOR_STD spans)
    spans = np.asarray([b[1] - b[0] for b in THETA_BOUNDS], dtype=np.float64)
    err_m6 = float(np.linalg.norm((res_m6.theta_hat - theta_true) / spans))
    err_huber = float(np.linalg.norm((res_huber.theta_hat - theta_true) / spans))

    assert res_huber.converged is True
    assert res_huber.n_forward_passes == 1
    assert res_huber.wall_ms < 100.0, f"M6_huber CPU latency={res_huber.wall_ms:.1f}ms >= 100ms"
    assert err_huber < err_m6, (
        f"Expected M6_huber normalized param error ({err_huber:.4f}) < Gaussian M6 ({err_m6:.4f})"
    )


# ==============================================================================
# R-05: AR(1)-Prewhitened TwoLayerCUSUM Low FAR & 100% Fault TPR
# ==============================================================================


def test_ar1_prewhitened_cusum_low_far_and_high_tpr() -> None:
    """R-05: AR(1) (rho=0.90) clean series -> FAR/30d <= 0.50; injected step-bias fault -> TPR = 100%."""
    rng = np.random.default_rng(20261210)
    rho_true = 0.90
    sigma_eta = 0.04
    n_cal = 60
    n_test = 60
    win_h = 48

    def _sim_ar1_batch(n_series: int) -> tuple[List[np.ndarray], List[np.ndarray]]:
        cm_seqs: List[np.ndarray] = []
        df_seqs: List[np.ndarray] = []
        stat_std = sigma_eta / math.sqrt(1.0 - rho_true ** 2)
        for _ in range(n_series):
            e_cm = np.empty(win_h, dtype=np.float64)
            e_df = np.empty(win_h, dtype=np.float64)
            e_cm[0] = rng.normal(0.0, stat_std)
            e_df[0] = rng.normal(0.0, stat_std)
            for t in range(1, win_h):
                e_cm[t] = rho_true * e_cm[t - 1] + rng.normal(0.0, sigma_eta)
                e_df[t] = rho_true * e_df[t - 1] + rng.normal(0.0, sigma_eta)
            cm_seqs.append(e_cm)
            df_seqs.append(e_df)
        return cm_seqs, df_seqs

    val_cm, val_df = _sim_ar1_batch(n_cal)
    test_cm, test_df = _sim_ar1_batch(n_test)

    cusum = TwoLayerCUSUM(k_slack=0.75, h_cm=6.0, h_diff=6.0, ar1_prewhiten=True).calibrate(
        val_cm, val_df, sigma_floor=0.01
    )
    assert 0.80 <= cusum.rho_cm <= 0.95, f"Unexpected calibrated rho_cm={cusum.rho_cm}"
    assert 0.80 <= cusum.rho_diff <= 0.95, f"Unexpected calibrated rho_diff={cusum.rho_diff}"

    # 1. Clean AR(1) nominal FAR / 30 days (60 * 48 h = 2880 h = 4.0 * 30 days)
    n_false = 0
    for rc, rd in zip(test_cm, test_df):
        mon = cusum.monitor_sequence(rc, rd)
        if mon["freeze_mhe"]:
            n_false += 1
    days_30 = (n_test * win_h) / 720.0
    far_30d = float(n_false) / days_30
    assert far_30d <= 0.50, f"AR(1)-prewhitened CUSUM FAR/30d={far_30d:.3f} > 0.50 (n_false={n_false})"

    # 2. Injected step-bias fault (barotropic pressure ramp +0.15 bar/h from step 12) -> 100% TPR
    start_step = 12
    n_detected = 0
    for rc, rd in zip(test_cm, test_df):
        rc_fault = rc.copy()
        ramp = np.arange(win_h - start_step, dtype=np.float64) * 0.15 + 0.15
        rc_fault[start_step:] = rc_fault[start_step:] + ramp
        mon = cusum.monitor_sequence(rc_fault, rd)
        if mon["freeze_mhe"] and mon["first_alarm_step"] is not None:
            n_detected += 1
    tpr = float(n_detected) / float(n_test)
    assert tpr == 1.0, f"Expected 100% TPR on injected step-bias fault, got {tpr:.3f}"


# ==============================================================================
# R-06: Release Gates R-1 (Zero Leaks) & R-3 (0 Broken Links) + Version 2.3.0
# ==============================================================================


def test_release_gates_r1_r3_v2_2() -> None:
    """R-06: pipetwin_train >= 2.3.0, staged specs tracked, Gate R-1 (0 leaks) & Gate R-3 (0 broken links)."""
    ver_tuple = tuple(int(p) for p in pipetwin_train.__version__.split(".")[:3])
    assert ver_tuple >= (2, 3), f"Expected pipetwin_train >= 2.3.0, got {pipetwin_train.__version__}"

    tracked_files = vr.get_tracked_files(REPO_ROOT)
    tracked_set = set(tracked_files)
    for req_spec in (
        "specs/spec_calibration_bench_v1.md",
        "specs/spec_surrogate_calib_remediation_v2_2.md",
    ):
        assert req_spec in tracked_set, (
            f"Required spec must be staged/tracked in git: {req_spec}"
        )

    # Gate R-1 zero-leak check across all tracked files + new remediation test file
    r1, r1_violations = vr.run_gate_r1(REPO_ROOT, tracked_files=tracked_files)
    assert r1.passed and not r1_violations, (
        "Gate R-1 failed:\n" + "\n".join(r1.details)
    )

    # Scan untracked/new remediation targets too so zero leaks can slip in
    extra_targets = [
        REPO_ROOT / "tests" / "kaggle" / "test_remediation_v2_2.py",
        REPO_ROOT / "kaggle" / "lib" / "pipetwin_train",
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
    assert not extra_violations, "Gate R-1 violation(s):\n" + "\n".join(extra_violations)

    # Gate R-3: 0 broken Markdown links, <= 5 MiB artifact cap, valid notebooks & GUI exclusions
    _n_md, _n_links, broken_links = vr.check_markdown_links(REPO_ROOT, tracked_files)
    assert not broken_links, "Gate R-3 broken Markdown link(s):\n" + "\n".join(broken_links)

    r3 = vr.run_gate_r3(REPO_ROOT, tracked_files=tracked_files, strict=False)
    assert r3.passed, "Gate R-3 failed:\n" + "\n".join(r3.details)

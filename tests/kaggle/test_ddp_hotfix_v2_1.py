"""Verification suite for SPEC-KAGGLE-DDP-V2.1 (`pipetwin-train-lib` v2.1 DDP hotfix).

Author: Phd. PE. S. E. ZARITA

Implements the Section 4 Pre-Push Verification Matrix:
- K-10 (`test_ddp_uneven_batch_lockstep_termination`):
  Spawns 2 local CPU `gloo` DDP processes where Rank 0's loader yields 3 batches
  and Rank 1's yields 4 batches. Asserts both ranks complete cleanly after exactly
  3 synced steps, execute end-of-epoch `all_reduce` without hanging, and exit 0.
- K-11 (`test_ddp_asymmetric_steady_mask_lgrad_no_desync`):
  Runs 2-rank CPU `gloo` DDP on `step_idx % 4 == 0` where Rank 0 receives 0
  steady-prefix windows (`a_tau > 1e-12`) and Rank 1 receives 4 steady-prefix
  windows (`a_tau <= 1e-12`). Asserts unwrapped `raw_model` `L_grad` + unified
  `loss.backward()` completes with zero collective mismatch, finite gradients on
  both ranks, and identical post-step weights across ranks.
- K-12 (`test_fresh_start_clears_stale_state_and_syncs_early_stop`):
  Seeds stale `checkpoint_last.pt` (`epoch=20`), `checkpoint_best.pt`, and
  `metrics_history.json` in both the run directory and a simulated Layer-1 input
  directory, invokes 2-rank CPU `gloo` DDP Stage-B with `fresh_start=True` for
  2 epochs on Pilot-128 shards, verifies training starts cleanly at `ep 001`,
  broadcasts `control_flags` cleanly across 2 ranks, and writes valid
  `checkpoint_best.pt` and `predictions_eval.parquet`.
- K-13 (`test_release_gates_r1_r3_v2_1_hygiene`):
  Verifies `pipetwin_train.__version__ == "2.1.0"`, exact Section 3 locked
  `best_hparams_pi_gru.json` schema & mirror parity, Gate R-1 zero-leak scan,
  Gate R-3 <= 5 MiB cap, and valid JSON manifests across `kaggle/`, `scripts/`,
  `specs/`, and `tests/kaggle/`.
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

import pyarrow.parquet as pq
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
    DDP_PROCESS_GROUP_TIMEOUT_MINUTES,
    DSTIReconstructor,
    PhysicsInformedLoss,
    PipelineNormalizer,
    TorchPVTTable,
    build_model,
    discover_projection_assets,
    make_dataloader,
    run_stage_b_kernel,
    seed_everything,
    train_one_epoch,
)
from pipetwin_train.engine import (  # noqa: E402
    _ddp_broadcast_control_flags,
    _validate_resume_checkpoint,
)
from tests.kaggle.test_kaggle_pipeline_smoke import (  # noqa: E402
    _resolve_or_build_projection,
)

LOCKED_PI_GRU_CONFIG_PATH: Path = (
    KAGGLE_DIR / "kernels" / "train_pi_gru" / "best_hparams_pi_gru.json"
)
PACKAGED_PI_GRU_CONFIG_PATH: Path = (
    KAGGLE_LIB_DIR / "pipetwin_train" / "configs" / "best_hparams_pi_gru.json"
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _clone_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


class _FixedBatchLoader:
    """Deterministic in-memory mock loader yielding a rank-specific number of batches."""

    def __init__(self, batches: List[Dict[str, Any]]) -> None:
        self._batches = batches
        self.persistent_workers = False

    def __iter__(self):
        for b in self._batches:
            yield _clone_batch(b)

    def __len__(self) -> int:
        return len(self._batches)


def _compact_pi_gru_hparams(*, fresh_start: bool = False) -> Dict[str, Any]:
    return {
        "arch": "pi_gru",
        "hidden_dim": 32,
        "num_layers": 1,
        "dropout": 0.0,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-4,
        "w1": 1.0,
        "w2": 0.44,
        "w3": 0.08,
        "w4": 1.0,
        "w5": 0.10,
        "eos_loss_mode": "relative_m0",
        "eos_rel_tol": 0.02,
        "batch_size": 4,
        "warmup_e_start": 1,
        "warmup_e_ramp": 1,
        "grad_every_n_steps": 4,
        "max_grad_samples": 4,
        "fresh_start": bool(fresh_start),
    }


# ------------------------------------------------------------------------------
# Module-level DDP worker entrypoints (picklable under `spawn`)
# ------------------------------------------------------------------------------


def _k10_uneven_batch_worker(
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
        seed_everything(20261205)
        device = torch.device("cpu")
        assets = discover_projection_assets(
            projection_dir=payload["projection_dir"],
            pvt_path=payload["pvt_path"],
        )
        normalizer = PipelineNormalizer.from_json(assets["normalization_path"])
        dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
        pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)

        hp = _compact_pi_gru_hparams()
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
            eos_loss_mode="relative_m0",
            eos_rel_tol=0.02,
            grad_every_n_steps=4,
            max_grad_samples=4,
        )
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1.0e-3)

        real_loader = make_dataloader(
            assets["projection_dir"],
            "train",
            batch_size=4,
            shuffle=False,
            num_workers=0,
            seed=20261205,
            epoch=0,
        )
        seed_batch = next(iter(real_loader))
        # Deliberately skew batch count: Rank 0 yields 3 batches, Rank 1 yields 4 batches
        n_batches_for_rank = 3 if rank == 0 else 4
        mock_loader = _FixedBatchLoader([_clone_batch(seed_batch) for _ in range(n_batches_for_rank)])

        metrics = train_one_epoch(
            model=ddp_model,
            loader=mock_loader,
            optimizer=optimizer,
            criterion=criterion,
            normalizer=normalizer,
            device=device,
            epoch=2,
            amp_dtype=None,
            scaler=None,
            grad_clip_norm=1.0,
            distributed=True,
        )
        dist.barrier()

        out_file = Path(payload["out_dir"]) / f"rank_{rank}.json"
        out_file.write_text(
            json.dumps(
                {
                    "rank": rank,
                    "loader_len": n_batches_for_rank,
                    "steps_synced": int(metrics["steps_synced"]),
                    "n_steps": int(metrics["n_steps"]),
                    "n_windows": int(metrics["n_windows"]),
                    "total": float(metrics["total"]),
                }
            ),
            encoding="utf-8",
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _k11_asymmetric_lgrad_worker(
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
        seed_everything(20261205)
        device = torch.device("cpu")
        assets = discover_projection_assets(
            projection_dir=payload["projection_dir"],
            pvt_path=payload["pvt_path"],
        )
        normalizer = PipelineNormalizer.from_json(assets["normalization_path"])
        dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
        pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)

        hp = _compact_pi_gru_hparams()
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
            eos_loss_mode="relative_m0",
            eos_rel_tol=0.02,
            grad_every_n_steps=4,
            max_grad_samples=4,
        )
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1.0e-3)

        real_loader = make_dataloader(
            assets["projection_dir"],
            "train",
            batch_size=4,
            shuffle=False,
            num_workers=0,
            seed=20261205,
            epoch=0,
        )
        base_batch = _clone_batch(next(iter(real_loader)))
        # Rank 0: 0 steady-prefix windows (a_tau = 1.0 > 1e-12)
        # Rank 1: 4 steady-prefix windows (a_tau = 0.0 <= 1e-12)
        if rank == 0:
            base_batch["a_tau"] = torch.full((4,), 1.0, dtype=torch.float64)
        else:
            base_batch["a_tau"] = torch.zeros((4,), dtype=torch.float64)
            # Under v2.2 Fix 3 (`per_timestep_future_calm`), synthetic steady-prefix
            # windows on Rank 1 must hold initial future flows calm relative to X_hist.
            base_batch["U_fut"][:, :24, 0] = base_batch["X_hist"][:, :, 1].mean(
                dim=1, keepdim=True
            )
            base_batch["U_fut"][:, :24, 2] = base_batch["X_hist"][:, :, 4].mean(
                dim=1, keepdim=True
            )

        # Direct step_idx=0 (0 % 4 == 0) check passing DDP wrapper into criterion as well
        optimizer.zero_grad(set_to_none=True)
        x_h = normalizer.norm_x_hist(base_batch["X_hist"])
        u_f = normalizer.norm_u_fut(base_batch["U_fut"])
        th = normalizer.norm_theta(base_batch["theta"])
        preds = ddp_model(x_h, base_batch["P_0_ends"], u_f, th)
        loss_dict_direct = criterion(
            preds,
            base_batch,
            epoch=2,
            model=ddp_model,  # verifies _unwrap_for_grad_penalty handles DDP wrapper safely
            compute_grad_penalty=True,
            step_idx=0,
        )
        local_lgrad_direct = float(loss_dict_direct["L_grad"].detach().item())
        loss_dict_direct["total"].backward()

        grads_all_finite = True
        grads_non_empty = 0
        for p in base_model.parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Rank {rank}: missing grad on parameter"
                if not torch.isfinite(p.grad).all():
                    grads_all_finite = False
                grads_non_empty += 1
        optimizer.step()

        # Also exercise train_one_epoch() with asymmetric steady masks on step_idx=0
        mock_loader = _FixedBatchLoader([_clone_batch(base_batch)])
        ep_metrics = train_one_epoch(
            model=ddp_model,
            loader=mock_loader,
            optimizer=optimizer,
            criterion=criterion,
            normalizer=normalizer,
            device=device,
            epoch=2,
            amp_dtype=None,
            scaler=None,
            grad_clip_norm=1.0,
            distributed=True,
        )
        dist.barrier()

        param_checksum = float(
            sum(p.detach().float().sum().item() for p in base_model.parameters())
        )
        out_file = Path(payload["out_dir"]) / f"rank_{rank}.json"
        out_file.write_text(
            json.dumps(
                {
                    "rank": rank,
                    "local_lgrad_direct": local_lgrad_direct,
                    "grads_all_finite": grads_all_finite,
                    "grads_non_empty": grads_non_empty,
                    "ep_lgrad_synced": float(ep_metrics["L_grad"]),
                    "ep_steps_synced": int(ep_metrics["steps_synced"]),
                    "param_checksum": param_checksum,
                }
            ),
            encoding="utf-8",
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _k12_control_flags_worker(
    rank: int,
    world_size: int,
    port: int,
    out_dir: str,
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
        device = torch.device("cpu")
        # Round 1: Rank 0 signals early_stop=True, watchdog=False; Rank 1 passes (False, False)
        r1 = _ddp_broadcast_control_flags(
            rank == 0, False, device=device, distributed=True
        )
        # Round 2: Rank 0 signals early_stop=False, watchdog=True; Rank 1 passes (False, False)
        r2 = _ddp_broadcast_control_flags(
            False, rank == 0, device=device, distributed=True
        )
        # Round 3: Neither stops
        r3 = _ddp_broadcast_control_flags(
            False, False, device=device, distributed=True
        )
        dist.barrier()
        (Path(out_dir) / f"flags_rank_{rank}.json").write_text(
            json.dumps({"rank": rank, "r1": list(r1), "r2": list(r2), "r3": list(r3)}),
            encoding="utf-8",
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ==============================================================================
# K-10: Uneven-Batch Lockstep Termination Across 2 CPU `gloo` DDP Ranks
# ==============================================================================


def test_ddp_uneven_batch_lockstep_termination(tmp_path: Path) -> None:
    """K-10: Rank 0 yields 3 batches, Rank 1 yields 4 -> both exit cleanly at 3 synced steps."""
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    out_dir = tmp_path / "k10_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    port = _find_free_port()
    payload = {
        "projection_dir": str(proj_dir),
        "pvt_path": str(pvt_path),
        "out_dir": str(out_dir),
    }
    mp.spawn(
        _k10_uneven_batch_worker,
        args=(2, port, payload),
        nprocs=2,
        join=True,
    )

    r0 = json.loads((out_dir / "rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_dir / "rank_1.json").read_text(encoding="utf-8"))
    assert r0["loader_len"] == 3 and r1["loader_len"] == 4
    assert r0["steps_synced"] == 3 and r1["steps_synced"] == 3
    assert r0["n_steps"] == 3 and r1["n_steps"] == 3
    assert r0["n_windows"] == 24 and r1["n_windows"] == 24
    assert math.isfinite(r0["total"]) and math.isfinite(r1["total"])
    assert r0["total"] == pytest.approx(r1["total"], rel=1.0e-6)


# ==============================================================================
# K-11: Asymmetric Steady-Mask L_grad Under 2-Rank DDP (Zero Desync)
# ==============================================================================


def test_ddp_asymmetric_steady_mask_lgrad_no_desync(tmp_path: Path) -> None:
    """K-11: Rank 0 has 0 steady windows, Rank 1 has 4 on step_idx % 4 == 0 -> zero desync."""
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    out_dir = tmp_path / "k11_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    port = _find_free_port()
    payload = {
        "projection_dir": str(proj_dir),
        "pvt_path": str(pvt_path),
        "out_dir": str(out_dir),
    }
    mp.spawn(
        _k11_asymmetric_lgrad_worker,
        args=(2, port, payload),
        nprocs=2,
        join=True,
    )

    r0 = json.loads((out_dir / "rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_dir / "rank_1.json").read_text(encoding="utf-8"))
    assert r0["grads_all_finite"] is True and r1["grads_all_finite"] is True
    assert r0["grads_non_empty"] > 0 and r0["grads_non_empty"] == r1["grads_non_empty"]
    # Rank 0 had 0 steady windows -> local L_grad == 0; Rank 1 had 4 -> local L_grad > 0
    assert r0["local_lgrad_direct"] == pytest.approx(0.0, abs=1.0e-12)
    assert r1["local_lgrad_direct"] > 0.0 and math.isfinite(r1["local_lgrad_direct"])
    # Synced train_one_epoch L_grad matches across both ranks and is strictly positive
    assert r0["ep_steps_synced"] == 1 and r1["ep_steps_synced"] == 1
    assert r0["ep_lgrad_synced"] > 0.0
    assert r0["ep_lgrad_synced"] == pytest.approx(r1["ep_lgrad_synced"], rel=1.0e-6)
    # DDP gradient ALLREDUCE kept parameter weights identical across ranks
    assert r0["param_checksum"] == pytest.approx(r1["param_checksum"], rel=1.0e-5)


# ==============================================================================
# K-12: Fresh-Start State Clearing, Checkpoint Validation & Control-Flag Sync
# ==============================================================================


def test_fresh_start_clears_stale_state_and_syncs_early_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """K-12: Stale ep=20 ckpt cleared under fresh_start=True; 2-rank DDP starts at ep 001 & syncs flags."""
    # 1. Verify checkpoint integrity validator rejects corrupt/incompatible payloads
    valid_dummy = {
        "arch": "pi_gru",
        "epoch": 5,
        "best_val_j": 0.41,
        "eos_loss_mode": "relative_m0",
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
    }
    ok, _ = _validate_resume_checkpoint(valid_dummy, expected_arch="pi_gru", expected_eos_mode="relative_m0")
    assert ok is True
    for bad_patch in (
        {"epoch": 0},
        {"best_val_j": float("nan")},
        {"arch": "pi_lstm"},
        {"eos_loss_mode": "legacy"},
    ):
        cand = {**valid_dummy, **bad_patch}
        bad_ok, _ = _validate_resume_checkpoint(cand, expected_arch="pi_gru", expected_eos_mode="relative_m0")
        assert bad_ok is False, f"Expected integrity rejection for {bad_patch}"

    # 2. Verify 2-rank CPU `gloo` control_flags int32 broadcast for early-stop & watchdog
    flags_dir = tmp_path / "k12_flags"
    flags_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(
        _k12_control_flags_worker,
        args=(2, _find_free_port(), str(flags_dir)),
        nprocs=2,
        join=True,
    )
    f0 = json.loads((flags_dir / "flags_rank_0.json").read_text(encoding="utf-8"))
    f1 = json.loads((flags_dir / "flags_rank_1.json").read_text(encoding="utf-8"))
    assert f0["r1"] == [True, False] and f1["r1"] == [True, False]
    assert f0["r2"] == [False, True] and f1["r2"] == [False, True]
    assert f0["r3"] == [False, False] and f1["r3"] == [False, False]

    # 3. End-to-end 2-rank CPU `gloo` DDP Stage-B with stale epoch=20 state in work_dir & Layer-1 input
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    monkeypatch.setenv("PIPETWIN_PROJECTION_DIR", str(proj_dir))
    monkeypatch.setenv("PIPETWIN_PVT_PATH", str(pvt_path))
    monkeypatch.setenv("PIPETWIN_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("PIPETWIN_FRESH_START", raising=False)

    work_dir = tmp_path / "k12_work"
    runs_dir = work_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Place stale epoch=20 artifacts in local runs_dir AND simulated Layer-1 /kaggle/input/
    stale_ckpt = {
        "arch": "pi_gru",
        "epoch": 20,
        "best_epoch": 16,
        "best_val_j": 0.3852,
        "best_j_hpo": 0.3852,
        "eos_loss_mode": "relative_m0",
        "model_state_dict": {"stale": torch.zeros(1)},
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
    }
    stale_hist = {
        "arch": "pi_gru",
        "epochs": [{"epoch": i} for i in range(1, 21)],
    }
    mock_input_root = tmp_path / "mock_kaggle_input"
    mock_l1_runs = mock_input_root / "pipetwin-v4-1-train-pi-gru" / "runs"
    mock_l1_runs.mkdir(parents=True, exist_ok=True)
    for target_dir in (runs_dir, mock_l1_runs):
        torch.save(stale_ckpt, target_dir / "checkpoint_last.pt")
        torch.save(stale_ckpt, target_dir / "checkpoint_best.pt")
        (target_dir / "metrics_history.json").write_text(json.dumps(stale_hist), encoding="utf-8")

    sb_out = run_stage_b_kernel(
        arch="pi_gru",
        work_dir=work_dir,
        input_root=mock_input_root,
        hparams=_compact_pi_gru_hparams(fresh_start=True),
        stage_b_epochs=2,
        patience=2,
        batch_size=4,
        eval_batch_size=8,
        num_workers=0,
        max_train_steps=2,
        max_val_batches=1,
        max_eval_batches=1,
        run_mhe=False,
        use_ddp=True,
        ddp_world_size=2,
        fresh_start=True,
        allow_cpu_fallback=True,
        enable_mirror=False,
        enable_telemetry=False,
    )

    assert sb_out["watchdog_paused"] is False
    fit_res = sb_out["fit_result"]
    assert fit_res["fresh_start"] is True
    assert fit_res["ddp_enabled"] is True
    assert fit_res["ddp_world_size"] == 2

    # Confirm training started cleanly at ep 001 (NOT ep 21!) and logged synced steps
    hist_epochs = [int(ep["epoch"]) for ep in fit_res["history"]]
    assert hist_epochs == [1, 2], f"Expected clean fresh epochs [1, 2], got {hist_epochs}"
    assert all(int(ep["train"]["steps_synced"]) == 2 for ep in fit_res["history"])

    hist_doc = json.loads((runs_dir / "metrics_history.json").read_text(encoding="utf-8"))
    assert [int(e["epoch"]) for e in hist_doc["epochs"]] == [1, 2]
    assert hist_doc["eos_loss_mode"] == "relative_m0"

    best_ckpt_path = runs_dir / "checkpoint_best.pt"
    assert best_ckpt_path.is_file()
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    ckpt_valid, ckpt_msg = _validate_resume_checkpoint(
        best_ckpt, expected_arch="pi_gru", expected_eos_mode="relative_m0"
    )
    assert ckpt_valid, f"Written checkpoint_best.pt failed integrity check: {ckpt_msg}"
    assert int(best_ckpt["epoch"]) in (1, 2)

    pred_parquet = Path(sb_out["predictions_eval_path"])
    assert pred_parquet.is_file()
    pf = pq.ParquetFile(pred_parquet, memory_map=False)
    expected_cols = [
        "scenario_id",
        "t0_s",
        "split",
        "window_class",
        "model_name",
        "P_ends_pred",
        "linepack_pred_kg",
        "alpha_eps_hat",
        "k_c_hat",
        "eps_drift_hat",
    ]
    assert list(pf.schema_arrow.names) == expected_cols
    assert pf.metadata.num_rows > 0


# ==============================================================================
# K-13: Version 2.1 Metadata, Locked Config Contract & Gate R-1 / R-3 Hygiene
# ==============================================================================


def test_release_gates_r1_r3_v2_1_hygiene() -> None:
    """K-13: v2.1+ version/config contract + Gate R-1 zero leaks + Gate R-3 <= 5 MiB + valid JSONs."""
    ver_tuple = tuple(int(p) for p in pipetwin_train.__version__.split(".")[:3])
    assert ver_tuple >= (2, 1, 0)
    assert DDP_PROCESS_GROUP_TIMEOUT_MINUTES == 5

    # Exact Section 3 locked fresh-start PI-GRU config parity & schema check
    assert LOCKED_PI_GRU_CONFIG_PATH.is_file()
    assert PACKAGED_PI_GRU_CONFIG_PATH.is_file()
    locked_doc = json.loads(LOCKED_PI_GRU_CONFIG_PATH.read_text(encoding="utf-8"))
    packaged_doc = json.loads(PACKAGED_PI_GRU_CONFIG_PATH.read_text(encoding="utf-8"))
    assert locked_doc == packaged_doc

    expected_exact = {
        "arch": "pi_gru",
        "source_trial": 6,
        "source_study": "pipetwin_v4_1_pi_gru_proj_1h_lh13_lf168_modal_scada_v1_budget",
        "hidden_dim": 192,
        "num_layers": 2,
        "dropout": 0.01,
        "hist_flow_drop_prob": 0.45,
        "hist_dp_jitter_std": 0.05,
        "barotropic_mass_skip": True,
        "drift_debias_boundary": True,
        "learning_rate": 0.0021,
        "weight_decay": 0.0001,
        "w1": 1.0,
        "w2": 0.44,
        "w3": 0.08,
        "w4": 1.0,
        "w5": 0.10,
        "eos_loss_mode": "relative_m0",
        "eos_rel_tol": 0.02,
        "l_grad_mask_mode": "per_timestep_future_calm",
        "l_grad_flow_tol_kg_s": 0.25,
        "epochs": 80,
        "patience": 12,
        "batch_size_per_gpu": 256,
        "warmup_e_start": 3,
        "warmup_e_ramp": 5,
        "grad_every_n_steps": 4,
        "max_grad_samples": 32,
        "fresh_start": True,
    }
    assert locked_doc == expected_exact

    # Gate R-1 zero leaks, Gate R-3 <= 5 MiB cap, and valid JSON manifests
    scan_roots = [
        REPO_ROOT / "kaggle",
        REPO_ROOT / "specs",
        REPO_ROOT / "tests" / "kaggle",
    ]
    explicit_files = [
        REPO_ROOT / "scripts" / "push_kaggle_assets.sh",
        REPO_ROOT / "scripts" / "pull_kaggle_results.sh",
        REPO_ROOT / "scripts" / "prod8k_ops.py",
    ]
    files_to_check: List[Path] = list(explicit_files)
    for root in scan_roots:
        if not root.is_dir():
            continue
        for fp in sorted(root.rglob("*")):
            if fp.is_file() and "__pycache__" not in fp.parts:
                files_to_check.append(fp)

    violations: List[str] = []
    oversized: List[str] = []
    invalid_json: List[str] = []
    for fp in files_to_check:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        size_b = fp.stat().st_size
        if size_b > vr.MAX_FILE_SIZE_BYTES:
            oversized.append(f"{rel}: {size_b:,} B > {vr.MAX_FILE_SIZE_BYTES:,} B")
        for v in vr.scan_filename_for_leaks(rel):
            violations.append(v.format_line())
        if fp.suffix.lower() == ".json":
            try:
                json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                invalid_json.append(f"{rel}: {exc}")
        if fp.suffix.lower() in vr.TEXT_SCAN_EXTENSIONS:
            text = fp.read_text(encoding="utf-8", errors="replace")
            for v in vr.scan_text_for_leaks(text, rel):
                violations.append(v.format_line())

    assert not violations, "Gate R-1 forbidden token(s) found:\n" + "\n".join(violations)
    assert not oversized, "Gate R-3 oversized file(s) found:\n" + "\n".join(oversized)
    assert not invalid_json, "Invalid JSON manifest(s) found:\n" + "\n".join(invalid_json)

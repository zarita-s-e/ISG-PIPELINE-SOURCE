"""Verification suite for SPEC-KAGGLE-NEXT-V1.1 (`pipetwin-train-lib` v2 patches).

Author: Phd. PE. S. E. ZARITA

Implements the Section 5 Pre-Push Verification Matrix:
- K-05 (`test_option_a_eos_loss_math_and_fp16_safety`):
  Verifies exact dimensionless relative-M0 EOS loss against hand-computed reference,
  asserts finite float32 output & non-zero gradients to `P_ends_fut` and `mode_psi`
  under `autocast(enabled=True, dtype=torch.float16)` on M0 = 2.15e7 kg tensors,
  and confirms a 137 t inventory error produces L_eos_rel ~ 0.102 (~13.9% share at w3=0.08).
- K-06 (`test_dual_worker_journal_storage_zero_duplicate_trials`):
  Spawns 2 concurrent worker processes against `JournalStorage(JournalFileBackend(...))`
  with 2 parent-enqueued trials and 3 s stagger; asserts 0 duplicate trial claims
  and 0 `ValueError: Cannot tell a COMPLETE trial` exceptions.
- K-07 (`test_graceful_export_when_one_worker_fails`):
  Simulates 1 worker exiting non-zero after >= 1 trial completes; asserts
  `run_optuna_hpo()` logs `[WARN]`, exports valid `best_hparams.json`,
  `hpo_summary.json`, and `trials_table.csv` with `"eos_loss_mode": "relative_m0"`,
  dispatches `COMPLETED_WITH_WARN` telemetry, and exits cleanly without `RuntimeError`.
- K-08 (`test_pi_gru_stage_b_trial06_option_a_dry_run`):
  Loads `kaggle/kernels/train_pi_gru/best_hparams_pi_gru.json`, verifies legacy v1
  override protection, runs a 2-step CPU Stage-B train + 2-iter L-BFGS MHE pass,
  and verifies `TorchPVTTable` parity < 1e-4, Option A metadata persistence, and
  valid 10-column `predictions_eval.parquet` schema.
- K-09 (`test_release_gates_r1_r3_hygiene`):
  Verifies Gate R-1 zero enterprise/regional identifier leaks and Gate R-3 <= 5 MiB
  artifact hygiene across all modified `kaggle/`, `scripts/`, `specs/`, and
  `tests/kaggle/` files.
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
    DEFAULT_EOS_LOSS_MODE,
    DEFAULT_EOS_REL_TOL,
    DSTIReconstructor,
    PhysicsInformedLoss,
    PipelineNormalizer,
    SEARCH_SPACES,
    SEEDED_DEFAULT_TRIALS,
    TelemetryNotifier,
    TorchPVTTable,
    WatchdogTimer,
    compute_eos_loss_relative_m0,
    create_optuna_journal_storage,
    discover_projection_assets,
    extract_loss_weights,
    load_stage_b_hparams,
    make_dataloader,
    resolve_optuna_study_name,
    run_optuna_hpo,
    run_stage_b_kernel,
    verify_pvt_parity,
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


# ------------------------------------------------------------------------------
# Module-level multiprocessing worker helpers (picklable under `spawn`)
# ------------------------------------------------------------------------------


def _k06_journal_worker(
    worker_id: int,
    journal_path: str,
    study_name: str,
    n_target: int,
    stagger_s: float,
    result_queue: Any,
) -> None:
    """Spawned worker for K-06 testing Optuna JournalStorage concurrent claiming."""
    import optuna

    if worker_id > 0 and stagger_s > 0.0:
        time.sleep(float(worker_id) * float(stagger_s))

    storage = create_optuna_journal_storage(journal_path)
    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=optuna.samplers.TPESampler(
            seed=20261205 + worker_id * 101,
            n_startup_trials=4,
            multivariate=True,
        ),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=6, max_resource=18, reduction_factor=3
        ),
    )

    claimed: List[int] = []
    errors: List[str] = []

    def _obj(trial: Any) -> float:
        claimed.append(int(trial.number))
        hd = trial.suggest_categorical("hidden_dim", [192, 256])
        nl = trial.suggest_categorical("num_layers", [2, 3])
        drop = trial.suggest_float("dropout", 0.0, 0.025)
        lr = trial.suggest_float("learning_rate", 8.0e-4, 2.5e-3, log=True)
        w2 = trial.suggest_float("w2", 0.25, 0.60)
        w3 = trial.suggest_float("w3", 0.03, 0.20, log=True)
        # Hold trial in flight long enough (> 3 s stagger) so worker 0 and worker 1 truly overlap
        time.sleep(2.2)
        return float(0.30 + 0.001 * trial.number + 0.0 * (hd + nl + drop + lr + w2 + w3))

    try:
        while True:
            trials = study.trials
            n_active_or_done = sum(
                1
                for t in trials
                if t.state.name in ("COMPLETE", "PRUNED", "RUNNING")
            )
            if n_active_or_done >= n_target:
                break
            study.optimize(_obj, n_trials=1)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    result_queue.put({"worker_id": worker_id, "claimed": claimed, "errors": errors})


def _k07_mock_worker_entry(
    worker_id: int,
    device_index: Optional[int],
    payload: Dict[str, Any],
    coord_lock: Any,
    watchdog_event: Any,
) -> None:
    """Simulated dual worker for K-07: worker 0 completes 1 trial; worker 1 crashes with exit code 1."""
    import optuna

    if worker_id == 1:
        time.sleep(0.3)
        sys.exit(1)

    storage = create_optuna_journal_storage(payload["journal_path"])
    study = optuna.load_study(
        study_name=payload["study_name"],
        storage=storage,
    )

    def _obj(trial: Any) -> float:
        trial.suggest_categorical("hidden_dim", [192, 256])
        trial.suggest_categorical("num_layers", [2, 3])
        trial.suggest_float("dropout", 0.0, 0.025)
        trial.suggest_float("learning_rate", 8.0e-4, 2.5e-3, log=True)
        trial.suggest_float("w2", 0.25, 0.60)
        trial.suggest_float("w3", 0.03, 0.20, log=True)
        trial.set_user_attr("best_epoch", 18)
        trial.set_user_attr("n_params", 969392)
        trial.set_user_attr("device", "cuda:0")
        return 0.3378

    study.optimize(_obj, n_trials=1)


def _k07_all_fail_worker_entry(
    worker_id: int,
    device_index: Optional[int],
    payload: Dict[str, Any],
    coord_lock: Any,
    watchdog_event: Any,
) -> None:
    """Simulated crash where every worker fails before any trial completes."""
    sys.exit(1)


# ==============================================================================
# K-05: Option A EOS Loss Math, Gradient Share & FP16 Autocast Safety
# ==============================================================================


def test_option_a_eos_loss_math_and_fp16_safety(tmp_path: Path) -> None:
    """K-05: Exact Option A relative-M0 math, 137 t calibration, and FP16 autocast grad flow."""
    # 1. Hand-computed reference check on nominal Saharan inventory (21,494 t) & 137 t error
    m0_nominal_kg = 2.1494e7  # 21,494 t
    err_137t_kg = 1.37e5      # 137 t
    m_ref_expected = 0.02 * m0_nominal_kg  # 429,880 kg (429.88 t)
    expected_loss_137t = (err_137t_kg / m_ref_expected) ** 2  # ~0.10157

    m0_t = torch.full((4, 1), m0_nominal_kg, dtype=torch.float32)
    lp_true = torch.full((4, 168, 1), m0_nominal_kg, dtype=torch.float32)
    lp_pred = lp_true + err_137t_kg

    l_eos_137t = compute_eos_loss_relative_m0(
        lp_pred, lp_true, m0_t, eos_rel_tol=0.02, m_floor_kg=1.0e5
    )
    assert l_eos_137t.dtype == torch.float32
    assert torch.isfinite(l_eos_137t)
    assert float(l_eos_137t.item()) == pytest.approx(expected_loss_137t, rel=1.0e-5)
    assert float(l_eos_137t.item()) == pytest.approx(0.102, abs=0.002)

    # Verify gradient share against Trial 06 non-EOS subtotal (0.0504) at w3 = 0.08 -> ~13.9% in [8%, 15%]
    w3 = 0.08
    non_eos_subtotal = 0.0504
    eos_share = (w3 * float(l_eos_137t.item())) / (non_eos_subtotal + w3 * float(l_eos_137t.item()))
    assert 0.08 <= eos_share <= 0.15, f"Expected EOS share in [8%, 15%], got {eos_share:.4f}"

    # Verify M_floor clamp protects against near-zero m0
    l_floor = compute_eos_loss_relative_m0(
        torch.full((2, 168), 2.0e5),
        torch.full((2, 168), 1.0e5),
        torch.zeros((2, 1)),
        eos_rel_tol=0.02,
        m_floor_kg=1.0e5,
    )
    assert float(l_floor.item()) == pytest.approx(1.0, rel=1.0e-6)

    # 2. Full PhysicsInformedLoss inside FP16 autocast on M0 = 2.15e7 kg tensors:
    #    must return finite float32 loss and non-zero gradients to P_ends_fut and mode_psi
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    assets = discover_projection_assets(projection_dir=proj_dir, pvt_path=pvt_path)
    normalizer = PipelineNormalizer.from_json(assets["normalization_path"])
    dsti = DSTIReconstructor(assets["modal_basis_path"])
    pvt_table = TorchPVTTable(assets["pvt_path"])

    loader = make_dataloader(
        assets["projection_dir"],
        "train",
        batch_size=4,
        shuffle=False,
        num_workers=0,
        seed=20261205,
        epoch=0,
    )
    batch = next(iter(loader))
    # Force explicit M0 = 2.15e7 kg scale to verify FP16 overflow guard
    batch["m0_eos"] = torch.full((4, 1), 2.15e7, dtype=torch.float32)

    p_ends = (batch["P_ends_fut"].float() + 0.25).detach().clone().requires_grad_(True)
    mode_psi = (batch["mode_psi"].float() + 0.05).detach().clone().requires_grad_(True)
    p_nodes = dsti(p_ends, mode_psi)
    preds = {
        "P_ends_fut": p_ends,
        "mode_dP_bar": batch["mode_dP_bar"].float().clone().requires_grad_(True),
        "mode_psi": mode_psi,
        "delta_F_seg": batch["delta_F_seg"].float().clone().requires_grad_(True),
        "linepack_kg": batch["linepack_kg"].float().clone().requires_grad_(True),
        "P_nodes_fut": p_nodes,
    }

    criterion = PhysicsInformedLoss(
        pvt_table=pvt_table,
        normalizer=normalizer,
        w1=1.0,
        w2=0.44,
        w3=0.08,
        w4=1.0,
        w5=0.10,
        e_start=3,
        e_ramp=5,
        eos_loss_mode="relative_m0",
        eos_rel_tol=0.02,
    )
    assert criterion.eos_loss_mode == DEFAULT_EOS_LOSS_MODE
    assert criterion.eos_rel_tol == pytest.approx(DEFAULT_EOS_REL_TOL)

    with torch.amp.autocast(device_type="cpu", enabled=True, dtype=torch.float16):
        out = criterion(preds, batch, epoch=8, model=None, compute_grad_penalty=False)

    l_eos = out["L_eos"]
    assert l_eos.dtype == torch.float32
    assert torch.isfinite(l_eos) and float(l_eos.item()) > 0.0
    assert out["total"].dtype == torch.float32
    assert torch.isfinite(out["total"])

    # Verify non-zero finite gradients directly from L_eos into BOTH P_ends_fut and mode_psi
    g_p_ends, g_mode_psi = torch.autograd.grad(l_eos, (p_ends, mode_psi))
    assert torch.isfinite(g_p_ends).all() and float(g_p_ends.abs().sum().item()) > 0.0
    assert torch.isfinite(g_mode_psi).all() and float(g_mode_psi.abs().sum().item()) > 0.0


# ==============================================================================
# K-06: Dual-Worker JournalStorage Zero Duplicate Trials & Zero Race Errors
# ==============================================================================


def test_dual_worker_journal_storage_zero_duplicate_trials(tmp_path: Path) -> None:
    """K-06: 2 spawned workers on JournalStorage(JournalFileBackend) with 3 s stagger -> 0 dupes."""
    optuna = pytest.importorskip("optuna")

    journal_path = (tmp_path / "optuna_pi_lstm.log").resolve()
    study_name = resolve_optuna_study_name("pi_lstm")
    assert study_name.endswith("_v2_eosrel"), f"Expected _v2_eosrel study suffix, got {study_name}"

    storage = create_optuna_journal_storage(journal_path)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=20261205, n_startup_trials=4, multivariate=True),
        pruner=optuna.pruners.HyperbandPruner(min_resource=6, max_resource=18, reduction_factor=3),
        load_if_exists=True,
    )
    # Parent-only enqueue of the 2 seeded pi_lstm trials
    for seed_hp in SEEDED_DEFAULT_TRIALS["pi_lstm"]:
        study.enqueue_trial(dict(seed_hp))

    ctx = mp.get_context("spawn")
    res_q = ctx.Queue()
    n_target = 4
    procs = [
        ctx.Process(
            target=_k06_journal_worker,
            args=(wid, str(journal_path), study_name, n_target, 3.0, res_q),
        )
        for wid in (0, 1)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"Worker {p.name} failed with exitcode={p.exitcode}"

    results = [res_q.get(timeout=5) for _ in range(2)]
    all_errors = [err for r in results for err in r["errors"]]
    assert not all_errors, f"Worker errors encountered: {all_errors}"

    all_claimed = [num for r in results for num in r["claimed"]]
    assert len(all_claimed) == len(set(all_claimed)), (
        f"Duplicate trial claims detected across workers: {results}"
    )
    assert set(all_claimed) >= {0, 1}, f"Expected both enqueued trials 0 and 1 claimed: {results}"
    assert all(len(r["claimed"]) >= 1 for r in results), (
        f"Expected both workers to execute at least one trial: {results}"
    )

    reloaded = optuna.load_study(study_name=study_name, storage=create_optuna_journal_storage(journal_path))
    complete_nums = [t.number for t in reloaded.trials if t.state.name == "COMPLETE"]
    assert len(complete_nums) >= n_target
    # Verify Trial 0 and Trial 1 got the exact parent-enqueued pi_lstm defaults
    t0_params = reloaded.trials[0].params
    t1_params = reloaded.trials[1].params
    assert t0_params["hidden_dim"] == 192 and t0_params["num_layers"] == 2
    assert t0_params["w3"] == pytest.approx(0.08)
    assert t1_params["hidden_dim"] == 256 and t1_params["num_layers"] == 2
    assert t1_params["w3"] == pytest.approx(0.10)


# ==============================================================================
# K-07: Graceful Worker-Exit Recovery & Guaranteed Export
# ==============================================================================


def test_graceful_export_when_one_worker_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """K-07: 1 worker exits non-zero after >= 1 trial completes -> WARN + clean export + exit 0."""
    pytest.importorskip("optuna")
    from pipetwin_train import hpo_runner

    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    assets = discover_projection_assets(projection_dir=proj_dir, pvt_path=pvt_path)

    # Patch worker target to our deterministic 1-pass / 1-crash multiprocessing worker
    monkeypatch.setattr(hpo_runner, "_parallel_gpu_hpo_worker_entry", _k07_mock_worker_entry)

    work_dir = tmp_path / "k07_graceful_work"
    telemetry = TelemetryNotifier(enabled=True)

    summary = run_optuna_hpo(
        arch="pi_lstm",
        assets=assets,
        work_dir=work_dir,
        config={
            "N_TRIALS": 2,
            "HPO_MIN_EPOCHS": 6,
            "HPO_MAX_EPOCHS": 18,
            "WORKER_STAGGER_S": 0.0,
        },
        watchdog=WatchdogTimer(max_hours=10.5),
        telemetry=telemetry,
        num_gpu_workers=2,
        allow_cpu_fallback=True,
        exit_on_watchdog=False,
    )

    captured = capsys.readouterr()
    assert "[WARN]" in captured.out, f"Expected [WARN] log on partial worker failure, got:\n{captured.out}"
    assert summary["n_complete"] >= 1
    assert summary["eos_loss_mode"] == "relative_m0"
    assert summary["eos_rel_tol"] == pytest.approx(0.02)
    assert summary["worker_warnings"], "Expected non-empty worker_warnings in summary"

    runs_dir = work_dir / "runs"
    best_hp_file = runs_dir / "best_hparams.json"
    summary_file = runs_dir / "hpo_summary.json"
    trials_csv = runs_dir / "trials_table.csv"
    assert best_hp_file.is_file()
    assert summary_file.is_file()
    assert trials_csv.is_file()

    best_doc = json.loads(best_hp_file.read_text(encoding="utf-8"))
    sum_doc = json.loads(summary_file.read_text(encoding="utf-8"))
    assert best_doc["eos_loss_mode"] == "relative_m0"
    assert best_doc["eos_rel_tol"] == pytest.approx(0.02)
    assert sum_doc["eos_loss_mode"] == "relative_m0"
    assert sum_doc["eos_rel_tol"] == pytest.approx(0.02)
    with trials_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert any(r["state"] == "COMPLETE" for r in rows)

    assert any(ev["event_type"] == "COMPLETED_WITH_WARN" for ev in telemetry.sent_events), (
        f"Expected COMPLETED_WITH_WARN telemetry event, got: {telemetry.sent_events}"
    )

    # Also verify RuntimeError IS raised when ALL workers fail with 0 completed trials
    monkeypatch.setattr(hpo_runner, "_parallel_gpu_hpo_worker_entry", _k07_all_fail_worker_entry)
    with pytest.raises(RuntimeError, match="0 completed trials"):
        run_optuna_hpo(
            arch="pi_lstm",
            assets=assets,
            work_dir=tmp_path / "k07_zero_complete_work",
            config={"N_TRIALS": 2, "WORKER_STAGGER_S": 0.0},
            num_gpu_workers=2,
            allow_cpu_fallback=True,
            exit_on_watchdog=False,
        )


# ==============================================================================
# K-08: Locked PI-GRU Trial 06 Option A Stage-B Dry Run & Search-Space Sanity
# ==============================================================================


def test_pi_gru_stage_b_trial06_option_a_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """K-08: Locked best_hparams_pi_gru.json load, legacy override guard, 2-step Stage-B + MHE."""
    assert LOCKED_PI_GRU_CONFIG_PATH.is_file(), f"Missing {LOCKED_PI_GRU_CONFIG_PATH}"
    assert PACKAGED_PI_GRU_CONFIG_PATH.is_file(), f"Missing {PACKAGED_PI_GRU_CONFIG_PATH}"
    locked_doc = json.loads(LOCKED_PI_GRU_CONFIG_PATH.read_text(encoding="utf-8"))
    packaged_doc = json.loads(PACKAGED_PI_GRU_CONFIG_PATH.read_text(encoding="utf-8"))
    assert locked_doc == packaged_doc, "Kernel locked JSON and packaged config copy must match exactly"

    assert locked_doc["arch"] == "pi_gru"
    assert locked_doc["hidden_dim"] == 192
    assert locked_doc["num_layers"] == 2
    assert locked_doc["dropout"] == pytest.approx(0.01)
    assert locked_doc["learning_rate"] == pytest.approx(0.0021)
    assert locked_doc["w2"] == pytest.approx(0.44)
    assert locked_doc["w3"] == pytest.approx(0.08)
    assert locked_doc["eos_loss_mode"] == "relative_m0"
    assert locked_doc["eos_rel_tol"] == pytest.approx(0.02)
    assert locked_doc["warmup_e_start"] == 3
    assert locked_doc["warmup_e_ramp"] == 5

    # Verify calibrated v2 search space contracts (Patch 5)
    assert SEARCH_SPACES["pi_lstm"]["hidden_dim"] == [192, 256]
    assert SEARCH_SPACES["pi_lstm"]["dropout"] == (0.0, 0.025)
    assert SEARCH_SPACES["pi_lstm"]["w3"] == (0.03, 0.20)
    assert SEARCH_SPACES["fno_film"]["fourier_modes"] == [16, 24, 32, 48]
    assert SEARCH_SPACES["transformer"]["learning_rate"] == (1.5e-4, 1.5e-3)

    # Verify legacy v1 best_hparams.json (w3=0.289, no eos_loss_mode) does NOT override locked v2 config
    legacy_runs = tmp_path / "legacy_runs"
    legacy_runs.mkdir(parents=True, exist_ok=True)
    (legacy_runs / "best_hparams.json").write_text(
        json.dumps({"arch": "pi_gru", "hparams": {"hidden_dim": 192, "num_layers": 2, "w3": 0.289}}),
        encoding="utf-8",
    )
    resolved_hp, hp_src = load_stage_b_hparams(
        "pi_gru",
        legacy_runs,
        batch_size=256,
        fallback_hparams_path=LOCKED_PI_GRU_CONFIG_PATH,
    )
    assert hp_src == str(LOCKED_PI_GRU_CONFIG_PATH)
    lw = extract_loss_weights(resolved_hp)
    assert lw["w2"] == pytest.approx(0.44)
    assert lw["w3"] == pytest.approx(0.08)
    assert lw["w4"] == pytest.approx(1.0)
    assert lw["w5"] == pytest.approx(0.10)

    # Full 2-step CPU Stage-B train + 2-iter L-BFGS MHE pass using locked PI-GRU config
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    monkeypatch.setenv("PIPETWIN_PROJECTION_DIR", str(proj_dir))
    monkeypatch.setenv("PIPETWIN_PVT_PATH", str(pvt_path))
    monkeypatch.setenv("PIPETWIN_ALLOW_CPU_FALLBACK", "1")

    pvt = TorchPVTTable(pvt_path)
    parity = verify_pvt_parity(
        proj_dir, pvt, modal_basis_path=proj_dir / "modal_basis.npz", tol=1.0e-4, max_checked=32
    )
    assert parity["max_rel_err"] < 1.0e-4

    sb_work = tmp_path / "k08_stage_b_work"
    sb_out = run_stage_b_kernel(
        arch="pi_gru",
        work_dir=sb_work,
        input_root=tmp_path / "empty_in",
        fallback_hparams_path=LOCKED_PI_GRU_CONFIG_PATH,
        stage_b_epochs=1,
        patience=2,
        batch_size=8,
        eval_batch_size=16,
        num_workers=0,
        max_train_steps=2,
        max_val_batches=1,
        max_eval_batches=1,
        run_mhe=True,
        mhe_splits=("ood_v4_0_corner_mhe",),
        mhe_window_hours=24,
        mhe_max_iter=2,
        mhe_max_scenarios=1,
        use_ddp=False,
        allow_cpu_fallback=True,
        enable_mirror=False,
        enable_telemetry=False,
    )

    assert sb_out["watchdog_paused"] is False
    fit_res = sb_out["fit_result"]
    assert fit_res["hparams"]["hidden_dim"] == 192
    assert fit_res["hparams"]["num_layers"] == 2
    assert fit_res["hparams"]["w3"] == pytest.approx(0.08)
    assert fit_res["hparams"]["eos_loss_mode"] == "relative_m0"

    runs_dir = sb_work / "runs"
    hist_doc = json.loads((runs_dir / "metrics_history.json").read_text(encoding="utf-8"))
    assert hist_doc["eos_loss_mode"] == "relative_m0"
    assert hist_doc["eos_rel_tol"] == pytest.approx(0.02)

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
# K-09: Release Gate R-1 (Zero-Leak) & Gate R-3 (Hygiene) on Kaggle v2 Assets
# ==============================================================================


def test_release_gates_r1_r3_hygiene() -> None:
    """K-09: Zero Gate R-1 leaks and <= 5 MiB Gate R-3 cap across kaggle/, scripts/, specs/, tests/kaggle/."""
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
    for fp in files_to_check:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        size_b = fp.stat().st_size
        if size_b > vr.MAX_FILE_SIZE_BYTES:
            oversized.append(f"{rel}: {size_b:,} B > {vr.MAX_FILE_SIZE_BYTES:,} B")
        for v in vr.scan_filename_for_leaks(rel):
            violations.append(v.format_line())
        if fp.suffix.lower() in vr.TEXT_SCAN_EXTENSIONS:
            text = fp.read_text(encoding="utf-8", errors="replace")
            for v in vr.scan_text_for_leaks(text, rel):
                violations.append(v.format_line())

    assert not violations, "Gate R-1 forbidden token(s) found:\n" + "\n".join(violations)
    assert not oversized, "Gate R-3 oversized file(s) found:\n" + "\n".join(oversized)

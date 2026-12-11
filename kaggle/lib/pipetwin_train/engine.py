"""FP16 AMP training engine, Dual-T4 DDP launcher, and 10.5 h watchdog for PipeTwin-450.

Implements SPEC-KAGGLE-TRAIN-V1.0 runtime training core:
- ``WatchdogTimer(max_hours=10.5)``: checked before every trial and every epoch;
  flushes checkpoints, invokes ``ArtifactMirror.sync()``, emits a ``WATCHDOG_PAUSED``
  webhook alert, and exits cleanly with ``sys.exit(0)``.
- FP16 AMP (``torch.amp.autocast("cuda", dtype=torch.float16)`` + ``GradScaler``)
  on CUDA, and clean ``float32`` on CPU.
- ``DistributedDataParallel`` (DDP) across ``2x Tesla T4`` GPUs via
  ``torch.multiprocessing.spawn`` (``nccl``, ``batch_size=256`` per GPU = ``512``
  effective), with seamless single-GPU and CPU execution.
- Stage-B full training driver (100% train, 80 epochs, patience 12, standard
  ``e_start=5, e_ramp=10`` warmup), atomic ``checkpoint_last.pt`` /
  ``checkpoint_best.pt`` auto-resume, and periodic ``ArtifactMirror.sync()`` +
  progress telemetry every 5 epochs.
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .data_loader import (
    PipelineNormalizer,
    WINDOW_CLASSES,
    make_dataloader,
    set_dataloader_epoch,
)
from .models import (
    DEFAULT_BAROTROPIC_MASS_SKIP,
    DEFAULT_DRIFT_DEBIAS_BOUNDARY,
    DEFAULT_HIST_DP_JITTER_STD,
    DEFAULT_HIST_FLOW_DROP_PROB,
    DEFAULT_HPARAMS,
    build_model,
    count_parameters,
    maybe_compile_model,
    unwrap_model,
)
from .persistence import (
    ArtifactMirror,
    clear_stale_training_state,
    normalize_arch,
    resolve_runs_dir,
    save_checkpoint_atomic,
    save_json_atomic,
)
from .physics import (
    DEFAULT_EOS_LOSS_MODE,
    DEFAULT_EOS_REL_TOL,
    DEFAULT_L_GRAD_FLOW_TOL_KG_S,
    DEFAULT_L_GRAD_MASK_MODE,
    DSTIReconstructor,
    PhysicsInformedLoss,
    TorchPVTTable,
)
from .telemetry import StructuredRunLogger, TelemetryNotifier, write_sha256_manifest


DEFAULT_MAX_SESSION_HOURS: float = 10.5
DEFAULT_SEED: int = 20261205
DDP_PROCESS_GROUP_TIMEOUT_MINUTES: int = 5


# ---------------------------------------------------------------------------
# Seeding, Device & FP16 AMP Helpers
# ---------------------------------------------------------------------------


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs consistently."""
    seed_i = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_i)
    random.seed(seed_i)
    np.random.seed(seed_i)
    torch.manual_seed(seed_i)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_i)
        torch.cuda.manual_seed_all(seed_i)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = bool(torch.cuda.is_available())


def detect_device_and_amp(
    allow_cpu_fallback: bool = True,
    *,
    device_index: Optional[int] = None,
    prefer_fp16: bool = True,
) -> Tuple[torch.device, Optional[torch.dtype], bool]:
    """Select compute device and AMP precision policy.

    Policy (SPEC-KAGGLE-TRAIN-V1.0):
    - CUDA (Kaggle 2x Tesla T4 / SM 7.5): ``torch.float16`` autocast + ``GradScaler``.
      (When ``prefer_fp16=False`` on SM >= 8 GPUs, uses ``bfloat16`` without scaler.)
    - CPU (when ``allow_cpu_fallback=True``): clean ``float32``, no autocast, no scaler.
    """
    if torch.cuda.is_available():
        idx = 0 if device_index is None else int(device_index)
        device = torch.device(f"cuda:{idx}")
        props = torch.cuda.get_device_properties(idx)
        if prefer_fp16:
            amp_dtype: Optional[torch.dtype] = torch.float16
            use_scaler = True
        else:
            try:
                bf16_ok = bool(
                    props.major >= 8
                    and torch.cuda.is_bf16_supported(including_emulation=False)
                )
            except TypeError:
                bf16_ok = bool(props.major >= 8 and torch.cuda.is_bf16_supported())
            if bf16_ok:
                amp_dtype = torch.bfloat16
                use_scaler = False
            else:
                amp_dtype = torch.float16
                use_scaler = True
        return device, amp_dtype, use_scaler

    if not allow_cpu_fallback:
        raise RuntimeError(
            "No CUDA GPU detected! Attach Kaggle GPU T4 x2 accelerator or pass "
            "allow_cpu_fallback=True (PIPETWIN_ALLOW_CPU_FALLBACK=1) for CPU dry-runs."
        )
    return torch.device("cpu"), None, False


def make_amp_autocast(
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Any:
    """Return a CUDA FP16/BF16 autocast context on CUDA, or a no-op context on CPU."""
    use_amp = (
        device.type == "cuda"
        and amp_dtype is not None
        and amp_dtype in (torch.float16, torch.bfloat16)
    )
    if not use_amp:
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)


def _move_batch_to_device(
    batch: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    non_blocking = device.type == "cuda"
    out: Dict[str, Any] = {}
    for key, val in batch.items():
        if isinstance(val, torch.Tensor):
            out[key] = val.to(device, non_blocking=non_blocking)
        else:
            out[key] = val
    return out


def extract_loss_weights(
    hparams: Mapping[str, Any],
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """Resolve 5-term PhysicsInformedLoss weights ``(w1..w5)`` (supporting ``w_modal``/``w_grad`` aliases)."""
    cfg_w = dict((config or {}).get("LOSS_WEIGHTS") or {})
    w4_val = hparams.get("w4", hparams.get("w_modal", cfg_w.get("w4", 1.00)))
    w5_val = hparams.get("w5", hparams.get("w_grad", cfg_w.get("w5", 0.10)))
    return {
        "w1": float(hparams.get("w1", cfg_w.get("w1", 1.0))),
        "w2": float(hparams.get("w2", cfg_w.get("w2", 0.25))),
        "w3": float(hparams.get("w3", cfg_w.get("w3", 0.08))),
        "w4": float(w4_val),
        "w5": float(w5_val),
    }


def _shutdown_dataloader_workers(loader: Any) -> None:
    """Cleanly terminate persistent DataLoader worker pools."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        try:
            iterator._shutdown_workers()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 10.5 h Wall-Clock Watchdog Timer
# ---------------------------------------------------------------------------


class WatchdogTimer:
    """Wall-clock watchdog enforcing the Kaggle 10.5 h safe pause budget.

    Checks ``elapsed_h = (time.time() - start_time) / 3600.0`` before every
    trial and every epoch. When ``elapsed_h >= max_hours``, flushes checkpoints
    (via ``on_pause``), calls ``ArtifactMirror.sync()``, emits a
    ``WATCHDOG_PAUSED`` webhook alert, and exits cleanly with ``sys.exit(0)``.
    """

    def __init__(
        self,
        max_hours: float = DEFAULT_MAX_SESSION_HOURS,
        start_time: Optional[float] = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.max_hours = max(0.0, float(max_hours))
        self._clock = clock
        self.start_time = float(self._clock() if start_time is None else start_time)

    def elapsed_hours(self, now: Optional[float] = None) -> float:
        t_now = float(self._clock() if now is None else now)
        return max(0.0, (t_now - self.start_time) / 3600.0)

    def remaining_hours(self, now: Optional[float] = None) -> float:
        return max(0.0, self.max_hours - self.elapsed_hours(now=now))

    def should_stop(self, now: Optional[float] = None) -> bool:
        return self.elapsed_hours(now=now) >= self.max_hours

    def status(self, now: Optional[float] = None) -> Dict[str, Any]:
        elapsed = self.elapsed_hours(now=now)
        return {
            "elapsed_h": float(elapsed),
            "max_hours": float(self.max_hours),
            "remaining_h": float(max(0.0, self.max_hours - elapsed)),
            "exceeded": bool(elapsed >= self.max_hours),
        }

    def check_and_pause(
        self,
        *,
        arch: str,
        stage: str,
        mirror: Optional[ArtifactMirror] = None,
        telemetry: Optional[TelemetryNotifier] = None,
        on_pause: Optional[Callable[[], None]] = None,
        resume_hint: Optional[str] = None,
        exit_process: bool = True,
        now: Optional[float] = None,
    ) -> bool:
        """Check wall-clock budget; flush, mirror, alert, and ``sys.exit(0)`` if exceeded."""
        elapsed_h = self.elapsed_hours(now=now)
        if elapsed_h < self.max_hours:
            return False

        if on_pause is not None:
            on_pause()

        if mirror is not None:
            mirror.sync(reason="watchdog_paused")

        if telemetry is not None:
            telemetry.send_watchdog_paused(
                arch=arch,
                stage=stage,
                elapsed_h=elapsed_h,
                resume_hint=resume_hint,
            )

        print(
            "\n" + "=" * 78 + "\n"
            f" [WATCHDOG_PAUSED] {arch} {stage} | elapsed={elapsed_h:.2f}h >= "
            f"max_hours={self.max_hours:.2f}h.\n"
            f" Checkpoints flushed & ArtifactMirror synced."
            + (f" ({resume_hint})" if resume_hint else "")
            + "\n"
            + "=" * 78
        )
        if exit_process:
            sys.exit(0)
        return True


# ---------------------------------------------------------------------------
# Gate C.4 Stratified Metrics & Composite HPO Objective J_HPO
# ---------------------------------------------------------------------------


def compute_stratified_metrics(
    p_pred: np.ndarray,
    p_true: np.ndarray,
    lp_pred: np.ndarray,
    lp_true: np.ndarray,
    window_classes: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute Gate C.4 class-stratified pressure [bar] and linepack [kg/t] metrics."""
    p_p = np.asarray(p_pred, dtype=np.float64)
    p_t = np.asarray(p_true, dtype=np.float64)
    lp_p = np.asarray(lp_pred, dtype=np.float64)
    lp_t = np.asarray(lp_true, dtype=np.float64)
    if lp_p.ndim == 3 and lp_p.shape[-1] == 1:
        lp_p = lp_p[..., 0]
    if lp_t.ndim == 3 and lp_t.shape[-1] == 1:
        lp_t = lp_t[..., 0]

    n_total = int(p_p.shape[0])
    wc_arr = np.asarray([str(c) for c in window_classes], dtype=object)

    def _subset_metrics(mask: np.ndarray) -> Dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {
                "n_windows": 0,
                "rmse_bar": None,
                "mae_bar": None,
                "p95_bar": None,
                "p_in_rmse_bar": None,
                "p_out_rmse_bar": None,
                "linepack_rmse_kg": None,
                "linepack_rmse_t": None,
                "linepack_rel_rmse": None,
                "predictions_all_finite": True,
            }
        pp_s = p_p[mask]
        pt_s = p_t[mask]
        lpp_s = lp_p[mask]
        lpt_s = lp_t[mask]
        all_fin = bool(np.all(np.isfinite(pp_s)) and np.all(np.isfinite(lpp_s)))
        if not all_fin:
            return {
                "n_windows": n,
                "rmse_bar": float("nan"),
                "mae_bar": float("nan"),
                "p95_bar": float("nan"),
                "p_in_rmse_bar": float("nan"),
                "p_out_rmse_bar": float("nan"),
                "linepack_rmse_kg": float("nan"),
                "linepack_rmse_t": float("nan"),
                "linepack_rel_rmse": float("nan"),
                "predictions_all_finite": False,
            }
        err = pp_s - pt_s
        abs_err = np.abs(err)
        lp_err_kg = lpp_s - lpt_s
        lp_rmse_kg = float(np.sqrt(np.mean(lp_err_kg * lp_err_kg)))
        lp_rel = lp_err_kg / np.maximum(np.abs(lpt_s), 1.0)
        return {
            "n_windows": n,
            "rmse_bar": float(np.sqrt(np.mean(err * err))),
            "mae_bar": float(np.mean(abs_err)),
            "p95_bar": float(np.percentile(abs_err, 95.0)),
            "p_in_rmse_bar": float(np.sqrt(np.mean(err[:, :, 0] ** 2))),
            "p_out_rmse_bar": float(np.sqrt(np.mean(err[:, :, 1] ** 2))),
            "linepack_rmse_kg": lp_rmse_kg,
            "linepack_rmse_t": float(lp_rmse_kg / 1000.0),
            "linepack_rel_rmse": float(np.sqrt(np.mean(lp_rel * lp_rel))),
            "predictions_all_finite": True,
        }

    result: Dict[str, Dict[str, Any]] = {
        "overall": _subset_metrics(np.ones(n_total, dtype=bool))
    }
    for cls_name in WINDOW_CLASSES:
        result[cls_name] = _subset_metrics(wc_arr == cls_name)
    return result


def compute_hpo_objective(val_metrics: Mapping[str, Any]) -> float:
    """Compute composite validation HPO objective ``J_HPO``.

    ``J_HPO = 0.50 * RMSE_val(P_ends) + 0.35 * RMSE_val,heavy(P_ends) + 0.15 * (RMSE_val(M_EOS) / 1e5 kg)``
    """
    overall = val_metrics.get("overall") or {}
    rmse_overall = overall.get("rmse_bar")
    if rmse_overall is None or not math.isfinite(float(rmse_overall)):
        return float("inf")
    rmse_overall_f = float(rmse_overall)

    heavy = val_metrics.get("heavy_transient") or {}
    heavy_n = int(heavy.get("n_windows") or 0)
    heavy_rmse = heavy.get("rmse_bar")
    if heavy_n > 0 and heavy_rmse is not None and math.isfinite(float(heavy_rmse)):
        rmse_heavy_f = float(heavy_rmse)
    else:
        rmse_heavy_f = rmse_overall_f

    lp_rmse_kg = overall.get("linepack_rmse_kg")
    if lp_rmse_kg is None or not math.isfinite(float(lp_rmse_kg)):
        lp_term = 0.0
    else:
        lp_term = float(lp_rmse_kg) / 1.0e5

    j_val = 0.50 * rmse_overall_f + 0.35 * rmse_heavy_f + 0.15 * lp_term
    return float(j_val) if math.isfinite(j_val) else float("inf")


# ---------------------------------------------------------------------------
# Single-Epoch Training & Split Evaluation
# ---------------------------------------------------------------------------


def _configure_live_stdio() -> None:
    """Force line-buffered stdout/stderr so Kaggle batch logs stream live from spawned workers."""
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(line_buffering=True)
            except Exception:
                pass


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    normalizer: Any,
    device: torch.device,
    epoch: int,
    amp_dtype: Optional[torch.dtype],
    scaler: Optional[torch.amp.GradScaler],
    grad_clip_norm: float = 1.0,
    max_steps: Optional[int] = None,
    distributed: bool = False,
    log_prefix: str = "",
    expected_steps: Optional[int] = None,
    log_interval_s: float = 30.0,
) -> Dict[str, Any]:
    """Execute one training epoch with FP16 AMP, float32 physics loss, and grad clipping."""
    model.train()
    t0 = time.perf_counter()
    last_log_t = t0

    loss_keys = ("total", "L_data", "L_modal", "L_eos", "L_mass", "L_grad")
    weighted_sums = {k: 0.0 for k in loss_keys}
    alpha_warm_last = 0.0
    grad_norm_sum = 0.0
    n_steps = 0
    n_windows = 0

    scaler_active = scaler is not None and bool(scaler.is_enabled())
    is_ddp = bool(distributed and dist.is_available() and dist.is_initialized())
    raw_model = unwrap_model(model)
    is_compiled_cuda = device.type == "cuda" and hasattr(model, "_orig_mod")
    mark_cg_step = (
        getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
        if is_compiled_cuda
        else None
    )

    train_iter = iter(loader)
    try:
        while True:
            if max_steps is not None and n_steps >= int(max_steps):
                break

            # Lockstep iterator draw: skip zero-row batches before synchronizing has_batch
            batch = None
            has_batch = 0
            while True:
                try:
                    cand = next(train_iter)
                except StopIteration:
                    batch = None
                    has_batch = 0
                    break
                if int(cand["X_hist"].shape[0]) > 0:
                    batch = cand
                    has_batch = 1
                    break

            # Patch 1 (SPEC-KAGGLE-DDP-V2.1): ALLREDUCE(MIN) lockstep guard prevents
            # uneven-batch DDP deadlocks across streaming Parquet shards.
            if is_ddp:
                has_batch_flag = torch.tensor([has_batch], device=device, dtype=torch.int32)
                dist.all_reduce(has_batch_flag, op=dist.ReduceOp.MIN)
                if int(has_batch_flag.item()) == 0:
                    break
            elif has_batch == 0:
                break

            batch_dev = _move_batch_to_device(batch, device)
            bsz = int(batch_dev["X_hist"].shape[0])

            x_hist_norm = normalizer.norm_x_hist(batch_dev["X_hist"])
            p0_ends_phys = batch_dev["P_0_ends"]
            u_fut_norm = normalizer.norm_u_fut(batch_dev["U_fut"])
            theta_norm = normalizer.norm_theta(batch_dev["theta"])

            optimizer.zero_grad(set_to_none=True)
            if mark_cg_step is not None:
                mark_cg_step()

            with make_amp_autocast(device, amp_dtype):
                preds = model(x_hist_norm, p0_ends_phys, u_fut_norm, theta_norm)

            # PhysicsInformedLoss runs strictly in float32 internally (autocast disabled),
            # with L_grad subsampled every GRAD_EVERY_N_STEPS optimizer steps on unwrapped
            # raw_model (Patch 2: never invokes DDP wrapper conditionally).
            loss_dict = criterion(
                preds,
                batch_dev,
                epoch=int(epoch),
                model=raw_model,
                compute_grad_penalty=True,
                step_idx=n_steps,
            )
            total_loss = loss_dict["total"]

            if scaler_active and scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                gnorm_t = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(grad_clip_norm)
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                gnorm_t = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(grad_clip_norm)
                )
                optimizer.step()

            stat_tensors = [
                loss_dict[k].detach().float()
                if isinstance(loss_dict.get(k), torch.Tensor)
                else torch.tensor(
                    float(loss_dict.get(k) or 0.0), device=device, dtype=torch.float32
                )
                for k in loss_keys
            ]
            aw_obj = loss_dict.get("alpha_warm", 0.0)
            stat_tensors.append(
                aw_obj.detach().float()
                if isinstance(aw_obj, torch.Tensor)
                else torch.tensor(float(aw_obj), device=device, dtype=torch.float32)
            )
            stat_tensors.append(
                gnorm_t.detach().float()
                if isinstance(gnorm_t, torch.Tensor)
                else torch.tensor(float(gnorm_t), device=device, dtype=torch.float32)
            )
            stat_vals = torch.stack(stat_tensors).cpu().tolist()

            if not math.isfinite(stat_vals[0]):
                diag_terms = {k: float(stat_vals[i]) for i, k in enumerate(loss_keys)}
                raise RuntimeError(
                    f"Non-finite training loss at epoch={epoch}, step={n_steps}: {diag_terms}"
                )

            for i, k in enumerate(loss_keys):
                weighted_sums[k] += float(stat_vals[i]) * bsz
            alpha_warm_last = float(stat_vals[len(loss_keys)])
            gnorm = float(stat_vals[len(loss_keys) + 1])
            grad_norm_sum += gnorm if math.isfinite(gnorm) else 0.0
            n_steps += 1
            n_windows += bsz

            if log_prefix:
                now_t = time.perf_counter()
                is_first_step_ep1 = (int(epoch) == 1 and n_steps == 1)
                is_heartbeat = (log_interval_s > 0.0 and (now_t - last_log_t) >= float(log_interval_s))
                if is_first_step_ep1 or is_heartbeat:
                    step_tot = f"/{int(expected_steps)}" if expected_steps and expected_steps > 0 else ""
                    print(
                        f"{log_prefix}ep {int(epoch):03d} step {n_steps:03d}{step_tot} | "
                        f"loss={stat_vals[0]:.4f} (data={stat_vals[1]:.4f}, mod={stat_vals[2]:.4f}, "
                        f"eos={stat_vals[3]:.4f}, mass={stat_vals[4]:.4f}, grad={stat_vals[5]:.4f}, "
                        f"aw={alpha_warm_last:.2f}) | {now_t - t0:.1f}s",
                        flush=True,
                    )
                    last_log_t = now_t
    finally:
        # Release non-persistent DataLoader workers cleanly if a rank exited early
        if train_iter is not None and not bool(getattr(loader, "persistent_workers", False)):
            shutdown_fn = getattr(train_iter, "_shutdown_workers", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn()
                except Exception:
                    pass
        train_iter = None

    if is_ddp:
        agg = torch.tensor(
            [*(weighted_sums[k] for k in loss_keys), grad_norm_sum, float(n_steps), float(n_windows)],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(agg, op=dist.ReduceOp.SUM)
        agg_list = agg.cpu().tolist()
        for i, k in enumerate(loss_keys):
            weighted_sums[k] = float(agg_list[i])
        grad_norm_sum = float(agg_list[len(loss_keys)])
        n_steps_global = int(round(agg_list[len(loss_keys) + 1]))
        n_windows = int(round(agg_list[len(loss_keys) + 2]))
    else:
        n_steps_global = n_steps

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t0, 1e-6)
    denom = max(n_windows, 1)

    metrics: Dict[str, Any] = {k: weighted_sums[k] / denom for k in loss_keys}
    metrics.update(
        {
            "epoch": int(epoch),
            "alpha_warm": float(alpha_warm_last),
            "grad_norm_mean": float(grad_norm_sum / max(n_steps_global, 1)),
            "n_steps": int(n_steps),
            "steps_synced": int(n_steps),
            "n_windows": int(n_windows),
            "wall_s": round(wall_s, 3),
        }
    )
    return metrics


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: Any,
    normalizer: Any,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    collect_predictions: bool = False,
    max_batches: Optional[int] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Evaluate a surrogate on one split; optionally collect full prediction arrays."""
    eval_model = unwrap_model(model)
    eval_model.eval()

    p_pred_chunks: List[np.ndarray] = []
    p_true_chunks: List[np.ndarray] = []
    lp_pred_chunks: List[np.ndarray] = []
    lp_true_chunks: List[np.ndarray] = []
    wc_list: List[str] = []

    sid_list: List[str] = []
    t0_chunks: List[np.ndarray] = []
    a_tau_chunks: List[np.ndarray] = []
    theta_chunks: List[np.ndarray] = []

    n_batches = 0
    for batch in loader:
        if max_batches is not None and n_batches >= int(max_batches):
            break

        batch_dev = _move_batch_to_device(batch, device)
        x_hist_norm = normalizer.norm_x_hist(batch_dev["X_hist"])
        p0_ends_phys = batch_dev["P_0_ends"]
        u_fut_norm = normalizer.norm_u_fut(batch_dev["U_fut"])
        theta_norm = normalizer.norm_theta(batch_dev["theta"])

        with make_amp_autocast(device, amp_dtype):
            preds = eval_model(x_hist_norm, p0_ends_phys, u_fut_norm, theta_norm)

        p_pred_np = preds["P_ends_fut"].detach().float().cpu().numpy().astype(np.float32)
        lp_raw = preds["linepack_kg"].detach().float().cpu().numpy().astype(np.float32)
        lp_pred_np = lp_raw[..., 0] if (lp_raw.ndim == 3 and lp_raw.shape[-1] == 1) else lp_raw

        p_true_np = batch["P_ends_fut"].detach().float().cpu().numpy().astype(np.float32)
        lp_t_raw = batch["linepack_kg"].detach().float().cpu().numpy().astype(np.float32)
        lp_true_np = (
            lp_t_raw[..., 0] if (lp_t_raw.ndim == 3 and lp_t_raw.shape[-1] == 1) else lp_t_raw
        )

        wc_batch = [str(w) for w in batch["window_class"]]

        p_pred_chunks.append(p_pred_np)
        p_true_chunks.append(p_true_np)
        lp_pred_chunks.append(lp_pred_np)
        lp_true_chunks.append(lp_true_np)
        wc_list.extend(wc_batch)

        if collect_predictions:
            sid_list.extend([str(s) for s in batch["scenario_id"]])
            t0_chunks.append(batch["t0_s"].detach().cpu().numpy().astype(np.int32).ravel())
            a_tau_chunks.append(batch["a_tau"].detach().cpu().numpy().astype(np.float64).ravel())
            theta_chunks.append(batch["theta"].detach().float().cpu().numpy().astype(np.float32))

        n_batches += 1

    if not p_pred_chunks:
        empty_metrics = compute_stratified_metrics(
            np.empty((0, 168, 2), dtype=np.float32),
            np.empty((0, 168, 2), dtype=np.float32),
            np.empty((0, 168), dtype=np.float32),
            np.empty((0, 168), dtype=np.float32),
            [],
        )
        empty_preds = (
            {
                "scenario_id": [],
                "t0_s": np.empty((0,), dtype=np.int32),
                "window_class": [],
                "P_ends_pred": np.empty((0, 168, 2), dtype=np.float32),
                "P_ends_true": np.empty((0, 168, 2), dtype=np.float32),
                "linepack_pred_kg": np.empty((0, 168), dtype=np.float32),
                "linepack_true_kg": np.empty((0, 168), dtype=np.float32),
                "a_tau": np.empty((0,), dtype=np.float64),
                "theta_true": np.empty((0, 3), dtype=np.float32),
            }
            if collect_predictions
            else None
        )
        return empty_metrics, empty_preds

    p_pred_all = np.concatenate(p_pred_chunks, axis=0)
    p_true_all = np.concatenate(p_true_chunks, axis=0)
    lp_pred_all = np.concatenate(lp_pred_chunks, axis=0)
    lp_true_all = np.concatenate(lp_true_chunks, axis=0)

    metrics = compute_stratified_metrics(
        p_pred_all, p_true_all, lp_pred_all, lp_true_all, wc_list
    )
    if not collect_predictions:
        return metrics, None

    pred_bundle = {
        "scenario_id": sid_list,
        "t0_s": np.concatenate(t0_chunks, axis=0),
        "window_class": wc_list,
        "P_ends_pred": p_pred_all,
        "P_ends_true": p_true_all,
        "linepack_pred_kg": lp_pred_all,
        "linepack_true_kg": lp_true_all,
        "a_tau": np.concatenate(a_tau_chunks, axis=0),
        "theta_true": np.concatenate(theta_chunks, axis=0),
    }
    return metrics, pred_bundle


# ---------------------------------------------------------------------------
# HParams Resolution & Stage-B Training Curve Plotting
# ---------------------------------------------------------------------------


def _normalize_loaded_hparams(
    base: Mapping[str, Any],
    raw: Mapping[str, Any],
    *,
    arch_norm: str,
    batch_size: int,
    preserve_explicit_batch: bool = False,
) -> Dict[str, Any]:
    merged = {**dict(base), **dict(raw), "arch": arch_norm}
    if "w4" not in raw and "w_modal" in raw:
        merged["w4"] = float(raw["w_modal"])
    if "w5" not in raw and "w_grad" in raw:
        merged["w5"] = float(raw["w_grad"])
    if preserve_explicit_batch:
        if "batch_size" not in raw and "batch_size_per_gpu" in raw:
            merged["batch_size"] = int(raw["batch_size_per_gpu"])
        elif "batch_size" not in raw:
            merged["batch_size"] = int(batch_size)
    else:
        merged["batch_size"] = int(batch_size)
    merged.setdefault("eos_loss_mode", DEFAULT_EOS_LOSS_MODE)
    merged.setdefault("eos_rel_tol", float(DEFAULT_EOS_REL_TOL))
    merged.setdefault("hist_flow_drop_prob", float(DEFAULT_HIST_FLOW_DROP_PROB))
    merged.setdefault("hist_dp_jitter_std", float(DEFAULT_HIST_DP_JITTER_STD))
    merged.setdefault("barotropic_mass_skip", bool(DEFAULT_BAROTROPIC_MASS_SKIP))
    merged.setdefault("drift_debias_boundary", bool(DEFAULT_DRIFT_DEBIAS_BOUNDARY))
    merged.setdefault("l_grad_mask_mode", DEFAULT_L_GRAD_MASK_MODE)
    merged.setdefault("l_grad_flow_tol_kg_s", float(DEFAULT_L_GRAD_FLOW_TOL_KG_S))
    return merged


def load_stage_b_hparams(
    arch: str,
    runs_dir: Union[str, Path],
    *,
    batch_size: int = 256,
    loss_weights: Optional[Mapping[str, float]] = None,
    hparams_override: Optional[Mapping[str, Any]] = None,
    fallback_hparams_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Resolve Stage-B hyperparameters: explicit override > v2 ``best_hparams.json`` > locked fallback > ``DEFAULT_HPARAMS``."""
    arch_norm = normalize_arch(arch)
    base = copy.deepcopy(DEFAULT_HPARAMS[arch_norm])
    cfg_w = dict(loss_weights or {})
    for wk, default_w in (("w1", 1.0), ("w2", 0.25), ("w3", 0.08), ("w4", 1.0), ("w5", 0.10)):
        base.setdefault(wk, float(cfg_w.get(wk, default_w)))
    base["batch_size"] = int(batch_size)
    base["arch"] = arch_norm
    base["eos_loss_mode"] = DEFAULT_EOS_LOSS_MODE
    base["eos_rel_tol"] = float(DEFAULT_EOS_REL_TOL)

    if hparams_override is not None:
        merged = _normalize_loaded_hparams(
            base,
            hparams_override,
            arch_norm=arch_norm,
            batch_size=batch_size,
            preserve_explicit_batch=True,
        )
        return merged, "explicit_override"

    # Discover optional locked v2 fallback file (explicit path or packaged config)
    locked_candidates: List[Path] = []
    if fallback_hparams_path is not None:
        locked_candidates.append(Path(fallback_hparams_path))
    locked_candidates.append(Path(__file__).resolve().parent / "configs" / f"best_hparams_{arch_norm}.json")
    locked_path = next((p for p in locked_candidates if p.is_file()), None)

    best_hp_path = Path(runs_dir) / "best_hparams.json"
    if best_hp_path.is_file():
        doc = json.loads(best_hp_path.read_text(encoding="utf-8"))
        doc_arch = str(doc.get("arch", "")).strip().lower().replace("-", "_")
        doc_eos_mode = str(
            doc.get("eos_loss_mode")
            or (doc.get("hparams") or {}).get("eos_loss_mode")
            or ""
        ).strip().lower()
        if doc_arch and doc_arch != arch_norm:
            print(
                f"[STAGE-B WARN] Ignoring {best_hp_path} (arch={doc_arch!r} != {arch_norm!r}); "
                "checking locked fallback / DEFAULT_HPARAMS.",
                flush=True,
            )
        elif locked_path is not None and doc_eos_mode != DEFAULT_EOS_LOSS_MODE:
            print(
                f"[STAGE-B INFO] Upstream {best_hp_path} is legacy v1 (eos_loss_mode={doc_eos_mode or 'legacy'!r}); "
                f"using locked Option A v2 config {locked_path}.",
                flush=True,
            )
        else:
            loaded_hp = doc.get("hparams", doc) if isinstance(doc, Mapping) else {}
            merged = _normalize_loaded_hparams(
                base, loaded_hp, arch_norm=arch_norm, batch_size=batch_size
            )
            return merged, str(best_hp_path)

    if locked_path is not None:
        doc = json.loads(locked_path.read_text(encoding="utf-8"))
        loaded_hp = doc.get("hparams", doc) if isinstance(doc, Mapping) else {}
        merged = _normalize_loaded_hparams(
            base, loaded_hp, arch_norm=arch_norm, batch_size=batch_size
        )
        return merged, str(locked_path)

    return base, "DEFAULT_HPARAMS"


def plot_stage_b_training_curves(
    history: Sequence[Mapping[str, Any]],
    out_path: Union[str, Path],
    arch: str,
) -> Optional[Path]:
    """Save 2x2 Stage-B loss, validation RMSE, J_HPO, and schedule curves."""
    if not history:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    epochs = [int(h["epoch"]) for h in history]
    tr_total = [float(h["train"]["total"]) for h in history]
    tr_data = [float(h["train"]["L_data"]) for h in history]
    tr_modal = [float(h["train"]["L_modal"]) for h in history]
    tr_eos = [float(h["train"]["L_eos"]) for h in history]
    tr_mass = [float(h["train"]["L_mass"]) for h in history]
    tr_grad = [float(h["train"]["L_grad"]) for h in history]
    aw_vals = [float(h["train"]["alpha_warm"]) for h in history]
    lrs = [float(h["lr"]) for h in history]

    val_ov = [
        float((h["val"].get("overall") or {}).get("rmse_bar") or np.nan)
        for h in history
    ]
    val_hv = [
        float((h["val"].get("heavy_transient") or {}).get("rmse_bar") or np.nan)
        for h in history
    ]
    j_vals = [float(h["j_hpo"]) for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=150)

    ax = axes[0, 0]
    ax.plot(epochs, tr_total, color="#1B365D", linewidth=2.0, label="Total")
    ax.plot(epochs, tr_data, color="#0F766E", linewidth=1.3, label="L_data")
    ax.plot(epochs, tr_modal, color="#B45309", linewidth=1.3, label="L_modal")
    ax.plot(epochs, tr_eos, color="#3730A3", linewidth=1.2, linestyle="--", label="L_eos")
    ax.plot(epochs, tr_mass, color="#9F1239", linewidth=1.2, linestyle=":", label="L_mass")
    ax.plot(epochs, tr_grad, color="#64748B", linewidth=1.2, linestyle="-.", label="L_grad")
    ax.set_title(f"Training Loss Decomposition — {arch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    ax = axes[0, 1]
    ax.plot(epochs, val_ov, color="#1B365D", linewidth=2.0, label="Val overall RMSE")
    ax.plot(
        epochs,
        val_hv,
        color="#9F1239",
        linewidth=1.8,
        linestyle="--",
        label="Val heavy_transient RMSE",
    )
    ax.set_title("Validation Endpoint Pressure RMSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (bar)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(epochs, j_vals, color="#0F766E", linewidth=2.0, label="J_HPO")
    finite_idx = [i for i, v in enumerate(j_vals) if np.isfinite(v)]
    if finite_idx:
        b_i = min(finite_idx, key=lambda i: j_vals[i])
        ax.scatter(
            [epochs[b_i]],
            [j_vals[b_i]],
            color="#9F1239",
            s=55,
            zorder=5,
            label=f"Best ({j_vals[b_i]:.4f} @ ep {epochs[b_i]})",
        )
    ax.set_title("Composite HPO Validation Objective (J_HPO)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("J_HPO")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(epochs, lrs, color="#1B365D", linewidth=1.8, label="Learning rate")
    l2 = ax2.plot(
        epochs, aw_vals, color="#B45309", linewidth=1.8, linestyle="--", label="alpha_warm(e)"
    )
    ax.set_title("Cosine LR & Physics Warmup Schedule")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate", color="#1B365D")
    ax2.set_ylabel("alpha_warm(e)", color="#B45309")
    ax2.set_ylim(-0.05, 1.10)
    ax.grid(True, alpha=0.3)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8.5, loc="center right")

    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


# ---------------------------------------------------------------------------
# Full Auto-Resuming Training Loop (`fit_model`)
# ---------------------------------------------------------------------------


def _ddp_broadcast_control_flags(
    should_stop_early: bool,
    should_stop_watchdog: bool,
    *,
    device: torch.device,
    distributed: bool,
) -> Tuple[bool, bool]:
    """Broadcast ``[should_stop_early, should_stop_watchdog]`` as an ``int32`` tensor from rank 0."""
    if distributed and dist.is_available() and dist.is_initialized():
        control_flags = torch.tensor(
            [1 if should_stop_early else 0, 1 if should_stop_watchdog else 0],
            device=device,
            dtype=torch.int32,
        )
        dist.broadcast(control_flags, src=0)
        return (
            bool(int(control_flags[0].item()) != 0),
            bool(int(control_flags[1].item()) != 0),
        )
    return bool(should_stop_early), bool(should_stop_watchdog)


def _validate_resume_checkpoint(
    ckpt: Any,
    *,
    expected_arch: str,
    expected_eos_mode: str = DEFAULT_EOS_LOSS_MODE,
    expected_barotropic_mass_skip: Optional[bool] = None,
) -> Tuple[bool, str]:
    """Verify checkpoint integrity prior to resuming (SPEC-KAGGLE-DDP-V2.1 Patch 3 + v2.3 skip guard)."""
    if not isinstance(ckpt, Mapping):
        return False, "checkpoint payload is not a mapping"
    for req_key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
        if req_key not in ckpt or not isinstance(ckpt[req_key], Mapping):
            return False, f"missing required key {req_key!r}"
    try:
        ep = int(ckpt.get("epoch", 0))
    except (TypeError, ValueError):
        return False, "invalid epoch field"
    if ep < 1:
        return False, f"epoch={ep} < 1"
    raw_best_j = ckpt.get("best_val_j", ckpt.get("best_j_hpo", float("nan")))
    try:
        best_j_val = float(raw_best_j)
    except (TypeError, ValueError):
        return False, f"non-numeric best_val_j={raw_best_j!r}"
    if not math.isfinite(best_j_val):
        return False, f"non-finite best_val_j={best_j_val!r}"
    ckpt_arch = str(ckpt.get("arch", "")).strip().lower().replace("-", "_")
    exp_arch = str(expected_arch).strip().lower().replace("-", "_")
    if ckpt_arch != exp_arch:
        return False, f"arch mismatch ({ckpt_arch!r} != {exp_arch!r})"
    ckpt_eos = str(ckpt.get("eos_loss_mode", "")).strip().lower()
    exp_eos = str(expected_eos_mode).strip().lower()
    if ckpt_eos != exp_eos:
        return False, f"eos_loss_mode mismatch ({ckpt_eos or 'missing'!r} != {exp_eos!r})"
    schema_ver = str(ckpt.get("schema_version") or "").strip()
    if schema_ver and schema_ver not in ("sml-surrogate-ckpt-v2.2", "sml-surrogate-ckpt-v2.3"):
        return False, f"unsupported schema_version ({schema_ver!r})"
    if expected_barotropic_mass_skip is not None:
        hp_map = ckpt.get("hparams") if isinstance(ckpt.get("hparams"), Mapping) else {}
        if "barotropic_mass_skip" in ckpt:
            ckpt_skip = bool(ckpt["barotropic_mass_skip"])
        elif "barotropic_mass_skip" in hp_map:
            ckpt_skip = bool(hp_map["barotropic_mass_skip"])
        else:
            ckpt_skip = False
        if ckpt_skip != bool(expected_barotropic_mass_skip):
            return (
                False,
                f"barotropic_mass_skip mismatch ({ckpt_skip} != {bool(expected_barotropic_mass_skip)})",
            )
    return True, "ok"


def fit_model(
    model: nn.Module,
    projection_dir: Union[str, Path],
    normalizer: Any,
    criterion: nn.Module,
    config: Mapping[str, Any],
    hparams: Mapping[str, Any],
    run_dir: Union[str, Path],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    use_scaler: bool,
    max_epochs: int,
    patience: int = 12,
    resume: bool = True,
    fresh_start: bool = False,
    trial: Optional[Any] = None,
    max_train_steps: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    train_subset_fraction: float = 1.0,
    watchdog: Optional[WatchdogTimer] = None,
    mirror: Optional[ArtifactMirror] = None,
    telemetry: Optional[TelemetryNotifier] = None,
    telemetry_every_n_epochs: int = 5,
    mirror_every_n_epochs: int = 5,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    exit_on_watchdog: bool = True,
    stage_label: str = "Stage-B",
) -> Dict[str, Any]:
    """Train a surrogate with AdamW, CosineAnnealingLR, FP16 AMP, DDP, auto-resume & watchdog."""
    _configure_live_stdio()
    proj_dir = Path(projection_dir)
    run_path = Path(run_dir)
    is_main = int(rank) == 0
    dev_tag = (
        f"cuda:{device.index}"
        if (device.type == "cuda" and device.index is not None)
        else str(device)
    )
    prefix = f"[Trial {trial.number:02d} | {dev_tag}] " if trial is not None else f"[{stage_label} | {dev_tag}] "
    persist_to_disk = trial is None and is_main
    if persist_to_disk:
        run_path.mkdir(parents=True, exist_ok=True)

    raw_model = unwrap_model(model)
    arch_name = str(
        getattr(raw_model, "arch_name", config.get("ACTIVE_ARCH", type(raw_model).__name__))
    )
    lr = float(hparams.get("learning_rate", 1.0e-3))
    weight_decay = float(hparams.get("weight_decay", 1.0e-4))
    batch_size = int(hparams.get("batch_size", config.get("BATCH_SIZE", 256)))
    eval_batch_size = int(config.get("EVAL_BATCH_SIZE", max(batch_size, 256)))
    num_workers = int(config.get("NUM_WORKERS", 0))
    prefetch_factor = int(config.get("PREFETCH_FACTOR", 4))
    preload_ram = bool(config.get("PRELOAD_RAM", False))
    buffer_size = int(config.get("SHUFFLE_BUFFER_SIZE", 4096))
    grad_clip_norm = float(config.get("GRAD_CLIP_NORM", 1.0))
    seed = int(config.get("SEED", DEFAULT_SEED))
    pin_memory = bool(device.type == "cuda")

    loss_weights = extract_loss_weights(hparams, config)
    eos_loss_mode = str(
        getattr(
            criterion,
            "eos_loss_mode",
            hparams.get("eos_loss_mode", config.get("EOS_LOSS_MODE", DEFAULT_EOS_LOSS_MODE)),
        )
    )
    eos_rel_tol = float(
        getattr(
            criterion,
            "eos_rel_tol",
            hparams.get("eos_rel_tol", config.get("EOS_REL_TOL", DEFAULT_EOS_REL_TOL)),
        )
    )
    l_grad_mask_mode = str(
        getattr(
            criterion,
            "l_grad_mask_mode",
            hparams.get("l_grad_mask_mode", config.get("L_GRAD_MASK_MODE", DEFAULT_L_GRAD_MASK_MODE)),
        )
    )
    l_grad_flow_tol_kg_s = float(
        getattr(
            criterion,
            "l_grad_flow_tol_kg_s",
            hparams.get(
                "l_grad_flow_tol_kg_s",
                config.get("L_GRAD_FLOW_TOL_KG_S", DEFAULT_L_GRAD_FLOW_TOL_KG_S),
            ),
        )
    )
    hist_flow_drop_prob = float(
        getattr(
            raw_model,
            "hist_flow_drop_prob",
            hparams.get("hist_flow_drop_prob", DEFAULT_HIST_FLOW_DROP_PROB),
        )
    )
    hist_dp_jitter_std = float(
        getattr(
            raw_model,
            "hist_dp_jitter_std",
            hparams.get("hist_dp_jitter_std", DEFAULT_HIST_DP_JITTER_STD),
        )
    )
    barotropic_mass_skip = bool(
        getattr(
            raw_model,
            "barotropic_mass_skip",
            hparams.get("barotropic_mass_skip", DEFAULT_BAROTROPIC_MASS_SKIP),
        )
    )
    drift_debias_boundary = bool(
        getattr(
            raw_model,
            "drift_debias_boundary",
            hparams.get("drift_debias_boundary", DEFAULT_DRIFT_DEBIAS_BOUNDARY),
        )
    )

    struct_logger: Optional[StructuredRunLogger] = None
    if persist_to_disk:
        kernel_label = str(
            config.get("KERNEL_SLUG", f"pipetwin-v4-1-train-{arch_name.replace('_', '-')}")
        )
        struct_logger = StructuredRunLogger(run_path, kernel=kernel_label, arch=arch_name)
        struct_logger.write_run_manifest(
            hparams,
            dataset_sha256=getattr(normalizer, "norm_sha256", None) or None,
            extra={
                "stage": stage_label,
                "eos_loss_mode": eos_loss_mode,
                "eos_rel_tol": eos_rel_tol,
                "barotropic_mass_skip": barotropic_mass_skip,
                "hist_flow_drop_prob": hist_flow_drop_prob,
                "hist_dp_jitter_std": hist_dp_jitter_std,
                "drift_debias_boundary": drift_debias_boundary,
            },
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(max_epochs)), eta_min=lr * 1.0e-2
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(use_scaler and device.type == "cuda")
    )

    best_ckpt_path = run_path / "checkpoint_best.pt"
    last_ckpt_path = run_path / "checkpoint_last.pt"
    history_path = run_path / "metrics_history.json"

    start_epoch = 1
    best_j_hpo = float("inf")
    best_epoch = 0
    best_val_metrics: Dict[str, Any] = {}
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    # Patch 3 (SPEC-KAGGLE-DDP-V2.1): explicit fresh_start control vs verified resume
    if fresh_start and trial is None:
        if persist_to_disk:
            for stale_fp in (last_ckpt_path, best_ckpt_path, history_path):
                if stale_fp.is_file():
                    try:
                        stale_fp.unlink()
                    except OSError:
                        pass
            print(
                f"[STATE] fresh_start=True (starting cleanly at epoch 001/{int(max_epochs):03d})",
                flush=True,
            )
    elif resume and trial is None and last_ckpt_path.is_file():
        ckpt = None
        load_err: Optional[str] = None
        try:
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        except Exception as exc:
            load_err = f"{type(exc).__name__}: {exc}"

        if load_err is not None:
            if is_main:
                print(
                    f"[RESUME WARN] Failed to read {last_ckpt_path.name} ({load_err}); "
                    f"starting cleanly at epoch 001/{int(max_epochs):03d}.",
                    flush=True,
                )
        else:
            ckpt_ok, ckpt_reason = _validate_resume_checkpoint(
                ckpt,
                expected_arch=arch_name,
                expected_eos_mode=eos_loss_mode,
                expected_barotropic_mass_skip=barotropic_mass_skip,
            )
            if not ckpt_ok:
                if is_main:
                    print(
                        f"[RESUME WARN] Ignoring {last_ckpt_path.name} ({ckpt_reason}); "
                        f"starting cleanly at epoch 001/{int(max_epochs):03d}.",
                        flush=True,
                    )
            else:
                raw_model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                if scaler.is_enabled() and ckpt.get("scaler_state_dict"):
                    scaler.load_state_dict(ckpt["scaler_state_dict"])
                start_epoch = int(ckpt.get("epoch", 0)) + 1
                best_j_hpo = float(ckpt.get("best_val_j", ckpt.get("best_j_hpo", float("inf"))))
                best_epoch = int(ckpt.get("best_epoch", 0))
                best_val_metrics = dict(ckpt.get("best_val_metrics") or {})
                epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
                history = list(ckpt.get("history") or [])
                if is_main:
                    print(
                        f"[RESUME] Loaded {last_ckpt_path.name} "
                        f"(completed ep {start_epoch - 1}/{max_epochs}, "
                        f"best_j_hpo={best_j_hpo:.4f} @ ep {best_epoch})",
                        flush=True,
                    )

    early_stopped = bool(epochs_no_improve >= int(patience))
    early_stopped, _ = _ddp_broadcast_control_flags(
        early_stopped, False, device=device, distributed=distributed
    )
    watchdog_paused = False
    last_completed_epoch = start_epoch - 1

    def _build_ckpt_payload(epoch_num: int) -> Dict[str, Any]:
        return {
            "schema_version": "sml-surrogate-ckpt-v2.3",
            "arch": arch_name,
            "epoch": int(epoch_num),
            "best_epoch": int(best_epoch),
            "best_j_hpo": float(best_j_hpo),
            "best_val_j": float(best_j_hpo),
            "best_val_metrics": best_val_metrics,
            "epochs_no_improve": int(epochs_no_improve),
            "hparams": dict(hparams),
            "loss_weights": loss_weights,
            "eos_loss_mode": eos_loss_mode,
            "eos_rel_tol": eos_rel_tol,
            "hist_flow_drop_prob": hist_flow_drop_prob,
            "hist_dp_jitter_std": hist_dp_jitter_std,
            "barotropic_mass_skip": barotropic_mass_skip,
            "drift_debias_boundary": drift_debias_boundary,
            "l_grad_mask_mode": l_grad_mask_mode,
            "l_grad_flow_tol_kg_s": l_grad_flow_tol_kg_s,
            "normalizer_metadata": normalizer.to_metadata(),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "history": history,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }

    def _flush_on_watchdog(epoch_num: int) -> None:
        if not persist_to_disk:
            return
        if not last_ckpt_path.is_file():
            save_checkpoint_atomic(last_ckpt_path, _build_ckpt_payload(epoch_num))
        save_json_atomic(
            history_path,
            {
                "schema_version": "sml-surrogate-ckpt-v2.3",
                "arch": arch_name,
                "best_epoch": int(best_epoch),
                "best_j_hpo": float(best_j_hpo),
                "best_val_metrics": best_val_metrics,
                "hparams": dict(hparams),
                "loss_weights": loss_weights,
                "eos_loss_mode": eos_loss_mode,
                "eos_rel_tol": eos_rel_tol,
                "hist_flow_drop_prob": hist_flow_drop_prob,
                "hist_dp_jitter_std": hist_dp_jitter_std,
                "barotropic_mass_skip": barotropic_mass_skip,
                "drift_debias_boundary": drift_debias_boundary,
                "l_grad_mask_mode": l_grad_mask_mode,
                "l_grad_flow_tol_kg_s": l_grad_flow_tol_kg_s,
                "epochs": history,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        if struct_logger is not None:
            struct_logger.log_event(
                "stage_b_watchdog_paused",
                {
                    "epoch_completed": int(epoch_num),
                    "best_epoch": int(best_epoch),
                    "best_j_hpo": float(best_j_hpo),
                },
                epoch=int(epoch_num) if epoch_num > 0 else None,
            )
            struct_logger.write_sha256_manifest()

    if early_stopped and is_main:
        print(
            f"[RESUME] Checkpoint already met early-stopping patience "
            f"({epochs_no_improve}/{patience}); skipping remaining epochs."
        )

    train_loader = None
    val_loader = None
    try:
        if not early_stopped and start_epoch <= int(max_epochs):
            dl_t0 = time.perf_counter()
            train_loader = make_dataloader(
                proj_dir,
                "train",
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                buffer_size=buffer_size,
                seed=seed,
                epoch=start_epoch,
                pin_memory=pin_memory,
                preload_ram=preload_ram,
                subset_fraction=float(train_subset_fraction),
                prefetch_factor=prefetch_factor,
                distributed=distributed,
                rank=rank,
                world_size=world_size,
            )
            if is_main:
                val_loader = make_dataloader(
                    proj_dir,
                    "val",
                    batch_size=eval_batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    buffer_size=1,
                    seed=seed,
                    epoch=0,
                    pin_memory=pin_memory,
                    preload_ram=preload_ram,
                    subset_fraction=1.0,
                    prefetch_factor=prefetch_factor,
                    distributed=False,
                    rank=0,
                    world_size=1,
                )
                n_tr_win = len(train_loader.dataset)
                n_val_win = len(val_loader.dataset)
                est_tr_steps = max(1, (n_tr_win + batch_size - 1) // batch_size)
                est_val_steps = max(1, (n_val_win + eval_batch_size - 1) // eval_batch_size)
                print(
                    f"{prefix}Data ready in {time.perf_counter() - dl_t0:.1f}s | "
                    f"train={n_tr_win:,} win (~{est_tr_steps} steps) | "
                    f"val={n_val_win:,} win (~{est_val_steps} steps) | "
                    f"bs={batch_size} | workers={num_workers} | preload_ram={preload_ram}",
                    flush=True,
                )
            else:
                n_tr_win = len(train_loader.dataset)
                est_tr_steps = max(1, (n_tr_win + batch_size - 1) // batch_size)
        else:
            est_tr_steps = None

        for epoch in range(start_epoch, int(max_epochs) + 1):
            # Watchdog check BEFORE every epoch (SPEC-KAGGLE-TRAIN-V1.0 + Patch 4 int32 broadcast)
            if trial is None and watchdog is not None:
                stop_now_local = bool(watchdog.should_stop()) if is_main else False
                _, stop_now = _ddp_broadcast_control_flags(
                    False, stop_now_local, device=device, distributed=distributed
                )
                if stop_now:
                    watchdog_paused = True
                    if is_main:
                        watchdog.check_and_pause(
                            arch=arch_name,
                            stage=stage_label,
                            mirror=mirror,
                            telemetry=telemetry,
                            on_pause=lambda ep=last_completed_epoch: _flush_on_watchdog(ep),
                            resume_hint=f"next=ep {epoch:03d}/{int(max_epochs):03d}",
                            exit_process=bool(exit_on_watchdog and not distributed),
                        )
                    break

            set_dataloader_epoch(train_loader, epoch)
            ep_t0 = time.perf_counter()

            train_stats = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                normalizer=normalizer,
                device=device,
                epoch=epoch,
                amp_dtype=amp_dtype,
                scaler=scaler,
                grad_clip_norm=grad_clip_norm,
                max_steps=max_train_steps,
                distributed=distributed,
                log_prefix=prefix if is_main else "",
                expected_steps=est_tr_steps if max_train_steps is None else int(max_train_steps),
                log_interval_s=30.0,
            )

            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            last_completed_epoch = epoch

            if is_main:
                val_metrics, _ = evaluate_split(
                    model=model,
                    loader=val_loader,
                    normalizer=normalizer,
                    device=device,
                    amp_dtype=amp_dtype,
                    collect_predictions=False,
                    max_batches=max_val_batches,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ep_wall_s = max(time.perf_counter() - ep_t0, 1e-6)

                j_hpo = compute_hpo_objective(val_metrics)
                improved = j_hpo < best_j_hpo
                if improved:
                    best_j_hpo = j_hpo
                    best_epoch = epoch
                    best_val_metrics = copy.deepcopy(val_metrics)
                    epochs_no_improve = 0
                    best_state_cpu = {
                        k: v.detach().cpu().clone()
                        for k, v in raw_model.state_dict().items()
                    }
                else:
                    epochs_no_improve += 1

                epoch_record = {
                    "epoch": int(epoch),
                    "lr": current_lr,
                    "train": train_stats,
                    "val": val_metrics,
                    "j_hpo": float(j_hpo),
                    "best_j_hpo": float(best_j_hpo),
                    "ep_wall_s": round(ep_wall_s, 3),
                    "improved": bool(improved),
                }
                history.append(epoch_record)

                v_ov = val_metrics.get("overall") or {}
                v_hv = val_metrics.get("heavy_transient") or {}
                ov_rmse = v_ov.get("rmse_bar")
                hv_rmse = v_hv.get("rmse_bar")
                lp_t = v_ov.get("linepack_rmse_t")
                print(
                    f"{prefix}ep {epoch:03d}/{int(max_epochs):03d} | "
                    f"steps_synced={int(train_stats.get('steps_synced', train_stats['n_steps']))} | "
                    f"loss={train_stats['total']:.4f} (data={train_stats['L_data']:.4f}, "
                    f"mod={train_stats['L_modal']:.4f}, eos={train_stats['L_eos']:.4f}, "
                    f"mass={train_stats['L_mass']:.4f}, grad={train_stats['L_grad']:.4f}, "
                    f"aw={train_stats['alpha_warm']:.2f}) | "
                    f"val_rmse={ov_rmse if ov_rmse is not None else float('nan'):.4f} bar "
                    f"(heavy={hv_rmse if hv_rmse is not None else float('nan'):.4f}, "
                    f"lp={lp_t if lp_t is not None else float('nan'):.1f} t) | "
                    f"J_HPO={j_hpo:.4f} | lr={current_lr:.2e} | "
                    f"{ep_wall_s:.1f}s (tr={train_stats['wall_s']:.1f}s)"
                    + (" *" if improved else ""),
                    flush=True,
                )

                if persist_to_disk:
                    base_ckpt = _build_ckpt_payload(epoch)
                    if improved:
                        save_checkpoint_atomic(best_ckpt_path, base_ckpt)
                    save_checkpoint_atomic(last_ckpt_path, base_ckpt)
                    save_json_atomic(
                        history_path,
                        {
                            "schema_version": "sml-surrogate-ckpt-v2.3",
                            "arch": arch_name,
                            "best_epoch": int(best_epoch),
                            "best_j_hpo": float(best_j_hpo),
                            "best_val_metrics": best_val_metrics,
                            "hparams": dict(hparams),
                            "loss_weights": loss_weights,
                            "eos_loss_mode": eos_loss_mode,
                            "eos_rel_tol": eos_rel_tol,
                            "hist_flow_drop_prob": hist_flow_drop_prob,
                            "hist_dp_jitter_std": hist_dp_jitter_std,
                            "barotropic_mass_skip": barotropic_mass_skip,
                            "drift_debias_boundary": drift_debias_boundary,
                            "l_grad_mask_mode": l_grad_mask_mode,
                            "l_grad_flow_tol_kg_s": l_grad_flow_tol_kg_s,
                            "epochs": history,
                            "updated_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    if struct_logger is not None:
                        struct_logger.log_event(
                            "stage_b_epoch",
                            {
                                "lr": current_lr,
                                "train_loss_total": train_stats.get("total"),
                                "train_loss_data": train_stats.get("L_data"),
                                "train_loss_modal": train_stats.get("L_modal"),
                                "train_loss_eos": train_stats.get("L_eos"),
                                "train_loss_mass": train_stats.get("L_mass"),
                                "train_loss_grad": train_stats.get("L_grad"),
                                "val_overall_rmse_bar": ov_rmse,
                                "val_heavy_rmse_bar": hv_rmse,
                                "val_linepack_rmse_t": lp_t,
                                "j_hpo": float(j_hpo),
                                "best_j_hpo": float(best_j_hpo),
                                "improved": bool(improved),
                            },
                            epoch=epoch,
                            wall_s=ep_wall_s,
                        )

                    # Periodic telemetry heartbeat & ArtifactMirror sync every 5 epochs
                    if telemetry is not None and telemetry_every_n_epochs > 0:
                        if epoch % int(telemetry_every_n_epochs) == 0 or epoch == int(max_epochs):
                            telemetry.send_stage_b_heartbeat(
                                arch=arch_name,
                                epoch=epoch,
                                max_epochs=int(max_epochs),
                                val_rmse_bar=ov_rmse,
                                heavy_rmse_bar=hv_rmse,
                                linepack_rmse_t=lp_t,
                                j_hpo=j_hpo,
                                sec_per_epoch=ep_wall_s,
                            )
                    if mirror is not None and mirror_every_n_epochs > 0:
                        if epoch % int(mirror_every_n_epochs) == 0:
                            mirror.sync(reason=f"stage_b_ep_{epoch:03d}")

                # Optuna / fallback HPO pruning report (lazy import keeps local venv Optuna-free)
                if trial is not None:
                    if not math.isfinite(j_hpo):
                        try:
                            import optuna

                            raise optuna.TrialPruned(
                                f"Pruned trial {trial.number} at ep {epoch}: non-finite J_HPO={j_hpo}"
                            )
                        except ImportError:
                            raise _LocalTrialPruned(
                                f"Pruned trial {trial.number} at ep {epoch}: non-finite J_HPO={j_hpo}"
                            )
                    trial.report(float(j_hpo), step=int(epoch))
                    if trial.should_prune():
                        print(
                            f"{prefix}[PRUNED] ep {epoch:03d}/{int(max_epochs):03d} | "
                            f"J_HPO={j_hpo:.4f} (best={best_j_hpo:.4f} @ ep {best_epoch})",
                            flush=True,
                        )
                        try:
                            import optuna

                            raise optuna.TrialPruned(
                                f"Pruned trial {trial.number} at ep {epoch} (J_HPO={j_hpo:.4f})"
                            )
                        except ImportError:
                            raise _LocalTrialPruned(
                                f"Pruned trial {trial.number} at ep {epoch} (J_HPO={j_hpo:.4f})"
                            )

                if epochs_no_improve >= int(patience):
                    early_stopped = True
                    print(
                        f"{prefix}[EARLY STOP] No J_HPO improvement for {patience} epochs "
                        f"(best={best_j_hpo:.4f} @ ep {best_epoch}).",
                        flush=True,
                    )

            # Patch 4 (SPEC-KAGGLE-DDP-V2.1): unified int32 broadcast of [should_stop_early, should_stop_watchdog]
            should_stop_early_local = bool(early_stopped) if is_main else False
            should_stop_watchdog_local = (
                bool(
                    trial is None
                    and watchdog is not None
                    and epoch < int(max_epochs)
                    and not should_stop_early_local
                    and watchdog.should_stop()
                )
                if is_main
                else False
            )
            early_stopped, stop_after = _ddp_broadcast_control_flags(
                should_stop_early_local,
                should_stop_watchdog_local,
                device=device,
                distributed=distributed,
            )
            if early_stopped:
                break
            if stop_after:
                watchdog_paused = True
                if is_main:
                    watchdog.check_and_pause(
                        arch=arch_name,
                        stage=stage_label,
                        mirror=mirror,
                        telemetry=telemetry,
                        on_pause=lambda ep=epoch: _flush_on_watchdog(ep),
                        resume_hint=f"next=ep {epoch + 1:03d}/{int(max_epochs):03d}",
                        exit_process=bool(exit_on_watchdog and not distributed),
                    )
                break
    finally:
        _shutdown_dataloader_workers(train_loader)
        _shutdown_dataloader_workers(val_loader)

    # Restore best weights onto unwrapped module on rank 0
    if is_main:
        if persist_to_disk and best_ckpt_path.is_file():
            best_loaded = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            raw_model.load_state_dict(best_loaded["model_state_dict"])
        elif best_state_cpu is not None:
            raw_model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})
        raw_model.eval()
        if struct_logger is not None:
            struct_logger.log_event(
                "stage_b_fit_complete",
                {
                    "best_epoch": int(best_epoch),
                    "best_j_hpo": float(best_j_hpo),
                    "epochs_completed": int(last_completed_epoch),
                    "early_stopped": bool(early_stopped),
                    "watchdog_paused": bool(watchdog_paused),
                },
                epoch=int(last_completed_epoch) if last_completed_epoch > 0 else None,
            )
            struct_logger.write_sha256_manifest()

    return {
        "arch": arch_name,
        "best_j_hpo": float(best_j_hpo),
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_val_metrics,
        "epochs_completed": int(last_completed_epoch),
        "early_stopped": bool(early_stopped),
        "budget_stopped": bool(watchdog_paused),
        "watchdog_paused": bool(watchdog_paused),
        "history": history,
        "checkpoint_best_path": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "checkpoint_last_path": str(last_ckpt_path) if last_ckpt_path.is_file() else None,
        "metrics_history_path": str(history_path) if history_path.is_file() else None,
    }


class _LocalTrialPruned(Exception):
    """Internal trial-pruned exception used when Optuna is not installed."""


# ---------------------------------------------------------------------------
# Dual-T4 DDP Launcher & Stage-B Training Entry Driver
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_stage_b_worker(
    rank: int,
    world_size: int,
    master_port: int,
    payload: Dict[str, Any],
) -> None:
    """``torch.multiprocessing.spawn`` worker for 2x Tesla T4 (or CPU gloo) DDP Stage-B training."""
    _configure_live_stdio()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)

    backend = str(payload.get("ddp_backend") or ("nccl" if torch.cuda.is_available() else "gloo"))
    use_cuda = backend == "nccl" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(rank)

    timeout_min = int(payload.get("ddp_timeout_minutes", DDP_PROCESS_GROUP_TIMEOUT_MINUTES))
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=max(1, timeout_min)),
    )
    ddp_model: Optional[nn.Module] = None
    base_model: Optional[nn.Module] = None
    try:
        arch = str(payload["arch"])
        config = dict(payload["config"])
        hparams = dict(payload["hparams"])
        runs_dir = Path(payload["runs_dir"])
        projection_dir = Path(payload["projection_dir"])
        norm_path = Path(payload["normalization_path"])
        modal_path = Path(payload["modal_basis_path"])
        pvt_path = Path(payload["pvt_path"])

        seed_everything(int(config.get("SEED", DEFAULT_SEED)))
        if use_cuda:
            device, amp_dtype, use_scaler = detect_device_and_amp(
                allow_cpu_fallback=False,
                device_index=rank,
                prefer_fp16=True,
            )
        else:
            device, amp_dtype, use_scaler = torch.device("cpu"), None, False

        normalizer = PipelineNormalizer.from_json(
            norm_path,
            expected_sha256=payload.get("expected_norm_sha256"),
        )
        dsti = DSTIReconstructor(modal_path).to(device)
        pvt_table = TorchPVTTable(pvt_path).to(device)

        base_model = build_model(arch, hparams, normalizer, dsti, pvt_table=pvt_table).to(device)
        # Patch 2 (SPEC-KAGGLE-DDP-V2.1): disable redundant static buffer broadcasts
        if use_cuda:
            ddp_model = DDP(
                base_model,
                device_ids=[rank],
                output_device=rank,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
        else:
            ddp_model = DDP(
                base_model,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )

        loss_w = extract_loss_weights(hparams, config)
        criterion = PhysicsInformedLoss(
            pvt_table=pvt_table,
            normalizer=normalizer,
            w1=loss_w["w1"],
            w2=loss_w["w2"],
            w3=loss_w["w3"],
            w4=loss_w["w4"],
            w5=loss_w["w5"],
            e_start=int(config.get("E_START", hparams.get("warmup_e_start", 5))),
            e_ramp=int(config.get("E_RAMP", hparams.get("warmup_e_ramp", 10))),
            eos_loss_mode=str(hparams.get("eos_loss_mode", config.get("EOS_LOSS_MODE", DEFAULT_EOS_LOSS_MODE))),
            eos_rel_tol=float(hparams.get("eos_rel_tol", config.get("EOS_REL_TOL", DEFAULT_EOS_REL_TOL))),
            grad_every_n_steps=int(config.get("GRAD_EVERY_N_STEPS", hparams.get("grad_every_n_steps", 4))),
            max_grad_samples=int(config.get("MAX_GRAD_SAMPLES", hparams.get("max_grad_samples", 32))),
            l_grad_mask_mode=str(
                hparams.get("l_grad_mask_mode", config.get("L_GRAD_MASK_MODE", DEFAULT_L_GRAD_MASK_MODE))
            ),
            l_grad_flow_tol_kg_s=float(
                hparams.get(
                    "l_grad_flow_tol_kg_s",
                    config.get("L_GRAD_FLOW_TOL_KG_S", DEFAULT_L_GRAD_FLOW_TOL_KG_S),
                )
            ),
        )

        watchdog = WatchdogTimer(
            max_hours=float(payload["max_session_hours"]),
            start_time=float(payload["session_start"]),
        )
        mirror = (
            ArtifactMirror(
                arch=arch,
                work_dir=Path(payload["work_dir"]),
                enabled=bool(payload["enable_mirror"]),
            )
            if rank == 0
            else None
        )
        telemetry = (
            TelemetryNotifier(enabled=bool(payload["enable_telemetry"]))
            if rank == 0
            else None
        )

        fit_res = fit_model(
            model=ddp_model,
            projection_dir=projection_dir,
            normalizer=normalizer,
            criterion=criterion,
            config=config,
            hparams=hparams,
            run_dir=runs_dir,
            device=device,
            amp_dtype=amp_dtype,
            use_scaler=use_scaler,
            max_epochs=int(config.get("STAGE_B_EPOCHS", 80)),
            patience=int(config.get("EARLY_STOP_PATIENCE", 12)),
            resume=True,
            fresh_start=bool(payload.get("fresh_start", False)),
            trial=None,
            max_train_steps=payload.get("max_train_steps"),
            max_val_batches=payload.get("max_val_batches"),
            train_subset_fraction=1.0,
            watchdog=watchdog,
            mirror=mirror,
            telemetry=telemetry,
            telemetry_every_n_epochs=int(payload.get("telemetry_every_n_epochs", 5)),
            mirror_every_n_epochs=int(payload.get("mirror_every_n_epochs", 5)),
            distributed=True,
            rank=rank,
            world_size=world_size,
            exit_on_watchdog=False,
            stage_label="Stage-B",
        )

        if rank == 0:
            fit_res["n_params"] = int(count_parameters(base_model))
            fit_res["ddp_world_size"] = int(world_size)
            save_json_atomic(runs_dir / "_ddp_stage_b_result.json", fit_res)
        dist.barrier()
    finally:
        ddp_model = None
        base_model = None
        gc.collect()
        if use_cuda:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def run_stage_b_training(
    arch: str,
    assets: Mapping[str, Any],
    work_dir: Union[str, Path],
    *,
    config: Optional[Mapping[str, Any]] = None,
    hparams: Optional[Mapping[str, Any]] = None,
    normalizer: Optional[Any] = None,
    dsti: Optional[Any] = None,
    pvt_table: Optional[Any] = None,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
    use_scaler: Optional[bool] = None,
    use_ddp: Optional[bool] = None,
    ddp_world_size: Optional[int] = None,
    fresh_start: Optional[bool] = None,
    watchdog: Optional[WatchdogTimer] = None,
    mirror: Optional[ArtifactMirror] = None,
    telemetry: Optional[TelemetryNotifier] = None,
    telemetry_every_n_epochs: int = 5,
    mirror_every_n_epochs: int = 5,
    max_train_steps: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    allow_cpu_fallback: bool = True,
    exit_on_watchdog: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Run Stage-B 100%-data training (80 epochs, patience 12, DDP on 2x T4 or single-GPU/CPU)."""
    arch_norm = normalize_arch(arch)
    work_path = Path(work_dir)
    runs_dir = resolve_runs_dir(work_path)
    runs_dir.mkdir(parents=True, exist_ok=True)

    eff_cfg: Dict[str, Any] = {
        "ACTIVE_ARCH": arch_norm,
        "STAGE_B_EPOCHS": 80,
        "EARLY_STOP_PATIENCE": 12,
        "E_START": 5,
        "E_RAMP": 10,
        "GRAD_EVERY_N_STEPS": 4,
        "MAX_GRAD_SAMPLES": 32,
        "GRAD_CLIP_NORM": 1.0,
        "BATCH_SIZE": 256 if torch.cuda.is_available() else 128,
        "EVAL_BATCH_SIZE": 256,
        "NUM_WORKERS": 2 if torch.cuda.is_available() else 0,
        "PREFETCH_FACTOR": 4,
        "PRELOAD_RAM": False,
        "SHUFFLE_BUFFER_SIZE": 4096,
        "USE_TORCH_COMPILE": False,
        "TORCH_COMPILE_MODE": "reduce-overhead",
        "SEED": DEFAULT_SEED,
        "EOS_LOSS_MODE": DEFAULT_EOS_LOSS_MODE,
        "EOS_REL_TOL": DEFAULT_EOS_REL_TOL,
        "L_GRAD_MASK_MODE": DEFAULT_L_GRAD_MASK_MODE,
        "L_GRAD_FLOW_TOL_KG_S": DEFAULT_L_GRAD_FLOW_TOL_KG_S,
        "LOSS_WEIGHTS": {"w1": 1.0, "w2": 0.25, "w3": 0.08, "w4": 1.0, "w5": 0.10},
    }
    raw_cfg = dict(config) if config else {}
    eff_cfg.update(raw_cfg)
    eff_cfg["ACTIVE_ARCH"] = arch_norm

    chosen_hp, hp_source = load_stage_b_hparams(
        arch_norm,
        runs_dir,
        batch_size=int(eff_cfg["BATCH_SIZE"]),
        loss_weights=eff_cfg.get("LOSS_WEIGHTS"),
        hparams_override=hparams,
        fallback_hparams_path=eff_cfg.get("FALLBACK_HPARAMS_PATH"),
    )
    # Honor schedule/EOS/L_grad settings embedded in locked hparams unless explicitly overridden in config
    if "E_START" not in raw_cfg and "warmup_e_start" in chosen_hp:
        eff_cfg["E_START"] = int(chosen_hp["warmup_e_start"])
    if "E_RAMP" not in raw_cfg and "warmup_e_ramp" in chosen_hp:
        eff_cfg["E_RAMP"] = int(chosen_hp["warmup_e_ramp"])
    if "GRAD_EVERY_N_STEPS" not in raw_cfg and "grad_every_n_steps" in chosen_hp:
        eff_cfg["GRAD_EVERY_N_STEPS"] = int(chosen_hp["grad_every_n_steps"])
    if "MAX_GRAD_SAMPLES" not in raw_cfg and "max_grad_samples" in chosen_hp:
        eff_cfg["MAX_GRAD_SAMPLES"] = int(chosen_hp["max_grad_samples"])
    if "EOS_LOSS_MODE" not in raw_cfg and "eos_loss_mode" in chosen_hp:
        eff_cfg["EOS_LOSS_MODE"] = str(chosen_hp["eos_loss_mode"])
    if "EOS_REL_TOL" not in raw_cfg and "eos_rel_tol" in chosen_hp:
        eff_cfg["EOS_REL_TOL"] = float(chosen_hp["eos_rel_tol"])
    if "L_GRAD_MASK_MODE" not in raw_cfg and "l_grad_mask_mode" in chosen_hp:
        eff_cfg["L_GRAD_MASK_MODE"] = str(chosen_hp["l_grad_mask_mode"])
    if "L_GRAD_FLOW_TOL_KG_S" not in raw_cfg and "l_grad_flow_tol_kg_s" in chosen_hp:
        eff_cfg["L_GRAD_FLOW_TOL_KG_S"] = float(chosen_hp["l_grad_flow_tol_kg_s"])

    # Resolve fresh_start: explicit arg > PIPETWIN_FRESH_START env > config > chosen_hp > False
    env_fresh_raw = os.environ.get("PIPETWIN_FRESH_START", "").strip().lower()
    if fresh_start is not None:
        eff_fresh_start = bool(fresh_start)
    elif env_fresh_raw:
        eff_fresh_start = env_fresh_raw in ("1", "true", "yes", "on")
    elif "FRESH_START" in raw_cfg:
        eff_fresh_start = bool(raw_cfg["FRESH_START"])
    else:
        eff_fresh_start = bool(chosen_hp.get("fresh_start", False))

    if eff_fresh_start:
        clear_stale_training_state(arch_norm, work_path)

    n_cuda = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if use_ddp is None:
        ddp_requested = n_cuda >= 2
        eff_ddp_world = n_cuda if ddp_requested else 1
        ddp_backend = "nccl"
    elif bool(use_ddp):
        if n_cuda >= 2:
            ddp_requested = True
            eff_ddp_world = int(ddp_world_size) if ddp_world_size is not None else n_cuda
            ddp_backend = "nccl"
        elif ddp_world_size is not None and int(ddp_world_size) >= 2 and allow_cpu_fallback:
            ddp_requested = True
            eff_ddp_world = int(ddp_world_size)
            ddp_backend = "gloo"
        else:
            ddp_requested = False
            eff_ddp_world = 1
            ddp_backend = "gloo"
    else:
        ddp_requested = False
        eff_ddp_world = 1
        ddp_backend = "gloo"

    eff_watchdog = (
        watchdog
        if watchdog is not None
        else WatchdogTimer(max_hours=float(eff_cfg.get("MAX_SESSION_HOURS", DEFAULT_MAX_SESSION_HOURS)))
    )

    if device is None or use_scaler is None:
        det_dev, det_amp, det_scaler = detect_device_and_amp(
            allow_cpu_fallback=allow_cpu_fallback,
            device_index=0 if n_cuda > 0 else None,
            prefer_fp16=True,
        )
        eff_device = det_dev if device is None else device
        eff_amp = det_amp if (device is None and amp_dtype is None) else amp_dtype
        eff_scaler = det_scaler if use_scaler is None else bool(use_scaler)
    else:
        eff_device = device
        eff_amp = amp_dtype
        eff_scaler = bool(use_scaler)

    eff_norm = (
        normalizer
        if normalizer is not None
        else PipelineNormalizer.from_json(
            assets["normalization_path"],
            expected_sha256=assets.get("expected_norm_sha256"),
        )
    )
    eff_dsti = (
        dsti
        if dsti is not None
        else DSTIReconstructor(assets["modal_basis_path"]).to(eff_device)
    )
    eff_pvt = (
        pvt_table
        if pvt_table is not None
        else TorchPVTTable(assets["pvt_path"]).to(eff_device)
    )

    stage_b_epochs = int(eff_cfg["STAGE_B_EPOCHS"])
    patience = int(eff_cfg["EARLY_STOP_PATIENCE"])
    per_gpu_bsz = int(chosen_hp["batch_size"])
    global_bsz = per_gpu_bsz * (eff_ddp_world if ddp_requested else 1)

    mode_str = (
        f"DDP {eff_ddp_world}x {'GPU' if ddp_backend == 'nccl' else 'CPU/gloo'}"
        if ddp_requested
        else str(eff_device)
    )
    print("=" * 78, flush=True)
    print(
        f" STAGE-B FULL TRAINING ({arch_norm}) | 100% train | "
        f"mode={mode_str} | "
        f"epochs={stage_b_epochs} | patience={patience} | "
        f"batch={per_gpu_bsz}/gpu (effective={global_bsz}) | "
        f"warmup(e_start={eff_cfg['E_START']}, e_ramp={eff_cfg['E_RAMP']}) | "
        f"eos={eff_cfg['EOS_LOSS_MODE']} (tol={eff_cfg['EOS_REL_TOL']}) | "
        f"fresh_start={eff_fresh_start}",
        flush=True,
    )
    print(f" HParams source: {hp_source}", flush=True)
    print(f" HParams       : {chosen_hp}", flush=True)
    print(f" Runs dir      : {runs_dir}", flush=True)
    print("=" * 78, flush=True)

    if ddp_requested:
        pkg_parent_raw = Path(__file__).parent.parent
        pkg_parent = str(
            pkg_parent_raw
            if (pkg_parent_raw / "pipetwin_train" / "__init__.py").is_file()
            else Path(__file__).resolve().parent.parent
        )
        cur_pp = os.environ.get("PYTHONPATH", "")
        pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
        if pkg_parent not in pp_parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([pkg_parent, *pp_parts]) if pp_parts else pkg_parent
        port = _find_free_port()
        ddp_payload = {
            "arch": arch_norm,
            "config": eff_cfg,
            "hparams": chosen_hp,
            "work_dir": str(work_path),
            "runs_dir": str(runs_dir),
            "projection_dir": str(assets["projection_dir"]),
            "normalization_path": str(assets["normalization_path"]),
            "modal_basis_path": str(assets["modal_basis_path"]),
            "pvt_path": str(assets["pvt_path"]),
            "expected_norm_sha256": assets.get("expected_norm_sha256"),
            "max_session_hours": eff_watchdog.max_hours,
            "session_start": eff_watchdog.start_time,
            "enable_mirror": bool(mirror.enabled) if mirror is not None else False,
            "enable_telemetry": bool(telemetry.enabled) if telemetry is not None else False,
            "telemetry_every_n_epochs": int(telemetry_every_n_epochs),
            "mirror_every_n_epochs": int(mirror_every_n_epochs),
            "max_train_steps": max_train_steps,
            "max_val_batches": max_val_batches,
            "fresh_start": bool(eff_fresh_start),
            "ddp_backend": ddp_backend,
            "ddp_timeout_minutes": DDP_PROCESS_GROUP_TIMEOUT_MINUTES,
        }
        mp.spawn(
            _ddp_stage_b_worker,
            args=(eff_ddp_world, port, ddp_payload),
            nprocs=eff_ddp_world,
            join=True,
        )
        res_file = runs_dir / "_ddp_stage_b_result.json"
        if not res_file.is_file():
            raise RuntimeError("DDP Stage-B worker exited without writing result summary.")
        fit_result = json.loads(res_file.read_text(encoding="utf-8"))
        try:
            res_file.unlink()
        except OSError:
            pass

        if fit_result.get("watchdog_paused") and exit_on_watchdog:
            sys.exit(0)

        model = build_model(arch_norm, chosen_hp, eff_norm, eff_dsti, pvt_table=eff_pvt).to(
            eff_device
        )
        best_ckpt = runs_dir / "checkpoint_best.pt"
        last_ckpt = runs_dir / "checkpoint_last.pt"
        load_ckpt = best_ckpt if best_ckpt.is_file() else (last_ckpt if last_ckpt.is_file() else None)
        if load_ckpt is not None:
            ckpt = torch.load(load_ckpt, map_location=eff_device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        n_params = int(count_parameters(model))
    else:
        seed_everything(int(eff_cfg["SEED"]))
        base_model = build_model(
            arch_norm, chosen_hp, eff_norm, eff_dsti, pvt_table=eff_pvt
        ).to(eff_device)
        n_params = int(count_parameters(base_model))
        model_run = maybe_compile_model(
            base_model,
            enabled=bool(eff_cfg.get("USE_TORCH_COMPILE", False)),
            mode=str(eff_cfg.get("TORCH_COMPILE_MODE", "reduce-overhead")),
            device=eff_device,
        )
        loss_w = extract_loss_weights(chosen_hp, eff_cfg)
        criterion = PhysicsInformedLoss(
            pvt_table=eff_pvt,
            normalizer=eff_norm,
            w1=loss_w["w1"],
            w2=loss_w["w2"],
            w3=loss_w["w3"],
            w4=loss_w["w4"],
            w5=loss_w["w5"],
            e_start=int(eff_cfg.get("E_START", 5)),
            e_ramp=int(eff_cfg.get("E_RAMP", 10)),
            eos_loss_mode=str(eff_cfg.get("EOS_LOSS_MODE", DEFAULT_EOS_LOSS_MODE)),
            eos_rel_tol=float(eff_cfg.get("EOS_REL_TOL", DEFAULT_EOS_REL_TOL)),
            grad_every_n_steps=int(eff_cfg.get("GRAD_EVERY_N_STEPS", 4)),
            max_grad_samples=int(eff_cfg.get("MAX_GRAD_SAMPLES", 32)),
            l_grad_mask_mode=str(eff_cfg.get("L_GRAD_MASK_MODE", DEFAULT_L_GRAD_MASK_MODE)),
            l_grad_flow_tol_kg_s=float(
                eff_cfg.get("L_GRAD_FLOW_TOL_KG_S", DEFAULT_L_GRAD_FLOW_TOL_KG_S)
            ),
        )
        fit_result = fit_model(
            model=model_run,
            projection_dir=assets["projection_dir"],
            normalizer=eff_norm,
            criterion=criterion,
            config=eff_cfg,
            hparams=chosen_hp,
            run_dir=runs_dir,
            device=eff_device,
            amp_dtype=eff_amp,
            use_scaler=eff_scaler,
            max_epochs=stage_b_epochs,
            patience=patience,
            resume=True,
            fresh_start=eff_fresh_start,
            trial=None,
            max_train_steps=max_train_steps,
            max_val_batches=max_val_batches,
            train_subset_fraction=1.0,
            watchdog=eff_watchdog,
            mirror=mirror,
            telemetry=telemetry,
            telemetry_every_n_epochs=telemetry_every_n_epochs,
            mirror_every_n_epochs=mirror_every_n_epochs,
            distributed=False,
            rank=0,
            world_size=1,
            exit_on_watchdog=exit_on_watchdog,
            stage_label="Stage-B",
        )
        model = unwrap_model(model_run)

    curves_path = plot_stage_b_training_curves(
        fit_result.get("history") or [],
        runs_dir / "stage_b_training_curves.png",
        arch=arch_norm,
    )
    write_sha256_manifest(
        runs_dir, manifest_path=runs_dir / "structured_logs" / "sha256_manifest.txt"
    )
    fit_result.update(
        {
            "hparams": chosen_hp,
            "hparams_source": hp_source,
            "fresh_start": bool(eff_fresh_start),
            "n_params": int(n_params),
            "ddp_enabled": bool(ddp_requested),
            "ddp_world_size": int(eff_ddp_world if ddp_requested else 1),
            "training_curves_path": str(curves_path) if curves_path is not None else None,
        }
    )
    return model, fit_result


__all__ = [
    "DDP_PROCESS_GROUP_TIMEOUT_MINUTES",
    "DEFAULT_MAX_SESSION_HOURS",
    "DEFAULT_SEED",
    "WatchdogTimer",
    "_LocalTrialPruned",
    "_ddp_broadcast_control_flags",
    "_validate_resume_checkpoint",
    "compute_hpo_objective",
    "compute_stratified_metrics",
    "detect_device_and_amp",
    "evaluate_split",
    "extract_loss_weights",
    "fit_model",
    "load_stage_b_hparams",
    "make_amp_autocast",
    "plot_stage_b_training_curves",
    "run_stage_b_training",
    "save_checkpoint_atomic",
    "save_json_atomic",
    "seed_everything",
    "train_one_epoch",
]

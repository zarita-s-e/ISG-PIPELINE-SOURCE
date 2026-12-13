"""371-Hour Real-SCADA Cold-Start Simulated Online Deployment Benchmark for PipeTwin-450.

Evaluates a frozen theta-conditioned surrogate (default: ``PI-GRU v2.3``) under
strictly causal simulated online deployment on the real plant SCADA archive
(``data/scada_transient_317h.csv``, 371 hourly observations ``TIME_H = 0..370 h``):

1. Strict causality: at deployment clock ``t_now``, only ``<= t_now`` pressure
   observations are used for parameter estimation (``M0``--``M7``, ``M6_huber``,
   ``M6_iukf``) and lookback encoding, with optional causal thermal / persistence
   boundary ablations.
2. Cold-start convergence from ``THETA_PRIOR_MEAN = (1.10, 0.975, 0.75)`` toward
   offline 1-D FVM PDE truth ``(1.000137, 0.921482, 1.605457)``.
3. Multi-horizon forecast accuracy (``1 h .. 168 h``), operational regime
   stratification (``Nominal``, ``Supply Drop``, ``Depletion``, ``Repressurization``),
   GERG-2008 EOS linepack inventory parity, and CPU latency / real-time margin
   vs. ``solve_numba_rk4`` and causal statistical baselines.
4. Dual-timescale ``TwoLayerCUSUM`` FDI audit on healthy real SCADA and injected
   post-settling faults (``step_meter_bias``, ``stuck_pressure``, ``stuck_temperature``)
   comparing unfrozen vs. freeze-on-alarm online calibration.
5. Publication-grade 300-DPI diagnostic figures, CSV/JSON scorecards, and
   Markdown benchmark report.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from benchmarks.common import BARG_TO_PA_OFFSET, CELSIUS_TO_KELVIN_OFFSET, make_output_grid
from benchmarks.cpu_solvers import solve_numba_rk4
from benchmarks.scada_accuracy import (
    build_scada_case,
    classify_scada_regimes,
    compute_linepack_tonnes,
    load_scada_ground_truth,
)

from .calibration_bench.calibrators import (
    CALIBRATOR_REGISTRY,
    DEFAULT_PRIOR_COV_DIAG,
    build_calibrator,
    normalize_method_id,
)
from .calibration_bench.runner import load_frozen_surrogate
from .data_loader import (
    LOOKBACK_L_H,
    THETA_PRIOR_MEAN,
    PipelineNormalizer,
    discover_projection_assets,
)
from .mhe_eval import TwoLayerCUSUM
from .models import unwrap_model
from .persistence import save_json_atomic
from .physics import DSTIReconstructor, TorchPVTTable


# Offline 1-D FVM PDE calibrated reference for data/scada_transient_317h.csv (policy="inlet")
OFFLINE_PDE_THETA_REF: Tuple[float, float, float] = (1.000137, 0.921482, 1.605457)
THETA_LABELS: Tuple[str, str, str] = ("alpha_eps", "k_c", "eps_drift_kg_s")
DEFAULT_HORIZONS_H: Tuple[int, ...] = (1, 6, 12, 24, 48, 72, 120, 168)
DEFAULT_METHODS: Tuple[str, ...] = (
    "M6_iukf",
    "M6_huber",
    "M5",
    "M4",
    "M3",
    "M2",
    "M7",
    "M0",
)
REGIME_ORDER: Tuple[str, ...] = (
    "Nominal / Quasi-Steady",
    "Supply Drop (Q_in < 90 kg/s)",
    "Depletion (dP/dt < -0.10 bar/h)",
    "Repressurization (dP/dt > +0.10 bar/h)",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _compute_regression_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, Optional[float]]:
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    true = np.asarray(y_true, dtype=np.float64).ravel()
    mask = np.isfinite(pred) & np.isfinite(true)
    pred = pred[mask]
    true = true[mask]
    if pred.size == 0:
        return {
            "n": 0,
            "rmse": None,
            "mae": None,
            "p95": None,
            "max": None,
            "bias": None,
            "r2": None,
        }
    err = pred - true
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(abs_err))
    p95 = float(np.percentile(abs_err, 95.0))
    mx = float(np.max(abs_err))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1.0e-12 else None
    return {
        "n": int(pred.size),
        "rmse": rmse,
        "mae": mae,
        "p95": p95,
        "max": mx,
        "bias": bias,
        "r2": r2,
    }


def _compute_endpoint_metrics(
    p_pred_2d: np.ndarray,
    p_true_2d: np.ndarray,
) -> Dict[str, Any]:
    """Compute overall, inlet, outlet, and dP metrics for `(M, 2)` bar arrays."""
    pp = np.asarray(p_pred_2d, dtype=np.float64).reshape(-1, 2)
    pt = np.asarray(p_true_2d, dtype=np.float64).reshape(-1, 2)
    dp_pred = pp[:, 0] - pp[:, 1]
    dp_true = pt[:, 0] - pt[:, 1]
    return {
        "overall": _compute_regression_metrics(pp, pt),
        "inlet": _compute_regression_metrics(pp[:, 0], pt[:, 0]),
        "outlet": _compute_regression_metrics(pp[:, 1], pt[:, 1]),
        "dP": _compute_regression_metrics(dp_pred, dp_true),
    }


def _causal_trapezoidal_quad(arr: np.ndarray) -> np.ndarray:
    """Strictly causal backward-interval quadrature: q[0]=a[0], q[m]=0.5*(a[m-1]+a[m])."""
    a = np.asarray(arr, dtype=np.float64)
    out = np.empty_like(a)
    if a.size == 0:
        return out
    out[0] = a[0]
    if a.size > 1:
        out[1:] = 0.5 * (a[:-1] + a[1:])
    return out


def load_scada_371h_series(
    scada_csv_path: Union[str, Path] = "data/scada_transient_317h.csv",
    *,
    quad_mode: str = "trapezoidal",
) -> Dict[str, Any]:
    """Load `data/scada_transient_317h.csv` and build causal SI/bar `X_full`, `U_full`, `P_full`."""
    csv_p = Path(scada_csv_path)
    if not csv_p.is_file():
        raise FileNotFoundError(f"SCADA CSV not found: {csv_p}")
    mode = str(quad_mode).strip().lower()
    if mode not in ("trapezoidal", "point"):
        raise ValueError(f"Unsupported quad_mode={quad_mode!r}; expected 'trapezoidal' or 'point'.")

    scada_raw = load_scada_ground_truth(csv_p)
    p_in_bar = scada_raw["P_in_barg"] + 1.01325
    p_out_bar = scada_raw["P_out_barg"] + 1.01325
    q_in = scada_raw["Q_in"]
    q_out = scada_raw["Q_out"]
    t_in_k = scada_raw["T_in_K"]
    t_out_k = scada_raw["T_out_K"]

    if mode == "trapezoidal":
        qi_use = _causal_trapezoidal_quad(q_in)
        qo_use = _causal_trapezoidal_quad(q_out)
        ti_use = _causal_trapezoidal_quad(t_in_k)
        to_use = _causal_trapezoidal_quad(t_out_k)
    else:
        qi_use = q_in.astype(np.float64, copy=True)
        qo_use = q_out.astype(np.float64, copy=True)
        ti_use = t_in_k.astype(np.float64, copy=True)
        to_use = t_out_k.astype(np.float64, copy=True)

    # X_hist channel order: [P_in_bar, m_in_obs, T_in_K, P_out_bar, m_out, T_out_K]
    x_full = np.column_stack(
        [p_in_bar, qi_use, ti_use, p_out_bar, qo_use, to_use]
    ).astype(np.float32)
    # U_fut channel order: [m_in_sched_fut, T_in_sched_fut, m_out_sched_fut, T_out_sched_fut]
    u_full = np.column_stack([qi_use, ti_use, qo_use, to_use]).astype(np.float32)
    p_full = np.column_stack([p_in_bar, p_out_bar]).astype(np.float32)

    regimes = classify_scada_regimes(scada_raw)
    return {
        "csv_path": str(csv_p),
        "csv_sha256": _sha256_file(csv_p),
        "quad_mode": mode,
        "n_rows": int(scada_raw["n_rows"]),
        "t_hours": scada_raw["t_hours"].astype(np.float64),
        "raw": scada_raw,
        "X_full": x_full,
        "U_full": u_full,
        "P_full": p_full,
        "regimes": regimes,
    }


def compute_lookback_excitation(
    p_full: np.ndarray,
    t_start: int,
    t_end_inclusive: int,
    dt_s: float = 3600.0,
) -> float:
    """Causal lookback pressure excitation ``a_tau`` [bar^2/s^2] over ``[t_start .. t_end]``."""
    s = max(0, int(t_start))
    e = min(int(p_full.shape[0]) - 1, int(t_end_inclusive))
    if e <= s:
        return 0.0
    seg = np.asarray(p_full[s : e + 1], dtype=np.float64)
    dp_dt = np.diff(seg, axis=0) / float(dt_s)
    return float(np.mean(dp_dt[:, 0] ** 2 + dp_dt[:, 1] ** 2))


def build_boundary_forecast_variant(
    u_full: np.ndarray,
    x_full: np.ndarray,
    t0: int,
    horizon: int,
    mode: str = "nomination_exact",
) -> np.ndarray:
    """Construct future control tensor `(horizon, 4)` under varying boundary realism."""
    h = int(horizon)
    if h <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    m = str(mode).strip().lower()
    if m == "nomination_exact":
        return np.ascontiguousarray(u_full[t0 + 1 : t0 + 1 + h], dtype=np.float32)
    if m == "zero_nomination_persistence":
        return np.ascontiguousarray(
            np.repeat(u_full[t0 : t0 + 1], h, axis=0), dtype=np.float32
        )
    if m == "causal_thermal":
        out = np.array(u_full[t0 + 1 : t0 + 1 + h], dtype=np.float32, copy=True)
        # Replace future T_in, T_out strictly causally from trailing 24h diurnal profile (<= t0)
        if t0 >= 24:
            hist_tin = x_full[t0 - 23 : t0 + 1, 2]
            hist_tout = x_full[t0 - 23 : t0 + 1, 5]
            idx = np.arange(h, dtype=np.int64) % 24
            out[:, 1] = hist_tin[idx]
            out[:, 3] = hist_tout[idx]
        else:
            out[:, 1] = float(x_full[t0, 2])
            out[:, 3] = float(x_full[t0, 5])
        return np.ascontiguousarray(out, dtype=np.float32)
    raise ValueError(f"Unknown boundary forecast mode={mode!r}")


def slice_causal_window(
    x_full: np.ndarray,
    u_full: np.ndarray,
    p_full: np.ndarray,
    t0: int,
    horizon: int,
    *,
    allow_cold_pad: bool = False,
    boundary_mode: str = "nomination_exact",
) -> Dict[str, Any]:
    """Slice strictly causal `(X_hist, P_0_ends, U_fut, P_true, a_tau)` at origin `t0`."""
    t0_i = int(t0)
    h = int(horizon)
    n_tot = int(p_full.shape[0])
    if t0_i < 0 or t0_i + h >= n_tot:
        raise ValueError(f"Invalid slice t0={t0_i}, horizon={h} for n_tot={n_tot}")
    if t0_i < LOOKBACK_L_H - 1:
        if not allow_cold_pad:
            raise ValueError(
                f"Origin t0={t0_i} < {LOOKBACK_L_H - 1} requires allow_cold_pad=True."
            )
        pad_len = (LOOKBACK_L_H - 1) - t0_i
        pad_block = np.repeat(x_full[0:1], pad_len, axis=0)
        xh = np.concatenate([pad_block, x_full[0 : t0_i + 1]], axis=0)
        a_tau = compute_lookback_excitation(p_full, 0, t0_i)
    else:
        xh = x_full[t0_i - (LOOKBACK_L_H - 1) : t0_i + 1]
        a_tau = compute_lookback_excitation(p_full, t0_i - (LOOKBACK_L_H - 1), t0_i)

    p0 = p_full[t0_i]
    uf = build_boundary_forecast_variant(u_full, x_full, t0_i, h, mode=boundary_mode)
    p_true = p_full[t0_i + 1 : t0_i + 1 + h]
    return {
        "X_hist": np.ascontiguousarray(xh, dtype=np.float32),
        "P_0_ends": np.ascontiguousarray(p0, dtype=np.float32),
        "U_fut": uf,
        "P_true": np.ascontiguousarray(p_true, dtype=np.float32),
        "a_tau": float(a_tau),
    }


@torch.no_grad()
def _surrogate_predict(
    model: torch.nn.Module,
    normalizer: PipelineNormalizer,
    device: torch.device,
    x_hist_np: np.ndarray,
    p0_np: np.ndarray,
    u_fut_np: np.ndarray,
    theta_np: Sequence[float],
    *,
    full_outputs: bool = False,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Run one strictly float32 surrogate rollout and measure wall latency [ms]."""
    raw_model = unwrap_model(model)
    xh = torch.from_numpy(x_hist_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    p0 = torch.from_numpy(p0_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    uf = torch.from_numpy(u_fut_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    th = torch.tensor(
        [float(theta_np[0]), float(theta_np[1]), float(theta_np[2])],
        device=device,
        dtype=torch.float32,
    ).unsqueeze(0)

    xh_n = normalizer.norm_x_hist(xh).float()
    uf_n = normalizer.norm_u_fut(uf).float()
    th_n = normalizer.norm_theta(th).float()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    with torch.amp.autocast(device_type=device.type, enabled=False):
        if (not full_outputs) and hasattr(raw_model, "forward_p_ends"):
            p_ends = raw_model.forward_p_ends(xh_n, p0, uf_n, th_n)
            out = {"P_ends_fut": p_ends[0].detach().cpu().numpy().astype(np.float64)}
        else:
            preds = raw_model(xh_n, p0, uf_n, th_n)
            out = {
                "P_ends_fut": preds["P_ends_fut"][0].detach().cpu().numpy().astype(np.float64),
                "linepack_kg": preds["linepack_kg"][0].detach().cpu().numpy().astype(np.float64),
                "delta_F_seg": preds["delta_F_seg"][0].detach().cpu().numpy().astype(np.float64),
            }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - t_start) * 1000.0
    return out, float(wall_ms)


def _eval_origins_list(n_rows: int = 371, stride_h: int = 12) -> List[int]:
    """Full 168h evaluation origins starting at t0 = 12 h through t0 = 202 h."""
    max_t0 = n_rows - 1 - 168  # 371 - 1 - 168 = 202
    origins = list(range(12, max_t0 + 1, int(stride_h)))
    if origins[-1] != max_t0:
        origins.append(max_t0)
    return origins


def _aggregate_horizon_metrics(
    records: Sequence[Mapping[str, Any]],
    horizons: Sequence[int],
    *,
    settled_min_t0: int = 60,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate RMSE/MAE/p95 across horizons `h` for `all` and `settled` subsets."""
    out: Dict[str, Dict[str, Any]] = {"all": {}, "settled": {}}
    for h in horizons:
        idx = int(h) - 1
        all_pred: List[np.ndarray] = []
        all_true: List[np.ndarray] = []
        set_pred: List[np.ndarray] = []
        set_true: List[np.ndarray] = []
        for rec in records:
            p_pred = rec["P_pred"]
            p_true = rec["P_true"]
            if p_pred.shape[0] > idx:
                all_pred.append(p_pred[idx : idx + 1])
                all_true.append(p_true[idx : idx + 1])
                if int(rec["t0_h"]) >= settled_min_t0:
                    set_pred.append(p_pred[idx : idx + 1])
                    set_true.append(p_true[idx : idx + 1])
        key = f"h_{int(h):03d}"
        out["all"][key] = (
            _compute_endpoint_metrics(np.vstack(all_pred), np.vstack(all_true))
            if all_pred
            else {}
        )
        out["settled"][key] = (
            _compute_endpoint_metrics(np.vstack(set_pred), np.vstack(set_true))
            if set_pred
            else {}
        )
    return out


def _aggregate_rolling_168h_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    pde_linepack_t: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Summarize full-168h rolling windows into all (`>=12`), cal (`>=24`), settled (`>=60`)."""
    full_recs = [r for r in records if int(r["P_pred"].shape[0]) == 168]
    subsets = {
        "all": [r for r in full_recs if int(r["t0_h"]) >= 12],
        "cal": [r for r in full_recs if int(r["t0_h"]) >= 24],
        "settled": [r for r in full_recs if int(r["t0_h"]) >= 60],
    }
    out: Dict[str, Any] = {}
    for sub_name, sub_recs in subsets.items():
        if not sub_recs:
            out[sub_name] = {}
            continue
        p_pred = np.concatenate([r["P_pred"] for r in sub_recs], axis=0)
        p_true = np.concatenate([r["P_true"] for r in sub_recs], axis=0)
        ep = _compute_endpoint_metrics(p_pred, p_true)
        lp_stats: Dict[str, Optional[float]] = {}
        if pde_linepack_t is not None and all(r.get("lp_pred_t") is not None for r in sub_recs):
            lp_pred_list = []
            lp_true_list = []
            dlp_pred_list = []
            dlp_true_list = []
            for r in sub_recs:
                t0_i = int(r["t0_h"])
                lp_p = np.asarray(r["lp_pred_t"], dtype=np.float64).ravel()
                lp_t = np.asarray(pde_linepack_t[t0_i + 1 : t0_i + 1 + lp_p.size], dtype=np.float64)
                lp0 = float(pde_linepack_t[t0_i])
                lp_pred_list.append(lp_p)
                lp_true_list.append(lp_t)
                dlp_pred_list.append(lp_p - lp_p[0])
                dlp_true_list.append(lp_t - lp0)
            lp_all_p = np.concatenate(lp_pred_list)
            lp_all_t = np.concatenate(lp_true_list)
            dlp_all_p = np.concatenate(dlp_pred_list)
            dlp_all_t = np.concatenate(dlp_true_list)
            lp_m = _compute_regression_metrics(lp_all_p, lp_all_t)
            dlp_m = _compute_regression_metrics(dlp_all_p, dlp_all_t)
            mean_lp = float(np.mean(lp_all_t))
            lp_stats = {
                "lp_rmse_t": lp_m["rmse"],
                "lp_mae_t": lp_m["mae"],
                "lp_rel_rmse_pct": (100.0 * lp_m["rmse"] / mean_lp) if lp_m["rmse"] is not None else None,
                "lp_delta_rmse_t": dlp_m["rmse"],
            }
        ep["linepack"] = lp_stats
        ep["n_windows"] = int(len(sub_recs))
        out[sub_name] = ep
    return out


def _aggregate_regime_metrics(
    hourly_records: Sequence[Mapping[str, Any]],
    regimes: np.ndarray,
    *,
    settled_min_t0: int = 60,
) -> Dict[str, Any]:
    """Stratify settled 1h-ahead and 24h-ahead predictions by SCADA operational regime."""
    out: Dict[str, Any] = {}
    for horizon_idx, h_label in ((0, "h_001"), (23, "h_024")):
        by_reg: Dict[str, Any] = {}
        for reg_name in REGIME_ORDER:
            p_pred_l: List[np.ndarray] = []
            p_true_l: List[np.ndarray] = []
            for rec in hourly_records:
                t0_i = int(rec["t0_h"])
                if t0_i < settled_min_t0:
                    continue
                target_t = t0_i + 1 + horizon_idx
                if target_t >= regimes.size or rec["P_pred"].shape[0] <= horizon_idx:
                    continue
                if regimes[target_t] == reg_name:
                    p_pred_l.append(rec["P_pred"][horizon_idx : horizon_idx + 1])
                    p_true_l.append(rec["P_true"][horizon_idx : horizon_idx + 1])
            by_reg[reg_name] = (
                _compute_endpoint_metrics(np.vstack(p_pred_l), np.vstack(p_true_l))
                if p_pred_l
                else {"overall": {"n": 0, "rmse": None}}
            )
        out[h_label] = by_reg
    return out


def simulate_online_deployment(
    model: torch.nn.Module,
    normalizer: PipelineNormalizer,
    pvt_table: TorchPVTTable,
    device: torch.device,
    scada_data: Mapping[str, Any],
    *,
    method_id: str = "M6_iukf",
    recal_stride_h: int = 12,
    boundary_mode: str = "nomination_exact",
    pde_linepack_t: Optional[np.ndarray] = None,
    m0_max_iter: int = 15,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Simulate strictly causal cold-start online deployment from t=12h to t=369h.

    ``method_id`` may be any calibrator in ``CALIBRATOR_REGISTRY`` (``M0``..``M7``,
    ``M6_huber``, ``M6_iukf``) or static baselines ``"uncalibrated_prior"`` and
    ``"oracle_pde_theta"``.
    """
    x_full: np.ndarray = scada_data["X_full"]
    u_full: np.ndarray = scada_data["U_full"]
    p_full: np.ndarray = scada_data["P_full"]
    regimes: np.ndarray = scada_data["regimes"]
    n_rows = int(scada_data["n_rows"])

    mode_key = str(method_id).strip()
    is_static_prior = mode_key == "uncalibrated_prior"
    is_static_oracle = mode_key == "oracle_pde_theta"
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    oracle_np = np.asarray(OFFLINE_PDE_THETA_REF, dtype=np.float64)
    cov0_np = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    calibrator = None
    cal_name = mode_key
    norm_id = mode_key
    if not (is_static_prior or is_static_oracle):
        norm_id = normalize_method_id(mode_key)
        kw: Dict[str, Any] = {}
        if norm_id == "M4":
            kw["window_hours"] = 96
        else:
            kw["window_hours"] = 48
        if norm_id == "M0":
            kw["max_iter"] = int(m0_max_iter)
        elif norm_id not in ("M6", "M6_huber", "M6_iukf"):
            kw["max_iter"] = 12
        calibrator = build_calibrator(
            norm_id, model, normalizer, device, pvt_table=pvt_table, **kw
        )
        cal_name = calibrator.name
        calibrator.reset(prior_np, cov0_np)

    theta_curr = oracle_np.copy() if is_static_oracle else prior_np.copy()
    theta_std_curr = (
        np.zeros(3, dtype=np.float64)
        if (is_static_prior or is_static_oracle)
        else np.sqrt(np.diag(cov0_np))
    )
    did_cold_start = False

    recal_origins = set(range(12 + int(recal_stride_h), n_rows - 1, int(recal_stride_h)))
    eval_168_origins = set(_eval_origins_list(n_rows=n_rows, stride_h=12))

    calibration_events: List[Dict[str, Any]] = []
    hourly_records: List[Dict[str, Any]] = []
    rolling_168_records: List[Dict[str, Any]] = []

    live_1h_pred = np.full((n_rows, 2), np.nan, dtype=np.float64)
    live_1h_lp_t = np.full((n_rows,), np.nan, dtype=np.float64)
    live_1h_innov_cm = np.full((n_rows,), np.nan, dtype=np.float64)
    live_1h_innov_df = np.full((n_rows,), np.nan, dtype=np.float64)
    theta_hourly = np.full((n_rows, 3), np.nan, dtype=np.float64)
    theta_std_hourly = np.full((n_rows, 3), np.nan, dtype=np.float64)
    infer_168_lat_ms: List[float] = []
    infer_24_lat_ms: List[float] = []

    t_sim0 = time.perf_counter()
    for t_now in range(12, n_rows - 1):
        # 1. Causal Recalibration using strictly observations <= t_now
        if (calibrator is not None) and (t_now in recal_origins):
            w_cfg = int(getattr(calibrator, "window_hours", 48))
            t_anc = max(12, t_now - w_cfg)
            w_eff = t_now - t_anc
            win_anc = slice_causal_window(
                x_full, u_full, p_full, t_anc, w_eff, boundary_mode="nomination_exact"
            )
            a_tau_win = compute_lookback_excitation(p_full, t_anc - 12, t_now)
            is_cold = not did_cold_start
            step_res = calibrator.update(
                torch.from_numpy(win_anc["X_hist"]),
                torch.from_numpy(win_anc["P_0_ends"]),
                torch.from_numpy(win_anc["U_fut"]),
                torch.from_numpy(win_anc["P_true"]),
                float(a_tau_win),
                is_cold_start=bool(is_cold),
            )
            did_cold_start = True
            theta_curr = np.asarray(step_res.theta_hat, dtype=np.float64).reshape(3)
            cov_mat = np.asarray(step_res.theta_cov, dtype=np.float64).reshape(3, 3)
            theta_std_curr = np.sqrt(np.maximum(np.diag(cov_mat), 0.0))
            calibration_events.append(
                {
                    "t_now_h": int(t_now),
                    "t_anc_h": int(t_anc),
                    "w_eff_h": int(w_eff),
                    "is_cold_start": bool(is_cold),
                    "alpha_eps_hat": float(theta_curr[0]),
                    "k_c_hat": float(theta_curr[1]),
                    "eps_drift_hat": float(theta_curr[2]),
                    "alpha_eps_std": float(theta_std_curr[0]),
                    "k_c_std": float(theta_std_curr[1]),
                    "eps_drift_std": float(theta_std_curr[2]),
                    "wall_ms": float(step_res.wall_ms),
                    "n_iter": int(step_res.n_iter),
                    "n_forward_passes": int(step_res.n_forward_passes),
                    "converged": bool(step_res.converged),
                    "clipped_at_bounds": bool(step_res.clipped_at_bounds),
                    "cost_init": float(step_res.cost_init),
                    "cost_final": float(step_res.cost_final),
                }
            )

        theta_hourly[t_now] = theta_curr
        theta_std_hourly[t_now] = theta_std_curr

        # 2. Live Forecast from t_now (using strictly theta_curr before t_now+1 arrives)
        rem_h = (n_rows - 1) - t_now
        is_full_origin = (t_now in eval_168_origins) or (t_now in recal_origins)
        h_run = min(168, rem_h) if is_full_origin else min(24, rem_h)
        win_now = slice_causal_window(
            x_full, u_full, p_full, t_now, h_run, boundary_mode=boundary_mode
        )
        preds, inf_ms = _surrogate_predict(
            model,
            normalizer,
            device,
            win_now["X_hist"],
            win_now["P_0_ends"],
            win_now["U_fut"],
            theta_curr,
            full_outputs=is_full_origin,
        )
        if h_run == 168:
            infer_168_lat_ms.append(inf_ms)
        elif h_run == 24:
            infer_24_lat_ms.append(inf_ms)

        p_pred = preds["P_ends_fut"]
        p_true = win_now["P_true"].astype(np.float64)
        lp_pred_t = (
            preds["linepack_kg"].ravel() / 1000.0 if "linepack_kg" in preds else None
        )

        # Record strictly causal 1-step-ahead virtual sensor & innovation
        live_1h_pred[t_now + 1] = p_pred[0]
        if lp_pred_t is not None:
            live_1h_lp_t[t_now + 1] = float(lp_pred_t[0])
        p_obs_next = p_true[0]
        live_1h_innov_cm[t_now + 1] = 0.5 * (p_obs_next[0] + p_obs_next[1]) - 0.5 * (
            p_pred[0, 0] + p_pred[0, 1]
        )
        live_1h_innov_df[t_now + 1] = (p_obs_next[0] - p_obs_next[1]) - (
            p_pred[0, 0] - p_pred[0, 1]
        )

        hourly_records.append(
            {
                "t0_h": int(t_now),
                "P_pred": p_pred,
                "P_true": p_true,
                "lp_pred_t": lp_pred_t,
            }
        )
        if is_full_origin:
            w_rmse = float(np.sqrt(np.mean((p_pred - p_true) ** 2)))
            rolling_168_records.append(
                {
                    "t0_h": int(t_now),
                    "horizon_h": int(h_run),
                    "rmse_bar": w_rmse,
                    "theta_hat": theta_curr.copy(),
                    "P_pred": p_pred,
                    "P_true": p_true,
                    "lp_pred_t": lp_pred_t,
                }
            )

    total_sim_s = time.perf_counter() - t_sim0

    # 3. Aggregate accuracy, convergence, latency, regime, and horizon metrics
    rolling_summary = _aggregate_rolling_168h_metrics(
        rolling_168_records, pde_linepack_t=pde_linepack_t
    )
    horizon_summary = _aggregate_horizon_metrics(
        hourly_records, DEFAULT_HORIZONS_H, settled_min_t0=60
    )
    regime_summary = _aggregate_regime_metrics(hourly_records, regimes, settled_min_t0=60)

    # Live 1h trajectory metrics across settled deployment (t >= 61) and all (t >= 13)
    m_1h_all = _compute_endpoint_metrics(live_1h_pred[13:], p_full[13:].astype(np.float64))
    m_1h_set = _compute_endpoint_metrics(live_1h_pred[61:], p_full[61:].astype(np.float64))

    # Parameter convergence vs offline PDE truth
    cal_set = [e for e in calibration_events if int(e["t_now_h"]) >= 60]
    if cal_set:
        th_set = np.array(
            [[e["alpha_eps_hat"], e["k_c_hat"], e["eps_drift_hat"]] for e in cal_set],
            dtype=np.float64,
        )
        th_mean = np.mean(th_set, axis=0)
        th_mae = np.mean(np.abs(th_set - oracle_np[None, :]), axis=0)
        th_smooth = (
            np.mean(np.abs(np.diff(th_set, axis=0)), axis=0)
            if th_set.shape[0] >= 2
            else np.zeros(3, dtype=np.float64)
        )
    else:
        th_mean = theta_curr.copy()
        th_mae = np.abs(theta_curr - oracle_np)
        th_smooth = np.zeros(3, dtype=np.float64)

    # Settling time calculations on 12h grid
    t_settle_050: Optional[int] = None
    t_settle_030: Optional[int] = None
    t_settle_drift: Optional[int] = None
    for r in sorted(rolling_168_records, key=lambda x: int(x["t0_h"])):
        if int(r["horizon_h"]) == 168:
            if t_settle_050 is None and r["rmse_bar"] < 0.50:
                t_settle_050 = int(r["t0_h"])
            if t_settle_030 is None and r["rmse_bar"] < 0.30:
                t_settle_030 = int(r["t0_h"])
    for e in calibration_events:
        if t_settle_drift is None and abs(e["eps_drift_hat"] - oracle_np[2]) < 0.25:
            t_settle_drift = int(e["t_now_h"])

    cold_ms = [e["wall_ms"] for e in calibration_events if e["is_cold_start"]]
    warm_ms = [e["wall_ms"] for e in calibration_events if not e["is_cold_start"]]
    conv_pct = (
        100.0 * sum(1 for e in calibration_events if e["converged"]) / len(calibration_events)
        if calibration_events
        else 100.0
    )
    warm_p50 = float(np.median(warm_ms)) if warm_ms else 0.0
    warm_p95 = float(np.percentile(warm_ms, 95.0)) if warm_ms else 0.0
    inf168_p50 = float(np.median(infer_168_lat_ms)) if infer_168_lat_ms else 0.0
    inf168_p95 = float(np.percentile(infer_168_lat_ms, 95.0)) if infer_168_lat_ms else 0.0
    cycle_p50 = warm_p50 + inf168_p50
    rt_margin = (3_600_000.0 / cycle_p50) if cycle_p50 > 1.0e-6 else None

    summary = {
        "method_id": norm_id,
        "calibrator_name": cal_name,
        "recal_stride_h": int(recal_stride_h),
        "boundary_mode": boundary_mode,
        "quad_mode": scada_data["quad_mode"],
        "n_cal_updates": int(len(calibration_events)),
        "total_sim_wall_s": float(total_sim_s),
        "rolling_168h": rolling_summary,
        "horizons": horizon_summary,
        "regimes_settled": regime_summary,
        "live_1h": {"all": m_1h_all, "settled": m_1h_set},
        "parameters": {
            "pde_reference": {k: float(v) for k, v in zip(THETA_LABELS, oracle_np)},
            "settled_mean": {k: float(v) for k, v in zip(THETA_LABELS, th_mean)},
            "final": {k: float(v) for k, v in zip(THETA_LABELS, theta_curr)},
            "settled_mae_vs_pde": {k: float(v) for k, v in zip(THETA_LABELS, th_mae)},
            "settled_smoothness": {k: float(v) for k, v in zip(THETA_LABELS, th_smooth)},
            "t_settle_rmse_lt_0_50_h": t_settle_050,
            "t_settle_rmse_lt_0_30_h": t_settle_030,
            "t_settle_drift_lt_0_25_h": t_settle_drift,
        },
        "latency": {
            "cold_cal_ms": float(cold_ms[0]) if cold_ms else 0.0,
            "warm_cal_p50_ms": warm_p50,
            "warm_cal_p95_ms": warm_p95,
            "infer_168h_p50_ms": inf168_p50,
            "infer_168h_p95_ms": inf168_p95,
            "infer_24h_p50_ms": float(np.median(infer_24_lat_ms)) if infer_24_lat_ms else 0.0,
            "cycle_168h_p50_ms": cycle_p50,
            "realtime_margin_1h_x": rt_margin,
            "convergence_pct": float(conv_pct),
        },
    }
    if verbose:
        s_all = rolling_summary.get("all", {}).get("overall", {}).get("rmse")
        s_cal = rolling_summary.get("cal", {}).get("overall", {}).get("rmse")
        s_set = rolling_summary.get("settled", {}).get("overall", {}).get("rmse")
        print(
            f"[{norm_id:<18s}] 168h RMSE all={s_all:.4f} | cal={s_cal:.4f} | settled={s_set:.4f} bar | "
            f"theta_final=({theta_curr[0]:.4f}, {theta_curr[1]:.4f}, {theta_curr[2]:.4f}) | "
            f"warm_cal={warm_p50:.1f}ms | conv={conv_pct:.1f}%",
            flush=True,
        )

    return {
        "summary": summary,
        "calibration_events": calibration_events,
        "rolling_168_timeline": [
            {
                "t0_h": int(r["t0_h"]),
                "horizon_h": int(r["horizon_h"]),
                "rmse_bar": float(r["rmse_bar"]),
                "alpha_eps_hat": float(r["theta_hat"][0]),
                "k_c_hat": float(r["theta_hat"][1]),
                "eps_drift_hat": float(r["theta_hat"][2]),
                "P_pred": r["P_pred"],
                "P_true": r["P_true"],
                "lp_pred_t": r["lp_pred_t"],
            }
            for r in rolling_168_records
        ],
        "hourly_arrays": {
            "live_1h_pred": live_1h_pred,
            "live_1h_lp_t": live_1h_lp_t,
            "live_1h_innov_cm": live_1h_innov_cm,
            "live_1h_innov_df": live_1h_innov_df,
            "theta_hourly": theta_hourly,
            "theta_std_hourly": theta_std_hourly,
        },
    }


def _solve_rolling_168h_pde_window(
    scada_raw: Mapping[str, Any],
    base_case: Any,
    t0: int,
    horizon: int = 168,
    *,
    eps_drift: float,
    drift_policy: str,
    kc_multiplier: float,
    roughness_multiplier: float,
) -> Tuple[np.ndarray, float]:
    """Run causal re-anchored 168h PDE forecast starting from SCADA P(t0)."""
    q_in = np.asarray(scada_raw["Q_in"][t0 : t0 + horizon + 1], dtype=np.float64).copy()
    q_out = np.asarray(scada_raw["Q_out"][t0 : t0 + horizon + 1], dtype=np.float64).copy()
    t_in = np.asarray(scada_raw["T_in_K"][t0 : t0 + horizon + 1], dtype=np.float64).copy()
    t_out = np.asarray(scada_raw["T_out_K"][t0 : t0 + horizon + 1], dtype=np.float64).copy()

    if drift_policy == "inlet":
        q_in = q_in - float(eps_drift)
    elif drift_policy == "split":
        q_in = q_in - 0.5 * float(eps_drift)
        q_out = q_out + 0.5 * float(eps_drift)

    p0_pa = float(scada_raw["P_in_Pa"][t0])
    pN_pa = float(scada_raw["P_out_Pa"][t0])
    frac = (base_case.P_init - base_case.P_init[-1]) / max(
        float(base_case.P_init[0] - base_case.P_init[-1]), 1.0
    )
    p_init = np.ascontiguousarray(pN_pa + frac * (p0_pa - pN_pa), dtype=np.float64)
    m_init = np.ascontiguousarray(
        np.full(base_case.n_nodes - 1, 0.5 * (q_in[0] + q_out[0]), dtype=np.float64)
    )
    sched_t = np.arange(horizon + 1, dtype=np.float64) * 3600.0
    t_end = float(horizon * 3600.0)
    win_case = replace(
        base_case,
        name=f"pde_win_{t0}",
        t_end=t_end,
        dt_out=3600.0,
        P_init=p_init,
        m_init=m_init,
        schedule_t=sched_t,
        P_in_sched=np.full_like(sched_t, p0_pa),
        m_in_sched=np.ascontiguousarray(q_in, dtype=np.float64),
        m_out_sched=np.ascontiguousarray(q_out, dtype=np.float64),
        T_in_sched=np.ascontiguousarray(t_in, dtype=np.float64),
        T_out_sched=np.ascontiguousarray(t_out, dtype=np.float64),
        kc_multiplier=float(kc_multiplier),
        roughness_multiplier=float(roughness_multiplier),
    )
    res = solve_numba_rk4(win_case, dt=14.0)
    p_bar_ends = np.column_stack([res["P"][1:, 0], res["P"][1:, -1]]) / 1.0e5
    return p_bar_ends, float(res["solve_wall_s"] * 1000.0)


def run_pde_and_causal_baselines(
    scada_data: Mapping[str, Any],
    *,
    origins_168h: Optional[Sequence[int]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Benchmark 1-D FVM PDE solver (`solve_numba_rk4`) & causal statistical baselines."""
    scada_raw = scada_data["raw"]
    x_full = scada_data["X_full"]
    p_full = scada_data["P_full"]
    n_rows = int(scada_data["n_rows"])
    origins = list(origins_168h) if origins_168h is not None else _eval_origins_list(n_rows=n_rows, stride_h=12)

    alpha_ref, kc_ref, eps_ref = OFFLINE_PDE_THETA_REF
    case_uncal = build_scada_case(
        scada_raw,
        name="PDE_Uncalibrated_371h",
        eps_drift=0.0,
        drift_policy="none",
        kc_multiplier=1.0,
        roughness_multiplier=1.0,
        dynamic_temp=True,
        legacy_1h_lag=False,
    )
    case_cal = build_scada_case(
        scada_raw,
        name="PDE_Calibrated_Inlet_371h",
        eps_drift=eps_ref,
        drift_policy="inlet",
        kc_multiplier=kc_ref,
        roughness_multiplier=alpha_ref,
        dynamic_temp=True,
        legacy_1h_lag=False,
        p_in_init_barg=float(scada_raw["P_in_barg"][0]),
        p_out_init_barg=float(scada_raw["P_out_barg"][0]),
    )

    # Warm up Numba JIT once before timing
    _ = solve_numba_rk4(case_cal, dt=14.0)

    res_uncal_371 = solve_numba_rk4(case_uncal, dt=14.0)
    res_cal_371 = solve_numba_rk4(case_cal, dt=14.0)

    p_pde_cal_371_bar = np.column_stack(
        [res_cal_371["P"][:n_rows, 0], res_cal_371["P"][:n_rows, -1]]
    ) / 1.0e5
    p_pde_uncal_371_bar = np.column_stack(
        [res_uncal_371["P"][:n_rows, 0], res_uncal_371["P"][:n_rows, -1]]
    ) / 1.0e5
    pde_linepack_t = float(case_cal.kc_multiplier) * compute_linepack_tonnes(
        res_cal_371["P"][:n_rows],
        case_cal.T_in_sched[:n_rows],
        case_cal.T_out_sched[:n_rows],
        case_cal,
    )

    # Rolling 168h PDE forecasts (re-anchored at SCADA P(t0)) + continuous warm-state 168h slices
    pde_cal_recs: List[Dict[str, Any]] = []
    pde_cont_recs: List[Dict[str, Any]] = []
    pde_uncal_recs: List[Dict[str, Any]] = []
    pde_lat_ms: List[float] = []
    for t0 in origins:
        p_true = p_full[t0 + 1 : t0 + 169].astype(np.float64)
        p_cal_w, w_ms = _solve_rolling_168h_pde_window(
            scada_raw,
            case_cal,
            t0,
            168,
            eps_drift=eps_ref,
            drift_policy="inlet",
            kc_multiplier=kc_ref,
            roughness_multiplier=alpha_ref,
        )
        p_unc_w, _ = _solve_rolling_168h_pde_window(
            scada_raw,
            case_uncal,
            t0,
            168,
            eps_drift=0.0,
            drift_policy="none",
            kc_multiplier=1.0,
            roughness_multiplier=1.0,
        )
        pde_lat_ms.append(w_ms)
        pde_cal_recs.append({"t0_h": int(t0), "horizon_h": 168, "P_pred": p_cal_w, "P_true": p_true})
        pde_cont_recs.append(
            {
                "t0_h": int(t0),
                "horizon_h": 168,
                "P_pred": p_pde_cal_371_bar[t0 + 1 : t0 + 169],
                "P_true": p_true,
            }
        )
        pde_uncal_recs.append({"t0_h": int(t0), "horizon_h": 168, "P_pred": p_unc_w, "P_true": p_true})

    # Causal baselines across all hourly origins (t0 = 12..369) and 168h origins
    pers_all_recs: List[Dict[str, Any]] = []
    damp_all_recs: List[Dict[str, Any]] = []
    pers_168_recs: List[Dict[str, Any]] = []
    damp_168_recs: List[Dict[str, Any]] = []
    taus = np.arange(1, 169, dtype=np.float64)[:, None]
    tau_damp = 6.0

    for t0 in range(12, n_rows - 1):
        rem_h = (n_rows - 1) - t0
        is_168 = t0 in origins
        h_run = 168 if is_168 else min(24, rem_h)
        p0 = p_full[t0].astype(np.float64)
        p_true = p_full[t0 + 1 : t0 + 1 + h_run].astype(np.float64)
        p_pers = np.repeat(p0[None, :], h_run, axis=0)

        # Damped linear extrapolation from trailing 3h window [t0-2, t0-1, t0]
        slope_in = 0.5 * (float(x_full[t0, 0]) - float(x_full[t0 - 2, 0]))
        slope_out = 0.5 * (float(x_full[t0, 3]) - float(x_full[t0 - 2, 3]))
        slopes = np.array([[slope_in, slope_out]], dtype=np.float64)
        damp_factor = tau_damp * (1.0 - np.exp(-taus[:h_run] / tau_damp))
        p_damp = np.clip(p0[None, :] + damp_factor * slopes, 10.0, 100.0)

        pers_all_recs.append({"t0_h": int(t0), "P_pred": p_pers, "P_true": p_true})
        damp_all_recs.append({"t0_h": int(t0), "P_pred": p_damp, "P_true": p_true})
        if is_168:
            pers_168_recs.append({"t0_h": int(t0), "horizon_h": 168, "P_pred": p_pers, "P_true": p_true})
            damp_168_recs.append({"t0_h": int(t0), "horizon_h": 168, "P_pred": p_damp, "P_true": p_true})

    out = {
        "pde_linepack_t": pde_linepack_t,
        "pde_calibrated_371h_bar": p_pde_cal_371_bar,
        "pde_uncalibrated_371h_bar": p_pde_uncal_371_bar,
        "pde_calibrated_371h_metrics": _compute_endpoint_metrics(
            p_pde_cal_371_bar, p_full.astype(np.float64)
        ),
        "pde_uncalibrated_371h_metrics": _compute_endpoint_metrics(
            p_pde_uncal_371_bar, p_full.astype(np.float64)
        ),
        "pde_calibrated_rolling_168h": _aggregate_rolling_168h_metrics(pde_cal_recs),
        "pde_calibrated_continuous_168h": _aggregate_rolling_168h_metrics(pde_cont_recs),
        "pde_uncalibrated_rolling_168h": _aggregate_rolling_168h_metrics(pde_uncal_recs),
        "pde_solve_168h_p50_ms": float(np.median(pde_lat_ms)),
        "pde_solve_371h_ms": float(res_cal_371["solve_wall_s"] * 1000.0),
        "persistence_rolling_168h": _aggregate_rolling_168h_metrics(pers_168_recs),
        "persistence_horizons": _aggregate_horizon_metrics(pers_all_recs, DEFAULT_HORIZONS_H),
        "damped_linear_rolling_168h": _aggregate_rolling_168h_metrics(damp_168_recs),
        "damped_linear_horizons": _aggregate_horizon_metrics(damp_all_recs, DEFAULT_HORIZONS_H),
    }
    if verbose:
        p371 = out["pde_calibrated_371h_metrics"]["overall"]["rmse"]
        p168 = out["pde_calibrated_rolling_168h"]["settled"]["overall"]["rmse"]
        u168 = out["pde_uncalibrated_rolling_168h"]["settled"]["overall"]["rmse"]
        pers = out["persistence_rolling_168h"]["settled"]["overall"]["rmse"]
        print(
            f"[PDE & Baselines] PDE_Cal 371h={p371:.4f} | PDE_Cal 168h(set)={p168:.4f} | "
            f"PDE_Uncal 168h={u168:.4f} | Persist 168h={pers:.4f} bar | "
            f"PDE 168h solve={out['pde_solve_168h_p50_ms']:.1f} ms",
            flush=True,
        )
    return out


def _inject_fault_on_scada_arrays(
    scada_data: Mapping[str, Any],
    fault_type: str,
    t_fault_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return causally corrupted `(X_full, U_full, P_full)` starting strictly at `t >= t_fault_h`."""
    raw = scada_data["raw"]
    p_in = (raw["P_in_barg"] + 1.01325).copy()
    p_out = (raw["P_out_barg"] + 1.01325).copy()
    q_in = raw["Q_in"].copy()
    q_out = raw["Q_out"].copy()
    t_in = raw["T_in_K"].copy()
    t_out = raw["T_out_K"].copy()

    tf = int(t_fault_h)
    if fault_type == "healthy_real_scada":
        pass
    elif fault_type == "step_meter_bias":
        q_in[tf:] = q_in[tf:] + 2.5
    elif fault_type == "stuck_pressure":
        p_out[tf:] = p_out[tf - 1]
    elif fault_type == "stuck_temperature":
        t_in[tf:] = t_in[tf - 1]
    else:
        raise ValueError(f"Unknown fault_type={fault_type!r}")

    if scada_data["quad_mode"] == "trapezoidal":
        qi = _causal_trapezoidal_quad(q_in)
        qo = _causal_trapezoidal_quad(q_out)
        ti = _causal_trapezoidal_quad(t_in)
        to = _causal_trapezoidal_quad(t_out)
    else:
        qi, qo, ti, to = q_in, q_out, t_in, t_out

    x_full = np.column_stack([p_in, qi, ti, p_out, qo, to]).astype(np.float32)
    u_full = np.column_stack([qi, ti, qo, to]).astype(np.float32)
    p_full = np.column_stack([p_in, p_out]).astype(np.float32)
    return x_full, u_full, p_full


def run_real_scada_fdi_audit(
    model: torch.nn.Module,
    normalizer: PipelineNormalizer,
    pvt_table: TorchPVTTable,
    device: torch.device,
    scada_data: Mapping[str, Any],
    *,
    calibrator_method: str = "M6_iukf",
    t_fault_h: int = 168,
    recal_stride_h: int = 12,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Audit Dual-Timescale AR(1)-CUSUM + 24h EWMA FDI on healthy & fault-injected 371h SCADA."""
    n_rows = int(scada_data["n_rows"])
    oracle_np = np.asarray(OFFLINE_PDE_THETA_REF, dtype=np.float64)
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov0_np = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    # First run healthy baseline trajectory once to extract settled pre-fault residuals [60..t_fault_h)
    healthy_sim = simulate_online_deployment(
        model,
        normalizer,
        pvt_table,
        device,
        scada_data,
        method_id=calibrator_method,
        recal_stride_h=recal_stride_h,
        verbose=False,
    )
    ha = healthy_sim["hourly_arrays"]
    r_cm_burn = ha["live_1h_innov_cm"][61:t_fault_h]
    r_df_burn = ha["live_1h_innov_df"][61:t_fault_h]

    def _make_v23_detector() -> TwoLayerCUSUM:
        return TwoLayerCUSUM(
            sigma_cm=0.0268,
            sigma_diff=0.0465,
            rho_cm=0.490,
            rho_diff=0.136,
            k_slack=0.75,
            h_cm=6.75,
            h_diff=6.75,
            ar1_prewhiten=True,
            enable_ewma=True,
            ewma_lambda=0.08,
            ewma_thresh_cm=0.085,
            ewma_thresh_diff=0.100,
        )

    _burn_probe = TwoLayerCUSUM(
        k_slack=0.75,
        h_cm=100.0,
        h_diff=100.0,
        ar1_prewhiten=True,
        enable_ewma=True,
        ewma_lambda=0.08,
        ewma_quantile=1.0,
        ewma_floor_cm=0.085,
        ewma_floor_diff=0.100,
    )
    _burn_probe.calibrate(r_cm_burn, r_df_burn, sigma_floor=0.025)
    _burn_mon = _burn_probe.monitor_sequence(r_cm_burn, r_df_burn)
    _burn_h_cm = max(6.75, 1.25 * float(_burn_mon["max_S_cm"]))
    _burn_h_diff = max(6.75, 1.25 * float(_burn_mon["max_S_diff"]))
    _burn_ewma_cm = max(0.085, 1.25 * float(_burn_mon["max_ewma_cm"]))
    _burn_ewma_diff = max(0.100, 1.25 * float(_burn_mon["max_ewma_diff"]))

    def _make_burnin_detector() -> TwoLayerCUSUM:
        det = TwoLayerCUSUM(
            k_slack=0.75,
            h_cm=_burn_h_cm,
            h_diff=_burn_h_diff,
            ar1_prewhiten=True,
            enable_ewma=True,
            ewma_lambda=0.08,
            ewma_quantile=0.999,
            ewma_thresh_cm=_burn_ewma_cm,
            ewma_thresh_diff=_burn_ewma_diff,
        )
        det.calibrate(r_cm_burn, r_df_burn, sigma_floor=0.025)
        return det

    burn_ref = _make_burnin_detector()
    burnin_params = {
        "mu_cm": float(burn_ref.mu_cm),
        "sigma_cm": float(burn_ref.sigma_cm),
        "rho_cm": float(burn_ref.rho_cm),
        "mu_diff": float(burn_ref.mu_diff),
        "sigma_diff": float(burn_ref.sigma_diff),
        "rho_diff": float(burn_ref.rho_diff),
        "h_cm": float(burn_ref.h_cm),
        "h_diff": float(burn_ref.h_diff),
        "ewma_thresh_cm": float(burn_ref.ewma_thresh_cm),
        "ewma_thresh_diff": float(burn_ref.ewma_thresh_diff),
    }

    fault_scenarios = (
        "healthy_real_scada",
        "step_meter_bias",
        "stuck_pressure",
        "stuck_temperature",
    )
    scenario_results: Dict[str, Any] = {}
    recal_origins = set(range(12 + int(recal_stride_h), n_rows - 1, int(recal_stride_h)))

    for f_name in fault_scenarios:
        x_f, u_f, p_f = _inject_fault_on_scada_arrays(scada_data, f_name, t_fault_h)
        sc_f = {
            **scada_data,
            "X_full": x_f,
            "U_full": u_f,
            "P_full": p_f,
        }
        # Unfrozen online run (shows parameter corruption when FDI is disabled)
        sim_unfrozen = simulate_online_deployment(
            model,
            normalizer,
            pvt_table,
            device,
            sc_f,
            method_id=calibrator_method,
            recal_stride_h=recal_stride_h,
            verbose=False,
        )
        # Replay detector + FDI freeze-on-alarm from settled origin t_start=60h
        # (using the exact online loop with detector gating recalibration after alarm)
        det_configs = {}
        for det_label, det_factory in (
            ("v2_3_val_calibrated", _make_v23_detector),
            ("real_scada_burnin_calibrated", _make_burnin_detector),
        ):
            det = det_factory()
            cal = build_calibrator(
                calibrator_method, model, normalizer, device, pvt_table=pvt_table, window_hours=48
            )
            cal.reset(prior_np, cov0_np)
            theta_curr = prior_np.copy()
            did_cold = False
            frozen = False
            freeze_t_h: Optional[int] = None
            theta_series = np.full((n_rows, 3), np.nan, dtype=np.float64)
            s_cm_hist: List[float] = []
            s_df_hist: List[float] = []
            ewma_cm_hist: List[float] = []
            ewma_df_hist: List[float] = []
            t_hist: List[int] = []
            post_fault_sq_errs: List[float] = []

            for t_now in range(12, n_rows - 1):
                if (t_now in recal_origins) and (not frozen):
                    t_anc = max(12, t_now - 48)
                    w_eff = t_now - t_anc
                    win_a = slice_causal_window(x_f, u_f, p_f, t_anc, w_eff)
                    a_tau = compute_lookback_excitation(p_f, t_anc - 12, t_now)
                    res = cal.update(
                        torch.from_numpy(win_a["X_hist"]),
                        torch.from_numpy(win_a["P_0_ends"]),
                        torch.from_numpy(win_a["U_fut"]),
                        torch.from_numpy(win_a["P_true"]),
                        a_tau,
                        is_cold_start=(not did_cold),
                    )
                    did_cold = True
                    theta_curr = np.asarray(res.theta_hat, dtype=np.float64).reshape(3)

                theta_series[t_now] = theta_curr
                win_1h = slice_causal_window(x_f, u_f, p_f, t_now, 1)
                pred_1h, _ = _surrogate_predict(
                    model, normalizer, device, win_1h["X_hist"], win_1h["P_0_ends"], win_1h["U_fut"], theta_curr
                )
                p_pred1 = pred_1h["P_ends_fut"][0]
                p_obs1 = win_1h["P_true"][0].astype(np.float64)
                r_cm = 0.5 * (p_obs1[0] + p_obs1[1]) - 0.5 * (p_pred1[0] + p_pred1[1])
                r_df = (p_obs1[0] - p_obs1[1]) - (p_pred1[0] - p_pred1[1])

                # Monitor strictly after cold-start settling (t_now >= 60h)
                if t_now >= 60:
                    st = det.update(r_cm, r_df)
                    t_hist.append(int(t_now + 1))
                    s_cm_hist.append(float(max(st["S_cm_pos"], st["S_cm_neg"])))
                    s_df_hist.append(float(max(st["S_diff_pos"], st["S_diff_neg"])))
                    ewma_cm_hist.append(float(abs(st["ewma_cm"])))
                    ewma_df_hist.append(float(abs(st["ewma_diff"])))
                    if st["freeze_mhe"] and not frozen:
                        frozen = True
                        freeze_t_h = int(t_now + 1)

                if t_now >= t_fault_h:
                    post_fault_sq_errs.append(float(np.mean((p_pred1 - p_obs1) ** 2)))

            # Compare parameter corruption vs PDE reference after t_fault_h
            th_unfrozen = sim_unfrozen["hourly_arrays"]["theta_hourly"][t_fault_h : n_rows - 1]
            th_frozen = theta_series[t_fault_h : n_rows - 1]
            err_unfrozen = float(
                np.max(np.linalg.norm(th_unfrozen - oracle_np[None, :], axis=1))
            )
            err_frozen = float(
                np.max(np.linalg.norm(th_frozen - oracle_np[None, :], axis=1))
            )
            det_configs[det_label] = {
                "alarm_triggered": bool(frozen),
                "alarm_t_h": freeze_t_h,
                "detection_delay_h": (
                    int(freeze_t_h - t_fault_h) if freeze_t_h is not None else None
                ),
                "max_S_cm": float(max(s_cm_hist)) if s_cm_hist else 0.0,
                "max_S_diff": float(max(s_df_hist)) if s_df_hist else 0.0,
                "max_ewma_cm_bar": float(max(ewma_cm_hist)) if ewma_cm_hist else 0.0,
                "max_ewma_diff_bar": float(max(ewma_df_hist)) if ewma_df_hist else 0.0,
                "max_theta_err_unfrozen": err_unfrozen,
                "max_theta_err_frozen": err_frozen,
                "corruption_reduction_x": (err_unfrozen / max(err_frozen, 1.0e-6)),
                "post_fault_1h_rmse_frozen_bar": float(np.sqrt(np.mean(post_fault_sq_errs))),
                "t_trace": t_hist,
                "S_cm_trace": s_cm_hist,
                "S_diff_trace": s_df_hist,
                "ewma_cm_trace": ewma_cm_hist,
                "ewma_diff_trace": ewma_df_hist,
                "theta_frozen_trace": th_frozen.tolist(),
                "theta_unfrozen_trace": th_unfrozen.tolist(),
            }

        scenario_results[f_name] = {
            "t_fault_h": int(t_fault_h),
            "detectors": det_configs,
            "unfrozen_final_theta": {
                k: float(v)
                for k, v in zip(
                    THETA_LABELS,
                    sim_unfrozen["hourly_arrays"]["theta_hourly"][n_rows - 2],
                )
            },
        }
        if verbose:
            b_det = det_configs["real_scada_burnin_calibrated"]
            v_det = det_configs["v2_3_val_calibrated"]
            print(
                f"[FDI {f_name:<19s}] burnin_alarm={b_det['alarm_t_h']} (delay={b_det['detection_delay_h']}h) | "
                f"v23_alarm={v_det['alarm_t_h']} | theta_err unfrozen={b_det['max_theta_err_unfrozen']:.3f} -> "
                f"frozen={b_det['max_theta_err_frozen']:.3f}",
                flush=True,
            )

    return {
        "calibrator_method": calibrator_method,
        "t_fault_h": int(t_fault_h),
        "burnin_window_h": [61, int(t_fault_h)],
        "burnin_params": burnin_params,
        "scenarios": scenario_results,
    }


def run_cold_boot_padded_probe(
    model: torch.nn.Module,
    normalizer: PipelineNormalizer,
    device: torch.device,
    scada_data: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate zero-history cold-boot behavior at `t0 = 0..11 h` with `X_full[0]` left-padding."""
    x_full = scada_data["X_full"]
    u_full = scada_data["U_full"]
    p_full = scada_data["P_full"]
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    oracle_np = np.asarray(OFFLINE_PDE_THETA_REF, dtype=np.float64)

    rows = []
    for t0 in range(0, 12):
        win = slice_causal_window(x_full, u_full, p_full, t0, 168, allow_cold_pad=True)
        p_prior, _ = _surrogate_predict(
            model, normalizer, device, win["X_hist"], win["P_0_ends"], win["U_fut"], prior_np
        )
        p_orac, _ = _surrogate_predict(
            model, normalizer, device, win["X_hist"], win["P_0_ends"], win["U_fut"], oracle_np
        )
        p_t = win["P_true"].astype(np.float64)
        rows.append(
            {
                "t0_h": int(t0),
                "prior_168h_rmse_bar": float(np.sqrt(np.mean((p_prior["P_ends_fut"] - p_t) ** 2))),
                "oracle_168h_rmse_bar": float(np.sqrt(np.mean((p_orac["P_ends_fut"] - p_t) ** 2))),
                "prior_1h_rmse_bar": float(np.sqrt(np.mean((p_prior["P_ends_fut"][0] - p_t[0]) ** 2))),
                "oracle_1h_rmse_bar": float(np.sqrt(np.mean((p_orac["P_ends_fut"][0] - p_t[0]) ** 2))),
            }
        )
    return {
        "rows": rows,
        "mean_prior_168h_rmse_bar": float(np.mean([r["prior_168h_rmse_bar"] for r in rows])),
        "mean_oracle_168h_rmse_bar": float(np.mean([r["oracle_168h_rmse_bar"] for r in rows])),
        "mean_oracle_1h_rmse_bar": float(np.mean([r["oracle_1h_rmse_bar"] for r in rows])),
    }


def _save_leaderboard_csv(rows: Sequence[Mapping[str, Any]], csv_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _save_timeline_csv(sim_res: Mapping[str, Any], scada_data: Mapping[str, Any], csv_path: Path) -> None:
    ha = sim_res["hourly_arrays"]
    p_full = scada_data["P_full"]
    regimes = scada_data["regimes"]
    cal_map = {int(e["t_now_h"]): e for e in sim_res["calibration_events"]}
    r168_map = {int(r["t0_h"]): r for r in sim_res["rolling_168_timeline"]}

    fieldnames = [
        "t_h",
        "regime",
        "P_in_true_bar",
        "P_out_true_bar",
        "P_in_1h_pred_bar",
        "P_out_1h_pred_bar",
        "innov_cm_1h_bar",
        "innov_df_1h_bar",
        "alpha_eps_hat",
        "k_c_hat",
        "eps_drift_hat",
        "is_recal_step",
        "cal_wall_ms",
        "rolling_168h_rmse_bar",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in range(12, scada_data["n_rows"]):
            ce = cal_map.get(t)
            r168 = r168_map.get(t)
            writer.writerow(
                {
                    "t_h": int(t),
                    "regime": str(regimes[t]),
                    "P_in_true_bar": round(float(p_full[t, 0]), 5),
                    "P_out_true_bar": round(float(p_full[t, 1]), 5),
                    "P_in_1h_pred_bar": (
                        round(float(ha["live_1h_pred"][t, 0]), 5)
                        if np.isfinite(ha["live_1h_pred"][t, 0])
                        else ""
                    ),
                    "P_out_1h_pred_bar": (
                        round(float(ha["live_1h_pred"][t, 1]), 5)
                        if np.isfinite(ha["live_1h_pred"][t, 1])
                        else ""
                    ),
                    "innov_cm_1h_bar": (
                        round(float(ha["live_1h_innov_cm"][t]), 5)
                        if np.isfinite(ha["live_1h_innov_cm"][t])
                        else ""
                    ),
                    "innov_df_1h_bar": (
                        round(float(ha["live_1h_innov_df"][t]), 5)
                        if np.isfinite(ha["live_1h_innov_df"][t])
                        else ""
                    ),
                    "alpha_eps_hat": (
                        round(float(ha["theta_hourly"][t, 0]), 5)
                        if np.isfinite(ha["theta_hourly"][t, 0])
                        else ""
                    ),
                    "k_c_hat": (
                        round(float(ha["theta_hourly"][t, 1]), 5)
                        if np.isfinite(ha["theta_hourly"][t, 1])
                        else ""
                    ),
                    "eps_drift_hat": (
                        round(float(ha["theta_hourly"][t, 2]), 5)
                        if np.isfinite(ha["theta_hourly"][t, 2])
                        else ""
                    ),
                    "is_recal_step": int(ce is not None),
                    "cal_wall_ms": round(float(ce["wall_ms"]), 3) if ce is not None else "",
                    "rolling_168h_rmse_bar": (
                        round(float(r168["rmse_bar"]), 5)
                        if r168 is not None and int(r168["horizon_h"]) == 168
                        else ""
                    ),
                }
            )


def generate_scada_online_figures(
    results: Mapping[str, Any],
    sim_runs: Mapping[str, Mapping[str, Any]],
    pde_res: Mapping[str, Any],
    scada_data: Mapping[str, Any],
    out_dir: Path,
) -> Dict[str, str]:
    """Render 4 publication-grade 300-DPI diagnostic figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
        }
    )

    best_id = results["best_calibrator_id"]
    arch_disp = _arch_display_name((results.get("metadata") or {}).get("arch", "pi_gru"))
    primary_id = "M6_iukf" if "M6_iukf" in sim_runs else best_id
    prim = sim_runs[primary_id]
    uncal = sim_runs["uncalibrated_prior"]
    orac = sim_runs["oracle_pde_theta"]
    p_full = scada_data["P_full"]
    t_h = scada_data["t_hours"]

    # ------------------------------------------------------------------
    # Figure 1: Cold-start online trajectory + parameter convergence
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(4, 1, figsize=(11.5, 11.0), sharex=True)
    fig.suptitle(
        f"PipeTwin-450 {arch_disp} v2.3: 371h Real-SCADA Cold-Start Simulated Online Deployment ({primary_id})",
        fontweight="bold",
        y=0.995,
    )

    ax = axes[0]
    ax.plot(t_h, p_full[:, 1], color="#1f2937", lw=1.6, label="Real SCADA Outlet P (bar abs)")
    ax.plot(
        t_h[13:],
        prim["hourly_arrays"]["live_1h_pred"][13:, 1],
        color="#2563eb",
        lw=1.2,
        alpha=0.9,
        label=f"{primary_id} Live 1h-Ahead",
    )
    ax.plot(
        t_h[13:],
        uncal["hourly_arrays"]["live_1h_pred"][13:, 1],
        color="#dc2626",
        lw=1.0,
        ls="--",
        alpha=0.65,
        label="Uncalibrated Cold Prior (1h)",
    )
    ax.axvline(60, color="#6b7280", ls=":", lw=1.1, label="Settled Gate (t0=60h)")
    ax.set_ylabel("Outlet P (bar abs)")
    ax.legend(loc="lower left", ncol=4, frameon=True)

    ax = axes[1]
    ev = prim["calibration_events"]
    t_ev = [e["t_now_h"] for e in ev]
    for m_id, col, ls, lbl in (
        ("M6_iukf", "#2563eb", "-", "M6_iukf (IUKF)"),
        ("M5", "#059669", "-.", "M5 (Huber LM)"),
        ("M4", "#d97706", "--", "M4 (96h LM)"),
    ):
        if m_id in sim_runs and sim_runs[m_id]["calibration_events"]:
            ev_m = sim_runs[m_id]["calibration_events"]
            ax.plot(
                [e["t_now_h"] for e in ev_m],
                [e["eps_drift_hat"] for e in ev_m],
                color=col,
                ls=ls,
                marker="o",
                ms=3.0,
                lw=1.4,
                label=lbl,
            )
    if ev:
        d_est = np.array([e["eps_drift_hat"] for e in ev])
        d_std = np.array([e["eps_drift_std"] for e in ev])
        ax.fill_between(t_ev, d_est - 2 * d_std, d_est + 2 * d_std, color="#2563eb", alpha=0.14)
    ax.axhline(OFFLINE_PDE_THETA_REF[2], color="#111827", ls=":", lw=1.4, label="Offline PDE Ref (1.605 kg/s)")
    ax.axhline(THETA_PRIOR_MEAN[2], color="#9ca3af", ls="--", lw=1.0, label="Cold Prior (0.75 kg/s)")
    ax.set_ylabel("Drift eps_drift (kg/s)")
    ax.legend(loc="lower right", ncol=3, frameon=True)

    ax = axes[2]
    for m_id, col, ls in (("M6_iukf", "#2563eb", "-"), ("M5", "#059669", "-."), ("M4", "#d97706", "--")):
        if m_id in sim_runs and sim_runs[m_id]["calibration_events"]:
            ev_m = sim_runs[m_id]["calibration_events"]
            ax.plot(
                [e["t_now_h"] for e in ev_m],
                [e["k_c_hat"] for e in ev_m],
                color=col,
                ls=ls,
                marker="s",
                ms=2.8,
                lw=1.3,
                label=f"{m_id} k_c",
            )
    ax.axhline(OFFLINE_PDE_THETA_REF[1], color="#111827", ls=":", lw=1.4, label="Offline PDE Ref (0.9215)")
    ax.set_ylabel("Linepack Mult. k_c")
    ax.legend(loc="upper right", ncol=4, frameon=True)

    ax = axes[3]
    for m_id, col, lbl in (
        ("uncalibrated_prior", "#dc2626", "Uncalibrated Prior"),
        (primary_id, "#2563eb", f"{primary_id} Online"),
        ("M4", "#d97706", "M4 (96h LM)"),
        ("oracle_pde_theta", "#059669", f"{arch_disp} Oracle PDE Theta"),
    ):
        if m_id in sim_runs:
            tl = [r for r in sim_runs[m_id]["rolling_168_timeline"] if r["horizon_h"] == 168]
            ax.plot(
                [r["t0_h"] for r in tl],
                [r["rmse_bar"] for r in tl],
                color=col,
                marker="o",
                ms=3.5,
                lw=1.5,
                label=lbl,
            )
    ax.axhline(
        pde_res["pde_calibrated_continuous_168h"]["settled"]["overall"]["rmse"],
        color="#111827",
        ls=":",
        lw=1.3,
        label="1-D FVM PDE (Warm Cont.)",
    )
    ax.set_ylabel("168h Forecast RMSE (bar)")
    ax.set_xlabel("Deployment Origin t_0 (hours)")
    ax.legend(loc="upper right", ncol=3, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    p1 = fig_dir / "fig01_cold_start_online_trajectory.png"
    fig.savefig(p1, dpi=300, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Multi-horizon decay & operational regime breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    fig.suptitle(
        "Settled Forecast Horizon Degradation (1..168h) & Operational Regime Stratification",
        fontweight="bold",
    )

    hs = list(DEFAULT_HORIZONS_H)
    for key_lbl, src_hz, col, marker in (
        ("Uncalibrated Prior", uncal["summary"]["horizons"]["settled"], "#dc2626", "v"),
        ("Persistence", pde_res["persistence_horizons"]["settled"], "#9ca3af", "x"),
        ("Damped Linear", pde_res["damped_linear_horizons"]["settled"], "#6b7280", "^"),
        (primary_id, prim["summary"]["horizons"]["settled"], "#2563eb", "o"),
        (f"{arch_disp} Oracle Theta", orac["summary"]["horizons"]["settled"], "#059669", "s"),
    ):
        vals = [src_hz[f"h_{h:03d}"]["overall"]["rmse"] for h in hs]
        ax1.plot(hs, vals, color=col, marker=marker, lw=1.6, ms=5.0, label=key_lbl)
    ax1.set_xlabel("Forecast Lead Time (hours)")
    ax1.set_ylabel("Settled Endpoint RMSE (bar)")
    ax1.set_title("Multi-Horizon Settled Error (t0 >= 60h)")
    ax1.set_xticks(hs)
    ax1.legend(loc="upper left", frameon=True)

    short_reg = ["Nominal", "Supply Drop\n(Q_in<90)", "Depletion\n(dP/dt<-0.1)", "Repress.\n(dP/dt>+0.1)"]
    x_pos = np.arange(len(REGIME_ORDER))
    w = 0.24
    for idx_b, (m_id, lbl, col) in enumerate(
        (
            ("uncalibrated_prior", "Uncal. Prior (24h)", "#dc2626"),
            (primary_id, f"{primary_id} (24h)", "#2563eb"),
            ("oracle_pde_theta", "Oracle Theta (24h)", "#059669"),
        )
    ):
        reg_m = sim_runs[m_id]["summary"]["regimes_settled"]["h_024"]
        y_vals = [reg_m[rn]["overall"]["rmse"] or 0.0 for rn in REGIME_ORDER]
        ax2.bar(x_pos + (idx_b - 1) * w, y_vals, width=w, color=col, alpha=0.88, label=lbl)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_reg)
    ax2.set_ylabel("24h-Ahead Settled RMSE (bar)")
    ax2.set_title("Operational Regime Stratification (24h Ahead)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "fig02_horizon_and_regime_breakdown.png"
    fig.savefig(p2, dpi=300, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Calibrator Pareto (Settled RMSE vs Latency) & Speedup
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    fig.suptitle("Online Calibrator Accuracy–Latency Pareto & PDE Speedup on CPU", fontweight="bold")

    cal_ids = [m for m in sim_runs if m not in ("uncalibrated_prior", "oracle_pde_theta")]
    label_offsets = {
        "M6_huber": (-6, -13),
        "M6_iukf": (6, 5),
        "M7": (-18, -11),
        "M5": (-4, 6),
        "M3": (7, 5),
        "M4": (6, 4),
        "M2": (6, -4),
        "M0": (-16, -12),
    }
    lats_all: List[float] = []
    rmses_all: List[float] = []
    for m_id in cal_ids:
        sm = sim_runs[m_id]["summary"]
        lat = float(sm["latency"]["warm_cal_p50_ms"])
        rmse_s = float(sm["rolling_168h"]["settled"]["overall"]["rmse"])
        lats_all.append(lat)
        rmses_all.append(rmse_s)
        col = "#2563eb" if m_id == primary_id else ("#059669" if m_id == best_id else "#4b5563")
        sz = 95 if m_id in (primary_id, best_id) else 60
        ax1.scatter(lat, rmse_s, s=sz, color=col, zorder=4)
        dx, dy = label_offsets.get(m_id, (5, 4))
        ax1.annotate(
            m_id,
            (lat, rmse_s),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            fontweight="bold" if m_id in (primary_id, best_id) else "normal",
        )
    ax1.axhline(
        orac["summary"]["rolling_168h"]["settled"]["overall"]["rmse"],
        color="#059669",
        ls="--",
        lw=1.2,
        label=f"{arch_disp} Oracle Floor",
    )
    ax1.axhline(
        pde_res["pde_calibrated_rolling_168h"]["settled"]["overall"]["rmse"],
        color="#111827",
        ls=":",
        lw=1.2,
        label="1-D FVM PDE (Re-Anchored)",
    )
    ax1.set_xscale("log")
    if lats_all:
        ax1.set_xlim(min(lats_all) * 0.70, max(lats_all) * 1.35)
    if rmses_all:
        orac_r = float(orac["summary"]["rolling_168h"]["settled"]["overall"]["rmse"])
        ax1.set_ylim(orac_r * 0.80, max(rmses_all) * 1.08)
    ax1.set_xlabel("Warm Calibration Latency p50 (ms, log scale)")
    ax1.set_ylabel("Settled 168h RMSE (bar)")
    ax1.set_title("Accuracy vs. Online Update Cost")
    ax1.legend(loc="lower right", frameon=True)

    # Bar chart of 168h cycle time comparison (PDE vs M0 vs M6_iukf vs Pure Inference)
    bars_lbl = ["1-D PDE\n(Numba RK4)", "M0 L-BFGS\n+168h Inf", "M5 Huber LM\n+168h Inf", f"{primary_id}\n+168h Inf", f"{arch_disp} Pure\n168h Inf"]
    bars_ms = [
        pde_res["pde_solve_168h_p50_ms"],
        sim_runs["M0"]["summary"]["latency"]["cycle_168h_p50_ms"] if "M0" in sim_runs else np.nan,
        sim_runs["M5"]["summary"]["latency"]["cycle_168h_p50_ms"] if "M5" in sim_runs else np.nan,
        prim["summary"]["latency"]["cycle_168h_p50_ms"],
        prim["summary"]["latency"]["infer_168h_p50_ms"],
    ]
    valid = [(l, v) for l, v in zip(bars_lbl, bars_ms) if np.isfinite(v)]
    ax2.bar([x[0] for x in valid], [x[1] for x in valid], color=["#374151", "#dc2626", "#d97706", "#2563eb", "#059669"][: len(valid)])
    ax2.set_yscale("log")
    if valid:
        ax2.set_ylim(bottom=min(v for _, v in valid) * 0.65, top=max(v for _, v in valid) * 2.3)
    ax2.set_ylabel("CPU Cycle Wall Time (ms, log scale)")
    ax2.set_title("168h Forecast + Update Latency")
    for idx_v, (_, val) in enumerate(valid):
        ax2.text(idx_v, val * 1.15, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "fig03_calibrator_pareto_and_latency.png"
    fig.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Dual-Timescale FDI Fault Detection & Parameter Protection
    # ------------------------------------------------------------------
    fdi = results["fdi_audit"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2))
    fig.suptitle(
        "Dual-Timescale AR(1)-CUSUM + 24h EWMA FDI on Real 371h SCADA (Fault Injected at t=168h)",
        fontweight="bold",
    )
    sc_names = ["healthy_real_scada", "step_meter_bias", "stuck_pressure", "stuck_temperature"]
    sc_titles = [
        "Healthy Real SCADA (False-Alarm Check)",
        "Fault: +2.5 kg/s Step Inlet Meter Bias",
        "Fault: Stuck Outlet Pressure",
        "Fault: Stuck Inlet Temperature",
    ]
    h_cm_val = float(fdi["burnin_params"].get("h_cm", 6.75))
    h_df_val = float(fdi["burnin_params"].get("h_diff", 6.75))
    for ax, s_key, s_title in zip(axes.ravel(), sc_names, sc_titles):
        d_info = fdi["scenarios"][s_key]["detectors"]["real_scada_burnin_calibrated"]
        tt = d_info["t_trace"]
        ax.plot(tt, d_info["S_cm_trace"], color="#2563eb", lw=1.3, label="CUSUM S_cm")
        ax.plot(tt, d_info["S_diff_trace"], color="#d97706", lw=1.3, label="CUSUM S_diff")
        ax.axhline(h_cm_val, color="#2563eb", ls="--", lw=1.0, alpha=0.75, label=f"h_cm={h_cm_val:.2f}")
        if abs(h_df_val - h_cm_val) > 0.05:
            ax.axhline(h_df_val, color="#dc2626", ls="--", lw=1.1, label=f"h_diff={h_df_val:.2f}")
        if s_key != "healthy_real_scada":
            ax.axvline(fdi["t_fault_h"], color="#111827", ls=":", lw=1.2, label="Fault Onset (168h)")
        if d_info["alarm_t_h"] is not None:
            ax.axvline(d_info["alarm_t_h"], color="#059669", ls="-.", lw=1.3, label=f"Freeze ({d_info['alarm_t_h']}h)")
        ax.set_title(s_title)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("CUSUM Statistic")
        ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p4 = fig_dir / "fig04_online_fdi_and_fault_isolation.png"
    fig.savefig(p4, dpi=300, facecolor="white")
    plt.close(fig)

    return {
        "fig01_cold_start_online_trajectory": str(p1),
        "fig02_horizon_and_regime_breakdown": str(p2),
        "fig03_calibrator_pareto_and_latency": str(p3),
        "fig04_online_fdi_and_fault_isolation": str(p4),
    }


def _arch_display_name(arch: str) -> str:
    mapping = {
        "pi_gru": "PI-GRU",
        "pi_lstm": "PI-LSTM",
        "fno_film": "FNO-FiLM",
        "transformer": "Transformer",
    }
    key = str(arch or "pi_gru").strip().lower()
    return mapping.get(key, key.upper())


def _write_markdown_report(
    scorecard: Mapping[str, Any],
    leaderboard_rows: Sequence[Mapping[str, Any]],
    report_path: Path,
) -> None:
    arch_disp = _arch_display_name((scorecard.get("metadata") or {}).get("arch", "pi_gru"))
    lines: List[str] = []
    lines.append(f"# PipeTwin-450 {arch_disp} v2.3 — 371-Hour Real-SCADA Cold-Start Online Deployment Benchmark")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{scorecard['metadata']['timestamp_utc']}`")
    lines.append(f"- **Checkpoint:** `{scorecard['metadata']['checkpoint_path']}` (`{scorecard['metadata']['checkpoint_schema']}`, best epoch `{scorecard['metadata']['best_epoch']}`)")
    lines.append(f"- **SCADA Archive:** `{scorecard['metadata']['scada_csv_path']}` (`371` hourly rows, `quad_mode={scorecard['metadata']['quad_mode']}`)")
    lines.append(f"- **Device:** `{scorecard['metadata']['device']}` | **Best Calibrator (Settled 168h RMSE):** `{scorecard['best_calibrator_id']}`")
    lines.append("")
    lines.append("## 1. Cold-Start Online Calibration Leaderboard (168h Rolling Forecasts)")
    lines.append("")
    lines.append("| Method | 168h All (bar) | 168h Cal (bar) | 168h Settled (bar) | Settled MAE | Settled p95 | Settled LP RMSE (t) | Final `(alpha, kc, drift)` | Cold Cal (ms) | Warm Cal p50 (ms) | Conv % |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for r in leaderboard_rows:
        lp = f"{r['settled_lp_rmse_t']:.1f}" if r["settled_lp_rmse_t"] not in (None, "") else "—"
        th_str = f"`({r['final_alpha']:.3f}, {r['final_kc']:.4f}, {r['final_drift']:.3f})`"
        lines.append(
            f"| `{r['method_id']}` | `{r['rmse_168h_all_bar']:.4f}` | `{r['rmse_168h_cal_bar']:.4f}` | "
            f"**`{r['rmse_168h_settled_bar']:.4f}`** | `{r['mae_168h_settled_bar']:.4f}` | `{r['p95_168h_settled_bar']:.4f}` | "
            f"`{lp}` | {th_str} | `{r['cold_cal_ms']:.1f}` | `{r['warm_cal_p50_ms']:.1f}` | `{r['convergence_pct']:.1f}%` |"
        )
    lines.append("")
    lines.append("## 2. Dual-Timescale FDI Audit (`M6_iukf`, Fault Onset `t = 168 h`)")
    lines.append("")
    lines.append("| Scenario | Burn-In Alarm (h) | Delay (h) | `v2.3` Val Alarm (h) | Max Theta Err Unfrozen | Max Theta Err Frozen | Protection Gain |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for s_name, s_val in scorecard["fdi_audit"]["scenarios"].items():
        bd = s_val["detectors"]["real_scada_burnin_calibrated"]
        vd = s_val["detectors"]["v2_3_val_calibrated"]
        lines.append(
            f"| `{s_name}` | `{bd['alarm_t_h']}` | `{bd['detection_delay_h']}` | `{vd['alarm_t_h']}` | "
            f"`{bd['max_theta_err_unfrozen']:.3f}` | `{bd['max_theta_err_frozen']:.3f}` | `{bd['corruption_reduction_x']:.2f}x` |"
        )
    lines.append("")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_scada_371h_online_benchmark(
    *,
    checkpoint_path: Union[str, Path] = "data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-gru-v2-3/runs/checkpoint_best.pt",
    projection_dir: Union[str, Path] = "data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada",
    pvt_path: Union[str, Path] = "dist_kaggle/prod8k_scada/gerg2008_pvt_50x50_33ec2b8c.npz",
    scada_csv_path: Union[str, Path] = "data/scada_transient_317h.csv",
    output_dir: Union[str, Path] = "data/projections_prod/eval_runs/scada_371h_online_pi_gru_v2_3",
    methods: Sequence[str] = DEFAULT_METHODS,
    recal_stride_h: int = 12,
    quad_mode: str = "trapezoidal",
    smoke: bool = False,
    make_plots: bool = True,
    m0_max_iter: int = 15,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute end-to-end 371h real-SCADA cold-start simulated online deployment benchmark."""
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    assets = discover_projection_assets(projection_dir=projection_dir, pvt_path=pvt_path)
    normalizer = PipelineNormalizer.from_json(assets["normalization_path"]).to(device)
    dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
    pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)
    model, ckpt_meta = load_frozen_surrogate(
        checkpoint_path, normalizer, dsti, pvt_table, device
    )

    scada_trap = load_scada_371h_series(scada_csv_path, quad_mode=quad_mode)
    origins_168h = _eval_origins_list(n_rows=scada_trap["n_rows"], stride_h=12)

    pde_res = run_pde_and_causal_baselines(
        scada_trap, origins_168h=origins_168h, verbose=verbose
    )
    pde_lp = pde_res["pde_linepack_t"]

    eff_methods = ("M6_iukf", "M5") if smoke else tuple(methods)
    run_order = ["uncalibrated_prior", "oracle_pde_theta", *eff_methods]
    sim_runs: Dict[str, Dict[str, Any]] = {}
    for m_id in run_order:
        sim_runs[m_id] = simulate_online_deployment(
            model,
            normalizer,
            pvt_table,
            device,
            scada_trap,
            method_id=m_id,
            recal_stride_h=int(recal_stride_h),
            boundary_mode="nomination_exact",
            pde_linepack_t=pde_lp,
            m0_max_iter=int(m0_max_iter),
            verbose=verbose,
        )

    # Identify best calibrator on settled 168h RMSE
    cal_candidates = [m for m in eff_methods if m in sim_runs]
    best_cal_id = min(
        cal_candidates,
        key=lambda m: float(
            sim_runs[m]["summary"]["rolling_168h"]["settled"]["overall"]["rmse"] or 999.0
        ),
    )

    # Sub-studies: cold-boot t0=0..11, quadrature ablation, boundary realism, cadence ablation
    cold_boot = run_cold_boot_padded_probe(model, normalizer, device, scada_trap)

    alt_quad = "point" if quad_mode == "trapezoidal" else "trapezoidal"
    scada_alt = load_scada_371h_series(scada_csv_path, quad_mode=alt_quad)
    quad_ablation_sim = simulate_online_deployment(
        model,
        normalizer,
        pvt_table,
        device,
        scada_alt,
        method_id="M6_iukf" if "M6_iukf" in sim_runs else best_cal_id,
        recal_stride_h=int(recal_stride_h),
        pde_linepack_t=pde_lp,
        verbose=False,
    )
    quad_ablation_oracle = simulate_online_deployment(
        model,
        normalizer,
        pvt_table,
        device,
        scada_alt,
        method_id="oracle_pde_theta",
        recal_stride_h=int(recal_stride_h),
        pde_linepack_t=pde_lp,
        verbose=False,
    )

    boundary_ablation: Dict[str, Any] = {}
    for b_mode in ("nomination_exact", "causal_thermal", "zero_nomination_persistence"):
        if b_mode == "nomination_exact":
            boundary_ablation[b_mode] = sim_runs[best_cal_id]["summary"]["rolling_168h"]
        else:
            b_sim = simulate_online_deployment(
                model,
                normalizer,
                pvt_table,
                device,
                scada_trap,
                method_id=best_cal_id,
                recal_stride_h=int(recal_stride_h),
                boundary_mode=b_mode,
                pde_linepack_t=pde_lp,
                verbose=False,
            )
            boundary_ablation[b_mode] = b_sim["summary"]["rolling_168h"]

    cadence_ablation: Dict[str, Any] = {}
    if not smoke:
        sim_6h = simulate_online_deployment(
            model,
            normalizer,
            pvt_table,
            device,
            scada_trap,
            method_id="M6_iukf" if "M6_iukf" in sim_runs else best_cal_id,
            recal_stride_h=6,
            pde_linepack_t=pde_lp,
            verbose=False,
        )
        cadence_ablation["stride_6h"] = sim_6h["summary"]
        cadence_ablation["stride_12h"] = sim_runs[
            "M6_iukf" if "M6_iukf" in sim_runs else best_cal_id
        ]["summary"]

    fdi_audit = run_real_scada_fdi_audit(
        model,
        normalizer,
        pvt_table,
        device,
        scada_trap,
        calibrator_method="M6_iukf" if "M6_iukf" in sim_runs else best_cal_id,
        t_fault_h=168,
        recal_stride_h=int(recal_stride_h),
        verbose=verbose,
    )

    # Build unified leaderboard CSV rows
    leaderboard_rows: List[Dict[str, Any]] = []
    for m_id in run_order:
        sm = sim_runs[m_id]["summary"]
        r_all = sm["rolling_168h"]["all"]["overall"]
        r_cal = sm["rolling_168h"]["cal"]["overall"]
        r_set = sm["rolling_168h"]["settled"]["overall"]
        lp_set = sm["rolling_168h"]["settled"].get("linepack") or {}
        fin = sm["parameters"]["final"]
        lat = sm["latency"]
        leaderboard_rows.append(
            {
                "method_id": sm["method_id"],
                "calibrator_name": sm["calibrator_name"],
                "rmse_168h_all_bar": r_all["rmse"],
                "rmse_168h_cal_bar": r_cal["rmse"],
                "rmse_168h_settled_bar": r_set["rmse"],
                "mae_168h_settled_bar": r_set["mae"],
                "p95_168h_settled_bar": r_set["p95"],
                "inlet_rmse_settled_bar": sm["rolling_168h"]["settled"]["inlet"]["rmse"],
                "outlet_rmse_settled_bar": sm["rolling_168h"]["settled"]["outlet"]["rmse"],
                "settled_lp_rmse_t": lp_set.get("lp_rmse_t"),
                "final_alpha": fin["alpha_eps"],
                "final_kc": fin["k_c"],
                "final_drift": fin["eps_drift_kg_s"],
                "cold_cal_ms": lat["cold_cal_ms"],
                "warm_cal_p50_ms": lat["warm_cal_p50_ms"],
                "infer_168h_p50_ms": lat["infer_168h_p50_ms"],
                "cycle_168h_p50_ms": lat["cycle_168h_p50_ms"],
                "realtime_margin_1h_x": lat["realtime_margin_1h_x"],
                "convergence_pct": lat["convergence_pct"],
            }
        )

    scorecard: Dict[str, Any] = {
        "schema_version": "sml-scada-371h-online-v1.0",
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_schema": ckpt_meta.get("schema_version"),
            "arch": ckpt_meta.get("arch"),
            "best_epoch": ckpt_meta.get("best_epoch"),
            "projection_dir": str(projection_dir),
            "scada_csv_path": str(scada_csv_path),
            "scada_csv_sha256": scada_trap["csv_sha256"],
            "quad_mode": quad_mode,
            "recal_stride_h": int(recal_stride_h),
            "device": str(device),
            "smoke": bool(smoke),
        },
        "best_calibrator_id": best_cal_id,
        "pde_and_baselines": {
            k: v
            for k, v in pde_res.items()
            if k not in ("pde_linepack_t", "pde_calibrated_371h_bar", "pde_uncalibrated_371h_bar")
        },
        "methods": {k: v["summary"] for k, v in sim_runs.items()},
        "calibration_timelines": {
            k: v["calibration_events"]
            for k, v in sim_runs.items()
            if v["calibration_events"]
        },
        "cold_boot_padded_t0_0_to_11": cold_boot,
        "quadrature_ablation": {
            "primary_mode": quad_mode,
            "alt_mode": alt_quad,
            "alt_oracle_summary": quad_ablation_oracle["summary"]["rolling_168h"],
            "alt_m6_iukf_summary": quad_ablation_sim["summary"]["rolling_168h"],
        },
        "boundary_realism_ablation": boundary_ablation,
        "cadence_ablation": cadence_ablation,
        "fdi_audit": fdi_audit,
    }

    figures: Dict[str, str] = {}
    if make_plots:
        figures = generate_scada_online_figures(
            scorecard, sim_runs, pde_res, scada_trap, out_p
        )
    scorecard["exported_figures"] = figures

    scorecard_p = out_p / "scada_371h_online_scorecard.json"
    leaderboard_p = out_p / "calibrator_leaderboard.csv"
    report_p = out_p / "SCADA_371H_ONLINE_BENCHMARK_REPORT.md"
    timeline_m6_p = out_p / "online_timeline_m6_iukf.csv"
    timeline_best_p = out_p / "online_timeline_best.csv"

    save_json_atomic(scorecard_p, _json_sanitize(scorecard))
    _save_leaderboard_csv(leaderboard_rows, leaderboard_p)
    if "M6_iukf" in sim_runs:
        _save_timeline_csv(sim_runs["M6_iukf"], scada_trap, timeline_m6_p)
    _save_timeline_csv(sim_runs[best_cal_id], scada_trap, timeline_best_p)
    _write_markdown_report(scorecard, leaderboard_rows, report_p)

    exported = {
        "scorecard_json": str(scorecard_p),
        "leaderboard_csv": str(leaderboard_p),
        "report_md": str(report_p),
        "timeline_best_csv": str(timeline_best_p),
        **({"timeline_m6_iukf_csv": str(timeline_m6_p)} if "M6_iukf" in sim_runs else {}),
        **figures,
    }
    scorecard["exported_paths"] = exported
    return scorecard


def compare_online_scorecards(
    scorecard_a_path: Union[str, Path],
    scorecard_b_path: Union[str, Path],
    output_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Compare two 371h online deployment scorecards (e.g. PI-GRU v2.3 vs. PI-LSTM v2.3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc_a = json.loads(Path(scorecard_a_path).read_text(encoding="utf-8"))
    sc_b = json.loads(Path(scorecard_b_path).read_text(encoding="utf-8"))
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    lbl_a = _arch_display_name((sc_a.get("metadata") or {}).get("arch", "model_a"))
    lbl_b = _arch_display_name((sc_b.get("metadata") or {}).get("arch", "model_b"))
    methods_a = sc_a.get("methods") or {}
    methods_b = sc_b.get("methods") or {}
    common_methods = [m for m in methods_a.keys() if m in methods_b]

    rows: List[Dict[str, Any]] = []
    for m_id in common_methods:
        sa = methods_a[m_id]
        sb = methods_b[m_id]
        ra_set = sa["rolling_168h"]["settled"]["overall"]["rmse"]
        rb_set = sb["rolling_168h"]["settled"]["overall"]["rmse"]
        ra_all = sa["rolling_168h"]["all"]["overall"]["rmse"]
        rb_all = sb["rolling_168h"]["all"]["overall"]["rmse"]
        lpa = (sa["rolling_168h"]["settled"].get("linepack") or {}).get("lp_rmse_t")
        lpb = (sb["rolling_168h"]["settled"].get("linepack") or {}).get("lp_rmse_t")
        wa = sa["latency"]["warm_cal_p50_ms"]
        wb = sb["latency"]["warm_cal_p50_ms"]
        ia = sa["latency"]["infer_168h_p50_ms"]
        ib = sb["latency"]["infer_168h_p50_ms"]
        delta_pct = (100.0 * (rb_set - ra_set) / ra_set) if ra_set else None
        rows.append(
            {
                "method_id": m_id,
                f"{lbl_a}_168h_all_bar": ra_all,
                f"{lbl_b}_168h_all_bar": rb_all,
                f"{lbl_a}_168h_settled_bar": ra_set,
                f"{lbl_b}_168h_settled_bar": rb_set,
                "settled_diff_b_minus_a_bar": (rb_set - ra_set),
                "settled_rel_change_pct": delta_pct,
                f"{lbl_a}_lp_settled_t": lpa,
                f"{lbl_b}_lp_settled_t": lpb,
                f"{lbl_a}_warm_cal_p50_ms": wa,
                f"{lbl_b}_warm_cal_p50_ms": wb,
                f"{lbl_a}_infer_168h_p50_ms": ia,
                f"{lbl_b}_infer_168h_p50_ms": ib,
                f"{lbl_a}_conv_pct": sa["latency"]["convergence_pct"],
                f"{lbl_b}_conv_pct": sb["latency"]["convergence_pct"],
            }
        )

    csv_p = out_p / "comparison_leaderboard.csv"
    _save_leaderboard_csv(rows, csv_p)

    # 4-panel comparison figure
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.suptitle(
        f"PipeTwin-450 371h Real-SCADA Online Deployment: {lbl_b} v2.3 vs. {lbl_a} v2.3",
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Settled 168h RMSE across methods
    ax = axes[0, 0]
    bar_order = [
        m
        for m in (
            "oracle_pde_theta",
            "M6_huber",
            "M6_iukf",
            "M5",
            "M7",
            "M3",
            "M4",
            "M2",
            "M0",
            "uncalibrated_prior",
        )
        if m in common_methods
    ]
    x_pos = np.arange(len(bar_order))
    w = 0.36
    va = [methods_a[m]["rolling_168h"]["settled"]["overall"]["rmse"] for m in bar_order]
    vb = [methods_b[m]["rolling_168h"]["settled"]["overall"]["rmse"] for m in bar_order]
    ax.bar(x_pos - w / 2, va, width=w, color="#2563eb", label=f"{lbl_a} v2.3")
    ax.bar(x_pos + w / 2, vb, width=w, color="#d97706", label=f"{lbl_b} v2.3")
    pde_cont = ((sc_a.get("pde_and_baselines") or {}).get("pde_calibrated_continuous_168h") or {}).get("settled", {}).get("overall", {}).get("rmse")
    if pde_cont is not None:
        ax.axhline(pde_cont, color="#111827", ls=":", lw=1.2, label="1-D PDE (Warm Cont.)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [m.replace("oracle_pde_theta", "Oracle").replace("uncalibrated_prior", "Uncal.") for m in bar_order],
        rotation=25,
        ha="right",
    )
    ax.set_ylabel("Settled 168h RMSE (bar)")
    ax.set_title("A. Settled 168h Forecast Error Across Calibrators")
    ax.legend(loc="upper left", frameon=True)

    # Panel B: Multi-horizon settled RMSE (M6_iukf + Oracle)
    ax = axes[0, 1]
    hs = list(DEFAULT_HORIZONS_H)
    for sc_obj, lbl, col in ((sc_a, lbl_a, "#2563eb"), (sc_b, lbl_b, "#d97706")):
        m6_hz = sc_obj["methods"]["M6_iukf"]["horizons"]["settled"]
        or_hz = sc_obj["methods"]["oracle_pde_theta"]["horizons"]["settled"]
        ax.plot(
            hs,
            [m6_hz[f"h_{h:03d}"]["overall"]["rmse"] for h in hs],
            color=col,
            marker="o",
            lw=1.7,
            label=f"{lbl} M6_iukf",
        )
        ax.plot(
            hs,
            [or_hz[f"h_{h:03d}"]["overall"]["rmse"] for h in hs],
            color=col,
            ls="--",
            marker="s",
            ms=4.0,
            lw=1.4,
            label=f"{lbl} Oracle",
        )
    ax.set_xticks(hs)
    ax.set_xlabel("Forecast Lead Time (hours)")
    ax.set_ylabel("Settled Endpoint RMSE (bar)")
    ax.set_title("B. Multi-Horizon Error Growth (t0 >= 60h)")
    ax.legend(loc="upper left", frameon=True)

    # Panel C: Cold-start eps_drift convergence (M6_iukf)
    ax = axes[1, 0]
    ev_a = (sc_a.get("calibration_timelines") or {}).get("M6_iukf") or []
    ev_b = (sc_b.get("calibration_timelines") or {}).get("M6_iukf") or []
    if ev_a:
        ax.plot(
            [e["t_now_h"] for e in ev_a],
            [e["eps_drift_hat"] for e in ev_a],
            color="#2563eb",
            marker="o",
            ms=3.2,
            lw=1.5,
            label=f"{lbl_a} M6_iukf",
        )
    if ev_b:
        ax.plot(
            [e["t_now_h"] for e in ev_b],
            [e["eps_drift_hat"] for e in ev_b],
            color="#d97706",
            marker="s",
            ms=3.2,
            lw=1.5,
            label=f"{lbl_b} M6_iukf",
        )
    ax.axhline(OFFLINE_PDE_THETA_REF[2], color="#111827", ls=":", lw=1.4, label="Offline PDE Ref (1.605 kg/s)")
    ax.axhline(THETA_PRIOR_MEAN[2], color="#9ca3af", ls="--", lw=1.0, label="Cold Prior (0.75 kg/s)")
    ax.set_xlabel("Deployment Time (hours)")
    ax.set_ylabel("Estimated Drift eps_drift (kg/s)")
    ax.set_title("C. Cold-Start Drift Identification Trajectory (M6_iukf)")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: Pareto (Warm cal latency vs Settled 168h RMSE)
    ax = axes[1, 1]
    cal_only = [m for m in common_methods if m not in ("uncalibrated_prior", "oracle_pde_theta")]
    all_lats: List[float] = []
    all_rmses: List[float] = []
    for m in cal_only:
        la = float(methods_a[m]["latency"]["warm_cal_p50_ms"])
        ra = float(methods_a[m]["rolling_168h"]["settled"]["overall"]["rmse"])
        lb = float(methods_b[m]["latency"]["warm_cal_p50_ms"])
        rb = float(methods_b[m]["rolling_168h"]["settled"]["overall"]["rmse"])
        all_lats.extend([la, lb])
        all_rmses.extend([ra, rb])
        ax.plot([la, lb], [ra, rb], color="#9ca3af", lw=0.8, alpha=0.65, zorder=2)
        ax.scatter(la, ra, color="#2563eb", marker="o", s=55, zorder=4)
        ax.scatter(lb, rb, color="#d97706", marker="s", s=55, zorder=4)
        if m in ("M6_huber", "M6_iukf", "M5", "M4", "M2", "M0"):
            ax.annotate(m, (lb, rb), textcoords="offset points", xytext=(5, 4), fontsize=7.8, color="#92400e")
    ax.scatter([], [], color="#2563eb", marker="o", s=55, label=f"{lbl_a} v2.3")
    ax.scatter([], [], color="#d97706", marker="s", s=55, label=f"{lbl_b} v2.3")
    ax.axhline(methods_a["oracle_pde_theta"]["rolling_168h"]["settled"]["overall"]["rmse"], color="#2563eb", ls="--", lw=1.0, label=f"{lbl_a} Oracle")
    ax.axhline(methods_b["oracle_pde_theta"]["rolling_168h"]["settled"]["overall"]["rmse"], color="#d97706", ls="--", lw=1.0, label=f"{lbl_b} Oracle")
    ax.set_xscale("log")
    if all_lats:
        ax.set_xlim(min(all_lats) * 0.70, max(all_lats) * 1.40)
    if all_rmses:
        or_min = min(
            methods_a["oracle_pde_theta"]["rolling_168h"]["settled"]["overall"]["rmse"],
            methods_b["oracle_pde_theta"]["rolling_168h"]["settled"]["overall"]["rmse"],
        )
        ax.set_ylim(or_min * 0.80, max(all_rmses) * 1.10)
    ax.set_xlabel("Warm Calibration Latency p50 (ms, log scale)")
    ax.set_ylabel("Settled 168h RMSE (bar)")
    ax.set_title("D. Calibrator Pareto: Accuracy vs. CPU Latency")
    ax.legend(loc="lower right", ncol=2, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_p = out_p / "fig_comparison_pi_lstm_vs_pi_gru.png"
    fig.savefig(fig_p, dpi=300, facecolor="white")
    plt.close(fig)

    summary = {
        "schema_version": "sml-scada-371h-online-comparison-v1.0",
        "model_a": {"label": lbl_a, "scorecard_path": str(scorecard_a_path), "best_calibrator_id": sc_a.get("best_calibrator_id")},
        "model_b": {"label": lbl_b, "scorecard_path": str(scorecard_b_path), "best_calibrator_id": sc_b.get("best_calibrator_id")},
        "rows": rows,
        "exported_paths": {
            "comparison_csv": str(csv_p),
            "comparison_figure": str(fig_p),
        },
    }
    json_p = out_p / "comparison_summary.json"
    md_p = out_p / "COMPARISON_PI_LSTM_VS_PI_GRU.md"

    md_lines = [
        f"# PipeTwin-450 371h Real-SCADA Online Deployment: {lbl_b} v2.3 vs. {lbl_a} v2.3",
        "",
        f"- **Model A:** `{lbl_a}` (`best_calibrator = {sc_a.get('best_calibrator_id')}`)",
        f"- **Model B:** `{lbl_b}` (`best_calibrator = {sc_b.get('best_calibrator_id')}`)",
        "",
        "## Head-to-Head Settled 168h Leaderboard",
        "",
        f"| Method | {lbl_a} Settled (bar) | {lbl_b} Settled (bar) | Delta (`{lbl_b} - {lbl_a}`) | {lbl_a} LP (t) | {lbl_b} LP (t) | {lbl_a} Warm p50 (ms) | {lbl_b} Warm p50 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ra = r[f"{lbl_a}_168h_settled_bar"]
        rb = r[f"{lbl_b}_168h_settled_bar"]
        dlt = r["settled_diff_b_minus_a_bar"]
        dp = r["settled_rel_change_pct"]
        lpa = f"{r[f'{lbl_a}_lp_settled_t']:.1f}" if r[f"{lbl_a}_lp_settled_t"] is not None else "—"
        lpb = f"{r[f'{lbl_b}_lp_settled_t']:.1f}" if r[f"{lbl_b}_lp_settled_t"] is not None else "—"
        wa = r[f"{lbl_a}_warm_cal_p50_ms"]
        wb = r[f"{lbl_b}_warm_cal_p50_ms"]
        md_lines.append(
            f"| `{r['method_id']}` | `{ra:.4f}` | `{rb:.4f}` | `{dlt:+.4f}` ({dp:+.1f}%) | `{lpa}` | `{lpb}` | `{wa:.1f}` | `{wb:.1f}` |"
        )
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary["exported_paths"]["comparison_json"] = str(json_p)
    summary["exported_paths"]["comparison_md"] = str(md_p)
    save_json_atomic(json_p, _json_sanitize(summary))
    return summary


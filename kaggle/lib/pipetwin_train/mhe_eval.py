"""5-Split Evaluation, Frozen-Surrogate L-BFGS MHE, CUSUM, Parquet Export & Stage-B Kernel.

Implements SPEC-KAGGLE-TRAIN-V1.0 evaluation & Stage-B orchestration:
- 5-split held-out evaluation (``val``, ``test``, ``ood_v4_0_amplitude``,
  ``ood_v4_0_corner_mhe``, ``ood_v4_0_functional_zeroshot``) vs. Gate C.4
  ``causal_steady_weymouth`` baseline.
- Strictly ``float32`` frozen-surrogate L-BFGS ``OnlineMHEEvaluator`` with
  rational excitation gating ``lambda_kc(a_tau)`` and ``TwoLayerCUSUM`` sensor
  fault freeze-and-shadow isolation.
- Atomic export of ``eval_scorecard.json`` and ``predictions_eval.parquet``
  matching the locked ``sml-predictions-eval-v4.1`` PyArrow schema expected by
  ``eda_studio`` Tab 5.
- Clean ``run_stage_b_kernel(arch, ...)`` entry point for the 4 Kaggle
  ``train_<arch>`` kernels.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .data_loader import (
    ALL_EVAL_SPLITS,
    FORECAST_L_F,
    PipelineNormalizer,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    WINDOW_CLASSES,
    discover_projection_assets,
    make_dataloader,
)
from .engine import (
    DEFAULT_MAX_SESSION_HOURS,
    DEFAULT_SEED,
    WatchdogTimer,
    _shutdown_dataloader_workers,
    compute_stratified_metrics,
    detect_device_and_amp,
    evaluate_split,
    run_stage_b_training,
)
from .models import unwrap_model
from .persistence import (
    ArtifactMirror,
    arch_to_slug,
    is_kaggle_env,
    normalize_arch,
    resolve_default_work_dir,
    resolve_runs_dir,
    restore_dual_layer,
    save_json_atomic,
)
from .physics import DSTIReconstructor, TorchPVTTable, verify_pvt_parity
from .telemetry import TelemetryNotifier, describe_hardware


GATE_C4_BASELINE_NAMES: Tuple[str, ...] = (
    "persistence",
    "causal_steady_weymouth",
    "damped_linear_extrap",
)

FORECAST_LF_EXPORT: int = int(FORECAST_L_F)

# Exact Locked PyArrow Schema (`sml-predictions-eval-v4.1` for eda_studio Tab 5)
PREDICTIONS_EVAL_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("scenario_id", pa.string(), nullable=False),
        pa.field("t0_s", pa.int32(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("window_class", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        # Row-major flattened (168, 2): [P_in_0, P_out_0, P_in_1, P_out_1, ...] in bar absolute
        pa.field(
            "P_ends_pred",
            pa.list_(pa.field("element", pa.float32()), FORECAST_LF_EXPORT * 2),
            nullable=False,
        ),
        # Predicted total GERG-2008 EOS linepack over 1..168 h in kg
        pa.field(
            "linepack_pred_kg",
            pa.list_(pa.field("element", pa.float32()), FORECAST_LF_EXPORT),
            nullable=False,
        ),
        # Calibrated online MHE parameters (nullable float32 when evaluated without MHE)
        pa.field("alpha_eps_hat", pa.float32(), nullable=True),
        pa.field("k_c_hat", pa.float32(), nullable=True),
        pa.field("eps_drift_hat", pa.float32(), nullable=True),
    ],
    metadata={
        b"sml.schema_id": b"sml-predictions-eval-v4.1",
        b"sml.pressure_unit": b"bar_abs",
        b"sml.linepack_unit": b"kg",
        b"sml.p_ends_layout": b"row_major_168x2_in_out",
        b"sml.forecast_lf": str(FORECAST_LF_EXPORT).encode("utf-8"),
    },
)


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    return default if val is None or val.strip() == "" else val.strip()


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return default if val is None or val.strip() == "" else int(val.strip())


def _env_opt_int(name: str, default: Optional[int]) -> Optional[int]:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return default
    if val.strip().lower() in {"none", "null", "all"}:
        return None
    return int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return default if val is None or val.strip() == "" else float(val.strip())


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


# ---------------------------------------------------------------------------
# 5-Split Evaluation vs. Gate C.4 Causal Baselines
# ---------------------------------------------------------------------------


def load_gate_c4_baselines(projection_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load Gate C.4 causal baseline scorecard splits from projection ``qa_report.json``."""
    qa_path = Path(projection_dir) / "qa_report.json"
    if not qa_path.is_file():
        print(f"[EVAL WARN] qa_report.json not found at {qa_path}; Gate C.4 comparison unavailable.")
        return {}
    qa_doc = json.loads(qa_path.read_text(encoding="utf-8"))
    splits = (
        (((qa_doc.get("pillars") or {}).get("pillar_c") or {}).get("gate_c4_causal_baselines") or {})
        .get("scorecard", {})
        .get("splits")
        or {}
    )
    return dict(splits)


def _fmt_float(val: Any, width: int = 8, prec: int = 4) -> str:
    if val is None or not isinstance(val, (int, float)) or not np.isfinite(float(val)):
        return f"{'n/a':>{width}}"
    return f"{float(val):{width}.{prec}f}"


def format_five_split_comparison_table(
    model_name: str,
    metrics_by_split: Mapping[str, Mapping[str, Any]],
    gate_c4_baselines: Mapping[str, Any],
    splits: Sequence[str] = ALL_EVAL_SPLITS,
) -> str:
    """Format side-by-side 5-split surrogate vs. Gate C.4 causal baseline table."""
    lines: List[str] = []
    lines.append("=" * 118)
    lines.append(
        f" 5-SPLIT HELD-OUT EVALUATION VS. GATE C.4 CAUSAL BASELINES — model={model_name} (RMSE/MAE/p95 in bar)"
    )
    lines.append("=" * 118)
    hdr = (
        f"{'Split':<29} | {'N':>5} | {'RMSE':>7} | {'MAE':>7} | {'p95':>7} | "
        f"{'Heavy':>7} | {'LP(t)':>7} | {'Persist':>7} | {'Weym':>7} | {'DampLin':>7} | {'vs Weym':>8}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    for sp in splits:
        sp_m = metrics_by_split.get(sp) or {}
        ov = sp_m.get("overall") or {}
        hv = sp_m.get("heavy_transient") or {}
        n_w = int(ov.get("n_windows") or 0)
        rmse = ov.get("rmse_bar")
        mae = ov.get("mae_bar")
        p95 = ov.get("p95_bar")
        hv_rmse = hv.get("rmse_bar")
        lp_t = ov.get("linepack_rmse_t")

        bmap = (gate_c4_baselines.get(sp) or {}).get("baselines") or {}
        p_r = ((bmap.get("persistence") or {}).get("overall") or {}).get("rmse_bar")
        w_r = ((bmap.get("causal_steady_weymouth") or {}).get("overall") or {}).get("rmse_bar")
        d_r = ((bmap.get("damped_linear_extrap") or {}).get("overall") or {}).get("rmse_bar")

        if (
            isinstance(rmse, (int, float))
            and isinstance(w_r, (int, float))
            and np.isfinite(float(rmse))
            and np.isfinite(float(w_r))
            and float(w_r) > 1e-12
        ):
            gain_pct = 100.0 * (float(w_r) - float(rmse)) / float(w_r)
            gain_str = f"{gain_pct:+7.1f}%"
        else:
            gain_str = f"{'n/a':>8}"

        lines.append(
            f"{sp:<29} | {n_w:5d} | "
            f"{_fmt_float(rmse, 7, 4)} | {_fmt_float(mae, 7, 4)} | {_fmt_float(p95, 7, 4)} | "
            f"{_fmt_float(hv_rmse, 7, 4)} | {_fmt_float(lp_t, 7, 1)} | "
            f"{_fmt_float(p_r, 7, 4)} | {_fmt_float(w_r, 7, 4)} | {_fmt_float(d_r, 7, 4)} | "
            f"{gain_str}"
        )

    lines.append("-" * len(hdr))
    lines.append("Per-regime RMSE breakdown (bar): [steady_state | mild_transient | heavy_transient]")
    for sp in splits:
        sp_m = metrics_by_split.get(sp) or {}
        parts = []
        for cls_name in WINDOW_CLASSES:
            cm = sp_m.get(cls_name) or {}
            cn = int(cm.get("n_windows") or 0)
            cr = _fmt_float(cm.get("rmse_bar"), 6, 4).strip()
            parts.append(f"{cls_name}={cr} (n={cn})")
        lines.append(f"  {sp:<29}: " + " | ".join(parts))
    lines.append("=" * 118)
    return "\n".join(lines)


def _split_has_shards(projection_dir: Path, split: str) -> bool:
    sp_dir = Path(projection_dir) / "shards" / str(split)
    return sp_dir.is_dir() and any(sp_dir.glob("*.parquet"))


def evaluate_all_five_splits(
    model: Any,
    projection_dir: Union[str, Path],
    normalizer: Any,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    batch_size: int = 256,
    num_workers: int = 0,
    model_name: Optional[str] = None,
    max_batches: Optional[int] = None,
    splits: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate trained surrogate across all available held-out splits vs. Gate C.4."""
    proj_dir = Path(projection_dir)
    raw_model = unwrap_model(model)
    eff_name = str(
        model_name
        or getattr(raw_model, "arch_name", None)
        or type(raw_model).__name__
    )
    gate_c4_baselines = load_gate_c4_baselines(proj_dir)

    requested_splits = tuple(splits) if splits is not None else ALL_EVAL_SPLITS
    active_splits = [sp for sp in requested_splits if _split_has_shards(proj_dir, sp)]

    metrics_by_split: Dict[str, Dict[str, Any]] = {}
    predictions_by_split: Dict[str, Dict[str, Any]] = {}
    prediction_records: List[Dict[str, Any]] = []
    pin_memory = bool(device.type == "cuda")

    print(
        f"[EVAL] Starting {len(active_splits)}-split evaluation for {eff_name} "
        f"({', '.join(active_splits)})...",
        flush=True,
    )
    for sp_idx, sp in enumerate(active_splits, start=1):
        sp_t0 = time.perf_counter()
        loader = make_dataloader(
            proj_dir,
            sp,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=int(num_workers),
            buffer_size=1,
            seed=0,
            epoch=0,
            pin_memory=pin_memory,
        )
        try:
            sp_metrics, sp_preds = evaluate_split(
                model=raw_model,
                loader=loader,
                normalizer=normalizer,
                device=device,
                amp_dtype=amp_dtype,
                collect_predictions=True,
                max_batches=max_batches,
            )
        finally:
            _shutdown_dataloader_workers(loader)
        metrics_by_split[sp] = sp_metrics
        predictions_by_split[sp] = sp_preds if sp_preds is not None else {}
        sp_ov = sp_metrics.get("overall") or {}
        sp_hv = sp_metrics.get("heavy_transient") or {}
        print(
            f"[EVAL {sp_idx}/{len(active_splits)}] {sp:28s} | n={int(sp_ov.get('n_windows') or 0):5d} | "
            f"rmse={sp_ov.get('rmse_bar') if sp_ov.get('rmse_bar') is not None else float('nan'):.4f} bar "
            f"(heavy={sp_hv.get('rmse_bar') if sp_hv.get('rmse_bar') is not None else float('nan'):.4f}, "
            f"lp={sp_ov.get('linepack_rmse_t') if sp_ov.get('linepack_rmse_t') is not None else float('nan'):.1f} t) | "
            f"{time.perf_counter() - sp_t0:.1f}s",
            flush=True,
        )

        if sp_preds:
            sids = sp_preds.get("scenario_id") or []
            t0s = np.asarray(sp_preds.get("t0_s"), dtype=np.int32).ravel()
            wcs = sp_preds.get("window_class") or []
            p_preds = np.asarray(sp_preds.get("P_ends_pred"), dtype=np.float32)
            lp_preds = np.asarray(sp_preds.get("linepack_pred_kg"), dtype=np.float32)
            for i in range(len(sids)):
                prediction_records.append(
                    {
                        "scenario_id": str(sids[i]),
                        "t0_s": int(t0s[i]),
                        "split": str(sp),
                        "window_class": str(wcs[i]),
                        "model_name": eff_name,
                        "P_ends_pred": p_preds[i],
                        "linepack_pred_kg": lp_preds[i],
                        "alpha_eps_hat": None,
                        "k_c_hat": None,
                        "eps_drift_hat": None,
                    }
                )

    table_str = format_five_split_comparison_table(
        eff_name, metrics_by_split, gate_c4_baselines, splits=active_splits
    )
    print(table_str, flush=True)

    return {
        "model_name": eff_name,
        "splits": list(active_splits),
        "metrics_by_split": metrics_by_split,
        "predictions_by_split": predictions_by_split,
        "prediction_records": prediction_records,
        "gate_c4_baselines": gate_c4_baselines,
        "comparison_table": table_str,
    }


# ---------------------------------------------------------------------------
# Excitation-Gated MAP Regularization & Two-Layer CUSUM Monitor
# ---------------------------------------------------------------------------


def excitation_map_weights(
    a_tau: float,
    base_lambdas: Tuple[float, float, float] = (1.0e-2, 5.0e-2, 1.0e-2),
    kc_steady_lambda: float = 5.0,
    a_ref: float = 1.0e-6,
) -> Tuple[float, float, float]:
    """Compute rational excitation-gated MAP weights ``(lambda_alpha, lambda_kc(a), lambda_drift)``."""
    a_clamped = max(0.0, float(a_tau))
    ref = max(float(a_ref), 1.0e-18)
    steady_gate = 1.0 / (1.0 + a_clamped / ref)
    lam_alpha = float(base_lambdas[0])
    lam_kc = float(base_lambdas[1]) + (float(kc_steady_lambda) - float(base_lambdas[1])) * steady_gate
    lam_drift = float(base_lambdas[2])
    return (lam_alpha, lam_kc, lam_drift)


class TwoLayerCUSUM:
    """Dual-timescale AR(1)-prewhitened Two-Layer CUSUM + 24 h EWMA monitor for MHE freeze isolation.

    Layer 1 monitors common-mode pressure innovation ``r_cm`` (meter bias /
    mass-inventory anomalies); Layer 2 monitors differential pressure innovation
    ``r_diff`` (stuck pressure / friction-drop anomalies).

    Combines:
    - Fast channel: AR(1)-prewhitened two-sided CUSUM (``k_slack = 0.75``, ``h = 6.75``)
      for rapid step-bias and stuck-pressure detection.
    - Slow channel: 24 h EWMA residual monitor (``ewma_lambda = 0.08``, calibrated on
      healthy validation sequences at ``ewma_quantile = 0.999`` / ``3.35 * sigma_z``)
      for slow-ramp anomalies such as ``stuck_temperature``.
    """

    def __init__(
        self,
        sigma_cm: float = 0.15,
        sigma_diff: float = 0.15,
        k_slack: float = 0.75,
        h_cm: float = 6.75,
        h_diff: float = 6.75,
        mu_cm: float = 0.0,
        mu_diff: float = 0.0,
        rho_cm: float = 0.0,
        rho_diff: float = 0.0,
        ar1_prewhiten: bool = True,
        enable_ewma: bool = True,
        ewma_lambda: float = 0.08,
        ewma_quantile: float = 0.999,
        ewma_thresh_cm: Optional[float] = None,
        ewma_thresh_diff: Optional[float] = None,
        ewma_floor_cm: float = 0.085,
        ewma_floor_diff: float = 0.10,
        baseline_warmup_steps: int = 8,
        baseline_eb_boost: float = 1.75,
        z_clip: Optional[float] = 5.0,
    ) -> None:
        self.mu_cm = float(mu_cm)
        self.mu_diff = float(mu_diff)
        self.sigma_cm = max(float(sigma_cm), 1.0e-4)
        self.sigma_diff = max(float(sigma_diff), 1.0e-4)
        self.k_slack = float(k_slack)
        self.h_cm = float(h_cm)
        self.h_diff = float(h_diff)
        self.rho_cm = float(np.clip(float(rho_cm), 0.0, 0.95))
        self.rho_diff = float(np.clip(float(rho_diff), 0.0, 0.95))
        self.ar1_prewhiten = bool(ar1_prewhiten)
        self.enable_ewma = bool(enable_ewma)
        self.ewma_lambda = float(np.clip(float(ewma_lambda), 1.0e-3, 1.0))
        self.ewma_quantile = float(np.clip(float(ewma_quantile), 0.5, 0.99999))
        self.ewma_floor_cm = max(float(ewma_floor_cm), 0.0)
        self.ewma_floor_diff = max(float(ewma_floor_diff), 0.0)
        self.baseline_warmup_steps = max(0, int(baseline_warmup_steps))
        self.baseline_eb_boost = max(float(baseline_eb_boost), 0.0)
        self.z_clip = None if z_clip is None else max(float(z_clip), 1.0)
        self.sigma_between_cm: float = 0.0
        self.sigma_between_diff: float = 0.0
        self.sigma_within_cm: float = self.sigma_cm
        self.sigma_within_diff: float = self.sigma_diff
        self._user_ewma_thresh_cm = None if ewma_thresh_cm is None else float(ewma_thresh_cm)
        self._user_ewma_thresh_diff = None if ewma_thresh_diff is None else float(ewma_thresh_diff)
        self.ewma_thresh_cm: float = (
            float(ewma_thresh_cm) if ewma_thresh_cm is not None else 0.15
        )
        self.ewma_thresh_diff: float = (
            float(ewma_thresh_diff) if ewma_thresh_diff is not None else 0.15
        )
        self.reset()

    def reset(self) -> None:
        self.S_cm_pos: float = 0.0
        self.S_cm_neg: float = 0.0
        self.S_diff_pos: float = 0.0
        self.S_diff_neg: float = 0.0
        self._prev_e_cm: Optional[float] = None
        self._prev_e_diff: Optional[float] = None
        self._base_sum_cm: float = 0.0
        self._base_sum_diff: float = 0.0
        self._base_hat_cm: float = 0.0
        self._base_hat_diff: float = 0.0
        self.ewma_cm: float = 0.0
        self.ewma_diff: float = 0.0
        self.ewma_cm_alarm: bool = False
        self.ewma_diff_alarm: bool = False
        self.step_count: int = 0
        self.cm_alarm: bool = False
        self.diff_alarm: bool = False
        self.freeze_mhe: bool = False
        self.first_alarm_step: Optional[int] = None

    @staticmethod
    def _to_sequence_list(data: Any) -> List[np.ndarray]:
        if isinstance(data, np.ndarray):
            if data.ndim == 2:
                return [
                    np.asarray(row, dtype=np.float64).ravel()
                    for row in data
                    if row.size > 0
                ]
            flat = np.asarray(data, dtype=np.float64).ravel()
            return [flat] if flat.size > 0 else []
        if isinstance(data, (list, tuple)) and len(data) > 0:
            first = data[0]
            if isinstance(first, (np.ndarray, list, tuple)):
                seqs = [np.asarray(s, dtype=np.float64).ravel() for s in data]
                return [s for s in seqs if s.size > 0]
        flat = np.asarray(data, dtype=np.float64).ravel()
        return [flat] if flat.size > 0 else []

    @staticmethod
    def _fit_channel_ar1(
        seqs: Sequence[np.ndarray],
        *,
        ar1_prewhiten: bool,
        sigma_floor: float,
        rho_min: float = 0.0,
        rho_max: float = 0.95,
    ) -> Tuple[float, float, float]:
        if not seqs:
            return 0.0, max(float(sigma_floor), 1.0e-4), 0.0
        flat = np.concatenate(list(seqs), axis=0)
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            return 0.0, max(float(sigma_floor), 1.0e-4), 0.0

        mu = float(np.median(flat))
        if not ar1_prewhiten:
            mad = 1.4826 * float(np.median(np.abs(flat - mu)))
            sig = max(mad, float(np.std(flat)), float(sigma_floor), 1.0e-4)
            return mu, sig, 0.0

        prev_parts: List[np.ndarray] = []
        curr_parts: List[np.ndarray] = []
        for s in seqs:
            s_fin = s[np.isfinite(s)]
            if s_fin.size >= 2:
                e = s_fin - mu
                prev_parts.append(e[:-1])
                curr_parts.append(e[1:])

        if not prev_parts:
            mad = 1.4826 * float(np.median(np.abs(flat - mu)))
            sig = max(mad, float(np.std(flat)), float(sigma_floor), 1.0e-4)
            return mu, sig, 0.0

        e_prev = np.concatenate(prev_parts, axis=0)
        e_curr = np.concatenate(curr_parts, axis=0)
        denom = float(np.dot(e_prev, e_prev))
        if denom > 1.0e-12:
            rho_raw = float(np.dot(e_prev, e_curr) / denom)
        else:
            rho_raw = 0.0
        rho = float(np.clip(rho_raw, float(rho_min), float(rho_max)))

        whitened = e_curr - rho * e_prev
        w_med = float(np.median(whitened))
        mad_w = 1.4826 * float(np.median(np.abs(whitened - w_med)))
        std_w = float(np.std(whitened))
        sig_w = max(mad_w, std_w, float(sigma_floor), 1.0e-4)
        return mu, sig_w, rho

    @staticmethod
    def _fit_channel_random_effects(
        seqs: Sequence[np.ndarray],
        mu: float,
        sigma_w: float,
        rho: float,
    ) -> Tuple[float, float]:
        """Estimate between-scenario static bias std and within-scenario residual std via ANOVA."""
        within_vars: List[float] = []
        w_means: List[float] = []
        w_lens: List[int] = []
        for s in seqs:
            s_fin = s[np.isfinite(s)]
            if s_fin.size >= 4:
                within_vars.append(float(np.var(s_fin - float(np.mean(s_fin)), ddof=1)))
                e = s_fin - mu
                w = e[1:] - rho * e[:-1]
                w_means.append(float(np.mean(w)))
                w_lens.append(int(w.size))

        sigma_within = math.sqrt(
            max(float(np.mean(within_vars)) if within_vars else sigma_w ** 2, 1.0e-8)
        )
        if len(w_means) < 3:
            return 0.0, sigma_within

        mean_len = max(float(np.mean(w_lens)), 1.0)
        var_between_w = max(0.0, float(np.var(w_means, ddof=1)) - (sigma_w ** 2) / mean_len)
        sigma_between = math.sqrt(var_between_w) / max(1.0 - rho, 0.05)
        return float(sigma_between), float(sigma_within)

    def _causal_eb_baseline_step(
        self,
        raw_val: float,
        base_sum: float,
        base_hat: float,
        step_idx: int,
        sigma_between: float,
        sigma_within: float,
    ) -> Tuple[float, float, float]:
        """Strictly causal Empirical-Bayes static-offset centering (frozen after warmup)."""
        centered = raw_val - base_hat
        if step_idx < self.baseline_warmup_steps and sigma_between > 0.0 and self.baseline_eb_boost > 0.0:
            base_sum = base_sum + raw_val
            n = step_idx + 1
            sig_b_eff = self.baseline_eb_boost * sigma_between
            sb2 = sig_b_eff * sig_b_eff
            sw2 = max(sigma_within * sigma_within, 1.0e-12)
            weight = (n * sb2) / max(n * sb2 + sw2, 1.0e-12)
            cap = 4.5 * sigma_between
            base_hat = float(np.clip(weight * (base_sum / float(n)), -cap, cap))
        return centered, base_sum, base_hat

    def _calibrate_ewma_threshold(
        self,
        seqs: Sequence[np.ndarray],
        mu: float,
        sigma_w: float,
        rho: float,
        sigma_between: float = 0.0,
        sigma_within: float = 0.0,
        ewma_floor: float = 0.085,
    ) -> float:
        lam = self.ewma_lambda
        one_minus_lam = 1.0 - lam
        all_abs_z: List[float] = []
        sw_eff = sigma_within if sigma_within > 0.0 else sigma_w
        for s in seqs:
            s_fin = s[np.isfinite(s)]
            if s_fin.size == 0:
                continue
            z = 0.0
            b_sum = 0.0
            b_hat = 0.0
            for idx, val in enumerate(s_fin):
                raw_val = float(val) - mu
                e_val, b_sum, b_hat = self._causal_eb_baseline_step(
                    raw_val, b_sum, b_hat, idx, sigma_between, sw_eff
                )
                z = lam * e_val + one_minus_lam * z
                all_abs_z.append(abs(z))
        q_emp = float(np.quantile(all_abs_z, self.ewma_quantile)) if all_abs_z else 0.0
        sigma_e = sigma_w / math.sqrt(max(1.0 - rho ** 2, 1.0e-4))
        sigma_z = sigma_e * math.sqrt(
            (lam / (2.0 - lam))
            * ((1.0 + rho * one_minus_lam) / max(1.0 - rho * one_minus_lam, 1.0e-4))
        )
        return max(1.15 * q_emp, 3.35 * sigma_z, float(ewma_floor))

    def calibrate(
        self,
        r_cm_healthy: Any,
        r_diff_healthy: Any,
        sigma_floor: float = 0.02,
        rho_min: float = 0.0,
        rho_max: float = 0.95,
    ) -> "TwoLayerCUSUM":
        """Calibrate center, AR(1) lag-1 autocorrelation, whitened scale, random effects, and EWMA thresholds.

        Accepts either 1-D arrays or lists / 2-D arrays of per-scenario sequences so
        lag-1 autocorrelation, ANOVA between-scenario variance, and EWMA estimation
        never cross scenario boundaries.
        """
        cm_seqs = self._to_sequence_list(r_cm_healthy)
        df_seqs = self._to_sequence_list(r_diff_healthy)
        if cm_seqs:
            self.mu_cm, self.sigma_cm, self.rho_cm = self._fit_channel_ar1(
                cm_seqs,
                ar1_prewhiten=self.ar1_prewhiten,
                sigma_floor=float(sigma_floor),
                rho_min=float(rho_min),
                rho_max=float(rho_max),
            )
            self.sigma_between_cm, self.sigma_within_cm = self._fit_channel_random_effects(
                cm_seqs, self.mu_cm, self.sigma_cm, self.rho_cm
            )
            if self._user_ewma_thresh_cm is None:
                self.ewma_thresh_cm = self._calibrate_ewma_threshold(
                    cm_seqs,
                    self.mu_cm,
                    self.sigma_cm,
                    self.rho_cm,
                    sigma_between=self.sigma_between_cm,
                    sigma_within=self.sigma_within_cm,
                    ewma_floor=self.ewma_floor_cm,
                )
        if df_seqs:
            self.mu_diff, self.sigma_diff, self.rho_diff = self._fit_channel_ar1(
                df_seqs,
                ar1_prewhiten=self.ar1_prewhiten,
                sigma_floor=float(sigma_floor),
                rho_min=float(rho_min),
                rho_max=float(rho_max),
            )
            self.sigma_between_diff, self.sigma_within_diff = self._fit_channel_random_effects(
                df_seqs, self.mu_diff, self.sigma_diff, self.rho_diff
            )
            if self._user_ewma_thresh_diff is None:
                self.ewma_thresh_diff = self._calibrate_ewma_threshold(
                    df_seqs,
                    self.mu_diff,
                    self.sigma_diff,
                    self.rho_diff,
                    sigma_between=self.sigma_between_diff,
                    sigma_within=self.sigma_within_diff,
                    ewma_floor=self.ewma_floor_diff,
                )
        self.reset()
        return self

    def update(self, r_cm: float, r_diff: float) -> Dict[str, Any]:
        """Advance dual-timescale AR(1)-prewhitened CUSUM + EWMA statistics by one step."""
        raw_cm = float(r_cm) - self.mu_cm
        raw_diff = float(r_diff) - self.mu_diff

        e_cm, self._base_sum_cm, self._base_hat_cm = self._causal_eb_baseline_step(
            raw_cm,
            self._base_sum_cm,
            self._base_hat_cm,
            self.step_count,
            self.sigma_between_cm,
            self.sigma_within_cm,
        )
        e_diff, self._base_sum_diff, self._base_hat_diff = self._causal_eb_baseline_step(
            raw_diff,
            self._base_sum_diff,
            self._base_hat_diff,
            self.step_count,
            self.sigma_between_diff,
            self.sigma_within_diff,
        )

        if self.ar1_prewhiten:
            if self._prev_e_cm is None:
                scale0_cm = math.sqrt(max(1.0 - self.rho_cm * self.rho_cm, 1.0e-6))
                scale0_df = math.sqrt(max(1.0 - self.rho_diff * self.rho_diff, 1.0e-6))
                tilde_cm = scale0_cm * e_cm
                tilde_diff = scale0_df * e_diff
            else:
                tilde_cm = e_cm - self.rho_cm * self._prev_e_cm
                tilde_diff = e_diff - self.rho_diff * float(self._prev_e_diff or 0.0)
        else:
            tilde_cm = e_cm
            tilde_diff = e_diff

        self._prev_e_cm = e_cm
        self._prev_e_diff = e_diff

        z_cm = tilde_cm / self.sigma_cm
        z_diff = tilde_diff / self.sigma_diff
        if self.z_clip is not None:
            z_cm = max(-self.z_clip, min(self.z_clip, z_cm))
            z_diff = max(-self.z_clip, min(self.z_clip, z_diff))

        self.S_cm_pos = max(0.0, self.S_cm_pos + z_cm - self.k_slack)
        self.S_cm_neg = max(0.0, self.S_cm_neg - z_cm - self.k_slack)
        self.S_diff_pos = max(0.0, self.S_diff_pos + z_diff - self.k_slack)
        self.S_diff_neg = max(0.0, self.S_diff_neg - z_diff - self.k_slack)

        cm_now = max(self.S_cm_pos, self.S_cm_neg) > self.h_cm
        diff_now = max(self.S_diff_pos, self.S_diff_neg) > self.h_diff

        if self.enable_ewma:
            lam = self.ewma_lambda
            self.ewma_cm = lam * e_cm + (1.0 - lam) * self.ewma_cm
            self.ewma_diff = lam * e_diff + (1.0 - lam) * self.ewma_diff
            ewma_cm_now = abs(self.ewma_cm) > self.ewma_thresh_cm
            ewma_diff_now = abs(self.ewma_diff) > self.ewma_thresh_diff
            self.ewma_cm_alarm = self.ewma_cm_alarm or ewma_cm_now
            self.ewma_diff_alarm = self.ewma_diff_alarm or ewma_diff_now

        self.cm_alarm = self.cm_alarm or cm_now or self.ewma_cm_alarm
        self.diff_alarm = self.diff_alarm or diff_now or self.ewma_diff_alarm
        self.freeze_mhe = self.cm_alarm or self.diff_alarm
        if self.freeze_mhe and self.first_alarm_step is None:
            self.first_alarm_step = int(self.step_count)

        out = {
            "step": int(self.step_count),
            "e_tilde_cm": float(tilde_cm),
            "e_tilde_diff": float(tilde_diff),
            "z_cm": float(z_cm),
            "z_diff": float(z_diff),
            "S_cm_pos": float(self.S_cm_pos),
            "S_cm_neg": float(self.S_cm_neg),
            "S_diff_pos": float(self.S_diff_pos),
            "S_diff_neg": float(self.S_diff_neg),
            "ewma_cm": float(self.ewma_cm),
            "ewma_diff": float(self.ewma_diff),
            "ewma_cm_alarm": bool(self.ewma_cm_alarm),
            "ewma_diff_alarm": bool(self.ewma_diff_alarm),
            "cm_alarm": bool(self.cm_alarm),
            "diff_alarm": bool(self.diff_alarm),
            "freeze_mhe": bool(self.freeze_mhe),
        }
        self.step_count += 1
        return out

    def monitor_sequence(
        self,
        r_cm_seq: Sequence[float],
        r_diff_seq: Sequence[float],
    ) -> Dict[str, Any]:
        """Monitor a full innovation sequence and summarize alarm/freeze behavior."""
        self.reset()
        steps: List[Dict[str, Any]] = []
        max_s_cm = 0.0
        max_s_diff = 0.0
        max_ewma_cm = 0.0
        max_ewma_diff = 0.0
        for r_c, r_d in zip(r_cm_seq, r_diff_seq):
            rec = self.update(float(r_c), float(r_d))
            max_s_cm = max(max_s_cm, rec["S_cm_pos"], rec["S_cm_neg"])
            max_s_diff = max(max_s_diff, rec["S_diff_pos"], rec["S_diff_neg"])
            max_ewma_cm = max(max_ewma_cm, abs(rec["ewma_cm"]))
            max_ewma_diff = max(max_ewma_diff, abs(rec["ewma_diff"]))
            steps.append(rec)
        return {
            "cm_alarm": bool(self.cm_alarm),
            "diff_alarm": bool(self.diff_alarm),
            "ewma_cm_alarm": bool(self.ewma_cm_alarm),
            "ewma_diff_alarm": bool(self.ewma_diff_alarm),
            "freeze_mhe": bool(self.freeze_mhe),
            "first_alarm_step": self.first_alarm_step,
            "max_S_cm": float(max_s_cm),
            "max_S_diff": float(max_s_diff),
            "max_ewma_cm": float(max_ewma_cm),
            "max_ewma_diff": float(max_ewma_diff),
            "n_steps": int(len(steps)),
        }


def inject_synthetic_sensor_fault(
    X_hist: torch.Tensor,
    U_fut: torch.Tensor,
    P_obs: torch.Tensor,
    fault_type: str,
    start_step: int = 12,
    magnitude: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject a synthetic SCADA sensor fault without mutating input tensors."""
    xh = X_hist.clone()
    uf = U_fut.clone()
    po = P_obs.clone()
    ft = str(fault_type).strip().lower()

    h_len = int(po.shape[-2])
    u_len = int(uf.shape[-2])
    s_p = max(0, min(int(start_step), max(h_len - 1, 0)))
    s_u = max(0, min(int(start_step), max(u_len - 1, 0)))

    if ft == "step_meter_bias":
        bias_kg_s = 5.0 if magnitude is None else float(magnitude)
        uf[..., s_u:, 0] = uf[..., s_u:, 0] + bias_kg_s
    elif ft == "stuck_pressure":
        frozen_val = po[..., s_p : s_p + 1, 1]
        if magnitude is not None:
            offset_bar = float(magnitude)
        else:
            tail_spread = float(torch.max(torch.abs(po[..., s_p:, 1] - frozen_val)).item())
            offset_bar = 0.0 if tail_spread > 1.0e-4 else -0.5
        po[..., s_p:, 1] = frozen_val + offset_bar
    elif ft == "stuck_temperature":
        shift_k = -15.0 if magnitude is None else float(magnitude)
        t_in_frozen = uf[..., s_u : s_u + 1, 1] + shift_k
        t_out_frozen = uf[..., s_u : s_u + 1, 3]
        uf[..., s_u:, 1] = t_in_frozen
        uf[..., s_u:, 3] = t_out_frozen
    else:
        raise ValueError(
            f"Unsupported fault_type={fault_type!r}; expected one of "
            "('step_meter_bias', 'stuck_pressure', 'stuck_temperature')."
        )
    return xh, uf, po


# ---------------------------------------------------------------------------
# Frozen-Surrogate Differentiable float32 L-BFGS Online MHE Evaluator
# ---------------------------------------------------------------------------


class OnlineMHEEvaluator:
    """Strictly ``float32`` frozen-surrogate differentiable L-BFGS Moving Horizon Estimator."""

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        w_cm: float = 1.0,
        w_diff: float = 1.0,
        base_lambdas: Tuple[float, float, float] = (1.0e-2, 5.0e-2, 1.0e-2),
        kc_steady_lambda: float = 5.0,
        a_ref: float = 2.5e-9,
        theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
        theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
        window_hours: int = 48,
        max_iter: int = 20,
        line_search_fn: str = "strong_wolfe",
    ) -> None:
        self.model = unwrap_model(model).to(device=device, dtype=torch.float32)
        self.normalizer = normalizer
        self.device = device
        self.w_cm = float(w_cm)
        self.w_diff = float(w_diff)
        self.base_lambdas = tuple(float(x) for x in base_lambdas)
        self.kc_steady_lambda = float(kc_steady_lambda)
        self.a_ref = float(a_ref)
        self.window_hours = int(window_hours)
        self.max_iter = int(max_iter)
        self.line_search_fn = str(line_search_fn)

        # Freeze surrogate parameters immediately for online MHE inference
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        lo = [float(b[0]) for b in theta_bounds]
        hi = [float(b[1]) for b in theta_bounds]
        self.theta_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.theta_hi = torch.tensor(hi, dtype=torch.float32, device=device)
        self.theta_span = self.theta_hi - self.theta_lo
        self.default_prior = torch.tensor(
            [float(x) for x in theta_prior], dtype=torch.float32, device=device
        )

    def _theta_to_z(self, theta_phys: torch.Tensor) -> torch.Tensor:
        eps = 1.0e-4
        frac = ((theta_phys - self.theta_lo) / self.theta_span).clamp(eps, 1.0 - eps)
        return torch.log(frac / (1.0 - frac))

    def _z_to_theta(self, z: torch.Tensor) -> torch.Tensor:
        return self.theta_lo + self.theta_span * torch.sigmoid(z)

    @staticmethod
    def _ensure_batched(t: torch.Tensor, target_ndim: int, device: torch.device) -> torch.Tensor:
        out = t.detach().to(device=device, dtype=torch.float32)
        if out.ndim == target_ndim - 1:
            out = out.unsqueeze(0)
        if out.ndim != target_ndim:
            raise ValueError(
                f"Expected {target_ndim}D (or {target_ndim - 1}D) tensor, got shape {tuple(t.shape)}"
            )
        return out

    @staticmethod
    def _cm_and_diff(
        p_ends: torch.Tensor,
        p0_ends: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p0_bar = 0.5 * (p0_ends[:, 0:1] + p0_ends[:, 1:2])
        d_cm = 0.5 * (p_ends[:, :, 0] + p_ends[:, :, 1]) - p0_bar
        d_diff = p_ends[:, :, 0] - p_ends[:, :, 1]
        return d_cm, d_diff

    def estimate(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        P_obs: torch.Tensor,
        a_tau: float,
        theta_init: Optional[Sequence[float]] = None,
        theta_prior: Optional[Sequence[float]] = None,
        max_iter: Optional[int] = None,
        window_hours: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run frozen-surrogate strict ``float32`` L-BFGS (strong_wolfe) to estimate physical theta."""
        import time

        x_hist_b = self._ensure_batched(X_hist, 3, self.device)
        p0_b = self._ensure_batched(P_0_ends, 2, self.device)
        u_fut_b = self._ensure_batched(U_fut, 3, self.device)
        p_obs_b = self._ensure_batched(P_obs, 3, self.device)

        eff_window_h = self.window_hours if window_hours is None else int(window_hours)
        eff_max_iter = self.max_iter if max_iter is None else int(max_iter)

        h_eff = min(eff_window_h, int(p_obs_b.shape[1]), int(u_fut_b.shape[1]))
        p_obs_h = p_obs_b[:, :h_eff, :]
        d_cm_obs, d_diff_obs = self._cm_and_diff(p_obs_h, p0_b)

        prior_t = (
            torch.tensor([float(v) for v in theta_prior], dtype=torch.float32, device=self.device)
            if theta_prior is not None
            else self.default_prior.clone()
        )
        init_t = (
            torch.tensor([float(v) for v in theta_init], dtype=torch.float32, device=self.device)
            if theta_init is not None
            else prior_t.clone()
        )

        lambdas = excitation_map_weights(
            float(a_tau),
            base_lambdas=self.base_lambdas,
            kc_steady_lambda=self.kc_steady_lambda,
            a_ref=self.a_ref,
        )
        lam_t = torch.tensor(lambdas, dtype=torch.float32, device=self.device)

        x_hist_norm = self.normalizer.norm_x_hist(x_hist_b).float()
        u_fut_norm = self.normalizer.norm_u_fut(u_fut_b).float()

        self.model.eval()
        for p in self.model.parameters():
            if p.requires_grad:
                p.requires_grad_(False)

        z = self._theta_to_z(init_t).detach().clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [z],
            lr=1.0,
            max_iter=eff_max_iter,
            history_size=10,
            line_search_fn=self.line_search_fn,
        )

        loss_init: Optional[float] = None
        loss_final: float = float("inf")
        n_func_evals = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        with (
            torch.backends.cudnn.flags(enabled=False),
            torch.amp.autocast(device_type=self.device.type, enabled=False),
        ):

            def closure() -> torch.Tensor:
                nonlocal loss_init, loss_final, n_func_evals
                optimizer.zero_grad(set_to_none=True)
                theta_phys = self._z_to_theta(z)
                theta_batch = theta_phys.unsqueeze(0).expand(x_hist_norm.shape[0], -1)
                theta_norm = self.normalizer.norm_theta(theta_batch).float()

                preds = self.model(x_hist_norm, p0_b, u_fut_norm, theta_norm)
                p_pred_h = preds["P_ends_fut"][:, :h_eff, :].float()
                d_cm_pred, d_diff_pred = self._cm_and_diff(p_pred_h, p0_b)

                resid_cm = d_cm_pred - d_cm_obs
                resid_diff = d_diff_pred - d_diff_obs
                data_loss = torch.mean(
                    torch.sum(
                        self.w_cm * (resid_cm * resid_cm)
                        + self.w_diff * (resid_diff * resid_diff),
                        dim=1,
                    )
                )
                prior_loss = torch.sum(lam_t * ((theta_phys - prior_t) ** 2))
                total = data_loss + prior_loss

                total.backward()
                val_f = float(total.detach().item())
                if loss_init is None:
                    loss_init = val_f
                loss_final = val_f
                n_func_evals += 1
                return total

            optimizer.step(closure)

            with torch.no_grad():
                theta_hat_t = self._z_to_theta(z)
                theta_batch = theta_hat_t.unsqueeze(0).expand(x_hist_norm.shape[0], -1)
                theta_norm = self.normalizer.norm_theta(theta_batch).float()
                preds_final = self.model(x_hist_norm, p0_b, u_fut_norm, theta_norm)
                p_pred_h = preds_final["P_ends_fut"][:, :h_eff, :].float()
                d_cm_pred, d_diff_pred = self._cm_and_diff(p_pred_h, p0_b)
                r_cm = (d_cm_obs - d_cm_pred)[0].cpu().numpy().astype(np.float32)
                r_diff = (d_diff_obs - d_diff_pred)[0].cpu().numpy().astype(np.float32)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        opt_state = optimizer.state.get(z, {})
        n_iters = int(opt_state.get("n_iter", min(eff_max_iter, n_func_evals)))

        return {
            "theta_hat": theta_hat_t.detach().cpu().numpy().astype(np.float32),
            "loss_init": float(loss_init if loss_init is not None else loss_final),
            "loss_final": float(loss_final),
            "n_iters": int(n_iters),
            "n_func_evals": int(n_func_evals),
            "latency_ms": float(latency_ms),
            "lambdas": lambdas,
            "window_hours_used": int(h_eff),
            "innovations_cm": r_cm,
            "innovations_diff": r_diff,
        }

    @torch.no_grad()
    def predict_with_theta(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta_phys: Sequence[float],
    ) -> Dict[str, np.ndarray]:
        """Run frozen surrogate forward strictly in ``float32`` using estimated physical theta."""
        x_hist_b = self._ensure_batched(X_hist, 3, self.device)
        p0_b = self._ensure_batched(P_0_ends, 2, self.device)
        u_fut_b = self._ensure_batched(U_fut, 3, self.device)
        th_t = (
            torch.tensor([float(v) for v in theta_phys], dtype=torch.float32, device=self.device)
            .unsqueeze(0)
            .expand(x_hist_b.shape[0], -1)
        )

        self.model.eval()
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            preds = self.model(
                self.normalizer.norm_x_hist(x_hist_b).float(),
                p0_b,
                self.normalizer.norm_u_fut(u_fut_b).float(),
                self.normalizer.norm_theta(th_t).float(),
            )
        p_ends = preds["P_ends_fut"][0].detach().float().cpu().numpy().astype(np.float32)
        lp_raw = preds["linepack_kg"][0].detach().float().cpu().numpy().astype(np.float32)
        lp = lp_raw[:, 0] if (lp_raw.ndim == 2 and lp_raw.shape[-1] == 1) else lp_raw.ravel()
        return {"P_ends_pred": p_ends, "linepack_pred_kg": lp}


def _deterministic_scada_p_noise(
    scenario_id: str,
    t0_s: int,
    shape: Tuple[int, ...],
    sigma_p_bar: float = 0.03,
) -> np.ndarray:
    seed_bytes = hashlib.sha256(f"mhe_obs|{scenario_id}|{t0_s}".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "little") % (2**32 - 1)
    rng = np.random.default_rng(seed_int)
    return rng.normal(0.0, float(sigma_p_bar), size=shape).astype(np.float32)


def _compute_settling_time_t95_h(
    times_h: Sequence[float],
    theta_traj: np.ndarray,
    theta_true: np.ndarray,
    theta_prior: np.ndarray,
    theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
) -> Tuple[float, float, float]:
    t_arr = np.asarray(times_h, dtype=np.float64)
    if t_arr.size == 0:
        return (0.0, 0.0, 0.0)
    t_rel = t_arr - t_arr[0]
    horizon_h = float(t_rel[-1])
    out: List[float] = []
    for j in range(3):
        init_err = abs(float(theta_prior[j]) - float(theta_true[j]))
        span_tol = 0.05 * (float(theta_bounds[j][1]) - float(theta_bounds[j][0]))
        tol = max(0.05 * init_err, span_tol)
        errs = np.abs(theta_traj[:, j].astype(np.float64) - float(theta_true[j]))
        t95 = horizon_h
        for idx in range(len(errs)):
            if bool(np.all(errs[idx:] <= tol)):
                t95 = float(t_rel[idx])
                break
        out.append(t95)
    return (out[0], out[1], out[2])


def _load_split_windows_grouped_by_scenario(
    projection_dir: Path,
    split: str,
    max_scenarios: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    if not _split_has_shards(projection_dir, split):
        return {}
    loader = make_dataloader(
        Path(projection_dir),
        split,
        batch_size=128,
        shuffle=False,
        num_workers=0,
        buffer_size=1,
        seed=0,
        epoch=0,
        pin_memory=False,
    )
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    selected_sids: List[str] = []

    for batch in loader:
        bsz = len(batch["scenario_id"])
        for i in range(bsz):
            sid = str(batch["scenario_id"][i])
            if max_scenarios is not None and sid not in grouped:
                if len(selected_sids) >= int(max_scenarios):
                    continue
                selected_sids.append(sid)
            grouped.setdefault(sid, []).append(
                {
                    "scenario_id": sid,
                    "t0_s": int(batch["t0_s"][i].item()),
                    "window_class": str(batch["window_class"][i]),
                    "a_tau": float(batch["a_tau"][i].item()),
                    "X_hist": batch["X_hist"][i].clone(),
                    "P_0_ends": batch["P_0_ends"][i].clone(),
                    "U_fut": batch["U_fut"][i].clone(),
                    "P_ends_fut": batch["P_ends_fut"][i].clone(),
                    "linepack_kg": batch["linepack_kg"][i].clone(),
                    "theta": batch["theta"][i].clone(),
                }
            )

    for sid in list(grouped.keys()):
        grouped[sid].sort(key=lambda w: w["t0_s"])
    return grouped


def run_mhe_and_anomaly_benchmark(
    model: Any,
    projection_dir: Union[str, Path],
    normalizer: Any,
    device: torch.device,
    mhe_splits: Sequence[str] = ("ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot"),
    window_hours: int = 48,
    max_iter: int = 20,
    max_scenarios: Optional[int] = None,
    gate_c4_baselines: Optional[Mapping[str, Any]] = None,
    model_name: Optional[str] = None,
    calibrator_method: str = "M6_iukf",
    fallback_method: str = "M5",
) -> Dict[str, Any]:
    """Run strictly-causal rolling-horizon online MHE (``M6_iukf`` default, ``M5`` fallback) & dual-timescale CUSUM benchmark."""
    from .calibration_bench.calibrators import (
        DEFAULT_PRIOR_COV_DIAG,
        build_calibrator,
        normalize_method_id,
    )

    proj_dir = Path(projection_dir)
    raw_model = unwrap_model(model)
    base_arch = str(
        model_name
        or getattr(raw_model, "arch_name", None)
        or type(raw_model).__name__
    )
    mhe_model_name = f"{base_arch}_mhe"
    c4_ref = (
        dict(gate_c4_baselines)
        if gate_c4_baselines is not None
        else load_gate_c4_baselines(proj_dir)
    )

    eff_method = normalize_method_id(calibrator_method)
    eff_fallback = normalize_method_id(fallback_method) if fallback_method else None

    evaluator = OnlineMHEEvaluator(
        model=raw_model,
        normalizer=normalizer,
        device=device,
        w_cm=1.0,
        w_diff=1.0,
        base_lambdas=(1.0e-2, 5.0e-2, 1.0e-2),
        kc_steady_lambda=5.0,
        a_ref=2.5e-9,
        theta_bounds=THETA_BOUNDS,
        theta_prior=THETA_PRIOR_MEAN,
        window_hours=int(window_hours),
        max_iter=int(max_iter),
    )

    pvt_table = getattr(raw_model, "pvt_table", None)
    primary_cal = None
    fallback_cal = None
    if eff_method != "M0":
        prim_kw: Dict[str, Any] = {"window_hours": int(window_hours)}
        if eff_method not in ("M6", "M6_huber", "M6_iukf"):
            prim_kw["max_iter"] = int(max_iter)
        primary_cal = build_calibrator(
            eff_method, raw_model, normalizer, device, pvt_table=pvt_table, **prim_kw
        )
        if eff_fallback and eff_fallback != eff_method:
            fb_kw: Dict[str, Any] = {"window_hours": int(window_hours)}
            if eff_fallback not in ("M6", "M6_huber", "M6_iukf"):
                fb_kw["max_iter"] = min(int(max_iter), 10)
            fallback_cal = build_calibrator(
                eff_fallback, raw_model, normalizer, device, pvt_table=pvt_table, **fb_kw
            )

    calibrator_name = (
        primary_cal.name if primary_cal is not None else "lbfgs_baseline"
    )
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float32)
    prior_f64 = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior_f64 = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    split_summaries: Dict[str, Any] = {}
    metrics_by_split: Dict[str, Dict[str, Any]] = {}
    prediction_records: List[Dict[str, Any]] = []
    fault_probe_candidate: Optional[Dict[str, Any]] = None
    all_healthy_cm_seqs: List[np.ndarray] = []
    all_healthy_df_seqs: List[np.ndarray] = []

    print("=" * 78, flush=True)
    print(
        f" FROZEN-SURROGATE ONLINE CALIBRATION ({mhe_model_name}) | "
        f"method={eff_method} ({calibrator_name}, fallback={eff_fallback}) | W={window_hours}h",
        flush=True,
    )
    print("=" * 78, flush=True)

    def _run_one_update(
        *,
        x_hist: torch.Tensor,
        p0_ends: torch.Tensor,
        u_fut: torch.Tensor,
        p_obs: torch.Tensor,
        a_tau_val: float,
        theta_prev: np.ndarray,
        is_cold: bool,
        w_h: int,
    ) -> Dict[str, Any]:
        if primary_cal is None:
            return evaluator.estimate(
                X_hist=x_hist,
                P_0_ends=p0_ends,
                U_fut=u_fut,
                P_obs=p_obs,
                a_tau=a_tau_val,
                theta_init=prior_np if is_cold else theta_prev,
                theta_prior=prior_np,
                max_iter=int(max_iter),
                window_hours=int(w_h),
            )
        step_res = primary_cal.update(
            x_hist,
            p0_ends,
            u_fut,
            p_obs,
            float(a_tau_val),
            is_cold_start=bool(is_cold),
        )
        used_fb = False
        if (
            fallback_cal is not None
            and ((not step_res.converged) or (not bool(np.all(np.isfinite(step_res.theta_hat)))))
        ):
            step_res = fallback_cal.update(
                x_hist,
                p0_ends,
                u_fut,
                p_obs,
                float(a_tau_val),
                is_cold_start=bool(is_cold),
            )
            used_fb = True
            primary_cal.theta_curr = step_res.theta_hat.copy()
            primary_cal.cov_curr = step_res.theta_cov.copy()
        elif fallback_cal is not None:
            fallback_cal.theta_curr = step_res.theta_hat.copy()
            fallback_cal.cov_curr = step_res.theta_cov.copy()

        return {
            "theta_hat": np.asarray(step_res.theta_hat, dtype=np.float32).reshape(3),
            "latency_ms": float(step_res.wall_ms),
            "n_iters": int(step_res.n_iter),
            "innovations_cm": (
                np.asarray(step_res.innovations_cm, dtype=np.float32)
                if step_res.innovations_cm is not None
                else np.zeros((int(w_h),), dtype=np.float32)
            ),
            "innovations_diff": (
                np.asarray(step_res.innovations_diff, dtype=np.float32)
                if step_res.innovations_diff is not None
                else np.zeros((int(w_h),), dtype=np.float32)
            ),
            "used_fallback": bool(used_fb),
        }

    for sp in mhe_splits:
        sp_mhe_t0 = time.perf_counter()
        grouped = _load_split_windows_grouped_by_scenario(
            proj_dir, sp, max_scenarios=max_scenarios
        )
        if not grouped:
            continue
        n_scen_tot = len(grouped)
        print(
            f"[MHE {sp}] Running online {eff_method} ({calibrator_name}) across {n_scen_tot} scenario(s)...",
            flush=True,
        )

        final_errs: List[np.ndarray] = []
        all_errs: List[np.ndarray] = []
        t95_list: List[Tuple[float, float, float]] = []
        cold_lat_ms: List[float] = []
        warm_lat_ms: List[float] = []
        cold_iters: List[int] = []
        warm_iters: List[int] = []
        n_fallbacks = 0

        p_pred_sp: List[np.ndarray] = []
        p_true_sp: List[np.ndarray] = []
        lp_pred_sp: List[np.ndarray] = []
        lp_true_sp: List[np.ndarray] = []
        wc_sp: List[str] = []

        for scen_idx, (sid, origins) in enumerate(grouped.items(), start=1):
            theta_true = origins[0]["theta"].numpy().astype(np.float32)
            theta_curr = prior_np.copy()
            theta_traj: List[np.ndarray] = []
            times_h: List[float] = []
            did_cold_start = False
            if primary_cal is not None:
                primary_cal.reset(prior_f64, cov_prior_f64)
            if fallback_cal is not None:
                fallback_cal.reset(prior_f64, cov_prior_f64)

            for k, win_k in enumerate(origins):
                t0_k = int(win_k["t0_s"])
                times_h.append(t0_k / 3600.0)

                anc_idx: Optional[int] = None
                anc_h = 0
                for j in range(k):
                    dh = (t0_k - int(origins[j]["t0_s"])) // 3600
                    if 0 < dh <= int(window_hours) and dh > anc_h:
                        anc_h = int(dh)
                        anc_idx = j

                if anc_idx is not None:
                    win_anc = origins[anc_idx]
                    noise = _deterministic_scada_p_noise(
                        sid, int(win_anc["t0_s"]), (anc_h, 2), sigma_p_bar=0.03
                    )
                    p_obs_past = win_anc["P_ends_fut"][:anc_h, :] + torch.from_numpy(noise)
                    a_tau_past = max(float(origins[m]["a_tau"]) for m in range(anc_idx, k + 1))

                    is_cold = not did_cold_start
                    est = _run_one_update(
                        x_hist=win_anc["X_hist"],
                        p0_ends=win_anc["P_0_ends"],
                        u_fut=win_anc["U_fut"],
                        p_obs=p_obs_past,
                        a_tau_val=a_tau_past,
                        theta_prev=theta_curr,
                        is_cold=is_cold,
                        w_h=anc_h,
                    )
                    theta_curr = est["theta_hat"]
                    did_cold_start = True
                    if est.get("used_fallback"):
                        n_fallbacks += 1
                    if is_cold:
                        cold_lat_ms.append(est["latency_ms"])
                        cold_iters.append(est["n_iters"])
                    else:
                        warm_lat_ms.append(est["latency_ms"])
                        warm_iters.append(est["n_iters"])

                    all_healthy_cm_seqs.append(np.asarray(est["innovations_cm"], dtype=np.float64))
                    all_healthy_df_seqs.append(np.asarray(est["innovations_diff"], dtype=np.float64))

                    cand_score = (anc_h, a_tau_past)
                    if fault_probe_candidate is None or cand_score > fault_probe_candidate["score"]:
                        fault_probe_candidate = {
                            "score": cand_score,
                            "split": sp,
                            "scenario_id": sid,
                            "win_anc": win_anc,
                            "p_obs_clean": p_obs_past.clone(),
                            "anc_h": anc_h,
                            "a_tau": a_tau_past,
                            "theta_true": theta_true.copy(),
                            "theta_healthy": theta_curr.copy(),
                            "r_cm_healthy": est["innovations_cm"].copy(),
                            "r_diff_healthy": est["innovations_diff"].copy(),
                        }
                elif len(origins) == 1:
                    h_fb = min(int(window_hours), int(win_k["P_ends_fut"].shape[0]))
                    noise = _deterministic_scada_p_noise(sid, t0_k, (h_fb, 2), sigma_p_bar=0.03)
                    p_obs_fb = win_k["P_ends_fut"][:h_fb, :] + torch.from_numpy(noise)
                    est = _run_one_update(
                        x_hist=win_k["X_hist"],
                        p0_ends=win_k["P_0_ends"],
                        u_fut=win_k["U_fut"],
                        p_obs=p_obs_fb,
                        a_tau_val=float(win_k["a_tau"]),
                        theta_prev=prior_np,
                        is_cold=True,
                        w_h=h_fb,
                    )
                    theta_curr = est["theta_hat"]
                    did_cold_start = True
                    if est.get("used_fallback"):
                        n_fallbacks += 1
                    cold_lat_ms.append(est["latency_ms"])
                    cold_iters.append(est["n_iters"])
                    all_healthy_cm_seqs.append(np.asarray(est["innovations_cm"], dtype=np.float64))
                    all_healthy_df_seqs.append(np.asarray(est["innovations_diff"], dtype=np.float64))
                    if fault_probe_candidate is None:
                        fault_probe_candidate = {
                            "score": (h_fb, float(win_k["a_tau"])),
                            "split": sp,
                            "scenario_id": sid,
                            "win_anc": win_k,
                            "p_obs_clean": p_obs_fb.clone(),
                            "anc_h": h_fb,
                            "a_tau": float(win_k["a_tau"]),
                            "theta_true": theta_true.copy(),
                            "theta_healthy": theta_curr.copy(),
                            "r_cm_healthy": est["innovations_cm"].copy(),
                            "r_diff_healthy": est["innovations_diff"].copy(),
                        }

                theta_traj.append(theta_curr.copy())
                all_errs.append(theta_curr - theta_true)

                fc = evaluator.predict_with_theta(
                    win_k["X_hist"], win_k["P_0_ends"], win_k["U_fut"], theta_curr
                )
                p_pred_sp.append(fc["P_ends_pred"])
                p_true_sp.append(win_k["P_ends_fut"].numpy().astype(np.float32))
                lp_pred_sp.append(fc["linepack_pred_kg"])
                lp_true_sp.append(win_k["linepack_kg"].numpy().astype(np.float32).ravel())
                wc_sp.append(win_k["window_class"])

                prediction_records.append(
                    {
                        "scenario_id": sid,
                        "t0_s": int(t0_k),
                        "split": str(sp),
                        "window_class": str(win_k["window_class"]),
                        "model_name": mhe_model_name,
                        "P_ends_pred": fc["P_ends_pred"],
                        "linepack_pred_kg": fc["linepack_pred_kg"],
                        "alpha_eps_hat": float(theta_curr[0]),
                        "k_c_hat": float(theta_curr[1]),
                        "eps_drift_hat": float(theta_curr[2]),
                    }
                )

            final_errs.append(theta_curr - theta_true)
            t95_list.append(
                _compute_settling_time_t95_h(
                    times_h, np.stack(theta_traj, axis=0), theta_true, prior_np
                )
            )
            if scen_idx == 1 or scen_idx % 10 == 0 or scen_idx == n_scen_tot:
                cur_err_mat = np.stack(final_errs, axis=0).astype(np.float64)
                print(
                    f"[MHE {sp}] scenario {scen_idx:03d}/{n_scen_tot:03d} | "
                    f"alpha_mae={float(np.mean(np.abs(cur_err_mat[:, 0]))):.4f}, "
                    f"kc_mae={float(np.mean(np.abs(cur_err_mat[:, 1]))):.4f}, "
                    f"drift_mae={float(np.mean(np.abs(cur_err_mat[:, 2]))):.3f} kg/s | "
                    f"{time.perf_counter() - sp_mhe_t0:.1f}s",
                    flush=True,
                )

        final_err_mat = np.stack(final_errs, axis=0).astype(np.float64)
        all_err_mat = np.stack(all_errs, axis=0).astype(np.float64)
        t95_mat = np.asarray(t95_list, dtype=np.float64)

        sp_fc_metrics = compute_stratified_metrics(
            np.stack(p_pred_sp, axis=0),
            np.stack(p_true_sp, axis=0),
            np.stack(lp_pred_sp, axis=0),
            np.stack(lp_true_sp, axis=0),
            wc_sp,
        )
        metrics_by_split[sp] = sp_fc_metrics

        weym_rmse = (
            ((c4_ref.get(sp) or {}).get("baselines") or {})
            .get("causal_steady_weymouth", {})
            .get("overall", {})
            .get("rmse_bar")
        )
        mhe_rmse = (sp_fc_metrics.get("overall") or {}).get("rmse_bar")

        param_names = ("alpha_eps", "k_c", "eps_drift_kg_s")
        param_recovery: Dict[str, Dict[str, float]] = {}
        for j, pname in enumerate(param_names):
            param_recovery[pname] = {
                "final_mae": float(np.mean(np.abs(final_err_mat[:, j]))),
                "final_rmse": float(np.sqrt(np.mean(final_err_mat[:, j] ** 2))),
                "all_origin_mae": float(np.mean(np.abs(all_err_mat[:, j]))),
                "all_origin_rmse": float(np.sqrt(np.mean(all_err_mat[:, j] ** 2))),
                "t95_median_h": float(np.median(t95_mat[:, j])),
                "t95_mean_h": float(np.mean(t95_mat[:, j])),
            }

        split_summaries[sp] = {
            "n_scenarios": int(len(grouped)),
            "n_windows": int(len(wc_sp)),
            "parameter_recovery": param_recovery,
            "latency_ms": {
                "cold_start_mean": float(np.mean(cold_lat_ms)) if cold_lat_ms else 0.0,
                "cold_start_p95": float(np.percentile(cold_lat_ms, 95.0)) if cold_lat_ms else 0.0,
                "warm_start_mean": float(np.mean(warm_lat_ms)) if warm_lat_ms else 0.0,
                "warm_start_p95": float(np.percentile(warm_lat_ms, 95.0)) if warm_lat_ms else 0.0,
            },
            "lbfgs_iterations": {
                "cold_start_mean": float(np.mean(cold_iters)) if cold_iters else 0.0,
                "warm_start_mean": float(np.mean(warm_iters)) if warm_iters else 0.0,
            },
            "calibrator_method": eff_method,
            "calibrator_name": calibrator_name,
            "fallback_count": int(n_fallbacks),
            "forecast_168h_rmse_bar": float(mhe_rmse) if mhe_rmse is not None else None,
            "causal_steady_weymouth_rmse_bar": float(weym_rmse) if weym_rmse is not None else None,
            "forecast_metrics": sp_fc_metrics,
        }

        print(
            f"[{sp}] scenarios={len(grouped)} | "
            f"alpha MAE={param_recovery['alpha_eps']['final_mae']:.4f}, "
            f"k_c MAE={param_recovery['k_c']['final_mae']:.4f}, "
            f"drift MAE={param_recovery['eps_drift_kg_s']['final_mae']:.3f} kg/s | "
            f"cold={split_summaries[sp]['latency_ms']['cold_start_mean']:.1f}ms | "
            f"warm={split_summaries[sp]['latency_ms']['warm_start_mean']:.1f}ms | "
            f"168h RMSE={mhe_rmse if mhe_rmse is not None else float('nan'):.4f} bar "
            f"vs Weymouth={weym_rmse if weym_rmse is not None else float('nan'):.4f} bar",
            flush=True,
        )

    # Synthetic Sensor-Fault Injection & AR(1)-Prewhitened Two-Layer CUSUM Verification
    anomaly_results: Dict[str, Any] = {}
    if fault_probe_candidate is not None:
        win_anc = fault_probe_candidate["win_anc"]
        p_obs_clean = fault_probe_candidate["p_obs_clean"]
        anc_h = int(fault_probe_candidate["anc_h"])
        a_tau_f = float(fault_probe_candidate["a_tau"])
        theta_true_f = fault_probe_candidate["theta_true"]
        theta_healthy = fault_probe_candidate["theta_healthy"]
        start_step = max(2, min(12, max(anc_h // 3, 2)))

        cusum = TwoLayerCUSUM(
            k_slack=0.75,
            h_cm=6.75,
            h_diff=6.75,
            ar1_prewhiten=True,
            enable_ewma=True,
            ewma_lambda=0.08,
        ).calibrate(
            all_healthy_cm_seqs if all_healthy_cm_seqs else fault_probe_candidate["r_cm_healthy"],
            all_healthy_df_seqs if all_healthy_df_seqs else fault_probe_candidate["r_diff_healthy"],
            sigma_floor=0.02,
        )
        healthy_mon = cusum.monitor_sequence(
            fault_probe_candidate["r_cm_healthy"],
            fault_probe_candidate["r_diff_healthy"],
        )
        anomaly_results["probe_scenario_id"] = fault_probe_candidate["scenario_id"]
        anomaly_results["probe_split"] = fault_probe_candidate["split"]
        anomaly_results["start_step"] = int(start_step)
        anomaly_results["cusum_ar1_rho"] = {
            "rho_cm": float(cusum.rho_cm),
            "rho_diff": float(cusum.rho_diff),
            "sigma_cm": float(cusum.sigma_cm),
            "sigma_diff": float(cusum.sigma_diff),
        }
        anomaly_results["healthy_baseline"] = healthy_mon
        anomaly_results["faults"] = {}

        frozen_err_l2 = float(np.linalg.norm(theta_healthy - theta_true_f))
        for ftype in ("step_meter_bias", "stuck_pressure", "stuck_temperature"):
            xh_f, uf_f, po_f = inject_synthetic_sensor_fault(
                win_anc["X_hist"],
                win_anc["U_fut"],
                p_obs_clean,
                fault_type=ftype,
                start_step=start_step,
            )
            fc_healthy = evaluator.predict_with_theta(
                xh_f, win_anc["P_0_ends"], uf_f, theta_healthy
            )
            p_pred_h_t = torch.from_numpy(fc_healthy["P_ends_pred"][:anc_h]).unsqueeze(0).to(device)
            p0_t = win_anc["P_0_ends"].unsqueeze(0).to(device)
            po_t = po_f[:anc_h].unsqueeze(0).to(device)
            d_cm_p, d_df_p = evaluator._cm_and_diff(p_pred_h_t, p0_t)
            d_cm_o, d_df_o = evaluator._cm_and_diff(po_t, p0_t)
            r_cm_f = (d_cm_o - d_cm_p)[0].cpu().numpy()
            r_df_f = (d_df_o - d_df_p)[0].cpu().numpy()

            mon = cusum.monitor_sequence(r_cm_f, r_df_f)

            if primary_cal is not None:
                primary_cal.reset(theta_healthy.astype(np.float64), cov_prior_f64)
            shadow_est = _run_one_update(
                x_hist=xh_f,
                p0_ends=win_anc["P_0_ends"],
                u_fut=uf_f,
                p_obs=po_f,
                a_tau_val=a_tau_f,
                theta_prev=theta_healthy,
                is_cold=False,
                w_h=anc_h,
            )
            theta_shadow = shadow_est["theta_hat"]
            shadow_err_l2 = float(np.linalg.norm(theta_shadow - theta_true_f))
            shadow_drift_l2 = float(np.linalg.norm(theta_shadow - theta_healthy))

            anomaly_results["faults"][ftype] = {
                **mon,
                "frozen_theta_err_l2": frozen_err_l2,
                "shadow_theta_err_l2": shadow_err_l2,
                "shadow_drift_from_frozen_l2": shadow_drift_l2,
                "theta_frozen": [float(v) for v in theta_healthy],
                "theta_shadow": [float(v) for v in theta_shadow],
            }
            print(
                f"  [CUSUM {ftype:<18}] cm_alarm={mon['cm_alarm']} | diff_alarm={mon['diff_alarm']} | "
                f"freeze={mon['freeze_mhe']} (step={mon['first_alarm_step']}) | "
                f"max_S_cm={mon['max_S_cm']:.2f}, max_S_diff={mon['max_S_diff']:.2f}"
            )

    return {
        "model_name": mhe_model_name,
        "base_model_name": base_arch,
        "calibrator_method": eff_method,
        "calibrator_name": calibrator_name,
        "fallback_method": eff_fallback,
        "window_hours": int(window_hours),
        "max_iter": int(max_iter),
        "splits": split_summaries,
        "metrics_by_split": metrics_by_split,
        "anomaly_isolation": anomaly_results,
        "prediction_records": prediction_records,
    }


# ---------------------------------------------------------------------------
# Parquet Export (`sml-predictions-eval-v4.1`) & `eval_scorecard.json`
# ---------------------------------------------------------------------------


def _inline_fsl_float32(arr: np.ndarray, list_size: int) -> pa.Array:
    """Zero-copy FixedSizeList<float32>[list_size] Arrow builder matching locked schema."""
    contig = np.ascontiguousarray(arr, dtype=np.float32)
    n_rows = int(contig.shape[0])
    flat = contig.reshape(-1)
    if flat.size != n_rows * int(list_size):
        raise ValueError(
            f"Array size {flat.size} does not match n_rows ({n_rows}) * list_size ({list_size})."
        )
    child = pa.Array.from_buffers(pa.float32(), flat.size, [None, pa.py_buffer(flat)])
    fsl = pa.FixedSizeListArray.from_arrays(child, int(list_size))
    return fsl.cast(pa.list_(pa.field("element", pa.float32()), int(list_size)))


def collect_prediction_records(
    five_split_results: Mapping[str, Any],
    mhe_results: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Flatten 5-split amortized predictions + optional online MHE predictions into export rows."""
    records: List[Dict[str, Any]] = []
    pre_flat = five_split_results.get("prediction_records")
    if isinstance(pre_flat, list) and pre_flat:
        records.extend(dict(r) for r in pre_flat)
    else:
        model_name = str(five_split_results.get("model_name") or "pi_gru")
        preds_by_split = five_split_results.get("predictions_by_split") or {}
        for sp, bundle in preds_by_split.items():
            if not bundle:
                continue
            sids = bundle.get("scenario_id") or []
            t0s = np.asarray(bundle.get("t0_s"), dtype=np.int32).ravel()
            wcs = bundle.get("window_class") or []
            p_preds = np.asarray(bundle.get("P_ends_pred"), dtype=np.float32)
            lp_preds = np.asarray(bundle.get("linepack_pred_kg"), dtype=np.float32)
            for i in range(len(sids)):
                records.append(
                    {
                        "scenario_id": str(sids[i]),
                        "t0_s": int(t0s[i]),
                        "split": str(sp),
                        "window_class": str(wcs[i]),
                        "model_name": model_name,
                        "P_ends_pred": p_preds[i],
                        "linepack_pred_kg": lp_preds[i],
                        "alpha_eps_hat": None,
                        "k_c_hat": None,
                        "eps_drift_hat": None,
                    }
                )

    if mhe_results and mhe_results.get("prediction_records"):
        records.extend(dict(r) for r in mhe_results["prediction_records"])

    return records


def export_predictions_eval_parquet(
    records: Sequence[Mapping[str, Any]],
    out_path: Union[str, Path],
) -> Path:
    """Atomically write ``predictions_eval.parquet`` matching ``sml-predictions-eval-v4.1``."""
    if not records:
        raise ValueError("Cannot export predictions_eval.parquet with zero prediction records.")

    n_rows = len(records)
    sids: List[str] = []
    t0s = np.empty(n_rows, dtype=np.int32)
    splits: List[str] = []
    wcs: List[str] = []
    mnames: List[str] = []
    p_mat = np.empty((n_rows, FORECAST_LF_EXPORT * 2), dtype=np.float32)
    lp_mat = np.empty((n_rows, FORECAST_LF_EXPORT), dtype=np.float32)
    alphas: List[Optional[float]] = []
    kcs: List[Optional[float]] = []
    drifts: List[Optional[float]] = []

    seen_full_keys: set[Tuple[str, str, str, int]] = set()
    seen_model_keys: set[Tuple[str, str, int]] = set()

    for idx, rec in enumerate(records):
        sid = str(rec["scenario_id"])
        t0 = int(rec["t0_s"])
        sp = str(rec["split"])
        wc = str(rec["window_class"])
        mn = str(rec["model_name"])

        full_key = (mn, sp, sid, t0)
        if full_key in seen_full_keys:
            raise ValueError(
                f"Duplicate prediction record detected for (model_name, split, scenario_id, t0_s)={full_key}"
            )
        seen_full_keys.add(full_key)

        mk = (mn, sid, t0)
        if mk in seen_model_keys:
            raise ValueError(
                f"Duplicate (model_name, scenario_id, t0_s)={mk} would collide in eda_studio Tab 5 lookup; "
                "use distinct model_name values (e.g. pi_gru vs pi_gru_mhe)."
            )
        seen_model_keys.add(mk)

        p_arr = np.asarray(rec["P_ends_pred"], dtype=np.float32)
        if p_arr.shape == (FORECAST_LF_EXPORT, 2):
            p_flat = p_arr.reshape(FORECAST_LF_EXPORT * 2)
        elif p_arr.shape == (FORECAST_LF_EXPORT * 2,):
            p_flat = p_arr
        else:
            raise ValueError(
                f"Invalid P_ends_pred shape {p_arr.shape} at row {idx}; expected (168, 2) or (336,)."
            )

        lp_arr = np.asarray(rec["linepack_pred_kg"], dtype=np.float32).reshape(-1)
        if lp_arr.shape != (FORECAST_LF_EXPORT,):
            raise ValueError(
                f"Invalid linepack_pred_kg shape {lp_arr.shape} at row {idx}; expected (168,)."
            )

        sids.append(sid)
        t0s[idx] = t0
        splits.append(sp)
        wcs.append(wc)
        mnames.append(mn)
        p_mat[idx] = p_flat
        lp_mat[idx] = lp_arr

        def _opt_f32(val: Any) -> Optional[float]:
            if val is None:
                return None
            vf = float(val)
            return vf if np.isfinite(vf) else None

        alphas.append(_opt_f32(rec.get("alpha_eps_hat")))
        kcs.append(_opt_f32(rec.get("k_c_hat")))
        drifts.append(_opt_f32(rec.get("eps_drift_hat")))

    if not bool(np.all(np.isfinite(p_mat))):
        raise ValueError("Non-finite values detected in P_ends_pred; refusing to export.")
    if not bool(np.all(np.isfinite(lp_mat))):
        raise ValueError("Non-finite values detected in linepack_pred_kg; refusing to export.")

    table = pa.Table.from_arrays(
        [
            pa.array(sids, type=pa.string()),
            pa.array(t0s, type=pa.int32()),
            pa.array(splits, type=pa.string()),
            pa.array(wcs, type=pa.string()),
            pa.array(mnames, type=pa.string()),
            _inline_fsl_float32(p_mat, FORECAST_LF_EXPORT * 2),
            _inline_fsl_float32(lp_mat, FORECAST_LF_EXPORT),
            pa.array(alphas, type=pa.float32()),
            pa.array(kcs, type=pa.float32()),
            pa.array(drifts, type=pa.float32()),
        ],
        schema=PREDICTIONS_EVAL_SCHEMA,
    )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(
            table,
            tmp_path,
            compression="zstd",
            compression_level=3,
            row_group_size=512,
            use_dictionary=["scenario_id", "split", "window_class", "model_name"],
        )
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    # Immediate round-trip schema, metadata, and finiteness verification
    pf = pq.ParquetFile(dest, memory_map=False)
    if not pf.schema_arrow.equals(PREDICTIONS_EVAL_SCHEMA, check_metadata=True):
        raise AssertionError(
            f"Exported schema mismatch!\nGot:\n{pf.schema_arrow}\nExpected:\n{PREDICTIONS_EVAL_SCHEMA}"
        )
    rt = pq.read_table(dest, columns=["split", "model_name", "P_ends_pred", "linepack_pred_kg"])
    if int(rt.num_rows) != n_rows:
        raise AssertionError(f"Round-trip row count mismatch: {rt.num_rows} != {n_rows}")

    p_rt = rt["P_ends_pred"].combine_chunks().values.to_numpy(zero_copy_only=False)
    lp_rt = rt["linepack_pred_kg"].combine_chunks().values.to_numpy(zero_copy_only=False)
    if not (bool(np.all(np.isfinite(p_rt))) and bool(np.all(np.isfinite(lp_rt)))):
        raise AssertionError("Round-trip readback found non-finite tensor values!")

    size_mib = dest.stat().st_size / (1024.0**2)
    unique_models = sorted(set(rt["model_name"].to_pylist()))
    unique_splits = sorted(set(rt["split"].to_pylist()))
    print(
        f"[EXPORTED] {dest} | rows={n_rows:,} | models={unique_models} | "
        f"splits={len(unique_splits)} ({unique_splits}) | size={size_mib:.2f} MiB | "
        "schema=sml-predictions-eval-v4.1 VERIFIED"
    )
    return dest


def build_and_export_eval_scorecard(
    five_split_results: Mapping[str, Any],
    mhe_results: Optional[Mapping[str, Any]],
    gate_c4_baselines: Optional[Mapping[str, Any]],
    config: Mapping[str, Any],
    out_path: Union[str, Path],
) -> Dict[str, Any]:
    """Emit Gate C.4-compatible ``eval_scorecard.json`` + MHE & summary bundle."""
    base_model = str(five_split_results.get("model_name") or config.get("ACTIVE_ARCH", "pi_gru"))
    mhe_model = str((mhe_results or {}).get("model_name") or f"{base_model}_mhe")
    five_metrics = five_split_results.get("metrics_by_split") or {}
    mhe_metrics = (mhe_results or {}).get("metrics_by_split") or {}
    c4_ref = dict(gate_c4_baselines or five_split_results.get("gate_c4_baselines") or {})

    all_splits: List[str] = list(
        dict.fromkeys(
            [
                *ALL_EVAL_SPLITS,
                *list(five_metrics.keys()),
                *list(mhe_metrics.keys()),
                *list(c4_ref.keys()),
            ]
        )
    )

    def _populated_buckets(m_map: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            str(cls_k): dict(cls_v)
            for cls_k, cls_v in m_map.items()
            if isinstance(cls_v, Mapping) and int(cls_v.get("n_windows") or 0) > 0
        }

    splits_section: Dict[str, Any] = {}
    for sp in all_splits:
        baselines_entry: Dict[str, Any] = {}
        c4_sp = c4_ref.get(sp) or {}
        c4_bmap = c4_sp.get("baselines") or {}
        for bname, bval in c4_bmap.items():
            baselines_entry[str(bname)] = bval

        if sp in five_metrics:
            pop_five = _populated_buckets(five_metrics[sp])
            if pop_five:
                baselines_entry[base_model] = pop_five
        if sp in mhe_metrics:
            pop_mhe = _populated_buckets(mhe_metrics[sp])
            if pop_mhe:
                baselines_entry[mhe_model] = pop_mhe

        if not baselines_entry:
            continue

        ref_m = five_metrics.get(sp) or mhe_metrics.get(sp) or {}
        n_win = int((ref_m.get("overall") or {}).get("n_windows") or c4_sp.get("n_windows") or 0)
        wc_counts = {
            cls_name: int((ref_m.get(cls_name) or {}).get("n_windows") or 0)
            for cls_name in WINDOW_CLASSES
        }
        if sum(wc_counts.values()) == 0 and isinstance(c4_sp.get("window_class_counts"), Mapping):
            wc_counts = {str(k): int(v) for k, v in c4_sp["window_class_counts"].items()}

        splits_section[sp] = {
            "n_windows": n_win,
            "window_class_counts": wc_counts,
            "baselines": baselines_entry,
        }

    mhe_compact = None
    if mhe_results:
        mhe_compact = {
            "model_name": mhe_model,
            "base_model_name": base_model,
            "calibrator_method": mhe_results.get("calibrator_method", "M6_iukf"),
            "calibrator_name": mhe_results.get(
                "calibrator_name", "ukf_iterated_huber_sigma_point"
            ),
            "fallback_method": mhe_results.get("fallback_method", "M5"),
            "window_hours": mhe_results.get("window_hours"),
            "max_iter": mhe_results.get("max_iter"),
            "splits": {
                sp: {k: v for k, v in sv.items() if k != "forecast_metrics"}
                for sp, sv in (mhe_results.get("splits") or {}).items()
            },
            "anomaly_isolation": mhe_results.get("anomaly_isolation"),
        }

    run_id = str(config.get("RUN_ID") or config.get("STUDY_TAG") or base_model)
    scorecard_payload: Dict[str, Any] = {
        "schema_version": "sml-eval-scorecard-v2.3",
        "spec_id": "SPEC-PIPETWIN-V2.3-FINAL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "active_arch": str(config.get("ACTIVE_ARCH", base_model)),
        "projection_tag": str(config.get("PROJECTION_TAG", "proj_1h_lh13_lf168_modal_scada")),
        "eos_loss_mode": str(config.get("EOS_LOSS_MODE", "relative_m0")),
        "eos_rel_tol": float(config.get("EOS_REL_TOL", 0.02)),
        "cadence_s": 3600,
        "models_exported": [
            m for m in (base_model, mhe_model if mhe_metrics else None) if m is not None
        ],
        "splits": splits_section,
        "mhe_benchmark": mhe_compact,
        "gate_c4_reference": c4_ref,
    }

    dest = save_json_atomic(Path(out_path), scorecard_payload)
    print(f"[EXPORTED] {dest} (Gate C.4 split x window_class scorecard)")
    return scorecard_payload


# ---------------------------------------------------------------------------
# Top-Level Kaggle Stage-B Kernel Entry Point (`run_stage_b_kernel`)
# ---------------------------------------------------------------------------


def _extract_rmse(metrics_map: Mapping[str, Any], split: str) -> Optional[float]:
    val = ((metrics_map.get(split) or {}).get("overall") or {}).get("rmse_bar")
    return float(val) if isinstance(val, (int, float)) and np.isfinite(float(val)) else None


def _extract_weymouth_rmse(gate_c4: Mapping[str, Any], split: str) -> Optional[float]:
    val = (
        ((gate_c4.get(split) or {}).get("baselines") or {})
        .get("causal_steady_weymouth", {})
        .get("overall", {})
        .get("rmse_bar")
    )
    return float(val) if isinstance(val, (int, float)) and np.isfinite(float(val)) else None


def _resolve_stage_b_fresh_start(
    arch_norm: str,
    *,
    fresh_start: Optional[bool],
    hparams: Optional[Mapping[str, Any]],
    fallback_hparams_path: Optional[Union[str, Path]],
) -> bool:
    """Resolve Stage-B ``fresh_start`` priority: arg > env > explicit hparams > locked JSON > False."""
    if fresh_start is not None:
        return bool(fresh_start)
    env_raw = os.environ.get("PIPETWIN_FRESH_START", "").strip().lower()
    if env_raw:
        return env_raw in ("1", "true", "yes", "on")
    if isinstance(hparams, Mapping) and "fresh_start" in hparams:
        return bool(hparams["fresh_start"])
    if hparams is None:
        candidates: List[Path] = []
        if fallback_hparams_path is not None:
            candidates.append(Path(fallback_hparams_path))
        candidates.append(
            Path(__file__).resolve().parent / "configs" / f"best_hparams_{arch_norm}.json"
        )
        for fp in candidates:
            if fp.is_file():
                try:
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping):
                        if "fresh_start" in doc:
                            return bool(doc["fresh_start"])
                        sub_hp = doc.get("hparams")
                        if isinstance(sub_hp, Mapping) and "fresh_start" in sub_hp:
                            return bool(sub_hp["fresh_start"])
                except Exception:
                    pass
                break
    return False


def run_stage_b_kernel(
    arch: str,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    work_dir: Optional[Union[str, Path]] = None,
    projection_tag: Optional[str] = None,
    input_root: Optional[Union[str, Path]] = None,
    hparams: Optional[Mapping[str, Any]] = None,
    fallback_hparams_path: Optional[Union[str, Path]] = None,
    stage_b_epochs: Optional[int] = None,
    patience: Optional[int] = None,
    e_start: Optional[int] = None,
    e_ramp: Optional[int] = None,
    batch_size: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    seed: Optional[int] = None,
    max_session_hours: Optional[float] = None,
    max_train_steps: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    max_eval_batches: Optional[int] = None,
    run_mhe: Optional[bool] = None,
    mhe_splits: Optional[Sequence[str]] = None,
    mhe_window_hours: Optional[int] = None,
    mhe_max_iter: Optional[int] = None,
    mhe_max_scenarios: Optional[int] = None,
    mhe_calibrator: Optional[str] = None,
    use_ddp: Optional[bool] = None,
    ddp_world_size: Optional[int] = None,
    fresh_start: Optional[bool] = None,
    allow_cpu_fallback: Optional[bool] = None,
    enable_mirror: Optional[bool] = None,
    enable_telemetry: Optional[bool] = None,
    telemetry_every_n_epochs: Optional[int] = None,
    mirror_every_n_epochs: Optional[int] = None,
    kernel_slug: Optional[str] = None,
    session_start: Optional[float] = None,
    exit_on_watchdog: bool = True,
) -> Dict[str, Any]:
    """Top-level entry point for the 4 Kaggle ``train_<arch>`` Stage-B kernels.

    Orchestrates:
      1. Dual-layer persistence restore (Layer-1 ``kernel_sources`` + Layer-2 ``ArtifactMirror``).
      2. Projection discovery & ``TorchPVTTable`` ``m0_eos`` parity gate (< 1e-4).
      3. Stage-B full training (100% train, DDP on 2x T4, FP16 AMP, 10.5 h watchdog).
      4. 5-split evaluation vs. Gate C.4 ``causal_steady_weymouth``.
      5. Frozen-surrogate ``float32`` L-BFGS MHE & ``TwoLayerCUSUM`` anomaly benchmark.
      6. Export of ``predictions_eval.parquet`` & ``eval_scorecard.json``.
      7. Final ``ArtifactMirror.sync()`` & ``COMPLETED`` webhook alert.
    """
    arch_norm = normalize_arch(arch)
    arch_slug = arch_to_slug(arch_norm)
    eff_work_dir = resolve_default_work_dir(work_dir)
    runs_dir = resolve_runs_dir(eff_work_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    eff_input_root = Path(
        input_root
        if input_root is not None
        else _env_str("PIPETWIN_INPUT_ROOT", "/kaggle/input")
    )
    eff_slug = (
        kernel_slug
        if kernel_slug is not None
        else _env_str("PIPETWIN_KERNEL_SLUG", f"pipetwin-v4-1-train-{arch_slug}")
    )
    eff_proj_tag = (
        projection_tag
        if projection_tag is not None
        else _env_str("PIPETWIN_PROJECTION_TAG", "proj_1h_lh13_lf168_modal_scada")
    )
    eff_max_hours = (
        float(max_session_hours)
        if max_session_hours is not None
        else _env_float("PIPETWIN_MAX_SESSION_HOURS", DEFAULT_MAX_SESSION_HOURS)
    )
    eff_allow_cpu = (
        bool(allow_cpu_fallback)
        if allow_cpu_fallback is not None
        else _env_bool("PIPETWIN_ALLOW_CPU_FALLBACK", not is_kaggle_env())
    )
    eff_enable_mirror = (
        bool(enable_mirror)
        if enable_mirror is not None
        else _env_bool("PIPETWIN_ENABLE_MIRROR", True)
    )
    eff_enable_telemetry = (
        bool(enable_telemetry)
        if enable_telemetry is not None
        else _env_bool("PIPETWIN_ENABLE_TELEMETRY", True)
    )
    eff_fresh_start = _resolve_stage_b_fresh_start(
        arch_norm,
        fresh_start=fresh_start,
        hparams=hparams,
        fallback_hparams_path=fallback_hparams_path,
    )

    watchdog = WatchdogTimer(max_hours=eff_max_hours, start_time=session_start)
    telemetry = TelemetryNotifier(enabled=eff_enable_telemetry)

    try:
        restore_info = restore_dual_layer(
            arch=arch_norm,
            work_dir=eff_work_dir,
            input_root=eff_input_root,
            kernel_slug=eff_slug,
            enable_mirror=eff_enable_mirror,
            fresh_start=eff_fresh_start,
        )
        mirror: ArtifactMirror = restore_info["mirror"]

        assets = discover_projection_assets(
            data_root=data_dir,
            projection_tag=eff_proj_tag,
            input_root=eff_input_root,
            require_all_splits=False,
        )

        eff_epochs = (
            int(stage_b_epochs)
            if stage_b_epochs is not None
            else _env_int("PIPETWIN_STAGE_B_EPOCHS", 80)
        )
        eff_patience = (
            int(patience)
            if patience is not None
            else _env_int("PIPETWIN_EARLY_STOP_PATIENCE", 12)
        )
        eff_batch = (
            int(batch_size)
            if batch_size is not None
            else _env_int("PIPETWIN_BATCH_SIZE", 256 if torch.cuda.is_available() else 128)
        )
        eff_eval_batch = (
            int(eval_batch_size)
            if eval_batch_size is not None
            else _env_int("PIPETWIN_EVAL_BATCH_SIZE", max(eff_batch, 256))
        )
        eff_num_workers = (
            int(num_workers)
            if num_workers is not None
            else _env_int("PIPETWIN_NUM_WORKERS", 2 if torch.cuda.is_available() else 0)
        )
        eff_run_mhe = (
            bool(run_mhe) if run_mhe is not None else _env_bool("PIPETWIN_RUN_MHE", True)
        )
        eff_mhe_window_h = (
            int(mhe_window_hours)
            if mhe_window_hours is not None
            else _env_int("PIPETWIN_MHE_WINDOW_HOURS", 48)
        )
        eff_mhe_max_iter = (
            int(mhe_max_iter)
            if mhe_max_iter is not None
            else _env_int("PIPETWIN_MHE_MAX_ITER", 20)
        )
        eff_mhe_max_scen = (
            mhe_max_scenarios
            if mhe_max_scenarios is not None
            else _env_opt_int("PIPETWIN_MHE_MAX_SCENARIOS", None)
        )
        eff_mhe_calibrator = (
            str(mhe_calibrator)
            if mhe_calibrator is not None
            else _env_str("PIPETWIN_MHE_CALIBRATOR", "M6_iukf")
        )
        eff_tel_every = (
            int(telemetry_every_n_epochs)
            if telemetry_every_n_epochs is not None
            else _env_int("PIPETWIN_TELEMETRY_EVERY_N_EPOCHS", 5)
        )
        eff_mir_every = (
            int(mirror_every_n_epochs)
            if mirror_every_n_epochs is not None
            else _env_int("PIPETWIN_MIRROR_EVERY_N_EPOCHS", 5)
        )

        stage_cfg: Dict[str, Any] = {
            "ACTIVE_ARCH": arch_norm,
            "PROJECTION_TAG": eff_proj_tag,
            "RUN_ID": _env_str("PIPETWIN_RUN_ID", f"{arch_norm}_{eff_proj_tag}"),
            "STAGE_B_EPOCHS": eff_epochs,
            "EARLY_STOP_PATIENCE": eff_patience,
            "BATCH_SIZE": eff_batch,
            "EVAL_BATCH_SIZE": eff_eval_batch,
            "NUM_WORKERS": eff_num_workers,
            "SEED": int(seed) if seed is not None else _env_int("PIPETWIN_SEED", DEFAULT_SEED),
            "MAX_SESSION_HOURS": eff_max_hours,
        }
        if e_start is not None:
            stage_cfg["E_START"] = int(e_start)
        elif os.environ.get("PIPETWIN_E_START", "").strip():
            stage_cfg["E_START"] = _env_int("PIPETWIN_E_START", 5)
        if e_ramp is not None:
            stage_cfg["E_RAMP"] = int(e_ramp)
        elif os.environ.get("PIPETWIN_E_RAMP", "").strip():
            stage_cfg["E_RAMP"] = _env_int("PIPETWIN_E_RAMP", 10)
        if fallback_hparams_path is not None:
            stage_cfg["FALLBACK_HPARAMS_PATH"] = str(fallback_hparams_path)

        device, amp_dtype, use_scaler = detect_device_and_amp(
            allow_cpu_fallback=eff_allow_cpu, prefer_fp16=True
        )
        normalizer = PipelineNormalizer.from_json(
            assets["normalization_path"],
            expected_sha256=assets.get("expected_norm_sha256"),
        )
        dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
        pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)

        verify_pvt_parity(
            assets["projection_dir"],
            pvt_table,
            modal_basis_path=assets["modal_basis_path"],
            device=device,
            tol=1.0e-4,
            max_checked=64,
            split="train",
        )

        # Inspect resumed checkpoint epoch for Session Start telemetry
        resumed_str = "fresh"
        last_ckpt = runs_dir / "checkpoint_last.pt"
        if not eff_fresh_start and last_ckpt.is_file():
            try:
                ckpt_meta = torch.load(last_ckpt, map_location="cpu", weights_only=False)
                prev_ep = int(ckpt_meta.get("epoch", 0))
                if prev_ep > 0:
                    resumed_str = f"resumed ep {prev_ep:03d}/{eff_epochs:03d}"
            except Exception:
                resumed_str = "resumed ckpt"

        telemetry.send_session_start(
            arch=arch_norm,
            stage="Stage-B",
            kernel_slug=eff_slug,
            gpus=describe_hardware(),
            resumed_info=resumed_str,
        )

        trained_model, fit_result = run_stage_b_training(
            arch=arch_norm,
            assets=assets,
            work_dir=eff_work_dir,
            config=stage_cfg,
            hparams=hparams,
            normalizer=normalizer,
            dsti=dsti,
            pvt_table=pvt_table,
            device=device,
            amp_dtype=amp_dtype,
            use_scaler=use_scaler,
            use_ddp=use_ddp,
            ddp_world_size=ddp_world_size,
            fresh_start=eff_fresh_start,
            watchdog=watchdog,
            mirror=mirror,
            telemetry=telemetry,
            telemetry_every_n_epochs=eff_tel_every,
            mirror_every_n_epochs=eff_mir_every,
            max_train_steps=max_train_steps,
            max_val_batches=max_val_batches,
            allow_cpu_fallback=eff_allow_cpu,
            exit_on_watchdog=exit_on_watchdog,
        )

        if fit_result.get("watchdog_paused"):
            return {
                "arch": arch_norm,
                "runs_dir": str(runs_dir),
                "watchdog_paused": True,
                "fit_result": fit_result,
            }

        five_split_results = evaluate_all_five_splits(
            model=trained_model,
            projection_dir=assets["projection_dir"],
            normalizer=normalizer,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=eff_eval_batch,
            num_workers=0 if device.type == "cpu" else min(2, eff_num_workers),
            model_name=arch_norm,
            max_batches=max_eval_batches,
        )

        mhe_results: Optional[Dict[str, Any]] = None
        if eff_run_mhe:
            eff_mhe_splits = (
                tuple(mhe_splits)
                if mhe_splits is not None
                else ("ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot")
            )
            mhe_results = run_mhe_and_anomaly_benchmark(
                model=trained_model,
                projection_dir=assets["projection_dir"],
                normalizer=normalizer,
                device=device,
                mhe_splits=eff_mhe_splits,
                window_hours=eff_mhe_window_h,
                max_iter=eff_mhe_max_iter,
                max_scenarios=eff_mhe_max_scen,
                gate_c4_baselines=five_split_results.get("gate_c4_baselines"),
                model_name=arch_norm,
                calibrator_method=eff_mhe_calibrator,
            )

        records = collect_prediction_records(five_split_results, mhe_results=mhe_results)
        pred_path = export_predictions_eval_parquet(
            records, runs_dir / "predictions_eval.parquet"
        )
        scorecard = build_and_export_eval_scorecard(
            five_split_results,
            mhe_results,
            five_split_results.get("gate_c4_baselines"),
            stage_cfg,
            runs_dir / "eval_scorecard.json",
        )

        mirror.sync(reason="stage_b_completed")

        c4 = five_split_results.get("gate_c4_baselines") or {}
        test_rmse = _extract_rmse(five_split_results.get("metrics_by_split") or {}, "test")
        test_weym = _extract_weymouth_rmse(c4, "test")
        ood_corner_rmse = (
            _extract_rmse((mhe_results or {}).get("metrics_by_split") or {}, "ood_v4_0_corner_mhe")
            or _extract_rmse(
                five_split_results.get("metrics_by_split") or {}, "ood_v4_0_corner_mhe"
            )
        )
        ood_corner_weym = _extract_weymouth_rmse(c4, "ood_v4_0_corner_mhe")

        telemetry.send_completed(
            arch=arch_norm,
            stage="Stage-B",
            test_rmse_bar=test_rmse,
            test_weymouth_rmse_bar=test_weym,
            ood_corner_rmse_bar=ood_corner_rmse,
            ood_corner_weymouth_rmse_bar=ood_corner_weym,
            best_j_hpo=fit_result.get("best_j_hpo"),
            elapsed_h=watchdog.elapsed_hours(),
        )

        return {
            "arch": arch_norm,
            "runs_dir": str(runs_dir),
            "watchdog_paused": False,
            "fit_result": fit_result,
            "five_split_results": five_split_results,
            "mhe_results": mhe_results,
            "predictions_eval_path": str(pred_path),
            "eval_scorecard_path": str(runs_dir / "eval_scorecard.json"),
            "eval_scorecard": scorecard,
        }
    except SystemExit:
        raise
    except Exception as exc:
        telemetry.send_error(
            arch=arch_norm,
            stage="Stage-B",
            error=exc,
            elapsed_h=watchdog.elapsed_hours(),
        )
        raise


__all__ = [
    "FORECAST_LF_EXPORT",
    "GATE_C4_BASELINE_NAMES",
    "OnlineMHEEvaluator",
    "PREDICTIONS_EVAL_SCHEMA",
    "TwoLayerCUSUM",
    "build_and_export_eval_scorecard",
    "collect_prediction_records",
    "evaluate_all_five_splits",
    "excitation_map_weights",
    "export_predictions_eval_parquet",
    "format_five_split_comparison_table",
    "inject_synthetic_sensor_fault",
    "load_gate_c4_baselines",
    "run_mhe_and_anomaly_benchmark",
    "run_stage_b_kernel",
]

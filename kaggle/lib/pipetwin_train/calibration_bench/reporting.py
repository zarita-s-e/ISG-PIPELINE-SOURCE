"""Artifact Exporting & Leaderboard Formatting for SPEC-CAL-BENCH-V1.0 (§5--§7).

Atomically writes the four mandatory decision-gate artifacts:
- ``diagnostics_phase_a.json``
- ``calibration_leaderboard.csv``
- ``calibration_decision_report.json``
- ``calibration_predictions.parquet`` (locked ``sml-predictions-eval-v4.1`` PyArrow schema)
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..mhe_eval import export_predictions_eval_parquet
from ..persistence import save_json_atomic


LEADERBOARD_COLUMNS: Tuple[str, ...] = (
    "method_id",
    "method_name",
    "split",
    "n_scenarios",
    "n_windows",
    # Parameter Identification
    "alpha_mae",
    "alpha_rmse",
    "alpha_bias",
    "kc_mae",
    "kc_rmse",
    "kc_steady_drift_std",
    "drift_mae",
    "drift_rmse",
    "alpha_crlb_ratio",
    "kc_crlb_ratio",
    "drift_crlb_ratio",
    # Convergence Dynamics
    "t95_alpha_median_h",
    "t95_kc_median_h",
    "t95_drift_median_h",
    "smoothness_alpha",
    "smoothness_kc",
    "smoothness_drift",
    # Calibrated 168h Forecast (pooled + calibrated-origin & settled-origin >= 60h)
    "rmse_bar",
    "rmse_cal_bar",
    "rmse_settled_bar",
    "mae_bar",
    "p95_bar",
    "lp_rmse_t",
    "lp_delta_cal_rmse_t",
    "lp_delta_settled_rmse_t",
    "steady_state_rmse_bar",
    "mild_transient_rmse_bar",
    "heavy_transient_rmse_bar",
    "oracle_rmse_bar",
    "oracle_settled_rmse_bar",
    "weymouth_rmse_bar",
    "pct_vs_weymouth",
    "oracle_degradation_ratio",
    "deg_all",
    "deg_cal",
    "deg_settled",
    # Computational Efficiency
    "cold_p50_ms",
    "cold_p95_ms",
    "warm_p50_ms",
    "warm_p95_ms",
    "mean_iters",
    "mean_fwd_passes",
    "convergence_rate_pct",
    # Anomaly Resilience (D-5)
    "cusum_far_30d",
    "cusum_step_bias_tpr",
    "cusum_stuck_p_tpr",
    "cusum_stuck_t_tpr",
    "cusum_delay_median_h",
)


def _csv_val(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        vf = float(v)
        if not math.isfinite(vf):
            return ""
        return f"{vf:.6g}"
    return str(v)


def export_leaderboard_csv(
    rows: Sequence[Mapping[str, Any]],
    out_path: Union[str, Path],
) -> Path:
    """Atomically write ``calibration_leaderboard.csv`` with locked column schema."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(LEADERBOARD_COLUMNS))
            writer.writeheader()
            for row in rows:
                writer.writerow({col: _csv_val(row.get(col)) for col in LEADERBOARD_COLUMNS})
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def _fmt_num(val: Any, width: int = 7, prec: int = 4) -> str:
    if val is None or not isinstance(val, (int, float, np.floating)) or not math.isfinite(float(val)):
        return f"{'n/a':>{width}}"
    return f"{float(val):{width}.{prec}f}"


def format_leaderboard_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format a compact console leaderboard comparing ``M0``--``M7`` (incl. ``M6_huber``, ``M6_iukf``) across all 3 splits."""
    lines: List[str] = []
    lines.append("=" * 170)
    lines.append(
        " PHASE B ONLINE CALIBRATION ARENA LEADERBOARD (SPEC-PIPETWIN-V2.3-FINAL)"
    )
    lines.append("=" * 170)
    hdr = (
        f"{'ID':<8} {'Method':<28} | {'Split':<28} | {'RMSE':>6} | {'RMSEc':>6} | {'RMSEs':>6} | "
        f"{'DegS':>5} | {'aMAE':>6} | {'kMAE':>6} | {'dMAE':>6} | {'dLP(t)':>6} | {'wP50ms':>7} | {'Conv%':>5}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in rows:
        deg_s = r.get("deg_settled") if r.get("deg_settled") is not None else r.get("deg_cal")
        rmse_s = r.get("rmse_settled_bar") if r.get("rmse_settled_bar") is not None else r.get("rmse_cal_bar")
        lines.append(
            f"{str(r.get('method_id', '')):<8} "
            f"{str(r.get('method_name', '')):<28} | "
            f"{str(r.get('split', '')):<28} | "
            f"{_fmt_num(r.get('rmse_bar'), 6, 4)} | "
            f"{_fmt_num(r.get('rmse_cal_bar'), 6, 4)} | "
            f"{_fmt_num(rmse_s, 6, 4)} | "
            f"{_fmt_num(deg_s, 5, 2)} | "
            f"{_fmt_num(r.get('alpha_mae'), 6, 4)} | "
            f"{_fmt_num(r.get('kc_mae'), 6, 4)} | "
            f"{_fmt_num(r.get('drift_mae'), 6, 3)} | "
            f"{_fmt_num(r.get('lp_delta_cal_rmse_t'), 6, 1)} | "
            f"{_fmt_num(r.get('warm_p50_ms'), 7, 1)} | "
            f"{_fmt_num(r.get('convergence_rate_pct'), 5, 1)}"
        )
    lines.append("=" * 170)
    return "\n".join(lines)


def export_benchmark_artifacts(
    out_dir: Union[str, Path],
    *,
    phase_a_diagnostics: Mapping[str, Any],
    leaderboard_rows: Sequence[Mapping[str, Any]],
    decision_report: Mapping[str, Any],
    prediction_records: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, str]:
    """Atomically write all four SPEC-CAL-BENCH-V1.0 output artifacts under ``out_dir``."""
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    diag_path = save_json_atomic(dest_dir / "diagnostics_phase_a.json", phase_a_diagnostics)
    lb_path = export_leaderboard_csv(leaderboard_rows, dest_dir / "calibration_leaderboard.csv")
    dec_path = save_json_atomic(dest_dir / "calibration_decision_report.json", decision_report)

    exported: Dict[str, str] = {
        "diagnostics_phase_a_json": str(diag_path),
        "calibration_leaderboard_csv": str(lb_path),
        "calibration_decision_report_json": str(dec_path),
    }
    if prediction_records:
        pred_path = export_predictions_eval_parquet(
            prediction_records, dest_dir / "calibration_predictions.parquet"
        )
        exported["calibration_predictions_parquet"] = str(pred_path)
    return exported


__all__ = [
    "LEADERBOARD_COLUMNS",
    "export_benchmark_artifacts",
    "export_leaderboard_csv",
    "format_leaderboard_table",
]

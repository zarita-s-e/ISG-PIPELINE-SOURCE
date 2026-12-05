"""Pure vectorized analytics & diagnostics engine for PipePool Studio (SPEC-EDA-V1.0).

Strictly free of Streamlit and Plotly dependencies so all numerical computations
(Omega split hygiene, 240h dual linepack conservation, 38-mode DST-I progressive
truncation, A/B Virtual SCADA diffing, ISO/IEC 5259-2:2024 safety margins,
MHE sensitivity Gramian ellipses, and Gate C.4 causal baselines) can be unit-tested
and reused across CLI, notebooks, and UI layers.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa

from data_generation.modal import (
    N_INTERIOR_MODES,
    N_NODES,
    N_SEGMENTS,
    build_dst1_interior_basis,
    compute_chord_residual,
    compute_endpoint_chord,
    mode_column_names,
    project_interior_modes,
    reconstruct_pressure_profile,
)
from data_generation.observation import (
    ALLOWED_P_0_ENDS_CHANNELS,
    ALLOWED_U_FUT_CHANNELS,
    ALLOWED_X_HIST_CHANNELS,
)
from data_generation.pool_io import trajectory_table_to_dict


# ==============================================================================
# Canonical Physical & SPEC-DG-V4.1 / SPEC-EDA-V1.0 Constants
# ==============================================================================

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ELEVATION_CSV: Path = REPO_ROOT / "data" / "elevation_profile.csv"

PIPELINE_LENGTH_M: float = 450_085.0
PIPELINE_LENGTH_KM: float = PIPELINE_LENGTH_M / 1000.0
ATM_PRESSURE_BAR: float = 1.01325
OUTLET_TRIP_PRESSURE_BARG: float = 40.0
OUTLET_TRIP_PRESSURE_BAR_ABS: float = OUTLET_TRIP_PRESSURE_BARG + ATM_PRESSURE_BAR  # 41.01325 bar
NOMINAL_LINEPACK_TONNES: float = 26_777.2

OMEGA_COLUMNS: Tuple[str, ...] = (
    "alpha_eps",
    "k_c",
    "lhs_eps_drift_prior_kg_s",
    "p_anchor_bar",
    "m_ss_kg_s",
    "dT_season_K",
    "alpha_T_diurnal",
)

DERIVED_MANIFEST_COLUMNS: Tuple[str, ...] = (
    "p_out_steady_bar",
    "m_steady_ref_kg",
    "runtime_s",
    "eps_baro",
    "eps_breath",
    "min_p_bar",
    "max_p_bar",
)

ODD_TARGETS: Dict[str, float] = {
    "alpha_eps": 1.00,
    "k_c": 0.9215,
    "lhs_eps_drift_prior_kg_s": 1.55,
}

DEFAULT_ALPHA_BOUNDS: Tuple[float, float] = (0.60, 1.60)
DEFAULT_P_ANCHOR_BOUNDS: Tuple[float, float] = (48.0, 72.0)
DEFAULT_M_SS_BOUNDS: Tuple[float, float] = (45.0, 135.0)
DEFAULT_P_OUT_STEADY_FLOOR_BAR: float = 38.0

STEADY_PREFIX_FLOOR: float = 0.35
MIN_OVERALL_ACCEPTANCE_FLOOR: float = 0.92
MIN_CELL_ACCEPTANCE_FLOOR: float = 0.80

BAROTROPIC_CLOSURE_LIMIT_REL: float = 5.0e-4  # 0.05%
DIURNAL_BREATHING_LIMIT_REL: float = 2.5e-2   # 2.50%

MIN_VARIANCE_FLOOR: float = 1.0e-6
A_TAU_STEADY_MAX: float = 1.0e-12
A_TAU_ACTIVE_MIN: float = 1.0e-9
A_TAU_HEAVY_MIN: float = 5.0e-9

OMEGA_SPAN_ALPHA_EPS: float = 1.00
OMEGA_SPAN_KC: float = 0.35
DEFAULT_SIGMA_P_BAR: float = 0.03
DEFAULT_SIGMA_M_KG_S: float = 0.25
DEFAULT_SIGMA_T_K: float = 0.08
DEFAULT_OUTLET_DEADBAND_K: float = 0.43

X_HIST_CHANNELS: Tuple[str, ...] = ALLOWED_X_HIST_CHANNELS
P_0_ENDS_CHANNELS: Tuple[str, ...] = ALLOWED_P_0_ENDS_CHANNELS
U_FUT_CHANNELS: Tuple[str, ...] = ALLOWED_U_FUT_CHANNELS

BASELINE_NAMES: Tuple[str, ...] = (
    "persistence",
    "causal_steady_weymouth",
    "damped_linear_extrap",
)
WINDOW_CLASSES: Tuple[str, ...] = (
    "steady_state",
    "mild_transient",
    "heavy_transient",
)


# ==============================================================================
# Internal Helpers
# ==============================================================================


def _as_traj_dict(traj: Union[Mapping[str, Any], pa.Table]) -> Dict[str, Any]:
    """Normalize a PyArrow trajectory table or dict-like record to contiguous NumPy arrays."""
    if isinstance(traj, pa.Table):
        return trajectory_table_to_dict(traj)
    out: Dict[str, Any] = {}
    for k, v in traj.items():
        if isinstance(v, (np.ndarray, list, tuple)):
            out[k] = np.asarray(v)
        else:
            out[k] = v
    return out


def _as_2d_float64(arr: Any, expected_width: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1 and a.dtype == object:
        a = np.vstack([np.asarray(row, dtype=np.float64) for row in a])
    elif a.ndim == 1 and a.size == expected_width:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != expected_width:
        raise ValueError(f"{name} must have shape (T, {expected_width}), got {a.shape}")
    return np.ascontiguousarray(a, dtype=np.float64)


def resolve_manifest_column(df: pd.DataFrame, col: str) -> str:
    """Resolve canonical manifest column aliases (e.g., `M_steady_0_kg` -> `m_steady_ref_kg`)."""
    if col in df.columns:
        return col
    aliases = {
        "M_steady_0_kg": "m_steady_ref_kg",
        "m_steady_0_kg": "m_steady_ref_kg",
        "eps_drift_kg_s": "lhs_eps_drift_prior_kg_s",
        "shard_relpath": "file_relpath",
    }
    mapped = aliases.get(col)
    if mapped and mapped in df.columns:
        return mapped
    return col


def _coarsen_trajectory_dict(
    traj_base: Mapping[str, Any],
    cadence_s: int = 3600,
    base_cadence_s: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Exact telescoping coarsening (900s -> 3600s) without importing torch."""
    t_s = np.asarray(traj_base["t_s"], dtype=np.int64)
    if t_s.ndim != 1 or t_s.size < 2:
        raise ValueError(f"Trajectory t_s must be 1-D with length >= 2, got {t_s.shape}")
    inferred_dt = int(round(float(t_s[1] - t_s[0])))
    dt_base = int(base_cadence_s) if base_cadence_s is not None else inferred_dt
    dt_target = int(cadence_s)
    if dt_target == inferred_dt:
        return {k: np.asarray(v) for k, v in traj_base.items()}
    if dt_target < dt_base or (dt_target % dt_base != 0):
        raise ValueError(
            f"cadence_s={dt_target} must be a positive integer multiple of base_cadence_s={dt_base}"
        )
    factor = dt_target // dt_base
    n_base = int(t_s.size)
    if (n_base - 1) % factor != 0:
        raise ValueError(
            f"Base trajectory intervals ({n_base - 1}) not divisible by factor {factor}"
        )
    n_coarse = (n_base - 1) // factor + 1

    quad_keys = {
        "m_in_quad_kg_s",
        "m_out_quad_kg_s",
        "T_in_quad_K",
        "T_out_quad_K",
        "P_in_quad_bar",
        "P_out_quad_bar",
    }
    out: Dict[str, np.ndarray] = {}
    for k, v in traj_base.items():
        arr = np.asarray(v)
        if arr.ndim == 0:
            out[k] = arr
            continue
        if k in quad_keys and arr.shape[0] == n_base:
            arr_f64 = np.asarray(arr, dtype=np.float64)
            coarse = np.empty((n_coarse,) + arr_f64.shape[1:], dtype=np.float64)
            coarse[0] = arr_f64[0]
            tail = arr_f64[1:].reshape((n_coarse - 1, factor) + arr_f64.shape[1:])
            coarse[1:] = tail.mean(axis=1)
            out[k] = coarse
        elif arr.shape[0] == n_base:
            out[k] = arr[::factor]
        else:
            out[k] = arr
    return out


# ==============================================================================
# Module 1: Pool Overview, 7D Hypercube (Omega) & Split Hygiene
# ==============================================================================


def compute_train_odd_containment(
    manifest_df: pd.DataFrame,
    *,
    odd_targets: Optional[Mapping[str, float]] = None,
    train_split: str = "train",
) -> Dict[str, Dict[str, Any]]:
    """Compute Gate B.3 ODD target containment inside train `[q05, q95]` bounds."""
    targets = dict(ODD_TARGETS) if odd_targets is None else dict(odd_targets)
    if manifest_df is None or manifest_df.empty:
        return {}

    df = manifest_df
    if "is_ood" in df.columns:
        df = df[~df["is_ood"].astype(bool)]
    if "split" in df.columns:
        df = df[df["split"] == train_split]

    out: Dict[str, Dict[str, Any]] = {}
    if df.empty:
        return out

    for col_req, target_val in targets.items():
        col = resolve_manifest_column(df, col_req)
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            continue
        q05 = float(np.quantile(vals, 0.05))
        q95 = float(np.quantile(vals, 0.95))
        t_val = float(target_val)
        out[col_req] = {
            "column": col,
            "target": t_val,
            "q05": q05,
            "q95": q95,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "median": float(np.median(vals)),
            "contained": bool(q05 <= t_val <= q95),
            "n_train": int(vals.size),
        }
    return out


def compute_quintile_acceptance_matrix(
    manifest_df: pd.DataFrame,
    rejection_df: Optional[pd.DataFrame] = None,
    *,
    alpha_bounds: Tuple[float, float] = DEFAULT_ALPHA_BOUNDS,
    p_anchor_bounds: Tuple[float, float] = DEFAULT_P_ANCHOR_BOUNDS,
    exclude_ood: bool = True,
    min_cell_floor: float = MIN_CELL_ACCEPTANCE_FLOOR,
) -> Dict[str, Any]:
    """Compute Gate A.1 5x5 `(alpha_eps quintile x p_anchor_bar quintile)` acceptance matrix."""
    acc = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    if exclude_ood and not acc.empty and "is_ood" in acc.columns:
        acc = acc[~acc["is_ood"].astype(bool)].copy()
    if not acc.empty:
        acc["_accepted"] = True

    rej = rejection_df.copy() if rejection_df is not None else pd.DataFrame()
    if exclude_ood and not rej.empty and "is_ood" in rej.columns:
        rej = rej[~rej["is_ood"].astype(bool)].copy()
    if not rej.empty:
        rej["_accepted"] = False

    n_acc = int(len(acc))
    n_rej = int(len(rej))
    n_total = n_acc + n_rej

    a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])
    p_lo, p_hi = float(p_anchor_bounds[0]), float(p_anchor_bounds[1])
    alpha_edges = np.linspace(a_lo, a_hi, 6, dtype=np.float64)
    p_anchor_edges = np.linspace(p_lo, p_hi, 6, dtype=np.float64)
    alpha_labels = [
        f"Q{i + 1} [{alpha_edges[i]:.2f}, {alpha_edges[i + 1]:.2f}{']' if i == 4 else ')'}"
        for i in range(5)
    ]
    p_anchor_labels = [
        f"Q{i + 1} [{p_anchor_edges[i]:.1f}, {p_anchor_edges[i + 1]:.1f}{']' if i == 4 else ')'}"
        for i in range(5)
    ]

    accepted_mat = np.zeros((5, 5), dtype=np.int64)
    total_mat = np.zeros((5, 5), dtype=np.int64)
    rate_mat = np.full((5, 5), np.nan, dtype=np.float64)

    frames = []
    for part in (acc, rej):
        if part.empty:
            continue
        sub = pd.DataFrame(
            {
                "alpha_eps": pd.to_numeric(part["alpha_eps"], errors="coerce")
                if "alpha_eps" in part.columns
                else np.nan,
                "p_anchor_bar": pd.to_numeric(part["p_anchor_bar"], errors="coerce")
                if "p_anchor_bar" in part.columns
                else np.nan,
                "_accepted": part["_accepted"].astype(bool).to_numpy(),
            }
        )
        frames.append(sub)

    if frames:
        comb = pd.concat(frames, ignore_index=True).dropna(subset=["alpha_eps", "p_anchor_bar"])
        if not comb.empty:
            a_vals = comb["alpha_eps"].to_numpy(dtype=np.float64)
            p_vals = comb["p_anchor_bar"].to_numpy(dtype=np.float64)
            ok_vals = comb["_accepted"].to_numpy(dtype=bool)
            a_q = np.clip(
                np.floor((a_vals - a_lo) / max(a_hi - a_lo, 1e-12) * 5.0).astype(np.int64), 0, 4
            )
            p_q = np.clip(
                np.floor((p_vals - p_lo) / max(p_hi - p_lo, 1e-12) * 5.0).astype(np.int64), 0, 4
            )
            np.add.at(total_mat, (a_q, p_q), 1)
            np.add.at(accepted_mat, (a_q[ok_vals], p_q[ok_vals]), 1)

    populated = total_mat > 0
    rate_mat[populated] = accepted_mat[populated] / total_mat[populated]
    rejected_mat = total_mat - accepted_mat

    overall_acc = float(n_acc / n_total) if n_total > 0 else 0.0
    min_cell_acc = float(np.nanmin(rate_mat)) if np.any(populated) else 0.0

    rejection_reasons: Dict[str, int] = {}
    if not rej.empty and "reason_code" in rej.columns:
        rejection_reasons = {
            str(k): int(v) for k, v in rej["reason_code"].value_counts().items()
        }

    return {
        "rate_matrix": rate_mat,
        "accepted_matrix": accepted_mat,
        "rejected_matrix": rejected_mat,
        "total_matrix": total_mat,
        "alpha_edges": alpha_edges,
        "p_anchor_edges": p_anchor_edges,
        "alpha_labels": alpha_labels,
        "p_anchor_labels": p_anchor_labels,
        "overall_acceptance": overall_acc,
        "min_cell_acceptance": min_cell_acc,
        "n_populated_cells": int(np.sum(populated)),
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "n_total": n_total,
        "passes_cell_floor": bool(np.any(populated) and min_cell_acc >= float(min_cell_floor)),
        "rejection_reasons": rejection_reasons,
    }


def compute_event_family_acceptance(
    manifest_df: pd.DataFrame,
    rejection_df: Optional[pd.DataFrame] = None,
    *,
    exclude_ood: bool = True,
    min_acceptance_floor: float = MIN_CELL_ACCEPTANCE_FLOOR,
) -> pd.DataFrame:
    """Summarize acceptance rate per `event_family` (Gate A.1)."""
    acc = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    if exclude_ood and not acc.empty and "is_ood" in acc.columns:
        acc = acc[~acc["is_ood"].astype(bool)].copy()
    if not acc.empty:
        acc["_accepted"] = True

    rej = rejection_df.copy() if rejection_df is not None else pd.DataFrame()
    if exclude_ood and not rej.empty and "is_ood" in rej.columns:
        rej = rej[~rej["is_ood"].astype(bool)].copy()
    if not rej.empty:
        rej["_accepted"] = False

    frames = []
    for part in (acc, rej):
        if part.empty or "event_family" not in part.columns:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "event_family": part["event_family"].astype(str).to_numpy(),
                    "_accepted": part["_accepted"].astype(bool).to_numpy(),
                }
            )
        )
    if not frames:
        return pd.DataFrame(
            columns=[
                "event_family",
                "accepted",
                "rejected",
                "total",
                "acceptance_rate",
                "passes_floor",
            ]
        )

    comb = pd.concat(frames, ignore_index=True)
    rows: List[Dict[str, Any]] = []
    for fam, grp in comb.groupby("event_family", sort=True):
        total = int(len(grp))
        accepted = int(grp["_accepted"].sum())
        rejected = total - accepted
        rate = float(accepted / total) if total > 0 else 0.0
        rows.append(
            {
                "event_family": str(fam),
                "accepted": accepted,
                "rejected": rejected,
                "total": total,
                "acceptance_rate": rate,
                "passes_floor": bool(rate >= float(min_acceptance_floor)),
            }
        )
    return pd.DataFrame(rows)


@lru_cache(maxsize=16)
def _compute_choke_boundary_cached(
    p_lo: float,
    p_hi: float,
    alpha_tuple: Tuple[float, ...],
    p_out_steady_floor_bar: float,
    m_min_kg_s: float,
    m_cap_kg_s: float,
    T_in_K: float,
    T_out_K: float,
    n_points: int,
) -> Tuple[Tuple[float, float, float, float], ...]:
    from data_generation.sampling import get_steady_feasibility_solver

    solver = get_steady_feasibility_solver()
    p_grid = np.linspace(p_lo, p_hi, n_points, dtype=np.float64)
    records: List[Tuple[float, float, float, float]] = []
    uncapped_hi = max(float(m_cap_kg_s), 260.0)
    for alpha_eps in alpha_tuple:
        for p_val in p_grid:
            m_uncapped = solver.compute_m_max(
                float(p_val),
                float(alpha_eps),
                float(T_in_K),
                float(T_out_K),
                m_min_kg_s=0.0,
                m_cap_kg_s=uncapped_hi,
                p_out_floor_bar=float(p_out_steady_floor_bar),
            )
            m_capped = min(float(m_cap_kg_s), max(float(m_min_kg_s), m_uncapped))
            records.append((float(alpha_eps), float(p_val), float(m_capped), float(m_uncapped)))
    return tuple(records)


def compute_choke_boundary_curve(
    *,
    p_anchor_range: Tuple[float, float] = DEFAULT_P_ANCHOR_BOUNDS,
    alpha_eps_values: Sequence[float] = (0.60, 1.00, 1.60),
    p_out_steady_floor_bar: float = DEFAULT_P_OUT_STEADY_FLOOR_BAR,
    m_min_kg_s: float = DEFAULT_M_SS_BOUNDS[0],
    m_cap_kg_s: float = DEFAULT_M_SS_BOUNDS[1],
    T_in_K: float = 319.15,
    T_out_K: float = 291.01,
    n_points: int = 49,
) -> pd.DataFrame:
    """Compute exact hydraulic choke boundary `P_39^{steady} = 38.0 bar` on `(m_ss_kg_s, p_anchor_bar)`."""
    alpha_tuple = tuple(round(float(a), 6) for a in alpha_eps_values)
    rows = _compute_choke_boundary_cached(
        float(p_anchor_range[0]),
        float(p_anchor_range[1]),
        alpha_tuple,
        float(p_out_steady_floor_bar),
        float(m_min_kg_s),
        float(m_cap_kg_s),
        float(T_in_K),
        float(T_out_K),
        int(max(5, n_points)),
    )
    return pd.DataFrame(
        rows,
        columns=[
            "alpha_eps",
            "p_anchor_bar",
            "m_max_feasible_kg_s",
            "m_choke_uncapped_kg_s",
        ],
    )


def compute_split_hygiene_summary(
    manifest_df: pd.DataFrame,
    *,
    omega_cols: Sequence[str] = OMEGA_COLUMNS,
    steady_prefix_floor: float = STEADY_PREFIX_FLOOR,
    exclude_ood: bool = True,
) -> Dict[str, Any]:
    """Compute split proportions, `is_steady_prefix` floor checks, and pairwise 2-sample KS p-values."""
    if manifest_df is None or manifest_df.empty:
        return {
            "split_table": pd.DataFrame(),
            "stratum_table": pd.DataFrame(),
            "ks_table": pd.DataFrame(),
            "overall_steady_prefix_pct": 0.0,
            "min_stratum_steady_prefix_pct": 0.0,
            "min_ks_pvalue": None,
            "passes_steady_floor": False,
        }

    df = manifest_df.copy()
    if exclude_ood and "is_ood" in df.columns:
        df = df[~df["is_ood"].astype(bool)].copy()

    n_total = max(int(len(df)), 1)
    has_sp = "is_steady_prefix" in df.columns

    # Per-split balance table
    split_order = ["train", "val", "test"]
    other_splits = sorted(
        s for s in df["split"].astype(str).unique().tolist() if s not in split_order
    )
    split_rows: List[Dict[str, Any]] = []
    for sp in [s for s in split_order if s in set(df["split"].astype(str))] + other_splits:
        grp = df[df["split"].astype(str) == sp]
        cnt = int(len(grp))
        n_sp = int(grp["is_steady_prefix"].astype(bool).sum()) if has_sp else 0
        sp_pct = float(100.0 * n_sp / cnt) if cnt > 0 else 0.0
        split_rows.append(
            {
                "split": sp,
                "n_scenarios": cnt,
                "proportion": float(cnt / n_total),
                "proportion_pct": float(100.0 * cnt / n_total),
                "n_steady_prefix": n_sp,
                "steady_prefix_pct": sp_pct,
                "passes_steady_floor": bool(sp_pct >= 100.0 * float(steady_prefix_floor)),
            }
        )
    split_table = pd.DataFrame(split_rows)

    # Per-stratum table (checking >= 35% steady_prefix floor in every stratum)
    stratum_rows: List[Dict[str, Any]] = []
    if "stratum_key" in df.columns:
        for sk, grp in df.groupby("stratum_key", sort=True):
            cnt = int(len(grp))
            n_sp = int(grp["is_steady_prefix"].astype(bool).sum()) if has_sp else 0
            sp_pct = float(100.0 * n_sp / cnt) if cnt > 0 else 0.0
            sp_counts = grp["split"].astype(str).value_counts().to_dict()
            stratum_rows.append(
                {
                    "stratum_key": str(sk),
                    "n_scenarios": cnt,
                    "n_train": int(sp_counts.get("train", 0)),
                    "n_val": int(sp_counts.get("val", 0)),
                    "n_test": int(sp_counts.get("test", 0)),
                    "n_steady_prefix": n_sp,
                    "steady_prefix_pct": sp_pct,
                    "passes_steady_floor": bool(sp_pct >= 100.0 * float(steady_prefix_floor)),
                }
            )
    stratum_table = pd.DataFrame(stratum_rows)

    # Pairwise 2-sample Kolmogorov-Smirnov uniformity checks across train/val/test
    from scipy.stats import ks_2samp

    ks_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    ks_rows: List[Dict[str, Any]] = []
    present_splits = set(df["split"].astype(str).unique().tolist())
    for col_req in omega_cols:
        col = resolve_manifest_column(df, col_req)
        if col not in df.columns:
            continue
        for sp_a, sp_b in ks_pairs:
            if sp_a not in present_splits or sp_b not in present_splits:
                continue
            vals_a = (
                pd.to_numeric(df.loc[df["split"].astype(str) == sp_a, col], errors="coerce")
                .dropna()
                .to_numpy(dtype=np.float64)
            )
            vals_b = (
                pd.to_numeric(df.loc[df["split"].astype(str) == sp_b, col], errors="coerce")
                .dropna()
                .to_numpy(dtype=np.float64)
            )
            if vals_a.size == 0 or vals_b.size == 0:
                continue
            res = ks_2samp(vals_a, vals_b)
            ks_rows.append(
                {
                    "parameter": col_req,
                    "split_a": sp_a,
                    "split_b": sp_b,
                    "pair": f"{sp_a} vs {sp_b}",
                    "ks_stat": float(res.statistic),
                    "p_value": float(res.pvalue),
                    "n_a": int(vals_a.size),
                    "n_b": int(vals_b.size),
                }
            )
    ks_table = pd.DataFrame(ks_rows)

    overall_sp_pct = (
        float(100.0 * df["is_steady_prefix"].astype(bool).mean()) if has_sp and len(df) > 0 else 0.0
    )
    min_stratum_sp_pct = (
        float(stratum_table["steady_prefix_pct"].min())
        if not stratum_table.empty
        else overall_sp_pct
    )
    min_ks_p = float(ks_table["p_value"].min()) if not ks_table.empty else None
    passes_floor = bool(
        overall_sp_pct >= 100.0 * float(steady_prefix_floor)
        and min_stratum_sp_pct >= 100.0 * float(steady_prefix_floor)
    )

    return {
        "split_table": split_table,
        "stratum_table": stratum_table,
        "ks_table": ks_table,
        "overall_steady_prefix_pct": overall_sp_pct,
        "min_stratum_steady_prefix_pct": min_stratum_sp_pct,
        "min_ks_pvalue": min_ks_p,
        "passes_steady_floor": passes_floor,
    }


def select_quick_jump_presets(
    manifest_df: pd.DataFrame,
    qa_report: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute the 4 sidebar quick-jump preset scenarios from SPEC-EDA-V1.0 §3.0."""
    presets: Dict[str, Dict[str, Any]] = {}
    if manifest_df is None or manifest_df.empty:
        return presets

    def _row_entry(row: pd.Series, metric_name: str, val: float, fmt: str) -> Dict[str, Any]:
        return {
            "scenario_id": str(row["scenario_id"]),
            "metric_name": metric_name,
            "metric_value": float(val),
            "formatted_value": fmt,
            "split": str(row.get("split", "")),
            "event_family": str(row.get("event_family", "")),
        }

    if "eps_baro" in manifest_df.columns:
        s = pd.to_numeric(manifest_df["eps_baro"], errors="coerce")
        if s.notna().any():
            idx = s.idxmax()
            val = float(s.loc[idx])
            presets["Worst Barotropic Closure"] = _row_entry(
                manifest_df.loc[idx], "eps_baro", val, f"{val * 100.0:.4e}%"
            )

    if "eps_breath" in manifest_df.columns:
        s = pd.to_numeric(manifest_df["eps_breath"], errors="coerce")
        if s.notna().any():
            idx = s.idxmax()
            val = float(s.loc[idx])
            presets["Max Diurnal Breathing"] = _row_entry(
                manifest_df.loc[idx], "eps_breath", val, f"{val * 100.0:.2f}%"
            )

    p_col = "min_p_bar" if "min_p_bar" in manifest_df.columns else "p_out_steady_bar"
    if p_col in manifest_df.columns:
        s = pd.to_numeric(manifest_df[p_col], errors="coerce")
        if s.notna().any():
            idx = s.idxmin()
            val = float(s.loc[idx])
            presets["Lowest Suction Pressure"] = _row_entry(
                manifest_df.loc[idx], p_col, val, f"{val:.2f} bar"
            )

    # Highest MHE Condition Number from Gate B.4 audit scenarios
    mhe_scenarios = (
        (qa_report or {})
        .get("pillars", {})
        .get("pillar_b", {})
        .get("gate_b4_mhe_conditioning", {})
        .get("mhe_sensitivity", {})
        .get("scenarios", [])
    )
    if mhe_scenarios:
        valid_ids = set(manifest_df["scenario_id"].astype(str))
        cands = [
            sc
            for sc in mhe_scenarios
            if sc.get("gramian_cond_2") is not None
            and np.isfinite(float(sc["gramian_cond_2"]))
            and (str(sc.get("scenario_id", "")) in valid_ids or not valid_ids)
        ]
        if not cands:
            cands = [
                sc
                for sc in mhe_scenarios
                if sc.get("gramian_cond_2") is not None
                and np.isfinite(float(sc["gramian_cond_2"]))
            ]
        if cands:
            best = max(cands, key=lambda sc: float(sc["gramian_cond_2"]))
            sid = str(best["scenario_id"])
            val = float(best["gramian_cond_2"])
            match = manifest_df[manifest_df["scenario_id"].astype(str) == sid]
            sp = str(match["split"].iloc[0]) if not match.empty and "split" in match.columns else ""
            presets["Highest MHE Condition Number"] = {
                "scenario_id": sid,
                "metric_name": "gramian_cond_2",
                "metric_value": val,
                "formatted_value": f"cond2 = {val:.1f}",
                "split": sp,
                "event_family": str(best.get("event_family", "")),
            }

    return presets


# ==============================================================================
# Module 2: 240h Trajectory, Dual Linepack Conservation & Spatial Waves
# ==============================================================================


def compute_trajectory_conservation_diagnostics(
    traj: Union[Mapping[str, Any], pa.Table],
) -> Dict[str, Any]:
    """Compute dual linepack closure residuals, spatial envelopes, and trip margins."""
    d = _as_traj_dict(traj)
    t_s = np.asarray(d["t_s"], dtype=np.float64).ravel()
    t_h = t_s / 3600.0
    n_knots = int(t_s.size)

    P_in = np.asarray(d["P_in_bar"], dtype=np.float64).ravel()
    P_out = np.asarray(d["P_out_bar"], dtype=np.float64).ravel()
    P_node = _as_2d_float64(d["P_node_bar"], N_NODES, "P_node_bar")
    F_seg = _as_2d_float64(d["F_seg_kg_s"], N_SEGMENTS, "F_seg_kg_s")
    T_node = _as_2d_float64(d["T_node_K"], N_NODES, "T_node_K")

    lp_eos = np.asarray(d["linepack_eos_kg"], dtype=np.float64).ravel()
    lp_baro = np.asarray(d["linepack_baro_kg"], dtype=np.float64).ravel()
    lp_flow = np.asarray(d["linepack_flow_kg"], dtype=np.float64).ravel()

    m_ref_raw = d.get("m_steady_ref_kg")
    if m_ref_raw is not None:
        m_ref_arr = np.asarray(m_ref_raw, dtype=np.float64).ravel()
        m_ref_kg = float(m_ref_arr[0]) if m_ref_arr.size > 0 and m_ref_arr[0] > 0.0 else float(lp_eos[0])
    else:
        m_ref_kg = float(lp_eos[0])
    m_ref_safe = max(abs(m_ref_kg), 1.0)

    baro_resid_kg = lp_baro - lp_flow
    eos_resid_kg = lp_eos - lp_flow
    baro_resid_tonnes = baro_resid_kg / 1000.0
    eos_resid_tonnes = eos_resid_kg / 1000.0
    baro_resid_pct = 100.0 * baro_resid_kg / m_ref_safe
    eos_resid_pct = 100.0 * eos_resid_kg / m_ref_safe

    eps_baro = float(np.max(np.abs(baro_resid_kg)) / m_ref_safe)
    eps_breath = float(np.max(np.abs(eos_resid_kg)) / m_ref_safe)

    is_sp = (
        np.asarray(d["is_steady_prefix"], dtype=bool).ravel()
        if "is_steady_prefix" in d
        else np.zeros(n_knots, dtype=bool)
    )
    steady_prefix_end_h = float(np.max(t_h[is_sp])) if np.any(is_sp) else 0.0

    return {
        "n_knots": n_knots,
        "t_s": t_s,
        "t_h": t_h,
        "is_steady_prefix": is_sp,
        "steady_prefix_end_h": steady_prefix_end_h,
        "P_in_bar": P_in,
        "P_out_bar": P_out,
        "P_min_bar": np.min(P_node, axis=1),
        "P_max_bar": np.max(P_node, axis=1),
        "T_in_K": np.asarray(d.get("T_in_inst_K", T_node[:, 0]), dtype=np.float64).ravel(),
        "T_out_K": np.asarray(d.get("T_out_inst_K", T_node[:, -1]), dtype=np.float64).ravel(),
        "T_min_K": np.min(T_node, axis=1),
        "T_max_K": np.max(T_node, axis=1),
        "m_in_inst_kg_s": np.asarray(d["m_in_inst_kg_s"], dtype=np.float64).ravel(),
        "m_out_inst_kg_s": np.asarray(d["m_out_inst_kg_s"], dtype=np.float64).ravel(),
        "m_in_quad_kg_s": np.asarray(
            d.get("m_in_quad_kg_s", d["m_in_inst_kg_s"]), dtype=np.float64
        ).ravel(),
        "m_out_quad_kg_s": np.asarray(
            d.get("m_out_quad_kg_s", d["m_out_inst_kg_s"]), dtype=np.float64
        ).ravel(),
        "linepack_eos_tonnes": lp_eos / 1000.0,
        "linepack_baro_tonnes": lp_baro / 1000.0,
        "linepack_flow_tonnes": lp_flow / 1000.0,
        "m_steady_ref_tonnes": m_ref_kg / 1000.0,
        "baro_residual_tonnes": baro_resid_tonnes,
        "eos_residual_tonnes": eos_resid_tonnes,
        "baro_residual_pct": baro_resid_pct,
        "eos_residual_pct": eos_resid_pct,
        "eps_baro": eps_baro,
        "eps_breath": eps_breath,
        "max_abs_baro_pct": float(eps_baro * 100.0),
        "max_abs_eos_pct": float(eps_breath * 100.0),
        "max_abs_baro_tonnes": float(np.max(np.abs(baro_resid_tonnes))),
        "max_abs_eos_tonnes": float(np.max(np.abs(eos_resid_tonnes))),
        "passes_baro_gate": bool(eps_baro < BAROTROPIC_CLOSURE_LIMIT_REL),
        "passes_breath_gate": bool(eps_breath < DIURNAL_BREATHING_LIMIT_REL),
        "min_p_out_bar": float(np.min(P_out)),
        "below_outlet_trip": bool(np.any(P_out < OUTLET_TRIP_PRESSURE_BAR_ABS)),
        "max_abs_quad_vs_inst_m_in_kg_s": float(
            np.max(
                np.abs(
                    np.asarray(d.get("m_in_quad_kg_s", d["m_in_inst_kg_s"]), dtype=np.float64)
                    - np.asarray(d["m_in_inst_kg_s"], dtype=np.float64)
                )
            )
        ),
        "F_seg_kg_s": F_seg,
    }


def compute_hovmoller_fields(
    traj: Union[Mapping[str, Any], pa.Table],
    *,
    length_m: float = PIPELINE_LENGTH_M,
) -> Dict[str, Any]:
    """Compute space-time Hovmoller matrices: pressure wave r_i(t), flow deviation dF_j(t), T_i(t)."""
    d = _as_traj_dict(traj)
    t_h = np.asarray(d["t_s"], dtype=np.float64).ravel() / 3600.0
    P_node = _as_2d_float64(d["P_node_bar"], N_NODES, "P_node_bar")
    F_seg = _as_2d_float64(d["F_seg_kg_s"], N_SEGMENTS, "F_seg_kg_s")
    T_node = _as_2d_float64(d["T_node_K"], N_NODES, "T_node_K")
    m_in = np.asarray(d["m_in_inst_kg_s"], dtype=np.float64).ravel()
    m_out = np.asarray(d["m_out_inst_kg_s"], dtype=np.float64).ravel()

    x_nodes_km = np.linspace(0.0, float(length_m) / 1000.0, P_node.shape[1], dtype=np.float64)
    x_segments_km = 0.5 * (x_nodes_km[:-1] + x_nodes_km[1:])

    pressure_wave_bar = compute_chord_residual(P_node)
    m_bar = 0.5 * (m_in + m_out)
    flow_deviation_kg_s = F_seg - m_bar[:, None]

    return {
        "t_h": t_h,
        "x_nodes_km": x_nodes_km,
        "x_segments_km": x_segments_km,
        "pressure_wave_bar": pressure_wave_bar,
        "flow_deviation_kg_s": flow_deviation_kg_s,
        "temperature_K": T_node,
    }


@lru_cache(maxsize=4)
def _load_default_elevation_arrays(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    return (
        df["x"].to_numpy(dtype=np.float64),
        df["z"].to_numpy(dtype=np.float64),
    )


def interpolate_elevation_nodes(
    elevation_df: Optional[Union[pd.DataFrame, Mapping[str, Any]]] = None,
    *,
    n_nodes: int = N_NODES,
    length_m: float = PIPELINE_LENGTH_M,
    elevation_csv: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Interpolate terrain elevation z(x) onto the 40-node staggered grid.

    Accepts either a DataFrame with ``('x', 'z')`` columns or the dict returned by
    ``eda_studio.io_layer.load_elevation_profile_csv()``.
    """
    x_nodes_m = np.linspace(0.0, float(length_m), int(n_nodes), dtype=np.float64)
    if isinstance(elevation_df, Mapping):
        if "x_nodes_km" in elevation_df and "z_nodes_m" in elevation_df:
            x_n = np.asarray(elevation_df["x_nodes_km"], dtype=np.float64)
            z_n = np.asarray(elevation_df["z_nodes_m"], dtype=np.float64)
            if x_n.size == int(n_nodes) and z_n.size == int(n_nodes):
                return x_n, z_n
        if "x_survey_m" in elevation_df and "z_survey_m" in elevation_df:
            x_src = np.asarray(elevation_df["x_survey_m"], dtype=np.float64)
            z_src = np.asarray(elevation_df["z_survey_m"], dtype=np.float64)
            return x_nodes_m / 1000.0, np.interp(x_nodes_m, x_src, z_src)
    elif isinstance(elevation_df, pd.DataFrame) and not elevation_df.empty and {"x", "z"}.issubset(elevation_df.columns):
        x_src = elevation_df["x"].to_numpy(dtype=np.float64)
        z_src = elevation_df["z"].to_numpy(dtype=np.float64)
        return x_nodes_m / 1000.0, np.interp(x_nodes_m, x_src, z_src)

    csv_path = Path(elevation_csv) if elevation_csv is not None else DEFAULT_ELEVATION_CSV
    if csv_path.is_file():
        x_src, z_src = _load_default_elevation_arrays(str(csv_path))
        return x_nodes_m / 1000.0, np.interp(x_nodes_m, x_src, z_src)

    return x_nodes_m / 1000.0, None


def extract_spatial_profile_snapshot(
    traj: Union[Mapping[str, Any], pa.Table],
    knot_idx: int,
    *,
    elevation_df: Optional[Union[pd.DataFrame, Mapping[str, Any]]] = None,
    length_m: float = PIPELINE_LENGTH_M,
) -> Dict[str, Any]:
    """Extract synchronized 40-node / 39-segment spatial snapshot at knot `k in 0..960`."""
    d = _as_traj_dict(traj)
    t_s = np.asarray(d["t_s"], dtype=np.float64).ravel()
    n_knots = int(t_s.size)
    if n_knots == 0:
        raise ValueError("Cannot extract spatial profile from an empty trajectory.")
    k = int(np.clip(int(knot_idx), 0, n_knots - 1))

    P_node = _as_2d_float64(d["P_node_bar"], N_NODES, "P_node_bar")[k]
    F_seg = _as_2d_float64(d["F_seg_kg_s"], N_SEGMENTS, "F_seg_kg_s")[k]
    T_node = _as_2d_float64(d["T_node_K"], N_NODES, "T_node_K")[k]
    m_in_k = float(np.asarray(d["m_in_inst_kg_s"], dtype=np.float64).ravel()[k])
    m_out_k = float(np.asarray(d["m_out_inst_kg_s"], dtype=np.float64).ravel()[k])
    m_bar_k = 0.5 * (m_in_k + m_out_k)

    P_chord = compute_endpoint_chord(P_node[0], P_node[-1], n_nodes=P_node.size)
    P_resid = P_node - P_chord
    P_resid[0] = 0.0
    P_resid[-1] = 0.0

    x_nodes_km, z_nodes_m = interpolate_elevation_nodes(
        elevation_df, n_nodes=P_node.size, length_m=length_m
    )
    x_segments_km = 0.5 * (x_nodes_km[:-1] + x_nodes_km[1:])
    is_sp = (
        bool(np.asarray(d["is_steady_prefix"], dtype=bool).ravel()[k])
        if "is_steady_prefix" in d
        else False
    )

    return {
        "knot_idx": k,
        "t_s": float(t_s[k]),
        "t_h": float(t_s[k] / 3600.0),
        "is_steady_prefix": is_sp,
        "x_nodes_km": x_nodes_km,
        "x_segments_km": x_segments_km,
        "P_node_bar": P_node,
        "P_chord_bar": P_chord,
        "P_residual_bar": P_resid,
        "F_seg_kg_s": F_seg,
        "m_in_inst_kg_s": m_in_k,
        "m_out_inst_kg_s": m_out_k,
        "m_bar_kg_s": m_bar_k,
        "delta_F_seg_kg_s": F_seg - m_bar_k,
        "T_node_K": T_node,
        "z_nodes_m": z_nodes_m,
    }


# ==============================================================================
# Module 3: Virtual SCADA H(x), 38-Mode DST-I Truncation & Normalization
# ==============================================================================


@lru_cache(maxsize=4)
def get_dst1_basis(n_nodes: int = N_NODES) -> np.ndarray:
    """Return cached analytical orthonormal DST-I interior basis Psi in R^{(N-2)x(N-2)}."""
    return build_dst1_interior_basis(int(n_nodes))


def reconstruct_truncated_pressure_profile(
    P_ends_bar: np.ndarray,
    mode_coeffs: np.ndarray,
    m_keep: int,
    *,
    psi_basis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reconstruct 40-node pressure using only the first `m_keep in 1..38` DST-I modes."""
    ends = np.asarray(P_ends_bar, dtype=np.float64)
    coeffs = np.asarray(mode_coeffs, dtype=np.float64)
    n_modes = int(coeffs.shape[-1])
    psi = get_dst1_basis(n_modes + 2) if psi_basis is None else np.asarray(psi_basis, dtype=np.float64)

    if ends.shape[-1] != 2:
        raise ValueError(f"P_ends_bar must have last axis 2, got {ends.shape}")
    if psi.shape != (n_modes, n_modes):
        raise ValueError(f"psi_basis shape {psi.shape} incompatible with {n_modes} modes")

    m = int(m_keep)
    if m < 0 or m > n_modes:
        raise ValueError(f"m_keep must be in [0, {n_modes}], got {m}")

    n_nodes = n_modes + 2
    chord = compute_endpoint_chord(ends[..., 0], ends[..., 1], n_nodes=n_nodes)
    if m == 0:
        return chord
    P_rec = chord.copy()
    P_rec[..., 1:-1] = chord[..., 1:-1] + coeffs[..., :m] @ psi[:m, :]
    P_rec[..., 0] = ends[..., 0]
    P_rec[..., -1] = ends[..., 1]
    return P_rec


def compute_dst1_progressive_truncation(
    P_nodes_bar: Optional[np.ndarray] = None,
    *,
    P_ends_bar: Optional[np.ndarray] = None,
    mode_coeffs: Optional[np.ndarray] = None,
    psi_basis: Optional[np.ndarray] = None,
    m_keep_values: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute progressive 1..38 DST-I modal reconstruction errors (SPEC-EDA-V1.0 E-04).

    Supply either full 40-node ``P_nodes_bar`` (float64) OR Phase-2 ``(P_ends_bar, mode_coeffs)``.
    RMSE decreases monotonically from ``M_keep=1`` to ``38`` by Parseval's identity and hits
    ``< 1e-12 bar`` in float64 at ``M_keep=38``.
    """
    if P_nodes_bar is not None:
        P_ref = np.asarray(P_nodes_bar, dtype=np.float64)
        if P_ref.ndim < 1 or P_ref.shape[-1] < 3:
            raise ValueError(f"P_nodes_bar must have last axis >= 3, got {P_ref.shape}")
        n_nodes = int(P_ref.shape[-1])
        n_modes = n_nodes - 2
        psi = get_dst1_basis(n_nodes) if psi_basis is None else np.asarray(psi_basis, dtype=np.float64)
        ends = np.stack((P_ref[..., 0], P_ref[..., -1]), axis=-1)
        coeffs = project_interior_modes(P_ref, psi)
    elif P_ends_bar is not None and mode_coeffs is not None:
        ends = np.asarray(P_ends_bar, dtype=np.float64)
        coeffs = np.asarray(mode_coeffs, dtype=np.float64)
        n_modes = int(coeffs.shape[-1])
        n_nodes = n_modes + 2
        psi = get_dst1_basis(n_nodes) if psi_basis is None else np.asarray(psi_basis, dtype=np.float64)
        P_ref = reconstruct_pressure_profile(ends, coeffs, psi)
    else:
        raise ValueError("Provide either P_nodes_bar or both (P_ends_bar, mode_coeffs).")

    if m_keep_values is None:
        m_list = list(range(1, n_modes + 1))
    else:
        m_list = [int(m) for m in m_keep_values]

    chord = compute_endpoint_chord(ends[..., 0], ends[..., 1], n_nodes=n_nodes)
    r_int_ref = P_ref[..., 1:-1] - chord[..., 1:-1]
    total_energy = float(np.sum(r_int_ref * r_int_ref))

    max_abs_errs = np.empty(len(m_list), dtype=np.float64)
    rmse_errs = np.empty(len(m_list), dtype=np.float64)
    interior_rmse_errs = np.empty(len(m_list), dtype=np.float64)
    energy_captured = np.empty(len(m_list), dtype=np.float64)

    for idx, m in enumerate(m_list):
        P_rec = reconstruct_truncated_pressure_profile(ends, coeffs, m, psi_basis=psi)
        diff = P_rec - P_ref
        max_abs_errs[idx] = float(np.max(np.abs(diff)))
        rmse_errs[idx] = float(np.sqrt(np.mean(diff * diff)))
        diff_int = diff[..., 1:-1]
        interior_rmse_errs[idx] = float(np.sqrt(np.mean(diff_int * diff_int)))
        if total_energy > 0.0:
            rem_energy = float(np.sum(diff_int * diff_int))
            energy_captured[idx] = float(np.clip(1.0 - rem_energy / total_energy, 0.0, 1.0))
        else:
            energy_captured[idx] = 1.0

    # Check non-increasing monotonicity of RMSE (guaranteed by orthonormal Parseval theorem)
    rmse_monotonic = bool(np.all(np.diff(rmse_errs) <= 1e-15))
    return {
        "m_keep": np.asarray(m_list, dtype=np.int32),
        "max_abs_err_bar": max_abs_errs,
        "rmse_bar": rmse_errs,
        "interior_rmse_bar": interior_rmse_errs,
        "energy_captured_frac": energy_captured,
        "rmse_monotonic": rmse_monotonic,
        "full_rank_max_err_bar": float(max_abs_errs[-1]) if len(m_list) and m_list[-1] == n_modes else None,
        "full_rank_rmse_bar": float(rmse_errs[-1]) if len(m_list) and m_list[-1] == n_modes else None,
        "P_ref_bar": P_ref,
        "P_chord_bar": chord,
        "mode_coeffs": coeffs,
        "psi_basis": psi,
    }


def compute_modal_spectrum(
    mode_coeffs_1d: np.ndarray,
    *,
    normalization: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Build per-mode coefficient, energy fraction, and optional z-score DataFrame for modes 0..37."""
    c = np.asarray(mode_coeffs_1d, dtype=np.float64).ravel()
    n_modes = int(c.size)
    names = mode_column_names(n_modes)
    e = c * c
    tot = float(np.sum(e))
    e_frac = e / tot if tot > 0.0 else np.zeros_like(e)
    cum_e = np.cumsum(e_frac)

    stats = (normalization or {}).get("stats", {}) if isinstance(normalization, Mapping) else {}
    z_scores = np.full(n_modes, np.nan, dtype=np.float64)
    means = np.full(n_modes, np.nan, dtype=np.float64)
    stds = np.full(n_modes, np.nan, dtype=np.float64)
    for m, name in enumerate(names):
        entry = stats.get(name)
        if isinstance(entry, Mapping):
            mu = float(entry["mean"])
            sd = float(entry["std"])
            means[m] = mu
            stds[m] = sd
            if sd > 0.0 and np.isfinite(sd):
                z_scores[m] = (c[m] - mu) / sd

    return pd.DataFrame(
        {
            "mode_idx": np.arange(n_modes, dtype=np.int32),
            "mode_name": names,
            "coeff_bar": c,
            "abs_coeff_bar": np.abs(c),
            "energy_frac": e_frac,
            "cumulative_energy_frac": cum_e,
            "train_mean_bar": means,
            "train_std_bar": stds,
            "z_score": z_scores,
        }
    )


def detect_deadband_plateaus(
    T_series_K: np.ndarray,
    *,
    tol_K: float = 0.0,
) -> Dict[str, Any]:
    """Detect consecutive exact `0.0 K` DCS exception-reporting deadband plateaus on `T_out_obs`."""
    arr = np.asarray(T_series_K, dtype=np.float64).ravel()
    if arr.size < 2:
        return {
            "n_steps": 0,
            "n_zero_steps": 0,
            "n_plateaus": 0,
            "max_plateau_len": 1 if arr.size == 1 else 0,
            "plateau_step_fraction": 0.0,
            "is_zero_step": np.zeros(0, dtype=bool),
            "plateaus": [],
            "nonzero_step_jumps_K": np.zeros(0, dtype=np.float64),
        }

    diffs = np.diff(arr)
    is_zero = np.abs(diffs) <= float(tol_K)
    n_zero = int(np.sum(is_zero))

    plateaus: List[Dict[str, Any]] = []
    start = 0
    while start < arr.size - 1:
        if is_zero[start]:
            end = start + 1
            while end < arr.size - 1 and is_zero[end]:
                end += 1
            plateaus.append(
                {
                    "start_idx": int(start),
                    "end_idx": int(end),
                    "n_zero_steps": int(end - start),
                    "n_knots": int(end - start + 1),
                    "value_K": float(arr[start]),
                }
            )
            start = end
        else:
            start += 1

    max_len = max((p["n_knots"] for p in plateaus), default=1)
    return {
        "n_steps": int(diffs.size),
        "n_zero_steps": n_zero,
        "n_plateaus": len(plateaus),
        "max_plateau_len": int(max_len),
        "plateau_step_fraction": float(n_zero / diffs.size),
        "is_zero_step": is_zero,
        "plateaus": plateaus,
        "nonzero_step_jumps_K": diffs[~is_zero],
    }


def extract_clean_window_from_trajectory(
    traj_900s: Union[Mapping[str, Any], pa.Table],
    t0_s: int,
    *,
    L_H: int = 13,
    L_F: int = 168,
    cadence_s: int = 3600,
) -> Dict[str, np.ndarray]:
    """Build clean hourly coarsened reference window `(X_hist, P_0_ends, U_fut, P_ends_fut)` from Phase-1."""
    d = _as_traj_dict(traj_900s)
    coarse = _coarsen_trajectory_dict(d, cadence_s=int(cadence_s))
    t_arr = np.asarray(coarse["t_s"], dtype=np.int64).ravel()
    matches = np.nonzero(t_arr == int(t0_s))[0]
    if matches.size == 0:
        raise ValueError(
            f"Forecast origin t0_s={t0_s} not found on coarsened cadence_s={cadence_s} grid."
        )
    idx0 = int(matches[0])
    h_start = idx0 - int(L_H) + 1
    f_end = idx0 + 1 + int(L_F)
    if h_start < 0 or f_end > t_arr.size:
        raise ValueError(
            f"Window [idx0={idx0}, L_H={L_H}, L_F={L_F}] out of bounds for coarsened length {t_arr.size}."
        )

    X_clean_full = np.column_stack(
        (
            np.asarray(coarse["P_in_bar"], dtype=np.float64),
            np.asarray(coarse["m_in_quad_kg_s"], dtype=np.float64),
            np.asarray(coarse["T_in_quad_K"], dtype=np.float64),
            np.asarray(coarse["P_out_bar"], dtype=np.float64),
            np.asarray(coarse["m_out_quad_kg_s"], dtype=np.float64),
            np.asarray(coarse["T_out_quad_K"], dtype=np.float64),
        )
    )
    U_clean_full = np.column_stack(
        (
            np.asarray(coarse["m_in_quad_kg_s"], dtype=np.float64),
            np.asarray(coarse["T_in_quad_K"], dtype=np.float64),
            np.asarray(coarse["m_out_quad_kg_s"], dtype=np.float64),
            np.asarray(coarse["T_out_quad_K"], dtype=np.float64),
        )
    )
    P_ends_full = np.column_stack(
        (
            np.asarray(coarse["P_in_bar"], dtype=np.float64),
            np.asarray(coarse["P_out_bar"], dtype=np.float64),
        )
    )

    X_hist = X_clean_full[h_start : idx0 + 1]
    P_0_ends = X_hist[-1, [0, 3]].copy()
    U_fut = U_clean_full[idx0 + 1 : f_end]
    P_ends_fut = P_ends_full[idx0 + 1 : f_end]

    return {
        "X_hist": X_hist,
        "P_0_ends": P_0_ends,
        "U_fut": U_fut,
        "P_ends_fut": P_ends_fut,
        "t0_s": int(t0_s),
    }


def compute_ab_scada_diff(
    window_a: Mapping[str, Any],
    window_b: Optional[Mapping[str, Any]] = None,
    *,
    traj_900s: Optional[Union[Mapping[str, Any], pa.Table]] = None,
    cadence_s: int = 3600,
    sigma_p_bar: float = DEFAULT_SIGMA_P_BAR,
    sigma_m_kg_s: float = DEFAULT_SIGMA_M_KG_S,
    sigma_T_K: float = DEFAULT_SIGMA_T_K,
    outlet_deadband_K: float = DEFAULT_OUTLET_DEADBAND_K,
    eps_drift_manifest_kg_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare Virtual SCADA Projection A vs Clean Projection B (or Phase-1 coarsened truth).

    Supports single-window inputs ``X_hist: (L_H, 6)`` or batched windows ``(W, L_H, 6)``.
    Recovers empirical secular flowmeter drift ``mean(m_in_obs - m_in_clean)`` against
    ``eps_drift_kg_s`` with ``3 * sigma_m / sqrt(L_H)`` bound and detects exact ``0.0 K``
    outlet ``T_out_obs`` DCS deadband plateaus (SPEC-EDA-V1.0 E-05).
    """
    X_a_raw = np.asarray(window_a["X_hist"], dtype=np.float64)
    is_batched = X_a_raw.ndim == 3
    X_a = X_a_raw if is_batched else X_a_raw[None, :, :]
    n_win, L_H, n_ch = X_a.shape
    if n_ch != 6:
        raise ValueError(f"Expected X_hist with 6 channels, got shape {X_a_raw.shape}")

    U_a: Optional[np.ndarray] = None
    if "U_fut" in window_a and window_a["U_fut"] is not None:
        u_raw = np.asarray(window_a["U_fut"], dtype=np.float64)
        U_a = u_raw if u_raw.ndim == 3 else u_raw[None, :, :]
    L_F = int(U_a.shape[1]) if U_a is not None else 168

    # Resolve reference B (either explicit Projection B window or Phase-1 coarsened truth)
    ref_source = "projection_b"
    U_b: Optional[np.ndarray] = None
    if window_b is not None:
        X_b_raw = np.asarray(window_b["X_hist"], dtype=np.float64)
        X_b = X_b_raw if X_b_raw.ndim == 3 else X_b_raw[None, :, :]
        if "U_fut" in window_b and window_b["U_fut"] is not None:
            ub_raw = np.asarray(window_b["U_fut"], dtype=np.float64)
            U_b = ub_raw if ub_raw.ndim == 3 else ub_raw[None, :, :]
    elif traj_900s is not None:
        ref_source = "phase1_coarsened_truth"
        t0_raw = window_a.get("t0_s")
        if t0_raw is None:
            raise ValueError("window_a must include 't0_s' when diffing against traj_900s.")
        t0_arr = np.atleast_1d(np.asarray(t0_raw, dtype=np.int64)).ravel()
        if t0_arr.size != n_win:
            raise ValueError(f"t0_s length {t0_arr.size} != n_windows {n_win}")
        xb_list = []
        ub_list = []
        for t0_val in t0_arr:
            clean_w = extract_clean_window_from_trajectory(
                traj_900s, int(t0_val), L_H=L_H, L_F=L_F, cadence_s=cadence_s
            )
            xb_list.append(clean_w["X_hist"])
            ub_list.append(clean_w["U_fut"])
        X_b = np.stack(xb_list, axis=0)
        U_b = np.stack(ub_list, axis=0)
    else:
        raise ValueError("Provide either window_b or traj_900s for A/B SCADA diffing.")

    if X_b.shape != X_a.shape:
        raise ValueError(f"window_a X_hist shape {X_a.shape} != reference shape {X_b.shape}")

    X_diff = X_a - X_b  # (W, L_H, 6)
    U_diff = (U_a - U_b) if (U_a is not None and U_b is not None and U_a.shape == U_b.shape) else None

    # Resolve manifest eps_drift_kg_s
    manifest_drift: Optional[float] = None
    if eps_drift_manifest_kg_s is not None:
        manifest_drift = float(eps_drift_manifest_kg_s)
    elif "eps_drift_kg_s" in window_a and window_a["eps_drift_kg_s"] is not None:
        manifest_drift = float(np.mean(np.asarray(window_a["eps_drift_kg_s"], dtype=np.float64)))
    elif "lhs_eps_drift_prior_kg_s" in window_a and window_a["lhs_eps_drift_prior_kg_s"] is not None:
        manifest_drift = float(
            np.mean(np.asarray(window_a["lhs_eps_drift_prior_kg_s"], dtype=np.float64))
        )

    m_in_diff = X_diff[:, :, 1]  # m_in_obs - m_in_clean
    empirical_drift = float(np.mean(m_in_diff))
    bound_single_win = float(3.0 * float(sigma_m_kg_s) / math.sqrt(max(L_H, 1)))
    bound_pooled = float(3.0 * float(sigma_m_kg_s) / math.sqrt(max(m_in_diff.size, 1)))

    drift_error: Optional[float] = None
    within_3sigma: Optional[bool] = None
    if manifest_drift is not None:
        drift_error = float(empirical_drift - manifest_drift)
        within_3sigma = bool(abs(drift_error) <= bound_single_win)

    u_fut_m_in_bias: Optional[float] = (
        float(np.mean(U_diff[:, :, 0])) if U_diff is not None else None
    )

    # Channel-wise noise residual stats (removing manifest/empirical drift on m_in_obs)
    expected_sigmas = {
        "P_in": float(sigma_p_bar),
        "m_in_obs": float(sigma_m_kg_s),
        "T_in": float(sigma_T_K),
        "P_out": float(sigma_p_bar),
        "m_out": float(sigma_m_kg_s),
        "T_out": float(sigma_T_K),
    }
    channel_residuals: Dict[str, Dict[str, float]] = {}
    for ch_idx, ch_name in enumerate(X_HIST_CHANNELS):
        diff_ch = X_diff[:, :, ch_idx]
        if ch_name == "m_in_obs":
            offset = manifest_drift if manifest_drift is not None else empirical_drift
            noise_ch = diff_ch - offset
        else:
            noise_ch = diff_ch
        channel_residuals[ch_name] = {
            "mean": float(np.mean(diff_ch)),
            "noise_mean": float(np.mean(noise_ch)),
            "noise_std": float(np.std(noise_ch, ddof=1)) if noise_ch.size > 1 else 0.0,
            "rmse": float(np.sqrt(np.mean(noise_ch * noise_ch))),
            "max_abs": float(np.max(np.abs(noise_ch))),
            "expected_sigma": expected_sigmas[ch_name],
        }

    # DCS deadband staircase plateau analysis on outlet T_out_obs (channel 5)
    per_win_db_a = [detect_deadband_plateaus(X_a[w, :, 5], tol_K=0.0) for w in range(n_win)]
    per_win_db_b = [detect_deadband_plateaus(X_b[w, :, 5], tol_K=0.0) for w in range(n_win)]
    total_zero_steps_a = int(sum(d["n_zero_steps"] for d in per_win_db_a))
    total_steps_a = int(sum(d["n_steps"] for d in per_win_db_a))
    total_plateaus_a = int(sum(d["n_plateaus"] for d in per_win_db_a))
    max_plateau_len_a = int(max((d["max_plateau_len"] for d in per_win_db_a), default=0))
    total_zero_steps_b = int(sum(d["n_zero_steps"] for d in per_win_db_b))

    deadband_summary = {
        "deadband_K": float(outlet_deadband_K),
        "n_zero_steps_a": total_zero_steps_a,
        "n_zero_steps_b": total_zero_steps_b,
        "n_plateaus_a": total_plateaus_a,
        "max_plateau_len_a": max_plateau_len_a,
        "plateau_step_fraction_a": float(total_zero_steps_a / max(total_steps_a, 1)),
        "max_abs_T_out_diff_K": float(np.max(np.abs(X_diff[:, :, 5]))),
        "per_window_a": per_win_db_a[0] if not is_batched else per_win_db_a,
        "per_window_b": per_win_db_b[0] if not is_batched else per_win_db_b,
    }

    return {
        "reference_source": ref_source,
        "n_windows": n_win,
        "L_H": L_H,
        "L_F": L_F,
        "X_hist_a": X_a if is_batched else X_a[0],
        "X_hist_b": X_b if is_batched else X_b[0],
        "X_hist_diff": X_diff if is_batched else X_diff[0],
        "U_fut_a": (U_a if is_batched else U_a[0]) if U_a is not None else None,
        "U_fut_b": (U_b if is_batched else U_b[0]) if U_b is not None else None,
        "U_fut_diff": (U_diff if is_batched else U_diff[0]) if U_diff is not None else None,
        "empirical_drift_kg_s": empirical_drift,
        "manifest_eps_drift_kg_s": manifest_drift,
        "drift_error_kg_s": drift_error,
        "drift_3sigma_bound_kg_s": bound_single_win,
        "drift_3sigma_pooled_bound_kg_s": bound_pooled,
        "drift_within_3sigma": within_3sigma,
        "u_fut_m_in_bias_kg_s": u_fut_m_in_bias,
        "channel_residuals": channel_residuals,
        "deadband": deadband_summary,
    }


def _classify_norm_group(tensor_key: str) -> str:
    if tensor_key in ("X_hist", "P_0_ends", "U_fut"):
        return "inputs"
    if tensor_key in ("P_ends_fut", "mode_dP_bar"):
        return "targets"
    if tensor_key.startswith("mode_psi_"):
        return "modal_psi"
    if tensor_key.startswith("delta_F_seg_"):
        return "delta_F_seg"
    if tensor_key in ("m0_eos", "linepack_kg"):
        return "linepack"
    return "other"


def build_normalization_table(
    normalization: Mapping[str, Any],
    *,
    variance_floor: Optional[float] = None,
    expand_channels: bool = True,
) -> pd.DataFrame:
    """Build searchable Welford normalization table across all 84 keys in `normalization.json`."""
    stats = normalization.get("stats", {}) if isinstance(normalization, Mapping) else {}
    floor = (
        float(variance_floor)
        if variance_floor is not None
        else float(normalization.get("min_std_threshold", MIN_VARIANCE_FLOOR))
    )

    rows: List[Dict[str, Any]] = []
    for key in sorted(stats.keys()):
        entry = stats[key]
        if not isinstance(entry, Mapping):
            continue
        group = _classify_norm_group(key)
        means = np.atleast_1d(np.asarray(entry.get("mean"), dtype=np.float64))
        stds = np.atleast_1d(np.asarray(entry.get("std"), dtype=np.float64))
        mins = np.atleast_1d(np.asarray(entry.get("min", np.nan), dtype=np.float64))
        maxs = np.atleast_1d(np.asarray(entry.get("max", np.nan), dtype=np.float64))
        p01s = np.atleast_1d(np.asarray(entry.get("p01", np.nan), dtype=np.float64))
        p99s = np.atleast_1d(np.asarray(entry.get("p99", np.nan), dtype=np.float64))
        count = int(entry.get("count", 0))
        channels = entry.get("channels")

        if expand_channels and means.size > 1:
            for idx in range(means.size):
                ch = (
                    str(channels[idx])
                    if isinstance(channels, Sequence) and idx < len(channels)
                    else f"ch{idx}"
                )
                sd = float(stds[idx])
                rows.append(
                    {
                        "tensor_key": key,
                        "channel": ch,
                        "label": f"{key}[{ch}]",
                        "group": group,
                        "mean": float(means[idx]),
                        "std": sd,
                        "min": float(mins[idx]) if idx < mins.size else np.nan,
                        "max": float(maxs[idx]) if idx < maxs.size else np.nan,
                        "p01": float(p01s[idx]) if idx < p01s.size else np.nan,
                        "p99": float(p99s[idx]) if idx < p99s.size else np.nan,
                        "count": count,
                        "variance_floor": floor,
                        "floor_ratio": float(sd / floor) if floor > 0.0 else np.inf,
                        "above_floor": bool(np.isfinite(sd) and sd > floor),
                    }
                )
        else:
            sd = float(np.min(stds))
            rows.append(
                {
                    "tensor_key": key,
                    "channel": ",".join(str(c) for c in channels) if channels else "",
                    "label": key,
                    "group": group,
                    "mean": float(np.mean(means)),
                    "std": sd,
                    "min": float(np.nanmin(mins)),
                    "max": float(np.nanmax(maxs)),
                    "p01": float(np.nanmin(p01s)),
                    "p99": float(np.nanmax(p99s)),
                    "count": count,
                    "variance_floor": floor,
                    "floor_ratio": float(sd / floor) if floor > 0.0 else np.inf,
                    "above_floor": bool(np.isfinite(sd) and sd > floor),
                }
            )
    return pd.DataFrame(rows)


def summarize_normalization_health(
    normalization: Mapping[str, Any],
    *,
    variance_floor: Optional[float] = None,
) -> Dict[str, Any]:
    """Summarize Gate C.3 train-only normalization health across all 84 tensor keys."""
    df_ch = build_normalization_table(
        normalization, variance_floor=variance_floor, expand_channels=True
    )
    floor = (
        float(variance_floor)
        if variance_floor is not None
        else float(normalization.get("min_std_threshold", MIN_VARIANCE_FLOOR))
    )
    stats = normalization.get("stats", {}) if isinstance(normalization, Mapping) else {}
    min_row = df_ch.loc[df_ch["std"].idxmin()] if not df_ch.empty else None
    n_below = int((~df_ch["above_floor"]).sum()) if not df_ch.empty else 0
    return {
        "source_split": str(normalization.get("source_split", "unknown")),
        "n_tensor_keys": int(len(stats)),
        "n_channel_entries": int(len(df_ch)),
        "n_train_windows": int(normalization.get("n_train_windows", 0)),
        "variance_floor": floor,
        "global_min_std": float(min_row["std"]) if min_row is not None else None,
        "global_min_std_label": str(min_row["label"]) if min_row is not None else None,
        "min_floor_ratio": float(min_row["floor_ratio"]) if min_row is not None else None,
        "n_below_floor": n_below,
        "passes_gate_c3": bool(
            str(normalization.get("source_split", "")) == "train"
            and len(stats) == 84
            and n_below == 0
        ),
    }


# ==============================================================================
# Module 4: ISO/IEC 5259-2:2024 Assurance Scorecard & MHE Identifiability Lab
# ==============================================================================


def _short_metric_id(metric_id: str) -> str:
    parts = str(metric_id).split("-")
    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}"
    return str(metric_id)


def _safe_upper_margin(limit: Optional[float], measured: Optional[float], exact_cap: float = 1e4) -> Tuple[float, bool]:
    if limit is None or measured is None:
        return 1.0, False
    lim = float(limit)
    val = float(measured)
    if not (np.isfinite(lim) and np.isfinite(val)):
        return 0.0, False
    if val <= 0.0:
        return float(exact_cap), True
    return float(lim / val), False


def _safe_lower_margin(measured: Optional[float], floor: Optional[float]) -> float:
    if measured is None or floor is None:
        return 1.0
    val = float(measured)
    fl = float(floor)
    if not (np.isfinite(val) and np.isfinite(fl)) or fl <= 0.0:
        return 0.0
    return float(val / fl)


def extract_iso_5259_scorecard(
    qa_report: Mapping[str, Any],
    dataset_card: Optional[Mapping[str, Any]] = None,
    prepare_card: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Extract the 12-Gate ISO/IEC 5259-2:2024 scorecard and safety margins (`QM-A0`..`QM-D2`)."""
    del dataset_card, prepare_card  # accepted for API symmetry & future enrichment
    metrics = qa_report.get("iso_5259_2_metrics", []) if isinstance(qa_report, Mapping) else []
    rows: List[Dict[str, Any]] = []

    for m in metrics:
        mid = str(m.get("metric_id", ""))
        short = _short_metric_id(mid)
        iso_char = str(m.get("iso_characteristic", ""))
        gate = str(m.get("gate", ""))
        passed = bool(m.get("passed", False))
        val = m.get("value", {}) if isinstance(m.get("value"), Mapping) else {}
        thr = m.get("threshold", {}) if isinstance(m.get("threshold"), Mapping) else {}
        detail = str(m.get("detail", ""))

        margin = 1.0 if passed else 0.1
        margin_kind = "binary"
        margin_capped = False
        measured_summary = ""
        threshold_summary = ""
        sub_margins: Dict[str, float] = {}

        if short == "QM-A0":
            av = float(val.get("assets_verified", 0))
            ar = float(thr.get("assets_required", 4))
            margin = av / max(ar, 1.0)
            margin_kind = "measured/floor"
            measured_summary = f"{int(av)}/{int(ar)} assets, git={str(val.get('git_sha', ''))[:8]}"
            threshold_summary = f">= {int(ar)} locked assets"
        elif short == "QM-A1":
            ov = float(val.get("overall", 0.0))
            mc = float(val.get("min_cell", ov))
            mf = float(val.get("min_family", ov))
            ov_min = float(thr.get("overall_min", 0.92))
            c_min = float(thr.get("cell_min", 0.80))
            sub_margins = {
                "overall": _safe_lower_margin(ov, ov_min),
                "min_cell": _safe_lower_margin(mc, c_min),
                "min_family": _safe_lower_margin(mf, c_min),
            }
            margin = min(sub_margins.values())
            margin_kind = "measured/floor"
            measured_summary = f"overall={ov * 100:.1f}%, min_cell={mc * 100:.1f}%"
            threshold_summary = f">= {ov_min * 100:.0f}% overall, >= {c_min * 100:.0f}% cell"
        elif short == "QM-B1":
            dp = float(val.get("max_dp_dt_bar_s", 0.0))
            df = float(val.get("max_df_dt_kg_s2", 0.0))
            dp_lim = float(thr.get("max_dp_dt", 0.05))
            df_lim = float(thr.get("max_df_dt", 2.0))
            m_dp, c1 = _safe_upper_margin(dp_lim, dp)
            m_df, c2 = _safe_upper_margin(df_lim, df)
            sub_margins = {"max_dp_dt": m_dp, "max_df_dt": m_df}
            margin = min(m_dp, m_df)
            margin_capped = c1 and c2
            margin_kind = "limit/measured"
            measured_summary = f"|dP/dt|={dp:.2e} bar/s, |dF/dt|={df:.3f} kg/s^2"
            threshold_summary = f"<= {dp_lim} bar/s, <= {df_lim} kg/s^2"
        elif short == "QM-B2":
            baro = float(val.get("max_eps_baro", 0.0))
            breath = float(val.get("max_eps_breath", 0.0))
            baro_lim = float(thr.get("max_eps_baro_lt", 5e-4))
            breath_lim = float(thr.get("max_eps_breath_lt", 0.025))
            m_baro, c1 = _safe_upper_margin(baro_lim, baro)
            m_breath, c2 = _safe_upper_margin(breath_lim, breath)
            sub_margins = {"barotropic": m_baro, "breathing": m_breath}
            margin = min(m_baro, m_breath)
            margin_capped = c1 and c2
            margin_kind = "limit/measured"
            measured_summary = f"baro={baro * 100:.4f}%, breath={breath * 100:.2f}%"
            threshold_summary = f"baro < {baro_lim * 100:.2f}%, breath < {breath_lim * 100:.2f}%"
        elif short == "QM-B3":
            dm = float(val.get("min_post_prefix_dm_kg_s", 0.0))
            dm_lim = float(thr.get("min_dm_kg_s", 1.0))
            margin = _safe_lower_margin(dm, dm_lim)
            margin_kind = "measured/floor"
            measured_summary = f"min |dm|={dm:.2f} kg/s, still |dP/dt|={val.get('max_still_dp_dt', 0.0):.1e}"
            threshold_summary = f">= {dm_lim:.1f} kg/s, ODD in [q05, q95]"
        elif short == "QM-B4":
            fs = float(val.get("frac_steady", 0.0))
            fa = float(val.get("frac_active", 0.0))
            c2_val = val.get("pooled_cond_2")
            fs_min = float(thr.get("min_steady_frac", 0.10))
            fa_min = float(thr.get("min_active_frac", 0.50))
            c2_lim = float(thr.get("max_cond_2", 500.0))
            m_fs = _safe_lower_margin(fs, fs_min)
            m_fa = _safe_lower_margin(fa, fa_min)
            m_cond, _ = _safe_upper_margin(c2_lim, c2_val)
            sub_margins = {"frac_steady": m_fs, "frac_active": m_fa, "pooled_cond_2": m_cond}
            margin = min(sub_margins.values())
            margin_kind = "limit/measured"
            measured_summary = (
                f"steady={fs * 100:.1f}%, active={fa * 100:.1f}%, cond2={float(c2_val):.2f}"
                if c2_val is not None
                else f"steady={fs * 100:.1f}%, active={fa * 100:.1f}%"
            )
            threshold_summary = f"steady>={fs_min * 100:.0f}%, active>={fa_min * 100:.0f}%, cond2<{c2_lim:.0f}"
        elif short == "QM-C1":
            dx = float(val.get("max_diff_X_hist", 0.0) or 0.0)
            dp0 = float(val.get("max_diff_P_0_ends", 0.0) or 0.0)
            worst = max(dx, dp0)
            if passed and worst == 0.0:
                margin = 1000.0
                margin_capped = True
                margin_kind = "exact_zero"
            else:
                margin, margin_capped = _safe_upper_margin(1e-12, worst, exact_cap=1000.0)
                margin_kind = "limit/measured"
            measured_summary = f"max |dX_hist|={dx:.1e}, |dP0|={dp0:.1e}"
            threshold_summary = "Exact 0.0 & disjoint splits"
        elif short == "QM-C2":
            keys = val.get("model_input_keys", [])
            margin = 1.0 if passed else 0.1
            margin_kind = "binary"
            measured_summary = f"keys={sorted(str(k) for k in keys)}"
            threshold_summary = "Strict SCADA allowlist + negative guard"
        elif short == "QM-C3":
            gmin = float(val.get("global_min_std", 0.0))
            floor = float(thr.get("min_std_gt", MIN_VARIANCE_FLOOR))
            margin = _safe_lower_margin(gmin, floor)
            margin_kind = "measured/floor"
            measured_summary = f"min_std={gmin:.2e} ({val.get('source_split', 'train')})"
            threshold_summary = f"> {floor:.1e} (train-only bijection)"
        elif short == "QM-C4":
            margin = 1.0 if passed else 0.1
            margin_kind = "binary"
            measured_summary = f"3 causal baselines finite ({val.get('wall_s', '?')}s)"
            threshold_summary = "All splits & classes finite"
        elif short == "QM-D1":
            m0_err = float(val.get("max_m0_eos_rel_err", 0.0))
            g_kc = float(val.get("max_abs_grad_kc", 0.0))
            m0_lim = float(thr.get("m0_eos_rel_lt", 1e-4))
            g_lim = float(thr.get("grad_kc_le", 1e-12))
            m_m0, c1 = _safe_upper_margin(m0_lim, m0_err)
            m_gkc, c2 = _safe_upper_margin(g_lim, g_kc)
            sub_margins = {"m0_eos_parity": m_m0, "grad_kc": m_gkc}
            margin = min(m_m0, m_gkc)
            margin_capped = c1 and c2
            margin_kind = "limit/measured"
            measured_summary = f"m0_err={m0_err:.2e}, |dP/dk_c|={g_kc:.1e}"
            threshold_summary = f"m0_err<{m0_lim:.0e}, |dP/dk_c|<={g_lim:.0e}"
        elif short == "QM-D2":
            wps = float(val.get("windows_per_sec", 0.0))
            min_w = float(thr.get("min_win_s", 2000.0))
            tgt_w = float(thr.get("target_win_s", 3000.0))
            margin = _safe_lower_margin(wps, min_w)
            sub_margins = {"vs_floor": margin, "vs_target": _safe_lower_margin(wps, tgt_w)}
            margin_kind = "measured/floor"
            measured_summary = f"{wps:.1f} win/s"
            threshold_summary = f">= {min_w:.0f} floor (target {tgt_w:.0f})"
        else:
            measured_summary = str(val)
            threshold_summary = str(thr)

        if margin_kind == "exact_zero":
            margin_label = "Exact 0.0 (PASS)"
        elif margin_kind == "binary":
            margin_label = "PASS (1.0×)" if passed else "FAIL"
        elif margin_capped:
            margin_label = f"≥{margin:.0f}×"
        elif margin >= 100.0:
            margin_label = f"{margin:.0f}×"
        else:
            margin_label = f"{margin:.2f}×"

        rows.append(
            {
                "metric_id": mid,
                "short_id": short,
                "iso_characteristic": iso_char,
                "gate": gate,
                "passed": passed,
                "safety_margin": float(max(margin, 1e-6)),
                "margin_label": margin_label,
                "margin_kind": margin_kind,
                "margin_capped": margin_capped,
                "measured_summary": measured_summary,
                "threshold_summary": threshold_summary,
                "sub_margins": sub_margins,
                "detail": detail,
                "raw_value": val,
                "raw_threshold": thr,
            }
        )

    return pd.DataFrame(rows)


def compute_excitation_energy_buckets(
    a_tau: np.ndarray,
    *,
    steady_max: float = A_TAU_STEADY_MAX,
    heavy_min: float = A_TAU_HEAVY_MIN,
    active_min: float = A_TAU_ACTIVE_MIN,
    zero_floor: float = 1.0e-16,
) -> Dict[str, Any]:
    """Bucket window excitation energy `log10(a(tau))` into steady/mild/heavy regimes."""
    arr = np.asarray(a_tau, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n_windows": 0,
            "a_tau": np.empty(0, dtype=np.float64),
            "log10_a_tau": np.empty(0, dtype=np.float64),
            "regimes": np.empty(0, dtype=object),
            "counts": {"steady_state": 0, "mild_transient": 0, "heavy_transient": 0},
            "fractions": {"steady_state": 0.0, "mild_transient": 0.0, "heavy_transient": 0.0},
            "frac_active_ge_1e_9": 0.0,
            "passes_steady_floor": False,
            "passes_active_floor": False,
        }

    is_steady = arr <= float(steady_max)
    is_heavy = arr >= float(heavy_min)
    is_mild = (~is_steady) & (~is_heavy)
    is_active = arr >= float(active_min)

    regimes = np.where(
        is_steady,
        "steady_state",
        np.where(is_heavy, "heavy_transient", "mild_transient"),
    ).astype(object)
    log10_vals = np.log10(np.maximum(arr, float(zero_floor)))

    counts = {
        "steady_state": int(np.sum(is_steady)),
        "mild_transient": int(np.sum(is_mild)),
        "heavy_transient": int(np.sum(is_heavy)),
    }
    fractions = {k: float(v / n) for k, v in counts.items()}
    frac_active = float(np.mean(is_active))

    return {
        "n_windows": n,
        "a_tau": arr,
        "log10_a_tau": log10_vals,
        "regimes": regimes,
        "counts": counts,
        "fractions": fractions,
        "frac_active_ge_1e_9": frac_active,
        "passes_steady_floor": bool(fractions["steady_state"] >= 0.10),
        "passes_active_floor": bool(frac_active >= 0.50),
    }


def compute_mhe_gramian_ellipses(
    mhe_scenarios: Sequence[Mapping[str, Any]],
    *,
    sigma_p_bar: float = DEFAULT_SIGMA_P_BAR,
    confidence_level: float = 0.95,
    span_alpha: float = OMEGA_SPAN_ALPHA_EPS,
    span_kc: float = OMEGA_SPAN_KC,
    n_ellipse_pts: int = 128,
) -> Dict[str, Any]:
    """Compute MHE 2x2 sensitivity Gramian & confidence ellipses in `(delta_alpha_eps, delta_k_c)` space.

    When exact ``J_tilde`` (shape ``(M, 2)``) or ``gramian_2x2`` (shape ``(2, 2)``) is supplied on a
    scenario record, computes the exact physical covariance ``Sigma = sigma_p^2 * (J^T J)^{-1}``.
    When only ``qa_report.json`` summary records (``singular_values_scaled``, ``steady_dP_dalpha_l2_bar``,
    ``n_active_knots``) are available, constructs the physically aligned 2x2 confidence ellipse
    preserving the exact singular values and condition number ``cond_2(J_tilde^T J_tilde)``.
    """
    # Exact analytical chi^2(df=2) quantile: Q(p) = -2 * ln(1 - p) (avoids heavy scipy.stats import)
    p_conf = float(np.clip(float(confidence_level), 1e-6, 1.0 - 1e-12))
    chi2_scale = float(math.sqrt(-2.0 * math.log(1.0 - p_conf)))
    theta = np.linspace(0.0, 2.0 * math.pi, int(max(16, n_ellipse_pts)), dtype=np.float64)
    unit_circle = np.vstack((np.cos(theta), np.sin(theta)))  # (2, P)
    spans = np.array([float(span_alpha), float(span_kc)], dtype=np.float64)

    summary_rows: List[Dict[str, Any]] = []
    ellipses: Dict[str, Dict[str, Any]] = {}

    for sc in mhe_scenarios:
        sid = str(sc.get("scenario_id", ""))
        fam = str(sc.get("event_family", "unknown"))
        alpha_val = float(sc.get("alpha_eps", 1.0))
        kc_val = float(sc.get("k_c", 0.9215))
        n_active = int(sc.get("n_active_knots", 0))
        n_steady = int(sc.get("n_steady_knots", 49) or 49)
        steady_dalpha = sc.get("steady_dP_dalpha_l2_bar")
        steady_dkc = sc.get("steady_dP_dkc_inf_bar")

        gramian_phys: Optional[np.ndarray] = None
        source_mode = "svd_summary_aligned"

        if sc.get("J_tilde") is not None or sc.get("_J_tilde_active") is not None:
            j_tilde = np.asarray(
                sc.get("J_tilde") if sc.get("J_tilde") is not None else sc.get("_J_tilde_active"),
                dtype=np.float64,
            )
            if j_tilde.ndim == 2 and j_tilde.shape[1] == 2 and j_tilde.shape[0] >= 2:
                j_phys = j_tilde / spans[None, :]
                gramian_phys = j_phys.T @ j_phys
                s_vals = np.linalg.svd(j_tilde, compute_uv=False)
                sigma_1, sigma_2 = float(s_vals[0]), float(s_vals[1])
                source_mode = "exact_jacobian"
            else:
                sigma_1, sigma_2 = float("nan"), float("nan")
        elif sc.get("gramian_2x2") is not None:
            g_tilde = np.asarray(sc["gramian_2x2"], dtype=np.float64)
            if g_tilde.shape == (2, 2):
                inv_d = np.diag(1.0 / spans)
                gramian_phys = inv_d @ g_tilde @ inv_d
                eigs_t = np.sort(np.maximum(np.linalg.eigvalsh(g_tilde), 0.0))[::-1]
                sigma_1, sigma_2 = float(math.sqrt(eigs_t[0])), float(math.sqrt(eigs_t[1]))
                source_mode = "exact_gramian"
            else:
                sigma_1, sigma_2 = float("nan"), float("nan")
        else:
            sv = sc.get("singular_values_scaled")
            if sv is None or len(sv) < 2:
                continue
            sigma_1 = float(sv[0])
            sigma_2 = float(sv[1])

        if not (np.isfinite(sigma_1) and np.isfinite(sigma_2) and sigma_2 > 1e-15):
            continue

        cond_2 = float(sc.get("gramian_cond_2", (sigma_1 / sigma_2) ** 2))

        if gramian_phys is not None:
            # Exact covariance Sigma = sigma_p^2 * (J_phys^T J_phys)^{-1}
            eigvals, eigvecs = np.linalg.eigh(gramian_phys)
            eigvals = np.maximum(eigvals, 1e-18)
            cov_phys = (float(sigma_p_bar) ** 2) * (eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T)
            radii_phys = float(sigma_p_bar) * chi2_scale / np.sqrt(eigvals)  # [major, minor] since eigvals ascending
            pts = eigvecs @ (radii_phys[:, None] * unit_circle)
            delta_alpha_curve = pts[0]
            delta_kc_curve = pts[1]
            sigma_alpha_1s = float(math.sqrt(max(cov_phys[0, 0], 0.0)))
            sigma_kc_1s = float(math.sqrt(max(cov_phys[1, 1], 0.0)))
            semi_major = float(np.max(radii_phys))
            semi_minor = float(np.min(radii_phys))
        else:
            # Physically aligned ellipse from exact singular values (sigma_1 >= sigma_2) in scaled space.
            # Estimate active roughness sensitivity magnitude from steady ||dP/dalpha_eps||_2.
            alpha_is_weak_axis = True
            if steady_dalpha is not None and np.isfinite(float(steady_dalpha)):
                est_alpha_col = float(steady_dalpha) * math.sqrt(max(n_active, 1) / max(n_steady, 1)) * float(span_alpha)
                # Compare proximity to sigma_2 (weak) vs sigma_1 (strong) in log space
                dist_weak = abs(math.log(max(est_alpha_col, 1e-9)) - math.log(max(sigma_2, 1e-9)))
                dist_strong = abs(math.log(max(est_alpha_col, 1e-9)) - math.log(max(sigma_1, 1e-9)))
                alpha_is_weak_axis = dist_weak <= dist_strong

            r_scaled_major = float(sigma_p_bar) * chi2_scale / sigma_2
            r_scaled_minor = float(sigma_p_bar) * chi2_scale / sigma_1

            if alpha_is_weak_axis:
                # Weakly observable axis along alpha_eps (e.g., low-flow packing_unpacking)
                half_alpha = float(span_alpha) * r_scaled_major
                half_kc = float(span_kc) * r_scaled_minor
            else:
                half_alpha = float(span_alpha) * r_scaled_minor
                half_kc = float(span_kc) * r_scaled_major

            delta_alpha_curve = half_alpha * unit_circle[0]
            delta_kc_curve = half_kc * unit_circle[1]
            sigma_alpha_1s = half_alpha / chi2_scale
            sigma_kc_1s = half_kc / chi2_scale
            semi_major = max(half_alpha, half_kc)
            semi_minor = min(half_alpha, half_kc)

        summary_rows.append(
            {
                "scenario_id": sid,
                "event_family": fam,
                "alpha_eps": alpha_val,
                "k_c": kc_val,
                "n_active_knots": n_active,
                "steady_dP_dalpha_l2_bar": float(steady_dalpha) if steady_dalpha is not None else np.nan,
                "steady_dP_dkc_inf_bar": float(steady_dkc) if steady_dkc is not None else np.nan,
                "sigma_1": sigma_1,
                "sigma_2": sigma_2,
                "gramian_cond_2": cond_2,
                "sigma_alpha_1s": sigma_alpha_1s,
                "sigma_kc_1s": sigma_kc_1s,
                "semi_major_95": semi_major,
                "semi_minor_95": semi_minor,
                "ellipse_source": source_mode,
            }
        )
        ellipses[sid] = {
            "scenario_id": sid,
            "event_family": fam,
            "delta_alpha_eps": delta_alpha_curve,
            "delta_k_c": delta_kc_curve,
            "sigma_1": sigma_1,
            "sigma_2": sigma_2,
            "gramian_cond_2": cond_2,
            "sigma_alpha_1s": sigma_alpha_1s,
            "sigma_kc_1s": sigma_kc_1s,
            "ellipse_source": source_mode,
        }

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("gramian_cond_2", ascending=False).reset_index(drop=True)

    return {
        "summary_df": summary_df,
        "ellipses": ellipses,
        "sigma_p_bar": float(sigma_p_bar),
        "confidence_level": float(confidence_level),
        "chi2_scale": chi2_scale,
    }


# ==============================================================================
# Module 5: Gate C.4 Strictly Causal Reference Baselines
# ==============================================================================


def parse_baseline_scorecard(
    qa_report_or_scorecard: Mapping[str, Any],
) -> pd.DataFrame:
    """Parse Gate C.4 split x window-class baseline scorecard into a tidy DataFrame."""
    if not isinstance(qa_report_or_scorecard, Mapping):
        return pd.DataFrame()

    if "splits" in qa_report_or_scorecard:
        scorecard = qa_report_or_scorecard
    else:
        scorecard = (
            qa_report_or_scorecard.get("pillars", {})
            .get("pillar_c", {})
            .get("gate_c4_causal_baselines", {})
            .get("scorecard", {})
        )

    splits_map = scorecard.get("splits", {}) if isinstance(scorecard, Mapping) else {}
    rows: List[Dict[str, Any]] = []
    preferred_splits = [
        "val",
        "test",
        "ood_v4_0_amplitude",
        "ood_v4_0_corner_mhe",
        "ood_v4_0_functional_zeroshot",
    ]
    ordered_splits = [s for s in preferred_splits if s in splits_map] + sorted(
        s for s in splits_map.keys() if s not in preferred_splits
    )

    for sp_name in ordered_splits:
        sp_data = splits_map.get(sp_name, {})
        baselines_map = sp_data.get("baselines", {}) if isinstance(sp_data, Mapping) else {}
        for bname in BASELINE_NAMES:
            if bname not in baselines_map:
                continue
            b_entry = baselines_map[bname]
            for w_cls in ("overall", *WINDOW_CLASSES):
                m = b_entry.get(w_cls)
                if not isinstance(m, Mapping):
                    continue
                rows.append(
                    {
                        "split": str(sp_name),
                        "baseline": str(bname),
                        "window_class": str(w_cls),
                        "n_windows": int(m.get("n_windows", 0)),
                        "rmse_bar": float(m["rmse_bar"]) if m.get("rmse_bar") is not None else np.nan,
                        "mae_bar": float(m["mae_bar"]) if m.get("mae_bar") is not None else np.nan,
                        "p95_bar": float(m["p95_bar"]) if m.get("p95_bar") is not None else np.nan,
                        "p_in_rmse_bar": float(m["p_in_rmse_bar"])
                        if m.get("p_in_rmse_bar") is not None
                        else np.nan,
                        "p_out_rmse_bar": float(m["p_out_rmse_bar"])
                        if m.get("p_out_rmse_bar") is not None
                        else np.nan,
                        "predictions_all_finite": bool(m.get("predictions_all_finite", True)),
                    }
                )
    return pd.DataFrame(rows)


def compute_phantom_linepack_drift(
    eps_drift_kg_s: float,
    horizon_h: float = 168.0,
) -> Dict[str, float]:
    """Compute Phantom Linepack Drift Counter `Delta M_drift(H) = eps_drift * H` [tonnes]."""
    eps = float(eps_drift_kg_s)
    h = float(horizon_h)
    delta_kg = eps * h * 3600.0
    delta_tonnes = delta_kg / 1000.0
    return {
        "eps_drift_kg_s": eps,
        "horizon_h": h,
        "delta_m_drift_kg": delta_kg,
        "delta_m_drift_tonnes": delta_tonnes,
        "pct_of_nominal_linepack": 100.0 * delta_tonnes / NOMINAL_LINEPACK_TONNES,
    }


def compute_surrogate_metrics(
    P_ends_hat: np.ndarray,
    P_ends_true: np.ndarray,
) -> Dict[str, Any]:
    """Compute RMSE, MAE, p95, per-station RMSE, and horizon-step absolute error curves."""
    hat = np.asarray(P_ends_hat, dtype=np.float64)
    true = np.asarray(P_ends_true, dtype=np.float64)
    if hat.shape != true.shape or hat.ndim not in (2, 3) or hat.shape[-1] != 2:
        raise ValueError(
            f"Expected matching (L_F, 2) or (W, L_F, 2) arrays, got {hat.shape} vs {true.shape}"
        )
    err = hat - true
    abs_err = np.abs(err)
    if hat.ndim == 2:
        err_in = abs_err[:, 0]
        err_out = abs_err[:, 1]
        err_mean = 0.5 * (err_in + err_out)
        p_in_rmse = float(np.sqrt(np.mean(err[:, 0] ** 2)))
        p_out_rmse = float(np.sqrt(np.mean(err[:, 1] ** 2)))
    else:
        err_in = np.mean(abs_err[:, :, 0], axis=0)
        err_out = np.mean(abs_err[:, :, 1], axis=0)
        err_mean = 0.5 * (err_in + err_out)
        p_in_rmse = float(np.sqrt(np.mean(err[:, :, 0] ** 2)))
        p_out_rmse = float(np.sqrt(np.mean(err[:, :, 1] ** 2)))

    return {
        "rmse_bar": float(np.sqrt(np.mean(err * err))),
        "mae_bar": float(np.mean(abs_err)),
        "p95_bar": float(np.percentile(abs_err, 95.0)),
        "p_in_rmse_bar": p_in_rmse,
        "p_out_rmse_bar": p_out_rmse,
        "horizon_abs_err_in_bar": err_in,
        "horizon_abs_err_out_bar": err_out,
        "horizon_abs_err_mean_bar": err_mean,
    }


def evaluate_window_baselines_live(
    window: Mapping[str, Any],
    *,
    cadence_s: float = 3600.0,
    external_pred_p_ends: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
    external_name: str = "external_surrogate",
    extra_predictions: Optional[Mapping[str, Union[np.ndarray, Mapping[str, Any]]]] = None,
    physics: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run all 3 Gate C.4 causal baselines live on one window + optional external surrogate(s)."""
    # Lazy import to avoid loading torch/numba on module import
    from data_generation.baselines import (
        get_baseline_physics_context,
        predict_causal_steady_weymouth,
        predict_damped_linear_extrap,
        predict_persistence,
    )

    x_raw = np.asarray(window["X_hist"], dtype=np.float64)
    p0_raw = np.asarray(window["P_0_ends"], dtype=np.float64)
    u_raw = np.asarray(window["U_fut"], dtype=np.float64)

    X_hist = x_raw if x_raw.ndim == 3 else x_raw[None, :, :]
    P_0_ends = p0_raw if p0_raw.ndim == 2 else p0_raw[None, :]
    U_fut = u_raw if u_raw.ndim == 3 else u_raw[None, :, :]

    if X_hist.shape[0] != 1:
        X_hist = X_hist[:1]
        P_0_ends = P_0_ends[:1]
        U_fut = U_fut[:1]

    L_F = int(U_fut.shape[1])
    dt_h = float(cadence_s) / 3600.0
    lead_h = np.arange(1, L_F + 1, dtype=np.float64) * dt_h

    P_true: Optional[np.ndarray] = None
    if "P_ends_fut" in window and window["P_ends_fut"] is not None:
        pt_raw = np.asarray(window["P_ends_fut"], dtype=np.float64)
        P_true = pt_raw[0] if pt_raw.ndim == 3 else pt_raw

    lp_true_kg: Optional[np.ndarray] = None
    if "linepack_kg" in window and window["linepack_kg"] is not None:
        lp_raw = np.asarray(window["linepack_kg"], dtype=np.float64)
        lp_true_kg = lp_raw[0] if lp_raw.ndim == 2 else lp_raw

    ctx = physics if physics is not None else get_baseline_physics_context()

    raw_preds = {
        "persistence": predict_persistence(
            X_hist, P_0_ends, U_fut, physics=ctx, cadence_s=float(cadence_s)
        ),
        "causal_steady_weymouth": predict_causal_steady_weymouth(
            X_hist, P_0_ends, U_fut, physics=ctx, cadence_s=float(cadence_s)
        ),
        "damped_linear_extrap": predict_damped_linear_extrap(
            X_hist, P_0_ends, U_fut, cadence_s=float(cadence_s)
        ),
    }

    predictions: Dict[str, np.ndarray] = {}
    metrics_by_model: Dict[str, Dict[str, Any]] = {}
    horizon_errors: Dict[str, Dict[str, np.ndarray]] = {}
    linepack_preds_kg: Dict[str, np.ndarray] = {
        "causal_steady_weymouth": np.asarray(
            raw_preds["causal_steady_weymouth"]["linepack_hat_kg"][0], dtype=np.float64
        )
    }
    mhe_hats: Dict[str, Dict[str, float]] = {}

    for bname, pdict in raw_preds.items():
        p_hat = np.asarray(pdict["P_ends_hat"][0], dtype=np.float64)
        predictions[bname] = p_hat
        if P_true is not None and P_true.shape == p_hat.shape and np.all(np.isfinite(P_true)):
            m = compute_surrogate_metrics(p_hat, P_true)
            horizon_errors[bname] = {
                "p_in": m.pop("horizon_abs_err_in_bar"),
                "p_out": m.pop("horizon_abs_err_out_bar"),
                "mean": m.pop("horizon_abs_err_mean_bar"),
            }
            metrics_by_model[bname] = m

    def _register_external(
        pred_obj: Union[np.ndarray, Mapping[str, Any]],
        fallback_label: str,
    ) -> None:
        ext_label = str(fallback_label)
        lp_vec: Optional[np.ndarray] = None
        hats: Dict[str, float] = {}
        if isinstance(pred_obj, Mapping):
            ext_label = str(pred_obj.get("model_name") or ext_label)
            raw_ext = pred_obj.get("P_ends_pred")
            if raw_ext is None and "P_in_pred" in pred_obj and "P_out_pred" in pred_obj:
                raw_ext = np.column_stack((pred_obj["P_in_pred"], pred_obj["P_out_pred"]))
            ext_arr = np.asarray(raw_ext, dtype=np.float64)
            raw_lp = pred_obj.get("linepack_pred_kg")
            if raw_lp is None:
                raw_lp = pred_obj.get("linepack_pred")
            if raw_lp is not None:
                lp_cand = np.asarray(raw_lp, dtype=np.float64).ravel()
                if lp_cand.shape == (L_F,) and np.any(np.isfinite(lp_cand)):
                    lp_vec = lp_cand
            for h_key in ("alpha_eps_hat", "k_c_hat", "eps_drift_hat"):
                hv = pred_obj.get(h_key)
                if hv is not None and np.isfinite(float(hv)):
                    hats[h_key] = float(hv)
        else:
            ext_arr = np.asarray(pred_obj, dtype=np.float64)
        if ext_arr.ndim == 3:
            ext_arr = ext_arr[0]
        elif ext_arr.ndim == 1 and ext_arr.size == L_F * 2:
            ext_arr = ext_arr.reshape(L_F, 2)
        if ext_arr.shape != (L_F, 2):
            raise ValueError(
                f"external_pred_p_ends must have shape ({L_F}, 2), got {ext_arr.shape}"
            )
        predictions[ext_label] = ext_arr
        if lp_vec is not None:
            linepack_preds_kg[ext_label] = lp_vec
        if hats:
            mhe_hats[ext_label] = hats
        if P_true is not None and P_true.shape == ext_arr.shape and np.all(np.isfinite(P_true)):
            m_ext = compute_surrogate_metrics(ext_arr, P_true)
            horizon_errors[ext_label] = {
                "p_in": m_ext.pop("horizon_abs_err_in_bar"),
                "p_out": m_ext.pop("horizon_abs_err_out_bar"),
                "mean": m_ext.pop("horizon_abs_err_mean_bar"),
            }
            if lp_vec is not None and lp_true_kg is not None and lp_true_kg.shape == lp_vec.shape:
                m_ext["linepack_rmse_t"] = float(
                    np.sqrt(np.mean(((lp_vec - lp_true_kg) / 1000.0) ** 2))
                )
            metrics_by_model[ext_label] = m_ext

    if external_pred_p_ends is not None:
        _register_external(external_pred_p_ends, external_name)
    if extra_predictions:
        for m_name, pred_obj in extra_predictions.items():
            _register_external(pred_obj, m_name)

    eps_drift = float(
        window.get("eps_drift_kg_s", window.get("lhs_eps_drift_prior_kg_s", 0.0)) or 0.0
    )
    phantom_drift = compute_phantom_linepack_drift(eps_drift, horizon_h=L_F * dt_h)

    return {
        "scenario_id": str(window.get("scenario_id", "")),
        "t0_s": int(window["t0_s"]) if window.get("t0_s") is not None else None,
        "window_class": str(window.get("window_class", "")),
        "cadence_s": float(cadence_s),
        "lead_h": lead_h,
        "P_0_ends": P_0_ends[0],
        "P_ends_true": P_true,
        "linepack_true_kg": lp_true_kg,
        "predictions": predictions,
        "metrics": metrics_by_model,
        "horizon_errors": horizon_errors,
        "linepack_weymouth_kg": linepack_preds_kg["causal_steady_weymouth"],
        "linepack_preds_kg": linepack_preds_kg,
        "mhe_hats": mhe_hats,
        "phantom_drift": phantom_drift,
    }


def evaluate_eval_predictions_scorecard(
    eval_bundle: Mapping[str, Any],
    projection_dir: Union[str, Path],
    *,
    splits: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate Colab ``predictions_eval.parquet`` bundle against ground-truth Phase-2 shards.

    Streams only the needed columns (``scenario_id``, ``t0_s``, ``window_class``,
    ``P_ends_fut``, optional ``linepack_kg``, ``alpha_eps``, ``k_c``, ``eps_drift_kg_s``)
    shard-by-shard so peak memory remains low even at 8k production scale.

    Returns a dictionary with:
    - ``scorecard_df``: tidy DataFrame matching :func:`parse_baseline_scorecard` columns
      (``split``, ``baseline``, ``window_class``, ``n_windows``, ``rmse_bar``, ``mae_bar``,
      ``p95_bar``, ``p_in_rmse_bar``, ``p_out_rmse_bar``, ``linepack_rmse_t``,
      ``predictions_all_finite``, ``model_type``).
    - ``mhe_summary_df``: per ``(split, model_name)`` MHE parameter recovery errors if
      ``alpha_eps_hat`` / ``k_c_hat`` / ``eps_drift_hat`` are populated.
    - ``matched_rows`` / ``unmatched_rows``: join coverage counts.
    """
    import pyarrow.parquet as pq

    meta_df = eval_bundle.get("meta_df")
    p_pred_all = eval_bundle.get("P_ends_pred")
    lp_pred_all = eval_bundle.get("linepack_pred_kg")
    if (
        meta_df is None
        or not isinstance(meta_df, pd.DataFrame)
        or meta_df.empty
        or p_pred_all is None
        or len(p_pred_all) == 0
    ):
        return {
            "scorecard_df": pd.DataFrame(),
            "mhe_summary_df": pd.DataFrame(),
            "matched_rows": 0,
            "unmatched_rows": 0,
        }

    pdir = Path(projection_dir)
    shards_root = pdir / "shards"
    if not shards_root.is_dir():
        return {
            "scorecard_df": pd.DataFrame(),
            "mhe_summary_df": pd.DataFrame(),
            "matched_rows": 0,
            "unmatched_rows": int(len(meta_df)),
        }

    # Index prediction row indices by (scenario_id, t0_s)
    pred_rows_by_key: Dict[Tuple[str, int], List[int]] = {}
    sids_list = meta_df["scenario_id"].astype(str).tolist()
    t0s_list = meta_df["t0_s"].astype(int).tolist()
    splits_list = meta_df["split"].astype(str).tolist() if "split" in meta_df.columns else [""] * len(meta_df)
    wcls_list = (
        meta_df["window_class"].astype(str).tolist()
        if "window_class" in meta_df.columns
        else [""] * len(meta_df)
    )
    models_list = meta_df["model_name"].astype(str).tolist()

    allowed_splits = {str(s) for s in splits} if splits is not None else None
    eval_splits_present = {s for s in splits_list if s}

    for idx, (sid, t0, sp) in enumerate(zip(sids_list, t0s_list, splits_list)):
        if allowed_splits is not None and sp and sp not in allowed_splits:
            continue
        pred_rows_by_key.setdefault((sid, t0), []).append(idx)

    # Determine which shard split folders need scanning
    split_dirs = [d for d in sorted(shards_root.iterdir()) if d.is_dir()]
    if allowed_splits is not None:
        split_dirs = [d for d in split_dirs if d.name in allowed_splits]
    elif eval_splits_present:
        # Only scan splits actually referenced by predictions_eval (skips giant train/ shards!)
        split_dirs = [d for d in split_dirs if d.name in eval_splits_present]
    else:
        # If predictions omitted split column, scan held-out splits before train
        non_train = [d for d in split_dirs if d.name != "train"]
        split_dirs = non_train if non_train else split_dirs

    # Online accumulators per (split, model_name, window_class)
    # Track exact sum-of-squares, sum-of-abs, and abs-error samples for exact p95
    accum: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    mhe_accum: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    matched_row_indices: set[int] = set()

    def _add_bucket(
        bucket_key: Tuple[str, str, str],
        err_2d: np.ndarray,
        lp_err_t: Optional[np.ndarray],
        is_finite: bool,
    ) -> None:
        st_b = accum.get(bucket_key)
        if st_b is None:
            st_b = {
                "n_windows": 0,
                "n_elems": 0,
                "n_steps": 0,
                "sq_all": 0.0,
                "abs_all": 0.0,
                "sq_in": 0.0,
                "sq_out": 0.0,
                "abs_chunks": [],
                "lp_sq_t": 0.0,
                "lp_n": 0,
                "all_finite": True,
            }
            accum[bucket_key] = st_b
        st_b["n_windows"] += 1
        if not is_finite:
            st_b["all_finite"] = False
            return
        abs_e = np.abs(err_2d)
        st_b["n_elems"] += int(err_2d.size)
        st_b["n_steps"] += int(err_2d.shape[0])
        st_b["sq_all"] += float(np.sum(err_2d * err_2d))
        st_b["abs_all"] += float(np.sum(abs_e))
        st_b["sq_in"] += float(np.sum(err_2d[:, 0] ** 2))
        st_b["sq_out"] += float(np.sum(err_2d[:, 1] ** 2))
        st_b["abs_chunks"].append(abs_e.astype(np.float32, copy=False).ravel())
        if lp_err_t is not None and np.all(np.isfinite(lp_err_t)):
            st_b["lp_sq_t"] += float(np.sum(lp_err_t * lp_err_t))
            st_b["lp_n"] += int(lp_err_t.size)

    has_hat_cols = {
        c: (c in meta_df.columns and bool(np.any(np.isfinite(meta_df[c].to_numpy(dtype=np.float64)))))
        for c in ("alpha_eps_hat", "k_c_hat", "eps_drift_hat")
    }
    hat_arrays = {
        c: meta_df[c].to_numpy(dtype=np.float64)
        for c, present in has_hat_cols.items()
        if present
    }

    for sp_dir in split_dirs:
        sp_name = sp_dir.name
        for shard_path in sorted(sp_dir.glob("*.parquet")):
            pf = pq.ParquetFile(shard_path, memory_map=False)
            schema_names = set(pf.schema_arrow.names)
            need_cols = [
                c
                for c in (
                    "scenario_id",
                    "t0_s",
                    "window_class",
                    "P_ends_fut",
                    "linepack_kg",
                    "alpha_eps",
                    "k_c",
                    "eps_drift_kg_s",
                )
                if c in schema_names
            ]
            if "scenario_id" not in need_cols or "t0_s" not in need_cols or "P_ends_fut" not in need_cols:
                del pf
                continue

            for rg_idx in range(pf.metadata.num_row_groups):
                # Check scalar keys first so unrelated row groups skip tensor decompression!
                key_tbl = pf.read_row_group(rg_idx, columns=["scenario_id", "t0_s"])
                rg_sids = key_tbl.column("scenario_id").to_pylist()
                rg_t0s = key_tbl.column("t0_s").to_numpy(zero_copy_only=False)
                del key_tbl

                hit_local: List[Tuple[int, List[int]]] = []
                for loc_i, (sid_v, t0_v) in enumerate(zip(rg_sids, rg_t0s)):
                    p_idxs = pred_rows_by_key.get((str(sid_v), int(t0_v)))
                    if p_idxs:
                        hit_local.append((loc_i, p_idxs))
                if not hit_local:
                    continue

                data_cols = [c for c in need_cols if c not in ("scenario_id", "t0_s")]
                rg_tbl = pf.read_row_group(rg_idx, columns=data_cols)
                loc_arr = pa.array([h[0] for h in hit_local], type=pa.int32())
                sub_tbl = rg_tbl.take(loc_arr)
                del rg_tbl

                n_hit = sub_tbl.num_rows
                p_col = sub_tbl.column("P_ends_fut").combine_chunks()
                p_flat = p_col.values.to_numpy(zero_copy_only=False)
                L_F_true = int(p_col.type.list_size) // 2
                p_true_mat = np.asarray(p_flat, dtype=np.float64).reshape(n_hit, L_F_true, 2)

                lp_true_mat: Optional[np.ndarray] = None
                if "linepack_kg" in sub_tbl.column_names:
                    lp_col = sub_tbl.column("linepack_kg").combine_chunks()
                    lp_true_mat = np.asarray(
                        lp_col.values.to_numpy(zero_copy_only=False), dtype=np.float64
                    ).reshape(n_hit, int(lp_col.type.list_size))

                wcls_true = (
                    sub_tbl.column("window_class").to_pylist()
                    if "window_class" in sub_tbl.column_names
                    else [""] * n_hit
                )
                true_alpha = (
                    sub_tbl.column("alpha_eps").to_numpy(zero_copy_only=False)
                    if "alpha_eps" in sub_tbl.column_names
                    else None
                )
                true_kc = (
                    sub_tbl.column("k_c").to_numpy(zero_copy_only=False)
                    if "k_c" in sub_tbl.column_names
                    else None
                )
                true_drift = (
                    sub_tbl.column("eps_drift_kg_s").to_numpy(zero_copy_only=False)
                    if "eps_drift_kg_s" in sub_tbl.column_names
                    else None
                )

                for hit_pos, (_, p_idxs) in enumerate(hit_local):
                    p_true = p_true_mat[hit_pos]
                    lp_true = lp_true_mat[hit_pos] if lp_true_mat is not None else None
                    wc_shard = str(wcls_true[hit_pos] or "")
                    for p_idx in p_idxs:
                        row_sp = splits_list[p_idx] or sp_name
                        if row_sp != sp_name:
                            continue
                        matched_row_indices.add(p_idx)
                        m_name = models_list[p_idx]
                        wc_eff = wcls_list[p_idx] or wc_shard
                        p_hat = np.asarray(p_pred_all[p_idx], dtype=np.float64)
                        if p_hat.shape != p_true.shape:
                            continue
                        finite_ok = bool(np.all(np.isfinite(p_hat)) and np.all(np.isfinite(p_true)))
                        err = p_hat - p_true if finite_ok else np.empty_like(p_true)

                        lp_err_t: Optional[np.ndarray] = None
                        if lp_pred_all is not None and lp_true is not None:
                            lp_hat = np.asarray(lp_pred_all[p_idx], dtype=np.float64)
                            if lp_hat.shape == lp_true.shape and np.all(np.isfinite(lp_hat)):
                                lp_err_t = (lp_hat - lp_true) / 1000.0

                        _add_bucket((sp_name, m_name, "overall"), err, lp_err_t, finite_ok)
                        if wc_eff:
                            _add_bucket((sp_name, m_name, wc_eff), err, lp_err_t, finite_ok)

                        # Optional MHE parameter error tracking
                        if hat_arrays:
                            mhe_b = mhe_accum.setdefault(
                                (sp_name, m_name),
                                {"alpha_err": [], "kc_err": [], "drift_err": []},
                            )
                            if "alpha_eps_hat" in hat_arrays and true_alpha is not None:
                                hv = float(hat_arrays["alpha_eps_hat"][p_idx])
                                if np.isfinite(hv) and np.isfinite(float(true_alpha[hit_pos])):
                                    mhe_b["alpha_err"].append(hv - float(true_alpha[hit_pos]))
                            if "k_c_hat" in hat_arrays and true_kc is not None:
                                hv = float(hat_arrays["k_c_hat"][p_idx])
                                if np.isfinite(hv) and np.isfinite(float(true_kc[hit_pos])):
                                    mhe_b["kc_err"].append(hv - float(true_kc[hit_pos]))
                            if "eps_drift_hat" in hat_arrays and true_drift is not None:
                                hv = float(hat_arrays["eps_drift_hat"][p_idx])
                                if np.isfinite(hv) and np.isfinite(float(true_drift[hit_pos])):
                                    mhe_b["drift_err"].append(hv - float(true_drift[hit_pos]))

                del sub_tbl
            del pf
            pa.default_memory_pool().release_unused()

    preferred_splits = [
        "val",
        "test",
        "ood_v4_0_amplitude",
        "ood_v4_0_corner_mhe",
        "ood_v4_0_functional_zeroshot",
    ]
    seen_splits = {k[0] for k in accum.keys()}
    ordered_splits = [s for s in preferred_splits if s in seen_splits] + sorted(
        s for s in seen_splits if s not in preferred_splits
    )
    ordered_models = list(dict.fromkeys(models_list))
    ordered_wcls = ("overall", *WINDOW_CLASSES)

    score_rows: List[Dict[str, Any]] = []
    for sp_name in ordered_splits:
        for m_name in ordered_models:
            for wc in ordered_wcls:
                st_b = accum.get((sp_name, m_name, wc))
                if st_b is None:
                    continue
                n_el = max(int(st_b["n_elems"]), 1)
                n_st = max(int(st_b["n_steps"]), 1)
                if st_b["abs_chunks"]:
                    p95_val = float(np.percentile(np.concatenate(st_b["abs_chunks"]), 95.0))
                else:
                    p95_val = np.nan
                lp_rmse_t = (
                    float(math.sqrt(st_b["lp_sq_t"] / st_b["lp_n"]))
                    if st_b["lp_n"] > 0
                    else np.nan
                )
                score_rows.append(
                    {
                        "split": sp_name,
                        "baseline": m_name,
                        "window_class": wc,
                        "n_windows": int(st_b["n_windows"]),
                        "rmse_bar": float(math.sqrt(st_b["sq_all"] / n_el)) if st_b["n_elems"] > 0 else np.nan,
                        "mae_bar": float(st_b["abs_all"] / n_el) if st_b["n_elems"] > 0 else np.nan,
                        "p95_bar": p95_val,
                        "p_in_rmse_bar": float(math.sqrt(st_b["sq_in"] / n_st)) if st_b["n_steps"] > 0 else np.nan,
                        "p_out_rmse_bar": float(math.sqrt(st_b["sq_out"] / n_st)) if st_b["n_steps"] > 0 else np.nan,
                        "linepack_rmse_t": lp_rmse_t,
                        "predictions_all_finite": bool(st_b["all_finite"]),
                        "model_type": "colab_surrogate",
                    }
                )

    mhe_rows: List[Dict[str, Any]] = []
    for sp_name in ordered_splits:
        for m_name in ordered_models:
            mb = mhe_accum.get((sp_name, m_name))
            if not mb or not any(mb.values()):
                continue
            def _mae(vals: List[float]) -> float:
                return float(np.mean(np.abs(vals))) if vals else np.nan
            def _rmse(vals: List[float]) -> float:
                return float(np.sqrt(np.mean(np.square(vals)))) if vals else np.nan
            mhe_rows.append(
                {
                    "split": sp_name,
                    "model_name": m_name,
                    "n_samples": max(len(mb["alpha_err"]), len(mb["kc_err"]), len(mb["drift_err"])),
                    "alpha_eps_mae": _mae(mb["alpha_err"]),
                    "alpha_eps_rmse": _rmse(mb["alpha_err"]),
                    "k_c_mae": _mae(mb["kc_err"]),
                    "k_c_rmse": _rmse(mb["kc_err"]),
                    "eps_drift_mae_kg_s": _mae(mb["drift_err"]),
                    "eps_drift_rmse_kg_s": _rmse(mb["drift_err"]),
                }
            )

    matched_cnt = len(matched_row_indices)
    return {
        "scorecard_df": pd.DataFrame(score_rows),
        "mhe_summary_df": pd.DataFrame(mhe_rows),
        "matched_rows": matched_cnt,
        "unmatched_rows": int(len(meta_df) - matched_cnt),
    }


def merge_baseline_and_surrogate_scorecards(
    baseline_df: Optional[pd.DataFrame],
    surrogate_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Combine Gate C.4 causal baselines with Colab GPU surrogate scorecards into one tidy table."""
    parts: List[pd.DataFrame] = []
    if baseline_df is not None and not baseline_df.empty:
        bdf = baseline_df.copy()
        if "model_type" not in bdf.columns:
            bdf["model_type"] = "causal_baseline"
        if "linepack_rmse_t" not in bdf.columns:
            bdf["linepack_rmse_t"] = np.nan
        parts.append(bdf)
    if surrogate_df is not None and not surrogate_df.empty:
        sdf = surrogate_df.copy()
        if "model_type" not in sdf.columns:
            sdf["model_type"] = "colab_surrogate"
        parts.append(sdf)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

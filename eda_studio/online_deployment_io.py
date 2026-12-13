"""Cached I/O and causal online-deployment simulation engine for EDA Studio Page 3.

Read-only data loader and live CPU surrogate rollout module powering the
"Online deployment simulation" page of PipeTwin-450 EDA Studio:

1. ``@st.cache_data`` loaders keyed on ``(path, st_mtime_ns)`` signatures for
   Raw SCADA telemetry (``data/scada_transient_317h.csv``) and the three
   precomputed 371h benchmark JSON bundles, with graceful degradation if any
   optional artifact is missing.
2. ``@st.cache_resource`` loader for frozen ``PI-GRU`` and ``PI-LSTM`` v2.3
   surrogates plus train-only ``PipelineNormalizer``, 38-mode DST-I basis, and
   GERG-2008 ``TorchPVTTable`` assets on CPU, safely guarded if checkpoints are
   absent.
3. Fast causal simulation slice helper :func:`get_deployment_snapshot` for
   scrubbing deployment clock ``t0`` across ``12..370 h``.
4. On-demand live PyTorch rollout :func:`run_live_causal_rollout` computing
   causal endpoint pressures, GERG-2008 EOS linepack, and exact barotropic FVM
   mass-conservation residuals ``r_mass(h)`` (``t/h``, ``kg/s``) and cumulative
   closure (``tonnes``, ``%`` of inventory) under ``M6_iukf``, ``Oracle θ*``,
   or user-defined custom ``(alpha_eps, k_c, eps_drift)`` what-if parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import streamlit as st

from eda_studio.io_layer import REPO_ROOT, path_mtime_ns


# ---------------------------------------------------------------------------
# Physical Constants, Canonical Defaults & Neutral Naming
# ---------------------------------------------------------------------------

BARG_TO_BAR_ABS_OFFSET: float = 1.01325
CELSIUS_TO_KELVIN_OFFSET: float = 273.15
LOOKBACK_L_H: int = 13  # [t0 - 12 .. t0] inclusive (12h causal lookback)
SETTLED_GATE_H: int = 60
SETTLED_MEAN_INVENTORY_T_DEFAULT: float = 21501.11

# Offline 1-D FVM PDE calibrated reference for data/scada_transient_317h.csv (policy="inlet")
OFFLINE_PDE_THETA_REF: Tuple[float, float, float] = (1.000137, 0.921482, 1.605457)
COLD_PRIOR_THETA: Tuple[float, float, float] = (1.10, 0.975, 0.75)

# Parameter bounds & half-widths matching pipetwin_train.data_loader.THETA_BOUNDS
THETA_BOUNDS: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
    (0.6, 1.6),
    (0.8, 1.15),
    (-1.5, 3.0),
)
THETA_HALF_WIDTHS: Tuple[float, float, float] = (0.5, 0.175, 2.25)

# Interactive slider bounds (min, max, step) for custom what-if parameter exploration
THETA_SLIDER_SPEC: Dict[str, Tuple[float, float, float]] = {
    "alpha_eps": (0.65, 1.55, 0.005),
    "k_c": (0.80, 1.15, 0.002),
    "eps_drift_kg_s": (-1.50, 3.00, 0.02),
}

SUPPORTED_ARCHS: Tuple[str, ...] = ("PI-GRU", "PI-LSTM")
SUPPORTED_HORIZONS_H: Tuple[int, ...] = (1, 24, 168)
SUPPORTED_REGIMES: Tuple[str, ...] = ("M6_iukf", "oracle", "custom")

DEPLOYMENT_MILESTONES: Dict[str, int] = {
    "Cold start (12h)": 12,
    "Settled gate (60h)": 60,
    "Mid rollout (168h)": 168,
    "Late converged (202h)": 202,
}

# Canonical repository artifact paths (relative to REPO_ROOT)
DEFAULT_SCADA_CSV: Path = REPO_ROOT / "data" / "scada_transient_317h.csv"
DEFAULT_BENCH_DIR: Path = (
    REPO_ROOT
    / "data"
    / "projections_prod"
    / "eval_runs"
    / "scada_371h_online_comparison_pi_lstm_vs_pi_gru"
)
DEFAULT_GRU_CKPT: Path = (
    REPO_ROOT
    / "data"
    / "projections_prod"
    / "eval_runs"
    / "pipetwin-v4-1-train-pi-gru-v2-3"
    / "runs"
    / "checkpoint_best.pt"
)
DEFAULT_LSTM_CKPT: Path = (
    REPO_ROOT
    / "data"
    / "projections_prod"
    / "eval_runs"
    / "pipetwin-v4-1-train-pi-lstm-v2-3"
    / "runs"
    / "checkpoint_best.pt"
)
DEFAULT_SCADA_PROJ_DIR: Path = (
    REPO_ROOT
    / "data"
    / "projections_prod"
    / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada"
)
DEFAULT_PVT_PATH: Path = (
    REPO_ROOT / "dist_kaggle" / "prod8k_scada" / "gerg2008_pvt_50x50_33ec2b8c.npz"
)
FALLBACK_PVT_PATH: Path = (
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)

PARITY_BUNDLE_NAME: str = "parity_and_bench_bundle.json"
TIMESERIES_BUNDLE_NAME: str = "timeseries_bundle.json"
MASS_CONS_BUNDLE_NAME: str = "mass_conservation_and_mape_bundle.json"

_CACHE_MAX_DATA_ENTRIES: int = 8
_CACHE_MAX_JSON_ENTRIES: int = 16
_CACHE_MAX_ROLLOUT_ENTRIES: int = 128
_CACHE_MAX_RESOURCE_ENTRIES: int = 2


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactStatus:
    """Availability and filesystem signature for one read-only artifact."""

    name: str
    path: str
    exists: bool
    mtime_ns: int
    size_bytes: int
    error: Optional[str] = None


@dataclass
class OnlineDeploymentBundlePack:
    """Loaded Raw SCADA telemetry plus the three 371h benchmark JSON bundles."""

    scada_df: pd.DataFrame
    parity_bundle: Dict[str, Any]
    timeseries_bundle: Dict[str, Any]
    mass_cons_bundle: Dict[str, Any]
    artifact_status: Dict[str, ArtifactStatus]
    missing_artifacts: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    settled_mean_inventory_t: float = SETTLED_MEAN_INVENTORY_T_DEFAULT
    pde_reference: Dict[str, float] = field(
        default_factory=lambda: {
            "alpha_eps": OFFLINE_PDE_THETA_REF[0],
            "k_c": OFFLINE_PDE_THETA_REF[1],
            "eps_drift_kg_s": OFFLINE_PDE_THETA_REF[2],
        }
    )
    cold_prior: Dict[str, float] = field(
        default_factory=lambda: {
            "alpha_eps": COLD_PRIOR_THETA[0],
            "k_c": COLD_PRIOR_THETA[1],
            "eps_drift_kg_s": COLD_PRIOR_THETA[2],
        }
    )
    n_rows: int = 0
    available_archs: Tuple[str, ...] = SUPPORTED_ARCHS
    resolved_paths: Dict[str, str] = field(default_factory=dict)

    @property
    def is_ready(self) -> bool:
        return isinstance(self.scada_df, pd.DataFrame) and not self.scada_df.empty

    @property
    def has_parity_bundle(self) -> bool:
        return bool(self.parity_bundle)

    @property
    def has_timeseries_bundle(self) -> bool:
        return bool(self.timeseries_bundle)

    @property
    def has_mass_cons_bundle(self) -> bool:
        return bool(self.mass_cons_bundle)


@dataclass
class SurrogateRuntimePack:
    """Frozen CPU surrogate models plus normalizer, DST-I basis, and PVT table."""

    ready: bool
    device: str
    models: Dict[str, Any] = field(default_factory=dict)
    model_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    normalizer: Any = None
    dsti: Any = None
    pvt_table: Any = None
    available_archs: Tuple[str, ...] = ()
    artifact_status: Dict[str, ArtifactStatus] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def has_arch(self, arch: str) -> bool:
        return normalize_arch_name(arch) in self.models


@dataclass
class LiveRolloutResult:
    """Result of one strictly causal live PyTorch surrogate rollout."""

    arch: str
    regime: str
    t0_h: int
    requested_horizon_h: int
    effective_horizon_h: int
    theta_used: Dict[str, float]
    theta_ref: Dict[str, float]
    t_fut_h: np.ndarray
    p_in_pred_bar: np.ndarray
    p_out_pred_bar: np.ndarray
    dp_pred_bar: np.ndarray
    p_in_raw_bar: np.ndarray
    p_out_raw_bar: np.ndarray
    dp_raw_bar: np.ndarray
    p_in_pde_bar: np.ndarray
    p_out_pde_bar: np.ndarray
    dp_pde_bar: np.ndarray
    linepack_pred_t: np.ndarray
    linepack_pde_t: np.ndarray
    lead_mc_h: np.ndarray
    r_mass_th: np.ndarray
    r_mass_kg_s: np.ndarray
    cum_mass_t: np.ndarray
    cum_mass_pct_inv: np.ndarray
    metrics: Dict[str, Any]
    wall_ms: float
    source: str = "live_pytorch"
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.effective_horizon_h > 0


@dataclass
class DeploymentSnapshot:
    """Causal deployment state slice at cursor ``t0_h`` for interactive UI & plots."""

    t0_h: int
    horizon_h: int
    effective_horizon_h: int
    archs: Tuple[str, ...]
    regime: str
    is_settled: bool
    current_telemetry: Dict[str, Any]
    history_df: pd.DataFrame
    lookback_df: pd.DataFrame
    lookback_range_h: Tuple[int, int]
    forecast_range_h: Tuple[int, int]
    forecast_df: pd.DataFrame
    active_theta: Dict[str, Dict[str, Any]]
    theta_ref: Dict[str, float]
    cold_prior: Dict[str, float]
    live_1h_traces: Dict[str, Dict[str, np.ndarray]]
    live_rollouts: Dict[str, LiveRolloutResult]
    live_kpis: Dict[str, Any]
    mass_conservation_summary: Dict[str, Any]
    status_notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Normalization & Math Helpers
# ---------------------------------------------------------------------------


def normalize_arch_name(arch: str) -> str:
    """Normalize architecture identifiers to canonical ``'PI-GRU'`` or ``'PI-LSTM'``."""
    tok = str(arch or "").strip().lower().replace("_", "-")
    if "gru" in tok:
        return "PI-GRU"
    if "lstm" in tok:
        return "PI-LSTM"
    return str(arch).strip() or "PI-GRU"


def normalize_regime_name(regime: str) -> str:
    """Normalize calibration regime names to ``'M6_iukf'``, ``'oracle'``, or ``'custom'``."""
    tok = str(regime or "").strip().lower()
    if "oracle" in tok or "θ*" in tok or "theta*" in tok or "pde_theta" in tok:
        return "oracle"
    if "custom" in tok or "what-if" in tok or "what_if" in tok or "override" in tok:
        return "custom"
    return "M6_iukf"


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _artifact_status(name: str, path: Path, error: Optional[str] = None) -> ArtifactStatus:
    try:
        st_res = path.stat()
        exists = path.exists()
        mtime_ns = int(st_res.st_mtime_ns)
        size_bytes = int(st_res.st_size) if path.is_file() else 0
    except OSError:
        exists = False
        mtime_ns = 0
        size_bytes = 0
    return ArtifactStatus(
        name=name,
        path=str(path),
        exists=exists,
        mtime_ns=mtime_ns,
        size_bytes=size_bytes,
        error=error,
    )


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


def _classify_scada_regimes(
    q_in: np.ndarray,
    p_in_barg: np.ndarray,
    p_out_barg: np.ndarray,
) -> np.ndarray:
    """Stratify hourly SCADA timestamps into neutral operational regimes."""
    p_mean = 0.5 * (np.asarray(p_in_barg, dtype=np.float64) + np.asarray(p_out_barg, dtype=np.float64))
    dp_dt = np.gradient(p_mean, 1.0) if p_mean.size >= 2 else np.zeros_like(p_mean)
    labels = np.full(q_in.size, "Nominal / Quasi-Steady", dtype=object)
    labels[dp_dt < -0.10] = "Depletion (dP/dt < -0.10 bar/h)"
    labels[dp_dt > 0.10] = "Repressurization (dP/dt > +0.10 bar/h)"
    labels[np.asarray(q_in, dtype=np.float64) < 90.0] = "Supply Drop (Q_in < 90 kg/s)"
    return labels


def compute_normalized_theta_error(
    theta: Sequence[float],
    theta_ref: Sequence[float] = OFFLINE_PDE_THETA_REF,
) -> float:
    """Compute dimensionless L2 parameter error ``||Delta theta||_2`` matching ``timeseries_bundle.json``."""
    da = (float(theta[0]) - float(theta_ref[0])) / THETA_HALF_WIDTHS[0]
    dk = (float(theta[1]) - float(theta_ref[1])) / THETA_HALF_WIDTHS[1]
    dd = (float(theta[2]) - float(theta_ref[2])) / THETA_HALF_WIDTHS[2]
    return float(math.sqrt(da * da + dk * dk + dd * dd))


def compute_rmse_mape(pred: np.ndarray, target: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Compute exact RMSE and MAPE (%) over finite paired samples."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(t) & (np.abs(t) > 1.0e-9)
    if not np.any(mask):
        return None, None
    err = p[mask] - t[mask]
    rmse = float(np.sqrt(np.mean(err * err)))
    mape = float(np.mean(np.abs(err) / np.abs(t[mask])) * 100.0)
    return rmse, mape


def compute_trailing_mean_1d(vals: Sequence[float], window: int = 12) -> np.ndarray:
    """Causal trailing mean over finite entries (matches benchmark 12h trailing MAPE)."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    w = max(1, int(window))
    for i in range(arr.shape[0]):
        seg = arr[max(0, i - w + 1) : i + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[i] = float(np.mean(fin))
    return out


# ---------------------------------------------------------------------------
# Path Resolution (Respects Studio CLI Projections Dir with Prod Fallback)
# ---------------------------------------------------------------------------


def _first_existing(candidates: Sequence[Path], *, expect_dir: bool = False) -> Path:
    for cand in candidates:
        if expect_dir and cand.is_dir():
            return cand
        if (not expect_dir) and cand.is_file():
            return cand
    return candidates[0]


def resolve_online_deployment_paths(
    *,
    projections_dir: Optional[Union[str, Path]] = None,
    scada_csv_path: Optional[Union[str, Path]] = None,
    bench_dir: Optional[Union[str, Path]] = None,
    gru_ckpt_path: Optional[Union[str, Path]] = None,
    lstm_ckpt_path: Optional[Union[str, Path]] = None,
    scada_proj_dir: Optional[Union[str, Path]] = None,
    pvt_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Resolve canonical paths with graceful fallback to ``data/projections_prod/``."""
    proj_root = Path(projections_dir) if projections_dir is not None else (REPO_ROOT / "data" / "projections_prod")

    scada_csv = Path(scada_csv_path) if scada_csv_path is not None else DEFAULT_SCADA_CSV

    if bench_dir is not None:
        resolved_bench = Path(bench_dir)
    else:
        resolved_bench = _first_existing(
            [
                proj_root / "eval_runs" / "scada_371h_online_comparison_pi_lstm_vs_pi_gru",
                DEFAULT_BENCH_DIR,
            ],
            expect_dir=True,
        )

    if gru_ckpt_path is not None:
        resolved_gru = Path(gru_ckpt_path)
    else:
        resolved_gru = _first_existing(
            [
                proj_root / "eval_runs" / "pipetwin-v4-1-train-pi-gru-v2-3" / "runs" / "checkpoint_best.pt",
                DEFAULT_GRU_CKPT,
            ],
            expect_dir=False,
        )

    if lstm_ckpt_path is not None:
        resolved_lstm = Path(lstm_ckpt_path)
    else:
        resolved_lstm = _first_existing(
            [
                proj_root / "eval_runs" / "pipetwin-v4-1-train-pi-lstm-v2-3" / "runs" / "checkpoint_best.pt",
                DEFAULT_LSTM_CKPT,
            ],
            expect_dir=False,
        )

    if scada_proj_dir is not None:
        resolved_scada_proj = Path(scada_proj_dir)
    else:
        resolved_scada_proj = _first_existing(
            [
                proj_root / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada",
                DEFAULT_SCADA_PROJ_DIR,
            ],
            expect_dir=True,
        )

    if pvt_path is not None:
        resolved_pvt = Path(pvt_path)
    else:
        resolved_pvt = _first_existing([DEFAULT_PVT_PATH, FALLBACK_PVT_PATH], expect_dir=False)

    return {
        "scada_csv": scada_csv,
        "bench_dir": resolved_bench,
        "parity_bundle": resolved_bench / PARITY_BUNDLE_NAME,
        "timeseries_bundle": resolved_bench / TIMESERIES_BUNDLE_NAME,
        "mass_cons_bundle": resolved_bench / MASS_CONS_BUNDLE_NAME,
        "gru_ckpt": resolved_gru,
        "lstm_ckpt": resolved_lstm,
        "scada_proj_dir": resolved_scada_proj,
        "pvt_path": resolved_pvt,
    }


# ---------------------------------------------------------------------------
# 1. @st.cache_data Loaders (Keyed by File mtime Signatures)
# ---------------------------------------------------------------------------


@st.cache_data(max_entries=_CACHE_MAX_DATA_ENTRIES, show_spinner=False)
def load_scada_telemetry_df(scada_csv_str: str, mtime_ns: int) -> pd.DataFrame:
    """Load ``data/scada_transient_317h.csv`` into a strictly SI / bar-abs DataFrame.

    Converts ``P_barg + 1.01325 -> bar abs`` and ``T_C + 273.15 -> K``, and
    appends causal trapezoidal quadrature channels and neutral operational
    regime classifications.
    """
    del mtime_ns
    csv_p = Path(scada_csv_str)
    if not csv_p.is_file():
        return pd.DataFrame()

    raw = pd.read_csv(csv_p)
    required = ("TIME_H", "INLET Q", "INLET P", "INLET T", "OUTLET Q", "OUTLET P", "OUTLET T")
    if any(col not in raw.columns for col in required):
        missing = [col for col in required if col not in raw.columns]
        raise ValueError(f"SCADA CSV missing required columns {missing}: {csv_p}")

    t_h = np.rint(raw["TIME_H"].to_numpy(dtype=np.float64)).astype(np.int64)
    q_in = raw["INLET Q"].to_numpy(dtype=np.float64)
    p_in_barg = raw["INLET P"].to_numpy(dtype=np.float64)
    t_in_c = raw["INLET T"].to_numpy(dtype=np.float64)
    q_out = raw["OUTLET Q"].to_numpy(dtype=np.float64)
    p_out_barg = raw["OUTLET P"].to_numpy(dtype=np.float64)
    t_out_c = raw["OUTLET T"].to_numpy(dtype=np.float64)

    p_in_bar = p_in_barg + BARG_TO_BAR_ABS_OFFSET
    p_out_bar = p_out_barg + BARG_TO_BAR_ABS_OFFSET
    t_in_k = t_in_c + CELSIUS_TO_KELVIN_OFFSET
    t_out_k = t_out_c + CELSIUS_TO_KELVIN_OFFSET

    regimes = _classify_scada_regimes(q_in, p_in_barg, p_out_barg)

    return pd.DataFrame(
        {
            "t_h": t_h,
            "p_in_bar": p_in_bar,
            "p_out_bar": p_out_bar,
            "dp_bar": p_in_bar - p_out_bar,
            "p_in_barg": p_in_barg,
            "p_out_barg": p_out_barg,
            "q_in_kg_s": q_in,
            "q_out_kg_s": q_out,
            "t_in_k": t_in_k,
            "t_out_k": t_out_k,
            "t_in_c": t_in_c,
            "t_out_c": t_out_c,
            "q_in_quad_kg_s": _causal_trapezoidal_quad(q_in),
            "q_out_quad_kg_s": _causal_trapezoidal_quad(q_out),
            "t_in_quad_k": _causal_trapezoidal_quad(t_in_k),
            "t_out_quad_k": _causal_trapezoidal_quad(t_out_k),
            "regime": regimes,
        }
    )


@st.cache_data(max_entries=_CACHE_MAX_JSON_ENTRIES, show_spinner=False)
def load_json_bundle(path_str: str, mtime_ns: int) -> Tuple[Dict[str, Any], Optional[str]]:
    """Load one JSON benchmark bundle safely, returning ``(doc, error_msg)``."""
    del mtime_ns
    p = Path(path_str)
    if not p.is_file():
        return {}, f"Missing benchmark bundle: {p}"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {}, f"Invalid JSON root type in {p.name} (expected object)"
        return doc, None
    except Exception as exc:
        return {}, f"Failed to parse {p.name}: {exc}"


@st.cache_data(max_entries=_CACHE_MAX_DATA_ENTRIES, show_spinner=False)
def _cached_assemble_bundle_pack(
    scada_csv_str: str,
    parity_str: str,
    timeseries_str: str,
    mass_cons_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> OnlineDeploymentBundlePack:
    del mtime_sig

    scada_p = Path(scada_csv_str)
    parity_p = Path(parity_str)
    ts_p = Path(timeseries_str)
    mc_p = Path(mass_cons_str)

    missing: List[str] = []
    warnings: List[str] = []

    scada_err: Optional[str] = None
    try:
        scada_df = load_scada_telemetry_df(scada_csv_str, path_mtime_ns(scada_p)).copy()
        if scada_df.empty:
            scada_err = f"SCADA CSV not found: {scada_p}"
            missing.append("scada_csv")
            warnings.append(scada_err)
    except Exception as exc:
        scada_df = pd.DataFrame()
        scada_err = f"Failed to load SCADA CSV: {exc}"
        missing.append("scada_csv")
        warnings.append(scada_err)

    parity_doc, parity_err = load_json_bundle(parity_str, path_mtime_ns(parity_p))
    if parity_err:
        missing.append("parity_bundle")
        warnings.append(parity_err)

    ts_doc, ts_err = load_json_bundle(timeseries_str, path_mtime_ns(ts_p))
    if ts_err:
        missing.append("timeseries_bundle")
        warnings.append(ts_err)

    mc_doc, mc_err = load_json_bundle(mass_cons_str, path_mtime_ns(mc_p))
    if mc_err:
        missing.append("mass_cons_bundle")
        warnings.append(mc_err)

    # Align 1-D FVM PDE continuous pressure and linepack onto scada_df if available
    if not scada_df.empty:
        n_rows = len(scada_df)
        pde_in = np.full(n_rows, np.nan, dtype=np.float64)
        pde_out = np.full(n_rows, np.nan, dtype=np.float64)
        lp_pde = np.full(n_rows, np.nan, dtype=np.float64)

        pde_cont = parity_doc.get("pde_continuous") if isinstance(parity_doc, dict) else None
        if isinstance(pde_cont, Mapping):
            pin_raw = pde_cont.get("p_in_bar")
            pout_raw = pde_cont.get("p_out_bar")
            if isinstance(pin_raw, list) and len(pin_raw) >= n_rows:
                pde_in = np.asarray(pin_raw[:n_rows], dtype=np.float64)
            if isinstance(pout_raw, list) and len(pout_raw) >= n_rows:
                pde_out = np.asarray(pout_raw[:n_rows], dtype=np.float64)

        ts_scada = ts_doc.get("scada") if isinstance(ts_doc, dict) else None
        if isinstance(ts_scada, Mapping):
            lp_raw = ts_scada.get("lp_pde_t")
            if isinstance(lp_raw, list) and len(lp_raw) >= n_rows:
                lp_pde = np.asarray(lp_raw[:n_rows], dtype=np.float64)

        scada_df["p_in_pde_bar"] = pde_in
        scada_df["p_out_pde_bar"] = pde_out
        scada_df["dp_pde_bar"] = pde_in - pde_out
        scada_df["lp_pde_t"] = lp_pde

    settled_inv = _safe_float(mc_doc.get("settled_mean_inventory_t")) or SETTLED_MEAN_INVENTORY_T_DEFAULT

    ts_ref = ts_doc.get("pde_reference") if isinstance(ts_doc.get("pde_reference"), Mapping) else {}
    pde_ref = {
        "alpha_eps": _safe_float(ts_ref.get("alpha_eps")) or OFFLINE_PDE_THETA_REF[0],
        "k_c": _safe_float(ts_ref.get("k_c")) or OFFLINE_PDE_THETA_REF[1],
        "eps_drift_kg_s": _safe_float(ts_ref.get("eps_drift_kg_s")) or OFFLINE_PDE_THETA_REF[2],
    }

    ts_prior = ts_doc.get("cold_prior") if isinstance(ts_doc.get("cold_prior"), Mapping) else {}
    cold_prior = {
        "alpha_eps": _safe_float(ts_prior.get("alpha_eps")) or COLD_PRIOR_THETA[0],
        "k_c": _safe_float(ts_prior.get("k_c")) or COLD_PRIOR_THETA[1],
        "eps_drift_kg_s": _safe_float(ts_prior.get("eps_drift_kg_s")) or COLD_PRIOR_THETA[2],
    }

    avail_archs: List[str] = []
    for cand in SUPPORTED_ARCHS:
        if (
            cand in (parity_doc.get("models") or {})
            or cand in (ts_doc.get("models") or {})
            or cand in (mc_doc.get("models") or {})
        ):
            avail_archs.append(cand)
    if not avail_archs:
        avail_archs = list(SUPPORTED_ARCHS)

    status_map = {
        "scada_csv": _artifact_status("scada_csv", scada_p, scada_err),
        "parity_bundle": _artifact_status("parity_bundle", parity_p, parity_err),
        "timeseries_bundle": _artifact_status("timeseries_bundle", ts_p, ts_err),
        "mass_cons_bundle": _artifact_status("mass_cons_bundle", mc_p, mc_err),
    }

    return OnlineDeploymentBundlePack(
        scada_df=scada_df,
        parity_bundle=parity_doc,
        timeseries_bundle=ts_doc,
        mass_cons_bundle=mc_doc,
        artifact_status=status_map,
        missing_artifacts=missing,
        warnings=warnings,
        settled_mean_inventory_t=float(settled_inv),
        pde_reference=pde_ref,
        cold_prior=cold_prior,
        n_rows=int(len(scada_df)),
        available_archs=tuple(avail_archs),
        resolved_paths={
            "scada_csv": str(scada_p),
            "parity_bundle": str(parity_p),
            "timeseries_bundle": str(ts_p),
            "mass_cons_bundle": str(mc_p),
        },
    )


def load_online_deployment_bundles(
    *,
    projections_dir: Optional[Union[str, Path]] = None,
    scada_csv_path: Optional[Union[str, Path]] = None,
    bench_dir: Optional[Union[str, Path]] = None,
) -> OnlineDeploymentBundlePack:
    """Load Raw SCADA telemetry and all 3 benchmark bundles via ``@st.cache_data``."""
    paths = resolve_online_deployment_paths(
        projections_dir=projections_dir,
        scada_csv_path=scada_csv_path,
        bench_dir=bench_dir,
    )
    sig = tuple(
        (key, path_mtime_ns(paths[key]))
        for key in ("scada_csv", "parity_bundle", "timeseries_bundle", "mass_cons_bundle")
    )
    return _cached_assemble_bundle_pack(
        str(paths["scada_csv"]),
        str(paths["parity_bundle"]),
        str(paths["timeseries_bundle"]),
        str(paths["mass_cons_bundle"]),
        sig,
    )


# ---------------------------------------------------------------------------
# 2. @st.cache_resource Loader for Frozen PI-GRU & PI-LSTM CPU Surrogates
# ---------------------------------------------------------------------------


def _ensure_kaggle_lib_on_path() -> None:
    kaggle_lib = str((REPO_ROOT / "kaggle" / "lib").resolve())
    if kaggle_lib not in sys.path:
        sys.path.insert(0, kaggle_lib)


@st.cache_resource(max_entries=_CACHE_MAX_RESOURCE_ENTRIES, show_spinner=False)
def _cached_load_surrogate_runtime(
    gru_ckpt_str: str,
    lstm_ckpt_str: str,
    scada_proj_str: str,
    pvt_path_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> SurrogateRuntimePack:
    """Load frozen float32 CPU surrogates + normalizer/DST-I/PVT assets safely."""
    del mtime_sig

    gru_p = Path(gru_ckpt_str)
    lstm_p = Path(lstm_ckpt_str)
    proj_p = Path(scada_proj_str)
    pvt_p = Path(pvt_path_str)

    status: Dict[str, ArtifactStatus] = {
        "gru_ckpt": _artifact_status("gru_ckpt", gru_p),
        "lstm_ckpt": _artifact_status("lstm_ckpt", lstm_p),
        "scada_proj_dir": _artifact_status("scada_proj_dir", proj_p),
        "pvt_path": _artifact_status("pvt_path", pvt_p),
    }
    errors: List[str] = []

    try:
        _ensure_kaggle_lib_on_path()
        import torch
        from pipetwin_train.calibration_bench.runner import load_frozen_surrogate
        from pipetwin_train.data_loader import PipelineNormalizer, discover_projection_assets
        from pipetwin_train.models import unwrap_model
        from pipetwin_train.physics import DSTIReconstructor, TorchPVTTable
    except Exception as exc:
        msg = f"PyTorch / pipetwin_train runtime unavailable for live rollouts: {exc}"
        errors.append(msg)
        return SurrogateRuntimePack(
            ready=False,
            device="cpu",
            artifact_status=status,
            errors=errors,
        )

    device = torch.device("cpu")

    if not proj_p.is_dir():
        errors.append(f"Projection asset directory missing: {proj_p}")
    if not pvt_p.is_file():
        errors.append(f"GERG-2008 PVT lookup table missing: {pvt_p}")
    if errors:
        return SurrogateRuntimePack(
            ready=False,
            device="cpu",
            artifact_status=status,
            errors=errors,
        )

    try:
        direct_norm = proj_p / "normalization.json"
        direct_mb = proj_p / "modal_basis.npz"
        if direct_norm.is_file() and direct_mb.is_file() and pvt_p.is_file():
            norm_path = direct_norm
            mb_path = direct_mb
            resolved_pvt = pvt_p
        else:
            assets = discover_projection_assets(projection_dir=proj_p, pvt_path=pvt_p)
            norm_path = assets["normalization_path"]
            mb_path = assets["modal_basis_path"]
            resolved_pvt = assets["pvt_path"]
        normalizer = PipelineNormalizer.from_json(norm_path, verbose=False).to(device)
        dsti = DSTIReconstructor(mb_path, verbose=False).to(device)
        pvt_table = TorchPVTTable(resolved_pvt).to(device)
    except Exception as exc:
        errors.append(f"Failed to initialize normalizer / DST-I / PVT assets: {exc}")
        return SurrogateRuntimePack(
            ready=False,
            device="cpu",
            artifact_status=status,
            errors=errors,
        )

    models: Dict[str, Any] = {}
    model_meta: Dict[str, Dict[str, Any]] = {}
    for arch_label, ckpt_p, key_name in (
        ("PI-GRU", gru_p, "gru_ckpt"),
        ("PI-LSTM", lstm_p, "lstm_ckpt"),
    ):
        if not ckpt_p.is_file():
            err_msg = f"Frozen {arch_label} checkpoint absent: {ckpt_p}"
            errors.append(err_msg)
            status[key_name] = _artifact_status(key_name, ckpt_p, err_msg)
            continue
        try:
            model, meta = load_frozen_surrogate(ckpt_p, normalizer, dsti, pvt_table, device)
            models[arch_label] = unwrap_model(model)
            model_meta[arch_label] = meta
        except Exception as exc:
            err_msg = f"Failed to load {arch_label} checkpoint ({ckpt_p.name}): {exc}"
            errors.append(err_msg)
            status[key_name] = _artifact_status(key_name, ckpt_p, err_msg)

    return SurrogateRuntimePack(
        ready=bool(models),
        device="cpu",
        models=models,
        model_meta=model_meta,
        normalizer=normalizer,
        dsti=dsti,
        pvt_table=pvt_table,
        available_archs=tuple(models.keys()),
        artifact_status=status,
        errors=errors,
    )


def load_surrogate_runtime(
    *,
    projections_dir: Optional[Union[str, Path]] = None,
    gru_ckpt_path: Optional[Union[str, Path]] = None,
    lstm_ckpt_path: Optional[Union[str, Path]] = None,
    scada_proj_dir: Optional[Union[str, Path]] = None,
    pvt_path: Optional[Union[str, Path]] = None,
) -> SurrogateRuntimePack:
    """Load cached frozen CPU surrogates and physics assets via ``@st.cache_resource``."""
    paths = resolve_online_deployment_paths(
        projections_dir=projections_dir,
        gru_ckpt_path=gru_ckpt_path,
        lstm_ckpt_path=lstm_ckpt_path,
        scada_proj_dir=scada_proj_dir,
        pvt_path=pvt_path,
    )
    norm_p = paths["scada_proj_dir"] / "normalization.json"
    basis_p = paths["scada_proj_dir"] / "modal_basis.npz"
    sig = (
        ("gru_ckpt", path_mtime_ns(paths["gru_ckpt"])),
        ("lstm_ckpt", path_mtime_ns(paths["lstm_ckpt"])),
        ("normalization", path_mtime_ns(norm_p)),
        ("modal_basis", path_mtime_ns(basis_p)),
        ("pvt_path", path_mtime_ns(paths["pvt_path"])),
    )
    return _cached_load_surrogate_runtime(
        str(paths["gru_ckpt"]),
        str(paths["lstm_ckpt"]),
        str(paths["scada_proj_dir"]),
        str(paths["pvt_path"]),
        sig,
    )


# ---------------------------------------------------------------------------
# Parameter Lookup, KPI Extraction & Summary Table Helpers
# ---------------------------------------------------------------------------


def get_active_theta_at(
    bundle_pack: OnlineDeploymentBundlePack,
    arch: str,
    t0_h: int,
    regime: str = "M6_iukf",
    theta_override: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Return strictly causal active parameter estimate ``theta_hat(t0)`` for ``arch``."""
    arch_k = normalize_arch_name(arch)
    reg_k = normalize_regime_name(regime)
    ref = bundle_pack.pde_reference
    ref_tuple = (ref["alpha_eps"], ref["k_c"], ref["eps_drift_kg_s"])
    prior = bundle_pack.cold_prior

    if reg_k == "custom" and theta_override is not None and len(theta_override) == 3:
        a_v, kc_v, dr_v = (float(theta_override[0]), float(theta_override[1]), float(theta_override[2]))
        return {
            "arch": arch_k,
            "regime": "custom",
            "alpha_eps": a_v,
            "k_c": kc_v,
            "eps_drift_kg_s": dr_v,
            "alpha_std": 0.0,
            "kc_std": 0.0,
            "drift_std": 0.0,
            "err_alpha": abs(a_v - ref_tuple[0]),
            "err_kc": abs(kc_v - ref_tuple[1]),
            "err_drift": abs(dr_v - ref_tuple[2]),
            "norm_theta_err": compute_normalized_theta_error((a_v, kc_v, dr_v), ref_tuple),
            "last_update_t_h": int(t0_h),
        }

    if reg_k == "oracle":
        return {
            "arch": arch_k,
            "regime": "oracle",
            "alpha_eps": float(ref_tuple[0]),
            "k_c": float(ref_tuple[1]),
            "eps_drift_kg_s": float(ref_tuple[2]),
            "alpha_std": 0.0,
            "kc_std": 0.0,
            "drift_std": 0.0,
            "err_alpha": 0.0,
            "err_kc": 0.0,
            "err_drift": 0.0,
            "norm_theta_err": 0.0,
            "last_update_t_h": int(t0_h),
        }

    # Causal M6_iukf lookup from timeseries_bundle.json
    ptl = (
        (bundle_pack.timeseries_bundle.get("models") or {})
        .get(arch_k, {})
        .get("M6_iukf", {})
        .get("param_timeline")
    )
    if isinstance(ptl, Mapping) and ptl.get("t_h"):
        t_param = np.asarray(ptl["t_h"], dtype=np.int64)
        idx = int(np.searchsorted(t_param, int(t0_h), side="right") - 1)
        idx = max(0, min(idx, len(t_param) - 1))
        a_v = float(ptl["alpha_eps"][idx])
        kc_v = float(ptl["k_c"][idx])
        dr_v = float(ptl["eps_drift"][idx])
        a_std = float(ptl["alpha_std"][idx]) if "alpha_std" in ptl else 0.0
        kc_std = float(ptl["kc_std"][idx]) if "kc_std" in ptl else 0.0
        dr_std = float(ptl["drift_std"][idx]) if "drift_std" in ptl else 0.0
        err_a = float(ptl["err_alpha"][idx]) if "err_alpha" in ptl else abs(a_v - ref_tuple[0])
        err_k = float(ptl["err_kc"][idx]) if "err_kc" in ptl else abs(kc_v - ref_tuple[1])
        err_d = float(ptl["err_drift"][idx]) if "err_drift" in ptl else abs(dr_v - ref_tuple[2])
        norm_err = (
            float(ptl["norm_theta_err"][idx])
            if "norm_theta_err" in ptl
            else compute_normalized_theta_error((a_v, kc_v, dr_v), ref_tuple)
        )
        return {
            "arch": arch_k,
            "regime": "M6_iukf",
            "alpha_eps": a_v,
            "k_c": kc_v,
            "eps_drift_kg_s": dr_v,
            "alpha_std": a_std,
            "kc_std": kc_std,
            "drift_std": dr_std,
            "err_alpha": err_a,
            "err_kc": err_k,
            "err_drift": err_d,
            "norm_theta_err": norm_err,
            "last_update_t_h": int(t_param[idx]),
        }

    # Graceful fallback to cold prior if timeseries_bundle is missing
    a_v, kc_v, dr_v = prior["alpha_eps"], prior["k_c"], prior["eps_drift_kg_s"]
    return {
        "arch": arch_k,
        "regime": "M6_iukf",
        "alpha_eps": a_v,
        "k_c": kc_v,
        "eps_drift_kg_s": dr_v,
        "alpha_std": 0.28868,
        "kc_std": 0.10104,
        "drift_std": 1.299,
        "err_alpha": abs(a_v - ref_tuple[0]),
        "err_kc": abs(kc_v - ref_tuple[1]),
        "err_drift": abs(dr_v - ref_tuple[2]),
        "norm_theta_err": compute_normalized_theta_error((a_v, kc_v, dr_v), ref_tuple),
        "last_update_t_h": 12,
    }


def _settled_linepack_mape_stats(
    bundle_pack: OnlineDeploymentBundlePack,
    arch: str,
) -> Dict[str, Optional[float]]:
    """Compute settled (t >= 61h / t0 >= 60h) 1h & 168h Linepack MAPE (%) from timeseries_bundle."""
    arch_k = normalize_arch_name(arch)
    m_doc = (bundle_pack.timeseries_bundle.get("models") or {}).get(arch_k, {}).get("M6_iukf", {})
    out: Dict[str, Optional[float]] = {"lp_1h_mape_pct": None, "lp_168h_mape_pct": None}

    h1 = m_doc.get("hourly_1h")
    if isinstance(h1, Mapping) and h1.get("t_h") and h1.get("lp_1h_ape_pct"):
        t_arr = np.asarray(h1["t_h"], dtype=np.int64)
        ape = np.asarray(h1["lp_1h_ape_pct"], dtype=np.float64)
        mask = (t_arr >= SETTLED_GATE_H + 1) & np.isfinite(ape)
        if np.any(mask):
            out["lp_1h_mape_pct"] = float(np.mean(ape[mask]))

    r168 = m_doc.get("rolling_168h")
    if isinstance(r168, Mapping) and r168.get("t0_h") and r168.get("lp_168h_mape_pct"):
        t0_arr = np.asarray(r168["t0_h"], dtype=np.int64)
        mape = np.asarray(r168["lp_168h_mape_pct"], dtype=np.float64)
        mask = (t0_arr >= SETTLED_GATE_H) & np.isfinite(mape)
        if np.any(mask):
            out["lp_168h_mape_pct"] = float(np.mean(mape[mask]))

    return out


def build_settled_summary_table(bundle_pack: OnlineDeploymentBundlePack) -> pd.DataFrame:
    """Build unified 5-model settled summary table vs. Raw SCADA & barotropic mass closure."""
    mc = bundle_pack.mass_cons_bundle
    pde_mc = mc.get("pde_continuous") if isinstance(mc, Mapping) else None
    models_mc = mc.get("models") if isinstance(mc, Mapping) else None

    rows: List[Dict[str, Any]] = []

    if isinstance(pde_mc, Mapping):
        hs = list(pde_mc.get("horizons_h") or [])
        h_rmse = list(pde_mc.get("horizon_lead_rmse_bar") or [])
        h_mape = list(pde_mc.get("horizon_lead_mape_pct") or [])
        mc_stat = pde_mc.get("mass_conservation_168h_settled") or {}

        def _pick(arr: List[Any], h_target: int) -> Optional[float]:
            if h_target in hs:
                idx = hs.index(h_target)
                return _safe_float(arr[idx]) if idx < len(arr) else None
            return None

        rows.append(
            {
                "Model": "1-D FVM PDE",
                "Architecture": "1-D FVM PDE",
                "Calibration": "Offline calibrated",
                "1h RMSE (bar)": _pick(h_rmse, 1),
                "1h MAPE (%)": _pick(h_mape, 1),
                "24h RMSE (bar)": _pick(h_rmse, 24),
                "24h MAPE (%)": _pick(h_mape, 24),
                "168h Roll RMSE (bar)": _safe_float(pde_mc.get("roll_168h_rmse_bar")),
                "168h Roll MAPE (%)": _safe_float(pde_mc.get("roll_168h_mape_pct")),
                "168h Lead RMSE (bar)": _pick(h_rmse, 168),
                "168h Lead MAPE (%)": _pick(h_mape, 168),
                "1h LP MAPE (%)": 0.0,
                "168h LP MAPE (%)": 0.0,
                "Mass Hourly RMS (t/h)": _safe_float(mc_stat.get("hourly_rms_th")),
                "Mass Hourly RMS (kg/s)": _safe_float(mc_stat.get("hourly_rms_kg_s")),
                "Mass 168h |C| (t)": _safe_float(mc_stat.get("final_168h_mean_abs_cum_t")),
                "Mass 168h |C| (% inv)": _safe_float(mc_stat.get("final_168h_mean_abs_cum_pct_inv")),
            }
        )

    if isinstance(models_mc, Mapping):
        model_order = (
            ("PI-GRU", "PI-GRU", "Online M6_iukf"),
            ("PI-GRU-Oracle", "PI-GRU", "Oracle θ*"),
            ("PI-LSTM", "PI-LSTM", "Online M6_iukf"),
            ("PI-LSTM-Oracle", "PI-LSTM", "Oracle θ*"),
        )
        for m_key, arch_lbl, cal_lbl in model_order:
            mdoc = models_mc.get(m_key)
            if not isinstance(mdoc, Mapping):
                continue
            ss = mdoc.get("settled_summary") or {}
            mc_stat = mdoc.get("mass_conservation_168h_settled") or {}
            lp_stats = (
                _settled_linepack_mape_stats(bundle_pack, arch_lbl)
                if cal_lbl == "Online M6_iukf"
                else {"lp_1h_mape_pct": None, "lp_168h_mape_pct": None}
            )
            rows.append(
                {
                    "Model": f"{arch_lbl} ({cal_lbl})",
                    "Architecture": arch_lbl,
                    "Calibration": cal_lbl,
                    "1h RMSE (bar)": _safe_float(ss.get("lead_1h_rmse_bar")),
                    "1h MAPE (%)": _safe_float(ss.get("lead_1h_mape_pct")),
                    "24h RMSE (bar)": _safe_float(ss.get("lead_24h_rmse_bar")),
                    "24h MAPE (%)": _safe_float(ss.get("lead_24h_mape_pct")),
                    "168h Roll RMSE (bar)": _safe_float(ss.get("roll_168h_rmse_bar")),
                    "168h Roll MAPE (%)": _safe_float(ss.get("roll_168h_mape_pct")),
                    "168h Lead RMSE (bar)": _safe_float(ss.get("lead_168h_rmse_bar")),
                    "168h Lead MAPE (%)": _safe_float(ss.get("lead_168h_mape_pct")),
                    "1h LP MAPE (%)": lp_stats["lp_1h_mape_pct"],
                    "168h LP MAPE (%)": lp_stats["lp_168h_mape_pct"],
                    "Mass Hourly RMS (t/h)": _safe_float(mc_stat.get("hourly_rms_th")),
                    "Mass Hourly RMS (kg/s)": _safe_float(mc_stat.get("hourly_rms_kg_s")),
                    "Mass 168h |C| (t)": _safe_float(mc_stat.get("final_168h_mean_abs_cum_t")),
                    "Mass 168h |C| (% inv)": _safe_float(mc_stat.get("final_168h_mean_abs_cum_pct_inv")),
                }
            )

    return pd.DataFrame(rows)


def build_kpi_summary(
    bundle_pack: OnlineDeploymentBundlePack,
    archs: Sequence[str] = SUPPORTED_ARCHS,
) -> Dict[str, Any]:
    """Extract top-strip settled KPI summary across selected architectures and 1-D FVM PDE."""
    sel = tuple(normalize_arch_name(a) for a in (archs or SUPPORTED_ARCHS))
    mc = bundle_pack.mass_cons_bundle
    models_mc = (mc.get("models") or {}) if isinstance(mc, Mapping) else {}
    pde_mc = (mc.get("pde_continuous") or {}) if isinstance(mc, Mapping) else {}

    def _best_pair(metric_rmse_key: str, metric_mape_key: str, oracle: bool = False) -> Dict[str, Any]:
        best_arch: Optional[str] = None
        best_rmse: Optional[float] = None
        best_mape: Optional[float] = None
        per_arch: Dict[str, Dict[str, Optional[float]]] = {}
        for a in sel:
            k = f"{a}-Oracle" if oracle else a
            ss = (models_mc.get(k) or {}).get("settled_summary") or {}
            r = _safe_float(ss.get(metric_rmse_key))
            m = _safe_float(ss.get(metric_mape_key))
            per_arch[a] = {"rmse_bar": r, "mape_pct": m}
            if r is not None and (best_rmse is None or r < best_rmse):
                best_arch, best_rmse, best_mape = a, r, m
        return {"best_arch": best_arch, "rmse_bar": best_rmse, "mape_pct": best_mape, "per_arch": per_arch}

    lp_by_arch = {a: _settled_linepack_mape_stats(bundle_pack, a) for a in sel}
    best_lp_arch: Optional[str] = None
    best_lp_1h: Optional[float] = None
    best_lp_168h: Optional[float] = None
    for a, d in lp_by_arch.items():
        v1 = d.get("lp_1h_mape_pct")
        if v1 is not None and (best_lp_1h is None or v1 < best_lp_1h):
            best_lp_arch = a
            best_lp_1h = v1
            best_lp_168h = d.get("lp_168h_mape_pct")

    mass_by_arch: Dict[str, Dict[str, Optional[float]]] = {}
    best_mc_arch: Optional[str] = None
    best_mc_pct: Optional[float] = None
    best_mc_t: Optional[float] = None
    for a in sel:
        ms = (models_mc.get(a) or {}).get("mass_conservation_168h_settled") or {}
        pct = _safe_float(ms.get("final_168h_mean_abs_cum_pct_inv"))
        tonnes = _safe_float(ms.get("final_168h_mean_abs_cum_t"))
        hr_th = _safe_float(ms.get("hourly_rms_th"))
        mass_by_arch[a] = {
            "final_168h_pct_inv": pct,
            "final_168h_t": tonnes,
            "hourly_rms_th": hr_th,
        }
        if pct is not None and (best_mc_pct is None or pct < best_mc_pct):
            best_mc_arch, best_mc_pct, best_mc_t = a, pct, tonnes

    pde_ms = (pde_mc.get("mass_conservation_168h_settled") or {}) if isinstance(pde_mc, Mapping) else {}
    return {
        "lead_1h_m6": _best_pair("lead_1h_rmse_bar", "lead_1h_mape_pct", oracle=False),
        "lead_24h_m6": _best_pair("lead_24h_rmse_bar", "lead_24h_mape_pct", oracle=False),
        "roll_168h_m6": _best_pair("roll_168h_rmse_bar", "roll_168h_mape_pct", oracle=False),
        "roll_168h_oracle": _best_pair("roll_168h_rmse_bar", "roll_168h_mape_pct", oracle=True),
        "linepack_mape": {
            "best_arch": best_lp_arch,
            "lp_1h_mape_pct": best_lp_1h,
            "lp_168h_mape_pct": best_lp_168h,
            "per_arch": lp_by_arch,
        },
        "mass_conservation": {
            "best_arch": best_mc_arch,
            "final_168h_pct_inv": best_mc_pct,
            "final_168h_t": best_mc_t,
            "per_arch": mass_by_arch,
            "pde_hourly_rms_th": _safe_float(pde_ms.get("hourly_rms_th")),
            "pde_final_168h_t": _safe_float(pde_ms.get("final_168h_mean_abs_cum_t")),
            "pde_final_168h_pct_inv": _safe_float(pde_ms.get("final_168h_mean_abs_cum_pct_inv")),
            "settled_mean_inventory_t": bundle_pack.settled_mean_inventory_t,
        },
        "pde_settled_rmse_bar": _safe_float(pde_mc.get("settled_rmse_bar")),
        "pde_settled_mape_pct": _safe_float(pde_mc.get("settled_mape_pct")),
        "pde_roll_168h_rmse_bar": _safe_float(pde_mc.get("roll_168h_rmse_bar")),
        "pde_roll_168h_mape_pct": _safe_float(pde_mc.get("roll_168h_mape_pct")),
    }


# ---------------------------------------------------------------------------
# 4. On-Demand Live Causal PyTorch Rollout (with Exact Barotropic Mass Residual)
# ---------------------------------------------------------------------------


def _build_scada_arrays(scada_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal ``(X_full, U_full, P_full)`` float32 arrays from ``scada_df``."""
    p_in = scada_df["p_in_bar"].to_numpy(dtype=np.float64)
    p_out = scada_df["p_out_bar"].to_numpy(dtype=np.float64)
    qi = scada_df["q_in_quad_kg_s"].to_numpy(dtype=np.float64)
    qo = scada_df["q_out_quad_kg_s"].to_numpy(dtype=np.float64)
    ti = scada_df["t_in_quad_k"].to_numpy(dtype=np.float64)
    to = scada_df["t_out_quad_k"].to_numpy(dtype=np.float64)

    # X_hist channel order: [P_in_bar, m_in_obs, T_in_K, P_out_bar, m_out, T_out_K]
    x_full = np.column_stack([p_in, qi, ti, p_out, qo, to]).astype(np.float32)
    # U_fut channel order: [m_in_sched_fut, T_in_sched_fut, m_out_sched_fut, T_out_sched_fut]
    u_full = np.column_stack([qi, ti, qo, to]).astype(np.float32)
    p_full = np.column_stack([p_in, p_out]).astype(np.float32)
    return x_full, u_full, p_full


def _slice_causal_tensors(
    x_full: np.ndarray,
    u_full: np.ndarray,
    p_full: np.ndarray,
    t0_h: int,
    horizon_h: int,
    boundary_mode: str = "nomination_exact",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly causal ``(X_hist, P_0_ends, U_fut, P_true)`` for origin ``t0_h``."""
    t0_i = int(t0_h)
    h = int(horizon_h)
    if t0_i < LOOKBACK_L_H - 1:
        pad_len = (LOOKBACK_L_H - 1) - t0_i
        pad_block = np.repeat(x_full[0:1], pad_len, axis=0)
        x_hist = np.concatenate([pad_block, x_full[0 : t0_i + 1]], axis=0)
    else:
        x_hist = x_full[t0_i - (LOOKBACK_L_H - 1) : t0_i + 1]

    p0 = p_full[t0_i]
    mode = str(boundary_mode or "nomination_exact").strip().lower()
    if mode == "zero_nomination_persistence":
        u_fut = np.repeat(u_full[t0_i : t0_i + 1], h, axis=0)
    elif mode == "causal_thermal":
        u_fut = np.array(u_full[t0_i + 1 : t0_i + 1 + h], dtype=np.float32, copy=True)
        if t0_i >= 24:
            hist_tin = x_full[t0_i - 23 : t0_i + 1, 2]
            hist_tout = x_full[t0_i - 23 : t0_i + 1, 5]
            idx = np.arange(h, dtype=np.int64) % 24
            u_fut[:, 1] = hist_tin[idx]
            u_fut[:, 3] = hist_tout[idx]
        else:
            u_fut[:, 1] = float(x_full[t0_i, 2])
            u_fut[:, 3] = float(x_full[t0_i, 5])
    else:
        u_fut = u_full[t0_i + 1 : t0_i + 1 + h]

    p_true = p_full[t0_i + 1 : t0_i + 1 + h]
    return (
        np.ascontiguousarray(x_hist, dtype=np.float32),
        np.ascontiguousarray(p0, dtype=np.float32),
        np.ascontiguousarray(u_fut, dtype=np.float32),
        np.ascontiguousarray(p_true, dtype=np.float64),
    )


def _compute_live_barotropic_residual(
    pvt_table: Any,
    p_nodes_bar: Any,
    u_fut_np: np.ndarray,
    kc_val: float,
    eps_drift_val: float,
    settled_mean_inv_t: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact barotropic FVM continuity residual ``r_mass(h)`` [t/h, kg/s] & cumulative [t, % inv]."""
    h_steps = int(p_nodes_bar.shape[0])
    if h_steps <= 1:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, empty_f

    import torch

    with torch.no_grad():
        t_in_t = torch.tensor(u_fut_np[:, 1], dtype=torch.float32)
        t_out_t = torch.tensor(u_fut_np[:, 3], dtype=torch.float32)
        t_nodes_k = pvt_table.compute_nodal_temperature(t_in_t, t_out_t)

        p_mid_pa = 0.5 * (p_nodes_bar[1:] + p_nodes_bar[:-1]) * 1.0e5
        t_mid_k = 0.5 * (t_nodes_k[1:] + t_nodes_k[:-1])
        _, drho_dp = pvt_table.lookup(p_mid_pa, t_mid_k)
        v_kc = pvt_table.half_cell_volumes(float(kc_val))
        dp_pa = (p_nodes_bar[1:] - p_nodes_bar[:-1]) * 1.0e5
        dm_dt_kg_s = (torch.sum(v_kc * drho_dp * dp_pa, dim=-1) / 3600.0).detach().cpu().numpy().astype(np.float64)

    u_f64 = np.asarray(u_fut_np, dtype=np.float64)
    net_q_kg_s = (u_f64[1:, 0] - float(eps_drift_val)) - u_f64[1:, 2]
    r_mass_kg_s = dm_dt_kg_s - net_q_kg_s
    r_mass_th = r_mass_kg_s * 3.6
    cum_mass_t = np.cumsum(r_mass_th)
    inv_t = max(float(settled_mean_inv_t), 1.0)
    cum_mass_pct = (cum_mass_t / inv_t) * 100.0
    lead_h = np.arange(1, r_mass_th.size + 1, dtype=np.int64)
    return lead_h, r_mass_th, r_mass_kg_s, cum_mass_t, cum_mass_pct


def _empty_rollout_result(
    arch: str,
    regime: str,
    t0_h: int,
    requested_horizon_h: int,
    theta_used: Tuple[float, float, float],
    theta_ref: Tuple[float, float, float],
    error: str,
) -> LiveRolloutResult:
    empty_i = np.empty((0,), dtype=np.int64)
    empty_f = np.empty((0,), dtype=np.float64)
    return LiveRolloutResult(
        arch=arch,
        regime=regime,
        t0_h=int(t0_h),
        requested_horizon_h=int(requested_horizon_h),
        effective_horizon_h=0,
        theta_used={
            "alpha_eps": float(theta_used[0]),
            "k_c": float(theta_used[1]),
            "eps_drift_kg_s": float(theta_used[2]),
        },
        theta_ref={
            "alpha_eps": float(theta_ref[0]),
            "k_c": float(theta_ref[1]),
            "eps_drift_kg_s": float(theta_ref[2]),
        },
        t_fut_h=empty_i,
        p_in_pred_bar=empty_f,
        p_out_pred_bar=empty_f,
        dp_pred_bar=empty_f,
        p_in_raw_bar=empty_f,
        p_out_raw_bar=empty_f,
        dp_raw_bar=empty_f,
        p_in_pde_bar=empty_f,
        p_out_pde_bar=empty_f,
        dp_pde_bar=empty_f,
        linepack_pred_t=empty_f,
        linepack_pde_t=empty_f,
        lead_mc_h=empty_i,
        r_mass_th=empty_f,
        r_mass_kg_s=empty_f,
        cum_mass_t=empty_f,
        cum_mass_pct_inv=empty_f,
        metrics={},
        wall_ms=0.0,
        source="error",
        error=error,
    )


def _execute_live_rollout_core(
    arch: str,
    t0_h: int,
    horizon_h: int,
    theta_tuple: Tuple[float, float, float],
    regime: str,
    boundary_mode: str,
    bundle_pack: OnlineDeploymentBundlePack,
    runtime_pack: SurrogateRuntimePack,
) -> LiveRolloutResult:
    arch_k = normalize_arch_name(arch)
    ref = bundle_pack.pde_reference
    ref_tuple = (ref["alpha_eps"], ref["k_c"], ref["eps_drift_kg_s"])

    if not bundle_pack.is_ready:
        return _empty_rollout_result(
            arch_k, regime, t0_h, horizon_h, theta_tuple, ref_tuple, "Raw SCADA telemetry is unavailable."
        )

    scada_df = bundle_pack.scada_df
    n_rows = int(len(scada_df))
    t0_i = max(0, min(int(t0_h), n_rows - 1))
    rem_h = max(0, (n_rows - 1) - t0_i)
    eff_h = min(max(0, int(horizon_h)), rem_h)

    if eff_h <= 0:
        return _empty_rollout_result(
            arch_k,
            regime,
            t0_i,
            horizon_h,
            theta_tuple,
            ref_tuple,
            f"No remaining future horizon at t0={t0_i}h (record ends at {n_rows - 1}h).",
        )

    if (not runtime_pack.ready) or (not runtime_pack.has_arch(arch_k)):
        err_detail = "; ".join(runtime_pack.errors) if runtime_pack.errors else f"{arch_k} checkpoint not loaded."
        return _empty_rollout_result(
            arch_k, regime, t0_i, horizon_h, theta_tuple, ref_tuple, err_detail
        )

    import torch

    x_full, u_full, p_full = _build_scada_arrays(scada_df)
    x_hist, p0_np, u_fut, p_true = _slice_causal_tensors(
        x_full, u_full, p_full, t0_i, eff_h, boundary_mode=boundary_mode
    )

    model = runtime_pack.models[arch_k]
    norm = runtime_pack.normalizer
    pvt = runtime_pack.pvt_table

    t_start = time.perf_counter()
    with torch.no_grad():
        xh_t = torch.from_numpy(x_hist).float().unsqueeze(0)
        p0_t = torch.from_numpy(p0_np).float().unsqueeze(0)
        uf_t = torch.from_numpy(u_fut).float().unsqueeze(0)
        th_t = torch.tensor(
            [[float(theta_tuple[0]), float(theta_tuple[1]), float(theta_tuple[2])]],
            dtype=torch.float32,
        )
        xh_n = norm.norm_x_hist(xh_t).float()
        uf_n = norm.norm_u_fut(uf_t).float()
        th_n = norm.norm_theta(th_t).float()
        preds = model(xh_n, p0_t, uf_n, th_n)

        p_ends_pred = preds["P_ends_fut"][0].detach().cpu().numpy().astype(np.float64)
        p_nodes_pred = preds["P_nodes_fut"][0].detach().cpu().float()
        lp_pred_t = (preds["linepack_kg"][0].detach().cpu().numpy().astype(np.float64).ravel()) / 1000.0
    wall_ms = (time.perf_counter() - t_start) * 1000.0

    t_fut = np.arange(t0_i + 1, t0_i + 1 + eff_h, dtype=np.int64)
    p_in_pred = p_ends_pred[:, 0]
    p_out_pred = p_ends_pred[:, 1]
    dp_pred = p_in_pred - p_out_pred

    p_in_raw = p_true[:, 0]
    p_out_raw = p_true[:, 1]
    dp_raw = p_in_raw - p_out_raw

    fut_slice = scada_df.iloc[t0_i + 1 : t0_i + 1 + eff_h]
    p_in_pde = fut_slice["p_in_pde_bar"].to_numpy(dtype=np.float64) if "p_in_pde_bar" in fut_slice.columns else np.full(eff_h, np.nan)
    p_out_pde = fut_slice["p_out_pde_bar"].to_numpy(dtype=np.float64) if "p_out_pde_bar" in fut_slice.columns else np.full(eff_h, np.nan)
    dp_pde = p_in_pde - p_out_pde
    lp_pde = fut_slice["lp_pde_t"].to_numpy(dtype=np.float64) if "lp_pde_t" in fut_slice.columns else np.full(eff_h, np.nan)

    lead_mc_h, r_mass_th, r_mass_kg_s, cum_mass_t, cum_mass_pct = _compute_live_barotropic_residual(
        pvt,
        p_nodes_pred,
        u_fut,
        kc_val=float(theta_tuple[1]),
        eps_drift_val=float(theta_tuple[2]),
        settled_mean_inv_t=bundle_pack.settled_mean_inventory_t,
    )

    ov_rmse, ov_mape = compute_rmse_mape(p_ends_pred, p_true)
    in_rmse, _ = compute_rmse_mape(p_in_pred, p_in_raw)
    out_rmse, _ = compute_rmse_mape(p_out_pred, p_out_raw)
    dp_rmse, _ = compute_rmse_mape(dp_pred, dp_raw)
    err_all = (p_ends_pred - p_true).ravel()
    bias = float(np.mean(err_all)) if err_all.size > 0 else None
    ss_tot = float(np.sum((p_true.ravel() - np.mean(p_true.ravel())) ** 2)) if p_true.size > 1 else 0.0
    r2 = float(1.0 - float(np.sum(err_all * err_all)) / ss_tot) if ss_tot > 1.0e-12 else None

    lp_rmse, lp_mape = compute_rmse_mape(lp_pred_t, lp_pde)

    if r_mass_th.size > 0:
        mass_hr_rms_th = float(np.sqrt(np.mean(r_mass_th * r_mass_th)))
        mass_hr_rms_kgs = float(np.sqrt(np.mean(r_mass_kg_s * r_mass_kg_s)))
        mass_max_cum_t = float(np.max(np.abs(cum_mass_t)))
        mass_max_cum_pct = float(np.max(np.abs(cum_mass_pct)))
        mass_fin_cum_t = float(abs(cum_mass_t[-1]))
        mass_fin_cum_pct = float(abs(cum_mass_pct[-1]))
    else:
        mass_hr_rms_th = None
        mass_hr_rms_kgs = None
        mass_max_cum_t = None
        mass_max_cum_pct = None
        mass_fin_cum_t = None
        mass_fin_cum_pct = None

    return LiveRolloutResult(
        arch=arch_k,
        regime=regime,
        t0_h=t0_i,
        requested_horizon_h=int(horizon_h),
        effective_horizon_h=eff_h,
        theta_used={
            "alpha_eps": float(theta_tuple[0]),
            "k_c": float(theta_tuple[1]),
            "eps_drift_kg_s": float(theta_tuple[2]),
        },
        theta_ref={
            "alpha_eps": float(ref_tuple[0]),
            "k_c": float(ref_tuple[1]),
            "eps_drift_kg_s": float(ref_tuple[2]),
        },
        t_fut_h=t_fut,
        p_in_pred_bar=p_in_pred,
        p_out_pred_bar=p_out_pred,
        dp_pred_bar=dp_pred,
        p_in_raw_bar=p_in_raw,
        p_out_raw_bar=p_out_raw,
        dp_raw_bar=dp_raw,
        p_in_pde_bar=p_in_pde,
        p_out_pde_bar=p_out_pde,
        dp_pde_bar=dp_pde,
        linepack_pred_t=lp_pred_t,
        linepack_pde_t=lp_pde,
        lead_mc_h=lead_mc_h,
        r_mass_th=r_mass_th,
        r_mass_kg_s=r_mass_kg_s,
        cum_mass_t=cum_mass_t,
        cum_mass_pct_inv=cum_mass_pct,
        metrics={
            "rmse_bar": ov_rmse,
            "mape_pct": ov_mape,
            "inlet_rmse_bar": in_rmse,
            "outlet_rmse_bar": out_rmse,
            "dp_rmse_bar": dp_rmse,
            "bias_bar": bias,
            "r2": r2,
            "linepack_rmse_t": lp_rmse,
            "linepack_mape_pct": lp_mape,
            "mass_hourly_rms_th": mass_hr_rms_th,
            "mass_hourly_rms_kg_s": mass_hr_rms_kgs,
            "mass_max_abs_cum_t": mass_max_cum_t,
            "mass_max_abs_cum_pct_inv": mass_max_cum_pct,
            "mass_final_abs_cum_t": mass_fin_cum_t,
            "mass_final_abs_cum_pct_inv": mass_fin_cum_pct,
        },
        wall_ms=float(wall_ms),
        source="live_pytorch",
        error=None,
    )


@st.cache_data(max_entries=_CACHE_MAX_ROLLOUT_ENTRIES, show_spinner=False)
def _cached_live_rollout(
    arch_k: str,
    t0_h: int,
    horizon_h: int,
    theta_key: Tuple[float, float, float],
    regime: str,
    boundary_mode: str,
    cache_sig: Tuple[Tuple[str, int], ...],
    _bundle_pack: OnlineDeploymentBundlePack,
    _runtime_pack: SurrogateRuntimePack,
) -> LiveRolloutResult:
    del cache_sig
    return _execute_live_rollout_core(
        arch_k,
        t0_h,
        horizon_h,
        theta_key,
        regime,
        boundary_mode,
        _bundle_pack,
        _runtime_pack,
    )


def run_live_causal_rollout(
    arch: str,
    t0_h: int,
    horizon_h: int,
    theta_override: Optional[Sequence[float]] = None,
    *,
    regime: str = "M6_iukf",
    boundary_mode: str = "nomination_exact",
    projections_dir: Optional[Union[str, Path]] = None,
    bundle_pack: Optional[OnlineDeploymentBundlePack] = None,
    runtime_pack: Optional[SurrogateRuntimePack] = None,
    use_cache: bool = True,
) -> LiveRolloutResult:
    """Execute a strictly causal PyTorch surrogate rollout (``1h``/``24h``/``168h``).

    Parameters
    ----------
    arch : str
        ``"PI-GRU"`` or ``"PI-LSTM"`` (aliases like ``"pi_gru"`` are accepted).
    t0_h : int
        Deployment cursor hour in ``[0 .. 369]``.
    horizon_h : int
        Requested forecast horizon in hours (typically ``1``, ``24``, or ``168``);
        clamped safely to remaining telemetry rows.
    theta_override : sequence of 3 floats, optional
        Custom ``(alpha_eps, k_c, eps_drift_kg_s)`` what-if parameters. When
        provided, forces ``regime="custom"``.
    regime : str
        ``"M6_iukf"`` (causal IUKF ``theta_hat(t0)``), ``"oracle"`` (PDE reference
        ``theta*``), or ``"custom"`` (requires ``theta_override``).
    """
    arch_k = normalize_arch_name(arch)
    reg_k = "custom" if theta_override is not None else normalize_regime_name(regime)

    bpack = bundle_pack if bundle_pack is not None else load_online_deployment_bundles(projections_dir=projections_dir)
    rpack = runtime_pack if runtime_pack is not None else load_surrogate_runtime(projections_dir=projections_dir)

    theta_info = get_active_theta_at(
        bpack,
        arch_k,
        int(t0_h),
        regime=reg_k,
        theta_override=theta_override,
    )
    theta_tuple = (
        round(float(theta_info["alpha_eps"]), 6),
        round(float(theta_info["k_c"]), 6),
        round(float(theta_info["eps_drift_kg_s"]), 6),
    )

    if not use_cache:
        return _execute_live_rollout_core(
            arch_k,
            int(t0_h),
            int(horizon_h),
            theta_tuple,
            reg_k,
            boundary_mode,
            bpack,
            rpack,
        )

    scada_stat = bpack.artifact_status.get("scada_csv")
    ckpt_key = "gru_ckpt" if arch_k == "PI-GRU" else "lstm_ckpt"
    ckpt_stat = rpack.artifact_status.get(ckpt_key)
    cache_sig = (
        ("scada_csv", scada_stat.mtime_ns if scada_stat else 0),
        (ckpt_key, ckpt_stat.mtime_ns if ckpt_stat else 0),
        ("ready", 1 if rpack.has_arch(arch_k) else 0),
    )
    return _cached_live_rollout(
        arch_k,
        int(t0_h),
        int(horizon_h),
        theta_tuple,
        reg_k,
        str(boundary_mode),
        cache_sig,
        bpack,
        rpack,
    )


# ---------------------------------------------------------------------------
# 3. Fast Causal Simulation Slice Helper
# ---------------------------------------------------------------------------


def _extract_1h_causal_traces(
    bundle_pack: OnlineDeploymentBundlePack,
    archs: Sequence[str],
    t0_h: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Slice precomputed 1h causal traces up to cursor ``t0_h`` from ``parity_bundle``."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    models_pb = bundle_pack.parity_bundle.get("models") if isinstance(bundle_pack.parity_bundle, Mapping) else {}
    if not isinstance(models_pb, Mapping):
        return out

    for arch in archs:
        arch_k = normalize_arch_name(arch)
        m_doc = (models_pb.get(arch_k) or {}).get("M6_iukf")
        if not isinstance(m_doc, Mapping) or not m_doc.get("t_1h"):
            continue
        t_arr = np.asarray(m_doc["t_1h"], dtype=np.int64)
        pin = np.asarray(m_doc["p_in_1h"], dtype=np.float64)
        pout = np.asarray(m_doc["p_out_1h"], dtype=np.float64)
        mask = t_arr <= int(t0_h)
        out[arch_k] = {
            "t_h": t_arr[mask],
            "p_in_bar": pin[mask],
            "p_out_bar": pout[mask],
            "dp_bar": pin[mask] - pout[mask],
            "t_h_full": t_arr,
            "p_in_bar_full": pin,
            "p_out_bar_full": pout,
            "dp_bar_full": pin - pout,
        }
    return out


def _extract_cursor_linepack_mape(
    bundle_pack: OnlineDeploymentBundlePack,
    arch: str,
    t0_h: int,
) -> Dict[str, Optional[float]]:
    """Return causal 12h trailing 1h Linepack MAPE (%) and latest 168h LP MAPE (%) at ``t0_h``."""
    arch_k = normalize_arch_name(arch)
    m_doc = (bundle_pack.timeseries_bundle.get("models") or {}).get(arch_k, {}).get("M6_iukf", {})
    lp_1h_val: Optional[float] = None
    lp_168_val: Optional[float] = None

    h1 = m_doc.get("hourly_1h")
    if isinstance(h1, Mapping) and h1.get("t_h") and h1.get("lp_1h_ape_pct"):
        t_arr = np.asarray(h1["t_h"], dtype=np.int64)
        ape = np.asarray(h1["lp_1h_ape_pct"], dtype=np.float64)
        trail = compute_trailing_mean_1d(ape, window=12)
        idx = int(np.searchsorted(t_arr, int(t0_h), side="right") - 1)
        if 0 <= idx < trail.size and math.isfinite(float(trail[idx])):
            lp_1h_val = float(trail[idx])

    r168 = m_doc.get("rolling_168h")
    if isinstance(r168, Mapping) and r168.get("t0_h") and r168.get("lp_168h_mape_pct"):
        t0_arr = np.asarray(r168["t0_h"], dtype=np.int64)
        m168 = np.asarray(r168["lp_168h_mape_pct"], dtype=np.float64)
        idx = int(np.searchsorted(t0_arr, int(t0_h), side="right") - 1)
        if 0 <= idx < m168.size and math.isfinite(float(m168[idx])):
            lp_168_val = float(m168[idx])

    return {"lp_1h_trail12_mape_pct": lp_1h_val, "lp_168h_mape_pct": lp_168_val}


def get_deployment_snapshot(
    bundle_pack: OnlineDeploymentBundlePack,
    t0_h: int,
    horizon_h: int = 168,
    archs: Sequence[str] = SUPPORTED_ARCHS,
    regime: str = "M6_iukf",
    *,
    theta_override: Optional[Sequence[float]] = None,
    include_live_forecast: bool = True,
    runtime_pack: Optional[SurrogateRuntimePack] = None,
    projections_dir: Optional[Union[str, Path]] = None,
    boundary_mode: str = "nomination_exact",
) -> DeploymentSnapshot:
    """Build a complete causal simulation snapshot at deployment clock ``t0_h``.

    Slices telemetry history ``[0..t0]``, causal lookback ``[max(0, t0-12)..t0]``,
    future horizon ``[t0+1..t0+h]`` (Raw SCADA, 1-D FVM PDE, and live causal
    surrogate forecasts when checkpoints are loaded), active parameter estimates
    ``theta_hat(t0)`` vs. PDE reference ``(1.000137, 0.921482, 1.605457)``, live
    & settled KPIs, and barotropic mass conservation summaries.
    """
    sel_archs = tuple(dict.fromkeys(normalize_arch_name(a) for a in (archs or SUPPORTED_ARCHS)))
    reg_k = "custom" if theta_override is not None else normalize_regime_name(regime)
    status_notes: List[str] = list(bundle_pack.warnings)

    if not bundle_pack.is_ready:
        empty_df = pd.DataFrame()
        return DeploymentSnapshot(
            t0_h=int(t0_h),
            horizon_h=int(horizon_h),
            effective_horizon_h=0,
            archs=sel_archs,
            regime=reg_k,
            is_settled=int(t0_h) >= SETTLED_GATE_H,
            current_telemetry={},
            history_df=empty_df,
            lookback_df=empty_df,
            lookback_range_h=(0, 0),
            forecast_range_h=(0, 0),
            forecast_df=empty_df,
            active_theta={
                a: get_active_theta_at(bundle_pack, a, int(t0_h), reg_k, theta_override)
                for a in sel_archs
            },
            theta_ref=dict(bundle_pack.pde_reference),
            cold_prior=dict(bundle_pack.cold_prior),
            live_1h_traces={},
            live_rollouts={},
            live_kpis={},
            mass_conservation_summary={},
            status_notes=status_notes,
        )

    scada_df = bundle_pack.scada_df
    n_rows = int(len(scada_df))
    t0_i = max(0, min(int(t0_h), n_rows - 1))
    lb_start = max(0, t0_i - (LOOKBACK_L_H - 1))
    rem_h = max(0, (n_rows - 1) - t0_i)
    eff_h = min(max(0, int(horizon_h)), rem_h)

    history_df = scada_df.iloc[: t0_i + 1].copy()
    lookback_df = scada_df.iloc[lb_start : t0_i + 1].copy()

    cur_row = scada_df.iloc[t0_i]
    current_telemetry = {
        "t_h": int(cur_row["t_h"]),
        "p_in_bar": float(cur_row["p_in_bar"]),
        "p_out_bar": float(cur_row["p_out_bar"]),
        "dp_bar": float(cur_row["dp_bar"]),
        "q_in_kg_s": float(cur_row["q_in_kg_s"]),
        "q_out_kg_s": float(cur_row["q_out_kg_s"]),
        "t_in_k": float(cur_row["t_in_k"]),
        "t_out_k": float(cur_row["t_out_k"]),
        "t_in_c": float(cur_row["t_in_c"]),
        "t_out_c": float(cur_row["t_out_c"]),
        "p_in_pde_bar": _safe_float(cur_row.get("p_in_pde_bar")),
        "p_out_pde_bar": _safe_float(cur_row.get("p_out_pde_bar")),
        "lp_pde_t": _safe_float(cur_row.get("lp_pde_t")),
        "regime_label": str(cur_row.get("regime", "Nominal / Quasi-Steady")),
    }

    if eff_h > 0:
        fut_raw = scada_df.iloc[t0_i + 1 : t0_i + 1 + eff_h]
        forecast_df = pd.DataFrame(
            {
                "t_h": fut_raw["t_h"].to_numpy(dtype=np.int64),
                "lead_h": np.arange(1, eff_h + 1, dtype=np.int64),
                "p_in_raw_bar": fut_raw["p_in_bar"].to_numpy(dtype=np.float64),
                "p_out_raw_bar": fut_raw["p_out_bar"].to_numpy(dtype=np.float64),
                "dp_raw_bar": fut_raw["dp_bar"].to_numpy(dtype=np.float64),
                "p_in_pde_bar": fut_raw["p_in_pde_bar"].to_numpy(dtype=np.float64),
                "p_out_pde_bar": fut_raw["p_out_pde_bar"].to_numpy(dtype=np.float64),
                "dp_pde_bar": fut_raw["dp_pde_bar"].to_numpy(dtype=np.float64),
                "q_in_kg_s": fut_raw["q_in_kg_s"].to_numpy(dtype=np.float64),
                "q_out_kg_s": fut_raw["q_out_kg_s"].to_numpy(dtype=np.float64),
                "t_in_k": fut_raw["t_in_k"].to_numpy(dtype=np.float64),
                "t_out_k": fut_raw["t_out_k"].to_numpy(dtype=np.float64),
                "lp_pde_t": fut_raw["lp_pde_t"].to_numpy(dtype=np.float64),
            }
        )
        forecast_range = (int(t0_i + 1), int(t0_i + eff_h))
    else:
        forecast_df = pd.DataFrame(
            columns=[
                "t_h",
                "lead_h",
                "p_in_raw_bar",
                "p_out_raw_bar",
                "dp_raw_bar",
                "p_in_pde_bar",
                "p_out_pde_bar",
                "dp_pde_bar",
                "q_in_kg_s",
                "q_out_kg_s",
                "t_in_k",
                "t_out_k",
                "lp_pde_t",
            ]
        )
        forecast_range = (t0_i, t0_i)

    active_theta = {
        a: get_active_theta_at(bundle_pack, a, t0_i, regime=reg_k, theta_override=theta_override)
        for a in sel_archs
    }
    live_1h_traces = _extract_1h_causal_traces(bundle_pack, sel_archs, t0_i)

    # Optionally execute cached live PyTorch rollouts over [t0+1..t0+eff_h]
    live_rollouts: Dict[str, LiveRolloutResult] = {}
    if include_live_forecast and eff_h > 0:
        rpack = runtime_pack if runtime_pack is not None else load_surrogate_runtime(projections_dir=projections_dir)
        for a in sel_archs:
            slug = "pi_gru" if a == "PI-GRU" else "pi_lstm"
            if rpack.ready and rpack.has_arch(a):
                res = run_live_causal_rollout(
                    a,
                    t0_i,
                    eff_h,
                    theta_override=theta_override,
                    regime=reg_k,
                    boundary_mode=boundary_mode,
                    bundle_pack=bundle_pack,
                    runtime_pack=rpack,
                    use_cache=True,
                )
                live_rollouts[a] = res
                if res.ok:
                    forecast_df[f"p_in_{slug}_bar"] = res.p_in_pred_bar
                    forecast_df[f"p_out_{slug}_bar"] = res.p_out_pred_bar
                    forecast_df[f"dp_{slug}_bar"] = res.dp_pred_bar
                    forecast_df[f"lp_{slug}_t"] = res.linepack_pred_t
                elif res.error:
                    status_notes.append(f"{a} live rollout note: {res.error}")
            else:
                # Graceful fallback: for 1h horizon under M6_iukf, slice parity_bundle if present
                if eff_h == 1 and reg_k == "M6_iukf" and a in live_1h_traces:
                    tr = live_1h_traces[a]
                    idx_match = np.where(tr["t_h_full"] == (t0_i + 1))[0]
                    if idx_match.size > 0:
                        j = int(idx_match[0])
                        forecast_df[f"p_in_{slug}_bar"] = np.array([tr["p_in_bar_full"][j]], dtype=np.float64)
                        forecast_df[f"p_out_{slug}_bar"] = np.array([tr["p_out_bar_full"][j]], dtype=np.float64)
                        forecast_df[f"dp_{slug}_bar"] = np.array([tr["dp_bar_full"][j]], dtype=np.float64)
                status_notes.append(
                    f"Live {a} checkpoint unavailable; showing precomputed benchmark telemetry and PDE baseline."
                )

    # Assemble live window & cursor KPIs
    pde_win_rmse, pde_win_mape = (None, None)
    if eff_h > 0:
        pde_ends = np.column_stack(
            [forecast_df["p_in_pde_bar"].to_numpy(), forecast_df["p_out_pde_bar"].to_numpy()]
        )
        raw_ends = np.column_stack(
            [forecast_df["p_in_raw_bar"].to_numpy(), forecast_df["p_out_raw_bar"].to_numpy()]
        )
        pde_win_rmse, pde_win_mape = compute_rmse_mape(pde_ends, raw_ends)

    per_arch_kpis: Dict[str, Dict[str, Any]] = {}
    for a in sel_archs:
        lp_cur = _extract_cursor_linepack_mape(bundle_pack, a, t0_i)
        lr = live_rollouts.get(a)
        m_live = lr.metrics if (lr is not None and lr.ok) else {}
        per_arch_kpis[a] = {
            "window_rmse_bar": m_live.get("rmse_bar"),
            "window_mape_pct": m_live.get("mape_pct"),
            "window_inlet_rmse_bar": m_live.get("inlet_rmse_bar"),
            "window_outlet_rmse_bar": m_live.get("outlet_rmse_bar"),
            "window_dp_rmse_bar": m_live.get("dp_rmse_bar"),
            "window_linepack_mape_pct": m_live.get("linepack_mape_pct"),
            "window_linepack_rmse_t": m_live.get("linepack_rmse_t"),
            "cursor_lp_1h_trail12_mape_pct": lp_cur["lp_1h_trail12_mape_pct"],
            "cursor_lp_168h_mape_pct": lp_cur["lp_168h_mape_pct"],
            "rollout_wall_ms": lr.wall_ms if lr is not None else None,
        }

    live_kpis = {
        "t0_h": t0_i,
        "horizon_h": int(horizon_h),
        "effective_horizon_h": eff_h,
        "pde_window_rmse_bar": pde_win_rmse,
        "pde_window_mape_pct": pde_win_mape,
        "per_arch": per_arch_kpis,
        "settled_overview": build_kpi_summary(bundle_pack, sel_archs),
    }

    # Barotropic mass conservation summary (settled benchmark + active live rollout)
    mc_bundle = bundle_pack.mass_cons_bundle
    pde_mc_stat = ((mc_bundle.get("pde_continuous") or {}).get("mass_conservation_168h_settled")) or {}
    models_mc_all = mc_bundle.get("models") or {}
    settled_mc_models: Dict[str, Dict[str, Optional[float]]] = {}
    for mk in ("PI-GRU", "PI-GRU-Oracle", "PI-LSTM", "PI-LSTM-Oracle"):
        ms = (models_mc_all.get(mk) or {}).get("mass_conservation_168h_settled") or {}
        if ms:
            settled_mc_models[mk] = {
                "hourly_rms_th": _safe_float(ms.get("hourly_rms_th")),
                "hourly_rms_kg_s": _safe_float(ms.get("hourly_rms_kg_s")),
                "mean_max_abs_cum_t": _safe_float(ms.get("mean_max_abs_cum_t")),
                "mean_max_abs_cum_pct_inv": _safe_float(ms.get("mean_max_abs_cum_pct_inv")),
                "final_168h_mean_abs_cum_t": _safe_float(ms.get("final_168h_mean_abs_cum_t")),
                "final_168h_mean_abs_cum_pct_inv": _safe_float(ms.get("final_168h_mean_abs_cum_pct_inv")),
            }

    live_mc_by_arch: Dict[str, Dict[str, Optional[float]]] = {}
    for a, lr in live_rollouts.items():
        if lr.ok:
            live_mc_by_arch[a] = {
                "hourly_rms_th": lr.metrics.get("mass_hourly_rms_th"),
                "hourly_rms_kg_s": lr.metrics.get("mass_hourly_rms_kg_s"),
                "max_abs_cum_t": lr.metrics.get("mass_max_abs_cum_t"),
                "max_abs_cum_pct_inv": lr.metrics.get("mass_max_abs_cum_pct_inv"),
                "final_abs_cum_t": lr.metrics.get("mass_final_abs_cum_t"),
                "final_abs_cum_pct_inv": lr.metrics.get("mass_final_abs_cum_pct_inv"),
            }

    mass_conservation_summary = {
        "settled_mean_inventory_t": bundle_pack.settled_mean_inventory_t,
        "n_settled_168h_windows": int(mc_bundle.get("n_settled_168h_windows") or 13),
        "pde_settled": {
            "hourly_rms_th": _safe_float(pde_mc_stat.get("hourly_rms_th")),
            "hourly_rms_kg_s": _safe_float(pde_mc_stat.get("hourly_rms_kg_s")),
            "mean_max_abs_cum_t": _safe_float(pde_mc_stat.get("mean_max_abs_cum_t")),
            "mean_max_abs_cum_pct_inv": _safe_float(pde_mc_stat.get("mean_max_abs_cum_pct_inv")),
            "final_168h_mean_abs_cum_t": _safe_float(pde_mc_stat.get("final_168h_mean_abs_cum_t")),
            "final_168h_mean_abs_cum_pct_inv": _safe_float(pde_mc_stat.get("final_168h_mean_abs_cum_pct_inv")),
        },
        "models_settled": settled_mc_models,
        "live_rollout": live_mc_by_arch,
    }

    return DeploymentSnapshot(
        t0_h=t0_i,
        horizon_h=int(horizon_h),
        effective_horizon_h=eff_h,
        archs=sel_archs,
        regime=reg_k,
        is_settled=t0_i >= SETTLED_GATE_H,
        current_telemetry=current_telemetry,
        history_df=history_df,
        lookback_df=lookback_df,
        lookback_range_h=(lb_start, t0_i),
        forecast_range_h=forecast_range,
        forecast_df=forecast_df,
        active_theta=active_theta,
        theta_ref=dict(bundle_pack.pde_reference),
        cold_prior=dict(bundle_pack.cold_prior),
        live_1h_traces=live_1h_traces,
        live_rollouts=live_rollouts,
        live_kpis=live_kpis,
        mass_conservation_summary=mass_conservation_summary,
        status_notes=list(dict.fromkeys(status_notes)),
    )


__all__ = [
    "ArtifactStatus",
    "BARG_TO_BAR_ABS_OFFSET",
    "CELSIUS_TO_KELVIN_OFFSET",
    "COLD_PRIOR_THETA",
    "DEFAULT_BENCH_DIR",
    "DEFAULT_GRU_CKPT",
    "DEFAULT_LSTM_CKPT",
    "DEFAULT_PVT_PATH",
    "DEFAULT_SCADA_CSV",
    "DEFAULT_SCADA_PROJ_DIR",
    "DEPLOYMENT_MILESTONES",
    "DeploymentSnapshot",
    "LOOKBACK_L_H",
    "LiveRolloutResult",
    "MASS_CONS_BUNDLE_NAME",
    "OFFLINE_PDE_THETA_REF",
    "OnlineDeploymentBundlePack",
    "PARITY_BUNDLE_NAME",
    "SETTLED_GATE_H",
    "SETTLED_MEAN_INVENTORY_T_DEFAULT",
    "SUPPORTED_ARCHS",
    "SUPPORTED_HORIZONS_H",
    "SUPPORTED_REGIMES",
    "SurrogateRuntimePack",
    "THETA_BOUNDS",
    "THETA_HALF_WIDTHS",
    "THETA_SLIDER_SPEC",
    "TIMESERIES_BUNDLE_NAME",
    "build_kpi_summary",
    "build_settled_summary_table",
    "compute_normalized_theta_error",
    "compute_rmse_mape",
    "compute_trailing_mean_1d",
    "get_active_theta_at",
    "get_deployment_snapshot",
    "load_json_bundle",
    "load_online_deployment_bundles",
    "load_scada_telemetry_df",
    "load_surrogate_runtime",
    "normalize_arch_name",
    "normalize_regime_name",
    "resolve_online_deployment_paths",
    "run_live_causal_rollout",
]

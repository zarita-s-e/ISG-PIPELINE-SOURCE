"""Shared Model Benchmark UI context, bounded `@st.cache_data` loaders & formatters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import pandas as pd
import streamlit as st

from eda_studio.io_layer import CACHE_MAX_MANIFESTS, CACHE_MAX_WINDOW_SLICES, path_mtime_ns
from eda_studio.model_io import (
    BenchmarkInventory,
    CalibrationBenchBundle,
    FinalBenchmarkBundle,
    compute_near_t0_whip_analytics,
    discover_benchmark_bundles,
    load_calibration_bundle,
    load_master_leaderboard,
    load_master_scorecard,
    load_pool_event_family_map,
    load_prediction_catalog,
    load_predictions_for_windows,
    load_shard_truth_for_windows,
    load_training_history,
)

_ARCH_LABELS: Dict[str, str] = {
    "pi_gru": "PI-GRU",
    "pi_lstm": "PI-LSTM",
    "fno_film": "FNO-FiLM",
    "transformer": "Transformer",
}

_METHOD_LABELS: Dict[str, str] = {
    "M0": "M0 · L-BFGS Baseline",
    "M1": "M1 · L-BFGS Unconstrained (48h)",
    "M2": "M2 · LM Batched Static",
    "M3": "M3 · LM Fisher Recursive",
    "M4": "M4 · LM Extended Window",
    "M5": "M5 · LM Huber Robust",
    "M6": "M6 · UKF Sigma-Point",
    "M6_huber": "M6_huber · Huber UKF",
    "M6_iukf": "M6_iukf · Iterated Huber UKF",
    "M7": "M7 · Hybrid Physics Warm LM",
    "forward_only": "Forward Only",
}

_BASELINE_LABELS: Dict[str, str] = {
    "causal_steady_weymouth": "Causal Steady Weymouth",
    "persistence": "Persistence",
    "damped_linear_extrap": "Damped Linear Extrap",
}


@dataclass
class ModelBenchContext:
    """Reactive context shared across Model Visualization & Benchmarking pages."""

    physics_pool_dir: Path
    projections_dir: Path
    inventory: BenchmarkInventory
    active_final_bundle: Optional[FinalBenchmarkBundle]
    active_cal_bundle: Optional[CalibrationBenchBundle]
    scada_proj_dir: Optional[Path]
    clean_proj_dir: Optional[Path]
    selected_archs: Tuple[str, ...]
    master_scorecard: Optional[Dict[str, Any]]
    master_leaderboard: pd.DataFrame
    training_histories: Dict[str, Dict[str, Any]]
    cal_bundle_data: Dict[str, Any]
    scenario_meta: Dict[str, Dict[str, Any]]


def format_arch_label(arch: str) -> str:
    """Format an architecture identifier cleanly for academic UI display."""
    key = str(arch or "").strip().lower()
    return _ARCH_LABELS[key] if key in _ARCH_LABELS else (str(arch).replace("_", "-").upper() if arch else "Unknown")


def format_method_label(method_id: str) -> str:
    """Format a calibration method identifier into a concise readable label."""
    key = str(method_id or "").strip()
    return _METHOD_LABELS[key] if key in _METHOD_LABELS else (key.replace("_", " ").strip() or "Unknown")


def format_model_name(model_name: str) -> str:
    """Format base, calibrated (e.g. ``pi_gru_m6_iukf_...``), or baseline model names."""
    raw = str(model_name or "").strip()
    low = raw.lower()
    if low in _BASELINE_LABELS:
        return _BASELINE_LABELS[low]
    for arch_key, arch_lbl in _ARCH_LABELS.items():
        if low == arch_key:
            return arch_lbl
        for suffix, tag in (("_m6_iukf", "M6_iukf"), ("_m6_huber", "M6_huber"), ("_m6", "M6")):
            prefix = f"{arch_key}{suffix}"
            if low == prefix or low.startswith(f"{prefix}_"):
                return f"{arch_lbl} + {tag}"
    return format_arch_label(raw) if "_" in raw else raw


def eval_runs_mtime_sig(proj_dir: Path) -> Tuple[Tuple[str, int], ...]:
    """Build a lightweight ``(path, st_mtime_ns)`` signature for ``<proj_dir>/eval_runs/``."""
    root = Path(proj_dir) / "eval_runs"
    if not root.is_dir():
        return ((str(root), 0),)
    items = [(str(root), path_mtime_ns(root))]
    for pat in ("**/master_scorecard.json", "**/master_leaderboard.csv", "**/master_predictions.parquet", "**/metrics_history.json", "**/calibration_leaderboard.csv"):
        for p in sorted(root.glob(pat)):
            items.append((str(p), path_mtime_ns(p)))
    return tuple(dict.fromkeys(items))


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_discover_benchmark_bundles(proj_dir_str: str, mtime_sig: Tuple[Tuple[str, int], ...]) -> BenchmarkInventory:
    del mtime_sig
    return discover_benchmark_bundles(proj_dir_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_master_scorecard(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    del mtime_ns
    return load_master_scorecard(path_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_master_leaderboard(path_str: str, mtime_ns: int) -> pd.DataFrame:
    del mtime_ns
    return load_master_leaderboard(path_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_training_history(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    del mtime_ns
    return load_training_history(path_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_calibration_bundle(bundle: CalibrationBenchBundle, mtime_sig: Tuple[Tuple[str, int], ...]) -> Dict[str, Any]:
    del mtime_sig
    return load_calibration_bundle(bundle)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_pool_event_map(
    pool_dir_str: str,
    view_id: Optional[str],
    mtime_sig: Tuple[Tuple[str, int], ...],
    extra_meta_str: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    del mtime_sig
    return load_pool_event_family_map(pool_dir_str, view_id=view_id, extra_meta_path=extra_meta_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_prediction_catalog(
    parquet_path_str: str, mtime_ns: int, pool_sig: Tuple[Tuple[str, int], ...], _scenario_meta: Optional[Mapping[str, Mapping[str, Any]]] = None
) -> pd.DataFrame:
    del mtime_ns, pool_sig
    return load_prediction_catalog(parquet_path_str, scenario_meta=_scenario_meta)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_compute_whip_analytics(
    parquet_path_str: str,
    scada_proj_str: Optional[str],
    clean_proj_str: Optional[str],
    mtime_sig: Tuple[Tuple[str, int], ...],
    _scenario_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
    *,
    split: str = "test",
    models: Tuple[str, ...] = ("pi_gru", "pi_lstm", "fno_film", "transformer"),
    max_horizon_h: int = 24,
    event_families: Optional[Tuple[str, ...]] = None,
    window_classes: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    del mtime_sig
    return compute_near_t0_whip_analytics(
        parquet_path_str, scada_proj_str, clean_proj_str, _scenario_meta,
        split=split, models=models, max_horizon_h=max_horizon_h, event_families=event_families, window_classes=window_classes,
    )


@st.cache_data(max_entries=CACHE_MAX_WINDOW_SLICES, show_spinner=False)
def cached_load_predictions_for_windows(
    parquet_path_str: str, mtime_ns: int, keys: Tuple[Tuple[str, int], ...], split: str, models: Tuple[str, ...]
) -> Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]:
    del mtime_ns
    return load_predictions_for_windows(parquet_path_str, keys, split, models)


@st.cache_data(max_entries=CACHE_MAX_WINDOW_SLICES, show_spinner=False)
def cached_load_shard_truth_for_windows(
    proj_dir_str: str, split: str, keys: Tuple[Tuple[str, int], ...], mtime_sig: Tuple[Tuple[str, int], ...], include_future: bool = True
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    del mtime_sig
    return load_shard_truth_for_windows(proj_dir_str, split, keys, include_future=include_future)

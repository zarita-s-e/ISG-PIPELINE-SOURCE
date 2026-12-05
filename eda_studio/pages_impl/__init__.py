"""Shared UI context, bounded `@st.cache_data` loaders & human-readable helpers.

Cache Governance (SPEC-EDA-V1.0 §2.3):
- ``max_entries=8``  : manifests, view/projection discovery, JSON cards, catalogs, elevation.
- ``max_entries=32`` : single-scenario 961-knot Phase-1 trajectories (O(1) row-group seek).
- ``max_entries=16`` : per-scenario Phase-2 window slices.
Every cached wrapper is keyed on ``(path, st_mtime_ns)`` so disk changes and cache
refresh invalidate cleanly while resident memory stays ``<= 250 MiB``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import gc
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import pyarrow as pa
import streamlit as st

from eda_studio.diagnostics import evaluate_eval_predictions_scorecard
from eda_studio.io_layer import (
    CACHE_MAX_MANIFESTS,
    CACHE_MAX_TRAJECTORIES,
    CACHE_MAX_WINDOW_SLICES,
    PHASE2_CATALOG_COLUMNS,
    REPO_ROOT,
    EvalRunSummary,
    ProjectionSummary,
    ViewSummary,
    clear_all_caches,
    discover_eval_runs,
    discover_projections,
    discover_views,
    load_elevation_profile_csv,
    load_eval_predictions_table,
    load_eval_scorecard_json,
    load_projection_artifacts,
    load_view_manifests,
    load_window_catalog,
    path_mtime_ns,
    read_scenario_trajectory,
    read_scenario_windows,
    verify_lineage_live,
)

# Minimal window columns needed by View 4 & Baseline Arena (skips delta_F_seg_* & mode_dP_bar to bound RSS)
_STUDIO_WINDOW_BASE_COLUMNS: Tuple[str, ...] = (
    *PHASE2_CATALOG_COLUMNS,
    "X_hist",
    "P_0_ends",
    "U_fut",
    "P_ends_fut",
    "linepack_kg",
)


def _release_native_memory() -> None:
    """Release unused Arrow pool buffers and trim glibc arenas to keep live RSS well below 250 MiB."""
    pa.default_memory_pool().release_unused()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

_SPLIT_LABELS: Dict[str, str] = {
    "all": "All splits",
    "in_distribution": "In-distribution (train / val / test)",
    "train": "Train",
    "val": "Validation",
    "test": "Test",
    "ood_v4_0_amplitude": "OOD · Amplitude",
    "ood_v4_0_corner_mhe": "OOD · Corner MHE",
    "ood_v4_0_functional_zeroshot": "OOD · Functional zero-shot",
}

_EVENT_FAMILY_LABELS: Dict[str, str] = {
    "all": "All event families",
    "step_change": "Step change",
    "ramp_transition": "Ramp transition",
    "diurnal_demand_swing": "Diurnal demand swing",
    "packing_unpacking": "Packing & unpacking",
    "compressor_trip_recovery": "Compressor trip recovery",
    "maintenance_intervention": "Maintenance intervention",
    "ood_amplitude": "OOD · Amplitude",
    "ood_corner_mhe": "OOD · Corner MHE",
    "ood_functional": "OOD · Functional",
}


_QA_PLAIN_NAMES: Dict[str, str] = {
    "Pillar_A_Lineage": "Asset provenance and checksums",
    "Gate_A1_Rejection_Bias": "Sampling completeness and acceptance rate",
    "Gate_B1_State_Slew_Bounds": "Pressure and flow slew-rate bounds",
    "Gate_B2_Mass_Balance": "Dual linepack mass conservation",
    "Gate_B3_AntiDegeneracy_ODD": "Operating envelope coverage",
    "Gate_B4_MHE_Conditioning": "Parameter identifiability and excitation",
    "Gate_C1_Zero_Leakage_Causality": "Zero-leakage causal split separation",
    "Gate_C2_SCADA_Allowlist": "Virtual SCADA channel allowlist",
    "Gate_C3_Normalization_Bijection": "Train-only normalization stability",
    "Gate_C4_Causal_Baselines": "Causal physical baseline checks",
    "Gate_D_Steady_Branch_Autograd": "Steady-branch differentiability",
    "Gate_D_DataLoader_Throughput": "Training dataloader throughput",
}

_QA_TEXT_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    ("keys=['P_0_ends', 'U_fut', 'X_hist']", "Endpoint pressures, controls, lookback"),
    ("min_cell=", "min cell = "),
    ("overall=", "overall = "),
    ("max |dX_hist|=", "max lookback diff = "),
    ("|dP0|=", "initial pressure diff = "),
    ("min_std=", "min std = "),
    ("m0_err=", "initial linepack err = "),
    ("m0_err<", "initial linepack err < "),
    ("|dP/dk_c|", "|∂P/∂kᶜ|"),
    ("cond2=", "cond₂ = "),
    ("cond2<", "cond₂ < "),
    ("git=", "commit "),
    ("baro=", "barotropic = "),
    ("baro <", "barotropic <"),
    ("breath=", "breathing = "),
    ("breath <", "breathing <"),
    ("steady=", "steady = "),
    ("steady>=", "steady >= "),
    ("active=", "active = "),
    ("active>=", "active >= "),
    ("min |dm|=", "min flow change = "),
    ("still |dP/dt|=", "quiet pressure drift = "),
)


def format_qa_gate_name(gate: object) -> str:
    """Convert raw QA gate code into plain English."""
    key = str(gate or "")
    return _QA_PLAIN_NAMES.get(key, key.replace("_", " ").strip())


def format_qa_summary_text(raw: object) -> str:
    """Replace raw code identifiers in QA summaries with human-readable notation."""
    txt = str(raw or "")
    for old, new in _QA_TEXT_REPLACEMENTS:
        txt = txt.replace(old, new)
    return txt


@dataclass
class StudioContext:
    """Global reactive context shared by the top control bar and all four views."""

    physics_pool_dir: Path
    projections_dir: Path
    view_id: str
    view_summary: ViewSummary
    manifest_bundle: Dict[str, Any]
    filtered_df: pd.DataFrame
    selected_scenario_id: str
    primary_proj: Optional[ProjectionSummary]
    primary_artifacts: Dict[str, Any]
    primary_catalog: pd.DataFrame
    quick_jump_presets: Dict[str, Dict[str, Any]]
    available_projs: Tuple[ProjectionSummary, ...] = ()


# ---------------------------------------------------------------------------
# Human-Readable Formatting & Card Chrome Helpers
# ---------------------------------------------------------------------------


def format_split_label(split: str) -> str:
    """Convert raw split key into concise publication-grade label."""
    key = str(split)
    if key in _SPLIT_LABELS:
        return _SPLIT_LABELS[key]
    return key.replace("_", " ").strip().capitalize()


def format_event_family(family: str) -> str:
    """Convert raw event_family key into concise sentence-case label."""
    key = str(family)
    if key in _EVENT_FAMILY_LABELS:
        return _EVENT_FAMILY_LABELS[key]
    return key.replace("_", " ").strip().capitalize()


def short_scenario_id(scenario_id: str) -> str:
    """Extract concise scenario suffix (e.g. ``s000004`` from ``cmp_...__s000004``)."""
    raw = str(scenario_id)
    return raw.split("__", 1)[-1] if "__" in raw else raw


def format_scenario_label(scenario_id: str, split: str, event_family: str) -> str:
    """Format a readable selector label such as ``s000004 — Test · Step change``."""
    sid = short_scenario_id(scenario_id)
    sp = format_split_label(split)
    fam = format_event_family(event_family)
    if sp.startswith("OOD") and fam.startswith("OOD"):
        return f"{sid} — {sp}"
    if fam and fam != "All event families":
        return f"{sid} — {sp} · {fam}"
    return f"{sid} — {sp}"


def format_error_pct(val_pct: float) -> str:
    """Format a percentage conservation residual cleanly across 1e-6% .. 10% scales."""
    v = float(val_pct)
    if v == 0.0:
        return "0.00%"
    if abs(v) >= 0.01:
        return f"{v:.2f}%"
    if abs(v) >= 0.0001:
        return f"{v:.4f}%"
    return f"{v:.2e}%"


def card_header(title: str, caption: Optional[str] = None) -> Any:
    """Render a consistent academic card header and return a right-aligned controls container."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.markdown(f"**{title}**")
            if caption:
                st.caption(caption)
        return st.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            width="content",
        )


def kpi_metric(
    label: str,
    value: Any,
    delta: Any = None,
    *,
    delta_color: str = "off",
    icon: Optional[str] = None,
    help_text: Optional[str] = None,
) -> None:
    """Render an equal-height bordered academic KPI card without stock-ticker arrows."""
    st.metric(
        label,
        value,
        delta=delta,
        delta_color=delta_color,
        delta_arrow="off",
        icon=icon,
        help=help_text,
        border=True,
        height="stretch",
    )


# ---------------------------------------------------------------------------
# Path & (path, st_mtime_ns) Signature Helpers
# ---------------------------------------------------------------------------


def resolve_studio_path(raw: str) -> Path:
    """Resolve CLI/env path relative to CWD or repository root."""
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p.resolve(strict=False)
    repo_cand = REPO_ROOT / p
    if repo_cand.exists():
        return repo_cand.resolve(strict=False)
    return p.resolve(strict=False)


def _dir_entries_mtime_sig(directory: Path, pattern: str = "*") -> Tuple[Tuple[str, int], ...]:
    if not directory.is_dir():
        return ((str(directory), 0),)
    items: List[Tuple[str, int]] = [(str(directory), path_mtime_ns(directory))]
    for child in sorted(directory.glob(pattern)):
        items.append((str(child), path_mtime_ns(child)))
    return tuple(items)


def _dir_sig_for_views(pool_dir: Path) -> Tuple[Tuple[str, int], ...]:
    return _dir_entries_mtime_sig(pool_dir / "views", "*.json")


def _dir_sig_for_projections(proj_dir: Path) -> Tuple[Tuple[str, int], ...]:
    return _dir_entries_mtime_sig(proj_dir, "*__*")


def _dir_sig_for_eval_runs(proj_dir: Path) -> Tuple[Tuple[str, int], ...]:
    eval_root = proj_dir / "eval_runs"
    if not eval_root.is_dir():
        return ((str(eval_root), 0),)
    items: List[Tuple[str, int]] = [(str(eval_root), path_mtime_ns(eval_root))]
    for pattern in (
        "*.parquet",
        "**/*.parquet",
        "*.npz",
        "**/*.npz",
        "eval_scorecard.json",
        "**/eval_scorecard.json",
    ):
        for child in sorted(eval_root.glob(pattern)):
            if child.is_file():
                items.append((str(child.resolve()), path_mtime_ns(child)))
    return tuple(dict.fromkeys(items))


def lineage_mtime_sig(pool_dir: Path, view_id: str, proj_dir: Optional[Path] = None) -> Tuple[Tuple[str, int], ...]:
    items: List[Tuple[str, int]] = [
        (str(pool_dir / "pool_registry.json"), path_mtime_ns(pool_dir / "pool_registry.json")),
        (str(pool_dir / "views" / f"{view_id}.json"), path_mtime_ns(pool_dir / "views" / f"{view_id}.json")),
        (str(REPO_ROOT / "configs" / "simulation_config.json"), path_mtime_ns(REPO_ROOT / "configs" / "simulation_config.json")),
    ]
    lock_dir = pool_dir / "assets_lock"
    if lock_dir.is_dir():
        for child in sorted(lock_dir.iterdir()):
            if child.is_file():
                items.append((str(child), path_mtime_ns(child)))
    if proj_dir is not None:
        items.extend(projection_artifacts_mtime_sig(proj_dir))
    return tuple(items)


def view_manifest_mtime_sig(pool_dir: Path, view_id: str) -> Tuple[Tuple[str, int], ...]:
    view_path = pool_dir / "views" / f"{view_id}.json"
    entries: List[Tuple[str, int]] = [(str(view_path), path_mtime_ns(view_path))]
    if view_path.is_file():
        try:
            doc = json.loads(view_path.read_text(encoding="utf-8"))
            for cid in doc.get("campaigns") or []:
                cdir = pool_dir / "campaigns" / str(cid)
                for rel in (
                    "manifest.parquet",
                    "dataset_card.json",
                    "rejected/rejection_ledger.parquet",
                    "rejected/rejected_ledger.parquet",
                ):
                    p = cdir / rel
                    entries.append((str(p), path_mtime_ns(p)))
            for pname in doc.get("ood_packs") or []:
                odir = pool_dir / "ood_packs" / str(pname)
                for rel in (
                    "manifest.parquet",
                    "rejected/rejection_ledger.parquet",
                    "rejected/rejected_ledger.parquet",
                ):
                    p = odir / rel
                    entries.append((str(p), path_mtime_ns(p)))
        except Exception:
            pass
    return tuple(entries)


def projection_artifacts_mtime_sig(proj_dir: Path) -> Tuple[Tuple[str, int], ...]:
    names = ("prepare_card.json", "normalization.json", "qa_report.json", "modal_basis.npz")
    return tuple((str(proj_dir / name), path_mtime_ns(proj_dir / name)) for name in names)


def projection_shards_mtime_sig(
    proj_dir: Path, splits: Optional[Sequence[str]] = None
) -> Tuple[Tuple[str, int], ...]:
    shards_root = proj_dir / "shards"
    if not shards_root.is_dir():
        return ((str(shards_root), 0),)
    split_set = set(splits) if splits is not None else None
    entries: List[Tuple[str, int]] = []
    for sp_dir in sorted(shards_root.iterdir()):
        if not sp_dir.is_dir():
            continue
        if split_set is not None and sp_dir.name not in split_set:
            continue
        for sf in sorted(sp_dir.glob("*.parquet")):
            entries.append((str(sf), path_mtime_ns(sf)))
    return tuple(entries)


# ---------------------------------------------------------------------------
# Bounded @st.cache_data Wrappers (SPEC-EDA-V1.0 §2.3)
# ---------------------------------------------------------------------------


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_discover_views(
    pool_dir_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> List[ViewSummary]:
    del mtime_sig
    return discover_views(pool_dir_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_discover_projections(
    proj_dir_str: str,
    view_id: Optional[str],
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> List[ProjectionSummary]:
    del mtime_sig
    return discover_projections(proj_dir_str, view_id=view_id)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_view_manifests(
    pool_dir_str: str,
    view_id: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> Dict[str, Any]:
    del mtime_sig
    bundle = load_view_manifests(pool_dir_str, view_id, use_cache=False)
    _release_native_memory()
    return bundle


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_scenario_label_map(
    pool_dir_str: str,
    view_id: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
    _all_df: pd.DataFrame,
) -> Dict[str, str]:
    """Cache human-readable scenario selector labels across reruns (avoids 8k loop per rerun)."""
    del pool_dir_str, view_id, mtime_sig
    if _all_df.empty:
        return {}
    sids = _all_df["scenario_id"].astype(str).tolist()
    splits = (
        _all_df["split"].astype(str).tolist()
        if "split" in _all_df.columns
        else [""] * len(sids)
    )
    fams = (
        _all_df["event_family"].astype(str).tolist()
        if "event_family" in _all_df.columns
        else [""] * len(sids)
    )
    return {
        sid: format_scenario_label(sid, sp, fam)
        for sid, sp, fam in zip(sids, splits, fams)
    }


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_verify_lineage_live(
    pool_dir_str: str,
    view_id: str,
    proj_dir_str: Optional[str],
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> Dict[str, Any]:
    del mtime_sig
    return verify_lineage_live(
        pool_dir_str,
        view_id=view_id,
        projection_dir=proj_dir_str,
    )


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_discover_eval_runs(
    proj_dir_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> List[EvalRunSummary]:
    del mtime_sig
    return discover_eval_runs(proj_dir_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_eval_predictions(
    paths_tuple: Tuple[str, ...],
    mtimes_tuple: Tuple[int, ...],
) -> Dict[str, Any]:
    del mtimes_tuple
    bundle = load_eval_predictions_table(list(paths_tuple))
    _release_native_memory()
    return bundle


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_eval_scorecard(
    scorecard_path_str: str,
    mtime_ns: int,
) -> Optional[Dict[str, Any]]:
    del mtime_ns
    return load_eval_scorecard_json(scorecard_path_str)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_evaluate_eval_scorecard(
    paths_tuple: Tuple[str, ...],
    mtimes_tuple: Tuple[int, ...],
    proj_dir_str: str,
    shards_sig: Tuple[Tuple[str, int], ...],
) -> Dict[str, Any]:
    del shards_sig
    bundle = cached_load_eval_predictions(paths_tuple, mtimes_tuple)
    res = evaluate_eval_predictions_scorecard(bundle, proj_dir_str)
    _release_native_memory()
    return res


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_projection_artifacts(
    proj_dir_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> Dict[str, Any]:
    del mtime_sig
    return load_projection_artifacts(proj_dir_str, use_cache=False)


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_window_catalog(
    proj_dir_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
    splits: Optional[Tuple[str, ...]] = None,
) -> pd.DataFrame:
    del mtime_sig
    df = load_window_catalog(proj_dir_str, splits=splits, use_cache=False)
    _release_native_memory()
    return df


@st.cache_data(max_entries=CACHE_MAX_MANIFESTS, show_spinner=False)
def cached_load_elevation_profile(
    pool_dir_str: str,
    mtime_ns: int,
    n_nodes: int = 40,
) -> Dict[str, Any]:
    del mtime_ns
    return load_elevation_profile_csv(physics_pool_dir=pool_dir_str, n_nodes=n_nodes)


@st.cache_data(max_entries=CACHE_MAX_TRAJECTORIES, show_spinner=False)
def cached_read_scenario_trajectory(
    shard_path_str: str,
    shard_mtime_ns: int,
    row_group_idx: int,
    expected_scenario_id: str,
) -> Dict[str, Any]:
    """O(1) single-scenario 961-knot row-group seek (bounded to max_entries=32)."""
    del shard_mtime_ns
    traj = read_scenario_trajectory(
        shard_path_str,
        int(row_group_idx),
        expected_scenario_id=expected_scenario_id,
        use_cache=False,
    )
    assert isinstance(traj, dict)
    _release_native_memory()
    return traj


@st.cache_data(max_entries=CACHE_MAX_WINDOW_SLICES, show_spinner=False)
def cached_read_scenario_windows(
    proj_dir_str: str,
    scenario_id: str,
    split: Optional[str],
    shard_mtime_sig: Tuple[Tuple[str, int], ...],
    n_modes: int = 38,
    _catalog_df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, Any]]:
    """Lazy per-scenario Phase-2 window slice reader (bounded to max_entries=16)."""
    del shard_mtime_sig
    cols = (*_STUDIO_WINDOW_BASE_COLUMNS, *(f"mode_psi_{i:02d}" for i in range(max(0, int(n_modes)))))
    wins = read_scenario_windows(
        proj_dir_str,
        scenario_id,
        split=split,
        catalog_df=_catalog_df,
        columns=cols,
        use_cache=False,
    )
    _release_native_memory()
    return wins


# ---------------------------------------------------------------------------
# High-Level Context Data Accessors & State Synchronizers
# ---------------------------------------------------------------------------


def get_active_trajectory(ctx: StudioContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fetch manifest row + O(1) row-group trajectory for ``ctx.selected_scenario_id``."""
    df = ctx.manifest_bundle["all_manifest_df"]
    matches = df[df["scenario_id"].astype(str) == str(ctx.selected_scenario_id)]
    if matches.empty:
        raise KeyError(f"Scenario {ctx.selected_scenario_id!r} not found in view {ctx.view_id!r}.")
    row = matches.iloc[0].to_dict()
    shard_path = Path(str(row["abs_file_path"]))
    traj = cached_read_scenario_trajectory(
        str(shard_path),
        path_mtime_ns(shard_path),
        int(row["row_group_idx"]),
        str(ctx.selected_scenario_id),
    )
    return row, traj


def get_scenario_windows(
    proj: Optional[ProjectionSummary],
    scenario_id: str,
    catalog_df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, Any]]:
    """Fetch cached Phase-2 windows for ``scenario_id`` from *proj*."""
    if proj is None:
        return []
    split_val: Optional[str] = None
    if catalog_df is not None and not catalog_df.empty and "scenario_id" in catalog_df.columns:
        sub = catalog_df[catalog_df["scenario_id"].astype(str) == str(scenario_id)]
        if sub.empty:
            return []
        splits = sub["split"].astype(str).unique().tolist()
        if len(splits) == 1:
            split_val = splits[0]
        shard_sig = tuple(
            sorted((str(p), path_mtime_ns(p)) for p in sub["abs_shard_path"].astype(str).unique())
        )
    else:
        shard_sig = projection_shards_mtime_sig(proj.projection_dir)
    return cached_read_scenario_windows(
        str(proj.projection_dir.resolve()),
        str(scenario_id),
        split_val,
        shard_sig,
        n_modes=int(proj.n_modes),
        _catalog_df=catalog_df,
    )


def get_elevation_profile(ctx: StudioContext) -> Dict[str, Any]:
    """Load cached ``elevation_profile.csv`` elevation profile keyed on mtime."""
    lock_dir = ctx.physics_pool_dir / "assets_lock"
    matches = (
        sorted(lock_dir.glob("elevation_profile_*.csv")) or sorted(lock_dir.glob("*.csv"))
        if lock_dir.is_dir()
        else []
    )
    csv_path = matches[-1] if matches else (REPO_ROOT / "data" / "elevation_profile.csv")
    return cached_load_elevation_profile(str(ctx.physics_pool_dir), path_mtime_ns(csv_path))


def request_scenario_switch(scenario_id: str) -> None:
    """Queue a global scenario_id switch cleanly before top control bar instantiation."""
    st.session_state["_pending_scenario_id"] = str(scenario_id)
    st.rerun()


def extract_clicked_scenario_id(
    event: Any,
    valid_ids: Iterable[str],
) -> Optional[Tuple[Tuple[Any, ...], str]]:
    """Extract ``(event_token, scenario_id)`` from a Streamlit Plotly ``on_select`` return."""
    if event is None:
        return None
    selection = event.get("selection") if isinstance(event, Mapping) else getattr(event, "selection", None)
    if not selection:
        return None
    points = selection.get("points") if isinstance(selection, Mapping) else getattr(selection, "points", None)
    if not points:
        return None
    pt = points[0]
    if not isinstance(pt, Mapping):
        return None
    cd = pt.get("customdata")
    sid = str(cd[0]) if isinstance(cd, (list, tuple)) and len(cd) > 0 else (str(cd) if cd is not None else "")
    valid_set = set(valid_ids)
    if not sid or sid not in valid_set:
        return None
    token = (pt.get("curve_number"), pt.get("point_index"), pt.get("point_number"), sid)
    return token, sid


def handle_scatter_click(event: Any, all_df: pd.DataFrame, active_sid: str) -> None:
    """Switch active scenario globally when a user clicks a point on a scatter figure."""
    if all_df.empty or "scenario_id" not in all_df.columns:
        return
    parsed = extract_clicked_scenario_id(event, all_df["scenario_id"].astype(str).tolist())
    if parsed is None:
        return
    token, clicked_sid = parsed
    if token != st.session_state.get("_last_scatter_token") and clicked_sid != active_sid:
        st.session_state["_last_scatter_token"] = token
        request_scenario_switch(clicked_sid)


def clear_studio_caches() -> None:
    """Invalidate all Streamlit + io_layer bounded caches cleanly."""
    clear_all_caches()
    _release_native_memory()


__all__ = [
    "StudioContext",
    "_dir_sig_for_eval_runs",
    "_dir_sig_for_projections",
    "_dir_sig_for_views",
    "cached_discover_eval_runs",
    "cached_discover_projections",
    "cached_discover_views",
    "cached_evaluate_eval_scorecard",
    "cached_load_elevation_profile",
    "cached_load_eval_predictions",
    "cached_load_eval_scorecard",
    "cached_load_projection_artifacts",
    "cached_load_view_manifests",
    "cached_load_window_catalog",
    "cached_read_scenario_trajectory",
    "cached_read_scenario_windows",
    "cached_scenario_label_map",
    "cached_verify_lineage_live",
    "card_header",
    "clear_studio_caches",
    "extract_clicked_scenario_id",
    "format_error_pct",
    "format_event_family",
    "format_qa_gate_name",
    "format_qa_summary_text",
    "format_scenario_label",
    "format_split_label",
    "get_active_trajectory",
    "get_elevation_profile",
    "get_scenario_windows",
    "handle_scatter_click",
    "kpi_metric",
    "lineage_mtime_sig",
    "projection_artifacts_mtime_sig",
    "projection_shards_mtime_sig",
    "request_scenario_switch",
    "resolve_studio_path",
    "short_scenario_id",
    "view_manifest_mtime_sig",
]

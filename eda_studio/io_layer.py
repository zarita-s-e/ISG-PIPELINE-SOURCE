"""Read-only Physics Pool & Projection I/O layer for `eda_studio` (SPEC-EDA-V1.0).

Enforces core architectural invariants:
1. O(1) lazy single-scenario trajectory reads via ``pq.ParquetFile.read_row_group``
   (NEVER ``pq.read_table()`` on Phase-1 trajectory shards).
2. Strict read-only immutability guard (``ImmutableArtifactError``) blocking
   writes to ``configs/simulation_config.json``, ``data/physics_pool/**``,
   ``engine/**``, or any sealed campaign/view.
3. Bounded LRU & Streamlit ``@st.cache_data(max_entries=...)`` caching keyed on
   ``(path, st_mtime_ns)`` to keep resident memory well below ``250 MiB``.
4. Schema-driven auto-discovery verifying PyArrow footer ``sml.schema_id``
   (``sml-pool-traj-v4``, ``sml-pool-manifest-v4``, ``sml-proj-shard-v4.1``).
5. Live SHA-256 cryptographic lineage verification, ``elevation_profile.csv`` elevation
   loading, and optional external surrogate ``.parquet``/``.npz`` loading.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from eda_studio import ImmutableArtifactError

# ---------------------------------------------------------------------------
# Canonical Paths & Schema Constants
# ---------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_PHYSICS_POOL_DIR: Path = REPO_ROOT / "data" / "physics_pool"
DEFAULT_PROJECTIONS_DIR: Path = REPO_ROOT / "data" / "projections"
DEFAULT_CONFIGS_DIR: Path = REPO_ROOT / "configs"
PROTECTED_SIM_CONFIG_NAME: str = "simulation_config.json"

EXPECTED_TRAJECTORY_SCHEMA_ID: str = "sml-pool-traj-v4"
EXPECTED_MANIFEST_SCHEMA_ID: str = "sml-pool-manifest-v4"
EXPECTED_REJECTION_SCHEMA_ID: str = "sml-pool-rejection-ledger-v4"
EXPECTED_PROJECTION_SCHEMA_ID: str = "sml-proj-shard-v4.1"
EXPECTED_EVAL_PREDICTIONS_SCHEMA_ID: str = "sml-predictions-eval-v4.1"
EXPECTED_TRAJECTORY_KNOTS: int = 961

PHASE2_CATALOG_COLUMNS: Tuple[str, ...] = (
    "scenario_id",
    "seed_hex",
    "t0_s",
    "a_tau",
    "window_class",
    "alpha_eps",
    "k_c",
    "eps_drift_kg_s",
)

# Canonical 4 engine assets locked in data/physics_pool/assets_lock/
CANONICAL_LOCKED_ASSETS: Dict[str, Tuple[str, str]] = {
    "pvt_table": (
        "lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz",
        "gerg2008_pvt_50x50",
    ),
    "temperature_shape_model": (
        "data/temperature_shape_model.pkl",
        "temperature_shape_model",
    ),
    "elevation_survey": (
        "data/elevation_profile.csv",
        "elevation_profile",
    ),
    "engine_vv_report": (
        "benchmarks/engine_vv_report.json",
        "engine_vv_report",
    ),
}

# Cache capacity budgets mandated by SPEC-EDA-V1.0 §2.3
CACHE_MAX_MANIFESTS: int = 8
CACHE_MAX_TRAJECTORIES: int = 32
CACHE_MAX_WINDOW_SLICES: int = 16

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Process Memory & Bounded LRU Cache Infrastructure
# ---------------------------------------------------------------------------


def get_process_rss_mib() -> float:
    """Return current Python process Resident Set Size (RSS) in MiB."""
    rss_bytes = psutil.Process(os.getpid()).memory_info().rss
    return float(rss_bytes) / (1024.0 * 1024.0)


def path_mtime_ns(path: Union[str, Path]) -> int:
    """Return ``st_mtime_ns`` for an existing path, or ``0`` if absent."""
    try:
        return int(Path(path).stat().st_mtime_ns)
    except OSError:
        return 0


class BoundedLRUCache:
    """Thread-safe bounded LRU cache backed by :class:`collections.OrderedDict`."""

    def __init__(self, max_entries: int) -> None:
        if int(max_entries) < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.max_entries: int = int(max_entries)
        self._store: "OrderedDict[Any, Any]" = OrderedDict()
        self._lock = threading.RLock()
        self._hits: int = 0
        self._misses: int = 0

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key not in self._store:
                self._misses += 1
                return default
            self._store.move_to_end(key)
            self._hits += 1
            return self._store[key]

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = value
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def get_or_load(self, key: Any, loader: Callable[[], T]) -> T:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._hits += 1
                return self._store[key]
        value = loader()
        with self._lock:
            self._misses += 1
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = value
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return value

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "size": len(self._store),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


_MANIFEST_LRU = BoundedLRUCache(max_entries=CACHE_MAX_MANIFESTS)
_TRAJECTORY_LRU = BoundedLRUCache(max_entries=CACHE_MAX_TRAJECTORIES)
_WINDOW_LRU = BoundedLRUCache(max_entries=CACHE_MAX_WINDOW_SLICES)
_CATALOG_LRU = BoundedLRUCache(max_entries=CACHE_MAX_MANIFESTS)
_ARTIFACTS_LRU = BoundedLRUCache(max_entries=CACHE_MAX_MANIFESTS)
_FOOTER_META_LRU = BoundedLRUCache(max_entries=CACHE_MAX_WINDOW_SLICES)


_ST_CACHED_FNS: Dict[str, Callable[..., Any]] = {}


def _streamlit_cache_active() -> bool:
    """Return True only when Streamlit is already imported and a ScriptRunContext is active.

    Checking ``"streamlit" in sys.modules`` first avoids importing Streamlit (and its
    ~80 MiB dependency tree) during pure-Python / CLI / unit-test execution.
    """
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:
            return get_script_run_ctx() is not None
    except Exception:
        return False


def _get_st_cached(name: str, max_entries: int, fn: Callable[..., T]) -> Callable[..., T]:
    """Lazily wrap *fn* with ``@st.cache_data(max_entries=...)`` when inside Streamlit."""
    cached = _ST_CACHED_FNS.get(name)
    if cached is None:
        import streamlit as st

        cached = st.cache_data(max_entries=int(max_entries), show_spinner=False)(fn)
        _ST_CACHED_FNS[name] = cached
    return cached


# ---------------------------------------------------------------------------
# Strict Immutability Guard (SPEC-EDA-V1.0 §2.2 & E-02)
# ---------------------------------------------------------------------------


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _dir_is_sealed_on_disk(directory: Path) -> bool:
    """Return True if *directory* exists and has zero write permission bits."""
    if not directory.is_dir():
        return False
    write_mask = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    try:
        return (directory.stat().st_mode & write_mask) == 0
    except OSError:
        return False


def _json_marks_sealed(json_path: Path) -> bool:
    """Return True if a JSON card/view declares ``sealed == True``."""
    if not json_path.is_file():
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    if doc.get("sealed") is True:
        return True
    qa_summary = doc.get("qa_summary")
    if isinstance(qa_summary, dict) and qa_summary.get("sealed") is True:
        return True
    meta = doc.get("metadata")
    if isinstance(meta, dict) and meta.get("sealed") is True:
        return True
    return False


def _registry_marks_campaign_sealed(registry_path: Path, campaign_id: str) -> bool:
    if not registry_path.is_file():
        return False
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    for entry in reg.get("campaigns", []) or []:
        if isinstance(entry, dict) and str(entry.get("campaign_id")) == campaign_id:
            if entry.get("sealed") is True:
                return True
    return False


def check_path_mutability(
    path: Union[str, Path],
    *,
    repo_root: Union[str, Path] = REPO_ROOT,
    physics_pool_dir: Optional[Union[str, Path]] = None,
) -> Tuple[bool, str]:
    """Evaluate whether *path* is safe to write.

    Returns ``(is_mutable, reason)`` where ``reason`` is empty when mutable.
    """
    root = Path(repo_root).resolve(strict=False)
    target = Path(path).resolve(strict=False)

    # 1. Protected reference config: configs/simulation_config.json
    protected_sim_cfg = (root / "configs" / PROTECTED_SIM_CONFIG_NAME).resolve(strict=False)
    if target == protected_sim_cfg or (
        target.name == PROTECTED_SIM_CONFIG_NAME and target.parent.name == "configs"
    ):
        return (
            False,
            f"Protected reference solver configuration is strictly read-only: {target}",
        )

    # 2. Protected physics pool trees (canonical repo pilot & prod pools + any caller-supplied pool)
    protected_pools = [
        (root / "data" / "physics_pool").resolve(strict=False),
        (root / "data" / "physics_pool_prod").resolve(strict=False),
    ]
    if physics_pool_dir is not None:
        protected_pools.append(Path(physics_pool_dir).resolve(strict=False))

    for pool_root in protected_pools:
        if _is_within(target, pool_root):
            return (
                False,
                f"Physics Pool artifacts under '{pool_root}' are immutable: {target}",
            )

    # 3. Protected solver engine package
    engine_root = (root / "engine").resolve(strict=False)
    if _is_within(target, engine_root):
        return (
            False,
            f"Physics engine source directory '{engine_root}' is strictly read-only: {target}",
        )

    # 4. Sealed campaign / sealed view check (works even for pools outside repo_root)
    if target.suffix.lower() == ".json":
        if _json_marks_sealed(target):
            return (
                False,
                f"Target JSON artifact is marked sealed=True and cannot be modified: {target}",
            )
        if target.parent.name == "views" and target.is_file():
            try:
                view_doc = json.loads(target.read_text(encoding="utf-8"))
            except Exception:
                view_doc = {}
            if isinstance(view_doc, dict):
                pool_candidate = target.parent.parent
                reg_path = pool_candidate / "pool_registry.json"
                for cid in view_doc.get("campaigns") or []:
                    cid_s = str(cid)
                    cdir = pool_candidate / "campaigns" / cid_s
                    if (
                        _registry_marks_campaign_sealed(reg_path, cid_s)
                        or _json_marks_sealed(cdir / "dataset_card.json")
                        or _dir_is_sealed_on_disk(cdir)
                    ):
                        return (
                            False,
                            f"View '{target.stem}' references sealed campaign '{cid_s}' and cannot be modified: {target}",
                        )

    ancestors = [target] + list(target.parents)
    for anc in ancestors:
        card_path = anc / "dataset_card.json"
        if card_path.is_file():
            if _json_marks_sealed(card_path):
                return (
                    False,
                    f"Campaign at '{anc}' is sealed (dataset_card.json sealed=True): {target}",
                )
            if _dir_is_sealed_on_disk(anc):
                return (
                    False,
                    f"Campaign at '{anc}' is sealed read-only on disk (chmod a-w): {target}",
                )

        if anc.parent.name == "campaigns":
            reg_path = anc.parent.parent / "pool_registry.json"
            if _registry_marks_campaign_sealed(reg_path, anc.name):
                return (
                    False,
                    f"Campaign '{anc.name}' is sealed in '{reg_path}': {target}",
                )

        if anc == root:
            break

    return True, ""


def assert_path_mutable(
    path: Union[str, Path],
    *,
    repo_root: Union[str, Path] = REPO_ROOT,
    physics_pool_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Verify *path* is mutable; raise :class:`ImmutableArtifactError` otherwise."""
    mutable, reason = check_path_mutability(
        path,
        repo_root=repo_root,
        physics_pool_dir=physics_pool_dir,
    )
    if not mutable:
        raise ImmutableArtifactError(reason)
    return Path(path).resolve(strict=False)


# ---------------------------------------------------------------------------
# Zero-Read Parquet Footer Inspection
# ---------------------------------------------------------------------------


def _decode_kv_metadata(raw_meta: Optional[Mapping[bytes, bytes]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not raw_meta:
        return out
    for k, v in raw_meta.items():
        if k == b"ARROW:schema":
            continue
        ks = k.decode("utf-8", errors="replace") if isinstance(k, bytes) else str(k)
        vs = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
        out[ks] = vs
    return out


def _open_parquet_file_fast(path: Path) -> pq.ParquetFile:
    """Open a ParquetFile using bounded-cached FileMetaData keyed on (path, mtime_ns).

    Uses ``memory_map=False, pre_buffer=True`` so PyArrow coalesces the single
    row group's column reads (~600 KiB) for ~10 ms latency without mmap-pinning
    the full multi-scenario shard into resident memory.
    """
    key = (str(path), path_mtime_ns(path))
    cached_meta = _FOOTER_META_LRU.get(key)
    if cached_meta is not None:
        return pq.ParquetFile(path, metadata=cached_meta, memory_map=False, pre_buffer=True)
    pf = pq.ParquetFile(path, memory_map=False, pre_buffer=True)
    _FOOTER_META_LRU.set(key, pf.metadata)
    return pf


def _wrap_parquet_read_error(
    exc: OSError,
    path: Union[str, Path],
    pf: Optional[pq.ParquetFile] = None,
) -> OSError:
    """Enrich PyArrow Parquet version-mismatch errors with actionable diagnostics."""
    msg = str(exc)
    if "repetition level histogram" in msg.lower():
        created_by = ""
        if pf is not None:
            try:
                created_by = str(pf.metadata.created_by or "")
            except Exception:
                created_by = ""
        writer_note = f" (written by {created_by!r})" if created_by else ""
        venv_py = REPO_ROOT / "venv" / "bin" / "python"
        launch_hint = (
            "./venv/bin/python -m eda_studio.cli"
            if venv_py.is_file()
            else "a Python environment with pyarrow>=20.0.0"
        )
        return OSError(
            f"{msg} while reading {path}{writer_note}. "
            f"Active runtime uses pyarrow {pa.__version__} ({sys.executable}), which cannot read "
            "Parquet size-statistics histograms written by pyarrow>=20. "
            f"Launch EDA Studio via `{launch_hint}` or upgrade pyarrow>=20.0.0."
        )
    return exc


def _read_parquet_table(
    pf: pq.ParquetFile,
    path: Union[str, Path],
    *,
    columns: Optional[Sequence[str]] = None,
    use_threads: bool = False,
) -> pa.Table:
    """Read a ParquetFile table, wrapping PyArrow version-mismatch errors cleanly."""
    try:
        return pf.read(columns=columns, use_threads=use_threads)
    except OSError as exc:
        wrapped = _wrap_parquet_read_error(exc, path, pf)
        if wrapped is not exc:
            raise wrapped from exc
        raise


def _read_parquet_row_group(
    pf: pq.ParquetFile,
    path: Union[str, Path],
    row_group_idx: int,
    *,
    columns: Optional[Sequence[str]] = None,
) -> pa.Table:
    """Read a single Parquet row group, wrapping PyArrow version-mismatch errors cleanly."""
    try:
        return pf.read_row_group(int(row_group_idx), columns=columns)
    except OSError as exc:
        wrapped = _wrap_parquet_read_error(exc, path, pf)
        if wrapped is not exc:
            raise wrapped from exc
        raise


def read_parquet_footer_metadata(parquet_path: Union[str, Path]) -> Dict[str, str]:
    """Read Parquet file & Arrow schema footer metadata without reading any row groups."""
    pf = _open_parquet_file_fast(Path(parquet_path).resolve())
    meta = _decode_kv_metadata(pf.schema_arrow.metadata)
    meta.update(_decode_kv_metadata(pf.metadata.metadata))
    return meta


def inspect_parquet_header(parquet_path: Union[str, Path]) -> Dict[str, Any]:
    """Inspect Parquet footer (row counts, row-group layout, schema metadata) in O(1)."""
    resolved = Path(parquet_path).resolve()
    pf = _open_parquet_file_fast(resolved)
    footer_meta = _decode_kv_metadata(pf.schema_arrow.metadata)
    footer_meta.update(_decode_kv_metadata(pf.metadata.metadata))
    rg_rows = [int(pf.metadata.row_group(i).num_rows) for i in range(pf.metadata.num_row_groups)]
    return {
        "path": str(resolved),
        "num_rows": int(pf.metadata.num_rows),
        "num_row_groups": int(pf.metadata.num_row_groups),
        "row_group_sizes": rg_rows,
        "column_names": list(pf.schema_arrow.names),
        "footer_metadata": footer_meta,
        "schema_id": footer_meta.get("sml.schema_id"),
    }


# ---------------------------------------------------------------------------
# Schema-Driven Auto-Discovery (Views & Projections)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ViewSummary:
    """Discovered Phase-1 Physics Pool view descriptor (from ``views/*.json``)."""

    view_id: str
    view_path: Path
    pool_dir: Path
    schema_version: str
    created_utc: str
    campaigns: List[str]
    ood_packs: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    sealed: bool = False
    n_main_scenarios: int = 0
    n_ood_scenarios: int = 0
    n_total_scenarios: int = 0
    n_rejected: int = 0
    acceptance_rate: float = 1.0
    trajectory_schema_id: Optional[str] = None
    footer_verified: bool = False
    footer_metadata: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ProjectionSummary:
    """Discovered Phase-2 projection descriptor (``{view_id}__{projection_tag}/``)."""

    view_id: str
    projection_tag: str
    dir_name: str
    projection_dir: Path
    schema_id: Optional[str]
    footer_verified: bool
    cadence_s: int
    lookback_lh: int
    forecast_lf: int
    n_modes: int
    n_segments: int
    modal_basis: str
    splits: List[str] = field(default_factory=list)
    n_windows_total: int = 0
    n_windows_by_split: Dict[str, int] = field(default_factory=dict)
    has_qa_report: bool = False
    has_normalization: bool = False
    has_modal_basis: bool = False
    prepare_card: Dict[str, Any] = field(default_factory=dict)
    footer_metadata: Dict[str, str] = field(default_factory=dict)


def _find_sample_trajectory_shard(unit_dir: Path) -> Optional[Path]:
    """Return the first trajectory Parquet shard under *unit_dir* without walking all shards."""
    traj_dir = unit_dir / "trajectories"
    if not traj_dir.is_dir():
        return None
    # Check direct parquet files first (OOD packs), then sorted split subdirectories (campaigns).
    direct = sorted(p for p in traj_dir.glob("*.parquet") if p.is_file())
    if direct:
        return direct[0]
    for sub in sorted(p for p in traj_dir.iterdir() if p.is_dir()):
        for candidate in sorted(sub.glob("*.parquet")):
            if candidate.is_file():
                return candidate
    for candidate in traj_dir.rglob("*.parquet"):
        if candidate.is_file():
            return candidate
    return None


def _find_rejection_ledger(unit_dir: Path) -> Optional[Path]:
    """Locate a campaign/OOD rejection ledger (supports both canonical and spec aliases)."""
    for rel in (
        "rejected/rejection_ledger.parquet",
        "rejected/rejected_ledger.parquet",
        "rejection_ledger.parquet",
        "rejected_ledger.parquet",
    ):
        cand = unit_dir / rel
        if cand.is_file():
            return cand
    return None


def discover_views(
    physics_pool_dir: Union[str, Path] = DEFAULT_PHYSICS_POOL_DIR,
) -> List[ViewSummary]:
    """Auto-discover Physics Pool views from ``views/*.json`` and verify footers."""
    pool_dir = Path(physics_pool_dir)
    views_dir = pool_dir / "views"
    if not views_dir.is_dir():
        return []

    registry: Dict[str, Any] = {}
    reg_path = pool_dir / "pool_registry.json"
    if reg_path.is_file():
        try:
            registry = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            registry = {}

    sealed_cids = {
        str(c.get("campaign_id"))
        for c in (registry.get("campaigns") or [])
        if isinstance(c, dict) and c.get("sealed") is True
    }

    summaries: List[ViewSummary] = []
    for view_path in sorted(views_dir.glob("*.json")):
        errors: List[str] = []
        try:
            doc = json.loads(view_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Failed to parse view JSON {view_path.name}: {exc}")
            continue

        view_id = str(doc.get("view_id") or view_path.stem)
        campaigns = [str(c) for c in (doc.get("campaigns") or [])]
        ood_packs = [str(p) for p in (doc.get("ood_packs") or [])]

        n_main = 0
        n_ood = 0
        n_rej = 0
        any_sealed = bool(doc.get("sealed") is True or (doc.get("metadata") or {}).get("sealed") is True)
        sample_shard: Optional[Path] = None

        for cid in campaigns:
            cdir = pool_dir / "campaigns" / cid
            if not cdir.is_dir():
                errors.append(f"Missing campaign directory: {cdir}")
                continue
            if cid in sealed_cids or _json_marks_sealed(cdir / "dataset_card.json") or _dir_is_sealed_on_disk(cdir):
                any_sealed = True
            mpath = cdir / "manifest.parquet"
            if mpath.is_file():
                try:
                    n_main += int(_open_parquet_file_fast(mpath).metadata.num_rows)
                except Exception as exc:
                    errors.append(f"Unreadable manifest {mpath}: {exc}")
            else:
                errors.append(f"Missing manifest: {mpath}")
            rpath = _find_rejection_ledger(cdir)
            if rpath is not None:
                try:
                    n_rej += int(_open_parquet_file_fast(rpath).metadata.num_rows)
                except Exception:
                    pass
            if sample_shard is None:
                sample_shard = _find_sample_trajectory_shard(cdir)

        for pname in ood_packs:
            odir = pool_dir / "ood_packs" / pname
            if not odir.is_dir():
                errors.append(f"Missing OOD pack directory: {odir}")
                continue
            mpath = odir / "manifest.parquet"
            if mpath.is_file():
                try:
                    n_ood += int(_open_parquet_file_fast(mpath).metadata.num_rows)
                except Exception as exc:
                    errors.append(f"Unreadable OOD manifest {mpath}: {exc}")
            rpath = _find_rejection_ledger(odir)
            if rpath is not None:
                try:
                    n_rej += int(_open_parquet_file_fast(rpath).metadata.num_rows)
                except Exception:
                    pass
            if sample_shard is None:
                sample_shard = _find_sample_trajectory_shard(odir)

        footer_meta: Dict[str, str] = {}
        traj_schema_id: Optional[str] = None
        footer_verified = False
        if sample_shard is not None:
            try:
                footer_meta = read_parquet_footer_metadata(sample_shard)
                traj_schema_id = footer_meta.get("sml.schema_id")
                footer_verified = traj_schema_id == EXPECTED_TRAJECTORY_SCHEMA_ID
                if not footer_verified:
                    errors.append(
                        f"Unexpected trajectory footer sml.schema_id={traj_schema_id!r} "
                        f"(expected {EXPECTED_TRAJECTORY_SCHEMA_ID!r})"
                    )
            except Exception as exc:
                errors.append(f"Failed reading footer of {sample_shard}: {exc}")
        else:
            errors.append("No trajectory Parquet shards found in referenced campaigns/OOD packs.")

        n_total = n_main + n_ood
        n_cand = n_total + n_rej
        acc_rate = float(n_total / n_cand) if n_cand > 0 else 1.0

        summaries.append(
            ViewSummary(
                view_id=view_id,
                view_path=view_path,
                pool_dir=pool_dir,
                schema_version=str(doc.get("schema_version", "")),
                created_utc=str(doc.get("created_utc", "")),
                campaigns=campaigns,
                ood_packs=ood_packs,
                metadata=dict(doc.get("metadata") or {}),
                sealed=any_sealed,
                n_main_scenarios=n_main,
                n_ood_scenarios=n_ood,
                n_total_scenarios=n_total,
                n_rejected=n_rej,
                acceptance_rate=acc_rate,
                trajectory_schema_id=traj_schema_id,
                footer_verified=footer_verified,
                footer_metadata=footer_meta,
                errors=errors,
            )
        )

    return summaries


def discover_projections(
    projections_dir: Union[str, Path] = DEFAULT_PROJECTIONS_DIR,
    *,
    view_id: Optional[str] = None,
) -> List[ProjectionSummary]:
    """Auto-discover compiled Phase-2 projections matching ``{view_id}__{projection_tag}/``."""
    proj_root = Path(projections_dir)
    if not proj_root.is_dir():
        return []

    results: List[ProjectionSummary] = []
    for entry in sorted(proj_root.iterdir()):
        if not entry.is_dir() or "__" not in entry.name:
            continue
        parsed_view_id, parsed_tag = entry.name.split("__", 1)
        if not parsed_view_id or not parsed_tag:
            continue
        if view_id is not None and parsed_view_id != str(view_id):
            continue

        prepare_card: Dict[str, Any] = {}
        card_path = entry / "prepare_card.json"
        if card_path.is_file():
            try:
                prepare_card = json.loads(card_path.read_text(encoding="utf-8"))
            except Exception:
                prepare_card = {}

        shards_dir = entry / "shards"
        splits: List[str] = []
        n_windows_by_split: Dict[str, int] = {}
        sample_shard: Optional[Path] = None
        card_split_counts = (prepare_card.get("counts") or {}).get("n_windows_by_split")
        use_card_counts = isinstance(card_split_counts, dict) and len(card_split_counts) > 0

        if shards_dir.is_dir():
            for split_dir in sorted(shards_dir.iterdir()):
                if not split_dir.is_dir():
                    continue
                shard_files = sorted(split_dir.glob("*.parquet"))
                if not shard_files:
                    continue
                splits.append(split_dir.name)
                if sample_shard is None:
                    sample_shard = shard_files[0]
                if use_card_counts and split_dir.name in card_split_counts:
                    n_windows_by_split[split_dir.name] = int(card_split_counts[split_dir.name])
                else:
                    count = 0
                    for sf in shard_files:
                        try:
                            count += int(_open_parquet_file_fast(sf).metadata.num_rows)
                        except Exception:
                            pass
                    n_windows_by_split[split_dir.name] = count

        footer_meta: Dict[str, str] = {}
        schema_id: Optional[str] = None
        footer_verified = False
        if sample_shard is not None:
            try:
                footer_meta = read_parquet_footer_metadata(sample_shard)
                schema_id = footer_meta.get("sml.schema_id")
                footer_verified = schema_id == EXPECTED_PROJECTION_SCHEMA_ID
            except Exception:
                pass

        cfg = prepare_card.get("config") or {}
        cadence_s = int(footer_meta.get("sml.cadence_s") or cfg.get("cadence_s", 3600))
        lookback_lh = int(footer_meta.get("sml.lookback_lh") or cfg.get("lookback_knots_lh", 13))
        forecast_lf = int(footer_meta.get("sml.forecast_lf") or cfg.get("forecast_knots_lf", 168))
        n_modes = int(footer_meta.get("sml.n_modes") or cfg.get("n_interior_modes", 38))
        n_segments = int(footer_meta.get("sml.n_segments") or cfg.get("n_segments", 39))
        modal_basis = str(footer_meta.get("sml.modal_basis") or cfg.get("modal_basis", "dst_i_orthonormal"))

        n_windows_total = sum(n_windows_by_split.values()) or int(
            (prepare_card.get("counts") or {}).get("n_windows_total", 0)
        )

        results.append(
            ProjectionSummary(
                view_id=str(prepare_card.get("view_id") or parsed_view_id),
                projection_tag=str(prepare_card.get("projection_tag") or parsed_tag),
                dir_name=entry.name,
                projection_dir=entry,
                schema_id=schema_id,
                footer_verified=footer_verified,
                cadence_s=cadence_s,
                lookback_lh=lookback_lh,
                forecast_lf=forecast_lf,
                n_modes=n_modes,
                n_segments=n_segments,
                modal_basis=modal_basis,
                splits=splits,
                n_windows_total=n_windows_total,
                n_windows_by_split=n_windows_by_split,
                has_qa_report=(entry / "qa_report.json").is_file(),
                has_normalization=(entry / "normalization.json").is_file(),
                has_modal_basis=(entry / "modal_basis.npz").is_file(),
                prepare_card=prepare_card,
                footer_metadata=footer_meta,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Phase-1 View Manifest & Rejection Ledger Loaders
# ---------------------------------------------------------------------------


def _read_manifest_parquet_fast(
    mpath: Path,
    unit_dir: Path,
    *,
    include_scenario_meta_json: bool = False,
) -> pd.DataFrame:
    """Read a campaign or OOD manifest Parquet efficiently with O(U) unique-path resolution.

    Skips the heavy ``scenario_meta_json`` blob column by default (~70% of manifest RAM
    at 8k scale) and resolves ``abs_file_path`` once per unique shard relative path
    instead of invoking ``Path.resolve()`` once per scenario row.
    """
    pf = pq.ParquetFile(mpath, memory_map=False)
    avail = list(pf.schema_arrow.names)
    cols = avail if include_scenario_meta_json else [c for c in avail if c != "scenario_meta_json"]
    tbl = _read_parquet_table(pf, mpath, columns=cols, use_threads=False)
    df = tbl.to_pandas()
    del tbl, pf

    unit_resolved = unit_dir.resolve()
    rel_col = "file_relpath" if "file_relpath" in df.columns else "shard_relpath"
    if rel_col in df.columns and len(df) > 0:
        uniq_rels = pd.unique(df[rel_col].astype(str))
        rel_map = {str(r): str((unit_resolved / str(r)).resolve(strict=False)) for r in uniq_rels}
        df["abs_file_path"] = df[rel_col].astype(str).map(rel_map)
    else:
        df["abs_file_path"] = ""
    df["unit_dir"] = str(unit_resolved)
    if "shard_relpath" not in df.columns and "file_relpath" in df.columns:
        df["shard_relpath"] = df["file_relpath"]
    return df


def _load_view_manifests_uncached(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    *,
    include_scenario_meta_json: bool = False,
) -> Dict[str, Any]:
    pool_dir = Path(physics_pool_dir)
    view_path = pool_dir / "views" / f"{view_id}.json"
    if not view_path.is_file():
        raise FileNotFoundError(f"Physics Pool view not found: {view_path}")

    view_doc = json.loads(view_path.read_text(encoding="utf-8"))
    campaigns = [str(c) for c in (view_doc.get("campaigns") or [])]
    ood_packs = [str(p) for p in (view_doc.get("ood_packs") or [])]

    main_dfs: List[pd.DataFrame] = []
    main_rej_dfs: List[pd.DataFrame] = []
    dataset_cards: Dict[str, Dict[str, Any]] = {}

    for cid in campaigns:
        cdir = pool_dir / "campaigns" / cid
        mpath = cdir / "manifest.parquet"
        if not mpath.is_file():
            raise FileNotFoundError(f"Campaign manifest missing: {mpath}")
        main_dfs.append(
            _read_manifest_parquet_fast(
                mpath, cdir, include_scenario_meta_json=include_scenario_meta_json
            )
        )

        rpath = _find_rejection_ledger(cdir)
        if rpath is not None:
            pf_rej = pq.ParquetFile(rpath, memory_map=False)
            main_rej_dfs.append(_read_parquet_table(pf_rej, rpath, use_threads=False).to_pandas())

        card_path = cdir / "dataset_card.json"
        if card_path.is_file():
            try:
                dataset_cards[cid] = json.loads(card_path.read_text(encoding="utf-8"))
            except Exception:
                dataset_cards[cid] = {}

    manifest_df = (
        main_dfs[0]
        if len(main_dfs) == 1
        else (pd.concat(main_dfs, ignore_index=True) if main_dfs else pd.DataFrame())
    )
    rejection_df = (
        main_rej_dfs[0]
        if len(main_rej_dfs) == 1
        else (pd.concat(main_rej_dfs, ignore_index=True) if main_rej_dfs else pd.DataFrame())
    )
    del main_dfs, main_rej_dfs

    ood_manifests: Dict[str, pd.DataFrame] = {}
    ood_rejection_dfs: Dict[str, pd.DataFrame] = {}

    for pname in ood_packs:
        odir = pool_dir / "ood_packs" / pname
        mpath = odir / "manifest.parquet"
        if not mpath.is_file():
            raise FileNotFoundError(f"OOD pack manifest missing: {mpath}")
        ood_manifests[pname] = _read_manifest_parquet_fast(
            mpath, odir, include_scenario_meta_json=include_scenario_meta_json
        )

        rpath = _find_rejection_ledger(odir)
        if rpath is not None:
            pf_rej = pq.ParquetFile(rpath, memory_map=False)
            ood_rejection_dfs[pname] = _read_parquet_table(pf_rej, rpath, use_threads=False).to_pandas()

    all_parts = [df for df in [manifest_df, *ood_manifests.values()] if len(df) > 0]
    all_manifest_df = (
        all_parts[0]
        if len(all_parts) == 1
        else (pd.concat(all_parts, ignore_index=True) if all_parts else manifest_df.copy())
    )

    rej_parts = [df for df in [rejection_df, *ood_rejection_dfs.values()] if len(df) > 0]
    all_rejection_df = (
        rej_parts[0]
        if len(rej_parts) == 1
        else (pd.concat(rej_parts, ignore_index=True) if rej_parts else rejection_df.copy())
    )

    pa.default_memory_pool().release_unused()

    reg_path = pool_dir / "pool_registry.json"
    pool_registry: Dict[str, Any] = {}
    if reg_path.is_file():
        try:
            pool_registry = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            pool_registry = {}

    return {
        "view_id": str(view_id),
        "view_path": str(view_path.resolve()),
        "pool_dir": str(pool_dir.resolve()),
        "view_doc": view_doc,
        "campaigns": campaigns,
        "ood_packs": ood_packs,
        "manifest_df": manifest_df,
        "ood_manifests": ood_manifests,
        "all_manifest_df": all_manifest_df,
        "rejection_df": rejection_df,
        "ood_rejection_dfs": ood_rejection_dfs,
        "all_rejection_df": all_rejection_df,
        "dataset_cards": dataset_cards,
        "pool_registry": pool_registry,
    }


def _manifest_cache_signature(
    physics_pool_dir: Path,
    view_id: str,
    *,
    include_scenario_meta_json: bool = False,
) -> Tuple[Any, ...]:
    view_path = physics_pool_dir / "views" / f"{view_id}.json"
    mtimes: List[Tuple[str, int]] = [(str(view_path.resolve()), path_mtime_ns(view_path))]
    if view_path.is_file():
        try:
            doc = json.loads(view_path.read_text(encoding="utf-8"))
            for cid in doc.get("campaigns") or []:
                mpath = physics_pool_dir / "campaigns" / str(cid) / "manifest.parquet"
                mtimes.append((str(mpath.resolve()), path_mtime_ns(mpath)))
            for pname in doc.get("ood_packs") or []:
                mpath = physics_pool_dir / "ood_packs" / str(pname) / "manifest.parquet"
                mtimes.append((str(mpath.resolve()), path_mtime_ns(mpath)))
        except Exception:
            pass
    return (
        str(physics_pool_dir.resolve()),
        str(view_id),
        bool(include_scenario_meta_json),
        tuple(mtimes),
    )


def _st_load_view_manifests_impl(
    pool_dir_str: str,
    view_id: str,
    mtime_sig: Tuple[Any, ...],
    include_scenario_meta_json: bool = False,
) -> Dict[str, Any]:
    del mtime_sig
    return _load_view_manifests_uncached(
        pool_dir_str,
        view_id,
        include_scenario_meta_json=include_scenario_meta_json,
    )


def load_view_manifests(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    *,
    use_cache: bool = True,
    include_scenario_meta_json: bool = False,
) -> Dict[str, Any]:
    """Load campaign & OOD manifests, rejection ledgers, and cards for *view_id*.

    Bounded to ``max_entries=8`` and keyed on ``(path, st_mtime_ns)``.
    Skips ``scenario_meta_json`` by default so 8k-scale pools load in < 0.25 s
    and stay well below the 250 MiB RSS ceiling.
    """
    pool_dir = Path(physics_pool_dir)
    if not use_cache:
        return _load_view_manifests_uncached(
            pool_dir, view_id, include_scenario_meta_json=include_scenario_meta_json
        )

    sig = _manifest_cache_signature(
        pool_dir, view_id, include_scenario_meta_json=include_scenario_meta_json
    )
    if _streamlit_cache_active():
        fn = _get_st_cached(
            "load_view_manifests", CACHE_MAX_MANIFESTS, _st_load_view_manifests_impl
        )
        return fn(str(pool_dir.resolve()), str(view_id), sig, bool(include_scenario_meta_json))
    return _MANIFEST_LRU.get_or_load(
        sig,
        lambda: _load_view_manifests_uncached(
            pool_dir, view_id, include_scenario_meta_json=include_scenario_meta_json
        ),
    )


# ---------------------------------------------------------------------------
# O(1) Lazy Single-Scenario Trajectory Seeker (SPEC-EDA-V1.0 §2.1 & E-01)
# ---------------------------------------------------------------------------


def _arrow_trajectory_to_numpy_dict(table: pa.Table) -> Dict[str, Any]:
    """Unpack a single-scenario ``sml-pool-traj-v4`` Arrow Table into owned compact NumPy arrays.

    Materializing owned copies detaches cached trajectories from PyArrow's
    memory pool so ``pa.default_memory_pool().release_unused()`` can immediately
    reclaim decompression buffers and keep RSS well below ``250 MiB``.
    """
    n_rows = table.num_rows
    out: Dict[str, Any] = {}
    for field in table.schema:
        name = field.name
        col = table.column(name)
        arr = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
        if pa.types.is_fixed_size_list(field.type):
            width = int(field.type.list_size)
            if n_rows == 0:
                out[name] = np.empty((0, width), dtype=np.float64)
            else:
                vals = arr.values.to_numpy(zero_copy_only=True)
                out[name] = np.array(vals, copy=True).reshape(n_rows, width)
        elif pa.types.is_dictionary(field.type):
            if n_rows == 0:
                out[name] = []
            else:
                idx_np = arr.indices.to_numpy(zero_copy_only=True)
                first_idx = int(idx_np[0])
                if bool(np.all(idx_np == first_idx)):
                    out[name] = [arr.dictionary[first_idx].as_py()] * n_rows
                else:
                    out[name] = col.to_pylist()
        elif pa.types.is_boolean(field.type):
            out[name] = np.array(arr.to_numpy(zero_copy_only=False), dtype=bool, copy=True)
        else:
            out[name] = np.array(arr.to_numpy(zero_copy_only=True), copy=True)
    return out


def _read_scenario_trajectory_uncached(
    shard_path: Union[str, Path],
    row_group_idx: int,
    *,
    columns: Optional[Sequence[str]] = None,
    expected_rows: Optional[int] = EXPECTED_TRAJECTORY_KNOTS,
    expected_scenario_id: Optional[str] = None,
    verify_footer: bool = True,
    as_arrow: bool = False,
) -> Union[Dict[str, Any], pa.Table]:
    path = Path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory shard not found: {path}")

    # Strictly O(1) row-group seek: NEVER calls pq.read_table() on trajectory shards.
    pf = _open_parquet_file_fast(path)

    if verify_footer:
        raw_meta = pf.metadata.metadata or {}
        raw_sid = raw_meta.get(b"sml.schema_id")
        if raw_sid is None:
            raw_sid = (pf.schema_arrow.metadata or {}).get(b"sml.schema_id")
        schema_id = raw_sid.decode("utf-8", errors="replace") if isinstance(raw_sid, bytes) else (
            str(raw_sid) if raw_sid is not None else None
        )
        if schema_id != EXPECTED_TRAJECTORY_SCHEMA_ID:
            raise ValueError(
                f"Invalid trajectory shard footer sml.schema_id={schema_id!r} in {path} "
                f"(expected {EXPECTED_TRAJECTORY_SCHEMA_ID!r})."
            )

    rg_idx = int(row_group_idx)
    n_rgs = int(pf.metadata.num_row_groups)
    if rg_idx < 0 or rg_idx >= n_rgs:
        raise IndexError(
            f"row_group_idx={rg_idx} out of range [0, {n_rgs}) for shard {path}"
        )

    cols = list(columns) if columns is not None else None
    table = _read_parquet_row_group(pf, path, rg_idx, columns=cols)

    if expected_rows is not None and table.num_rows != int(expected_rows):
        raise ValueError(
            f"Expected {expected_rows} trajectory rows in row group {rg_idx} of {path}, "
            f"got {table.num_rows}."
        )

    if expected_scenario_id is not None and "scenario_id" in table.column_names and table.num_rows > 0:
        actual_sid = str(table.column("scenario_id")[0].as_py())
        if actual_sid != str(expected_scenario_id):
            raise ValueError(
                f"Row group {rg_idx} of {path} contains scenario_id={actual_sid!r}, "
                f"expected {expected_scenario_id!r}."
            )

    if as_arrow:
        return table
    result = _arrow_trajectory_to_numpy_dict(table)
    del table
    del pf
    return result


def _st_read_scenario_trajectory_impl(
    shard_path_str: str,
    mtime_ns: int,
    row_group_idx: int,
    columns_key: Optional[Tuple[str, ...]],
    expected_rows: Optional[int],
    expected_scenario_id: Optional[str],
    verify_footer: bool,
) -> Dict[str, Any]:
    del mtime_ns
    res = _read_scenario_trajectory_uncached(
        shard_path_str,
        row_group_idx,
        columns=columns_key,
        expected_rows=expected_rows,
        expected_scenario_id=expected_scenario_id,
        verify_footer=verify_footer,
        as_arrow=False,
    )
    assert isinstance(res, dict)
    return res


def read_scenario_trajectory(
    shard_path: Union[str, Path],
    row_group_idx: int,
    *,
    columns: Optional[Sequence[str]] = None,
    expected_rows: Optional[int] = EXPECTED_TRAJECTORY_KNOTS,
    expected_scenario_id: Optional[str] = None,
    verify_footer: bool = True,
    as_arrow: bool = False,
    use_cache: bool = True,
) -> Union[Dict[str, Any], pa.Table]:
    """Read a single 961-knot scenario trajectory via O(1) Parquet row-group seek.

    Uses ``pq.ParquetFile(shard_path).read_row_group(row_group_idx)`` exclusively,
    guaranteeing sibling shards remain unopened and memory usage stays ~600 KiB.
    Bounded to ``max_entries=32`` and keyed on ``(shard_path, st_mtime_ns, row_group_idx)``.
    """
    resolved = Path(shard_path).resolve()
    if as_arrow or not use_cache:
        return _read_scenario_trajectory_uncached(
            resolved,
            row_group_idx,
            columns=columns,
            expected_rows=expected_rows,
            expected_scenario_id=expected_scenario_id,
            verify_footer=verify_footer,
            as_arrow=as_arrow,
        )

    mtime_ns = path_mtime_ns(resolved)
    cols_key = tuple(columns) if columns is not None else None
    if _streamlit_cache_active():
        fn = _get_st_cached(
            "read_scenario_trajectory",
            CACHE_MAX_TRAJECTORIES,
            _st_read_scenario_trajectory_impl,
        )
        return fn(
            str(resolved),
            mtime_ns,
            int(row_group_idx),
            cols_key,
            expected_rows,
            expected_scenario_id,
            bool(verify_footer),
        )

    cache_key = (
        str(resolved),
        mtime_ns,
        int(row_group_idx),
        cols_key,
        expected_rows,
        expected_scenario_id,
        bool(verify_footer),
    )
    return _TRAJECTORY_LRU.get_or_load(
        cache_key,
        lambda: _read_scenario_trajectory_uncached(
            resolved,
            row_group_idx,
            columns=cols_key,
            expected_rows=expected_rows,
            expected_scenario_id=expected_scenario_id,
            verify_footer=verify_footer,
            as_arrow=False,
        ),
    )


def load_scenario_trajectory_by_id(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    scenario_id: str,
    *,
    manifest_df: Optional[pd.DataFrame] = None,
    columns: Optional[Sequence[str]] = None,
    expected_rows: Optional[int] = EXPECTED_TRAJECTORY_KNOTS,
    use_cache: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve *scenario_id* from the view manifest and read its trajectory via O(1) seek.

    Returns ``(manifest_row_dict, trajectory_dict)``.
    """
    if manifest_df is None:
        bundle = load_view_manifests(physics_pool_dir, view_id, use_cache=use_cache)
        df = bundle["all_manifest_df"]
    else:
        df = manifest_df

    matches = df[df["scenario_id"] == str(scenario_id)]
    if matches.empty:
        raise KeyError(f"Scenario {scenario_id!r} not found in view {view_id!r}.")

    row = matches.iloc[0].to_dict()
    if "abs_file_path" in row and row["abs_file_path"]:
        shard_path = Path(str(row["abs_file_path"]))
    else:
        rel = str(row.get("file_relpath") or row.get("shard_relpath") or "")
        unit_dir = row.get("unit_dir")
        if unit_dir:
            shard_path = Path(str(unit_dir)) / rel
        elif bool(row.get("is_ood", False)):
            pack = str(row.get("ood_pack_name") or row.get("split"))
            shard_path = Path(physics_pool_dir) / "ood_packs" / pack / rel
        else:
            cid = str(row["campaign_id"])
            shard_path = Path(physics_pool_dir) / "campaigns" / cid / rel

    rg_idx = int(row["row_group_idx"])
    traj = read_scenario_trajectory(
        shard_path,
        rg_idx,
        columns=columns,
        expected_rows=expected_rows,
        expected_scenario_id=str(scenario_id),
        use_cache=use_cache,
    )
    assert isinstance(traj, dict)
    return row, traj


# ---------------------------------------------------------------------------
# Phase-2 Lazy Window Catalog & Per-Scenario Window Reader
# ---------------------------------------------------------------------------


def _load_projection_artifacts_uncached(projection_dir: Union[str, Path]) -> Dict[str, Any]:
    pdir = Path(projection_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Projection directory not found: {pdir}")

    def _read_json_optional(p: Path) -> Optional[Dict[str, Any]]:
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    prepare_card = _read_json_optional(pdir / "prepare_card.json") or {}
    normalization = _read_json_optional(pdir / "normalization.json")
    qa_report = _read_json_optional(pdir / "qa_report.json")

    modal_basis: Optional[Dict[str, Any]] = None
    mb_path = pdir / "modal_basis.npz"
    if mb_path.is_file():
        with np.load(mb_path, allow_pickle=False) as npz:
            modal_basis = {
                k: (npz[k].item() if npz[k].ndim == 0 else np.array(npz[k], copy=True))
                for k in npz.files
            }

    return {
        "projection_dir": str(pdir.resolve()),
        "prepare_card": prepare_card,
        "normalization": normalization,
        "qa_report": qa_report,
        "modal_basis": modal_basis,
    }


def _projection_artifacts_mtime_sig(pdir: Path) -> Tuple[Tuple[str, int], ...]:
    names = ("prepare_card.json", "normalization.json", "qa_report.json", "modal_basis.npz")
    return tuple((name, path_mtime_ns(pdir / name)) for name in names)


def _st_load_projection_artifacts_impl(
    pdir_str: str,
    mtime_sig: Tuple[Tuple[str, int], ...],
) -> Dict[str, Any]:
    del mtime_sig
    return _load_projection_artifacts_uncached(pdir_str)


def load_projection_artifacts(
    projection_dir: Union[str, Path],
    *,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Load ``prepare_card.json``, ``normalization.json``, ``qa_report.json``, and ``modal_basis.npz``."""
    pdir = Path(projection_dir).resolve()
    if not use_cache:
        return _load_projection_artifacts_uncached(pdir)
    sig = _projection_artifacts_mtime_sig(pdir)
    if _streamlit_cache_active():
        fn = _get_st_cached(
            "load_projection_artifacts",
            CACHE_MAX_MANIFESTS,
            _st_load_projection_artifacts_impl,
        )
        return fn(str(pdir), sig)
    return _ARTIFACTS_LRU.get_or_load(
        (str(pdir), sig),
        lambda: _load_projection_artifacts_uncached(pdir),
    )


def _build_window_catalog_uncached(
    projection_dir: Union[str, Path],
    splits: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Scan ONLY the 8 scalar metadata columns across Phase-2 shards (skips tensor lists)."""
    pdir = Path(projection_dir).resolve()
    shards_root = pdir / "shards"
    if not shards_root.is_dir():
        return pd.DataFrame(
            columns=[
                "split",
                "shard_relpath",
                "abs_shard_path",
                "row_group_idx",
                "row_in_group",
                *PHASE2_CATALOG_COLUMNS,
            ]
        )

    split_filter = {str(s) for s in splits} if splits is not None else None
    frames: List[pd.DataFrame] = []

    for split_dir in sorted(shards_root.iterdir()):
        if not split_dir.is_dir():
            continue
        split_name = split_dir.name
        if split_filter is not None and split_name not in split_filter:
            continue
        for shard_path in sorted(split_dir.glob("*.parquet")):
            pf = pq.ParquetFile(shard_path)
            avail_cols = [c for c in PHASE2_CATALOG_COLUMNS if c in pf.schema_arrow.names]
            rel_str = shard_path.relative_to(pdir).as_posix()
            abs_str = str(shard_path.resolve())
            for rg_idx in range(pf.metadata.num_row_groups):
                tbl = _read_parquet_row_group(pf, shard_path, rg_idx, columns=avail_cols)
                if tbl.num_rows == 0:
                    continue
                df_rg = tbl.to_pandas()
                df_rg.insert(0, "row_in_group", np.arange(tbl.num_rows, dtype=np.int32))
                df_rg.insert(0, "row_group_idx", np.int32(rg_idx))
                df_rg.insert(0, "abs_shard_path", abs_str)
                df_rg.insert(0, "shard_relpath", rel_str)
                df_rg.insert(0, "split", split_name)
                frames.append(df_rg)

    if not frames:
        return pd.DataFrame(
            columns=[
                "split",
                "shard_relpath",
                "abs_shard_path",
                "row_group_idx",
                "row_in_group",
                *PHASE2_CATALOG_COLUMNS,
            ]
        )
    return pd.concat(frames, ignore_index=True)


def _window_catalog_mtime_sig(
    pdir: Path,
    splits_key: Optional[Tuple[str, ...]],
) -> Tuple[Any, ...]:
    shards_root = pdir / "shards"
    entries: List[Tuple[str, int]] = []
    if shards_root.is_dir():
        split_set = set(splits_key) if splits_key is not None else None
        for split_dir in sorted(shards_root.iterdir()):
            if not split_dir.is_dir():
                continue
            if split_set is not None and split_dir.name not in split_set:
                continue
            for sf in sorted(split_dir.glob("*.parquet")):
                entries.append((sf.relative_to(pdir).as_posix(), path_mtime_ns(sf)))
    return (str(pdir), splits_key, tuple(entries))


def _st_load_window_catalog_impl(
    pdir_str: str,
    splits_key: Optional[Tuple[str, ...]],
    mtime_sig: Tuple[Any, ...],
) -> pd.DataFrame:
    del mtime_sig
    return _build_window_catalog_uncached(pdir_str, splits=splits_key)


def load_window_catalog(
    projection_dir: Union[str, Path],
    *,
    splits: Optional[Sequence[str]] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return lightweight per-window metadata index without loading tensor columns into RAM."""
    pdir = Path(projection_dir).resolve()
    splits_key = tuple(sorted(str(s) for s in splits)) if splits is not None else None
    if not use_cache:
        return _build_window_catalog_uncached(pdir, splits=splits_key)

    sig = _window_catalog_mtime_sig(pdir, splits_key)
    if _streamlit_cache_active():
        fn = _get_st_cached(
            "load_window_catalog",
            CACHE_MAX_MANIFESTS,
            _st_load_window_catalog_impl,
        )
        return fn(str(pdir), splits_key, sig)
    return _CATALOG_LRU.get_or_load(
        sig, lambda: _build_window_catalog_uncached(pdir, splits=splits_key)
    )


def _unpack_phase2_window_rows(
    table: pa.Table,
    footer_meta: Mapping[str, str],
    split_name: str,
) -> List[Dict[str, Any]]:
    """Unpack sliced Phase-2 Arrow rows into structured NumPy window dictionaries."""
    n_rows = table.num_rows
    if n_rows == 0:
        return []

    L_H = int(footer_meta.get("sml.lookback_lh", 13))
    L_F = int(footer_meta.get("sml.forecast_lf", 168))
    cadence_s = int(footer_meta.get("sml.cadence_s", 3600))
    col_names = set(table.column_names)

    def _fsl_to_numpy(col_name: str, shape_tail: Tuple[int, ...]) -> np.ndarray:
        col = table.column(col_name).combine_chunks()
        vals = col.values.to_numpy(zero_copy_only=False)
        return np.array(vals, dtype=np.float32, copy=True).reshape((n_rows, *shape_tail))

    arrays: Dict[str, np.ndarray] = {}
    if "X_hist" in col_names:
        arrays["X_hist"] = _fsl_to_numpy("X_hist", (L_H, 6))
    if "P_0_ends" in col_names:
        arrays["P_0_ends"] = _fsl_to_numpy("P_0_ends", (2,))
    if "U_fut" in col_names:
        arrays["U_fut"] = _fsl_to_numpy("U_fut", (L_F, 4))
    if "P_ends_fut" in col_names:
        arrays["P_ends_fut"] = _fsl_to_numpy("P_ends_fut", (L_F, 2))
    if "mode_dP_bar" in col_names:
        arrays["mode_dP_bar"] = _fsl_to_numpy("mode_dP_bar", (L_F,))
    if "linepack_kg" in col_names:
        arrays["linepack_kg"] = _fsl_to_numpy("linepack_kg", (L_F,))

    mode_cols = sorted(c for c in col_names if c.startswith("mode_psi_"))
    if mode_cols:
        # Stack to shape (n_rows, L_F, n_modes)
        mode_stack = np.stack(
            [_fsl_to_numpy(c, (L_F,)) for c in mode_cols],
            axis=-1,
        )
        arrays["mode_psi"] = mode_stack

    df_cols = sorted(c for c in col_names if c.startswith("delta_F_seg_"))
    if df_cols:
        # Stack to shape (n_rows, L_F, n_segments)
        df_stack = np.stack(
            [_fsl_to_numpy(c, (L_F,)) for c in df_cols],
            axis=-1,
        )
        arrays["delta_F_seg"] = df_stack

    scalar_cols = {}
    for col_name in ("m0_eos", *PHASE2_CATALOG_COLUMNS):
        if col_name in col_names:
            scalar_cols[col_name] = table.column(col_name).to_pylist()

    windows: List[Dict[str, Any]] = []
    for idx in range(n_rows):
        rec: Dict[str, Any] = {
            "split": split_name,
            "cadence_s": cadence_s,
            "lookback_lh": L_H,
            "forecast_lf": L_F,
            "mode_psi_names": mode_cols,
            "delta_F_seg_names": df_cols,
        }
        for k, vals in scalar_cols.items():
            rec[k] = vals[idx]
        for k, mat in arrays.items():
            rec[k] = mat[idx]
        windows.append(rec)

    return windows


def _read_scenario_windows_uncached(
    projection_dir: Union[str, Path],
    scenario_id: str,
    *,
    split: Optional[str] = None,
    t0_s: Optional[int] = None,
    catalog_df: Optional[pd.DataFrame] = None,
    columns: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Lazily read Phase-2 windows for one scenario via row-group seek + row slicing."""
    pdir = Path(projection_dir).resolve()
    cat = catalog_df if catalog_df is not None else load_window_catalog(
        pdir, splits=[split] if split else None
    )

    if cat.empty:
        return []

    mask = cat["scenario_id"] == str(scenario_id)
    if split is not None:
        mask = mask & (cat["split"] == str(split))
    if t0_s is not None:
        mask = mask & (cat["t0_s"] == int(t0_s))

    sub = cat[mask]
    if sub.empty:
        return []

    cols = list(columns) if columns is not None else None
    windows: List[Dict[str, Any]] = []

    for (abs_shard, rg_idx, split_name), grp in sub.groupby(
        ["abs_shard_path", "row_group_idx", "split"], sort=False
    ):
        pf = pq.ParquetFile(str(abs_shard))
        footer_meta = _decode_kv_metadata(pf.schema_arrow.metadata)
        footer_meta.update(_decode_kv_metadata(pf.metadata.metadata))
        schema_id = footer_meta.get("sml.schema_id")
        if schema_id != EXPECTED_PROJECTION_SCHEMA_ID:
            raise ValueError(
                f"Invalid Phase-2 shard footer sml.schema_id={schema_id!r} in {abs_shard} "
                f"(expected {EXPECTED_PROJECTION_SCHEMA_ID!r})."
            )

        rg_table = _read_parquet_row_group(pf, abs_shard, int(rg_idx), columns=cols)
        local_indices = grp["row_in_group"].to_numpy(dtype=np.int32)
        sliced = rg_table.take(pa.array(local_indices, type=pa.int32()))
        windows.extend(_unpack_phase2_window_rows(sliced, footer_meta, str(split_name)))
        del sliced
        del rg_table
        del pf

    pa.default_memory_pool().release_unused()
    windows.sort(key=lambda w: int(w.get("t0_s", 0)))
    return windows


def _st_read_scenario_windows_impl(
    pdir_str: str,
    scenario_id: str,
    split: Optional[str],
    t0_s: Optional[int],
    columns_key: Optional[Tuple[str, ...]],
    mtime_sig: Tuple[Any, ...],
) -> List[Dict[str, Any]]:
    del mtime_sig
    return _read_scenario_windows_uncached(
        pdir_str,
        scenario_id,
        split=split,
        t0_s=t0_s,
        columns=columns_key,
    )


def read_scenario_windows(
    projection_dir: Union[str, Path],
    scenario_id: str,
    *,
    split: Optional[str] = None,
    t0_s: Optional[int] = None,
    catalog_df: Optional[pd.DataFrame] = None,
    columns: Optional[Sequence[str]] = None,
    use_cache: bool = True,
) -> List[Dict[str, Any]]:
    """Read Phase-2 windows for *scenario_id* lazily without loading full shards.

    Bounded to ``max_entries=16`` and keyed on shard ``(path, st_mtime_ns)``.
    """
    pdir = Path(projection_dir).resolve()
    cols_key = tuple(columns) if columns is not None else None
    if not use_cache:
        return _read_scenario_windows_uncached(
            pdir,
            scenario_id,
            split=split,
            t0_s=t0_s,
            catalog_df=catalog_df,
            columns=cols_key,
        )

    splits_key = (str(split),) if split is not None else None
    mtime_sig = _window_catalog_mtime_sig(pdir, splits_key)
    if _streamlit_cache_active():
        fn = _get_st_cached(
            "read_scenario_windows",
            CACHE_MAX_WINDOW_SLICES,
            _st_read_scenario_windows_impl,
        )
        return fn(
            str(pdir),
            str(scenario_id),
            str(split) if split is not None else None,
            int(t0_s) if t0_s is not None else None,
            cols_key,
            mtime_sig,
        )

    cache_key = (
        str(pdir),
        str(scenario_id),
        str(split) if split is not None else None,
        int(t0_s) if t0_s is not None else None,
        cols_key,
        mtime_sig,
    )
    return _WINDOW_LRU.get_or_load(
        cache_key,
        lambda: _read_scenario_windows_uncached(
            pdir,
            scenario_id,
            split=split,
            t0_s=t0_s,
            catalog_df=catalog_df,
            columns=cols_key,
        ),
    )


def clear_all_caches() -> None:
    """Clear both in-process bounded LRU caches and Streamlit ``@st.cache_data``."""
    for cache in (
        _MANIFEST_LRU,
        _TRAJECTORY_LRU,
        _WINDOW_LRU,
        _CATALOG_LRU,
        _ARTIFACTS_LRU,
        _FOOTER_META_LRU,
    ):
        cache.clear()
    pa.default_memory_pool().release_unused()
    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            st.cache_data.clear()
        except Exception:
            pass


def get_cache_stats() -> Dict[str, Dict[str, int]]:
    """Return occupancy and hit/miss statistics for the internal bounded LRU caches."""
    return {
        "manifests": _MANIFEST_LRU.stats(),
        "trajectories": _TRAJECTORY_LRU.stats(),
        "window_slices": _WINDOW_LRU.stats(),
        "window_catalogs": _CATALOG_LRU.stats(),
        "projection_artifacts": _ARTIFACTS_LRU.stats(),
    }


# ---------------------------------------------------------------------------
# Live SHA-256 Cryptographic Lineage Verifier (SPEC-EDA-V1.0 §3.4.2)
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 computation: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_live_git_status(repo_root: Path) -> Dict[str, Any]:
    def _git(args: List[str]) -> Tuple[int, str, str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                shell=False,
                check=False,
            )
            return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
        except FileNotFoundError as exc:
            return 127, "", str(exc)

    rc_sha, sha_out, _ = _git(["rev-parse", "HEAD"])
    rc_branch, branch_out, _ = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    rc_status, status_out, _ = _git(["status", "--porcelain"])

    porcelain = [ln for ln in status_out.splitlines() if ln.strip()] if rc_status == 0 else []
    return {
        "git_sha": sha_out if rc_sha == 0 and sha_out else "unknown",
        "git_branch": branch_out if rc_branch == 0 and branch_out else "unknown",
        "git_dirty": (len(porcelain) > 0) if rc_status == 0 else True,
        "dirty_file_count": len(porcelain) if rc_status == 0 else -1,
    }


def verify_lineage_live(
    physics_pool_dir: Union[str, Path] = DEFAULT_PHYSICS_POOL_DIR,
    view_id: Optional[str] = None,
    *,
    projection_dir: Optional[Union[str, Path]] = None,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Dict[str, Any]:
    """Recompute SHA-256 digests live for ``assets_lock/*``, ``simulation_config.json``, and cards."""
    pool_dir = Path(physics_pool_dir)
    root = Path(repo_root)
    lock_dir = pool_dir / "assets_lock"
    errors: List[str] = []

    reg_path = pool_dir / "pool_registry.json"
    registry: Dict[str, Any] = {}
    if reg_path.is_file():
        try:
            registry = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Failed parsing pool_registry.json: {exc}")

    view_doc: Dict[str, Any] = {}
    view_path: Optional[Path] = None
    if view_id:
        view_path = pool_dir / "views" / f"{view_id}.json"
        if view_path.is_file():
            try:
                view_doc = json.loads(view_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Failed parsing view '{view_id}': {exc}")
        else:
            errors.append(f"View file missing: {view_path}")

    # Collect expected asset digests from campaign dataset_card.json (preferred) or pool_registry.json
    expected_assets: Dict[str, Dict[str, Any]] = dict(registry.get("assets_lock") or {})
    campaign_cards: Dict[str, Dict[str, Any]] = {}
    recorded_git: Dict[str, Dict[str, Any]] = {}

    for cid in view_doc.get("campaigns") or []:
        card_path = pool_dir / "campaigns" / str(cid) / "dataset_card.json"
        if card_path.is_file():
            try:
                card = json.loads(card_path.read_text(encoding="utf-8"))
                campaign_cards[str(cid)] = card
                if isinstance(card.get("assets_lock"), dict):
                    expected_assets.update(card["assets_lock"])
                if isinstance(card.get("git"), dict):
                    recorded_git[str(cid)] = {
                        "git_sha": card["git"].get("git_sha", "unknown"),
                        "git_branch": card["git"].get("git_branch", "unknown"),
                        "git_dirty": bool(card["git"].get("git_dirty", True)),
                    }
            except Exception as exc:
                errors.append(f"Failed parsing dataset_card.json for '{cid}': {exc}")

    # 1. Verify all 4 assets_lock/* files
    asset_results: List[Dict[str, Any]] = []
    n_verified = 0
    for asset_key, (default_relpath, prefix) in CANONICAL_LOCKED_ASSETS.items():
        entry = expected_assets.get(asset_key) if isinstance(expected_assets.get(asset_key), dict) else None
        if entry is None and asset_key == "engine_vv_report":
            # Backward-compatible lookup for pre-v4.1 historical dataset cards
            for k_alt, v_alt in expected_assets.items():
                if k_alt.startswith("engine_") and k_alt.endswith("_vv_report") and isinstance(v_alt, dict):
                    entry = v_alt
                    break
        expected_sha = str(entry.get("sha256", "")).lower().strip() if entry else ""

        if entry and entry.get("locked_relpath"):
            target_path = pool_dir / str(entry["locked_relpath"])
        elif entry and entry.get("locked_filename"):
            target_path = lock_dir / str(entry["locked_filename"])
        else:
            matches = sorted(lock_dir.glob(f"{prefix}_*")) if lock_dir.is_dir() else []
            if not matches and asset_key == "engine_vv_report" and lock_dir.is_dir():
                matches = sorted(lock_dir.glob("engine_*_vv_report_*.json"))
            target_path = matches[-1] if matches else (lock_dir / f"{prefix}_MISSING")

        if not target_path.is_file():
            status = "MISSING"
            actual_sha = ""
            size_bytes = 0
            detail = f"Locked file missing: {target_path}"
            errors.append(detail)
        else:
            actual_sha = compute_file_sha256(target_path)
            size_bytes = int(target_path.stat().st_size)
            sha8 = actual_sha[:8]
            suffix_ok = target_path.stem.endswith(f"_{sha8}")
            sha_ok = (not expected_sha) or (actual_sha == expected_sha)
            if suffix_ok and sha_ok:
                status = "MATCH"
                detail = "SHA-256 verified against content-addressed tag and ledger"
                n_verified += 1
            else:
                status = "TAMPERED"
                reasons = []
                if not suffix_ok:
                    reasons.append(f"filename tag != _{sha8}")
                if not sha_ok:
                    reasons.append(f"disk sha256 != expected {expected_sha[:12]}...")
                detail = "; ".join(reasons)
                errors.append(f"Asset '{asset_key}' TAMPERED: {detail}")

        # Compare against live repo source file too (informational)
        src_path = root / (entry.get("source_relpath") if entry and entry.get("source_relpath") else default_relpath)
        if not src_path.is_file():
            src_path = root / default_relpath
        src_sha = compute_file_sha256(src_path) if src_path.is_file() else ""
        source_matches_lock = bool(actual_sha and src_sha and actual_sha == src_sha)

        asset_results.append(
            {
                "asset_key": asset_key,
                "locked_path": str(target_path),
                "locked_filename": target_path.name,
                "status": status,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "size_bytes": size_bytes,
                "source_path": str(src_path),
                "source_matches_lock": source_matches_lock,
                "detail": detail,
            }
        )

    # 2. Live SHA-256 of protected configs/simulation_config.json
    sim_cfg_path = root / "configs" / PROTECTED_SIM_CONFIG_NAME
    if sim_cfg_path.is_file():
        sim_sha = compute_file_sha256(sim_cfg_path)
        try:
            json.loads(sim_cfg_path.read_text(encoding="utf-8"))
            sim_status = "MATCH"
            sim_detail = "Valid JSON (read-only protected)"
        except Exception as exc:
            sim_status = "TAMPERED"
            sim_detail = f"Invalid JSON: {exc}"
            errors.append(f"configs/simulation_config.json invalid JSON: {exc}")
        sim_info = {
            "path": str(sim_cfg_path),
            "status": sim_status,
            "sha256": sim_sha,
            "size_bytes": int(sim_cfg_path.stat().st_size),
            "detail": sim_detail,
        }
    else:
        sim_info = {
            "path": str(sim_cfg_path),
            "status": "MISSING",
            "sha256": "",
            "size_bytes": 0,
            "detail": "File not found",
        }
        errors.append(f"Protected config missing: {sim_cfg_path}")

    # 3. Canonical JSON cards digest inventory
    card_paths: List[Tuple[str, Path]] = []
    if reg_path.is_file():
        card_paths.append(("pool_registry.json", reg_path))
    if view_path is not None and view_path.is_file():
        card_paths.append((f"views/{view_path.name}", view_path))
    for cid in view_doc.get("campaigns") or []:
        cp = pool_dir / "campaigns" / str(cid) / "dataset_card.json"
        if cp.is_file():
            card_paths.append((f"campaigns/{cid}/dataset_card.json", cp))
    if projection_dir is not None:
        pdir = Path(projection_dir)
        for name in ("prepare_card.json", "normalization.json", "qa_report.json"):
            cp = pdir / name
            if cp.is_file():
                card_paths.append((f"projection/{name}", cp))

    json_cards: List[Dict[str, Any]] = []
    for label, cp in card_paths:
        try:
            sha = compute_file_sha256(cp)
            json.loads(cp.read_text(encoding="utf-8"))
            c_status = "MATCH"
            c_detail = "Valid canonical JSON"
        except Exception as exc:
            sha = ""
            c_status = "TAMPERED"
            c_detail = str(exc)
            errors.append(f"Corrupt JSON card {label}: {exc}")
        json_cards.append(
            {
                "label": label,
                "path": str(cp),
                "status": c_status,
                "sha256": sha,
                "size_bytes": int(cp.stat().st_size) if cp.is_file() else 0,
                "detail": c_detail,
            }
        )

    # Cross-check view PVT SHA against locked PVT SHA
    locked_pvt = next(
        (a["actual_sha256"] for a in asset_results if a["asset_key"] == "pvt_table"), ""
    )
    view_pvt = str((view_doc.get("metadata") or {}).get("pvt_sha256", "")).lower().strip()
    if locked_pvt and view_pvt and locked_pvt != view_pvt:
        errors.append(
            f"View pvt_sha256 ({view_pvt[:12]}...) != locked PVT SHA-256 ({locked_pvt[:12]}...)"
        )

    git_live = _collect_live_git_status(root)
    passed = len(errors) == 0 and n_verified == len(CANONICAL_LOCKED_ASSETS)

    return {
        "passed": passed,
        "overall_status": "VERIFIED" if passed else "TAMPERED",
        "assets_verified_count": n_verified,
        "assets_total_count": len(CANONICAL_LOCKED_ASSETS),
        "assets": asset_results,
        "simulation_config": sim_info,
        "json_cards": json_cards,
        "git_live": git_live,
        "git_recorded": recorded_git,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Elevation Survey Loader (`elevation_profile.csv`)
# ---------------------------------------------------------------------------


def load_elevation_profile_csv(
    csv_path: Optional[Union[str, Path]] = None,
    *,
    physics_pool_dir: Optional[Union[str, Path]] = None,
    n_nodes: int = 40,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Dict[str, Any]:
    """Load pipeline terrain elevation survey ``elevation_profile.csv`` and interpolate to ``n_nodes``."""
    resolved: Optional[Path] = None
    if csv_path is not None:
        resolved = Path(csv_path)
    elif physics_pool_dir is not None:
        lock_dir = Path(physics_pool_dir) / "assets_lock"
        if lock_dir.is_dir():
            matches = sorted(lock_dir.glob("elevation_profile_*.csv")) or sorted(lock_dir.glob("*.csv"))
            if matches:
                resolved = matches[-1]

    if resolved is None or not resolved.is_file():
        resolved = Path(repo_root) / "data" / "elevation_profile.csv"

    if not resolved.is_file():
        raise FileNotFoundError(f"Elevation survey CSV not found: {resolved}")

    df = pd.read_csv(resolved)
    if "x" not in df.columns or "z" not in df.columns:
        raise ValueError(f"Elevation CSV {resolved} must contain 'x' and 'z' columns, got {list(df.columns)}")

    x_survey = df["x"].to_numpy(dtype=np.float64)
    z_survey = df["z"].to_numpy(dtype=np.float64)
    order = np.argsort(x_survey)
    x_survey = x_survey[order]
    z_survey = z_survey[order]

    n_nodes_i = int(n_nodes)
    x_nodes_m = np.linspace(float(x_survey[0]), float(x_survey[-1]), n_nodes_i, dtype=np.float64)
    z_nodes_m = np.interp(x_nodes_m, x_survey, z_survey).astype(np.float64)
    x_seg_mid_m = 0.5 * (x_nodes_m[:-1] + x_nodes_m[1:])

    return {
        "source_path": str(resolved.resolve()),
        "n_nodes": n_nodes_i,
        "length_m": float(x_survey[-1] - x_survey[0]),
        "x_survey_m": x_survey,
        "x_survey_km": x_survey / 1000.0,
        "z_survey_m": z_survey,
        "x_nodes_m": x_nodes_m,
        "x_nodes_km": x_nodes_m / 1000.0,
        "z_nodes_m": z_nodes_m,
        "x_seg_mid_m": x_seg_mid_m,
        "x_seg_mid_km": x_seg_mid_m / 1000.0,
    }


# ---------------------------------------------------------------------------
# GPU Surrogate `eval_runs/` Discovery & External Predictions Loader
# (SPEC-EDA-V1.0 §3.5.3, SPEC-OPS-8K-V1.0 §4.3 & SPEC-KAGGLE-TRAIN-V1.0 §6)
# ---------------------------------------------------------------------------

EVAL_MHE_HAT_COLUMNS: Tuple[str, ...] = ("alpha_eps_hat", "k_c_hat", "eps_drift_hat")
_REQUIRED_EVAL_ID_COLUMNS: frozenset[str] = frozenset({"scenario_id", "t0_s"})
_RECOGNIZED_EVAL_PRED_COLUMNS: frozenset[str] = frozenset(
    {"P_ends_pred", "P_ends_fut_pred", "P_ends_fut", "P_in_pred", "P_in_bar_pred"}
)


@dataclass(frozen=True)
class EvalRunSummary:
    """Discovered Kaggle/Colab evaluation prediction table under ``<projections_dir>/eval_runs/``."""

    run_id: str
    file_path: Path
    rel_path: str
    model_names: List[str] = field(default_factory=list)
    splits: List[str] = field(default_factory=list)
    window_classes: List[str] = field(default_factory=list)
    n_rows: int = 0
    schema_id: Optional[str] = None
    pressure_unit: str = "bar_abs"
    has_linepack: bool = False
    has_mhe_hats: bool = False
    mtime_ns: int = 0
    scorecard_path: Optional[Path] = None


def _extract_2d_or_3d_arrow_column(
    table: pa.Table,
    col_name: str,
    *,
    expect_last_dim: Optional[int] = None,
) -> np.ndarray:
    """Vectorized Arrow FixedSizeList/List extraction preserving float32/float64 precision."""
    n_rows = int(table.num_rows)
    col = table.column(col_name)
    arr = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
    ftype = arr.type

    def _leaf_dtype(t: pa.DataType) -> np.dtype:
        cur = t
        while pa.types.is_fixed_size_list(cur) or pa.types.is_list(cur) or pa.types.is_large_list(cur):
            cur = cur.value_type
        return np.dtype(np.float32) if pa.types.is_float32(cur) else np.dtype(np.float64)

    out_dtype = _leaf_dtype(ftype)

    if pa.types.is_fixed_size_list(ftype):
        outer_size = int(ftype.list_size)
        val_type = ftype.value_type
        if pa.types.is_fixed_size_list(val_type):
            inner_size = int(val_type.list_size)
            if n_rows == 0:
                return np.empty((0, outer_size, inner_size), dtype=out_dtype)
            flat = arr.values.values.to_numpy(zero_copy_only=False)
            return np.array(flat, dtype=out_dtype, copy=True).reshape(n_rows, outer_size, inner_size)
        if n_rows == 0:
            if expect_last_dim is not None and outer_size % expect_last_dim == 0:
                return np.empty((0, outer_size // expect_last_dim, expect_last_dim), dtype=out_dtype)
            return np.empty((0, outer_size), dtype=out_dtype)
        flat = arr.values.to_numpy(zero_copy_only=False)
        mat = np.array(flat, dtype=out_dtype, copy=True).reshape(n_rows, outer_size)
        if expect_last_dim is not None:
            if outer_size % expect_last_dim != 0:
                raise ValueError(
                    f"Column {col_name!r} list size {outer_size} is not divisible by {expect_last_dim}."
                )
            return mat.reshape(n_rows, outer_size // expect_last_dim, expect_last_dim)
        return mat

    # Generic fallback for variable-length list or nested Python lists
    py_rows = col.to_pylist()
    if n_rows == 0:
        if expect_last_dim is not None:
            return np.empty((0, 0, expect_last_dim), dtype=out_dtype)
        return np.empty((0, 0), dtype=out_dtype)
    stacked = np.stack([np.asarray(r, dtype=out_dtype) for r in py_rows], axis=0)
    if expect_last_dim is not None:
        if stacked.ndim == 2 and stacked.shape[1] % expect_last_dim == 0:
            return stacked.reshape(n_rows, stacked.shape[1] // expect_last_dim, expect_last_dim)
        if stacked.ndim != 3 or stacked.shape[2] != expect_last_dim:
            raise ValueError(
                f"Expected column {col_name!r} to have shape (N, L_F, {expect_last_dim}), got {stacked.shape}"
            )
    return stacked


def _pressure_scale_to_bar(footer_meta: Mapping[str, str]) -> float:
    unit = str(footer_meta.get("sml.pressure_unit") or "bar_abs").strip().lower()
    if unit in {"pa", "pa_abs", "pascal", "pascals"}:
        return 1.0e-5
    return 1.0


def _resolve_eval_run_id(cand: Path, eval_root: Path) -> str:
    """Derive a clean run identifier for flat, nested `<slug>/`, and `<slug>/runs/` layouts."""
    parent_rel = cand.parent.relative_to(eval_root).as_posix()
    if parent_rel == ".":
        return cand.stem
    if cand.parent.name == "runs" and cand.parent.parent != eval_root:
        return cand.parent.parent.relative_to(eval_root).as_posix()
    return parent_rel


def _find_sibling_scorecard(cand: Path, eval_root: Path) -> Optional[Path]:
    """Locate ``eval_scorecard.json`` next to *cand* or one level up within the same run folder."""
    direct = cand.parent / "eval_scorecard.json"
    if direct.is_file():
        return direct.resolve()
    if cand.parent != eval_root and cand.parent.parent != eval_root:
        parent_sc = cand.parent.parent / "eval_scorecard.json"
        if parent_sc.is_file():
            return parent_sc.resolve()
    return None


def load_eval_scorecard_json(path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Read a sibling ``eval_scorecard.json`` artifact safely; return ``None`` if absent/invalid."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def discover_eval_runs(
    projections_dir: Union[str, Path] = DEFAULT_PROJECTIONS_DIR,
) -> List[EvalRunSummary]:
    """Auto-discover Kaggle/Colab GPU evaluation Parquet/NPZ files under ``<projections_dir>/eval_runs/``.

    Supports nested ``eval_runs/<slug>/predictions_eval.parquet``, Kaggle
    ``eval_runs/<slug>/runs/predictions_eval.parquet``, and flat ``eval_runs/*.parquet``
    (plus recursive ``eval_runs/**/*.parquet`` and ``*.npz``), along with sibling
    ``eval_scorecard.json`` summaries. Reads only Parquet footers and tiny string
    metadata columns (never loads tensors).
    """
    eval_root = Path(projections_dir) / "eval_runs"
    if not eval_root.is_dir():
        return []

    seen: set[Path] = set()
    candidates: List[Path] = []
    for pattern in ("*.parquet", "**/*.parquet", "*.npz", "**/*.npz"):
        for cand in sorted(eval_root.glob(pattern)):
            if not cand.is_file():
                continue
            res = cand.resolve()
            if res not in seen:
                seen.add(res)
                candidates.append(cand)
    candidates.sort(key=lambda p: p.relative_to(eval_root).as_posix())

    summaries: List[EvalRunSummary] = []
    for cand in candidates:
        rel_posix = cand.relative_to(eval_root).as_posix()
        run_id = _resolve_eval_run_id(cand, eval_root)
        scorecard_path = _find_sibling_scorecard(cand, eval_root)
        mtime = path_mtime_ns(cand)

        if cand.suffix.lower() == ".parquet":
            try:
                pf = _open_parquet_file_fast(cand)
                footer_meta = _decode_kv_metadata(pf.schema_arrow.metadata)
                footer_meta.update(_decode_kv_metadata(pf.metadata.metadata))
                col_names = set(pf.schema_arrow.names)
                if not _REQUIRED_EVAL_ID_COLUMNS.issubset(col_names) or col_names.isdisjoint(
                    _RECOGNIZED_EVAL_PRED_COLUMNS
                ):
                    continue
                n_rows = int(pf.metadata.num_rows)

                meta_cols = [c for c in ("model_name", "split", "window_class") if c in col_names]
                model_names: List[str] = []
                splits: List[str] = []
                w_classes: List[str] = []
                if meta_cols and n_rows > 0:
                    tbl = pf.read(columns=meta_cols, use_threads=False)
                    if "model_name" in meta_cols:
                        model_names = sorted({str(v) for v in tbl.column("model_name").to_pylist() if v is not None})
                    if "split" in meta_cols:
                        splits = sorted({str(v) for v in tbl.column("split").to_pylist() if v is not None})
                    if "window_class" in meta_cols:
                        w_classes = sorted({str(v) for v in tbl.column("window_class").to_pylist() if v is not None})
                    del tbl
                if not model_names:
                    model_names = [run_id]

                summaries.append(
                    EvalRunSummary(
                        run_id=run_id,
                        file_path=cand.resolve(),
                        rel_path=rel_posix,
                        model_names=model_names,
                        splits=splits,
                        window_classes=w_classes,
                        n_rows=n_rows,
                        schema_id=footer_meta.get("sml.schema_id"),
                        pressure_unit=str(footer_meta.get("sml.pressure_unit") or "bar_abs"),
                        has_linepack=("linepack_pred_kg" in col_names or "linepack_pred" in col_names),
                        has_mhe_hats=any(c in col_names for c in EVAL_MHE_HAT_COLUMNS),
                        mtime_ns=mtime,
                        scorecard_path=scorecard_path,
                    )
                )
            except Exception:
                continue
        else:
            try:
                with np.load(cand, allow_pickle=True) as npz:
                    files = set(npz.files)
                    if not _REQUIRED_EVAL_ID_COLUMNS.issubset(files) or files.isdisjoint(
                        _RECOGNIZED_EVAL_PRED_COLUMNS
                    ):
                        continue
                    n_rows = int(len(npz["scenario_id"])) if "scenario_id" in files else 0
                    m_name = (
                        str(npz["model_name"].item())
                        if "model_name" in files and npz["model_name"].ndim == 0
                        else run_id
                    )
                    summaries.append(
                        EvalRunSummary(
                            run_id=run_id,
                            file_path=cand.resolve(),
                            rel_path=rel_posix,
                            model_names=[m_name],
                            splits=sorted({str(v) for v in np.asarray(npz["split"]).tolist()})
                            if "split" in files
                            else [],
                            window_classes=sorted({str(v) for v in np.asarray(npz["window_class"]).tolist()})
                            if "window_class" in files
                            else [],
                            n_rows=n_rows,
                            schema_id=None,
                            pressure_unit="bar_abs",
                            has_linepack=("linepack_pred_kg" in files or "linepack_pred" in files),
                            has_mhe_hats=any(c in files for c in EVAL_MHE_HAT_COLUMNS),
                            mtime_ns=mtime,
                            scorecard_path=scorecard_path,
                        )
                    )
            except Exception:
                continue

    pa.default_memory_pool().release_unused()
    return summaries


def _read_single_eval_predictions_file(
    file_path: Path,
) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
    """Read one ``predictions_eval.parquet`` or ``.npz`` into (meta_df, P_ends_pred, linepack_pred_kg)."""
    if not file_path.is_file():
        raise FileNotFoundError(f"External surrogate prediction file not found: {file_path}")

    suffix = file_path.suffix.lower()
    default_model = file_path.parent.name if file_path.stem == "predictions_eval" else file_path.stem

    if suffix == ".parquet":
        pf = pq.ParquetFile(file_path, memory_map=False)
        footer_meta = _decode_kv_metadata(pf.schema_arrow.metadata)
        footer_meta.update(_decode_kv_metadata(pf.metadata.metadata))
        scale = _pressure_scale_to_bar(footer_meta)
        tbl = _read_parquet_table(pf, file_path, use_threads=False)
        del pf

        col_names = set(tbl.column_names)
        if "scenario_id" not in col_names or "t0_s" not in col_names:
            raise ValueError(
                f"Parquet surrogate file {file_path.name} must contain 'scenario_id' and 't0_s' columns."
            )

        n_rows = int(tbl.num_rows)
        ends_col = next(
            (c for c in ("P_ends_pred", "P_ends_fut_pred", "P_ends_fut") if c in col_names),
            None,
        )
        pin_col = next((c for c in ("P_in_pred", "P_in_bar_pred") if c in col_names), None)
        pout_col = next((c for c in ("P_out_pred", "P_out_bar_pred") if c in col_names), None)

        if ends_col is not None:
            p_ends = _extract_2d_or_3d_arrow_column(tbl, ends_col, expect_last_dim=2)
        elif pin_col is not None and pout_col is not None:
            pin = _extract_2d_or_3d_arrow_column(tbl, pin_col)
            pout = _extract_2d_or_3d_arrow_column(tbl, pout_col)
            if pin.shape != pout.shape:
                raise ValueError(f"P_in_pred shape {pin.shape} != P_out_pred shape {pout.shape}")
            p_ends = np.stack([pin, pout], axis=-1).astype(np.float32, copy=False)
        else:
            raise ValueError(
                "External surrogate predictions must provide either 'P_ends_pred' / 'P_ends_fut_pred' "
                "or both 'P_in_pred' and 'P_out_pred'."
            )

        if scale != 1.0:
            p_ends = (p_ends * p_ends.dtype.type(scale)).astype(p_ends.dtype, copy=False)

        lp_col = next((c for c in ("linepack_pred_kg", "linepack_pred") if c in col_names), None)
        lp_arr: Optional[np.ndarray] = None
        if lp_col is not None:
            lp_arr = _extract_2d_or_3d_arrow_column(tbl, lp_col)

        sids = [str(v) for v in tbl.column("scenario_id").to_pylist()]
        t0s = np.asarray(tbl.column("t0_s").to_numpy(zero_copy_only=False), dtype=np.int32)
        splits = (
            [str(v) if v is not None else "" for v in tbl.column("split").to_pylist()]
            if "split" in col_names
            else [""] * n_rows
        )
        w_classes = (
            [str(v) if v is not None else "" for v in tbl.column("window_class").to_pylist()]
            if "window_class" in col_names
            else [""] * n_rows
        )
        models = (
            [str(v) if v is not None else default_model for v in tbl.column("model_name").to_pylist()]
            if "model_name" in col_names
            else [default_model] * n_rows
        )

        meta_dict: Dict[str, Any] = {
            "scenario_id": sids,
            "t0_s": t0s,
            "split": splits,
            "window_class": w_classes,
            "model_name": models,
            "source_file": [str(file_path.resolve())] * n_rows,
        }
        for hat_col in EVAL_MHE_HAT_COLUMNS:
            if hat_col in col_names:
                meta_dict[hat_col] = pd.to_numeric(
                    tbl.column(hat_col).to_pandas(), errors="coerce"
                ).to_numpy(dtype=np.float32)
            else:
                meta_dict[hat_col] = np.full(n_rows, np.nan, dtype=np.float32)

        del tbl
        pa.default_memory_pool().release_unused()
        return pd.DataFrame(meta_dict), p_ends, lp_arr

    if suffix == ".npz":
        with np.load(file_path, allow_pickle=True) as npz:
            files = set(npz.files)
            if "scenario_id" not in files or "t0_s" not in files:
                raise ValueError(
                    f"NPZ surrogate file {file_path.name} must contain 'scenario_id' and 't0_s' arrays."
                )
            sids = [str(v) for v in np.asarray(npz["scenario_id"]).tolist()]
            t0s = np.asarray(npz["t0_s"], dtype=np.int32).ravel()
            n_rows = len(sids)

            ends_key = next(
                (k for k in ("P_ends_pred", "P_ends_fut_pred", "P_ends_fut") if k in files),
                None,
            )
            pin_key = next((k for k in ("P_in_pred", "P_in_bar_pred") if k in files), None)
            pout_key = next((k for k in ("P_out_pred", "P_out_bar_pred") if k in files), None)

            if ends_key is not None:
                src_e = np.asarray(npz[ends_key])
                e_dtype = np.float32 if src_e.dtype == np.float32 else np.float64
                raw_e = src_e.astype(e_dtype, copy=False)
                if raw_e.ndim == 2 and raw_e.shape[1] % 2 == 0:
                    p_ends = raw_e.reshape(n_rows, raw_e.shape[1] // 2, 2)
                elif raw_e.ndim == 3 and raw_e.shape[2] == 2:
                    p_ends = raw_e
                else:
                    raise ValueError(f"Expected P_ends_pred shape (N, L_F, 2), got {raw_e.shape}")
            elif pin_key is not None and pout_key is not None:
                src_in = np.asarray(npz[pin_key])
                src_out = np.asarray(npz[pout_key])
                e_dtype = np.float32 if (src_in.dtype == np.float32 and src_out.dtype == np.float32) else np.float64
                p_ends = np.stack(
                    [src_in.astype(e_dtype, copy=False), src_out.astype(e_dtype, copy=False)],
                    axis=-1,
                )
            else:
                raise ValueError(
                    "External surrogate predictions must provide either 'P_ends_pred' / 'P_ends_fut_pred' "
                    "or both 'P_in_pred' and 'P_out_pred'."
                )

            lp_key = next((k for k in ("linepack_pred_kg", "linepack_pred") if k in files), None)
            if lp_key is not None:
                src_lp = np.asarray(npz[lp_key])
                lp_dtype = np.float32 if src_lp.dtype == np.float32 else np.float64
                lp_arr = src_lp.astype(lp_dtype, copy=False)
            else:
                lp_arr = None

            if "model_name" in files:
                m_raw = np.asarray(npz["model_name"])
                models = (
                    [str(m_raw.item())] * n_rows
                    if m_raw.ndim == 0
                    else [str(v) for v in m_raw.tolist()]
                )
            else:
                models = [default_model] * n_rows

            meta_dict = {
                "scenario_id": sids,
                "t0_s": t0s,
                "split": [str(v) for v in np.asarray(npz["split"]).tolist()] if "split" in files else [""] * n_rows,
                "window_class": [str(v) for v in np.asarray(npz["window_class"]).tolist()]
                if "window_class" in files
                else [""] * n_rows,
                "model_name": models,
                "source_file": [str(file_path.resolve())] * n_rows,
            }
            for hat_col in EVAL_MHE_HAT_COLUMNS:
                if hat_col in files:
                    meta_dict[hat_col] = np.asarray(npz[hat_col], dtype=np.float32).ravel()
                else:
                    meta_dict[hat_col] = np.full(n_rows, np.nan, dtype=np.float32)

        return pd.DataFrame(meta_dict), p_ends, lp_arr

    raise ValueError(
        f"Unsupported external surrogate format {suffix!r} for {file_path.name}; "
        "expected '.parquet' or '.npz'."
    )


def load_eval_predictions_table(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
) -> Dict[str, Any]:
    """Load one or more Colab ``predictions_eval.parquet`` (or ``.npz``) files into a compact bundle.

    Returns a dictionary containing:
    - ``meta_df``: DataFrame with ``scenario_id``, ``t0_s``, ``split``, ``window_class``,
      ``model_name``, ``alpha_eps_hat``, ``k_c_hat``, ``eps_drift_hat``, ``source_file``, ``row_idx``.
    - ``P_ends_pred``: contiguous ``float32`` array of shape ``(N, L_F, 2)`` in **bar abs**
      (col 0 = pipeline inlet, col 1 = pipeline outlet).
    - ``linepack_pred_kg``: optional ``float32`` array of shape ``(N, L_F)`` in **kg**.
    - ``model_names`` / ``splits`` / ``window_classes``: ordered unique lists.
    - ``by_model_key``: ``{model_name: {(scenario_id, t0_s): row_idx}}`` for O(1) lookup.
    """
    path_list = (
        [Path(paths)]
        if isinstance(paths, (str, Path))
        else [Path(p) for p in paths]
    )
    if not path_list:
        return {
            "meta_df": pd.DataFrame(
                columns=[
                    "scenario_id",
                    "t0_s",
                    "split",
                    "window_class",
                    "model_name",
                    *EVAL_MHE_HAT_COLUMNS,
                    "source_file",
                    "row_idx",
                ]
            ),
            "P_ends_pred": np.empty((0, 0, 2), dtype=np.float32),
            "linepack_pred_kg": None,
            "model_names": [],
            "splits": [],
            "window_classes": [],
            "n_rows": 0,
            "forecast_lf": 0,
            "by_model_key": {},
        }

    meta_parts: List[pd.DataFrame] = []
    p_parts: List[np.ndarray] = []
    lp_parts: List[Optional[np.ndarray]] = []
    forecast_lf: Optional[int] = None

    for p in path_list:
        mdf, p_arr, lp_arr = _read_single_eval_predictions_file(p)
        if len(mdf) == 0:
            continue
        cur_lf = int(p_arr.shape[1])
        if forecast_lf is None:
            forecast_lf = cur_lf
        elif cur_lf != forecast_lf:
            raise ValueError(
                f"Mismatched forecast horizon L_F={cur_lf} in {p.name} (expected {forecast_lf})."
            )
        meta_parts.append(mdf)
        p_parts.append(p_arr)
        lp_parts.append(lp_arr)

    if not meta_parts:
        return load_eval_predictions_table([])

    meta_df = pd.concat(meta_parts, ignore_index=True)
    p_all = np.concatenate(p_parts, axis=0)
    n_rows = int(len(meta_df))
    lf = int(p_all.shape[1])
    meta_df["row_idx"] = np.arange(n_rows, dtype=np.int32)

    lp_all: Optional[np.ndarray] = None
    if any(lp is not None for lp in lp_parts):
        filled_lp = [
            lp if lp is not None else np.full((len(m), lf), np.nan, dtype=np.float32)
            for m, lp in zip(meta_parts, lp_parts)
        ]
        lp_all = np.concatenate(filled_lp, axis=0)

    by_model_key: Dict[str, Dict[Tuple[str, int], int]] = {}
    for idx, (m_name, sid, t0) in enumerate(
        zip(
            meta_df["model_name"].tolist(),
            meta_df["scenario_id"].tolist(),
            meta_df["t0_s"].tolist(),
        )
    ):
        bucket = by_model_key.setdefault(str(m_name), {})
        bucket[(str(sid), int(t0))] = int(idx)

    model_names = list(dict.fromkeys(meta_df["model_name"].astype(str).tolist()))
    splits = [s for s in dict.fromkeys(meta_df["split"].astype(str).tolist()) if s]
    window_classes = [w for w in dict.fromkeys(meta_df["window_class"].astype(str).tolist()) if w]

    return {
        "meta_df": meta_df,
        "P_ends_pred": p_all,
        "linepack_pred_kg": lp_all,
        "model_names": model_names,
        "splits": splits,
        "window_classes": window_classes,
        "n_rows": n_rows,
        "forecast_lf": lf,
        "by_model_key": by_model_key,
    }


def _normalize_pred_endpoints(
    p_ends: Optional[np.ndarray],
    p_in: Optional[np.ndarray],
    p_out: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if p_ends is not None:
        arr = np.asarray(p_ends, dtype=np.float64)
        if arr.ndim == 1 and arr.size % 2 == 0:
            arr = arr.reshape(-1, 2)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected endpoint prediction shape (L_F, 2), got {arr.shape}")
        return arr[:, 0], arr[:, 1], arr

    if p_in is not None and p_out is not None:
        pin = np.asarray(p_in, dtype=np.float64).ravel()
        pout = np.asarray(p_out, dtype=np.float64).ravel()
        if pin.shape != pout.shape:
            raise ValueError(f"P_in_pred shape {pin.shape} != P_out_pred shape {pout.shape}")
        return pin, pout, np.stack([pin, pout], axis=-1)

    raise ValueError(
        "External surrogate predictions must provide either 'P_ends_pred' / 'P_ends_fut_pred' "
        "or both 'P_in_pred' and 'P_out_pred'."
    )


def load_external_surrogate_predictions(
    path: Union[str, Path],
    *,
    model_name: Optional[str] = None,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Load optional Part-II neural surrogate predictions (``.parquet`` or ``.npz``).

    Returns a dictionary keyed by ``(scenario_id, t0_s)`` mapping to normalized
    prediction arrays: ``P_in_pred`` ``(L_F,)``, ``P_out_pred`` ``(L_F,)``,
    ``P_ends_pred`` ``(L_F, 2)``, plus any optional fields (``model_name``,
    ``split``, ``window_class``, ``linepack_pred_kg``, ``linepack_pred``,
    ``alpha_eps_hat``, ``k_c_hat``, ``eps_drift_hat``, ``mode_psi_pred``).
    """
    file_path = Path(path)
    bundle = load_eval_predictions_table(file_path)
    meta_df: pd.DataFrame = bundle["meta_df"]
    p_all: np.ndarray = bundle["P_ends_pred"]
    lp_all: Optional[np.ndarray] = bundle["linepack_pred_kg"]

    # Optional mode_psi_pred pass-through if present in file
    mode_psi_rows: Optional[List[Any]] = None
    if file_path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(file_path, memory_map=False)
        if "mode_psi_pred" in pf.schema_arrow.names:
            mode_psi_rows = (
                _read_parquet_table(pf, file_path, columns=["mode_psi_pred"], use_threads=False)
                .column("mode_psi_pred")
                .to_pylist()
            )
    elif file_path.suffix.lower() == ".npz":
        with np.load(file_path, allow_pickle=True) as npz:
            if "mode_psi_pred" in npz.files:
                mode_psi_rows = [np.asarray(npz["mode_psi_pred"][i], dtype=np.float64) for i in range(len(meta_df))]

    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for i in range(len(meta_df)):
        row_model = str(meta_df["model_name"].iloc[i])
        if model_name is not None and row_model != str(model_name):
            continue
        key = (str(meta_df["scenario_id"].iloc[i]), int(meta_df["t0_s"].iloc[i]))
        p_ends = np.asarray(p_all[i], dtype=np.float64)
        entry: Dict[str, Any] = {
            "scenario_id": key[0],
            "t0_s": key[1],
            "P_in_pred": p_ends[:, 0],
            "P_out_pred": p_ends[:, 1],
            "P_ends_pred": p_ends,
            "model_name": row_model,
        }
        sp = str(meta_df["split"].iloc[i])
        if sp:
            entry["split"] = sp
        wc = str(meta_df["window_class"].iloc[i])
        if wc:
            entry["window_class"] = wc
        if lp_all is not None and np.any(np.isfinite(lp_all[i])):
            lp_vec = np.asarray(lp_all[i], dtype=np.float64)
            entry["linepack_pred_kg"] = lp_vec
            entry["linepack_pred"] = lp_vec
        for hat_col in EVAL_MHE_HAT_COLUMNS:
            val = float(meta_df[hat_col].iloc[i])
            if np.isfinite(val):
                entry[hat_col] = val
        if mode_psi_rows is not None and mode_psi_rows[i] is not None:
            entry["mode_psi_pred"] = np.asarray(mode_psi_rows[i], dtype=np.float64)
        out[key] = entry
    return out


__all__ = [
    "BoundedLRUCache",
    "CACHE_MAX_MANIFESTS",
    "CACHE_MAX_TRAJECTORIES",
    "CACHE_MAX_WINDOW_SLICES",
    "CANONICAL_LOCKED_ASSETS",
    "DEFAULT_CONFIGS_DIR",
    "DEFAULT_PHYSICS_POOL_DIR",
    "DEFAULT_PROJECTIONS_DIR",
    "EVAL_MHE_HAT_COLUMNS",
    "EXPECTED_EVAL_PREDICTIONS_SCHEMA_ID",
    "EXPECTED_MANIFEST_SCHEMA_ID",
    "EXPECTED_PROJECTION_SCHEMA_ID",
    "EXPECTED_REJECTION_SCHEMA_ID",
    "EXPECTED_TRAJECTORY_KNOTS",
    "EXPECTED_TRAJECTORY_SCHEMA_ID",
    "EvalRunSummary",
    "ImmutableArtifactError",
    "PHASE2_CATALOG_COLUMNS",
    "ProjectionSummary",
    "REPO_ROOT",
    "ViewSummary",
    "assert_path_mutable",
    "check_path_mutability",
    "clear_all_caches",
    "compute_file_sha256",
    "discover_eval_runs",
    "discover_projections",
    "discover_views",
    "get_cache_stats",
    "get_process_rss_mib",
    "inspect_parquet_header",
    "load_elevation_profile_csv",
    "load_eval_predictions_table",
    "load_eval_scorecard_json",
    "load_external_surrogate_predictions",
    "load_projection_artifacts",
    "load_scenario_trajectory_by_id",
    "load_view_manifests",
    "load_window_catalog",
    "path_mtime_ns",
    "read_parquet_footer_metadata",
    "read_scenario_trajectory",
    "read_scenario_windows",
    "verify_lineage_live",
]

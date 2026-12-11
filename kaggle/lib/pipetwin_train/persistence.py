"""Dual-layer artifact persistence and Kaggle/HF mirror sync for PipeTwin-450.

Implements SPEC-KAGGLE-TRAIN-V1.0 dual-layer persistence:
- Layer 1 (Self-Chaining ``kernel_sources`` Sync): scans ``/kaggle/input/<slug>/``
  (own prior runs and upstream ``pipetwin-v4-1-hpo-<arch>`` outputs) and restores
  newer ``optuna_<arch>.db``, ``best_hparams.json``, ``checkpoint_last.pt``,
  ``checkpoint_best.pt``, ``metrics_history.json``, ``eval_scorecard.json``, and
  ``predictions_eval.parquet`` into ``<work_dir>/runs/``.
- Layer 2 (``ArtifactMirror``): mirrors run artifacts to a private Kaggle Dataset
  (``<username>/pipetwin-v4-1-artifacts-<arch-slug>``) and/or an optional private
  Hugging Face Hub repository (``HF_TOKEN`` + ``HF_REPO_ID``), degrading cleanly
  to a no-op when credentials or optional SDKs are unavailable.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch


VALID_ARCHS: Tuple[str, ...] = ("pi_gru", "pi_lstm", "fno_film", "transformer")

DEFAULT_ARTIFACTS_SLUG_PREFIX: str = "pipetwin-v4-1-artifacts"
DEFAULT_KAGGLE_INPUT_ROOT: Path = Path("/kaggle/input")
DEFAULT_KAGGLE_WORKING_DIR: Path = Path("/kaggle/working")

# Training checkpoints/history skipped and cleared when ``fresh_start=True`` (SPEC-KAGGLE-DDP-V2.1)
FRESH_START_SKIP_ARTIFACTS: Tuple[str, ...] = (
    "checkpoint_last.pt",
    "checkpoint_best.pt",
    "metrics_history.json",
)


def normalize_arch(arch: str) -> str:
    """Normalize an architecture identifier (accepting underscores or hyphens)."""
    key = str(arch).strip().lower().replace("-", "_")
    if key not in VALID_ARCHS:
        raise ValueError(
            f"Unknown architecture {arch!r}; expected one of {list(VALID_ARCHS)}."
        )
    return key


def arch_to_slug(arch: str) -> str:
    """Convert canonical architecture name to hyphenated Kaggle slug suffix."""
    return normalize_arch(arch).replace("_", "-")


def is_kaggle_env() -> bool:
    """Return True when running inside a Kaggle kernel runtime."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return True
    return DEFAULT_KAGGLE_WORKING_DIR.is_dir() and DEFAULT_KAGGLE_INPUT_ROOT.is_dir()


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a secret from ``kaggle_secrets.UserSecretsClient()`` with env fallback.

    Gracefully returns ``default`` when ``kaggle_secrets`` is absent, unavailable
    offline, or the named secret is not configured.
    """
    key = str(name).strip()
    if not key:
        return default
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        val = UserSecretsClient().get_secret(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass

    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def resolve_default_work_dir(work_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the writable run root directory (``/kaggle/working`` on Kaggle)."""
    if work_dir is not None and str(work_dir).strip():
        return Path(work_dir)
    env_dir = os.environ.get("PIPETWIN_WORK_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if DEFAULT_KAGGLE_WORKING_DIR.is_dir():
        return DEFAULT_KAGGLE_WORKING_DIR
    return Path.cwd() / "kaggle_working"


def resolve_runs_dir(work_dir: Union[str, Path]) -> Path:
    """Return ``<work_dir>/runs`` (without double-nesting if ``work_dir`` ends in ``runs``)."""
    base = Path(work_dir)
    return base if base.name == "runs" else (base / "runs")


def tracked_artifact_names(arch: str, *, include_eval: bool = True) -> Tuple[str, ...]:
    """Return canonical artifact filenames tracked for ``arch``."""
    arch_norm = normalize_arch(arch)
    core: List[str] = [
        f"optuna_{arch_norm}.log",
        f"optuna_{arch_norm}.db",
        "best_hparams.json",
        "hpo_summary.json",
        "trials_table.csv",
        "checkpoint_last.pt",
        "checkpoint_best.pt",
        "metrics_history.json",
    ]
    if include_eval:
        core.extend(["eval_scorecard.json", "predictions_eval.parquet"])
    return tuple(core)


def clear_stale_training_state(
    arch: str,
    work_dir: Union[str, Path],
) -> List[str]:
    """Remove stale checkpoints and training history under ``<work_dir>/runs/`` (and ``runs/<arch>/``).

    Preserves upstream HPO artifacts (``best_hparams.json``, ``optuna_<arch>.log``) while
    ensuring a clean fresh restart cannot accidentally resume partial or aborted state.
    """
    arch_norm = normalize_arch(arch)
    runs_dir = resolve_runs_dir(work_dir)
    stale_names = (*FRESH_START_SKIP_ARTIFACTS, "_ddp_stage_b_result.json")
    removed: List[str] = []
    for base_dir in (runs_dir, runs_dir / arch_norm):
        if not base_dir.is_dir():
            continue
        for fname in stale_names:
            target = base_dir / fname
            if target.is_file():
                try:
                    target.unlink()
                    removed.append(str(target))
                except OSError:
                    pass
    return removed


# ---------------------------------------------------------------------------
# Atomic Persistence & Safe SQLite Snapshot Utilities
# ---------------------------------------------------------------------------


def save_checkpoint_atomic(path: Union[str, Path], payload: Mapping[str, Any]) -> Path:
    """Atomically write a PyTorch checkpoint via sibling temp file + ``os.replace``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        torch.save(dict(payload), tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def save_json_atomic(path: Union[str, Path], payload: Any) -> Path:
    """Atomically write canonical UTF-8 JSON via sibling temp file + fsync + replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    text = json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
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


def _copy_sqlite_snapshot(src_db: Path, dst_db: Path) -> Path:
    """Copy a SQLite database safely (merging WAL sidecars when present)."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_db.with_name(f".{dst_db.name}.tmp.{os.getpid()}")
    wal_src = Path(f"{src_db}-wal")
    shm_src = Path(f"{src_db}-shm")
    src_mtime = src_db.stat().st_mtime
    if wal_src.is_file():
        src_mtime = max(src_mtime, wal_src.stat().st_mtime)

    try:
        # If WAL sidecars exist on a potentially read-only mount (e.g. /kaggle/input),
        # stage them into a writable temp directory before running sqlite3.backup().
        if wal_src.is_file() or shm_src.is_file():
            with tempfile.TemporaryDirectory(prefix="pipetwin_sql_stage_") as td:
                td_path = Path(td)
                staged_db = td_path / src_db.name
                shutil.copy2(src_db, staged_db)
                if wal_src.is_file():
                    shutil.copy2(wal_src, td_path / wal_src.name)
                if shm_src.is_file():
                    shutil.copy2(shm_src, td_path / shm_src.name)
                src_conn = sqlite3.connect(str(staged_db), timeout=60.0)
                try:
                    dst_conn = sqlite3.connect(str(tmp_dst), timeout=60.0)
                    try:
                        src_conn.backup(dst_conn)
                    finally:
                        dst_conn.close()
                finally:
                    src_conn.close()
        else:
            # Verify whether it is a real SQLite database; fallback to raw copy for mock files.
            header = src_db.read_bytes()[:16]
            if header == b"SQLite format 3\x00":
                src_conn = sqlite3.connect(
                    f"file:{src_db}?mode=ro", uri=True, timeout=60.0
                )
                try:
                    dst_conn = sqlite3.connect(str(tmp_dst), timeout=60.0)
                    try:
                        src_conn.backup(dst_conn)
                    finally:
                        dst_conn.close()
                finally:
                    src_conn.close()
            else:
                shutil.copy2(src_db, tmp_dst)

        os.utime(tmp_dst, (src_mtime, src_mtime))
        os.replace(tmp_dst, dst_db)
        # Clean stale WAL/SHM sidecars beside dst_db after replacing main DB file
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{dst_db}{suffix}")
            if sidecar.exists():
                try:
                    sidecar.unlink()
                except OSError:
                    pass
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        # Last-resort raw atomic copy if sqlite3 backup fails on non-standard fixture
        shutil.copy2(src_db, tmp_dst)
        os.utime(tmp_dst, (src_mtime, src_mtime))
        os.replace(tmp_dst, dst_db)
    return dst_db


def copy_file_atomic(src: Union[str, Path], dst: Union[str, Path]) -> Path:
    """Atomically copy ``src`` to ``dst`` preserving mtime (with safe SQLite handling)."""
    src_path = Path(src)
    dst_path = Path(dst)
    if src_path.resolve() == dst_path.resolve():
        return dst_path
    if src_path.suffix.lower() == ".db":
        return _copy_sqlite_snapshot(src_path, dst_path)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dst_path


# ---------------------------------------------------------------------------
# Artifact Freshness Comparison
# ---------------------------------------------------------------------------


def _effective_mtime(path: Path) -> float:
    mtime = path.stat().st_mtime
    if path.suffix.lower() == ".db":
        wal = Path(f"{path}-wal")
        if wal.is_file():
            mtime = max(mtime, wal.stat().st_mtime)
    return float(mtime)


def _artifact_progress_score(path: Path) -> Optional[Tuple[float, ...]]:
    """Extract a monotonic logical progress tuple when safely readable, else None."""
    name = path.name
    try:
        if name == "metrics_history.json":
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping) and isinstance(doc.get("epochs"), list):
                return (float(len(doc["epochs"])),)
        elif name in ("best_hparams.json", "hpo_summary.json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping) and "n_trials_total" in doc:
                return (
                    float(doc.get("n_complete", 0) or 0),
                    float(doc.get("n_trials_total", 0) or 0),
                )
        elif name.endswith(".log") and name.startswith("optuna_"):
            # Optuna JournalFileBackend stores one JSON operation per line; monotonic line count tracks progress
            with path.open("rb") as fh:
                n_lines = sum(1 for ln in fh if ln.strip())
            return (float(n_lines), float(path.stat().st_size))
        elif name in ("checkpoint_last.pt", "checkpoint_best.pt"):
            # Only inspect real PyTorch archives (> 64 bytes) so dummy test files use mtime
            if path.stat().st_size > 64:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, Mapping) and "epoch" in ckpt:
                    if name == "checkpoint_best.pt":
                        best_j = ckpt.get("best_j_hpo", ckpt.get("best_val_j"))
                        if best_j is not None:
                            return (-float(best_j), float(ckpt.get("epoch", 0)))
                    return (float(ckpt.get("epoch", 0)),)
        elif name.endswith(".db") and path.read_bytes()[:16] == b"SQLite format 3\x00":
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
            try:
                cur = conn.cursor()
                cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='trials'"
                )
                if cur.fetchone() is not None:
                    cur.execute("SELECT COUNT(*) FROM trials")
                    n_trials = int(cur.fetchone()[0])
                    return (float(n_trials),)
            finally:
                conn.close()
    except Exception:
        return None
    return None


def _is_candidate_newer(src: Path, dst: Path) -> Tuple[bool, str]:
    """Return ``(should_copy, reason)`` comparing candidate ``src`` against existing ``dst``."""
    if not dst.is_file():
        return True, "missing_local"

    src_score = _artifact_progress_score(src)
    dst_score = _artifact_progress_score(dst)
    if src_score is not None and dst_score is not None and src_score != dst_score:
        if src_score > dst_score:
            return True, f"higher_progress({src_score}>{dst_score})"
        return False, f"local_ahead({dst_score}>{src_score})"

    src_mt = _effective_mtime(src)
    dst_mt = _effective_mtime(dst)
    if src_mt > dst_mt + 1e-6:
        return True, f"newer_mtime({src_mt:.2f}>{dst_mt:.2f})"
    return False, "local_up_to_date"


# ---------------------------------------------------------------------------
# Layer 1: Self-Chaining Kaggle `kernel_sources` Sync
# ---------------------------------------------------------------------------


def _discover_layer1_source_dirs(
    arch: str,
    input_root: Path,
    *,
    source_slugs: Optional[Sequence[str]] = None,
    kernel_slug: Optional[str] = None,
) -> List[Path]:
    """Discover candidate ``/kaggle/input/<slug>`` directories for Layer-1 sync."""
    if not input_root.is_dir():
        return []

    arch_norm = normalize_arch(arch)
    arch_slug = arch_to_slug(arch_norm)
    dirs: List[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p.is_dir():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                dirs.append(p)

    if source_slugs:
        for slug in source_slugs:
            _add(input_root / str(slug))
        return dirs

    priority_slugs = [
        f"pipetwin-v4-1-hpo-{arch_slug}",
        f"pipetwin-v4-1-train-{arch_slug}",
        f"{DEFAULT_ARTIFACTS_SLUG_PREFIX}-{arch_slug}",
    ]
    if kernel_slug:
        priority_slugs.append(str(kernel_slug))

    for slug in priority_slugs:
        _add(input_root / slug)
        for sub_kind in ("notebooks", "datasets"):
            sub_root = input_root / sub_kind
            if sub_root.is_dir():
                for owner_dir in sorted(sub_root.iterdir()):
                    if owner_dir.is_dir():
                        _add(owner_dir / slug)

    # Also scan any other mounted input folder matching this architecture slug
    # (skipping dataset/library inputs like prod8k-scada or pipetwin-train-lib).
    skip_tokens = ("prod8k", "train-lib", "train_lib", "pilot")
    scan_roots: List[Path] = [input_root]
    for sub_kind in ("notebooks", "datasets"):
        sub_root = input_root / sub_kind
        if sub_root.is_dir():
            scan_roots.extend(sorted(p for p in sub_root.iterdir() if p.is_dir()))

    for root in scan_roots:
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            lname = entry.name.lower()
            if lname in ("notebooks", "datasets") or any(tok in lname for tok in skip_tokens):
                continue
            if arch_slug in lname or arch_norm in lname:
                _add(entry)

    return dirs


def sync_from_kernel_inputs(
    arch: str,
    work_dir: Union[str, Path],
    *,
    input_root: Union[str, Path] = DEFAULT_KAGGLE_INPUT_ROOT,
    source_slugs: Optional[Sequence[str]] = None,
    kernel_slug: Optional[str] = None,
    artifact_names: Optional[Sequence[str]] = None,
    fresh_start: bool = False,
) -> Dict[str, Any]:
    """Layer-1 sync: restore newer artifacts from ``/kaggle/input/<slug>/`` to ``<work_dir>/runs/``.

    Checks ``<slug>/runs/<name>``, ``<slug>/runs/<arch>/<name>``, and ``<slug>/<name>``
    for each tracked artifact and atomically copies whichever candidate is freshest.
    When ``fresh_start=True``, skips restoring ``checkpoint_last.pt``, ``checkpoint_best.pt``,
    and ``metrics_history.json`` and clears any stale local copies.
    """
    arch_norm = normalize_arch(arch)
    runs_dir = resolve_runs_dir(work_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    in_root = Path(input_root)
    names = tuple(artifact_names) if artifact_names is not None else tracked_artifact_names(arch_norm)

    cleared: List[str] = []
    if fresh_start:
        cleared = clear_stale_training_state(arch_norm, work_dir)

    source_dirs = _discover_layer1_source_dirs(
        arch_norm,
        in_root,
        source_slugs=source_slugs,
        kernel_slug=kernel_slug,
    )

    restored: Dict[str, Dict[str, str]] = {}
    skipped: Dict[str, str] = {}
    skip_set = set(FRESH_START_SKIP_ARTIFACTS) if fresh_start else set()

    for fname in names:
        if fname in skip_set:
            skipped[fname] = "fresh_start"
            continue

        candidates: List[Path] = []
        for sdir in source_dirs:
            for rel in (
                sdir / "runs" / fname,
                sdir / "runs" / arch_norm / fname,
                sdir / fname,
            ):
                if rel.is_file():
                    candidates.append(rel)

        if not candidates:
            continue

        # Select the best candidate across all mounted kernel sources
        best_src = candidates[0]
        for cand in candidates[1:]:
            is_newer, _ = _is_candidate_newer(cand, best_src)
            if is_newer:
                best_src = cand

        dst = runs_dir / fname
        should_copy, reason = _is_candidate_newer(best_src, dst)
        if should_copy:
            copy_file_atomic(best_src, dst)
            restored[fname] = {
                "source": str(best_src),
                "dest": str(dst),
                "reason": reason,
            }
        else:
            skipped[fname] = reason

    if restored:
        print(
            f"[PERSISTENCE L1] Restored {len(restored)} artifact(s) into {runs_dir}: "
            + ", ".join(f"{k} ({v['reason']})" for k, v in restored.items()),
            flush=True,
        )
    return {
        "layer": "kernel_sources",
        "arch": arch_norm,
        "runs_dir": str(runs_dir),
        "scanned_dirs": [str(p) for p in source_dirs],
        "restored": restored,
        "skipped": skipped,
        "fresh_start": bool(fresh_start),
        "cleared": cleared,
    }


# ---------------------------------------------------------------------------
# Layer 2: External `ArtifactMirror` (Private Kaggle Dataset & Optional HF Hub)
# ---------------------------------------------------------------------------


class ArtifactMirror:
    """Layer-2 external artifact mirror backed by a private Kaggle Dataset and/or HF Hub.

    Mirrors ``optuna_<arch>.db``, ``best_hparams.json``, ``checkpoint_best.pt``,
    ``checkpoint_last.pt``, ``metrics_history.json``, ``eval_scorecard.json``, and
    ``predictions_eval.parquet``. Gracefully no-ops without raising when credentials
    or optional SDKs are unavailable (such as offline CPU tests).
    """

    def __init__(
        self,
        arch: str,
        work_dir: Union[str, Path],
        *,
        enabled: bool = True,
        kaggle_dataset_slug: Optional[str] = None,
        kaggle_username: Optional[str] = None,
        kaggle_key: Optional[str] = None,
        hf_token: Optional[str] = None,
        hf_repo_id: Optional[str] = None,
        secret_getter: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self.arch = normalize_arch(arch)
        self.arch_slug = arch_to_slug(self.arch)
        self.work_dir = Path(work_dir)
        self.runs_dir = resolve_runs_dir(self.work_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = bool(enabled)

        getter = secret_getter if secret_getter is not None else get_secret
        self.kaggle_username = kaggle_username or getter("KAGGLE_USERNAME")
        self.kaggle_key = kaggle_key or getter("KAGGLE_KEY")
        self.hf_token = hf_token or getter("HF_TOKEN")
        self.hf_repo_id = hf_repo_id or getter("HF_REPO_ID")

        slug_prefix = os.environ.get(
            "PIPETWIN_ARTIFACTS_SLUG_PREFIX", DEFAULT_ARTIFACTS_SLUG_PREFIX
        ).strip() or DEFAULT_ARTIFACTS_SLUG_PREFIX
        raw_slug = (kaggle_dataset_slug or f"{slug_prefix}-{self.arch_slug}").strip()
        if "/" in raw_slug:
            self.kaggle_dataset_id: Optional[str] = raw_slug
            self.kaggle_dataset_slug = raw_slug.split("/", 1)[1]
        elif self.kaggle_username:
            self.kaggle_dataset_id = f"{self.kaggle_username}/{raw_slug}"
            self.kaggle_dataset_slug = raw_slug
        else:
            self.kaggle_dataset_id = None
            self.kaggle_dataset_slug = raw_slug

        self.kaggle_enabled = bool(
            self.enabled
            and self.kaggle_username
            and self.kaggle_key
            and self.kaggle_dataset_id
        )
        self.hf_enabled = bool(self.enabled and self.hf_token and self.hf_repo_id)
        self.sync_history: List[Dict[str, Any]] = []

    def tracked_files(self) -> List[Path]:
        """Return existing tracked artifact files currently present in ``self.runs_dir``."""
        files: List[Path] = []
        for fname in tracked_artifact_names(self.arch, include_eval=True):
            fp = self.runs_dir / fname
            if fp.is_file():
                files.append(fp)
        return files

    def _kaggle_cli_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        if self.kaggle_username:
            env["KAGGLE_USERNAME"] = self.kaggle_username
        if self.kaggle_key:
            env["KAGGLE_KEY"] = self.kaggle_key
        return env

    def _stage_artifacts(self, stage_dir: Path, files: Iterable[Path]) -> List[str]:
        """Copy tracked artifacts into ``stage_dir`` with safe SQLite WAL consolidation."""
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_names: List[str] = []
        for fp in files:
            if not fp.is_file():
                continue
            copy_file_atomic(fp, stage_dir / fp.name)
            staged_names.append(fp.name)
        return staged_names

    def _merge_downloaded_dir(
        self,
        src_dir: Path,
        *,
        skip_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, str]]:
        """Merge newer tracked artifacts from a downloaded snapshot dir into ``self.runs_dir``."""
        restored: Dict[str, Dict[str, str]] = {}
        skip_set = set(skip_names or ())
        for fname in tracked_artifact_names(self.arch, include_eval=True):
            if fname in skip_set:
                continue
            candidates = [
                src_dir / fname,
                src_dir / "runs" / fname,
                src_dir / "runs" / self.arch / fname,
                src_dir / self.arch / fname,
            ]
            src_fp = next((p for p in candidates if p.is_file()), None)
            if src_fp is None:
                continue
            dst_fp = self.runs_dir / fname
            should_copy, reason = _is_candidate_newer(src_fp, dst_fp)
            if should_copy:
                copy_file_atomic(src_fp, dst_fp)
                restored[fname] = {
                    "source": str(src_fp),
                    "dest": str(dst_fp),
                    "reason": reason,
                }
        return restored

    def _restore_from_kaggle(
        self, *, skip_names: Optional[Sequence[str]] = None
    ) -> Dict[str, Any]:
        if not self.kaggle_enabled or not self.kaggle_dataset_id:
            return {"status": "disabled"}
        kaggle_bin = shutil.which("kaggle")
        if not kaggle_bin:
            return {"status": "unavailable", "reason": "kaggle CLI not installed"}

        try:
            with tempfile.TemporaryDirectory(prefix="pipetwin_kaggle_pull_") as td:
                td_path = Path(td)
                proc = subprocess.run(
                    [
                        kaggle_bin,
                        "datasets",
                        "download",
                        "-d",
                        self.kaggle_dataset_id,
                        "-p",
                        str(td_path),
                        "--unzip",
                    ],
                    env=self._kaggle_cli_env(),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=300,
                )
                if proc.returncode != 0:
                    msg = (proc.stderr or proc.stdout or "").strip()
                    return {
                        "status": "not_found_or_failed",
                        "returncode": int(proc.returncode),
                        "detail": msg[:300],
                    }
                restored = self._merge_downloaded_dir(td_path, skip_names=skip_names)
                return {
                    "status": "ok",
                    "dataset_id": self.kaggle_dataset_id,
                    "restored": restored,
                }
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _sync_to_kaggle(self, stage_dir: Path, reason: str) -> Dict[str, Any]:
        if not self.kaggle_enabled or not self.kaggle_dataset_id:
            return {"status": "disabled"}
        kaggle_bin = shutil.which("kaggle")
        if not kaggle_bin:
            return {"status": "unavailable", "reason": "kaggle CLI not installed"}

        meta_path = stage_dir / "dataset-metadata.json"
        meta_payload = {
            "title": f"PipeTwin-450 v4.1 Artifacts ({self.arch})",
            "id": self.kaggle_dataset_id,
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        }
        save_json_atomic(meta_path, meta_payload)
        env = self._kaggle_cli_env()
        msg = f"[{self.arch}] {reason} ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')})"

        try:
            # Try publishing a new version first (fast path after first run)
            proc = subprocess.run(
                [
                    kaggle_bin,
                    "datasets",
                    "version",
                    "-p",
                    str(stage_dir),
                    "-m",
                    msg,
                    "--dir-mode",
                    "zip",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            if proc.returncode == 0:
                return {
                    "status": "ok",
                    "action": "version",
                    "dataset_id": self.kaggle_dataset_id,
                }

            # Fallback: create private dataset on initial run
            proc_create = subprocess.run(
                [
                    kaggle_bin,
                    "datasets",
                    "create",
                    "-p",
                    str(stage_dir),
                    "--dir-mode",
                    "zip",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            if proc_create.returncode == 0:
                return {
                    "status": "ok",
                    "action": "create",
                    "dataset_id": self.kaggle_dataset_id,
                }
            detail = (proc_create.stderr or proc_create.stdout or proc.stderr or "").strip()
            return {
                "status": "error",
                "returncode": int(proc_create.returncode),
                "detail": detail[:300],
            }
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _restore_from_hf(
        self, *, skip_names: Optional[Sequence[str]] = None
    ) -> Dict[str, Any]:
        if not self.hf_enabled or not self.hf_repo_id or not self.hf_token:
            return {"status": "disabled"}
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
        except ImportError:
            return {"status": "unavailable", "reason": "huggingface_hub not installed"}

        try:
            api = HfApi(token=self.hf_token)
            with tempfile.TemporaryDirectory(prefix="pipetwin_hf_pull_") as td:
                td_path = Path(td)
                api.snapshot_download(
                    repo_id=self.hf_repo_id,
                    repo_type="model",
                    local_dir=str(td_path),
                    allow_patterns=[f"runs/{self.arch}/*", "*"],
                )
                restored = self._merge_downloaded_dir(td_path, skip_names=skip_names)
                return {
                    "status": "ok",
                    "repo_id": self.hf_repo_id,
                    "restored": restored,
                }
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def _sync_to_hf(self, stage_dir: Path, reason: str) -> Dict[str, Any]:
        if not self.hf_enabled or not self.hf_repo_id or not self.hf_token:
            return {"status": "disabled"}
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
        except ImportError:
            return {"status": "unavailable", "reason": "huggingface_hub not installed"}

        try:
            api = HfApi(token=self.hf_token)
            api.create_repo(
                repo_id=self.hf_repo_id,
                repo_type="model",
                private=True,
                exist_ok=True,
            )
            api.upload_folder(
                folder_path=str(stage_dir),
                path_in_repo=f"runs/{self.arch}",
                repo_id=self.hf_repo_id,
                repo_type="model",
                commit_message=f"[{self.arch}] {reason}",
                ignore_patterns=["dataset-metadata.json"],
            )
            return {"status": "ok", "repo_id": self.hf_repo_id}
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def restore(self, *, fresh_start: bool = False) -> Dict[str, Any]:
        """Pull latest external snapshot if newer than local/Layer-1 files."""
        skip_names = FRESH_START_SKIP_ARTIFACTS if fresh_start else None
        if not self.enabled or (not self.kaggle_enabled and not self.hf_enabled):
            return {
                "status": "noop",
                "arch": self.arch,
                "runs_dir": str(self.runs_dir),
                "restored": {},
                "backends": {},
                "fresh_start": bool(fresh_start),
            }

        backends: Dict[str, Any] = {}
        restored_all: Dict[str, Any] = {}

        if self.kaggle_enabled:
            res_k = self._restore_from_kaggle(skip_names=skip_names)
            backends["kaggle_dataset"] = res_k
            if isinstance(res_k.get("restored"), Mapping):
                restored_all.update(res_k["restored"])

        if self.hf_enabled:
            res_h = self._restore_from_hf(skip_names=skip_names)
            backends["huggingface_hub"] = res_h
            if isinstance(res_h.get("restored"), Mapping):
                restored_all.update(res_h["restored"])

        if restored_all:
            print(
                f"[MIRROR L2] Restored {len(restored_all)} artifact(s) into {self.runs_dir}: "
                + ", ".join(sorted(restored_all.keys())),
                flush=True,
            )

        return {
            "status": "ok" if restored_all else "checked",
            "arch": self.arch,
            "runs_dir": str(self.runs_dir),
            "restored": restored_all,
            "backends": backends,
            "fresh_start": bool(fresh_start),
        }

    def sync(self, reason: str = "checkpoint") -> Dict[str, Any]:
        """Mirror current tracked artifacts from ``self.runs_dir`` to configured backends."""
        files = self.tracked_files()
        file_names = [f.name for f in files]
        ts_utc = datetime.now(timezone.utc).isoformat()

        if not self.enabled:
            rec = {
                "status": "disabled",
                "reason": reason,
                "files": file_names,
                "backends": {},
                "timestamp_utc": ts_utc,
            }
            self.sync_history.append(rec)
            return rec

        if not files:
            rec = {
                "status": "empty",
                "reason": reason,
                "files": [],
                "backends": {},
                "timestamp_utc": ts_utc,
            }
            self.sync_history.append(rec)
            return rec

        if not self.kaggle_enabled and not self.hf_enabled:
            rec = {
                "status": "noop",
                "reason": reason,
                "files": file_names,
                "backends": {},
                "timestamp_utc": ts_utc,
            }
            self.sync_history.append(rec)
            return rec

        backends: Dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix=f"pipetwin_mirror_{self.arch}_") as td:
            stage_dir = Path(td)
            staged = self._stage_artifacts(stage_dir, files)
            if self.kaggle_enabled:
                backends["kaggle_dataset"] = self._sync_to_kaggle(stage_dir, reason=reason)
            if self.hf_enabled:
                backends["huggingface_hub"] = self._sync_to_hf(stage_dir, reason=reason)

        any_ok = any(b.get("status") == "ok" for b in backends.values())
        rec = {
            "status": "ok" if any_ok else "partial_or_noop",
            "reason": reason,
            "files": staged,
            "backends": backends,
            "timestamp_utc": ts_utc,
        }
        self.sync_history.append(rec)
        print(
            f"[MIRROR L2] Sync ({reason}) | files={len(staged)} | "
            + ", ".join(f"{k}={v.get('status')}" for k, v in backends.items())
        )
        return rec


def restore_dual_layer(
    arch: str,
    work_dir: Union[str, Path],
    *,
    input_root: Union[str, Path] = DEFAULT_KAGGLE_INPUT_ROOT,
    kernel_slug: Optional[str] = None,
    source_slugs: Optional[Sequence[str]] = None,
    mirror: Optional[ArtifactMirror] = None,
    enable_mirror: bool = True,
    fresh_start: bool = False,
) -> Dict[str, Any]:
    """Execute Layer-1 (kernel_sources) then Layer-2 (ArtifactMirror) restore."""
    l1 = sync_from_kernel_inputs(
        arch=arch,
        work_dir=work_dir,
        input_root=input_root,
        source_slugs=source_slugs,
        kernel_slug=kernel_slug,
        fresh_start=fresh_start,
    )
    eff_mirror = (
        mirror
        if mirror is not None
        else ArtifactMirror(arch=arch, work_dir=work_dir, enabled=enable_mirror)
    )
    l2 = eff_mirror.restore(fresh_start=fresh_start)
    cleared = list(l1.get("cleared") or [])
    if fresh_start:
        # Ensure any stale state in runs_dir is purged even if Layer-2 had cached anything
        cleared.extend(
            p for p in clear_stale_training_state(arch, work_dir) if p not in cleared
        )
        print(
            f"[STATE] fresh_start=True (skipped checkpoint/history restore; "
            f"cleared {len(cleared)} stale file(s) in {eff_mirror.runs_dir})",
            flush=True,
        )
    return {
        "layer1": l1,
        "layer2": l2,
        "mirror": eff_mirror,
        "runs_dir": str(eff_mirror.runs_dir),
        "fresh_start": bool(fresh_start),
        "cleared": cleared,
    }


__all__ = [
    "ArtifactMirror",
    "DEFAULT_ARTIFACTS_SLUG_PREFIX",
    "DEFAULT_KAGGLE_INPUT_ROOT",
    "DEFAULT_KAGGLE_WORKING_DIR",
    "FRESH_START_SKIP_ARTIFACTS",
    "VALID_ARCHS",
    "arch_to_slug",
    "clear_stale_training_state",
    "copy_file_atomic",
    "get_secret",
    "is_kaggle_env",
    "normalize_arch",
    "resolve_default_work_dir",
    "resolve_runs_dir",
    "restore_dual_layer",
    "save_checkpoint_atomic",
    "save_json_atomic",
    "sync_from_kernel_inputs",
    "tracked_artifact_names",
]
